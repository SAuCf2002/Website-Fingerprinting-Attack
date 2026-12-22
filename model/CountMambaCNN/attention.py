"""CountMambaCNN 跨通道注意力（16/4 全局模式与 1/1 因果前缀模式）。"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class GroupedChannelMix(nn.Module):
    """分组通道线性映射层，用于通道注意力描述符生成。

    使用时机：
        由 `ChannelAttention` 内部作为 `w1`、`w2` 使用。
    """

    def __init__(self, channels: int, groups: int) -> None:
        """初始化分组通道权重参数。

        参数：
            channels (int): 输入/输出通道数（需被 `groups` 整除）。
            groups (int): 分组数量（默认 32）。

        返回：
            None
        """
        super().__init__()
        self.groups = groups
        cg = channels // groups
        self.weight = nn.Parameter(torch.empty(groups, cg, cg))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对 `(B, C)` 描述符执行分组矩阵乘。"""
        batch = x.shape[0]
        x = x.view(batch, self.groups, -1)
        x = torch.einsum("bgi,gij->bgj", x, self.weight)
        return x.reshape(batch, -1)


class ChannelAttention(nn.Module):
    """基于自适应平均/最大池化描述符的通道注意力模块。

    使用时机：
        在 `16/4` 全局模式下由 `CrossChannelAttention` 持有。
    """

    def __init__(self, channels: int, groups: int, k: int | None) -> None:
        """初始化池化、归一化与分组投影层。

        参数：
            channels (int): 通道数。
            groups (int): 分组通道混合组数。
            k (int | None): 自适应池化输出 bin 数；`None` 时退化为 1。

        返回：
            None
        """
        super().__init__()
        self.k = k
        bins = k if k is not None else 1
        self.avg_pool = nn.AdaptiveAvgPool1d(bins)
        self.max_pool = nn.AdaptiveMaxPool1d(bins)
        self.norm = nn.LayerNorm(channels)
        self.w1 = GroupedChannelMix(channels, groups)
        self.w2 = GroupedChannelMix(channels, groups)

    def _descriptor(self, pool: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """经自适应池化与 ReLU 汇总生成通道描述符向量。

        使用时机：
            内部辅助方法，由 `ChannelAttention.forward` 调用。

        参数：
            pool (nn.Module): 自适应平均或最大池化层。
            x (torch.Tensor): 输入特征 `(B, C, L)`。

        返回：
            torch.Tensor: 通道描述符 `(B, C)`。
        """
        s = pool(x)
        if self.k is not None:
            return F.relu(s).sum(dim=-1)
        return s.squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """生成全局通道描述符：`(B, C, L) -> (B, C, 1)`。"""
        avg = self.norm(self._descriptor(self.avg_pool, x))
        maximum = self.norm(self._descriptor(self.max_pool, x))
        d = torch.sigmoid(self.w2(F.relu(self.w1(avg)) + F.relu(self.w1(maximum))))
        return d.unsqueeze(-1)


class CrossChannelAttention(nn.Module):
    """双分支（CNN / Mamba3）跨通道交互注意力（16/4 全局模式）。

    使用时机：
        当 `count_attention_pools=(16, 4)` 时由 `ParallelBlock` 使用。
    """

    def __init__(self, channels: int, groups: int, k: int | None) -> None:
        """初始化 CNN 与 Mamba 两个方向的通道注意力子模块。"""
        super().__init__()
        self.crosschannelattention_cnn = ChannelAttention(channels, groups, k)
        self.crosschannelattention_mamba = ChannelAttention(channels, groups, k)

    def forward(
        self,
        x_cnn: torch.Tensor,
        x_mamba: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算全局交叉通道亲和力矩阵并执行双分支残差融合。"""
        d_cnn = self.crosschannelattention_cnn(x_cnn)
        d_mamba = self.crosschannelattention_mamba(x_mamba)

        affinity = torch.matmul(d_cnn, d_mamba.transpose(1, 2))
        w_cnn = torch.softmax(affinity, dim=-1)
        w_mamba = torch.softmax(affinity, dim=1)

        y_cnn = torch.einsum("bxy,byl->bxl", w_cnn, x_mamba) + x_cnn
        y_mamba = torch.einsum("bxy,bxl->byl", w_mamba, x_cnn) + x_mamba
        return y_cnn, y_mamba

    def step(
        self,
        x_cnn: torch.Tensor,
        x_mamba: torch.Tensor,
        state: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """禁止在非因果全局池化模式下执行流式 `step()` 推理。

        使用时机：
            仅用于显式拦截误调用；当池化 bin 数 `k != 1` 时，自适应池化依赖未来全局统计量，
            不具备严格因果性，必须改用 `count_attention_pools=(1, 1)`。

        参数：
            x_cnn (torch.Tensor): 当前步 CNN 分支特征。
            x_mamba (torch.Tensor): 当前步 Mamba 分支特征。
            state (tuple | None): 未使用的占位状态参数。

        返回：
            tuple[torch.Tensor, torch.Tensor, tuple]: 不返回，始终抛出 `RuntimeError`。
        """
        del x_cnn, x_mamba, state
        raise RuntimeError(
            "CrossChannelAttention.step() is unavailable for non-causal global pooling "
            "(only count_attention_pools=(1, 1) supports strictly causal step())."
        )


@dataclass
class PrefixAttentionState:
    """1/1 因果前缀通道注意力的 O(1) 增量累加状态。

    使用时机：
        由 `PrefixOneChannelAttention.step()` 创建与更新，用于保存当前前缀的通道累加和、
        通道最大值与已消费步数，替代无类型字典键访问。
    """

    sum: torch.Tensor
    maximum: torch.Tensor
    count: int


class PrefixOneChannelAttention(ChannelAttention):
    """严格因果 `k=1` 前缀通道注意力（支持整段与 O(1) 状态增量 `step()`）。

    使用时机：
        当 `count_attention_pools=(1, 1)` 时由 `PrefixOneCrossChannelAttention` 持有。
    """

    def compute_channel_weights(self, average: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
        """基于前缀均值与最大值计算门控通道注意力权重。"""
        avg = F.relu(average).to(self.norm.weight.dtype)
        max_v = F.relu(maximum).to(self.norm.weight.dtype)
        return torch.sigmoid(
            self.w2(F.relu(self.w1(self.norm(avg))) + F.relu(self.w1(self.norm(max_v))))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """计算整段逐前缀 `k=1` 通道描述符：`(B, C, L) -> (B, C, L)`。"""
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        count = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=values.dtype)
        average = values.cumsum(-1) / count
        maxima = values.detach().cummax(-1).values
        previous = F.pad(maxima[..., :-1], (1, 0), value=-float("inf"))
        indices = torch.arange(x.shape[-1], device=x.device).expand_as(values)
        first = torch.where(values.detach() > previous, indices, 0).cummax(-1).values
        maximum = values.gather(-1, first)
        batch, channels, length = x.shape
        descriptor = self.compute_channel_weights(
            average.transpose(1, 2).reshape(-1, channels),
            maximum.transpose(1, 2).reshape(-1, channels),
        )
        return descriptor.reshape(batch, length, channels).transpose(1, 2).to(x.dtype)

    def step(
        self,
        x: torch.Tensor,
        state: PrefixAttentionState | None,
    ) -> tuple[torch.Tensor, PrefixAttentionState]:
        """以 O(1) 累加状态更新当前步通道权重描述符。

        使用时机：
            1/1 因果流式推理时由 `PrefixOneCrossChannelAttention.step()` 调用。

        参数：
            x (torch.Tensor): 当前步特征 `(B, C)`。
            state (PrefixAttentionState | None): 上一步累加状态；首步传入 `None`。

        返回：
            tuple[torch.Tensor, PrefixAttentionState]: `(当前步通道描述符 (B, C), 更新后的 state)`。
        """
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        if state is None:
            next_state = PrefixAttentionState(
                sum=values.clone(),
                maximum=values.clone(),
                count=1,
            )
        else:
            next_state = PrefixAttentionState(
                sum=state.sum + values,
                maximum=torch.maximum(state.maximum, values),
                count=state.count + 1,
            )
        desc = self.compute_channel_weights(next_state.sum / next_state.count, next_state.maximum).to(x.dtype)
        return desc, next_state


class PrefixOneCrossChannelAttention(nn.Module):
    """严格因果 `1/1` 跨通道注意力（参数键名与 `CrossChannelAttention` 完全兼容）。

    使用时机：
        当 `count_attention_pools=(1, 1)` 时由 `ParallelBlock` 使用，支持整段分块重算与逐帧 `step()`。
    """

    def __init__(self, channels: int, groups: int) -> None:
        """初始化 CNN 与 Mamba 双向因果前缀通道注意力。

        参数：
            channels (int): 通道数。
            groups (int): 分组混合组数（默认 32）。

        返回：
            None
        """
        super().__init__()
        self.crosschannelattention_cnn = PrefixOneChannelAttention(channels, groups, k=1)
        self.crosschannelattention_mamba = PrefixOneChannelAttention(channels, groups, k=1)

    @staticmethod
    def _mix(
        x_cnn: torch.Tensor,
        x_mamba: torch.Tensor,
        d_cnn: torch.Tensor,
        d_mamba: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """根据双向前缀描述符在当前时间块内计算交叉通道亲和力并执行残差融合。

        使用时机：
            内部辅助方法，由 `PrefixOneCrossChannelAttention.forward` 与 `step()` 共用。

        参数：
            x_cnn (torch.Tensor): CNN 分支片段，形状 `(B, C, T)`。
            x_mamba (torch.Tensor): Mamba 分支片段，形状 `(B, C, T)`。
            d_cnn (torch.Tensor): CNN 通道描述符，形状 `(B, C, T)`。
            d_mamba (torch.Tensor): Mamba 通道描述符，形状 `(B, C, T)`。

        返回：
            tuple[torch.Tensor, torch.Tensor]: 融合后的 `(y_cnn, y_mamba)` 二元组，形状均为 `(B, C, T)`。
        """
        cnn = x_cnn.transpose(1, 2)
        mamba = x_mamba.transpose(1, 2)
        affinity = d_cnn.transpose(1, 2).unsqueeze(-1) * d_mamba.transpose(1, 2).unsqueeze(-2)
        y_cnn = (affinity.softmax(-1) @ mamba.unsqueeze(-1)).squeeze(-1) + cnn
        y_mamba = (affinity.softmax(-2).transpose(-1, -2) @ cnn.unsqueeze(-1)).squeeze(-1) + mamba
        return y_cnn.transpose(1, 2), y_mamba.transpose(1, 2)

    def forward(
        self,
        x_cnn: torch.Tensor,
        x_mamba: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """执行分块严格因果交叉通道注意力（训练期启用梯度检查点控制显存）。"""
        recompute = torch.is_grad_enabled() and self.training
        if recompute:
            d_cnn = checkpoint(self.crosschannelattention_cnn, x_cnn, use_reentrant=False)
            d_mamba = checkpoint(self.crosschannelattention_mamba, x_mamba, use_reentrant=False)
        else:
            d_cnn = self.crosschannelattention_cnn(x_cnn)
            d_mamba = self.crosschannelattention_mamba(x_mamba)
        batch, channels, length = x_cnn.shape
        # 控制单个 affinity 分块在 ~64 MiB (float32) 以内，避免长序列显存峰值
        chunk = max(1, (16 * 1024 * 1024) // (batch * channels * channels))
        cnn_chunks: list[torch.Tensor] = []
        mamba_chunks: list[torch.Tensor] = []
        for start in range(0, length, chunk):
            inputs = tuple(v[..., start : start + chunk] for v in (x_cnn, x_mamba, d_cnn, d_mamba))
            if recompute:
                c, m = checkpoint(self._mix, *inputs, use_reentrant=False)
            else:
                c, m = self._mix(*inputs)
            cnn_chunks.append(c)
            mamba_chunks.append(m)
        return torch.cat(cnn_chunks, -1), torch.cat(mamba_chunks, -1)

    def step(
        self,
        cnn: torch.Tensor,
        mamba: torch.Tensor,
        state: tuple[PrefixAttentionState, PrefixAttentionState] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[PrefixAttentionState, PrefixAttentionState]]:
        """执行单步因果交叉通道注意力并更新双向强类型累加状态。

        使用时机：
            1/1 因果流式模式下由 `ParallelBlock.step()` 调用。

        参数：
            cnn (torch.Tensor): 当前步 CNN 分支特征 `(B, C)`。
            mamba (torch.Tensor): 当前步 Mamba3 分支特征 `(B, C)`。
            state (tuple[PrefixAttentionState, PrefixAttentionState] | None): 双向前缀状态二元组。

        返回：
            tuple[torch.Tensor, torch.Tensor, tuple[PrefixAttentionState, PrefixAttentionState]]:
                `(y_cnn, y_mamba, (next_cnn_state, next_mamba_state))`。
        """
        cnn_state, mamba_state = (None, None) if state is None else state
        d_cnn, next_cnn_state = self.crosschannelattention_cnn.step(cnn, cnn_state)
        d_mamba, next_mamba_state = self.crosschannelattention_mamba.step(mamba, mamba_state)
        y_cnn, y_mamba = self._mix(
            cnn.unsqueeze(-1),
            mamba.unsqueeze(-1),
            d_cnn.unsqueeze(-1),
            d_mamba.unsqueeze(-1),
        )
        return y_cnn.squeeze(-1), y_mamba.squeeze(-1), (next_cnn_state, next_mamba_state)

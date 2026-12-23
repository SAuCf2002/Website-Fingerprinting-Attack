"""CountMamba 自包含网络主定义。

遵循 ADR-0001（零跨模型导入、零顶层共享层依赖、零反向依赖 `engine/`）与
ADR-0003（保留全部 60 个已有权重键名），并通过类属性 `prefix_supervision_samples`
交由 `engine.hooks.ModelHooks` 单向适配通用 K50 前缀监督。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast, overload

import torch
import torch.nn as nn

from model.CountMamba.backbone import Mamba2Block
from model.CountMamba.stem import (
    CausalCNN,
    CausalCNNState,
    LocalProfiling,
    PatchEmbed,
    get_1d_sincos_pos_embed,
    multi_tab_output_length,
)

# 论文固定主干超参
EMBED_DIM = 256
DEPTH = 3
DROP_PATH_RATE = 0.2
PATCH_STRIDE_SINGLE_LABEL = 6
PREFIX_SUPERVISION_SAMPLES = 50


class _StreamingMambaBlock(Protocol):
    """流式 Mamba2 块最小结构协议（供 `Model.step()` 静态类型收窄，兼容替身块）。"""

    def allocate_step_cache(self, batch_size: int) -> Any:
        """按批次大小分配单步递推缓存。"""
        ...

    def step(self, u_t: torch.Tensor, state: Any) -> tuple[torch.Tensor, Any]:
        """消费一个 patch，返回 `(输出, 更新后的缓存)`。"""
        ...


@dataclass
class StreamState:
    """`CountMamba` 单标签因果流式推理顶层 Streaming State（与 `CountMambaCNN` 接口对齐）。

    使用时机：
        作为 `Model.step(..., state=..., return_state=...)` 的内部/外部不透明流状态句柄，
        集中管理批次一致性校验、序列长度上限与“已结束样本不可恢复”的因果不变式。
    """

    batch: int
    device: torch.device
    dtype: torch.dtype
    ended: torch.Tensor
    valid_columns: torch.Tensor
    feature_sum: torch.Tensor
    feature_count: torch.Tensor
    cnn: CausalCNNState | None = None
    mamba: list[Any] | None = None
    patch_index: int = 0
    columns: int = 0

    @classmethod
    def initial(cls, x: torch.Tensor, *, feature_dim: int) -> StreamState:
        """按首块输入张量创建零初始化的 `StreamState`。

        使用时机：
            `Model.step()` 在新流启动时调用。

        参数：
            x (torch.Tensor): 首块输入张量 `(B, T, num_channels)`。
            feature_dim (int): 分类头输入维度（固定为 `EMBED_DIM`）。

        返回：
            StreamState: 已对齐批次大小、设备与 dtype 的初始流状态。
        """
        batch = x.shape[0]
        return cls(
            batch=batch,
            device=x.device,
            dtype=x.dtype,
            ended=torch.zeros(batch, device=x.device, dtype=torch.bool),
            valid_columns=torch.zeros(batch, device=x.device, dtype=torch.long),
            feature_sum=x.new_zeros(batch, feature_dim),
            feature_count=x.new_zeros(batch, 1),
        )

    def validate_chunk(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        max_input_length: int,
    ) -> torch.Tensor:
        """校验新增分块是否满足流式不变式，并返回规范化的布尔有效掩码 `(B, T)`。

        使用时机：
            每次调用 `Model.step()` 消费新分块前统一调用。

        参数：
            x (torch.Tensor): 新增输入分块 `(B, T, num_channels)`。
            mask (torch.Tensor | None): 可选有效掩码 `(B, T)`。
            max_input_length (int): 模型允许的最大总输入列数 `seq_len`。

        返回：
            torch.Tensor: 与输入同设备、形状为 `(B, T)` 的布尔有效掩码。
        """
        if (self.batch, self.device, self.dtype) != (x.shape[0], x.device, x.dtype):
            raise ValueError("Stream batch/device/dtype changed; reset or use a separate state.")
        if self.columns + x.shape[1] > max_input_length:
            raise ValueError("Stream exceeds configured seq_len; reset for a new sequence.")

        valid = (
            torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
            if mask is None
            else mask.gt(0)
        )
        if valid.shape != x.shape[:2] or valid.device != x.device:
            raise ValueError("step mask must match (B, T) on the input device.")
        resumed = valid & (self.ended.unsqueeze(1) | (~valid).cumsum(1).gt(0))
        if resumed.any():
            raise ValueError("A padded/ended sample cannot resume without resetting its stream.")
        return valid

    def accumulate_feature(self, feature: torch.Tensor, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        """仅对尚未结束的有效样本累加 patch 特征，并返回当前滑动均值特征与有效计数。

        使用时机：
            `Model.step()` 每完成一次 6 列因果卷积与 Mamba2 步进后调用，就地更新
            `self.feature_sum` 与 `self.feature_count`（通过 `torch.where` 阻断已结束样本的异常值传播）。

        参数：
            feature (torch.Tensor): 当前发射步经 `fc_norm` 归一化后的 patch 特征，形状 `(B, EMBED_DIM)`。
            position (int): 当前发射对应的 1-based 输入列位置。

        返回：
            tuple[torch.Tensor, torch.Tensor]: `(pooled (B, EMBED_DIM), feature_count (B, 1))`。
        """
        active = (self.valid_columns >= position).unsqueeze(-1)
        # 使用 torch.where 而非乘法，避免已结束样本产生 NaN 时出现 NaN * False == NaN 污染历史特征
        self.feature_sum += torch.where(active, feature, torch.zeros_like(feature))
        self.feature_count += active.to(self.feature_count.dtype)
        pooled = self.feature_sum / self.feature_count.clamp_min(1)
        return pooled, self.feature_count


class DropPath(nn.Module):
    """随机深度（Stochastic Depth）丢弃残差路径，零参数以保持权重键名不变且不依赖 timm/torchvision。

    使用时机：
        在 `CountMamba.Model` 训练期按线性递增概率随机丢弃 Mamba2 残差分支。
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        """初始化 DropPath 丢弃概率。

        参数：
            drop_prob (float): 样本级残差路径丢弃概率，范围 `[0.0, 1.0)`。

        返回：
            None
        """
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """训练期按样本随机丢弃整条路径并按 `1 / keep_prob` 缩放。"""
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class Model(nn.Module):
    """CountMamba 网站指纹分类模型（自包含实现，兼容 60-key checkpoint 直载）。

    使用时机：
        由统一引擎通过 `model.get_model_class("CountMamba")` 按显式元数据实例化。
        单标签输入 `(B, L, C)` 时，`L` 需能被 6 整除（如默认 `2700 x 8`）；
        `early_stage=True` 且处于训练态时返回 `(B, L_out, num_class)`，由
        `engine.hooks.ModelHooks` 读取 `prefix_supervision_samples` 自动接入 K50 前缀监督。
    """

    prefix_supervision_samples: int = PREFIX_SUPERVISION_SAMPLES

    def __init__(
        self,
        num_class: int,
        seq_len: int = 2700,
        num_channels: int = 8,
        num_tabs: int = 1,
        early_stage: bool = True,
        *,
        block_factory: Callable[[int, int, int], nn.Module] | None = None,
    ) -> None:
        """初始化 CountMamba Patch 嵌入、局部 CNN、Mamba2 主干与分类头。

        参数：
            num_class (int): 目标类别总数（如闭集 95），必须 `>= 1`。
            seq_len (int): TAM 输入时间列数（单标签默认 `2700`）。
            num_channels (int): TAM 输入行数 / 通道数（默认 `8`）。
            num_tabs (int): 标签页数；`1` 为单标签（`CausalCNN`），`>1` 为多标签（`LocalProfiling`）。
            early_stage (bool): 训练期是否输出逐时间步 logits 以启用 K50 前缀监督，默认 `True`。
            block_factory (Callable[[int, int, int], nn.Module] | None): 可选 Mamba2 块工厂
                （仅供无 GPU 单元测试注入替身块；默认使用 `Mamba2Block`）。

        返回：
            None
        """
        super().__init__()
        if num_class < 1:
            raise ValueError(f"num_class must be >= 1, got {num_class}.")
        if num_channels < 1:
            raise ValueError(f"num_channels must be >= 1, got {num_channels}.")
        if num_tabs < 1:
            raise ValueError(f"num_tabs must be >= 1, got {num_tabs}.")

        self.num_class = num_class
        self.seq_len = seq_len
        self.num_channels = num_channels
        self.num_tabs = num_tabs
        self.early_stage = early_stage

        if self.num_tabs == 1:
            if seq_len % PATCH_STRIDE_SINGLE_LABEL != 0:
                raise ValueError(
                    f"single-label CountMamba requires seq_len divisible by 6, got {seq_len}."
                )
            num_patches = seq_len // PATCH_STRIDE_SINGLE_LABEL
        else:
            if self.early_stage:
                raise ValueError(
                    "original CountMamba does not support early-stage multi-label training."
                )
            if seq_len % 4 != 0:
                raise ValueError(
                    f"multi-label CountMamba requires seq_len divisible by 4, got {seq_len}."
                )
            num_patches = multi_tab_output_length(seq_len)
            if num_patches <= 0:
                raise ValueError(
                    f"multi-label seq_len ({seq_len}) is too short for LocalProfiling."
                )

        # 保留 patch_embed / local_model / cls_token / pos_embed / blocks / fc_norm / fc 键名
        self.patch_embed = PatchEmbed(
            patch_size=(num_channels, 1),
            in_chans=1,
            embed_dim=EMBED_DIM,
        )
        self.local_model: nn.Module = (
            CausalCNN(in_channels=EMBED_DIM, mid_channel=EMBED_DIM)
            if self.num_tabs == 1
            else LocalProfiling(in_channels=EMBED_DIM, mid_channel=EMBED_DIM)
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, EMBED_DIM),
            requires_grad=False,
        )

        make_block = (
            (lambda idx, d_model, headdim: Mamba2Block(layer_idx=idx, d_model=d_model, headdim=headdim))
            if block_factory is None
            else block_factory
        )
        self.blocks = nn.ModuleList([
            make_block(i, EMBED_DIM, EMBED_DIM // 4) for i in range(DEPTH)
        ])
        dpr = [x.item() for x in torch.linspace(0, DROP_PATH_RATE, DEPTH)]
        self.droppaths = nn.ModuleList([
            DropPath(dpr[i]) if dpr[i] > 0.0 else nn.Identity() for i in range(DEPTH)
        ])
        self.fc_norm = nn.LayerNorm(EMBED_DIM)
        self.fc = nn.Linear(EMBED_DIM, num_class)

        self._stream_state: StreamState | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        """按原论文策略初始化正余弦位置编码、PatchEmbed、CLS token 与线性/LN 层。"""
        pos_embed = get_1d_sincos_pos_embed(
            self.pos_embed.shape[-1],
            self.pos_embed.shape[-2] - 1,
            cls_token=True,
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_layer)

    @staticmethod
    def _init_layer(module: nn.Module) -> None:
        """对线性层执行 Xavier 均匀初始化，对 LayerNorm 执行 1/0 初始化。

        使用时机：
            由 `_init_weights` 通过 `self.apply(...)` 遍历全部子模块调用。

        参数：
            module (nn.Module): 待初始化的单个子模块。

        返回：
            None
        """
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
            if module.weight is not None:
                nn.init.constant_(module.weight, 1.0)

    def no_weight_decay(self) -> set[str]:
        """返回不施加权重衰减的参数名集合。"""
        return {"pos_embed", "cls_token"}

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        *,
        return_per_step: bool = False,
    ) -> torch.Tensor:
        """执行 CountMamba 前向传播。

        使用时机：
            训练、验证与测试阶段由统一引擎调用。

        参数：
            x (torch.Tensor): 输入 TAM 特征张量，形状 `(B, L, num_channels)`。
            padding_mask (torch.Tensor | None): 有效时间步布尔掩码，形状 `(B, L)`；
                为 None 时默认全部位置有效。
            return_per_step (bool): 是否强制返回 3D 逐时间步 logits，默认 `False`。

        返回：
            torch.Tensor:
                - 训练期（`early_stage=True`）或 `return_per_step=True`：`(B, L_out, num_class)`；
                - 其余情况（常规评估）：`(B, num_class)`。
        """
        batch_size, seq_len, _ = x.shape
        mask = (
            torch.ones((batch_size, seq_len), dtype=torch.bool, device=x.device)
            if padding_mask is None
            else padding_mask.bool()
        )

        # (B, L, C) -> (B, 1, C, L) -> (B, E, 1, L) -> (B, L_out, E)
        feat = self.patch_embed(x.permute(0, 2, 1).unsqueeze(1)).squeeze(2)
        feat = self.local_model(feat)
        l_out = feat.shape[1]

        feat = feat + self.pos_embed[:, 1 : 1 + l_out, :]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1) + self.pos_embed[:, :1, :]
        feat = torch.cat([cls_tokens, feat], dim=1)

        for blk, drop in zip(self.blocks, self.droppaths):
            feat = drop(blk(feat)) + feat
        feat = self.fc_norm(feat)[:, 1:, :]

        if self.early_stage and (self.training or return_per_step):
            return self.fc(feat)

        # 原生实现按最后有效原始列的 floor((len - 1) / 6) 截断前缀并做均值池化
        # （多标签分支沿用旧版 // 6 并 clamp 至 l_out - 1，以保持与既有权重数值一致）
        aggregate_index = torch.div(
            mask.sum(dim=1).long() - 1,
            PATCH_STRIDE_SINGLE_LABEL,
            rounding_mode="floor",
        ).clamp(min=0, max=l_out - 1)
        prefix_mask = torch.arange(l_out, device=feat.device).unsqueeze(0) <= aggregate_index.unsqueeze(1)
        pooled = (feat * prefix_mask.unsqueeze(-1)).sum(dim=1) / prefix_mask.sum(dim=1, keepdim=True).clamp(min=1)
        return self.fc(pooled)

    def reset_step_cache(self) -> None:
        """重置单标签默认流式推理状态缓存。

        使用时机：
            开始一条新流量序列的 `step()` 或 `stream_forward()` 增量推理前调用。

        参数：
            无

        返回：
            None
        """
        if self.num_tabs != 1:
            raise RuntimeError("CountMamba streaming only supports single-label models.")
        self._stream_state = None

    @overload
    def step(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        state: None = None,
        return_state: Literal[False] = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]: ...

    @overload
    def step(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        state: StreamState | None = None,
        return_state: Literal[True],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int], StreamState]: ...

    @torch.no_grad()
    def step(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        state: StreamState | None = None,
        return_state: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]] | tuple[list[torch.Tensor], list[torch.Tensor], list[int], StreamState]:
        """消费新增 `(B, T, num_channels)` 分块并推进因果 CNN 与 Mamba2 流式状态。

        使用时机：
            需要按逐列（`T=1`）或分块（`T>1`）推进单标签流式推理时调用；
            接口与 `CountMambaCNN.step()` 完全对齐，支持默认内部缓存与调用方持有的
            显式 **Streaming State**（`state=...`, `return_state=True`）。

        参数：
            x (torch.Tensor): 新增输入分块，形状 `(B, T, num_channels)`（需处于 eval 模式）。
            mask (torch.Tensor | None): 可选有效掩码 `(B, T)`；已结束样本不可恢复。
            state (StreamState | None): 显式外部 Streaming State 句柄（需同时设置 `return_state=True`，
                调用期间会被就地更新）。
            return_state (bool): 是否返回更新后的外部状态句柄。

        返回：
            tuple: `(logits, confidences, positions)` 或 `(logits, confidences, positions, next_state)`。
                全批次均已结束的尾段填充列不再触发发射；有效长度为 6 的倍数时与 `forward()` 严格等价。
        """
        if self.num_tabs != 1:
            raise RuntimeError("CountMamba.step() only supports single-label models.")
        if self.training:
            raise RuntimeError("step requires eval mode.")
        if x.dim() != 3 or x.shape[-1] != self.num_channels:
            raise ValueError(f"step expects new columns shaped (B, T, {self.num_channels}).")
        if state is not None and not return_state:
            raise ValueError("Explicit state requires return_state=True.")

        current = state if return_state else self._stream_state
        if current is None:
            current = StreamState.initial(x, feature_dim=EMBED_DIM)
        valid = current.validate_chunk(x, mask, max_input_length=self.seq_len)

        logits_list: list[torch.Tensor] = []
        confidences: list[torch.Tensor] = []
        positions: list[int] = []
        batch_size = x.shape[0]
        assert isinstance(self.local_model, CausalCNN)
        # ModuleList 元素静态类型为 nn.Module，收窄为流式协议后才能调用单步接口
        stream_blocks = [cast(_StreamingMambaBlock, blk) for blk in self.blocks]

        for idx in range(x.shape[1]):
            observed = valid[:, idx]
            current.ended |= ~observed
            current.valid_columns += observed.long()
            current.columns += 1
            if not observed.any():
                continue

            # 对已结束样本的填充列清零，防止混合长度批次中尾部的 NaN/Inf 经 patch_embed 传播
            masked_col = x[:, idx].masked_fill(~observed.unsqueeze(-1), 0)
            col = self.patch_embed(masked_col.unsqueeze(1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
            patch, current.cnn = self.local_model.step(col, current.cnn)
            if patch is None:
                continue

            if current.mamba is None:
                current.mamba = [blk.allocate_step_cache(batch_size) for blk in stream_blocks]
                cls_x = (self.cls_token.squeeze(1) + self.pos_embed[:, 0, :]).expand(batch_size, -1)
                for blk_idx, (blk, drop) in enumerate(zip(stream_blocks, self.droppaths)):
                    out, current.mamba[blk_idx] = blk.step(cls_x, current.mamba[blk_idx])
                    cls_x = drop(out) + cls_x

            clip_index = min(current.patch_index, self.pos_embed.shape[1] - 2)
            patch = patch + self.pos_embed[:, 1 + clip_index, :]
            for blk_idx, (blk, drop) in enumerate(zip(stream_blocks, self.droppaths)):
                out, current.mamba[blk_idx] = blk.step(patch, current.mamba[blk_idx])
                patch = drop(out) + patch

            patch = self.fc_norm(patch.unsqueeze(1)).squeeze(1)
            position = current.columns
            pooled, feature_count = current.accumulate_feature(patch, position)
            current.patch_index += 1

            output = self.fc(pooled).masked_fill(feature_count.eq(0), 0)
            logits_list.append(output)
            conf = torch.softmax(output, dim=-1).max(dim=-1).values
            confidences.append(conf.masked_fill(feature_count.squeeze(1).eq(0), 0))
            positions.append(position)

        if not return_state:
            self._stream_state = current
        result = (logits_list, confidences, positions)
        return (*result, current) if return_state else result

    @torch.no_grad()
    def stream_forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
        """整条序列的单标签流式评测封装（自动重置缓存并前推整条序列）。

        使用时机：
            离线评测早期预测曲线（如 `incremental_inference.py`）时调用；
            接口与 `CountMambaCNN.stream_forward()` 保持一致。

        参数：
            x (torch.Tensor): 原始 TAM 矩阵，形状 `(B, L, num_channels)`。
            mask (torch.Tensor | None): 可选有效位置布尔掩码，形状 `(B, L)`；为 None 时默认全有效。

        返回：
            tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
                `(step_logits, step_confidences, step_positions)` 三元组。
        """
        self.reset_step_cache()
        result = self.step(x, mask)
        return result[0], result[1], result[2]

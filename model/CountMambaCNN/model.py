"""CountMambaCNN 自包含网络主定义（ATOM18 / 17 行不变式 + K50 前缀监督接入）。

遵循 ADR-0001（高层架构简洁、同级模块按自然语义拆分、零跨模型或顶层共享层依赖）与
ADR-0003（严格保留 `wtcm_num_rows`、`count_pre_ln`、`count_attention_pools` 与
`patch_embed.proj.proj` 嵌套结构，支持封装 `best.pt` 与纯 `OrderedDict` 无损直载）。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast, overload

import torch
import torch.nn as nn

from model.CountMambaCNN.attention import (
    CrossChannelAttention,
    PrefixAttentionState,
    PrefixOneCrossChannelAttention,
)
from model.CountMambaCNN.backbone import Mamba3
from model.CountMambaCNN.cnn import ChannelLayerNorm1d, CNNBranch, CNNDown, cnn_step, conv_step
from model.CountMambaCNN.head import FusionHead
from model.CountMambaCNN.stem import CountStem, StemStreamState, get_1d_sincos_pos_embed

MAX_SEQ_LEN = 8192
STEM_DIM = 256
STAGE2_DIM = 512
PREFIX_SUPERVISION_SAMPLES = 50


class DropPath(nn.Module):
    """随机深度（Stochastic Depth）丢弃残差路径，零参数以保持权重键名不变且不依赖 timm/torchvision。

    使用时机：
        在 `ParallelBlock` 训练期按线性递增概率随机丢弃 Mamba3 残差分支。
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


def _parse_attention_pools(pools: str | tuple[int, int] | list[int]) -> tuple[int, int]:
    """解析并校验 `count_attention_pools` 参数（仅允许 `(16, 4)` 或 `(1, 1)`）。"""
    parsed = tuple(int(v) for v in pools.split(",")) if isinstance(pools, str) else tuple(pools)
    if parsed not in ((16, 4), (1, 1)):
        raise ValueError(f"CountMambaCNN attention pools must be (16, 4) or (1, 1), got {pools!r}.")
    return (int(parsed[0]), int(parsed[1]))


@dataclass
class StageStreamState:
    """单个 `ParallelBlock` 在 1/1 因果流式推理中的强类型缓存状态。

    使用时机：
        由 `ParallelBlock.step()` 在首次消费 token 时初始化并随每步就地更新。
    """

    mamba: list[Any]
    cnn: list[list[torch.Tensor | None]] | None = None
    attention: tuple[PrefixAttentionState, PrefixAttentionState] | None = None
    down: list[torch.Tensor | None] = field(default_factory=lambda: [None, None])
    index: int = 0


@dataclass
class StreamState:
    """`CountMambaCNN` 严格因果 1/1 模式的顶层 Streaming State（强类型缓存与不变式收口）。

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
    stem: StemStreamState | None = None
    stages: list[StageStreamState | None] = field(default_factory=lambda: [None, None])
    columns: int = 0

    @classmethod
    def initial(cls, x: torch.Tensor, *, feature_dim: int, num_stages: int) -> StreamState:
        """按首块输入张量创建零初始化的 `StreamState`。

        使用时机：
            `Model.step()` 在新流启动时调用。

        参数：
            x (torch.Tensor): 首块输入张量 `(B, T, input_rows)`。
            feature_dim (int): 融合分类头输入维度（固定 512）。
            num_stages (int): `ParallelBlock` 阶段数（固定 2）。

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
            stages=[None] * num_stages,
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
            x (torch.Tensor): 新增输入分块 `(B, T, input_rows)`。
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
        """仅对尚未结束的有效样本累加融合特征，并返回当前滑动均值特征与有效计数。

        使用时机：
            `Model.step()` 每当两阶段完成一次发射时调用。

        参数：
            feature (torch.Tensor): 当前发射步的融合特征 `(B, STAGE2_DIM)`。
            position (int): 当前发射对应的 1-based 列位置。

        返回：
            tuple[torch.Tensor, torch.Tensor]: `(pooled (B, STAGE2_DIM), feature_count (B, 1))`。
        """
        active = self.valid_columns >= position
        self.feature_sum += feature * active.unsqueeze(-1)
        self.feature_count += active.unsqueeze(-1)
        pooled = self.feature_sum / self.feature_count.clamp_min(1)
        return pooled, self.feature_count


class ParallelBlock(nn.Module):
    """并行 CNN 分支 + 两层残差 Mamba3 SISO 块 + 跨通道注意力 + 下采样/末级归一化。

    使用时机：
        由 `CountMambaCNN.Model` 构造两个串联阶段（256→512 与 512→512）。
    """

    def __init__(
        self,
        channels: int,
        pool: int,
        drop_rates: list[float],
        downsample: bool,
        pre_ln: bool = False,
        *,
        mamba_factory: Callable[[int], nn.Module] | None = None,
    ) -> None:
        """初始化单个并行混合阶段。

        参数：
            channels (int): 本阶段通道数（256 或 512）。
            pool (int): 跨通道注意力池化 bin 数（`1` 为严格因果，`16/4` 为全局）。
            drop_rates (list[float]): 两层 Mamba3 的 DropPath 概率列表。
            downsample (bool): 是否在阶段末尾执行步长 2 因果下采样并通道翻倍。
            pre_ln (bool): 是否在 Mamba3 投影前挂载 `LayerNorm`（对应 133 vs 125 keys）。
            mamba_factory (Callable[[int], nn.Module] | None): 可选 Mamba3 替身工厂（仅供 CPU 单测）。

        返回：
            None
        """
        super().__init__()
        self.cnn_branch = CNNBranch(channels, norm_layer=ChannelLayerNorm1d)
        self.pre_norms = nn.ModuleList([
            nn.LayerNorm(channels) if pre_ln else nn.Identity() for _ in range(2)
        ])
        make_mamba = (
            (
                lambda ch: Mamba3(
                    d_model=ch,
                    d_state=128,
                    expand=2,
                    headdim=64,
                    ngroups=1,
                    is_outproj_norm=True,
                    rope_fraction=1.0,
                    is_mimo=False,
                    chunk_size=64,
                    use_D=True,
                )
            )
            if mamba_factory is None
            else mamba_factory
        )
        self.mamba_blocks = nn.ModuleList([make_mamba(channels) for _ in range(2)])
        self.droppaths = nn.ModuleList([
            DropPath(rate) if rate > 0.0 else nn.Identity() for rate in drop_rates
        ])
        self.crosschannelattention: CrossChannelAttention | PrefixOneCrossChannelAttention = (
            PrefixOneCrossChannelAttention(channels, groups=32)
            if pool == 1
            else CrossChannelAttention(channels, groups=32, k=pool)
        )
        self.do_downsample = downsample
        if downsample:
            self.cnn_down = CNNDown(channels, norm_layer=ChannelLayerNorm1d)
            self.mamba_down = CNNDown(channels, norm_layer=ChannelLayerNorm1d)
        else:
            self.norm_cnn = ChannelLayerNorm1d(channels)
            self.norm_mamba = ChannelLayerNorm1d(channels)

    def forward(
        self,
        cnn: torch.Tensor,
        mamba: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """执行双分支并行特征变换与跨通道交互融合。"""
        cnn = self.cnn_branch(cnn)
        mamba = mamba.transpose(1, 2)
        for norm, block, drop in zip(self.pre_norms, self.mamba_blocks, self.droppaths):
            delta, _ = block(norm(mamba))
            mamba = mamba + drop(delta)
        cnn, mamba = self.crosschannelattention(cnn, mamba.transpose(1, 2))
        if self.do_downsample:
            return self.cnn_down(cnn), self.mamba_down(mamba)
        return self.norm_cnn(cnn), self.norm_mamba(mamba)

    def step(
        self,
        cnn: torch.Tensor,
        mamba: torch.Tensor,
        state: StageStreamState | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, StageStreamState]:
        """在 1/1 因果模式下执行单步并行推理并更新强类型 `StageStreamState`。

        使用时机：
            由 `CountMambaCNN.Model.step()` 按阶段依次调用。

        参数：
            cnn (torch.Tensor): 当前步 CNN 分支特征 `(B, C)`。
            mamba (torch.Tensor): 当前步 Mamba3 分支特征 `(B, C)`。
            state (StageStreamState | None): 本阶段流状态；首步传入 `None`。

        返回：
            tuple[torch.Tensor | None, torch.Tensor | None, StageStreamState]:
                `(输出 CNN 特征或 None, 输出 Mamba 特征或 None, 更新后的 state)`。
        """
        if state is None:
            state = StageStreamState(
                mamba=[
                    cast(_MambaStepBlock, block).allocate_step_cache(cnn.shape[0])
                    for block in self.mamba_blocks
                ],
            )
        cnn, state.cnn = cnn_step(self.cnn_branch, cnn, state.cnn)
        for idx, block in enumerate(self.mamba_blocks):
            delta, state.mamba[idx] = cast(_MambaStepBlock, block).step(
                self.pre_norms[idx](mamba),
                state.mamba[idx],
            )
            mamba = mamba + delta
        cnn, mamba, state.attention = self.crosschannelattention.step(cnn, mamba, state.attention)
        if self.do_downsample:
            cnn, state.down[0] = conv_step(self.cnn_down.conv, cnn, state.down[0])
            mamba, state.down[1] = conv_step(self.mamba_down.conv, mamba, state.down[1])
            emit = state.index % 2 == 0
            state.index += 1
            if not emit:
                return None, None, state
            return (
                self.cnn_down.bn(cnn.unsqueeze(-1)).squeeze(-1),
                self.mamba_down.bn(mamba.unsqueeze(-1)).squeeze(-1),
                state,
            )
        return (
            self.norm_cnn(cnn.unsqueeze(-1)).squeeze(-1),
            self.norm_mamba(mamba.unsqueeze(-1)).squeeze(-1),
            state,
        )


class _MambaStepBlock(Protocol):
    """流式 Mamba3 块最小结构协议（供 `ParallelBlock.step` 静态类型收窄，兼容替身块）。"""

    def allocate_step_cache(self, batch_size: int) -> Any:
        """按批次大小分配单步递推缓存。"""
        ...

    def step(self, u_t: torch.Tensor, state: Any) -> tuple[torch.Tensor, Any]:
        """消费一个时间步，返回 `(输出, 更新后的缓存)`。"""
        ...


class Model(nn.Module):
    """CountMambaCNN 主模型（`8192 x rows -> 256 x 1024 -> 512 x 512 -> 分类`）。

    使用时机：
        由统一引擎通过 `model.get_model_class("CountMambaCNN")` 按显式元数据实例化。
        同时兼容 **ATOM18**（18 行）与旧版 17 行权重、`count_pre_ln`（133 vs 125 keys）
        与 `count_attention_pools`（`16,4` 全局 vs `1,1` 严格因果流式）开关。
    """

    prefix_supervision_samples: int = PREFIX_SUPERVISION_SAMPLES
    pos_embed: torch.Tensor

    def __init__(
        self,
        num_class: int,
        seq_len: int = MAX_SEQ_LEN,
        num_channels: int = 18,
        wtcm_num_rows: int | None = None,
        count_attention_pools: str | tuple[int, int] = (16, 4),
        count_pre_ln: bool = False,
        dropout: float = 0.1,
        droppath: float = 0.2,
        early_stage: bool = True,
        prefix_mask_mode: str = "padding",
        num_tabs: int = 1,
        *,
        mamba_factory: Callable[[int], nn.Module] | None = None,
    ) -> None:
        """初始化 CountMambaCNN 宏观结构。

        参数：
            num_class (int): 目标分类类别总数（如闭集 95），必须 `>= 1`。
            seq_len (int): 最大输入时间列数（`1 <= seq_len <= 8192`，默认 `8192`）。
            num_channels (int): `DatasetMetadata` 提供的输入特征行数（未指定 `wtcm_num_rows` 时采用）。
            wtcm_num_rows (int | None): 显式指定输入行数（18=ATOM18，17=旧版；优先级高于 `num_channels`）。
            count_attention_pools (str | tuple[int, int]): 两阶段注意力池化 bins（`(16, 4)` 或 `(1, 1)`）。
            count_pre_ln (bool): 是否在 Mamba3 输入前启用 Pre-LayerNorm（`True`=133 keys，`False`=125 keys）。
            dropout (float): 分类头 Dropout 概率，默认 `0.1`。
            droppath (float): Mamba3 残差分支线性递增 DropPath 上界，默认 `0.2`。
            early_stage (bool): 训练期是否输出 3D 逐时间步 logits 并由 `ModelHooks` 接入 K50 前缀监督，默认 `True`。
            prefix_mask_mode (str): 非因果模式下 3D 前缀监督有效掩码策略（`'padding'` 委托引擎通用下采样，
                `'valid'` 返回模型输出有效掩码）；因果 `1,1` 模式始终返回严格因果有效掩码。
            num_tabs (int): 标签页数量（CountMambaCNN 仅支持单标签 `1`）。
            mamba_factory (Callable[[int], nn.Module] | None): 可选 Mamba3 替身工厂（仅供 CPU 单测）。

        返回：
            None
        """
        super().__init__()
        if num_tabs != 1:
            raise ValueError("CountMambaCNN supports single-label classification only.")
        if num_class < 1:
            raise ValueError(f"num_class must be >= 1, got {num_class}.")
        if not (0 < seq_len <= MAX_SEQ_LEN):
            raise ValueError(f"CountMambaCNN requires 1 <= seq_len <= {MAX_SEQ_LEN}, got {seq_len}.")
        if prefix_mask_mode not in ("padding", "valid"):
            raise ValueError(
                f"CountMambaCNN prefix_mask_mode must be 'padding' or 'valid', got {prefix_mask_mode!r}."
            )

        self.num_class = num_class
        self.max_input_length = seq_len
        self.attention_pools = _parse_attention_pools(count_attention_pools)
        self.causal = self.attention_pools == (1, 1)
        self.pre_ln = bool(count_pre_ln)
        self.input_rows = int(num_channels if wtcm_num_rows is None else wtcm_num_rows)
        self.early_stage = bool(early_stage)
        self.prefix_mask_mode = prefix_mask_mode

        # 严格保持 patch_embed / pos_embed / stages / head 键名结构不变
        self.patch_embed = CountStem(self.input_rows, causal=self.causal)
        positions = get_1d_sincos_pos_embed(
            STEM_DIM,
            (self.max_input_length + 7) // 8,
            cls_token=False,
        )
        self.register_buffer("pos_embed", torch.from_numpy(positions).float().unsqueeze(0))

        rates = torch.linspace(0, droppath, 4).tolist()
        self.stages = nn.ModuleList([
            ParallelBlock(
                STEM_DIM,
                self.attention_pools[0],
                rates[:2],
                downsample=True,
                pre_ln=self.pre_ln,
                mamba_factory=mamba_factory,
            ),
            ParallelBlock(
                STAGE2_DIM,
                self.attention_pools[1],
                rates[2:],
                downsample=False,
                pre_ln=self.pre_ln,
                mamba_factory=mamba_factory,
            ),
        ])
        self.head = FusionHead(STAGE2_DIM, num_class, dropout, norm_layer=ChannelLayerNorm1d)
        self._stream_state: StreamState | None = None

    def _compute_feature_mask(self, padding_mask: torch.Tensor, feature_count: int) -> torch.Tensor:
        """计算输出级布尔有效掩码 `(B, feature_count)`，供前向池化与 `output_valid_mask` 复用。"""
        lengths = padding_mask.gt(0).sum(dim=1)
        # 因果模式在 8, 24, 40, ... 发射；全局模式按零填充前缀槽位计数
        valid_count = (lengths // 8 + 1) // 2 if self.causal else (lengths + 15) // 16
        return torch.arange(feature_count, device=padding_mask.device).unsqueeze(0) < valid_count.unsqueeze(1)

    def output_valid_mask(self, padding_mask: torch.Tensor, feature_count: int) -> torch.Tensor | None:
        """为引擎 3D 前缀监督提供输出级有效掩码 `(B, feature_count)` 或委托通用下采样。

        使用时机：
            由 `engine.hooks.ModelHooks` 在 3D 前缀监督阶段调用。
            严格因果 `1,1` 模式或非因果 `prefix_mask_mode='valid'` 模式返回精确布尔有效掩码；
            非因果 `prefix_mask_mode='padding'` 模式返回 `None`，委托引擎回退至通用 `padding_mask` 下采样。

        参数：
            padding_mask (torch.Tensor): 输入级布尔/数值有效掩码，形状 `(B, L)`。
            feature_count (int): 下采样后的输出时间步长度。

        返回：
            torch.Tensor | None: 输出级布尔有效掩码 `(B, feature_count)`，或 `None`。
        """
        if not self.causal and self.prefix_mask_mode == "padding":
            return None
        return self._compute_feature_mask(padding_mask, feature_count)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        *,
        return_per_step: bool = False,
    ) -> torch.Tensor:
        """执行 CountMambaCNN 前向传播。

        使用时机：
            训练、验证与测试阶段由统一引擎调用。

        参数：
            x (torch.Tensor): 输入特征张量，形状 `(B, L, input_rows)`。
            padding_mask (torch.Tensor | None): 左侧对齐的非空前缀有效掩码 `(B, L)`；
                为 None 时默认全部有效。
            return_per_step (bool): 是否强制返回 3D 逐时间步 logits，默认 `False`。

        返回：
            torch.Tensor: 训练期（`early_stage=True`）或 `return_per_step=True` 返回
                `(B, L_out, num_class)`；常规评估返回 `(B, num_class)`。
        """
        if x.dim() != 3 or x.shape[2] != self.input_rows or not (0 < x.shape[1] <= self.max_input_length):
            raise ValueError(
                f"CountMambaCNN expects x=(B, L, {self.input_rows}) with 1 <= L <= {self.max_input_length}, "
                f"got {tuple(x.shape)}."
            )
        mask = (
            torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            if padding_mask is None
            else padding_mask
        )
        if mask.shape != x.shape[:2]:
            raise ValueError(
                f"CountMambaCNN expects mask shape {tuple(x.shape[:2])}, got {tuple(mask.shape)}."
            )

        valid = mask.gt(0)
        lengths = valid.sum(dim=1)
        expected = torch.arange(x.shape[1], device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        if not lengths.gt(0).all() or not torch.equal(valid, expected):
            raise ValueError("CountMambaCNN requires nonempty left-aligned prefix masks.")
        if self.causal and (lengths < 8).any():
            raise ValueError(
                "Causal forward needs at least 8 observed columns; step returns no prediction before then."
            )

        features = self.patch_embed(x.masked_fill(~valid.unsqueeze(-1), 0))
        cnn = features
        mamba = features + self.pos_embed[:, : features.shape[-1]].transpose(1, 2)
        for stage in self.stages:
            cnn, mamba = stage(cnn, mamba)
        feature_mask = self._compute_feature_mask(valid, cnn.shape[-1])
        return self.head(
            cnn,
            mamba,
            feature_mask,
            early_stage=(self.early_stage and self.training) or return_per_step,
        )

    def reset_step_cache(self) -> None:
        """清空默认流式推理状态缓存。"""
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
        """在严格因果 1/1 模式下消费新增 `(B, T, input_rows)` 列并返回流式预测曲线。

        使用时机：
            离线逐列/分块流式推理验证因果一致性与早期预测性能时调用。

        参数：
            x (torch.Tensor): 新增输入列 `(B, T, input_rows)`（须为 float32 且处于 eval 模式）。
            mask (torch.Tensor | None): 对应有效掩码 `(B, T)`；已结束样本不可恢复。
            state (StreamState | None): 显式外部 Streaming State 句柄（需同时设置 `return_state=True`）。
            return_state (bool): 是否返回更新后的外部状态句柄。

        返回：
            tuple: `(logits, confidences, positions)` 或 `(logits, confidences, positions, next_state)`。
        """
        if not self.causal:
            raise RuntimeError("step requires count_attention_pools=1,1.")
        if self.training:
            raise RuntimeError("step requires eval mode.")
        if (
            x.dtype != torch.float32
            or self.head.fc.weight.dtype != torch.float32
            or torch.is_autocast_enabled(x.device.type)
        ):
            raise RuntimeError("step currently requires FP32 model/input outside autocast.")
        if x.dim() != 3 or x.shape[-1] != self.input_rows:
            raise ValueError(f"step expects new columns shaped (B, T, {self.input_rows}).")
        if state is not None and not return_state:
            raise ValueError("Explicit state requires return_state=True.")

        current = state if return_state else self._stream_state
        if current is None:
            current = StreamState.initial(x, feature_dim=STAGE2_DIM, num_stages=len(self.stages))
        valid = current.validate_chunk(x, mask, max_input_length=self.max_input_length)

        logits_list: list[torch.Tensor] = []
        confidences: list[torch.Tensor] = []
        positions: list[int] = []
        for idx in range(x.shape[1]):
            observed = valid[:, idx]
            current.ended |= ~observed
            current.valid_columns += observed.long()
            current.columns += 1
            token, current.stem = self.patch_embed.step(
                x[:, idx].masked_fill(~observed.unsqueeze(-1), 0),
                current.stem,
            )
            if token is None:
                continue
            position = current.columns
            cnn: torch.Tensor | None = token
            mamba: torch.Tensor | None = token + self.pos_embed[:, position // 8 - 1]
            for stage_idx, stage in enumerate(self.stages):
                assert isinstance(stage, ParallelBlock)
                assert cnn is not None and mamba is not None
                cnn, mamba, current.stages[stage_idx] = stage.step(
                    cnn,
                    mamba,
                    current.stages[stage_idx],
                )
                if cnn is None or mamba is None:
                    break
            if cnn is None or mamba is None:
                continue
            feature = self.head.fuse(torch.cat((cnn, mamba), dim=1).unsqueeze(-1)).squeeze(-1)
            pooled, feature_count = current.accumulate_feature(feature, position)
            output = self.head.fc(pooled).masked_fill(feature_count.eq(0), 0)
            logits_list.append(output)
            conf = output.softmax(-1).max(-1).values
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
        """整条序列的严格因果 1/1 流式评测封装（自动重置缓存并前推整条序列）。

        使用时机：
            离线评测早期预测曲线（如 `incremental_inference.py`）时调用；
            仅当 `count_attention_pools=(1, 1)`（严格因果模式）时允许进入。

        参数：
            x (torch.Tensor): 完整输入序列 `(B, L, input_rows)`（须为 float32 且处于 eval 模式）。
            mask (torch.Tensor | None): 对应有效掩码 `(B, L)`；为 None 时默认全部有效。

        返回：
            tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
                `(logits, confidences, positions)` 三元组。
        """
        if not self.causal:
            raise RuntimeError("stream_forward requires count_attention_pools=1,1.")
        self.reset_step_cache()
        result = self.step(x, mask)
        return result[0], result[1], result[2]

"""CountMamba 自包含网络主定义。

遵循 ADR-0001（零跨模型导入、零顶层共享层依赖）与 ADR-0003（保留全部 60 个已有权重键名），
并通过 `engine.prefix_supervision` 复用通用 K50 前缀监督机制。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.hooks import normalize_classification_targets
from engine.prefix_supervision import compute_masked_prefix_loss, downsample_padding_mask
from model.CountMamba.backbone import Mamba2Block
from model.CountMamba.stem import (
    CausalCNN,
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
        `early_stage=True` 且处于训练态时返回 `(B, L_out, num_class)` 并由
        `compute_train_loss` 钩子自动接入通用 K50 前缀监督损失。
    """

    def __init__(
        self,
        num_class: int,
        seq_len: int = 2700,
        num_channels: int = 8,
        num_tabs: int = 1,
        early_stage: bool = True,
        label_smoothing: float = 0.0,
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
            label_smoothing (float): K50 前缀损失与训练损失的标签平滑系数，默认 `0.0`。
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
        self.label_smoothing = float(label_smoothing)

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
            num_patches = multi_tab_output_length(seq_len // 4)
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

        self._mamba_states: list[Any] | None = None
        self._history_feature: torch.Tensor | None = None
        self._patch_index = 0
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

    def compute_train_loss(
        self,
        outputs: torch.Tensor,
        labels: torch.Tensor,
        *,
        padding_mask: torch.Tensor,
        label_smoothing: float | None = None,
    ) -> torch.Tensor:
        """计算 CountMamba 训练损失：3D 序列输出自动复用通用 K50 有效掩码前缀损失。

        使用时机：
            由 `engine.hooks.ModelHooks.compute_train_loss` 自动分发调用。

        参数：
            outputs (torch.Tensor): 模型训练前向输出，`(B, L_out, C)` 或 `(B, C)`。
            labels (torch.Tensor): 真实标签；单标签 `(B,)` / `(B, 1)`，多标签 `(B, C)`。
            padding_mask (torch.Tensor): 输入级布尔有效掩码 `(B, L_in)`。
            label_smoothing (float | None): 可选外部标签平滑覆盖值；为 None 时使用构造默认值。

        返回：
            torch.Tensor: 可反向传播的标量训练损失张量。
        """
        smoothing = self.label_smoothing if label_smoothing is None else float(label_smoothing)
        if outputs.ndim == 3:
            valid_mask = downsample_padding_mask(padding_mask, outputs.shape[1])
            return compute_masked_prefix_loss(
                outputs,
                labels,
                valid_mask,
                num_samples=PREFIX_SUPERVISION_SAMPLES,
                num_tabs=self.num_tabs,
                label_smoothing=smoothing,
            )

        is_multitab = self.num_tabs > 1
        target = normalize_classification_targets(
            labels,
            device=outputs.device,
            is_multitab=is_multitab,
            label_smoothing=smoothing,
        )
        logits = outputs.float()
        if is_multitab:
            return F.multilabel_soft_margin_loss(logits, target)
        return F.cross_entropy(logits, target, label_smoothing=smoothing)

    def reset_step_cache(self) -> None:
        """重置单标签流式增量推理缓存。

        使用时机：
            开始一条新流量序列的 `step()` 推理前调用。

        参数：
            无

        返回：
            None
        """
        if self.num_tabs != 1:
            raise RuntimeError("CountMamba.step() only supports single-label models.")
        self.local_model.reset_step_cache()
        self._mamba_states = None
        self._history_feature = None
        self._patch_index = 0

    def _step_column(self, x_t: torch.Tensor) -> torch.Tensor | None:
        """接收单个原始 TAM 列并更新因果 CNN 与 Mamba2 流式状态。

        使用时机：
            内部辅助方法，由 `step()` 逐列调用。

        参数：
            x_t (torch.Tensor): 当前时刻列特征，形状 `(B, num_channels)`。

        返回：
            torch.Tensor | None: 凑齐新 patch 时返回 `(B, num_class)` logits，否则返回 `None`。
        """
        batch_size = x_t.shape[0]
        device = x_t.device

        col = self.patch_embed(x_t.unsqueeze(1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
        patch = self.local_model.step(col)
        if patch is None:
            return None

        if self._mamba_states is None:
            self._mamba_states = [blk.allocate_step_cache(batch_size) for blk in self.blocks]
            self._history_feature = torch.zeros(
                batch_size,
                patch.shape[-1],
                device=device,
                dtype=patch.dtype,
            )
            cls_x = (self.cls_token.squeeze(1) + self.pos_embed[:, 0, :]).expand(batch_size, -1)
            for idx, (blk, drop) in enumerate(zip(self.blocks, self.droppaths)):
                out, self._mamba_states[idx] = blk.step(cls_x, self._mamba_states[idx])
                cls_x = drop(out) + cls_x

        clip_index = min(self._patch_index, self.pos_embed.shape[1] - 2)
        patch = patch + self.pos_embed[:, 1 + clip_index, :]
        for idx, (blk, drop) in enumerate(zip(self.blocks, self.droppaths)):
            out, self._mamba_states[idx] = blk.step(patch, self._mamba_states[idx])
            patch = drop(out) + patch

        patch = self.fc_norm(patch.unsqueeze(1)).squeeze(1)
        assert self._history_feature is not None
        self._history_feature = (
            self._history_feature * self._patch_index + patch
        ) / (self._patch_index + 1)
        self._patch_index += 1
        return self.fc(self._history_feature)

    @torch.no_grad()
    def step(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
        """执行单标签流式增量推理（逐列输入，每 6 列输出一次预测与置信度）。

        使用时机：
            离线评测早期预测曲线时调用。

        参数：
            x (torch.Tensor): 原始 TAM 矩阵，形状 `(B, L, num_channels)`。
            mask (torch.Tensor): 有效位置布尔掩码，形状 `(B, L)`。

        返回：
            tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
                `(step_logits, step_confidences, step_positions)` 三元组。
        """
        stop_t = int(mask.sum(dim=1).long().max().item())
        if stop_t == 0:
            stop_t = x.shape[1]

        self.reset_step_cache()
        step_logits: list[torch.Tensor] = []
        step_confidences: list[torch.Tensor] = []
        step_positions: list[int] = []

        for t in range(stop_t):
            logits = self._step_column(x[:, t, :])
            if logits is None:
                continue
            step_positions.append(t + 1)
            step_logits.append(logits)
            step_confidences.append(torch.softmax(logits, dim=-1).max(dim=-1).values)

        return step_logits, step_confidences, step_positions

"""CountMambaCNN 双分支融合分类头（`FusionHead`）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_avg_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """在有效特征掩码上执行时间维加权平均池化：`(B, C, L) -> (B, C)`。

    使用时机：
        常规评估模式（`early_stage=False`）下由 `FusionHead.forward` 调用。

    参数：
        x (torch.Tensor): 融合特征张量，形状 `(B, C, L)`。
        mask (torch.Tensor): 布尔或浮点有效掩码，形状 `(B, L_mask)`。

    返回：
        torch.Tensor: 池化后的样本表征，形状 `(B, C)`。
    """
    m = F.adaptive_avg_pool1d(mask.unsqueeze(1).float(), x.shape[-1])
    denom = m.sum(dim=-1).clamp(min=1e-6)
    return (x * m).sum(dim=-1) / denom


class FusionHead(nn.Module):
    """拼接 CNN 与 Mamba3 分支并通过 1×1 卷积融合后执行分类预测。

    使用时机：
        作为 `CountMambaCNN.Model.head`，保持 `fuse.{0,1}.*` 与 `fc.*` 权重键名不变。
    """

    def __init__(
        self,
        channels: int,
        num_class: int,
        dropout: float = 0.1,
        norm_layer: type[nn.Module] = nn.BatchNorm1d,
    ) -> None:
        """初始化双分支融合卷积、归一化、Dropout 与线性分类器。

        参数：
            channels (int): 单分支通道数（融合输入为 `2 * channels`，输出为 `channels`）。
            num_class (int): 目标分类类别总数。
            dropout (float): 分类头 Dropout 概率，默认 `0.1`。
            norm_layer (type[nn.Module]): 归一化层类（CountMambaCNN 传入 `ChannelLayerNorm1d`）。

        返回：
            None
        """
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv1d(2 * channels, channels, kernel_size=1),
            norm_layer(channels),
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels, num_class)

    def forward(
        self,
        y_cnn: torch.Tensor,
        y_mamba: torch.Tensor,
        mask: torch.Tensor,
        early_stage: bool = False,
    ) -> torch.Tensor:
        """执行双分支融合与分类。

        使用时机：
            由 `CountMambaCNN.Model.forward` 调用。

        参数：
            y_cnn (torch.Tensor): CNN 分支特征，形状 `(B, C, L)`。
            y_mamba (torch.Tensor): Mamba3 分支特征，形状 `(B, C, L)`。
            mask (torch.Tensor): 输出级布尔有效掩码，形状 `(B, L)`。
            early_stage (bool): 为 `True` 时返回 3D 逐时间步 logits `(B, L, num_class)`；
                为 `False` 时返回掩码平均池化后的 2D logits `(B, num_class)`。

        返回：
            torch.Tensor: 分类 logits。
        """
        fused = self.fuse(torch.cat([y_cnn, y_mamba], dim=1))
        if early_stage:
            return self.fc(self.dropout(fused.transpose(1, 2)))
        pooled = masked_avg_pool(fused, mask)
        return self.fc(self.dropout(pooled))

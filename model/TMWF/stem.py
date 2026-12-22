"""TMWF 卷积特征提取主干（带填充池化的 DFNet 卷积块 + 线性投影）。

遵循 ADR-0001：作为 `model/TMWF/` 独立同级子模块，不跨模型共享。
与 DF 不同，TMWF 的 4 级 `MaxPool1d` 均使用 `padding=4`，使 30720 步输入精确压缩为 121 个 token。
"""
from __future__ import annotations

from typing import Type

import torch
from torch import nn

CONV_FILTER_CHANNELS: tuple[int, int, int, int] = (32, 64, 128, 256)
CONV_KERNEL_SIZE = 8
POOL_KERNEL_SIZE = 8
POOL_STRIDE = 4


class ConvBlock(nn.Module):
    """TMWF 专属双卷积 + 带填充池化 + Dropout 单元（首块 ELU，其余 ReLU）。

    使用时机：
        由 `Profiling` 顺序组装四阶段局部特征提取器时调用。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: Type[nn.Module],
        dropout: float,
    ) -> None:
        """初始化单个 TMWF 卷积块。

        参数：
            in_channels (int): 输入通道数。
            out_channels (int): 输出通道数。
            activation (Type[nn.Module]): 激活函数类（`nn.ELU` 或 `nn.ReLU`），需支持 `inplace=True`。
            dropout (float): 池化后的 Dropout 概率。

        返回：
            None
        """
        super().__init__()
        padding = CONV_KERNEL_SIZE // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, CONV_KERNEL_SIZE, padding=padding),
            nn.BatchNorm1d(out_channels),
            activation(inplace=True),
            nn.Conv1d(out_channels, out_channels, CONV_KERNEL_SIZE, padding=padding),
            nn.BatchNorm1d(out_channels),
            activation(inplace=True),
            nn.MaxPool1d(POOL_KERNEL_SIZE, POOL_STRIDE, padding=POOL_KERNEL_SIZE // 2),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行单块双卷积、带填充最大池化与 Dropout 变换。

        使用时机：
            由 `Profiling.conv` 顺序前向调用。

        参数：
            x (torch.Tensor): 形状 `(B, in_channels, L)` 的 1D 特征张量。

        返回：
            torch.Tensor: 形状 `(B, out_channels, L_out)` 的下采样特征张量。
        """
        return self.block(x)


class Profiling(nn.Module):
    """TMWF 四阶段局部卷积 + 线性/LayerNorm 投影模块，输出 `(B, 121, embed_dim)`。

    使用时机：
        由 `model.TMWF.model.Model` 将 30720 步原始方向序列压缩为 Transformer 输入序列。
    """

    def __init__(self, embed_dim: int, dropout: float) -> None:
        """初始化四阶段卷积特征提取器与 token 线性投影层。

        参数：
            embed_dim (int): 输出 token 特征维度（与末级卷积通道数 `256` 一致）。
            dropout (float): 各卷积块池化后的 Dropout 概率。

        返回：
            None
        """
        super().__init__()
        self.conv = nn.Sequential(
            ConvBlock(1, CONV_FILTER_CHANNELS[0], nn.ELU, dropout),
            ConvBlock(CONV_FILTER_CHANNELS[0], CONV_FILTER_CHANNELS[1], nn.ReLU, dropout),
            ConvBlock(CONV_FILTER_CHANNELS[1], CONV_FILTER_CHANNELS[2], nn.ReLU, dropout),
            ConvBlock(CONV_FILTER_CHANNELS[2], CONV_FILTER_CHANNELS[3], nn.ReLU, dropout),
        )
        self.proj = nn.Sequential(
            nn.Linear(CONV_FILTER_CHANNELS[3], embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将 `(B, 1, 30720)` 方向序列压缩并投影为 `(B, 121, embed_dim)` 特征序列。

        使用时机：
            由 `model.TMWF.model.Model.forward` 调用。

        参数：
            x (torch.Tensor): 通道在前的输入序列 `(B, 1, 30720)`。

        返回：
            torch.Tensor: 供 Transformer 编码器使用的 token 序列 `(B, 121, embed_dim)`。
        """
        features = self.conv(x).transpose(1, 2)  # (B, C, L) -> (B, L, C)
        return self.proj(features)

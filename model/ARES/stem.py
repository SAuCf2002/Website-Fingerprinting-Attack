"""ARES 局部特征提取主干（残差 1D 卷积块与四阶段 LocalProfiling）。

遵循 ADR-0001：作为 `model/ARES/` 的独立同级子模块，不跨模型共享。
"""
from __future__ import annotations

import torch
from torch import nn


class ConvBlock1d(nn.Module):
    """ARES 局部特征提取使用的双层同长 1D 残差卷积块。

    使用时机：
        由 `LocalProfiling` 顺序组装四阶段局部特征提取器时调用。
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        """初始化单个双层残差 1D 卷积块。

        参数：
            in_channels (int): 输入通道数。
            out_channels (int): 输出通道数。
            kernel_size (int): 两层 `padding='same'` 卷积的卷积核宽度。

        返回：
            None
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding="same"),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding="same"),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )
        if self.downsample is not None:
            # 沿用旧版 ARES 残差投影初始化：均值为 0、标准差 0.01 的正态分布
            nn.init.normal_(self.downsample.weight, mean=0.0, std=0.01)
        self.last_relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行双层 1D 卷积与残差相加，最后经 ReLU 激活输出。

        使用时机：
            由 `LocalProfiling.net` 顺序前向调用。

        参数：
            x (torch.Tensor): 形状 `(N, in_channels, L)` 的 1D 特征张量。

        返回：
            torch.Tensor: 形状 `(N, out_channels, L)` 的残差特征张量。
        """
        residual = x if self.downsample is None else self.downsample(x)
        return self.last_relu(self.net(x) + residual)


class LocalProfiling(nn.Module):
    """ARES 四阶段局部特征提取器（通道 1→32→64→128→256）。

    使用时机：
        由 `model.ARES.model.Model` 对 4 个切分后的 2500 步子段批量提取局部特征，
        每个子段经 4 次 `MaxPool1d(k=8, s=4)` 后压缩为 8 个 256 维 token。
    """

    def __init__(self) -> None:
        """初始化四阶段残差卷积 + 池化 + Dropout 主干。

        参数：
            无

        返回：
            None
        """
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock1d(1, 32, kernel_size=7),
            nn.MaxPool1d(kernel_size=8, stride=4),
            nn.Dropout(p=0.1),
            ConvBlock1d(32, 64, kernel_size=7),
            nn.MaxPool1d(kernel_size=8, stride=4),
            nn.Dropout(p=0.1),
            ConvBlock1d(64, 128, kernel_size=7),
            nn.MaxPool1d(kernel_size=8, stride=4),
            nn.Dropout(p=0.1),
            ConvBlock1d(128, 256, kernel_size=7),
            nn.MaxPool1d(kernel_size=8, stride=4),
            nn.Dropout(p=0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对分段后的 1D 流量子段执行四阶段局部特征提取与下采样。

        使用时机：
            由 `model.ARES.model.Model.forward` 在分段后调用。

        参数：
            x (torch.Tensor): 形状 `(B * 4, 1, 2500)` 的分段特征张量。

        返回：
            torch.Tensor: 形状 `(B * 4, 256, 8)` 的局部特征张量。
        """
        return self.net(x)

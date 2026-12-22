"""CountMambaCNN 因果步长下采样模块（仅保留实际使用的 `CNNDown`）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNDown(nn.Module):
    """左侧补零因果 1D 步长 2 下采样卷积，通道数翻倍（`C -> 2C`）。

    使用时机：
        作为 `ParallelBlock` 第一阶段末端的 `cnn_down` 与 `mamba_down`。
    """

    def __init__(
        self,
        channels: int,
        norm_layer: type[nn.Module] = nn.BatchNorm1d,
    ) -> None:
        """初始化因果下采样卷积与归一化层。

        参数：
            channels (int): 输入通道数（输出为 `2 * channels`）。
            norm_layer (type[nn.Module]): 归一化层类（CountMambaCNN 传入 `ChannelLayerNorm1d`）。

        返回：
            None
        """
        super().__init__()
        self.conv = nn.Conv1d(channels, 2 * channels, kernel_size=3, stride=2, padding=0)
        self.bn = norm_layer(2 * channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行因果下采样：`(B, C, L) -> (B, 2C, ceil(L / 2))`。

        使用时机：
            整段前向传播阶段由 `ParallelBlock.forward` 调用。

        参数：
            x (torch.Tensor): 形状 `(B, C, L)` 的输入特征。

        返回：
            torch.Tensor: 下采样并通道翻倍后的特征张量。
        """
        return self.bn(self.conv(F.pad(x, (2, 0))))

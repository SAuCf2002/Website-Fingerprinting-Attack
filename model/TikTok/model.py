"""TikTok 网站指纹模型自包含实现。

遵循 ADR-0001（零跨模型导入、单模型目录自包含）：与 DF 相同采用 4 阶段双卷积 +
BatchNorm + MaxPool1d + Dropout 主干与双 512 维全连接分类头，但独立作用于方向加权
时间戳序列 `dt = timestamp * sign(direction)`（`(B, 5000, 1)`）。
单标签与多标签场景共用同一输出头，由实验引擎根据 `num_tabs` 选择损失与指标。
"""
from __future__ import annotations

from typing import Type

import torch
from torch import nn

# TikTok 论文默认输入长度与四级卷积通道配置
SEQ_LEN = 5_000
FILTER_CHANNELS: tuple[int, int, int, int] = (32, 64, 128, 256)
KERNEL_SIZE = 8
POOL_SIZE = 8
POOL_STRIDE = 4
# 长度 5000 经 4 次 (conv padding=4 使每层长度+1, 再经 kernel=8/stride=4 池化) 后的最终时间维长度
LENGTH_AFTER_EXTRACTION = 18


class ConvBlock(nn.Module):
    """TikTok 的双卷积 + 池化特征提取单元；首块采用 ELU，其余块采用 ReLU。

    使用时机：
        由 `Model` 内部组装 `feature_extraction` 四阶段主干时调用。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
        activation: Type[nn.Module],
    ) -> None:
        """初始化单个 TikTok 卷积块。

        参数：
            in_channels (int): 输入通道数。
            out_channels (int): 本块两层 1D 卷积的输出通道数。
            dropout (float): 池化后的特征 Dropout 概率。
            activation (Type[nn.Module]): 激活函数类（`nn.ELU` 或 `nn.ReLU`），需支持 `inplace=True`。

        返回：
            None
        """
        super().__init__()
        # 与论文及旧版实现保持一致：kernel_size=8, padding=4（输出长度 = L + 1）
        padding = KERNEL_SIZE // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, KERNEL_SIZE, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            activation(inplace=True),
            nn.Conv1d(out_channels, out_channels, KERNEL_SIZE, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            activation(inplace=True),
            nn.MaxPool1d(POOL_SIZE, POOL_STRIDE),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行单块双卷积、池化与 Dropout 变换。

        使用时机：
            由 `feature_extraction` 顺序前向调用。

        参数：
            x (torch.Tensor): 形状为 `(B, in_channels, L)` 的 1D 特征张量。

        返回：
            torch.Tensor: 形状为 `(B, out_channels, L_out)` 的下采样特征张量。
        """
        return self.block(x)


def _build_feature_extraction() -> nn.Sequential:
    """构建 TikTok 四阶段 1D 卷积特征提取主干（通道 1→32→64→128→256）。"""
    return nn.Sequential(
        ConvBlock(1, FILTER_CHANNELS[0], 0.1, nn.ELU),
        ConvBlock(FILTER_CHANNELS[0], FILTER_CHANNELS[1], 0.1, nn.ReLU),
        ConvBlock(FILTER_CHANNELS[1], FILTER_CHANNELS[2], 0.1, nn.ReLU),
        ConvBlock(FILTER_CHANNELS[2], FILTER_CHANNELS[3], 0.1, nn.ReLU),
    )


class Model(nn.Module):
    """TikTok 方向加权时间戳网站指纹分类模型。

    使用时机：
        由统一实验引擎通过 `model.get_model_class("TikTok")` 按显式元数据维度实例化，
        用于 5000 步单通道方向加权时间戳序列（`(B, 5000, 1)`）的单标签或多标签分类。
    """

    def __init__(self, num_class: int, seq_len: int) -> None:
        """初始化 TikTok 特征提取主干与全连接分类头。

        参数：
            num_class (int): 目标分类类别总数（必须 >= 1）。
            seq_len (int): 输入序列长度，TikTok 固定要求 `5000`，传入其他长度将抛出 `ValueError`。

        返回：
            None
        """
        super().__init__()
        if num_class < 1:
            raise ValueError(f"num_class must be >= 1, got {num_class}.")
        if seq_len != SEQ_LEN:
            raise ValueError(f"TikTok requires seq_len={SEQ_LEN}, got {seq_len}.")

        self.num_class = num_class
        self.seq_len = seq_len
        self.feature_extraction = _build_feature_extraction()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(FILTER_CHANNELS[3] * LENGTH_AFTER_EXTRACTION, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.7),
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_class),
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行 TikTok 前向传播，将 `(B, 5000, 1)` 方向加权时间戳序列映射为 `(B, num_class)` logits。

        使用时机：
            训练、验证与测试阶段由统一实验引擎调用。

        参数：
            x (torch.Tensor): 输入方向加权时间戳特征张量，形状必须为 `(B, 5000, 1)`。
            padding_mask (torch.Tensor | None): 统一框架传入的填充掩码（TikTok 架构本身不使用，仅为接口对齐保留）。

        返回：
            torch.Tensor: 未经归一化的类别 logits，形状 `(B, num_class)`。
        """
        del padding_mask
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, 1):
            raise ValueError(
                f"TikTok expects input shape (B, {self.seq_len}, 1), got {tuple(x.shape)}."
            )
        # 将框架统一的 (B, L, C) 布局转置为 Conv1d 所需的 (B, C, L)
        features = self.feature_extraction(x.permute(0, 2, 1))
        return self.classifier(features)

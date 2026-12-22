"""Automated Website Fingerprinting (AWF) 自包含网络实现。

遵循 ADR-0001（单模型目录自包含、零跨模型共享层依赖）与论文标准 1D-CNN 架构：
输入端先经 Dropout(0.25)，再通过 3 层 `Conv1d(k=5, padding='valid', bias=False) + ReLU + MaxPool1d(4)`
提取局部方向特征，最后展平接入单层线性分类头（不含 BatchNorm）。
长度 3000 经 3 级有效卷积与步长 4 池化后精确收缩为 45（`3000→2996→749→745→186→182→45`），
单标签与多标签场景共用同一输出头，由实验引擎根据 `num_tabs` 选择损失与指标。
"""
from __future__ import annotations

import torch
from torch import nn

# AWF 论文固定输入长度与三阶段卷积配置
SEQ_LEN = 3_000
CONV_CHANNELS = 32
KERNEL_SIZE = 5
POOL_SIZE = 4
LENGTH_AFTER_EXTRACTION = 45
INPUT_DROPOUT = 0.25


def _build_feature_extraction() -> nn.Sequential:
    """构建 AWF 三阶段有效卷积 + 最大池化特征提取主干。"""
    return nn.Sequential(
        nn.Dropout(p=INPUT_DROPOUT),
        nn.Conv1d(1, CONV_CHANNELS, KERNEL_SIZE, padding="valid", bias=False),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(POOL_SIZE, padding=0),
        nn.Conv1d(CONV_CHANNELS, CONV_CHANNELS, KERNEL_SIZE, padding="valid", bias=False),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(POOL_SIZE, padding=0),
        nn.Conv1d(CONV_CHANNELS, CONV_CHANNELS, KERNEL_SIZE, padding="valid", bias=False),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(POOL_SIZE, padding=0),
    )


class Model(nn.Module):
    """Automated Website Fingerprinting (AWF) 分类模型。

    使用时机：
        由统一实验引擎通过 `model.get_model_class("AWF")` 按显式元数据维度实例化，
        用于 3000 步单通道方向序列（`(B, 3000, 1)`）的单标签或多标签网站指纹分类。
    """

    def __init__(self, num_class: int, seq_len: int) -> None:
        """初始化 AWF 特征提取主干与线性分类头。

        参数：
            num_class (int): 目标分类类别总数（必须 >= 1）。
            seq_len (int): 输入序列长度，AWF 固定要求 `3000`，传入其他长度将抛出 `ValueError`。

        返回：
            None
        """
        super().__init__()
        if num_class < 1:
            raise ValueError(f"num_class must be >= 1, got {num_class}.")
        if seq_len != SEQ_LEN:
            raise ValueError(f"AWF requires seq_len={SEQ_LEN}, got {seq_len}.")

        self.num_class = num_class
        self.seq_len = seq_len
        self.feature_extraction = _build_feature_extraction()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(CONV_CHANNELS * LENGTH_AFTER_EXTRACTION, num_class),
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行 AWF 前向传播，将 `(B, 3000, 1)` 方向序列映射为 `(B, num_class)` logits。

        使用时机：
            训练、验证与测试阶段由统一实验引擎调用。

        参数：
            x (torch.Tensor): 输入方向特征张量，形状必须为 `(B, 3000, 1)`。
            padding_mask (torch.Tensor | None): 统一框架传入的填充掩码（AWF 架构本身不使用，仅为接口对齐保留）。

        返回：
            torch.Tensor: 未经归一化的类别 logits，形状 `(B, num_class)`。
        """
        del padding_mask
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, 1):
            raise ValueError(
                f"AWF expects input shape (B, {self.seq_len}, 1), got {tuple(x.shape)}."
            )
        # 将框架统一的 (B, L, C) 布局转置为 Conv1d 所需的 (B, C, L)
        features = self.feature_extraction(x.permute(0, 2, 1))
        return self.classifier(features)

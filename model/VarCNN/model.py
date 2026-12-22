"""VarCNN (ResNet-18 风格双分支膨胀卷积) 自包含网络实现。

遵循 ADR-0001（零跨模型导入、单模型目录自包含）：
方向分支（通道 0）与时间间隔分支（通道 1）各自通过独立的 ResNet-18-1D 膨胀卷积编码器
（stem + 8 个 `DilatedBasic1D` 残差块 + 全局平均池化）得到 512 维表征，
拼接为 1024 维后经全连接分类头输出 `(B, num_class)` logits。
"""
from __future__ import annotations

import torch
from torch import nn

# VarCNN 论文默认输入长度、通道数与 ResNet-18-1D 膨胀卷积配置
SEQ_LEN = 5_000
NUM_CHANNELS = 2
STEM_OUT_CHANNELS = 64
BLOCK_CHANNELS: tuple[int, ...] = (64, 64, 128, 128, 256, 256, 512, 512)
BLOCK_STRIDES: tuple[int, ...] = (1, 1, 2, 1, 2, 1, 2, 1)
BLOCK_DILATIONS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (4, 8),
    (1, 2),
    (4, 8),
    (1, 2),
    (4, 8),
    (1, 2),
    (4, 8),
)
ENCODER_OUT_DIM = 512
CLASSIFIER_HIDDEN = 1024
CLASSIFIER_DROPOUT = 0.5


class DilatedBasic1D(nn.Module):
    """双层膨胀 1D 卷积残差块（stride 或通道数变化时使用 1x1 卷积对齐 shortcut）。

    使用时机：
        由 `Encoder` 顺序堆叠 8 层构成单分支 ResNet-18-1D 特征主干。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        dilations: tuple[int, int],
    ) -> None:
        """初始化单个膨胀残差块。

        参数：
            in_channels (int): 输入通道数。
            out_channels (int): 输出通道数。
            stride (int): 第一层卷积的时间维下采样步长。
            dilations (tuple[int, int]): 两层 3x1 卷积各自的膨胀系数 `(d1, d2)`。

        返回：
            None
        """
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=dilations[0],
            dilation=dilations[0],
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=dilations[1],
            dilation=dilations[1],
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行双层膨胀卷积残差前向计算。

        使用时机：
            由 `Encoder.blocks` 顺序前向调用。

        参数：
            x (torch.Tensor): 形状为 `(B, in_channels, L)` 的 1D 特征张量。

        返回：
            torch.Tensor: 残差融合并经 ReLU 激活后的张量 `(B, out_channels, L_out)`。
        """
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return torch.relu(out)


class Encoder(nn.Module):
    """单分支 ResNet-18-1D 膨胀卷积编码器（输出固定 512 维全局特征）。

    使用时机：
        由 `Model` 分别实例化为方向分支（`dir_encoder`）与时间间隔分支（`time_encoder`）。
    """

    def __init__(self) -> None:
        """初始化单通道 stem、8 层膨胀残差块与全局平均池化。

        参数：
            无

        返回：
            None
        """
        super().__init__()
        self.stem = nn.Sequential(
            nn.ConstantPad1d(3, 0),
            nn.Conv1d(1, STEM_OUT_CHANNELS, kernel_size=7, stride=2),
            nn.BatchNorm1d(STEM_OUT_CHANNELS),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        blocks: list[nn.Module] = []
        in_channels = STEM_OUT_CHANNELS
        for out_channels, stride, dilations in zip(
            BLOCK_CHANNELS, BLOCK_STRIDES, BLOCK_DILATIONS
        ):
            blocks.append(DilatedBasic1D(in_channels, out_channels, stride, dilations))
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将单通道时序 `(B, 1, L)` 编码为 `(B, 512)` 全局表征。

        使用时机：
            由 `Model.forward` 对方向通道与时间通道分别调用。

        参数：
            x (torch.Tensor): 单通道序列张量，形状 `(B, 1, L)`。

        返回：
            torch.Tensor: 展平后的 512 维特征向量 `(B, 512)`。
        """
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        return x.view(x.shape[0], -1)


class Model(nn.Module):
    """VarCNN 双分支方向+时间间隔网站指纹分类模型。

    使用时机：
        由统一实验引擎通过 `model.get_model_class("VarCNN")` 按显式元数据维度实例化，
        用于 5000 步双通道方向/时间间隔序列（`(B, 5000, 2)`）的单标签或多标签分类。
    """

    def __init__(self, num_class: int, seq_len: int) -> None:
        """初始化 VarCNN 双分支编码器与融合全连接分类头。

        参数：
            num_class (int): 目标分类类别总数（必须 >= 1）。
            seq_len (int): 输入序列长度，VarCNN 固定要求 `5000`，传入其他长度将抛出 `ValueError`。

        返回：
            None
        """
        super().__init__()
        if num_class < 1:
            raise ValueError(f"num_class must be >= 1, got {num_class}.")
        if seq_len != SEQ_LEN:
            raise ValueError(f"VarCNN requires seq_len={SEQ_LEN}, got {seq_len}.")

        self.num_class = num_class
        self.seq_len = seq_len
        self.dir_encoder = Encoder()
        self.time_encoder = Encoder()
        self.classifier = nn.Sequential(
            nn.Linear(ENCODER_OUT_DIM * 2, CLASSIFIER_HIDDEN),
            nn.BatchNorm1d(CLASSIFIER_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(p=CLASSIFIER_DROPOUT),
            nn.Linear(CLASSIFIER_HIDDEN, num_class),
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行 VarCNN 双分支前向传播，将 `(B, 5000, 2)` 映射为 `(B, num_class)` logits。

        使用时机：
            训练、验证与测试阶段由统一实验引擎调用。

        参数：
            x (torch.Tensor): 双通道输入特征张量，形状必须为 `(B, 5000, 2)`（通道 0 为方向，通道 1 为时间间隔）。
            padding_mask (torch.Tensor | None): 统一框架传入的填充掩码（VarCNN 架构本身不使用，仅为接口对齐保留）。

        返回：
            torch.Tensor: 未经归一化的类别 logits，形状 `(B, num_class)`。
        """
        del padding_mask
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, NUM_CHANNELS):
            raise ValueError(
                f"VarCNN expects input shape (B, {self.seq_len}, {NUM_CHANNELS}), "
                f"got {tuple(x.shape)}."
            )
        # 转置为 (B, 2, L)，拆分方向通道与时间间隔通道分别编码后拼接
        x_channels_first = x.permute(0, 2, 1)
        feat_dir = self.dir_encoder(x_channels_first[:, 0:1, :])
        feat_time = self.time_encoder(x_channels_first[:, 1:2, :])
        feat = torch.cat((feat_dir, feat_time), dim=1)
        return self.classifier(feat)

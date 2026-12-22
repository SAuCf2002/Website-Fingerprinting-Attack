"""CountMamba 位置编码、PatchEmbed 与局部卷积特征提取模块（零外部重型依赖）。

保留与旧版权重完全一致的属性命名（`patch_embed.proj`、`local_model.conv1..4`、
`local_model.bn1..4`），确保全部 60 个已有权重键名结构无损直载。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_1d_sincos_pos_embed(
    embed_dim: int,
    num_patches: int,
    cls_token: bool = False,
) -> np.ndarray:
    """生成 1D 正余弦位置编码数组（复现 CountMamba 原始实现）。

    使用时机：
        由 `CountMamba.Model._init_weights` 在初始化不可训练 `pos_embed` 时调用。

    参数：
        embed_dim (int): 位置编码通道维度，必须为偶数。
        num_patches (int): 时间 patch 数量（不含 CLS token）。
        cls_token (bool): 是否在序列最前方拼接一行全零 CLS 位置编码，默认 `False`。

    返回：
        np.ndarray: 形状为 `(num_patches + int(cls_token), embed_dim)` 的位置编码矩阵。
    """
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim must be even, got {embed_dim}.")
    grid = np.arange(num_patches, dtype=np.float32)
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0**omega)
    out = np.einsum("i,j->ij", grid, omega)
    pos_embed = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros((1, embed_dim)), pos_embed], axis=0)
    return pos_embed


def multi_tab_output_length(sequence_length: int) -> int:
    """计算多标签 `LocalProfiling` 按 4 等分并经四级 MaxPool1d 后的输出序列长度。

    使用时机：
        当 `num_tabs > 1` 时，由 `CountMamba.Model.__init__` 传入完整 `seq_len` 计算 `pos_embed` 长度。

    参数：
        sequence_length (int): 输入原始序列完整长度 `seq_len`（必须能被 4 整除）。

    返回：
        int: 按 4 等分后经 4 次 `MaxPool1d(kernel_size=8, stride=4)` 并重组后的时间步总数。
    """
    if sequence_length % 4 != 0:
        raise ValueError(f"sequence_length must be divisible by 4, got {sequence_length}.")
    segment_length = sequence_length // 4
    for _ in range(4):
        segment_length = math.floor((segment_length - 8) / 4 + 1)
    return segment_length * 4


class PatchEmbed(nn.Module):
    """2D 卷积 Patch 嵌入层：`(B, 1, C, L) -> (B, embed_dim, 1, L)`。

    使用时机：
        作为 `CountMamba.Model.patch_embed` 将 TAM 矩阵按列投影至 `embed_dim` 维空间。
    """

    def __init__(
        self,
        patch_size: tuple[int, int],
        in_chans: int = 1,
        embed_dim: int = 256,
    ) -> None:
        """初始化 Patch 嵌入卷积。

        参数：
            patch_size (tuple[int, int]): 卷积核高宽 `(wtcm_num_rows, 1)`。
            in_chans (int): 输入通道数，默认 `1`。
            embed_dim (int): 输出嵌入维度，默认 `256`。

        返回：
            None
        """
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行列级 2D 卷积嵌入。

        使用时机：
            在 `CountMamba.Model.forward` 与 `_step_column` 中调用。

        参数：
            x (torch.Tensor): 形状 `(B, 1, C, L)` 的输入张量。

        返回：
            torch.Tensor: 形状 `(B, embed_dim, 1, L)` 的嵌入张量。
        """
        return self.proj(x)


class CausalCNN(nn.Module):
    """单标签 CountMamba 因果 CNN 编码器（4 层因果卷积 + 2 次 MaxPool，约 6× 压缩）。

    使用时机：
        当 `num_tabs == 1` 时作为 `CountMamba.Model.local_model`，支持整段前向与逐列增量 `step()`。
    """

    def __init__(self, in_channels: int, mid_channel: int, kernel_size: int = 5) -> None:
        """初始化四层因果卷积与两次池化。

        参数：
            in_channels (int): 输入通道数（与 `embed_dim` 一致）。
            mid_channel (int): 卷积输出通道数（与 `embed_dim` 一致）。
            kernel_size (int): 因果卷积核大小，默认 `5`。

        返回：
            None
        """
        super().__init__()
        self.ks = kernel_size
        pad = kernel_size - 1

        self.conv1 = nn.Conv1d(in_channels, mid_channel, kernel_size=kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(mid_channel)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(in_channels, mid_channel, kernel_size=kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(mid_channel)
        self.relu2 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=3)
        self.drop1 = nn.Dropout(0.1)

        self.conv3 = nn.Conv1d(in_channels, mid_channel, kernel_size=kernel_size, padding=pad)
        self.bn3 = nn.BatchNorm1d(mid_channel)
        self.relu3 = nn.ReLU()

        self.conv4 = nn.Conv1d(in_channels, mid_channel, kernel_size=kernel_size, padding=pad)
        self.bn4 = nn.BatchNorm1d(mid_channel)
        self.relu4 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.drop2 = nn.Dropout(0.1)

        self._conv_caches: list[torch.Tensor] | None = None
        self._pool1_buf: list[torch.Tensor] = []
        self._pool2_buf: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行整段因果卷积与下采样：`(B, embed_dim, L) -> (B, L // 6, embed_dim)`。

        使用时机：
            训练与整段评估阶段由 `CountMamba.Model.forward` 调用。

        参数：
            x (torch.Tensor): 形状 `(B, embed_dim, L)` 的列嵌入序列。

        返回：
            torch.Tensor: 形状 `(B, L', embed_dim)` 的 patch 特征序列。
        """
        strip = self.ks - 1
        x = self.relu1(self.bn1(self.conv1(x)[:, :, :-strip]))
        x = self.relu2(self.bn2(self.conv2(x)[:, :, :-strip]))
        x = self.drop1(self.pool1(x))

        x = self.relu3(self.bn3(self.conv3(x)[:, :, :-strip]))
        x = self.relu4(self.bn4(self.conv4(x)[:, :, :-strip]))
        x = self.drop2(self.pool2(x))
        return x.transpose(1, 2)

    def reset_step_cache(self) -> None:
        """清空逐列增量推理缓存。

        使用时机：
            开始一条新流量序列的流式推理前调用。

        参数：
            无

        返回：
            None
        """
        self._conv_caches = None
        self._pool1_buf = []
        self._pool2_buf = []

    def _init_step_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        """按批次与设备初始化 4 层因果卷积的左侧定长零缓存。

        使用时机：
            内部辅助方法，由 `step()` 在首列到达时调用。

        参数：
            batch_size (int): 当前批次大小。
            device (torch.device): 缓存张量设备。
            dtype (torch.dtype): 缓存张量数据类型。

        返回：
            None
        """
        k1 = self.ks - 1
        in_ch = self.conv1.in_channels
        self._conv_caches = [
            torch.zeros(batch_size, in_ch, k1, device=device, dtype=dtype)
            for _ in range(4)
        ]

    def _causal_conv_step(
        self,
        x_t: torch.Tensor,
        idx: int,
        conv: nn.Conv1d,
        bn: nn.BatchNorm1d,
        relu: nn.ReLU,
    ) -> torch.Tensor:
        """对单层因果 Conv1d + BN + ReLU 执行单步滑窗卷积并原地更新对应缓存槽位。

        使用时机：
            内部辅助方法，由 `step()` 逐层调用。

        参数：
            x_t (torch.Tensor): 当前步输入，形状 `(B, C)`。
            idx (int): 该层在 `self._conv_caches` 中的索引（0~3）。
            conv (nn.Conv1d): 目标 1D 卷积层。
            bn (nn.BatchNorm1d): 对应批归一化层。
            relu (nn.ReLU): 对应激活层。

        返回：
            torch.Tensor: 当前步激活输出，形状 `(B, C_out)`。
        """
        assert self._conv_caches is not None
        window = torch.cat([self._conv_caches[idx], x_t.unsqueeze(-1)], dim=-1)
        self._conv_caches[idx] = window[:, :, 1:]
        # 用左侧缓存 + valid 卷积替代整段 padding+裁剪，数值上与 forward 严格等价
        out = F.conv1d(window, conv.weight, conv.bias).squeeze(-1)
        out = bn(out.unsqueeze(-1)).squeeze(-1)
        return relu(out)

    def step(self, x_t: torch.Tensor) -> torch.Tensor | None:
        """接收单个原始列 `(B, embed_dim)`，每凑齐 6 列输出 1 个 patch `(B, embed_dim)`。

        使用时机：
            由 `CountMamba.Model._step_column` 逐列流式推理时调用。

        参数：
            x_t (torch.Tensor): 当前时刻列嵌入张量，形状 `(B, embed_dim)`。

        返回：
            torch.Tensor | None: 若完成 6 列池化窗口则返回 `(B, embed_dim)`，否则返回 `None`。
        """
        if self._conv_caches is None:
            self._init_step_cache(x_t.shape[0], x_t.device, x_t.dtype)

        x = self._causal_conv_step(x_t, 0, self.conv1, self.bn1, self.relu1)
        x = self._causal_conv_step(x, 1, self.conv2, self.bn2, self.relu2)

        self._pool1_buf.append(x)
        if len(self._pool1_buf) < 3:
            return None
        x = torch.stack(self._pool1_buf, dim=0).amax(dim=0)
        self._pool1_buf = []

        x = self._causal_conv_step(x, 2, self.conv3, self.bn3, self.relu3)
        x = self._causal_conv_step(x, 3, self.conv4, self.bn4, self.relu4)

        self._pool2_buf.append(x)
        if len(self._pool2_buf) < 2:
            return None
        x = torch.stack(self._pool2_buf, dim=0).amax(dim=0)
        self._pool2_buf = []
        return x


class ConvBlock1d(nn.Module):
    """多标签局部编码器使用的残差 1D 卷积块。

    使用时机：
        仅在 `LocalProfiling` 内部构建四级多标签局部主干时调用。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        """初始化双层同维度 1D 卷积与可选 1×1 残差投影。

        参数：
            in_channels (int): 输入通道数。
            out_channels (int): 输出通道数。
            kernel_size (int): 卷积核大小。
            dilation (int): 空洞卷积系数，默认 `1`。

        返回：
            None
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding="same"),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation, padding="same"),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        )
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)
        self.last_relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行残差卷积前向传播。

        使用时机：
            由 `LocalProfiling` 顺序调用。

        参数：
            x (torch.Tensor): 形状 `(B, in_channels, L)` 的特征张量。

        返回：
            torch.Tensor: 形状 `(B, out_channels, L)` 的输出张量。
        """
        residual = x if self.downsample is None else self.downsample(x)
        return self.last_relu(self.net(x) + residual)


class LocalProfiling(nn.Module):
    """CountMamba 原始多标签局部特征提取器（按 4 段切分并局部滚动增强）。

    使用时机：
        当 `num_tabs > 1` 时作为 `CountMamba.Model.local_model`。
    """

    def __init__(self, in_channels: int, mid_channel: int) -> None:
        """初始化四段切分与四级残差卷积池化主干。

        参数：
            in_channels (int): 输入通道数。
            mid_channel (int): 最终输出通道数。

        返回：
            None
        """
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock1d(in_channels, 32, kernel_size=7),
            nn.MaxPool1d(kernel_size=8, stride=4),
            nn.Dropout(p=0.1),
            ConvBlock1d(32, 64, kernel_size=7),
            nn.MaxPool1d(kernel_size=8, stride=4),
            nn.Dropout(p=0.1),
            ConvBlock1d(64, 128, kernel_size=7),
            nn.MaxPool1d(kernel_size=8, stride=4),
            nn.Dropout(p=0.1),
            ConvBlock1d(128, mid_channel, kernel_size=7),
            nn.MaxPool1d(kernel_size=8, stride=4),
            nn.Dropout(p=0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行多标签分段局部特征提取。

        使用时机：
            多标签模式下由 `CountMamba.Model.forward` 调用。

        参数：
            x (torch.Tensor): 形状 `(B, in_channels, L)` 的特征张量（`L` 须被 4 整除）。

        返回：
            torch.Tensor: 形状 `(B, L_out, mid_channel)` 的局部特征序列。
        """
        if self.training:
            # 保留原始 CountMamba 训练期的随机循环平移增强（由当前 Torch RNG 控制）
            shift = int(torch.randint(x.shape[-1] // 4 + 1, (), device=x.device).item())
            x = torch.roll(x, shifts=shift, dims=-1)
        batch, channels, length = x.shape
        segments = 4
        if length % segments != 0:
            raise ValueError(f"LocalProfiling requires sequence length divisible by 4, got {length}.")
        part = length // segments
        # 等价于 Rearrange('b c (n p) -> (b n) c p', n=4)，避免额外依赖 einops
        x = x.reshape(batch, channels, segments, part).permute(0, 2, 1, 3).reshape(batch * segments, channels, part)
        x = self.net(x)
        out_ch, out_part = x.shape[1], x.shape[2]
        # 等价于 Rearrange('(b n) c p -> b c (n p)', n=4).permute(0, 2, 1)
        return (
            x.reshape(batch, segments, out_ch, out_part)
            .permute(0, 2, 1, 3)
            .reshape(batch, out_ch, segments * out_part)
            .permute(0, 2, 1)
        )

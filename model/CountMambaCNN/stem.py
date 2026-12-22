"""CountMambaCNN 位置编码与 x8 因果下采样 Stem 模块。

严格保留 `CountStem.proj = PatchEmbed(...)`（内部为 `self.proj = nn.Conv2d(...)`）的
双层嵌套结构，以确保现有 checkpoint 中 `patch_embed.proj.proj.{weight,bias}` 键名无损直载。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.CountMambaCNN.cnn import ChannelLayerNorm1d, conv_step


def get_1d_sincos_pos_embed(
    embed_dim: int,
    num_patches: int,
    cls_token: bool = False,
) -> np.ndarray:
    """生成 1D 正余弦位置编码数组。

    使用时机：
        由 `CountMambaCNN.Model.__init__` 构造 `pos_embed` 缓冲区时调用。

    参数：
        embed_dim (int): 位置编码维度，必须为偶数。
        num_patches (int): patch 数量（不含 CLS token）。
        cls_token (bool): 是否在开头拼接全零 CLS 行，默认 `False`。

    返回：
        np.ndarray: 形状 `(num_patches + int(cls_token), embed_dim)` 的位置编码数组。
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


class PatchEmbed(nn.Module):
    """2D 卷积 Patch 嵌入层（保留 `proj` 属性以维持 `patch_embed.proj.proj.*` 键名）。

    使用时机：
        仅由 `CountStem` 内部持有。
    """

    def __init__(
        self,
        patch_size: tuple[int, int],
        in_chans: int = 1,
        embed_dim: int = 256,
    ) -> None:
        """初始化列投影 2D 卷积。

        参数：
            patch_size (tuple[int, int]): 卷积核高宽 `(wtcm_num_rows, 1)`。
            in_chans (int): 输入通道数，默认 `1`。
            embed_dim (int): 输出维度，默认 `256`。

        返回：
            None
        """
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行列投影：`(B, 1, rows, L) -> (B, embed_dim, 1, L)`。"""
        return self.proj(x)


class CausalCNN(nn.Module):
    """Stem 内部四层 k=5 因果卷积 + 两次最大池化（x4 后 x2）。

    使用时机：
        由 `CountStem` 直接实例化，内部使用 `ChannelLayerNorm1d`。
    """

    def __init__(
        self,
        in_channels: int,
        mid_channel: int,
        kernel_size: int = 5,
    ) -> None:
        """初始化四层因果卷积、归一化与池化层。

        参数：
            in_channels (int): 输入通道数。
            mid_channel (int): 输出通道数。
            kernel_size (int): 因果卷积核大小，默认 `5`。

        返回：
            None
        """
        super().__init__()
        self.ks = kernel_size
        pad = kernel_size - 1

        self.conv1 = nn.Conv1d(in_channels, mid_channel, kernel_size=kernel_size, padding=pad)
        self.bn1 = ChannelLayerNorm1d(mid_channel)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(in_channels, mid_channel, kernel_size=kernel_size, padding=pad)
        self.bn2 = ChannelLayerNorm1d(mid_channel)
        self.relu2 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=4)
        self.drop1 = nn.Dropout(0.1)

        self.conv3 = nn.Conv1d(in_channels, mid_channel, kernel_size=kernel_size, padding=pad)
        self.bn3 = ChannelLayerNorm1d(mid_channel)
        self.relu3 = nn.ReLU()

        self.conv4 = nn.Conv1d(in_channels, mid_channel, kernel_size=kernel_size, padding=pad)
        self.bn4 = ChannelLayerNorm1d(mid_channel)
        self.relu4 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.drop2 = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行整段 Stem 局部卷积：`(B, 256, L) -> (B, L // 8, 256)`。"""
        strip = self.ks - 1
        x = self.relu1(self.bn1(self.conv1(x)[:, :, :-strip]))
        x = self.relu2(self.bn2(self.conv2(x)[:, :, :-strip]))
        x = self.drop1(self.pool1(x))

        x = self.relu3(self.bn3(self.conv3(x)[:, :, :-strip]))
        x = self.relu4(self.bn4(self.conv4(x)[:, :, :-strip]))
        x = self.drop2(self.pool2(x))
        return x.transpose(1, 2)


@dataclass
class StemStreamState:
    """`CountStem` 的流式因果卷积与两级池化窗口缓存状态。

    使用时机：
        由 `CountStem.step()` 内部创建与更新，避免使用无类型字符串键字典。
    """

    conv: list[torch.Tensor | None] = field(default_factory=lambda: [None, None, None, None])
    pool1: list[torch.Tensor] = field(default_factory=list)
    pool2: list[torch.Tensor] = field(default_factory=list)


class CountStem(nn.Module):
    """CountMamba 风格 x8 因果下采样 Stem（兼容 18 行 ATOM18 与 17 行旧版权重）。

    使用时机：
        作为 `CountMambaCNN.Model.patch_embed`，将 `(B, L, rows)` 压缩为 `(B, 256, L // 8)`。
    """

    def __init__(self, rows: int, causal: bool = False) -> None:
        """初始化 Stem 投影层与四层因果卷积。

        参数：
            rows (int): 输入特征行数（ATOM18 为 `18`，旧版为 `17`）。
            causal (bool): 为 `True` 时仅消费完整 8 列窗口；为 `False` 时在尾部零填充对齐。

        返回：
            None
        """
        super().__init__()
        self.causal = causal
        # 严格保留 proj.proj 嵌套层级以匹配 checkpoint 键 patch_embed.proj.proj.{weight,bias}
        self.proj = PatchEmbed((rows, 1), embed_dim=256)
        self.local_model = CausalCNN(256, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行 Stem 整段前向传播：`(B, L, rows) -> (B, 256, L_stem)`。

        使用时机：
            由 `CountMambaCNN.Model.forward` 调用。

        参数：
            x (torch.Tensor): 输入特征张量，形状 `(B, L, rows)`。

        返回：
            torch.Tensor: 下采样 8× 后的特征张量 `(B, 256, L_stem)`。
        """
        x = x.transpose(1, 2)
        if self.causal:
            x = x[..., : (x.shape[-1] // 8) * 8]
        else:
            x = F.pad(x, (0, (-x.shape[-1]) % 8))
        x = self.proj(x.unsqueeze(1)).squeeze(2)
        return self.local_model(x).transpose(1, 2)

    def step(
        self,
        x: torch.Tensor,
        state: StemStreamState | None,
    ) -> tuple[torch.Tensor | None, StemStreamState]:
        """消费单列 `(B, rows)`，每满 8 列发射一个 `(B, 256)` Stem token。

        使用时机：
            1/1 因果流式模式下由 `CountMambaCNN.Model.step` 逐列调用。

        参数：
            x (torch.Tensor): 当前列特征 `(B, rows)`。
            state (StemStreamState | None): Stem 流式缓存状态；首列传入 `None`。

        返回：
            tuple[torch.Tensor | None, StemStreamState]: `(可选 token (B, 256), 更新后的 state)`。
        """
        if state is None:
            state = StemStreamState()
        x = self.proj(x[:, None, :, None]).squeeze(-1).squeeze(-1)
        local = self.local_model
        for idx in range(2):
            x, state.conv[idx] = conv_step(getattr(local, f"conv{idx + 1}"), x, state.conv[idx])
            x = F.relu(getattr(local, f"bn{idx + 1}")(x.unsqueeze(-1))).squeeze(-1)
        state.pool1.append(x)
        if len(state.pool1) < 4:
            return None, state
        x = torch.stack(state.pool1, -1).amax(-1)
        state.pool1 = []
        for idx in range(2, 4):
            x, state.conv[idx] = conv_step(getattr(local, f"conv{idx + 1}"), x, state.conv[idx])
            x = F.relu(getattr(local, f"bn{idx + 1}")(x.unsqueeze(-1))).squeeze(-1)
        state.pool2.append(x)
        if len(state.pool2) < 2:
            return None, state
        x = torch.stack(state.pool2, -1).amax(-1)
        state.pool2 = []
        return x, state

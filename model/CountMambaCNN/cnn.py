"""CountMambaCNN 因果 CNN 分支与通道层归一化模块（自包含实现，零跨模型依赖）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelLayerNorm1d(nn.LayerNorm):
    """对每个时间步独立沿通道维执行 LayerNorm，不跨时间维聚合统计量。

    使用时机：
        作为 `CountMambaCNN` 的因果归一化层（替代依赖 batch/时间统计的 BatchNorm1d）。
    """

    def __init__(self, channels: int) -> None:
        """初始化通道层归一化。

        参数：
            channels (int): 输入张量 `(B, C, L)` 的通道数 `C`。

        返回：
            None
        """
        super().__init__(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对 `(B, C, L)` 张量沿通道维归一化。

        使用时机：
            由 stem、CNN 分支、下采样与分类头调用。

        参数：
            x (torch.Tensor): 3D 特征张量，形状 `(B, C, L)`。

        返回：
            torch.Tensor: 与输入同形状的归一化张量。
        """
        if x.dim() != 3:
            raise ValueError(f"ChannelLayerNorm1d expects 3D input (B, C, L), got {tuple(x.shape)}.")
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


def conv_step(
    conv: nn.Conv1d,
    x: torch.Tensor,
    cache: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 dilation=1 的因果 1D 卷积执行单步推理并更新左侧定长缓存。

    使用时机：
        由 `CountStem.step`、`cnn_step` 与 `ParallelBlock.step` 在 1/1 因果流式模式下调用。

    参数：
        conv (nn.Conv1d): 目标 1D 卷积层（`padding=0`）。
        x (torch.Tensor): 当前时间步输入，形状 `(B, C_in)`。
        cache (torch.Tensor | None): 历史左侧窗口缓存 `(B, C_in, kernel_size - 1)`。

    返回：
        tuple[torch.Tensor, torch.Tensor]: `(当前步输出 (B, C_out), 更新后的缓存)`。
    """
    width = conv.kernel_size[0] - 1
    if cache is None:
        cache = x.new_zeros(x.shape[0], conv.in_channels, width)
    window = torch.cat((cache, x.unsqueeze(-1)), dim=-1)
    output = F.conv1d(window, conv.weight, conv.bias).squeeze(-1)
    next_cache = window[..., -width:] if width else window[..., :0]
    return output, next_cache


class CausalConv1d(nn.Module):
    """左侧补零因果 1D 卷积层（保持权重键名 `conv.{weight,bias}`）。

    使用时机：
        由 `CausalConvBlock1d` 内部组装残差因果卷积块时调用。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        """初始化因果卷积层。

        参数：
            in_channels (int): 输入通道数。
            out_channels (int): 输出通道数。
            kernel_size (int): 卷积核宽度。
            stride (int): 步长，默认 `1`。
            dilation (int): 空洞率，默认 `1`。

        返回：
            None
        """
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """在时间左侧补零后执行卷积：`(B, C_in, L) -> (B, C_out, L_out)`。

        使用时机：
            整段前向传播阶段由 `CausalConvBlock1d.forward` 调用。

        参数：
            x (torch.Tensor): 形状 `(B, C_in, L)` 的特征张量。

        返回：
            torch.Tensor: 因果卷积输出张量。
        """
        return self.conv(F.pad(x, (self.pad, 0)))


class CausalConvBlock1d(nn.Module):
    """双层因果卷积残差块（保持 `conv1/bn1/conv2/bn2/relu` 键名不变式）。

    使用时机：
        由 `CNNBranch` 堆叠构成 `CountMambaCNN` 的局部 CNN 分支。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        norm_layer: type[nn.Module] = ChannelLayerNorm1d,
    ) -> None:
        """初始化双层因果残差卷积块。

        参数：
            in_channels (int): 输入通道数。
            out_channels (int): 输出通道数。
            kernel_size (int): 卷积核宽度。
            stride (int): 首层卷积步长，默认 `1`。
            dilation (int): 空洞率，默认 `1`。
            norm_layer (type[nn.Module]): 归一化层类，默认 `ChannelLayerNorm1d`。

        返回：
            None
        """
        super().__init__()
        self.need_shortcut = in_channels != out_channels or stride > 1
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation)
        self.bn1 = norm_layer(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, stride=1, dilation=dilation)
        self.bn2 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1, stride=stride, padding=0)
            if self.need_shortcut
            else None
        )
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行双层因果卷积与残差相加。

        使用时机：
            由 `CNNBranch.forward` 顺序调用。

        参数：
            x (torch.Tensor): 形状 `(B, C_in, L)` 的特征张量。

        返回：
            torch.Tensor: 形状 `(B, C_out, L_out)` 的输出张量。
        """
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class CNNBranch(nn.Module):
    """两级残差因果 CNN 分支，末尾附带通道 LayerNorm。

    使用时机：
        作为 `ParallelBlock.cnn_branch` 与 Mamba3 分支并行提取局部时序特征。
    """

    def __init__(
        self,
        channels: int,
        norm_layer: type[nn.Module] = ChannelLayerNorm1d,
    ) -> None:
        """初始化两级 `CausalConvBlock1d` 与末端 `nn.LayerNorm`。

        参数：
            channels (int): 分支通道数（Stage 0 为 256，Stage 1 为 512）。
            norm_layer (type[nn.Module]): 块内归一化层类，默认 `ChannelLayerNorm1d`。

        返回：
            None
        """
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                CausalConvBlock1d(channels, channels, kernel_size=3, stride=1, norm_layer=norm_layer)
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行 CNN 分支整段前向传播：`(B, C, L) -> (B, C, L)`。

        使用时机：
            由 `ParallelBlock.forward` 调用。

        参数：
            x (torch.Tensor): 形状 `(B, C, L)` 的输入特征。

        返回：
            torch.Tensor: 形状 `(B, C, L)` 的输出特征。
        """
        x = self.blocks(x)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def cnn_step(
    branch: CNNBranch,
    x: torch.Tensor,
    caches: list[list[torch.Tensor | None]] | None,
) -> tuple[torch.Tensor, list[list[torch.Tensor | None]]]:
    """对 `CNNBranch` 执行显式状态的单步因果推理。

    使用时机：
        在 1/1 因果流式模式下由 `ParallelBlock.step` 调用。

    参数：
        branch (CNNBranch): 目标 CNN 分支实例。
        x (torch.Tensor): 当前步输入特征，形状 `(B, C)`。
        caches (list[list[torch.Tensor | None]] | None): 各残差块两层卷积的左侧缓存列表。

    返回：
        tuple[torch.Tensor, list[list[torch.Tensor | None]]]: `(当前步输出 (B, C), 更新后的 caches)`。
    """
    if caches is None:
        caches = [[None, None] for _ in branch.blocks]
    for block, cache in zip(branch.blocks, caches):
        assert isinstance(block, CausalConvBlock1d)
        residual = x
        x, cache[0] = conv_step(block.conv1.conv, x, cache[0])
        x = block.relu(block.bn1(x.unsqueeze(-1))).squeeze(-1)
        x, cache[1] = conv_step(block.conv2.conv, x, cache[1])
        x = block.bn2(x.unsqueeze(-1)).squeeze(-1)
        x = block.relu(x + residual)
    return branch.norm(x), caches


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

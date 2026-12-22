"""ARES Top-M 稀疏多头自注意力编码器（纯 PyTorch 实现，零 timm 依赖）。

遵循 ADR-0001 与架构守卫约束：内置轻量纯 PyTorch `DropPath` 与 `Mlp`（保留 `fc1`/`fc2`
属性名以兼容旧版权重结构），并采用 `nn.init.trunc_normal_` 替代 `timm.layers`。
"""
from __future__ import annotations

import torch
from torch import nn


class DropPath(nn.Module):
    """按样本随机丢弃残差分支（Stochastic Depth）的纯 PyTorch 实现。

    使用时机：
        由 `MHSABlock` 在注意力与前馈残差连接上调用；仅在训练模式下生效。
    """

    def __init__(self, drop_prob: float) -> None:
        """初始化 DropPath 丢弃概率。

        参数：
            drop_prob (float): 残差分支丢弃概率，需位于 `[0.0, 1.0)`。

        返回：
            None
        """
        super().__init__()
        if not (0.0 <= drop_prob < 1.0):
            raise ValueError(f"drop_prob must be in [0.0, 1.0), got {drop_prob}.")
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """在训练期按样本伯努利掩码缩放输入，评估期原样透传。

        使用时机：
            由 `MHSABlock.forward` 包裹注意力输出与 MLP 输出时调用。

        参数：
            x (torch.Tensor): 任意形状的残差分支输出张量（第 0 维为 batch）。

        返回：
            torch.Tensor: 经过随机路径丢弃与期望缩放后的同形状张量。
        """
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_mask = x.new_empty(shape).bernoulli_(keep_prob)
        random_mask.div_(keep_prob)
        return x * random_mask


class Mlp(nn.Module):
    """Transformer 前馈网络（两层线性变换 + GELU + Dropout）。

    使用时机：
        由 `MHSABlock` 作为多头自注意力后的逐位置前馈子层调用。
    """

    def __init__(self, in_features: int, hidden_features: int, drop: float) -> None:
        """初始化两层前馈网络（保持 `fc1`/`fc2` 命名与旧版一致）。

        参数：
            in_features (int): 输入与输出特征维度。
            hidden_features (int): 隐藏层扩展维度。
            drop (float): 两层线性变换后的 Dropout 概率。

        返回：
            None
        """
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行 `fc1 -> GELU -> drop1 -> fc2 -> drop2` 前馈变换。

        使用时机：
            由 `MHSABlock.forward` 调用。

        参数：
            x (torch.Tensor): 形状 `(B, T, in_features)` 的 token 序列。

        返回：
            torch.Tensor: 形状 `(B, T, in_features)` 的前馈输出张量。
        """
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class TopMAttention(nn.Module):
    """保留每行 Top-M 最大注意力分数的稀疏多头自注意力模块。

    使用时机：
        由 `MHSABlock` 调用，用于在 32 个局部流量 token 间聚焦最相关的前 `top_m` 个上下文位置。
    """

    def __init__(self, dim: int, num_heads: int, dropout: float, top_m: int) -> None:
        """初始化 Top-M 稀疏自注意力投影与参数初始化。

        参数：
            dim (int): 输入 token 特征维度，必须能被 `num_heads` 整除。
            num_heads (int): 多头注意力头数。
            dropout (float): 注意力权重与输出投影后的 Dropout 概率。
            top_m (int): 每个 query 保留的最大注意力键数量。

        返回：
            None
        """
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.top_m = top_m
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Sequential(nn.Softmax(dim=-1), nn.Dropout(dropout))
        self.proj_drop = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """对内部线性层采用截断正态初始化（std=0.02）并将偏置置零。"""
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """计算 Top-M 稀疏自注意力输出。

        使用时机：
            由 `MHSABlock.forward` 对 LayerNorm 后的 token 序列调用。

        参数：
            x (torch.Tensor): 形状 `(B, T, C)` 的输入 token 序列。

        返回：
            torch.Tensor: 形状 `(B, T, C)` 的注意力上下文聚合输出。
        """
        batch, tokens, channels = x.shape
        qkv = (
            self.qkv(x)
            .reshape(batch, tokens, 3, self.num_heads, channels // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        attention = (q @ k.transpose(-2, -1)) * self.scale
        # 仅保留每个 query 得分最高的 top_m 个位置，其余位置屏蔽为 -inf
        indices = torch.topk(attention, k=self.top_m, dim=-1, largest=True).indices
        mask = torch.zeros_like(attention).scatter_(-1, indices, 1.0)
        attention = torch.where(mask > 0, attention, torch.full_like(attention, float("-inf")))
        attention = self.attn_drop(attention)
        return self.proj_drop((attention @ v).transpose(1, 2).reshape(batch, tokens, channels))


class MHSABlock(nn.Module):
    """ARES 单层 Pre-LN Transformer 编码块（TopMAttention + DropPath + Mlp）。

    使用时机：
        由 `TopMMHSA` 堆叠多层构成全局上下文编码器。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        drop_path: float,
        top_m: int,
    ) -> None:
        """初始化单个 Pre-LN Top-M 注意力块。

        参数：
            embed_dim (int): token 嵌入维度。
            num_heads (int): 多头注意力头数。
            dim_feedforward (int): 前馈网络隐藏层维度。
            dropout (float): 注意力与前馈网络 Dropout 概率。
            drop_path (float): 残差分支随机丢弃（DropPath）概率。
            top_m (int): Top-M 稀疏保留数。

        返回：
            None
        """
        super().__init__()
        self.attn = TopMAttention(embed_dim, num_heads, dropout, top_m)
        self.drop_path = DropPath(drop_path)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = Mlp(
            in_features=embed_dim,
            hidden_features=dim_feedforward,
            drop=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行单层 Pre-LN 残差 Top-M 自注意力与前馈变换。

        使用时机：
            由 `TopMMHSA.forward` 逐层前向调用。

        参数：
            x (torch.Tensor): 形状 `(B, T, embed_dim)` 的 token 序列。

        返回：
            torch.Tensor: 形状 `(B, T, embed_dim)` 的编码后 token 序列。
        """
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class TopMMHSA(nn.Module):
    """多层堆叠的 ARES Top-M 多头自注意力编码器。

    使用时机：
        由 `model.ARES.model.Model` 在局部卷积特征拼接为 32 个 token 后调用。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        drop_path: float,
        top_m: int,
    ) -> None:
        """初始化 `num_layers` 层 `MHSABlock`。

        参数：
            embed_dim (int): token 嵌入维度。
            num_heads (int): 注意力头数。
            num_layers (int): 编码块堆叠层数。
            dim_feedforward (int): 前馈隐藏层维度。
            dropout (float): 注意力与前馈网络 Dropout 概率。
            drop_path (float): 残差分支随机丢弃（DropPath）概率。
            top_m (int): 每行保留的最大注意力数。

        返回：
            None
        """
        super().__init__()
        self.nets = nn.ModuleList(
            [
                MHSABlock(embed_dim, num_heads, dim_feedforward, dropout, drop_path, top_m)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
        """叠加可学习位置编码并依次通过全部 `MHSABlock`。

        使用时机：
            由 `model.ARES.model.Model.forward` 调用。

        参数：
            x (torch.Tensor): 局部特征拼接得到的 token 序列，形状 `(B, 32, embed_dim)`。
            pos_embed (torch.Tensor): 可广播的位置编码张量，形状 `(1, 32, embed_dim)`。

        返回：
            torch.Tensor: 全局上下文编码输出，形状 `(B, 32, embed_dim)`。
        """
        output = x + pos_embed
        for layer in self.nets:
            output = layer(output)
        return output

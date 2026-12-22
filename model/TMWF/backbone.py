"""TMWF DETR 风格 Transformer 编码器-解码器主干。

遵循 ADR-0001：作为 `model/TMWF/` 独立同级子模块，不跨模型共享。
解码器中的每个可学习 query 对应一个标签页槽位，输出 `(B, num_tabs, embed_dim)`。
"""
from __future__ import annotations

import torch
from torch import nn


class TransformerEncoderLayer(nn.Module):
    """TMWF Post-LN Transformer 编码层（位置编码仅注入 Q/K）。

    使用时机：
        由 `Transformer.encoder` 堆叠多层构成全局序列编码器。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        """初始化单个编码层。

        参数：
            embed_dim (int): token 嵌入维度。
            num_heads (int): 多头自注意力头数。
            dim_feedforward (int): 前馈隐藏层维度。
            dropout (float): 注意力与前馈 Dropout 概率。

        返回：
            None
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout, batch_first=True)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, src: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """执行单层带位置偏置的自注意力与前馈变换。

        使用时机：
            由 `Transformer.forward` 逐层调用。

        参数：
            src (torch.Tensor): 编码器 token 序列 `(B, L, embed_dim)`。
            pos (torch.Tensor): 位置编码 `(1, L, embed_dim)`。

        返回：
            torch.Tensor: 更新后的编码器表示 `(B, L, embed_dim)`。
        """
        src2 = self.self_attn(query=src + pos, key=src + pos, value=src)[0]
        src = self.norm1(src + self.dropout(src2))
        src2 = self.linear2(self.dropout(torch.relu(self.linear1(src))))
        return self.norm2(src + self.dropout(src2))


class TransformerDecoderLayer(nn.Module):
    """TMWF Post-LN Transformer 解码层（自注意力 + 跨注意力 + 前馈网络）。

    使用时机：
        由 `Transformer.decoder` 堆叠多层，用于从编码器记忆中按标签页 query 解码特征。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        """初始化单个解码层。

        参数：
            embed_dim (int): token 嵌入维度。
            num_heads (int): 多头注意力头数。
            dim_feedforward (int): 前馈隐藏层维度。
            dropout (float): 注意力与前馈 Dropout 概率。

        返回：
            None
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout, batch_first=True)
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout, batch_first=True)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        pos: torch.Tensor,
        query_pos: torch.Tensor,
    ) -> torch.Tensor:
        """执行单层解码器自注意力、编码器-解码器跨注意力与前馈变换。

        使用时机：
            由 `Transformer.forward` 逐层调用。

        参数：
            tgt (torch.Tensor): 解码器当前隐状态 `(B, num_queries, embed_dim)`。
            memory (torch.Tensor): 编码器最终记忆 `(B, L, embed_dim)`。
            pos (torch.Tensor): 编码器位置编码 `(1, L, embed_dim)`。
            query_pos (torch.Tensor): 扩展到 batch 维的 query 位置编码 `(B, num_queries, embed_dim)`。

        返回：
            torch.Tensor: 更新后的解码器表示 `(B, num_queries, embed_dim)`。
        """
        tgt2 = self.self_attn(query=tgt + query_pos, key=tgt + query_pos, value=tgt)[0]
        tgt = self.norm1(tgt + self.dropout(tgt2))
        tgt2 = self.multihead_attn(query=tgt + query_pos, key=memory + pos, value=memory)[0]
        tgt = self.norm2(tgt + self.dropout(tgt2))
        tgt2 = self.linear2(self.dropout(torch.relu(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout(tgt2))


class Transformer(nn.Module):
    """TMWF DETR 风格编码器-解码器主干（所有 2D+ 参数采用 Xavier Uniform 初始化）。

    使用时机：
        由 `model.TMWF.model.Model` 调用，对 `Profiling` 输出的 121 个 token 进行全局建模并按
        `num_tabs` 个 query 解码。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_feedforward: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dropout: float,
    ) -> None:
        """初始化编码器/解码器层栈并执行 Xavier 均匀初始化。

        参数：
            embed_dim (int): token 嵌入维度。
            num_heads (int): 多头注意力头数。
            dim_feedforward (int): 前馈隐藏层维度。
            num_encoder_layers (int): 编码层数量。
            num_decoder_layers (int): 解码层数量。
            dropout (float): 注意力与前馈 Dropout 概率。

        返回：
            None
        """
        super().__init__()
        self.encoder = nn.ModuleList(
            [
                TransformerEncoderLayer(embed_dim, num_heads, dim_feedforward, dropout)
                for _ in range(num_encoder_layers)
            ]
        )
        self.decoder = nn.ModuleList(
            [
                TransformerDecoderLayer(embed_dim, num_heads, dim_feedforward, dropout)
                for _ in range(num_decoder_layers)
            ]
        )
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(
        self,
        src: torch.Tensor,
        query_embed: torch.Tensor,
        pos_embed: torch.Tensor,
    ) -> torch.Tensor:
        """执行完整编码-解码前向计算。

        使用时机：
            由 `model.TMWF.model.Model.forward` 调用。

        参数：
            src (torch.Tensor): 局部卷积特征序列 `(B, L, embed_dim)`。
            query_embed (torch.Tensor): 可学习 query 位置编码 `(1, num_queries, embed_dim)`。
            pos_embed (torch.Tensor): 编码器位置编码 `(1, L, embed_dim)`。

        返回：
            torch.Tensor: 解码后的逐标签页特征 `(B, num_queries, embed_dim)`。
        """
        memory = src
        for layer in self.encoder:
            memory = layer(memory, pos_embed)
        # DETR 约定：解码器内容查询初始化为全零，位置区分由 query_embed 提供
        query_pos = query_embed.repeat(src.shape[0], 1, 1)
        tgt = torch.zeros_like(query_pos)
        for layer in self.decoder:
            tgt = layer(tgt, memory, pos_embed, query_pos)
        return tgt

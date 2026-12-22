"""TMWF (Transformer + DFNet, DETR 风格集合预测) 宏观网络编排模块。

遵循 ADR-0001：局部卷积与投影委托 `stem.py`（`Profiling`），DETR 风格编码器-解码器委托
`backbone.py`（`Transformer`）。解码器每个 query 独立预测一个标签页的类别 logits，
再沿 query 维做平均池化输出 `(B, num_class)`，与统一框架单/多标签损失及指标管线保持一致。
"""
from __future__ import annotations

import torch
from torch import nn

from model.TMWF.backbone import Transformer
from model.TMWF.stem import Profiling

# TMWF 论文固定输入长度与 Transformer 超参配置
SEQ_LEN = 30_720
EMBED_DIM = 256
NUM_HEADS = 8
DIM_FEEDFORWARD = EMBED_DIM * 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
DROPOUT = 0.1
# 长度 30720 经 4 级 Conv(k=8,pad=4)x2 + MaxPool(k=8,s=4,pad=4) 后的精确 token 数
EMBED_LEN = 121


class Model(nn.Module):
    """TMWF (Transformer + DFNet) 网站指纹分类模型。

    使用时机：
        由统一实验引擎通过 `model.get_model_class("TMWF")` 按显式元数据维度（含 `num_tabs`）实例化，
        用于 30720 步单通道方向序列（`(B, 30720, 1)`）的单标签或多标签网站指纹分类。
    """

    def __init__(self, num_class: int, seq_len: int, num_tabs: int) -> None:
        """初始化 TMWF 局部卷积主干、位置编码、Transformer 编码器-解码器与分类头。

        参数：
            num_class (int): 目标分类类别总数（必须 >= 1）。
            seq_len (int): 输入序列长度，TMWF 固定要求 `30720`，传入其他长度将抛出 `ValueError`。
            num_tabs (int): 标签页数量，同时作为解码器 query 槽位数（必须 >= 1）。

        返回：
            None
        """
        super().__init__()
        if num_class < 1:
            raise ValueError(f"num_class must be >= 1, got {num_class}.")
        if seq_len != SEQ_LEN:
            raise ValueError(f"TMWF requires seq_len={SEQ_LEN}, got {seq_len}.")
        if num_tabs < 1:
            raise ValueError(f"num_tabs must be >= 1, got {num_tabs}.")

        self.num_class = num_class
        self.seq_len = seq_len
        self.num_tabs = num_tabs
        self.profiling = Profiling(embed_dim=EMBED_DIM, dropout=DROPOUT)
        self.pos_embed = nn.Parameter(torch.empty(EMBED_LEN, EMBED_DIM))
        nn.init.normal_(self.pos_embed)
        self.query_pos_embed = nn.Parameter(torch.empty(num_tabs, EMBED_DIM))
        nn.init.normal_(self.query_pos_embed)
        # 保留 `blocks` 命名以与旧版 TMWF checkpoint 键名零重映射对齐
        self.blocks = Transformer(
            embed_dim=EMBED_DIM,
            num_heads=NUM_HEADS,
            dim_feedforward=DIM_FEEDFORWARD,
            num_encoder_layers=NUM_ENCODER_LAYERS,
            num_decoder_layers=NUM_DECODER_LAYERS,
            dropout=DROPOUT,
        )
        self.fc = nn.Linear(EMBED_DIM, num_class)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行 TMWF 前向传播，将 `(B, 30720, 1)` 映射为 `(B, num_class)` logits。

        使用时机：
            训练、验证与测试阶段由统一实验引擎调用。

        参数：
            x (torch.Tensor): 输入方向特征张量，形状必须为 `(B, 30720, 1)`。
            padding_mask (torch.Tensor | None): 统一框架传入的填充掩码（TMWF 架构本身不使用，仅为接口对齐保留）。

        返回：
            torch.Tensor: 对全部 query 预测做均值池化后的类别 logits，形状 `(B, num_class)`。
        """
        del padding_mask
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, 1):
            raise ValueError(
                f"TMWF expects input shape (B, {self.seq_len}, 1), got {tuple(x.shape)}."
            )
        features = self.profiling(x.permute(0, 2, 1))
        decoded = self.blocks(
            features,
            self.query_pos_embed.unsqueeze(0),
            self.pos_embed.unsqueeze(0),
        )
        logits = self.fc(decoded)  # (B, num_tabs, num_class)
        return logits.mean(dim=1)

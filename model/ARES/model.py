"""ARES (Trans-WF) 宏观网络编排模块。

遵循 ADR-0001：宏观结构由本模块编排，局部特征提取委托 `stem.py`（`LocalProfiling`），
Top-M 稀疏自注意力委托 `attention.py`（`TopMMHSA`），零跨模型及外部 `timm`/`einops` 依赖。
训练期对 10000 步序列施加 `[0, 2500]` 随机循环平移以增强分段边界鲁棒性；评估期关闭随机平移以保证确定性。
"""
from __future__ import annotations

import torch
from torch import nn

from model.ARES.attention import TopMMHSA
from model.ARES.stem import LocalProfiling

# ARES 论文固定输入长度、4 分段切分与 Top-M 注意力编码超参
SEQ_LEN = 10_000
NUM_SEGMENTS = 4
SEGMENT_LEN = SEQ_LEN // NUM_SEGMENTS
EMBED_DIM = 256
NUM_TOKENS = 32
NUM_HEADS = 8
NUM_LAYERS = 2
TOP_M = 20
ATTN_DROPOUT = 0.1
DROP_PATH = 0.1


def _divide_segments(x: torch.Tensor) -> torch.Tensor:
    """将 `(B, C, 4 * P)` 均分为 4 段并折叠至 batch 维 `(B * 4, C, P)`。"""
    batch_size, channels, seq_len = x.shape
    seg_len = seq_len // NUM_SEGMENTS
    return (
        x.reshape(batch_size, channels, NUM_SEGMENTS, seg_len)
        .permute(0, 2, 1, 3)
        .reshape(batch_size * NUM_SEGMENTS, channels, seg_len)
    )


def _combine_segments(x: torch.Tensor, batch_size: int) -> torch.Tensor:
    """将分段编码输出 `(B * 4, C, P_out)` 还原并拼接为 `(B, 4 * P_out, C)` token 序列。"""
    _, channels, out_seg_len = x.shape
    combined = (
        x.reshape(batch_size, NUM_SEGMENTS, channels, out_seg_len)
        .permute(0, 2, 1, 3)
        .reshape(batch_size, channels, NUM_SEGMENTS * out_seg_len)
    )
    return combined.permute(0, 2, 1)


class Model(nn.Module):
    """ARES (Trans-WF) 分段局部卷积 + Top-M 自注意力分类模型。

    使用时机：
        由统一实验引擎通过 `model.get_model_class("ARES")` 按显式元数据维度实例化，
        用于 10000 步单通道方向序列（`(B, 10000, 1)`）的单标签或多标签网站指纹分类。
    """

    def __init__(self, num_class: int, seq_len: int) -> None:
        """初始化 ARES 局部特征提取器、位置编码、Top-M 注意力编码器与线性分类头。

        参数：
            num_class (int): 目标分类类别总数（必须 >= 1）。
            seq_len (int): 输入序列长度，ARES 固定要求 `10000`，传入其他长度将抛出 `ValueError`。

        返回：
            None
        """
        super().__init__()
        if num_class < 1:
            raise ValueError(f"num_class must be >= 1, got {num_class}.")
        if seq_len != SEQ_LEN:
            raise ValueError(f"ARES requires seq_len={SEQ_LEN}, got {seq_len}.")

        self.num_class = num_class
        self.seq_len = seq_len
        self.profiling = LocalProfiling()
        self.pos_embed = nn.Parameter(torch.empty(NUM_TOKENS, EMBED_DIM))
        nn.init.normal_(self.pos_embed)
        self.topm_mhsa = TopMMHSA(
            embed_dim=EMBED_DIM,
            num_heads=NUM_HEADS,
            num_layers=NUM_LAYERS,
            dim_feedforward=EMBED_DIM * 4,
            dropout=ATTN_DROPOUT,
            drop_path=DROP_PATH,
            top_m=TOP_M,
        )
        # 保留 `mlp` 命名以与旧版 ARES checkpoint 键名零重映射对齐
        self.mlp = nn.Linear(EMBED_DIM, num_class)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行 ARES 前向传播，将 `(B, 10000, 1)` 方向序列映射为 `(B, num_class)` logits。

        使用时机：
            训练、验证与测试阶段由统一实验引擎调用。训练期自动施加随机循环平移，
            评估期保持严格确定性。

        参数：
            x (torch.Tensor): 输入方向特征张量，形状必须为 `(B, 10000, 1)`。
            padding_mask (torch.Tensor | None): 统一框架传入的填充掩码（ARES 架构本身不使用，仅为接口对齐保留）。

        返回：
            torch.Tensor: 未经归一化的类别 logits，形状 `(B, num_class)`。
        """
        del padding_mask
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, 1):
            raise ValueError(
                f"ARES expects input shape (B, {self.seq_len}, 1), got {tuple(x.shape)}."
            )

        batch_size = x.shape[0]
        x_channels_first = x.permute(0, 2, 1)
        if self.training:
            # 仅在训练期启用分段边界随机循环平移，且使用 PyTorch RNG 受全局种子控制
            sliding_size = int(torch.randint(0, SEGMENT_LEN + 1, (1,)).item())
            x_channels_first = torch.roll(x_channels_first, shifts=sliding_size, dims=-1)

        segments = _divide_segments(x_channels_first)
        profiled = self.profiling(segments)
        tokens = _combine_segments(profiled, batch_size)
        encoded = self.topm_mhsa(tokens, self.pos_embed.unsqueeze(0))
        return self.mlp(encoded.mean(dim=1))

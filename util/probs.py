"""将测试集预测概率与真实标签导出为 .npz 文件，供下游 PR/ROC/校准绘图脚本使用。"""
from __future__ import annotations

import os
import numpy as np
import torch


def dump_probs(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    num_tabs: int,
    dump_path: str | os.PathLike[str],
) -> None:
    """将模型输出 logits 转为概率并与二值/one-hot 标签一同保存到 `.npz` 文件。

    使用时机：
        测试阶段（`test()`）结束后，当需要持久化原始概率分布供后续 PR 曲线绘制、
        PR-AUC 汇总表或置信度阈值分析脚本复用时调用。

    参数：
        outputs (torch.Tensor): 模型输出的原始 logits，形状 `(N, num_classes)`。
        labels (torch.Tensor): 真实标签；单标签为 `(N,)` 或 `(N, 1)` 类别索引，
            多标签为 `(N, num_classes)` 二值矩阵。
        num_tabs (int): 标签页数量；`> 1` 使用 `sigmoid` 保留多标签矩阵，`= 1` 使用 `softmax` 并将标签转为 one-hot。
        dump_path (str | os.PathLike[str]): 目标 `.npz` 文件保存路径（父目录不存在时会自动创建）。

    返回：
        None: 无返回值；在 `dump_path` 写入包含 `probs` (`float32`) 和 `labels` (`int64`) 两个键的 `.npz` 文件。
    """
    if num_tabs > 1:
        probs = torch.sigmoid(outputs)
        labels_arr = labels
    else:
        probs = torch.nn.functional.softmax(outputs, dim=1)
        num_classes = outputs.shape[1]
        # 单标签统一转为 one-hot，保证单/多标签导出的 .npz 格式完全一致，方便下游脚本统一读取
        labels_flat = labels.flatten().long()
        labels_arr = torch.nn.functional.one_hot(labels_flat, num_classes=num_classes)

    probs_np = probs.detach().cpu().numpy().astype(np.float32)
    labels_np = labels_arr.detach().cpu().numpy().astype(np.int64)

    path = os.fspath(dump_path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez(path, probs=probs_np, labels=labels_np)
    print(f"[DumpProbs] Saved probabilities to {path}")

"""损失准则（Criterion）工厂：统一分发单标签、多标签及特殊模型的损失函数。"""
from __future__ import annotations

from typing import Any

import torch


def get_criterion(args: Any) -> torch.nn.Module:
    """根据模型类型、标签页数量与标签平滑配置创建对应的 PyTorch 损失函数实例。

    使用时机：
        训练/评估实验引擎（`exp_classification.py`）初始化阶段调用，获取本轮实验的主损失函数。

    参数：
        args (Any): 参数对象，需包含以下属性：
            - `model` (str): 模型名称（如 `'Holmes'`、`'STMWF'`、`'DF'`、`'CountMambaCNN'` 等）；
            - `num_tabs` (int): 标签页数（`1` 为单标签，`> 1` 为多标签）；
            - `use_label_smoothing` (bool): 单标签模式下是否启用标签平滑；
            - `label_smoothing` (float): 标签平滑系数（如 `0.05` 或 `0.1`）。

    返回：
        torch.nn.Module: 实例化后的损失函数对象：
            - `Holmes` -> `SupConLoss(temperature=0.1)`；
            - `STMWF` -> `BCEWithLogitsLoss()`；
            - 多标签 (`num_tabs > 1`) -> `MultiLabelSoftMarginLoss()`；
            - 单标签 -> `CrossEntropyLoss`（按需带 `label_smoothing`）。
    """
    if args.model == "Holmes":
        # 延迟导入 pytorch_metric_learning，避免非 Holmes 模型在精简环境中产生不必要依赖
        from pytorch_metric_learning import losses

        print("[Loss] Holmes uses SupConLoss (temperature=0.1)")
        return losses.SupConLoss(temperature=0.1)

    if args.model == "STMWF":
        print("[Loss] STMWF uses BCEWithLogitsLoss")
        return torch.nn.BCEWithLogitsLoss()

    if args.num_tabs > 1:
        criterion = torch.nn.MultiLabelSoftMarginLoss()
        if args.use_label_smoothing:
            print(f"[Loss] Multi-tab uses MultiLabelSoftMarginLoss (smoothing={args.label_smoothing})")
        else:
            print("[Loss] Multi-tab uses MultiLabelSoftMarginLoss")
        return criterion

    if args.use_label_smoothing:
        print(f"[Loss] Single-tab uses CrossEntropyLoss (label_smoothing={args.label_smoothing})")
        return torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    print("[Loss] Single-tab uses CrossEntropyLoss")
    return torch.nn.CrossEntropyLoss()

"""Loss criterion factory for unified single-label, multi-label, and specialized models."""
from __future__ import annotations

from typing import Any

import torch


def get_criterion(args: Any) -> torch.nn.Module:
    if args.model == "Holmes":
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

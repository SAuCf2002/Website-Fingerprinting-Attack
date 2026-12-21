"""Export predicted probabilities and ground-truth labels to compressed .npz files."""
from __future__ import annotations

import os
import numpy as np
import torch


def dump_probs(outputs: torch.Tensor, labels: torch.Tensor, num_tabs: int, dump_path: str | os.PathLike[str]) -> None:
    """Save test-set probabilities (float32) and binary/one-hot labels (int64) to .npz."""
    if num_tabs > 1:
        probs = torch.sigmoid(outputs)
        labels_arr = labels
    else:
        probs = torch.nn.functional.softmax(outputs, dim=1)
        num_classes = outputs.shape[1]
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

"""Dual-format checkpoint loader supporting raw OrderedDict and wrapper dict ('model')."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import os
import pickle
import re
from typing import Any

import torch


def unwrap_state_dict(checkpoint: Any) -> OrderedDict[str, torch.Tensor]:
    """Unwrap either a raw tensor state_dict or a wrapper dict containing a 'model' entry.

    Preserves all tensor dtypes (including float32 parameters and int64 buffers) and
    values without modification.
    """
    if not isinstance(checkpoint, Mapping) or len(checkpoint) == 0:
        raise ValueError(
            f"Expected a non-empty mapping checkpoint, got {type(checkpoint).__name__}."
        )

    if "model" in checkpoint and not isinstance(checkpoint["model"], torch.Tensor):
        candidate = checkpoint["model"]
        if not isinstance(candidate, Mapping) or len(candidate) == 0:
            raise ValueError(
                "Wrapper checkpoint 'model' entry must be a non-empty state_dict mapping."
            )
    else:
        candidate = checkpoint

    state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Invalid state_dict entry {key!r}: expected (str, torch.Tensor), "
                f"got ({type(key).__name__}, {type(value).__name__})."
            )
        state_dict[key] = value
    return state_dict


def load_checkpoint_state_dict(
    load_path: str | os.PathLike[str],
    map_location: str | torch.device = "cpu",
) -> OrderedDict[str, torch.Tensor]:
    """Load a checkpoint from disk and unwrap it into a pure OrderedDict state_dict."""
    path = os.fspath(load_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"[Error] Checkpoint not found: {path}")

    try:
        raw = torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError):
        raw = torch.load(path, map_location=map_location, weights_only=False)

    return unwrap_state_dict(raw)


def get_checkpoint_indicator(results_file: str | os.PathLike[str], num_tabs: int) -> float | None:
    """Parse the previously recorded best validation/test metric from test_results.txt."""
    path = os.fspath(results_file)
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as handle:
            content = handle.read()
        if num_tabs > 1:
            match = re.search(rf"AP@{num_tabs}[=:]\s*([\d.]+)", content, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                print(f"[EarlyStopping] Loaded previous best AP@{num_tabs}: {score:.4f}")
                return score
        else:
            match = re.search(r"F1[=:]\s*([\d.]+)", content, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                print(f"[EarlyStopping] Loaded previous best F1: {score:.4f}")
                return score
    except Exception:
        print("[Warning] Failed to parse previous best metric; starting from scratch.")
    return None


def resolve_checkpoint(
    args: Any,
    setting: str,
    map_location: str | torch.device = "cpu",
) -> tuple[OrderedDict[str, torch.Tensor] | None, float | None, str]:
    """Resolve and load a checkpoint for training resume or evaluation."""
    checkpoint_path = os.path.join(args.checkpoints, setting, "checkpoint.pth")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    if args.pretrained_model:
        load_path = args.pretrained_model
    elif not args.is_training or (args.use_pretrained and os.path.exists(checkpoint_path)):
        load_path = checkpoint_path
    else:
        return None, None, checkpoint_path

    print(f"[Model] Loading checkpoint: {load_path}")
    state_dict = load_checkpoint_state_dict(load_path, map_location=map_location)

    results_file = os.path.join(args.checkpoints, setting, "test_results.txt")
    pretrained_best_score = get_checkpoint_indicator(results_file, args.num_tabs)
    return state_dict, pretrained_best_score, checkpoint_path

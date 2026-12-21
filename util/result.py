"""Format and persist evaluation results."""
from __future__ import annotations

import datetime
import os
from typing import Any

import torch


def _get_checkpoint_size_mb(args: Any, setting: str) -> float | None:
    pretrained = getattr(args, "pretrained_model", None)
    if pretrained and os.path.exists(pretrained):
        return os.path.getsize(pretrained) / 1024 / 1024
    ckpt_path = os.path.join(args.checkpoints, setting, "checkpoint.pth")
    if os.path.exists(ckpt_path):
        return os.path.getsize(ckpt_path) / 1024 / 1024
    return None


def _format_metric_lines(num_tabs: int, metrics: dict[str, float], decimals: int) -> list[str]:
    fmt = f".{decimals}f"
    if num_tabs > 1:
        return [
            f"P@{num_tabs}:      {metrics['p@num_tabs']:{fmt}}",
            f"AP@{num_tabs}:     {metrics['ap@num_tabs']:{fmt}}",
        ]
    return [
        f"Accuracy:  {metrics['accuracy']:{fmt}}",
        f"Recall:    {metrics['recall']:{fmt}}",
        f"Precision: {metrics['precision']:{fmt}}",
        f"F1:        {metrics['f1']:{fmt}}",
        f"TPR:       {metrics['tpr']:{fmt}}",
        f"FPR:       {metrics['fpr']:{fmt}}",
    ]


def print_result(
    num_tabs: int,
    metrics: dict[str, float],
    model: torch.nn.Module,
    setting: str,
    args: Any,
) -> None:
    for line in _format_metric_lines(num_tabs, metrics, decimals=4):
        print(f"[Result] {line}")
    print(f"[Result] Parameters: {sum(p.numel() for p in model.parameters())}")
    size = _get_checkpoint_size_mb(args, setting)
    print(f"[Result] Checkpoint Size: {size:.2f}MB" if size is not None else "[Result] Checkpoint Size: N/A")


def write_result(
    checkpoint_path: str | os.PathLike[str],
    result_path: str | os.PathLike[str],
    num_tabs: int,
    train_loss: float,
    vali_loss: float,
    metrics: dict[str, float],
    total_train_time: float | None,
    model: torch.nn.Module,
    setting: str,
    args: Any,
) -> None:
    ckpt_result = os.fspath(checkpoint_path)
    summary_result = os.fspath(result_path)
    if os.path.dirname(ckpt_result):
        os.makedirs(os.path.dirname(ckpt_result), exist_ok=True)
    if os.path.dirname(summary_result):
        os.makedirs(os.path.dirname(summary_result), exist_ok=True)

    with open(ckpt_result, "w", encoding="utf-8") as handle:
        handle.write("=" * 60 + "\n")
        handle.write("Test Results\n")
        handle.write("=" * 60 + "\n")
        handle.write(f"Test Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        handle.write(f"Setting: {setting}\n")
        handle.write(f"Train Loss: {train_loss:.6f}\n")
        handle.write(f"Vali Loss:  {vali_loss:.6f}\n")
        handle.write(f"Test Loss:  {metrics['total_loss']:.6f}\n")
        for line in _format_metric_lines(num_tabs, metrics, decimals=6):
            handle.write(f"{line}\n")
        if total_train_time is not None:
            hours = int(total_train_time // 3600)
            minutes = int((total_train_time % 3600) // 60)
            seconds = int(total_train_time % 60)
            handle.write(f"Train Time: {hours}h {minutes}m {seconds}s ({total_train_time:.2f}s)\n")
            handle.write(f"Avg Time/Epoch: {total_train_time / args.train_epochs:.2f}s\n")
        else:
            handle.write("Train Time: N/A\n")
        handle.write(f"Model Parameters: {sum(p.numel() for p in model.parameters())}\n")
        size = _get_checkpoint_size_mb(args, setting)
        handle.write(f"Model Size: {size:.2f}MB\n" if size is not None else "Model Size: N/A\n")
        handle.write("=" * 60 + "\n")
    print(f"[File] Saved test results to {ckpt_result}")

    with open(ckpt_result, "r", encoding="utf-8") as src, open(summary_result, "a", encoding="utf-8") as dst:
        dst.write(src.read())
    print(f"[File] Appended test results to {summary_result}")

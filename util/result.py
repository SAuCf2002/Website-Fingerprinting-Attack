"""测试评估结果的控制台格式化打印与文本报告持久化。"""
from __future__ import annotations

import datetime
import os
from typing import Any

import torch


def _get_checkpoint_size_mb(args: Any, setting: str) -> float | None:
    """获取当前实验对应权重文件的磁盘占用大小（单位：MB）。

    使用时机：
        内部辅助函数，由 `print_result` 和 `write_result` 调用以记录模型存储开销。

    参数：
        args (Any): 参数对象，读取 `pretrained_model`（若指定）或 `checkpoints`。
        setting (str): 当前实验目录名。

    返回：
        float | None: 权重文件大小（MB）；若权重文件不存在则返回 None。
    """
    pretrained = getattr(args, "pretrained_model", None)
    if pretrained and os.path.exists(pretrained):
        return os.path.getsize(pretrained) / 1024 / 1024
    ckpt_path = os.path.join(args.checkpoints, setting, "checkpoint.pth")
    if os.path.exists(ckpt_path):
        return os.path.getsize(ckpt_path) / 1024 / 1024
    return None


def _format_metric_lines(num_tabs: int, metrics: dict[str, float], decimals: int) -> list[str]:
    """将单标签或多标签指标字典格式化为对齐的文本行列表。

    使用时机：
        内部辅助函数，供 `print_result`（4 位小数）和 `write_result`（6 位小数）共享，避免重复拼接逻辑。

    参数：
        num_tabs (int): 标签页数（`> 1` 输出 `P@K`/`AP@K`，否则输出 6 项单标签分类指标）。
        metrics (dict[str, float]): 由 `get_metrics` 返回的指标字典。
        decimals (int): 保留的小数位数。

    返回：
        list[str]: 格式化后的指标文本行列表（不含换行符）。
    """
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
    """在终端打印测试集评估指标、模型参数量与权重文件大小。

    使用时机：
        测试阶段（`test()`）计算完最终评估指标后调用，用于向终端实时展示结果。

    参数：
        num_tabs (int): 标签页数。
        metrics (dict[str, float]): 由 `get_metrics` 返回的评估指标字典。
        model (torch.nn.Module): 评估所用模型实例（用于统计总参数量）。
        setting (str): 当前实验目录名。
        args (Any): 命令行参数对象（用于定位权重文件计算磁盘大小）。

    返回：
        None: 直接打印到标准输出。
    """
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
    """将完整测试报告写入实验专属 `test_results.txt`，并同步追加到全局汇总结果文件。

    使用时机：
        测试阶段（`test()`）结束后调用；生成的 `test_results.txt` 也会被 `get_checkpoint_indicator`
        用于续训时解析历史最佳 `F1` / `AP@K`。

    参数：
        checkpoint_path (str | os.PathLike[str]): 实验专属结果文件路径（通常为 `<checkpoints>/<setting>/test_results.txt`，覆盖写）。
        result_path (str | os.PathLike[str]): 全局汇总结果文件路径（通常为 `<results>/result_classification.txt`，追加写）。
        num_tabs (int): 标签页数。
        train_loss (float): 训练阶段最终/最佳损失。
        vali_loss (float): 验证阶段最终/最佳损失。
        metrics (dict[str, float]): 测试集评估指标字典（必须包含 `'total_loss'` 及对应任务指标）。
        total_train_time (float | None): 总训练耗时（秒）；纯测试模式下传 None（写入 `N/A`）。
        model (torch.nn.Module): 评估所用模型实例。
        setting (str): 当前实验目录名。
        args (Any): 参数对象（当 `total_train_time` 非空时读取 `args.train_epochs` 计算每轮平均耗时）。

    返回：
        None: 覆盖写入 `checkpoint_path`，并将相同报告块追加写入 `result_path`。
    """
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

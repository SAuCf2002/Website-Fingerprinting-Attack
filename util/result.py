"""测试评估报告格式化、持久化写入与历史最佳指标解析（写读收口在同一模块）。"""
from __future__ import annotations

from dataclasses import dataclass
import datetime
import os
import re
from typing import Mapping


@dataclass(frozen=True)
class RunSummary:
    """单次实验评估结果的不可变汇总快照。

    使用时机：
        测试阶段（`test()`）结束后由调用方组装，统一传递给 `format_report`、`print_result` 与 `write_result`。
    """

    setting: str
    num_tabs: int
    metrics: Mapping[str, float]
    num_params: int
    train_loss: float | None = None
    vali_loss: float | None = None
    total_train_time: float | None = None
    train_epochs: int | None = None
    checkpoint_file: str | os.PathLike[str] | None = None


def _get_file_size_mb(file_path: str | os.PathLike[str] | None) -> float | None:
    """获取指定权重文件的磁盘占用大小（单位：MB）。

    使用时机：
        内部辅助函数，由 `format_report` 与 `print_result` 调用。

    参数：
        file_path (str | os.PathLike[str] | None): 权重文件路径；为 None 或文件不存在时返回 None。

    返回：
        float | None: 文件大小（MB），或 None。
    """
    if file_path is None:
        return None
    path = os.fspath(file_path)
    if not os.path.exists(path):
        return None
    return os.path.getsize(path) / 1024 / 1024


def _format_metric_lines(num_tabs: int, metrics: Mapping[str, float], decimals: int) -> list[str]:
    """将单标签或多标签指标字典格式化为对齐的文本行列表。

    使用时机：
        内部辅助函数，供 `print_result`（4 位小数）和 `format_report`（6 位小数）共享。

    参数：
        num_tabs (int): 标签页数（`> 1` 输出 `P@K`/`AP@K`，否则输出 6 项单标签分类指标）。
        metrics (Mapping[str, float]): 由 `util.get_metrics.get_metrics` 返回的指标字典。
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


def format_report(summary: RunSummary, timestamp: str | None = None) -> str:
    """将 `RunSummary` 渲染为标准文本评估报告（纯函数，无磁盘 I/O）。

    使用时机：
        由 `write_result` 调用生成报告正文；单元测试也可直接调用校验输出格式。

    参数：
        summary (RunSummary): 实验汇总数据快照。
        timestamp (str | None): 可选自定义时间戳字符串；为 None 时自动取当前本地时间。

    返回：
        str: 带尾部换行符的完整文本报告块。
    """
    ts = timestamp or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 60,
        "Test Results",
        "=" * 60,
        f"Test Time: {ts}",
        f"Setting: {summary.setting}",
        f"Train Loss: {summary.train_loss:.6f}" if summary.train_loss is not None else "Train Loss: N/A",
        f"Vali Loss:  {summary.vali_loss:.6f}" if summary.vali_loss is not None else "Vali Loss:  N/A",
        f"Test Loss:  {summary.metrics['total_loss']:.6f}",
        *_format_metric_lines(summary.num_tabs, summary.metrics, decimals=6),
    ]
    if summary.total_train_time is not None:
        hours = int(summary.total_train_time // 3600)
        minutes = int((summary.total_train_time % 3600) // 60)
        seconds = int(summary.total_train_time % 60)
        lines.append(f"Train Time: {hours}h {minutes}m {seconds}s ({summary.total_train_time:.2f}s)")
        if summary.train_epochs and summary.train_epochs > 0:
            lines.append(f"Avg Time/Epoch: {summary.total_train_time / summary.train_epochs:.2f}s")
    else:
        lines.append("Train Time: N/A")

    lines.append(f"Model Parameters: {summary.num_params}")
    size = _get_file_size_mb(summary.checkpoint_file)
    lines.append(f"Model Size: {size:.2f}MB" if size is not None else "Model Size: N/A")
    lines.append("=" * 60)
    return "\n".join(lines) + "\n"


def print_result(summary: RunSummary) -> None:
    """在终端打印测试集评估指标、模型参数量与权重文件大小。

    使用时机：
        测试阶段（`test()`）计算完最终指标后调用，用于向终端实时展示结果。

    参数：
        summary (RunSummary): 实验汇总数据快照。

    返回：
        None: 直接打印到标准输出。
    """
    for line in _format_metric_lines(summary.num_tabs, summary.metrics, decimals=4):
        print(f"[Result] {line}")
    print(f"[Result] Parameters: {summary.num_params}")
    size = _get_file_size_mb(summary.checkpoint_file)
    print(f"[Result] Checkpoint Size: {size:.2f}MB" if size is not None else "[Result] Checkpoint Size: N/A")


def write_result(
    summary: RunSummary,
    report_path: str | os.PathLike[str],
    summary_path: str | os.PathLike[str] | None = None,
) -> str:
    """将评估报告写入实验专属 `test_results.txt`，并可选追加到全局汇总结果文件。

    使用时机：
        测试阶段（`test()`）结束后调用；写入的 `report_path` 可直接被本模块的 `parse_best_metric`
        解析用于后续续训的早停基线。

    参数：
        summary (RunSummary): 实验汇总数据快照。
        report_path (str | os.PathLike[str]): 实验专属结果文件路径（通常为 `<checkpoints>/<setting>/test_results.txt`，覆盖写）。
        summary_path (str | os.PathLike[str] | None): 可选全局汇总结果文件路径（如 `<results>/result_classification.txt`，追加写）。

    返回：
        str: 实际写入的报告正文文本。
    """
    report_text = format_report(summary)

    target = os.fspath(report_path)
    if os.path.dirname(target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(report_text)
    print(f"[File] Saved test results to {target}")

    if summary_path is not None:
        summary_target = os.fspath(summary_path)
        if os.path.dirname(summary_target):
            os.makedirs(os.path.dirname(summary_target), exist_ok=True)
        # 直接复用内存中的 report_text 追加写入，避免多余的磁盘二次读取
        with open(summary_target, "a", encoding="utf-8") as handle:
            handle.write(report_text)
        print(f"[File] Appended test results to {summary_target}")

    return report_text


def parse_best_metric(report_path: str | os.PathLike[str], num_tabs: int = 1) -> float | None:
    """从由 `write_result` 生成的 `test_results.txt` 中解析历史最佳核心指标。

    使用时机：
        续训或微调加载已有 checkpoint 时由 `util.get_checkpoint.resolve_checkpoint` 调用，
        获取历史 `F1`（单标签）或 `AP@K`（多标签）以初始化 `EarlyStopping.best_score`。

    参数：
        report_path (str | os.PathLike[str]): `test_results.txt` 文件路径。
        num_tabs (int): 标签页数；`1` 匹配 `F1`，`> 1` 匹配 `AP@{num_tabs}`。

    返回：
        float | None: 解析到的指标浮点数；文件不存在或未匹配到时返回 None。
    """
    path = os.fspath(report_path)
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

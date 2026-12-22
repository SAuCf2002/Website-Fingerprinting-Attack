"""统一评估语义模块：收口单/多标签指标计算、强类型 `EvalMetrics`、micro-PR 曲线与概率导出。"""
from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import torch


def primary_metric_name(num_tabs: int) -> str:
    """根据标签页数量返回用于早停与报告回读的核心指标名称（`F1` 或 `AP@K`）。

    使用时机：
        `EvalMetrics`、`RunWorkspace.read_best_metric()` 等需要统一单/多标签主指标命名时调用，
        避免各模块重复编写 `if num_tabs > 1` 分支。

    参数：
        num_tabs (int): 标签页数量，必须 >= 1。

    返回：
        str: `num_tabs > 1` 返回 `'AP@{num_tabs}'`，否则返回 `'F1'`。
    """
    if num_tabs < 1:
        raise ValueError(f"num_tabs must be >= 1, got {num_tabs}.")
    return f"AP@{num_tabs}" if num_tabs > 1 else "F1"


@dataclass(frozen=True)
class EvalMetrics(Mapping[str, float]):
    """不可变评估指标值对象：封装单/多标签指标字典、核心监控指标与标准文本格式化。

    使用时机：
        由 `compute_eval_metrics()` 构建并贯穿 `EvalResult`、`run_train_loop`、`RunSummary` 与
        `Engine.run()/validate()/test()`。同时实现只读 `Mapping[str, float]` 协议，
        调用方既可通过 `metrics.primary_score` / `metrics.format_lines()` 消费强类型语义，
        也可直接按 `metrics['f1']`、`metrics['total_loss']` 等只读字典方式访问。
    """

    num_tabs: int
    scores: Mapping[str, float]

    def __post_init__(self) -> None:
        if self.num_tabs < 1:
            raise ValueError(f"num_tabs must be >= 1, got {self.num_tabs}.")
        # 复制并包装为只读视图，确保值对象在构造后彻底不可变（字段命名避免遮蔽 Mapping.values()）
        frozen_scores = MappingProxyType({str(k): float(v) for k, v in self.scores.items()})
        object.__setattr__(self, "scores", frozen_scores)

    @property
    def is_multitab(self) -> bool:
        """当前评估结果是否属于多标签页任务（`num_tabs > 1`）。"""
        return self.num_tabs > 1

    @property
    def total_loss(self) -> float:
        """当前评估集的样本加权平均损失。"""
        return self.scores["total_loss"]

    @property
    def primary_metric_name(self) -> str:
        """当前任务的主监控指标显示名称（单标签 `'F1'`，多标签 `'AP@{num_tabs}'`）。"""
        return primary_metric_name(self.num_tabs)

    @property
    def primary_score(self) -> float:
        """当前任务的主监控指标数值（用于早停与最佳权重选择）。"""
        key = "ap@num_tabs" if self.is_multitab else "f1"
        return self.scores[key]

    def format_lines(self, decimals: int = 6) -> list[str]:
        """将当前指标格式化为对齐的报告/终端展示文本行。

        使用时机：
            由 `RunWorkspace` 在终端打印（4 位小数）与落盘评估报告（6 位小数）时调用。

        参数：
            decimals (int): 保留小数位数，默认 6。

        返回：
            list[str]: 不含换行符的格式化指标行列表。
        """
        fmt = f".{decimals}f"
        if self.is_multitab:
            return [
                f"P@{self.num_tabs}:      {self.scores['p@num_tabs']:{fmt}}",
                f"AP@{self.num_tabs}:     {self.scores['ap@num_tabs']:{fmt}}",
            ]
        return [
            f"Accuracy:  {self.scores['accuracy']:{fmt}}",
            f"Recall:    {self.scores['recall']:{fmt}}",
            f"Precision: {self.scores['precision']:{fmt}}",
            f"F1:        {self.scores['f1']:{fmt}}",
            f"TPR:       {self.scores['tpr']:{fmt}}",
            f"FPR:       {self.scores['fpr']:{fmt}}",
        ]

    def as_dict(self) -> dict[str, float]:
        """导出为普通可变 `dict[str, float]` 副本（用于序列化或纯字典接口）。"""
        return dict(self.scores)

    def __getitem__(self, key: str) -> float:
        return self.scores[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.scores)

    def __len__(self) -> int:
        return len(self.scores)


def _to_numpy(arr) -> np.ndarray:
    """将 PyTorch Tensor 或类数组对象统一转换为 CPU 上的 NumPy 数组。

    使用时机：
        内部辅助函数，供指标函数在入口处统一处理 Tensor 与 ndarray 输入。

    参数：
        arr (torch.Tensor | array-like): 输入张量或数组。

    返回：
        np.ndarray: 脱离计算图并位于 CPU 的 NumPy 数组。
    """
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def classification_metrics(predictions, labels, total_loss: float, num_classes: int) -> dict[str, float]:
    """一次向量化混淆矩阵计算同时返回单标签分类全部核心指标。

    使用时机：
        验证或测试阶段已有离散类别预测结果时直接调用（由 `compute_eval_metrics` 在单标签模式下调用）。

    参数：
        predictions (array-like): 模型预测类别索引，长度 N（内部展平为一维）。
        labels (array-like): 真实类别索引，长度 N（内部展平为一维）。
        total_loss (float): 当前评估集的平均损失值。
        num_classes (int): 总类别数 C。

    返回：
        dict[str, float]: 包含 `total_loss`、`accuracy`、`recall`、`precision`、`f1`、`tpr`、`fpr` 的字典
            （其中后五项均为 macro 平均；对无样本或无预测的类别自动按 0.0 处理，避免除零）。
    """
    preds = np.asarray(predictions, dtype=np.int64).reshape(-1)
    trues = np.asarray(labels, dtype=np.int64).reshape(-1)
    # 将 (true, pred) 二维坐标编码为一维桶索引 label * C + pred，一次 bincount 即得完整混淆矩阵
    confusion = np.bincount(
        trues * num_classes + preds,
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    tp = np.diag(confusion).astype(np.float64)
    actual = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    total = len(trues)

    # 使用 np.divide(..., where=...) 安全避开 0/0，与传统零除置零约定完全一致
    precision = np.divide(tp, predicted, out=np.zeros(num_classes), where=predicted != 0)
    recall = np.divide(tp, actual, out=np.zeros(num_classes), where=actual != 0)
    false_positive_rate = np.divide(
        predicted - tp,
        total - actual,
        out=np.zeros(num_classes),
        where=(total - actual) != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes),
        where=(precision + recall) != 0,
    )
    return {
        "total_loss": float(total_loss),
        "accuracy": float(np.mean(preds == trues)),
        "recall": float(np.mean(recall)),
        "precision": float(np.mean(precision)),
        "f1": float(np.mean(f1)),
        "tpr": float(np.mean(recall)),
        "fpr": float(np.mean(false_positive_rate)),
    }


def topk_precision_ap(preds, trues, max_k: int = 5) -> dict[str, float]:
    """计算多标签排序指标 P@1..P@max_k 和 AP@1..AP@max_k（百分制）。

    使用时机：
        多标签页（Multi-Tab，`num_tabs > 1`）网站指纹评估中，衡量模型 Top-K 预测的命中精度与平均精度。

    参数：
        preds (torch.Tensor | np.ndarray): 模型输出得分/logits，形状 `(N, num_classes)`。
        trues (torch.Tensor | np.ndarray): 二值多标签矩阵，形状 `(N, num_classes)`，正类为 `> 0`。
        max_k (int): 计算的最大 K 值，默认 5。

    返回：
        dict[str, float]: 包含 `'p@1'..'p@{max_k}'` 与 `'ap@1'..'ap@{max_k}'` 的字典，数值已乘 100 并保留 2 位小数。
    """
    preds_np = _to_numpy(preds)
    trues_np = _to_numpy(trues)

    results: dict[str, float] = {}
    num_samples = preds_np.shape[0]
    # 一次批量 argsort（降序取前 max_k）替代逐样本逐 K 重复排序，并保持与原 argsort()[-k:] 同等并列顺序
    top_indices = np.argsort(preds_np, axis=1)[:, ::-1][:, :max_k]
    hits = (np.take_along_axis(trues_np, top_indices, axis=1) > 0).astype(np.int64)
    tp_cum = np.cumsum(hits, axis=1).sum(axis=0)  # shape (min(max_k, num_classes),)
    eff_max_k = int(tp_cum.shape[0])

    mapk = 0.0
    for k in range(1, max_k + 1):
        tp_k = int(tp_cum[min(k, eff_max_k) - 1]) if eff_max_k > 0 else 0
        p_at_k = tp_k / (num_samples * k)
        mapk += p_at_k
        results[f"p@{k}"] = round(p_at_k * 100, 2)
        results[f"ap@{k}"] = round((mapk / k) * 100, 2)

    return results


def compute_eval_metrics(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    total_loss: float,
    num_tabs: int = 1,
    num_classes: int | None = None,
) -> EvalMetrics:
    """统一评估入口：根据单标签或多标签任务自动分发计算指标并返回不可变 `EvalMetrics`。

    使用时机：
        验证循环与测试循环汇总整个数据集的 logits 与标签后调用。

    参数：
        outputs (torch.Tensor): 模型输出 logits，形状 `(N, C)`。
        labels (torch.Tensor): 真实标签；单标签为 `(N,)` 或 `(N, 1)`，多标签为 `(N, C)` 二值矩阵。
        total_loss (float): 平均评估损失。
        num_tabs (int): 标签页数，默认 `1`；`> 1` 走多标签 `P@K`/`AP@K`，`= 1` 走单标签分类指标。
        num_classes (int | None): 可选总类别数；单标签模式下未传时自动使用 `outputs.shape[1]`。

    返回：
        EvalMetrics: 不可变指标值对象，封装主指标名/值、标准格式化及只读字典访问。
    """
    if num_tabs < 1:
        raise ValueError(f"num_tabs must be >= 1, got {num_tabs}.")

    if num_tabs > 1:
        max_k = max(5, num_tabs)
        results = topk_precision_ap(outputs, labels, max_k=max_k)
        return EvalMetrics(
            num_tabs=num_tabs,
            scores={
                "total_loss": float(total_loss),
                "p@num_tabs": results.get(f"p@{num_tabs}", 0.0),
                "ap@num_tabs": results.get(f"ap@{num_tabs}", 0.0),
            },
        )
    resolved_classes = outputs.shape[1] if num_classes is None else num_classes
    probs = torch.nn.functional.softmax(outputs, dim=1)
    predictions = torch.argmax(probs, dim=1).cpu().numpy()
    labels_np = labels.flatten().cpu().numpy()
    scores = classification_metrics(predictions, labels_np, total_loss, resolved_classes)
    return EvalMetrics(num_tabs=num_tabs, scores=scores)


def dump_probs(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    num_tabs: int,
    dump_path: str | os.PathLike[str],
) -> None:
    """将模型输出 logits 转为概率并与二值/one-hot 标签一同保存到 `.npz` 文件。

    使用时机：
        测试阶段（`Engine.test()`）结束后，当需要持久化原始概率分布供后续 PR 曲线绘制、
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


def micro_pr_curve(probs, labels) -> tuple[np.ndarray, np.ndarray]:
    """将 `(N, C)` 概率与二值标签展平后计算 micro-averaged Precision-Recall 曲线。

    使用时机：
        下游绘图脚本绘制 PR 曲线或计算 PR-AUC（配合 `dump_probs` 导出的 `.npz` 文件）时调用。

    参数：
        probs (torch.Tensor | np.ndarray): 预测概率矩阵，形状 `(N, num_classes)`。
        labels (torch.Tensor | np.ndarray): 0/1 二值标签矩阵，形状 `(N, num_classes)`（单标签为 one-hot）。

    返回：
        tuple[np.ndarray, np.ndarray]: `(precision, recall)` 两个一维数组，已前置 `(recall=0.0, precision=1.0)` 起点。
    """
    scores = _to_numpy(probs).ravel()
    y_true = _to_numpy(labels).ravel().astype(np.int64)

    # 使用稳定排序按预测概率降序排列，保证相同分数时的结果可复现
    order = np.argsort(-scores, kind="stable")
    y_true_sorted = y_true[order]

    tp_cum = np.cumsum(y_true_sorted)
    fp_cum = np.cumsum(1 - y_true_sorted)
    total_positives = y_true.sum()

    precision = tp_cum / (tp_cum + fp_cum)
    recall = tp_cum / total_positives if total_positives > 0 else np.zeros_like(tp_cum, dtype=np.float64)

    # 按 PR 曲线惯例补充 (recall=0, precision=1) 起点
    precision = np.concatenate(([1.0], precision))
    recall = np.concatenate(([0.0], recall))
    return precision, recall


def micro_average_precision(probs, labels) -> float:
    """计算 micro-averaged Average Precision（PR 曲线下面积）。

    使用时机：
        论文汇总表对比不同防御或模型下的整体 PR-AUC 指标时调用。

    参数：
        probs (torch.Tensor | np.ndarray): 预测概率矩阵，形状 `(N, num_classes)`。
        labels (torch.Tensor | np.ndarray): 0/1 二值标签矩阵，形状 `(N, num_classes)`。

    返回：
        float: 按 recall 增量做右矩形积分得到的 AP 值（与 scikit-learn 惯例一致），范围 `[0.0, 1.0]`。
    """
    precision, recall = micro_pr_curve(probs, labels)
    recall_diff = np.diff(recall)
    return float(np.sum(recall_diff * precision[1:]))

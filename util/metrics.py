"""单标签混淆矩阵、多标签 Top-K 排序与 micro-PR 曲线评估指标库。"""
from __future__ import annotations

import numpy as np
import torch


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
        验证或测试阶段已有离散类别预测结果时直接调用（由 `get_metrics` 在单标签模式下调用）。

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


def metric_p_ap(preds, trues, max_k: int = 5) -> dict[str, float]:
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
    tp = {k: 0 for k in range(1, max_k + 1)}

    # 对每条样本按预测得分取 Top-K 索引，累计命中真实正标签的数量
    for i in range(num_samples):
        cur_pred = preds_np[i]
        cur_true = trues_np[i]
        for k in range(1, max_k + 1):
            top_k_indexes = cur_pred.argsort()[-k:]
            for index in top_k_indexes:
                if cur_true[index] > 0:
                    tp[k] += 1

    mapk = 0.0
    for k in range(1, max_k + 1):
        p_at_k = tp[k] / (num_samples * k)
        mapk += p_at_k
        results[f"p@{k}"] = round(p_at_k * 100, 2)
        results[f"ap@{k}"] = round((mapk / k) * 100, 2)

    return results


def get_metrics(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    total_loss: float,
    num_tabs: int = 1,
    num_classes: int | None = None,
) -> dict[str, float]:
    """统一评估入口：根据单标签或多标签任务自动分发计算对应指标。

    使用时机：
        验证集（`vali()`）和测试集（`test()`）汇总整个数据集的 logits 与标签后调用。

    参数：
        outputs (torch.Tensor): 模型输出 logits，形状 `(N, C)`。
        labels (torch.Tensor): 真实标签；单标签为 `(N,)` 或 `(N, 1)`，多标签为 `(N, C)` 二值矩阵。
        total_loss (float): 平均评估损失。
        num_tabs (int): 标签页数，默认 `1`；`> 1` 走多标签 `P@K`/`AP@K`，`= 1` 走单标签分类指标。
        num_classes (int | None): 可选总类别数；单标签模式下未传时自动使用 `outputs.shape[1]`。

    返回：
        dict[str, float]: 单标签返回 `classification_metrics` 字典；
            多标签返回 `{'total_loss', 'p@num_tabs', 'ap@num_tabs'}`。
    """
    if num_tabs > 1:
        max_k = max(5, num_tabs)
        results = metric_p_ap(outputs, labels, max_k=max_k)
        return {
            "total_loss": float(total_loss),
            "p@num_tabs": results.get(f"p@{num_tabs}", 0.0),
            "ap@num_tabs": results.get(f"ap@{num_tabs}", 0.0),
        }
    resolved_classes = outputs.shape[1] if num_classes is None else num_classes
    probs = torch.nn.functional.softmax(outputs, dim=1)
    predictions = torch.argmax(probs, dim=1).cpu().numpy()
    labels_np = labels.flatten().cpu().numpy()
    return classification_metrics(predictions, labels_np, total_loss, resolved_classes)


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

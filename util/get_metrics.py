"""单标签分类、多标签排序、PR 曲线与概率校准评估指标库。"""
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


def _confusion_components(y_pred, y_true, num_classes: int):
    """基于一维 `np.bincount` 向量化计算单标签混淆矩阵及其逐类统计量。

    使用时机：
        内部辅助函数，避免在 `classification_metrics` 和各 `metric_*` 中重复编写 O(C*N) 逐类循环。

    参数：
        y_pred (array-like): 模型预测类别索引，任意形状（内部展平为一维）。
        y_true (array-like): 真实类别索引，任意形状（内部展平为一维）。
        num_classes (int): 总类别数 C。

    返回：
        tuple: `(preds, labels, tp, actual, predicted, total)`：
            - `preds` / `labels`: 展平后的 int64 预测/真实标签；
            - `tp`: 长度为 C 的每类真正例数（混淆矩阵对角线）；
            - `actual`: 长度为 C 的每类真实样本数（按行求和）；
            - `predicted`: 长度为 C 的每类预测样本数（按列求和）；
            - `total`: 样本总数 N。
    """
    preds = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    # 将 (true, pred) 二维坐标编码为一维桶索引 label * C + pred，一次 bincount 即得完整混淆矩阵
    confusion = np.bincount(
        labels * num_classes + preds,
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    tp = np.diag(confusion).astype(np.float64)
    actual = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    total = len(labels)
    return preds, labels, tp, actual, predicted, total


def _average_per_class(values: np.ndarray, weights: np.ndarray, average: str) -> float:
    """按指定聚合方式对逐类指标数组求平均。

    使用时机：
        内部辅助函数，供 `metric_recall`、`metric_precision`、`metric_f1`、`metric_fpr` 统一聚合。

    参数：
        values (np.ndarray): 长度为 C 的逐类指标数组。
        weights (np.ndarray): 长度为 C 的加权平均权重（如各类样本数或负例数）。
        average (str): 聚合模式，支持 `'macro'`（等权平均）和 `'weighted'`（加权平均）。

    返回：
        float: 聚合后的标量指标值；不支持的 `average` 值将抛出 `ValueError`。
    """
    if average == "macro":
        return float(np.mean(values))
    if average == "weighted":
        return float(np.average(values, weights=weights))
    raise ValueError(f"Unsupported average mode: {average!r}; expected 'macro', 'micro', or 'weighted'.")


def classification_metrics(predictions, labels, total_loss, num_classes):
    """一次混淆矩阵计算同时返回单标签分类全部核心指标。

    使用时机：
        验证或测试阶段已有离散类别预测结果时直接调用（比逐项调用各 `metric_*` 更快）。

    参数：
        predictions (array-like): 预测类别索引，长度 N。
        labels (array-like): 真实类别索引，长度 N。
        total_loss (float): 当前评估集的平均损失值。
        num_classes (int): 总类别数 C。

    返回：
        dict[str, float]: 包含 `total_loss`、`accuracy`、`recall`、`precision`、`f1`、`tpr`、`fpr` 的字典
            （其中后五项均为 macro 平均；对无样本或无预测的类别自动按 0 处理，避免除零）。
    """
    preds, trues, tp, actual, predicted, total = _confusion_components(predictions, labels, num_classes)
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
        "total_loss": total_loss,
        "accuracy": float(np.mean(preds == trues)),
        "recall": float(np.mean(recall)),
        "precision": float(np.mean(precision)),
        "f1": float(np.mean(f1)),
        "tpr": float(np.mean(recall)),
        "fpr": float(np.mean(false_positive_rate)),
    }


def get_metrics(outputs, labels, total_loss, num_tabs, args):
    """统一评估入口：根据单标签或多标签任务自动分发计算对应指标。

    使用时机：
        验证集（`vali()`）和测试集（`test()`）汇总整个数据集的 logits 与标签后调用。

    参数：
        outputs (torch.Tensor): 模型输出 logits，形状 `(N, num_classes)`。
        labels (torch.Tensor): 真实标签；单标签为 `(N,)` 或 `(N, 1)`，多标签为 `(N, num_classes)` 二值矩阵。
        total_loss (float): 平均评估损失。
        num_tabs (int): 标签页数；`> 1` 走多标签 `P@K`/`AP@K`，`= 1` 走单标签分类指标。
        args (Any): 参数对象，单标签模式下需包含 `args.num_class`。

    返回：
        dict[str, float]: 单标签返回 `classification_metrics` 字典；
            多标签返回 `{'total_loss', 'p@num_tabs', 'ap@num_tabs'}`。
    """
    if num_tabs > 1:
        max_k = max(5, num_tabs)
        results = metric_p_ap(outputs, labels, max_k=max_k)
        return {
            "total_loss": total_loss,
            "p@num_tabs": results.get(f"p@{num_tabs}", 0.0),
            "ap@num_tabs": results.get(f"ap@{num_tabs}", 0.0),
        }
    probs = torch.nn.functional.softmax(outputs, dim=1)
    predictions = torch.argmax(probs, dim=1).cpu().numpy()
    labels_np = labels.flatten().cpu().numpy()
    return classification_metrics(predictions, labels_np, total_loss, args.num_class)


def metric_accuracy(y_pred, y_true):
    """计算单标签整体准确率（Accuracy）。

    使用时机：
        只需单独评估整体准确率或进行细粒度分析时调用。

    参数：
        y_pred (array-like): 预测类别索引。
        y_true (array-like): 真实类别索引。

    返回：
        float: 预测正确的样本比例，范围 `[0.0, 1.0]`。
    """
    return float(np.mean(np.asarray(y_pred) == np.asarray(y_true)))


def metric_recall(y_pred, y_true, num_classes, average="macro"):
    """计算单标签召回率（Recall）。

    使用时机：
        需要按 `'macro'`、`'micro'` 或 `'weighted'` 方式单独计算召回率时调用。

    参数：
        y_pred (array-like): 预测类别索引。
        y_true (array-like): 真实类别索引。
        num_classes (int): 总类别数 C。
        average (str): 平均方式，可选 `'macro'`（默认）、`'micro'`、`'weighted'`。

    返回：
        float: 召回率标量，范围 `[0.0, 1.0]`。
    """
    preds, trues, tp, actual, _, total = _confusion_components(y_pred, y_true, num_classes)
    if average == "micro":
        return float(np.sum(preds == trues) / total)
    recall = np.divide(tp, actual, out=np.zeros(num_classes), where=actual != 0)
    return _average_per_class(recall, actual, average)


def metric_tpr(y_pred, y_true, num_classes, average="macro"):
    """计算真正例率（TPR，数值上等价于 Recall）。

    使用时机：
        网站指纹安全评估中需显式报告 TPR/FPR 对照指标时调用。

    参数：
        y_pred (array-like): 预测类别索引。
        y_true (array-like): 真实类别索引。
        num_classes (int): 总类别数 C。
        average (str): 平均方式，可选 `'macro'`（默认）、`'micro'`、`'weighted'`。

    返回：
        float: TPR 标量，范围 `[0.0, 1.0]`。
    """
    return metric_recall(y_pred, y_true, num_classes, average)


def metric_precision(y_pred, y_true, num_classes, average="macro"):
    """计算单标签精确率（Precision）。

    使用时机：
        需要按 `'macro'`、`'micro'` 或 `'weighted'` 方式单独计算精确率时调用。

    参数：
        y_pred (array-like): 预测类别索引。
        y_true (array-like): 真实类别索引。
        num_classes (int): 总类别数 C。
        average (str): 平均方式，可选 `'macro'`（默认）、`'micro'`、`'weighted'`。

    返回：
        float: 精确率标量，范围 `[0.0, 1.0]`。
    """
    preds, trues, tp, actual, predicted, total = _confusion_components(y_pred, y_true, num_classes)
    if average == "micro":
        return float(np.sum(preds == trues) / total)
    precision = np.divide(tp, predicted, out=np.zeros(num_classes), where=predicted != 0)
    return _average_per_class(precision, actual, average)


def metric_f1(y_pred, y_true, num_classes, average="macro"):
    """计算单标签 F1 分数。

    使用时机：
        需要单独计算 macro/micro/weighted F1（如早停对比或按类分析）时调用。

    参数：
        y_pred (array-like): 预测类别索引。
        y_true (array-like): 真实类别索引。
        num_classes (int): 总类别数 C。
        average (str): 平均方式，可选 `'macro'`（默认）、`'micro'`、`'weighted'`。

    返回：
        float: F1 分数，范围 `[0.0, 1.0]`。
    """
    preds, trues, tp, actual, predicted, total = _confusion_components(y_pred, y_true, num_classes)
    if average == "micro":
        # 单标签多分类场景下 micro-Precision == micro-Recall == Accuracy，故 micro-F1 等于 Accuracy
        return float(np.sum(preds == trues) / total)
    precision = np.divide(tp, predicted, out=np.zeros(num_classes), where=predicted != 0)
    recall = np.divide(tp, actual, out=np.zeros(num_classes), where=actual != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(num_classes), where=(precision + recall) != 0)
    return _average_per_class(f1, actual, average)


def metric_fpr(y_pred, y_true, num_classes, average="macro"):
    """计算假正例率（FPR = FP / (FP + TN)）。

    使用时机：
        评估网站指纹攻击误报率（特别是开集或防御场景）时调用。

    参数：
        y_pred (array-like): 预测类别索引。
        y_true (array-like): 真实类别索引。
        num_classes (int): 总类别数 C。
        average (str): 平均方式，可选 `'macro'`（默认）、`'micro'`、`'weighted'`。

    返回：
        float: FPR 标量，范围 `[0.0, 1.0]`。
    """
    preds, trues, tp, actual, predicted, total = _confusion_components(y_pred, y_true, num_classes)
    if average == "micro":
        return float(np.sum(preds != trues) / total)
    negatives = total - actual
    fpr = np.divide(predicted - tp, negatives, out=np.zeros(num_classes), where=negatives != 0)
    return _average_per_class(fpr, negatives, average)


def metric_p_ap(preds, trues, max_k=5):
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

    results = {}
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


def micro_pr_curve(probs, labels):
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


def micro_average_precision(probs, labels):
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


def reliability_curve(probs, labels, num_bins=10, min_confidence=0.0):
    """按预测概率等宽分桶，计算可靠性图（Reliability Diagram）所需的置信度与准确率。

    使用时机：
        分析模型概率校准质量、绘制可靠性曲线，或评估流式推理高置信度区间的校准表现时调用。

    参数：
        probs (torch.Tensor | np.ndarray): 预测概率矩阵，形状 `(N, num_classes)`。
        labels (torch.Tensor | np.ndarray): 0/1 二值标签矩阵，形状 `(N, num_classes)`。
        num_bins (int): 等宽分桶数量，默认 10。
        min_confidence (float): 置信度下限过滤阈值，默认 `0.0`；大于 0 时仅统计高于该阈值的预测项，
            避免海量低置信度真负例稀释高置信度区间的校准误差。

    返回：
        tuple[np.ndarray, np.ndarray, np.ndarray]:
            `(bin_confidence, bin_accuracy, bin_count)`，长度均为 `num_bins`：
            每桶的平均预测置信度、实际正例比例和样本计数。
    """
    scores = _to_numpy(probs).ravel()
    y_true = _to_numpy(labels).ravel().astype(np.int64)

    keep = scores >= min_confidence
    scores = scores[keep]
    y_true = y_true[keep]

    bin_edges = np.linspace(min_confidence, 1.0, num_bins + 1)
    # 仅使用内部边界分桶并 clip 到 [0, num_bins - 1]，确保边界值 1.0 落入最后一个桶
    bin_idx = np.clip(np.digitize(scores, bin_edges[1:-1]), 0, num_bins - 1)

    bin_confidence = np.zeros(num_bins)
    bin_accuracy = np.zeros(num_bins)
    bin_count = np.zeros(num_bins, dtype=np.int64)

    for b in range(num_bins):
        mask = bin_idx == b
        bin_count[b] = mask.sum()
        if bin_count[b] > 0:
            bin_confidence[b] = scores[mask].mean()
            bin_accuracy[b] = y_true[mask].mean()

    return bin_confidence, bin_accuracy, bin_count


def expected_calibration_error(probs, labels, num_bins=10):
    """计算期望校准误差（ECE = sum_b (n_b / N) * |confidence_b - accuracy_b|）。

    使用时机：
        需要单一标量量化模型整体概率校准偏差时调用（数值越小表示校准越好）。

    参数：
        probs (torch.Tensor | np.ndarray): 预测概率矩阵，形状 `(N, num_classes)`。
        labels (torch.Tensor | np.ndarray): 0/1 二值标签矩阵，形状 `(N, num_classes)`。
        num_bins (int): 等宽分桶数量，默认 10。

    返回：
        float: 加权平均校准误差 ECE；若无样本则返回 `0.0`。
    """
    bin_confidence, bin_accuracy, bin_count = reliability_curve(probs, labels, num_bins=num_bins)
    total = bin_count.sum()
    if total == 0:
        return 0.0
    weights = bin_count / total
    return float(np.sum(weights * np.abs(bin_confidence - bin_accuracy)))


def macro_calibration_error(probs, labels, num_bins=10, min_confidence=0.0):
    """计算按非空桶等权平均的宏观校准误差（Macro Calibration Error）。

    使用时机：
        多类别极度不均衡（低置信度桶样本极多）场景下，避免低置信度桶主导 ECE，
        重点衡量中高置信度区间的校准表现时调用。

    参数：
        probs (torch.Tensor | np.ndarray): 预测概率矩阵，形状 `(N, num_classes)`。
        labels (torch.Tensor | np.ndarray): 0/1 二值标签矩阵，形状 `(N, num_classes)`。
        num_bins (int): 等宽分桶数量，默认 10。
        min_confidence (float): 置信度过滤下限，默认 `0.0`。

    返回：
        float: 所有非空桶 `|confidence_b - accuracy_b|` 的简单平均值；若无非空桶则返回 `0.0`。
    """
    bin_confidence, bin_accuracy, bin_count = reliability_curve(
        probs, labels, num_bins=num_bins, min_confidence=min_confidence
    )
    valid = bin_count > 0
    if not valid.any():
        return 0.0
    return float(np.mean(np.abs(bin_confidence[valid] - bin_accuracy[valid])))

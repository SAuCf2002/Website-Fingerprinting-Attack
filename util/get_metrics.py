"""Classification, multi-label, PR-curve, and calibration evaluation metrics."""
from __future__ import annotations

import numpy as np
import torch


def classification_metrics(predictions, labels, total_loss, num_classes):
    """Vectorized single-label confusion-matrix metrics."""
    predictions = np.asarray(predictions, dtype=np.int64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    confusion = np.bincount(
        labels * num_classes + predictions,
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    true_positive = np.diag(confusion).astype(np.float64)
    actual = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    total = len(labels)

    precision = np.divide(true_positive, predicted, out=np.zeros(num_classes), where=predicted != 0)
    recall = np.divide(true_positive, actual, out=np.zeros(num_classes), where=actual != 0)
    false_positive_rate = np.divide(
        predicted - true_positive,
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
        "accuracy": float(np.mean(predictions == labels)),
        "recall": float(np.mean(recall)),
        "precision": float(np.mean(precision)),
        "f1": float(np.mean(f1)),
        "tpr": float(np.mean(recall)),
        "fpr": float(np.mean(false_positive_rate)),
    }


def get_metrics(outputs, labels, total_loss, num_tabs, args):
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
    return float(np.mean(np.asarray(y_pred) == np.asarray(y_true)))


def metric_recall(y_pred, y_true, num_classes, average="macro"):
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if average == "micro":
        return float(np.sum(y_pred == y_true) / len(y_true))

    recall_per_class = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        recall_per_class[c] = 0.0 if tp + fn == 0 else tp / (tp + fn)

    if average == "macro":
        return float(np.mean(recall_per_class))
    if average == "weighted":
        class_counts = np.bincount(y_true, minlength=num_classes)
        return float(np.average(recall_per_class, weights=class_counts))
    raise ValueError(f"Unsupported average mode: {average!r}; expected 'macro', 'micro', or 'weighted'.")


def metric_tpr(y_pred, y_true, num_classes, average="macro"):
    return metric_recall(y_pred, y_true, num_classes, average)


def metric_precision(y_pred, y_true, num_classes, average="macro"):
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if average == "micro":
        return float(np.sum(y_pred == y_true) / len(y_true))

    precision_per_class = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        precision_per_class[c] = 0.0 if tp + fp == 0 else tp / (tp + fp)

    if average == "macro":
        return float(np.mean(precision_per_class))
    if average == "weighted":
        class_counts = np.bincount(y_true, minlength=num_classes)
        return float(np.average(precision_per_class, weights=class_counts))
    raise ValueError(f"Unsupported average mode: {average!r}; expected 'macro', 'micro', or 'weighted'.")


def metric_f1(y_pred, y_true, num_classes, average="macro"):
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if average == "micro":
        precision = metric_precision(y_pred, y_true, num_classes, average="micro")
        recall = metric_recall(y_pred, y_true, num_classes, average="micro")
        return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))

    f1_per_class = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fp == 0 or tp + fn == 0:
            f1_per_class[c] = 0.0
        else:
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            f1_per_class[c] = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

    if average == "macro":
        return float(np.mean(f1_per_class))
    if average == "weighted":
        class_counts = np.bincount(y_true, minlength=num_classes)
        return float(np.average(f1_per_class, weights=class_counts))
    raise ValueError(f"Unsupported average mode: {average!r}; expected 'macro', 'micro', or 'weighted'.")


def metric_fpr(y_pred, y_true, num_classes, average="macro"):
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if average == "micro":
        fp_total = np.sum(y_pred != y_true)
        return float(fp_total / len(y_true))

    fpr_per_class = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        fp = np.sum((y_pred == c) & (y_true != c))
        tn = np.sum((y_pred != c) & (y_true != c))
        fpr_per_class[c] = 0.0 if fp + tn == 0 else fp / (fp + tn)

    if average == "macro":
        return float(np.mean(fpr_per_class))
    if average == "weighted":
        total = len(y_true)
        negative_counts = np.array([total - np.sum(y_true == i) for i in range(num_classes)], dtype=np.float64)
        return float(np.average(fpr_per_class, weights=negative_counts))
    raise ValueError(f"Unsupported average mode: {average!r}; expected 'macro', 'micro', or 'weighted'.")


def metric_p_ap(preds, trues, max_k=5):
    """Compute multi-label P@1..P@max_k and AP@1..AP@max_k (in percentage)."""
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(trues, torch.Tensor):
        trues = trues.detach().cpu().numpy()

    results = {}
    num_samples = preds.shape[0]
    tp = {k: 0 for k in range(1, max_k + 1)}

    for i in range(num_samples):
        cur_pred = preds[i]
        cur_true = trues[i]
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
    """Compute micro-averaged precision-recall curve over flattened (N, C) arrays."""
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    scores = np.asarray(probs).ravel()
    y_true = np.asarray(labels).ravel().astype(np.int64)

    order = np.argsort(-scores, kind="stable")
    y_true_sorted = y_true[order]

    tp_cum = np.cumsum(y_true_sorted)
    fp_cum = np.cumsum(1 - y_true_sorted)
    total_positives = y_true.sum()

    precision = tp_cum / (tp_cum + fp_cum)
    recall = tp_cum / total_positives if total_positives > 0 else np.zeros_like(tp_cum, dtype=np.float64)

    precision = np.concatenate(([1.0], precision))
    recall = np.concatenate(([0.0], recall))
    return precision, recall


def micro_average_precision(probs, labels):
    precision, recall = micro_pr_curve(probs, labels)
    recall_diff = np.diff(recall)
    return float(np.sum(recall_diff * precision[1:]))


def reliability_curve(probs, labels, num_bins=10, min_confidence=0.0):
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    scores = np.asarray(probs).ravel()
    y_true = np.asarray(labels).ravel().astype(np.int64)

    keep = scores >= min_confidence
    scores = scores[keep]
    y_true = y_true[keep]

    bin_edges = np.linspace(min_confidence, 1.0, num_bins + 1)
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
    bin_confidence, bin_accuracy, bin_count = reliability_curve(probs, labels, num_bins=num_bins)
    total = bin_count.sum()
    if total == 0:
        return 0.0
    weights = bin_count / total
    return float(np.sum(weights * np.abs(bin_confidence - bin_accuracy)))


def macro_calibration_error(probs, labels, num_bins=10, min_confidence=0.0):
    bin_confidence, bin_accuracy, bin_count = reliability_curve(
        probs, labels, num_bins=num_bins, min_confidence=min_confidence
    )
    valid = bin_count > 0
    if not valid.any():
        return 0.0
    return float(np.mean(np.abs(bin_confidence[valid] - bin_accuracy[valid])))

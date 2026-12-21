"""Contract tests for evaluation metrics (util.get_metrics) and probability export (util.dump_probs)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from util.dump_probs import dump_probs
from util.get_metrics import (
    classification_metrics,
    expected_calibration_error,
    get_metrics,
    macro_calibration_error,
    metric_accuracy,
    metric_f1,
    metric_fpr,
    metric_p_ap,
    metric_precision,
    metric_recall,
    metric_tpr,
    micro_average_precision,
    micro_pr_curve,
)


def test_single_label_metrics_match_hand_worked_example():
    # 4 classes (class 3 absent from both true & pred, class 2 never predicted):
    # y_true = [0, 1, 1, 0, 0]
    # y_pred = [0, 1, 0, 1, 0]
    # Class 0: TP=2, FP=1, FN=1, TN=1 -> P=2/3, R=2/3, F1=2/3, FPR=1/2
    # Class 1: TP=1, FP=1, FN=1, TN=2 -> P=1/2, R=1/2, F1=1/2, FPR=1/3
    # Class 2: TP=0, FP=0, FN=0, TN=5 -> P=0,   R=0,   F1=0,   FPR=0
    # Class 3: TP=0, FP=0, FN=0, TN=5 -> P=0,   R=0,   F1=0,   FPR=0
    y_pred = np.array([0, 1, 0, 1, 0])
    y_true = np.array([0, 1, 1, 0, 0])

    result = classification_metrics(y_pred, y_true, total_loss=0.42, num_classes=4)
    assert result["total_loss"] == pytest.approx(0.42)
    assert result["accuracy"] == pytest.approx(3 / 5)
    assert result["precision"] == pytest.approx((2 / 3 + 1 / 2) / 4)
    assert result["recall"] == pytest.approx((2 / 3 + 1 / 2) / 4)
    assert result["tpr"] == pytest.approx((2 / 3 + 1 / 2) / 4)
    assert result["f1"] == pytest.approx((2 / 3 + 1 / 2) / 4)
    assert result["fpr"] == pytest.approx((1 / 2 + 1 / 3) / 4)


def test_classification_metrics_consistent_with_legacy_per_class_functions():
    rng = np.random.default_rng(2026)
    cases = [
        (np.array([0, 1, 0, 1, 0]), np.array([0, 1, 1, 0, 0]), 4),
        (np.zeros(7, dtype=np.int64), np.zeros(7, dtype=np.int64), 4),
        (np.ones(7, dtype=np.int64), np.zeros(7, dtype=np.int64), 4),
        (rng.integers(0, 95, 2000), rng.integers(0, 93, 2000), 95),
    ]
    for preds, labels, num_classes in cases:
        actual = classification_metrics(preds, labels, 1.234, num_classes)
        assert actual["accuracy"] == pytest.approx(metric_accuracy(preds, labels))
        assert actual["recall"] == pytest.approx(metric_recall(preds, labels, num_classes))
        assert actual["precision"] == pytest.approx(metric_precision(preds, labels, num_classes))
        assert actual["f1"] == pytest.approx(metric_f1(preds, labels, num_classes))
        assert actual["tpr"] == pytest.approx(metric_tpr(preds, labels, num_classes))
        assert actual["fpr"] == pytest.approx(metric_fpr(preds, labels, num_classes))


def test_get_metrics_dispatches_single_and_multi_tab():
    logits = torch.tensor(
        [
            [2.0, 2.0, 0.0, -1.0],
            [0.0, 3.0, 0.0, -1.0],
            [1.0, 0.0, 1.0, -1.0],
            [-2.0, 1.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, -1.0],
        ]
    )
    labels = torch.tensor([[0], [1], [1], [0], [0]])
    preds = logits.softmax(dim=1).argmax(dim=1).numpy()
    expected = classification_metrics(preds, labels.flatten().numpy(), 1.234, 4)
    actual = get_metrics(logits, labels, 1.234, num_tabs=1, args=SimpleNamespace(num_class=4))
    assert actual == expected

    # Multi-tab worked example: 2 samples, 3 classes, top-2 exact matches
    mt_logits = torch.tensor([[3.0, 2.0, 0.1], [0.1, 3.0, 2.0]])
    mt_labels = torch.tensor([[1, 1, 0], [0, 1, 1]])
    mt_metrics = get_metrics(mt_logits, mt_labels, 0.5, num_tabs=2, args=SimpleNamespace(num_class=3))
    assert mt_metrics["total_loss"] == pytest.approx(0.5)
    assert mt_metrics["p@num_tabs"] == pytest.approx(100.0)
    assert mt_metrics["ap@num_tabs"] == pytest.approx(100.0)


def test_pr_curve_average_precision_and_calibration_metrics():
    # Perfect separation: positives scored 0.9, 0.8; negatives scored 0.2, 0.1
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([[1, 0], [0, 1]])
    precision, recall = micro_pr_curve(probs, labels)
    assert precision[0] == 1.0
    assert recall[0] == 0.0
    assert recall[-1] == pytest.approx(1.0)
    assert micro_average_precision(probs, labels) == pytest.approx(1.0)

    # Hand-computed ECE:
    # Scores [0.9, 0.8] -> bin 8 & 9 (labels 1, 1): |0.9-1|=0.1, |0.8-1|=0.2
    # Scores [0.2, 0.1] -> bin 2 & 1 (labels 0, 0): |0.2-0|=0.2, |0.1-0|=0.1
    # Weighted mean = (0.1 + 0.2 + 0.2 + 0.1) / 4 = 0.15
    assert expected_calibration_error(probs, labels, num_bins=10) == pytest.approx(0.15)
    assert macro_calibration_error(probs, labels, num_bins=10, min_confidence=0.5) == pytest.approx(0.15)


def test_dump_probs_roundtrip_single_and_multi_tab(tmp_path):
    logits = torch.tensor([[2.0, 0.0, -2.0], [-1.0, 1.0, 0.0]])
    labels = torch.tensor([0, 1])
    out_single = tmp_path / "sub" / "single.npz"
    dump_probs(logits, labels, num_tabs=1, dump_path=str(out_single))

    data = np.load(out_single)
    assert data["probs"].dtype == np.float32
    assert data["labels"].dtype == np.int64
    assert data["probs"].shape == (2, 3)
    assert np.allclose(data["probs"].sum(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(data["labels"], np.array([[1, 0, 0], [0, 1, 0]], dtype=np.int64))

    mt_labels = torch.tensor([[1, 0, 1], [0, 1, 0]])
    out_multi = tmp_path / "multi.npz"
    dump_probs(logits, mt_labels, num_tabs=2, dump_path=str(out_multi))
    mt_data = np.load(out_multi)
    assert np.allclose(mt_data["probs"], torch.sigmoid(logits).numpy(), atol=1e-6)
    assert np.array_equal(mt_data["labels"], mt_labels.numpy())

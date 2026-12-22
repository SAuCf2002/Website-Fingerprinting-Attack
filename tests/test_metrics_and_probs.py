"""Contract tests for unified evaluation semantics (util.metrics: EvalMetrics, PR curves, dump_probs)."""
from collections.abc import ValuesView

import numpy as np
import pytest
import torch

from util.metrics import (
    EvalMetrics,
    classification_metrics,
    compute_eval_metrics,
    dump_probs,
    micro_average_precision,
    micro_pr_curve,
    primary_metric_name,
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


def test_classification_metrics_handles_degenerate_single_class_cases():
    all_zero = np.zeros(7, dtype=np.int64)
    all_one = np.ones(7, dtype=np.int64)

    perfect = classification_metrics(all_zero, all_zero, 0.0, num_classes=4)
    assert perfect["accuracy"] == pytest.approx(1.0)
    assert perfect["f1"] == pytest.approx(0.25)
    assert perfect["fpr"] == pytest.approx(0.0)

    wrong = classification_metrics(all_one, all_zero, 1.0, num_classes=4)
    assert wrong["accuracy"] == pytest.approx(0.0)
    assert wrong["f1"] == pytest.approx(0.0)
    assert wrong["fpr"] == pytest.approx(0.25)


def test_compute_eval_metrics_dispatches_single_and_multi_tab():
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
    # num_classes defaults to outputs.shape[1]
    single_metrics = compute_eval_metrics(logits, labels, 1.234, num_tabs=1)
    assert isinstance(single_metrics, EvalMetrics)
    assert single_metrics.as_dict() == expected
    assert single_metrics.primary_metric_name == "F1"
    assert single_metrics.primary_score == pytest.approx(expected["f1"])
    assert single_metrics["f1"] == pytest.approx(expected["f1"])
    assert any(line.startswith("F1:") for line in single_metrics.format_lines(decimals=4))
    assert primary_metric_name(1) == "F1"

    # Multi-tab worked example: 2 samples, 3 classes, top-2 exact matches
    mt_logits = torch.tensor([[3.0, 2.0, 0.1], [0.1, 3.0, 2.0]])
    mt_labels = torch.tensor([[1, 1, 0], [0, 1, 1]])
    mt_metrics = compute_eval_metrics(mt_logits, mt_labels, 0.5, num_tabs=2)
    assert isinstance(mt_metrics, EvalMetrics)
    assert mt_metrics.is_multitab
    assert mt_metrics.primary_metric_name == "AP@2"
    assert mt_metrics.primary_score == pytest.approx(100.0)
    assert mt_metrics["total_loss"] == pytest.approx(0.5)
    assert mt_metrics["p@num_tabs"] == pytest.approx(100.0)
    assert mt_metrics["ap@num_tabs"] == pytest.approx(100.0)
    assert mt_metrics.format_lines(decimals=2) == ["P@2:      100.00", "AP@2:     100.00"]
    assert primary_metric_name(2) == "AP@2"


def test_eval_metrics_mapping_protocol_and_immutability():
    """验证单标签与多标签 EvalMetrics 完整遵循只读 Mapping 协议（含 values() 可调用视图）与不可变性。"""
    single_logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 3.0, -0.5]])
    single_labels = torch.tensor([0, 1])
    single_metrics = compute_eval_metrics(single_logits, single_labels, 0.25, num_tabs=1)

    mt_logits = torch.tensor([[3.0, 2.0, 0.1], [0.1, 3.0, 2.0]])
    mt_labels = torch.tensor([[1, 1, 0], [0, 1, 1]])
    mt_metrics = compute_eval_metrics(mt_logits, mt_labels, 0.5, num_tabs=2)

    for metrics in (single_metrics, mt_metrics):
        expected_dict = metrics.as_dict()
        assert list(metrics.keys()) == list(expected_dict.keys())
        values_view = metrics.values()
        assert isinstance(values_view, ValuesView)
        assert list(values_view) == list(expected_dict.values())
        assert list(metrics.items()) == list(expected_dict.items())
        assert dict(metrics) == expected_dict

        # 只读 Mapping 与 frozen dataclass 均禁止原地修改
        with pytest.raises(TypeError):
            metrics["total_loss"] = 999.0  # type: ignore[index]
        with pytest.raises(AttributeError):
            metrics.num_tabs = 99  # type: ignore[misc]


def test_pr_curve_and_average_precision():
    # Perfect separation: positives scored 0.9, 0.8; negatives scored 0.2, 0.1
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([[1, 0], [0, 1]])
    precision, recall = micro_pr_curve(probs, labels)
    assert precision[0] == 1.0
    assert recall[0] == 0.0
    assert recall[-1] == pytest.approx(1.0)
    assert micro_average_precision(probs, labels) == pytest.approx(1.0)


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

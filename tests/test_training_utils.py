"""Contract tests for cleaned training infrastructure utilities."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from util.get_criterion import get_criterion
from util.get_loss import get_test_loss, get_train_loss
from util.get_optimizer import get_optimizer
from util.get_setting import get_setting
from util.learning_rate import EarlyStopping, LearningRateScheduler
from util.str2bool import str2bool


def test_get_criterion_returns_expected_losses():
    ce = get_criterion(SimpleNamespace(model="DF", num_tabs=1, use_label_smoothing=False, label_smoothing=0.0))
    assert isinstance(ce, nn.CrossEntropyLoss)
    assert ce.label_smoothing == 0.0

    ce_smooth = get_criterion(SimpleNamespace(model="CountMamba", num_tabs=1, use_label_smoothing=True, label_smoothing=0.1))
    assert isinstance(ce_smooth, nn.CrossEntropyLoss)
    assert ce_smooth.label_smoothing == pytest.approx(0.1)

    ml = get_criterion(SimpleNamespace(model="RF", num_tabs=2, use_label_smoothing=False, label_smoothing=0.0))
    assert isinstance(ml, nn.MultiLabelSoftMarginLoss)

    stmwf = get_criterion(SimpleNamespace(model="STMWF", num_tabs=1, use_label_smoothing=False, label_smoothing=0.0))
    assert isinstance(stmwf, nn.BCEWithLogitsLoss)

    holmes = get_criterion(SimpleNamespace(model="Holmes", num_tabs=1, use_label_smoothing=False, label_smoothing=0.0))
    assert holmes.__class__.__name__ == "SupConLoss"


def test_get_train_loss_valid_only_feature_mask_ignores_invalid_positions():
    torch.manual_seed(0)
    # Batch of 2, 4 temporal steps, 3 classes.
    # Only step 0 is valid for sample 0, and steps 0..1 are valid for sample 1.
    # Invalid positions are filled with NaN so any accidental selection fails immediately.
    outputs = torch.full((2, 4, 3), float("nan"))
    outputs[0, 0] = torch.tensor([2.0, 0.0, -1.0])
    outputs[1, 0] = torch.tensor([-1.0, 2.0, 0.0])
    outputs[1, 1] = torch.tensor([-1.0, 2.0, 0.0])
    feature_mask = torch.tensor([[True, False, False, False], [True, True, False, False]])
    labels = torch.tensor([0, 1])

    criterion = nn.CrossEntropyLoss()
    args = SimpleNamespace(num_aug=50, use_label_smoothing=False, label_smoothing=0.0)
    loss = get_train_loss(outputs, labels, criterion, num_tabs=1, args=args, feature_mask=feature_mask)

    expected = criterion(
        torch.stack([outputs[0, 0], outputs[1, 0], outputs[1, 1]]),
        torch.tensor([0, 1, 1]),
    )
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)


def test_get_train_loss_feature_mask_raises_when_sample_has_no_valid_position():
    outputs = torch.zeros(2, 4, 3)
    feature_mask = torch.tensor([[True, False, False, False], [False, False, False, False]])
    labels = torch.tensor([0, 1])
    args = SimpleNamespace(num_aug=2, use_label_smoothing=False, label_smoothing=0.0)
    with pytest.raises(ValueError):
        get_train_loss(outputs, labels, nn.CrossEntropyLoss(), num_tabs=1, args=args, feature_mask=feature_mask)


def test_get_train_and_test_loss_standard_single_and_multi_tab():
    criterion_single = nn.CrossEntropyLoss()
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([[0], [1]])
    args = SimpleNamespace(num_aug=1, use_label_smoothing=False, label_smoothing=0.0)

    train_loss = get_train_loss(logits, labels, criterion_single, num_tabs=1, args=args)
    test_loss = get_test_loss(logits, labels, criterion_single, num_tabs=1)
    assert train_loss.item() == pytest.approx(test_loss.item(), abs=1e-6)

    criterion_multi = nn.MultiLabelSoftMarginLoss()
    mt_labels = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    args_smooth = SimpleNamespace(num_aug=1, use_label_smoothing=True, label_smoothing=0.1)
    mt_loss = get_train_loss(logits, mt_labels, criterion_multi, num_tabs=2, args=args_smooth)
    expected_mt = criterion_multi(logits, mt_labels * 0.9 + 0.05)
    assert mt_loss.item() == pytest.approx(expected_mt.item(), abs=1e-6)


def test_get_loss_handles_batch_size_one_and_num_aug_exceeding_seq_len():
    criterion = nn.CrossEntropyLoss()
    args = SimpleNamespace(num_aug=1, use_label_smoothing=False, label_smoothing=0.0)
    single_logits = torch.tensor([[1.5, -0.5]])
    single_label_1d = torch.tensor([0])
    assert torch.isfinite(get_train_loss(single_logits, single_label_1d, criterion, num_tabs=1, args=args))
    assert torch.isfinite(get_test_loss(single_logits, single_label_1d, criterion, num_tabs=1))

    # 3D padding_mask branch when num_aug > seq_len should clamp safely
    torch.manual_seed(0)
    seq_logits = torch.randn(2, 4, 3)
    padding_mask = torch.ones(2, 8)
    labels = torch.tensor([0, 2])
    args_large_aug = SimpleNamespace(num_aug=10, use_label_smoothing=False, label_smoothing=0.0)
    loss = get_train_loss(seq_logits, labels, criterion, num_tabs=1, args=args_large_aug, padding_mask=padding_mask)
    assert torch.isfinite(loss)


def test_get_optimizer_weight_decay_exclusions_and_generic_model_support():
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(2, 4, kernel_size=3)  # weight -> decay, bias -> no_decay
            self.norm = nn.LayerNorm(4)  # 1D + norm -> no_decay
            self.fc = nn.Linear(4, 3)  # weight -> decay, bias -> no_decay
            self.special = nn.Parameter(torch.ones(2, 2))
            self.special._no_weight_decay = True

    model = TinyNet()
    args = SimpleNamespace(
        optimizer="AdamW",
        learning_rate=1e-3,
        weight_decay=0.05,
        use_layer_decay=False,
        layer_decay=0.75,
        model="CustomUnregisteredModel",
    )
    opt = get_optimizer(model, args)
    assert isinstance(opt, torch.optim.AdamW)

    decay_params = [p for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]]
    no_decay_params = [p for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]]
    decay_ids = {id(p) for p in decay_params}
    no_decay_ids = {id(p) for p in no_decay_params}

    assert {id(model.conv.weight), id(model.fc.weight)} == decay_ids
    assert {
        id(model.conv.bias),
        id(model.norm.weight),
        id(model.norm.bias),
        id(model.fc.bias),
        id(model.special),
    } == no_decay_ids


def test_early_stopping_and_lr_scheduler(tmp_path):
    model = nn.Linear(4, 2)
    ckpt = tmp_path / "checkpoint.pth"
    es = EarlyStopping(patience=2, delta=0.0, metric_name="F1")

    es(0.5, model, str(ckpt))
    assert ckpt.exists()
    assert not es.early_stop

    es(0.5, model, str(ckpt))
    assert es.counter == 1
    assert not es.early_stop

    es(0.6, model, str(ckpt))
    assert es.counter == 0
    assert es.best_score == pytest.approx(0.6)

    es(0.55, model, str(ckpt))
    es(0.55, model, str(ckpt))
    assert es.early_stop

    args = SimpleNamespace(
        lradj="cosine",
        train_epochs=10,
        learning_rate=1e-3,
        warmup_epoch=2,
        pretrained_model=None,
    )
    sched = LearningRateScheduler(args)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    sched.step(opt, 1)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.55e-3)
    sched.step(opt, 2)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)
    sched.step(opt, 10)
    assert opt.param_groups[0]["lr"] >= 1e-5
    assert opt.param_groups[0]["lr"] < 1e-3


def test_get_setting_and_str2bool():
    base = SimpleNamespace(
        model="STMWF",
        dataset_id="DF95",
        description="undefended",
        label_smoothing=0.0,
        weight_decay=0.0,
        itr=1,
    )
    assert get_setting(base, 0) == "STMWF_DF95_undefended_ls0.0_wd0.0_it1_0"

    cm_cnn = SimpleNamespace(
        model="CountMambaCNN",
        dataset_id="ATOM18",
        description="undefended",
        count_attention_pools="16,4",
        count_pre_ln=True,
        dropout=0.1,
        droppath=0.2,
        label_smoothing=0.05,
        weight_decay=0.05,
        itr=1,
    )
    setting = get_setting(cm_cnn, 0)
    assert setting.startswith("CountMambaCNN_ATOM18_undefended_")
    assert "attn16-4_global_preln" in setting

    assert str2bool("true") is True
    assert str2bool("0") is False
    assert str2bool(True) is True
    with pytest.raises(ValueError):
        str2bool("maybe")

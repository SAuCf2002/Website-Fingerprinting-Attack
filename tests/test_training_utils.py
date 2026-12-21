"""Contract tests for cleaned training infrastructure utilities."""
import pytest
import torch
import torch.nn as nn

from util.get_optimizer import get_optimizer
from util.get_setting import get_setting
from util.learning_rate import EarlyStopping, LearningRateScheduler
from util.loss import ClassificationLoss
from util.output_redirection import TeeOutput, output_redirection, restore_output
from util.str2bool import str2bool


def test_classification_loss_single_tab_train_smoothing_and_unsmoothed_eval():
    logits = torch.tensor([[2.0, 0.0, -1.0], [-1.0, 2.0, 0.0]])
    labels = torch.tensor([[0], [1]])

    loss_fn = ClassificationLoss(num_tabs=1, label_smoothing=0.1)
    assert not loss_fn.is_multitab

    train_val = loss_fn.train_loss(logits, labels)
    eval_val = loss_fn.eval_loss(logits, labels)

    expected_train = nn.CrossEntropyLoss(label_smoothing=0.1)(logits, torch.tensor([0, 1]))
    expected_eval = nn.CrossEntropyLoss()(logits, torch.tensor([0, 1]))
    assert train_val.item() == pytest.approx(expected_train.item(), abs=1e-6)
    assert eval_val.item() == pytest.approx(expected_eval.item(), abs=1e-6)
    assert train_val.item() != pytest.approx(eval_val.item(), abs=1e-4)


def test_classification_loss_multi_tab_train_smoothing_and_unsmoothed_eval():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    loss_fn = ClassificationLoss(num_tabs=2, label_smoothing=0.1)
    assert loss_fn.is_multitab

    train_val = loss_fn.train_loss(logits, labels)
    eval_val = loss_fn.eval_loss(logits, labels)

    base = nn.MultiLabelSoftMarginLoss()
    assert train_val.item() == pytest.approx(base(logits, labels * 0.9 + 0.05).item(), abs=1e-6)
    assert eval_val.item() == pytest.approx(base(logits, labels).item(), abs=1e-6)


def test_classification_loss_handles_batch_size_one_and_validates_config():
    loss_fn = ClassificationLoss(num_tabs=1, label_smoothing=0.0)
    single_logits = torch.tensor([[1.5, -0.5]])
    single_label_1d = torch.tensor([0])

    assert torch.isfinite(loss_fn.train_loss(single_logits, single_label_1d))
    assert torch.isfinite(loss_fn.eval_loss(single_logits, single_label_1d))

    with pytest.raises(ValueError):
        ClassificationLoss(num_tabs=0)
    with pytest.raises(ValueError):
        ClassificationLoss(num_tabs=1, label_smoothing=-0.1)
    with pytest.raises(ValueError):
        ClassificationLoss(num_tabs=1, label_smoothing=1.0)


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
    opt = get_optimizer(
        model,
        optimizer_name="AdamW",
        learning_rate=1e-3,
        weight_decay=0.05,
    )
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

    with pytest.raises(ValueError):
        get_optimizer(model, optimizer_name="UnknownOpt", learning_rate=1e-3)


def test_early_stopping_tracks_improvement_and_patience(tmp_path):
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


def test_lr_scheduler_cosine_constant_and_validation():
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)

    sched = LearningRateScheduler(
        lradj="cosine",
        train_epochs=10,
        learning_rate=1e-3,
        warmup_epoch=2,
    )
    sched.step(opt, 1)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.55e-3)
    sched.step(opt, 2)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)
    sched.step(opt, 10)
    assert opt.param_groups[0]["lr"] >= 1e-5
    assert opt.param_groups[0]["lr"] < 1e-3

    const_sched = LearningRateScheduler(lradj="constant", train_epochs=5, learning_rate=2e-3)
    const_sched.step(opt, 3)
    assert opt.param_groups[0]["lr"] == pytest.approx(2e-3)

    skipped_sched = LearningRateScheduler(
        lradj="cosine",
        train_epochs=10,
        learning_rate=1e-3,
        warmup_epoch=3,
        skip_warmup=True,
    )
    skipped_sched.step(opt, 1)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)

    with pytest.raises(ValueError):
        LearningRateScheduler(lradj="custom", train_epochs=10, learning_rate=1e-3)


def test_get_setting_formats_generic_and_optional_tags():
    assert (
        get_setting(
            model="STMWF",
            dataset_id="DF95",
            description="undefended",
            label_smoothing=0.0,
            weight_decay=0.0,
            itr=1,
            itr_idx=0,
        )
        == "STMWF_DF95_undefended_ls0.0_wd0.0_it1_0"
    )

    assert (
        get_setting(
            model="Holmes",
            dataset_id="DF95",
            description="undefended",
            weight_decay=0.0,
            itr=1,
            itr_idx=0,
        )
        == "Holmes_DF95_undefended_wd0.0_it1_0"
    )

    assert (
        get_setting(
            model="CountMambaCNN",
            dataset_id="ATOM18",
            description="undefended",
            label_smoothing=0.05,
            weight_decay=0.05,
            itr=1,
            itr_idx=0,
            extra_tags=("attn16-4", "preln"),
        )
        == "CountMambaCNN_ATOM18_undefended_attn16-4_preln_ls0.05_wd0.05_it1_0"
    )


def test_str2bool_parses_truthy_falsy_and_rejects_invalid():
    assert str2bool("true") is True
    assert str2bool("0") is False
    assert str2bool(True) is True
    with pytest.raises(ValueError):
        str2bool("maybe")


def test_output_redirection_mirrors_to_file_and_restores(tmp_path):
    log_path = tmp_path / "logs" / "process.txt"
    try:
        output_redirection(log_path)
        written = print("hello-tee-check")
        assert written is None
        assert isinstance(__import__("sys").stdout, TeeOutput)
        assert __import__("sys").stdout.write("abc") == 3
    finally:
        restore_output()

    content = log_path.read_text(encoding="utf-8")
    assert "hello-tee-check" in content
    assert "abc" in content

"""Contract tests for dual-format checkpoint loading and unwrapping (util.get_checkpoint)."""
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from util.get_checkpoint import (
    get_checkpoint_indicator,
    load_checkpoint_state_dict,
    resolve_checkpoint,
    unwrap_state_dict,
)


def _make_sample_model():
    return nn.Sequential(
        nn.Conv1d(2, 4, kernel_size=3),
        nn.BatchNorm1d(4),
        nn.Flatten(),
        nn.Linear(4 * 6, 3),
    )


def _run_forward_to_bump_bn_buffers(model):
    model.train()
    x = torch.randn(2, 2, 8)
    _ = model(x)
    model.eval()


def test_load_raw_ordered_dict_preserves_float32_weights_and_int64_buffers(tmp_path):
    model = _make_sample_model()
    _run_forward_to_bump_bn_buffers(model)
    expected = model.state_dict()
    assert expected["1.num_batches_tracked"].dtype == torch.int64
    assert expected["1.num_batches_tracked"].item() == 1

    ckpt_path = tmp_path / "checkpoint.pth"
    torch.save(expected, ckpt_path)

    loaded = load_checkpoint_state_dict(ckpt_path)
    assert isinstance(loaded, OrderedDict)
    assert list(loaded.keys()) == list(expected.keys())
    for key, ref in expected.items():
        assert loaded[key].dtype == ref.dtype
        assert torch.equal(loaded[key], ref)

    target = _make_sample_model()
    target.load_state_dict(loaded, strict=True)


def test_load_wrapper_dict_unwraps_model_key_and_preserves_dtypes(tmp_path):
    model = _make_sample_model()
    _run_forward_to_bump_bn_buffers(model)
    expected = model.state_dict()

    wrapper = {
        "model": expected,
        "config": {"wtcm_num_rows": 18, "count_pre_ln": True},
        "variant": "atom18",
        "actual_seed": 0,
        "epoch": 42,
        "valid": {"f1": 0.985},
    }
    ckpt_path = tmp_path / "best.pt"
    torch.save(wrapper, ckpt_path)

    loaded = load_checkpoint_state_dict(ckpt_path)
    assert isinstance(loaded, OrderedDict)
    assert list(loaded.keys()) == list(expected.keys())
    for key, ref in expected.items():
        assert loaded[key].dtype == ref.dtype
        assert torch.equal(loaded[key], ref)

    target = _make_sample_model()
    target.load_state_dict(loaded, strict=True)


def test_unwrap_state_dict_rejects_malformed_inputs():
    with pytest.raises(ValueError):
        unwrap_state_dict(["not", "a", "mapping"])
    with pytest.raises(ValueError):
        unwrap_state_dict({})
    with pytest.raises(ValueError):
        unwrap_state_dict({"model": "not-a-state-dict"})
    with pytest.raises(ValueError):
        unwrap_state_dict({"weight": torch.zeros(2), "epoch": 5})


def test_get_checkpoint_indicator_parses_single_and_multi_tab_metrics(tmp_path):
    single_file = tmp_path / "single_results.txt"
    single_file.write_text("Accuracy: 0.910000\nF1:        0.905123\n", encoding="utf-8")
    assert get_checkpoint_indicator(single_file, num_tabs=1) == pytest.approx(0.905123)

    multi_file = tmp_path / "multi_results.txt"
    multi_file.write_text("P@3: 82.500000\nAP@3: 79.125000\n", encoding="utf-8")
    assert get_checkpoint_indicator(multi_file, num_tabs=3) == pytest.approx(79.125)

    assert get_checkpoint_indicator(tmp_path / "missing.txt", num_tabs=1) is None


def test_resolve_checkpoint_loads_wrapper_pretrained_model(tmp_path):
    model = _make_sample_model()
    expected = model.state_dict()
    pretrained_path = tmp_path / "external" / "best.pt"
    pretrained_path.parent.mkdir(parents=True)
    torch.save({"model": expected, "epoch": 10}, pretrained_path)

    setting_dir = tmp_path / "ckpts" / "exp_demo"
    setting_dir.mkdir(parents=True)
    (setting_dir / "test_results.txt").write_text("F1: 0.8800\n", encoding="utf-8")

    args = SimpleNamespace(
        checkpoints=str(tmp_path / "ckpts"),
        pretrained_model=str(pretrained_path),
        is_training=False,
        use_pretrained=False,
        num_tabs=1,
    )
    state_dict, best_score, save_path = resolve_checkpoint(args, "exp_demo")
    assert best_score == pytest.approx(0.88)
    assert save_path == str(setting_dir / "checkpoint.pth")
    for key, ref in expected.items():
        assert torch.equal(state_dict[key], ref)

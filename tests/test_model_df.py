"""模型惰性注册表与 DF 自包含架构契约测试。"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from model import REGISTERED_MODELS, get_model_class
from util.checkpoint import load_checkpoint_state_dict


def test_model_registry_loads_df_and_rejects_unknown() -> None:
    """验证模型注册表可按名惰性加载 DF，并对未知模型抛出 ValueError。"""
    assert "DF" in REGISTERED_MODELS
    model_cls = get_model_class("DF")
    model = model_cls(num_class=5, seq_len=5000)
    assert isinstance(model, torch.nn.Module)

    with pytest.raises(ValueError, match="Unsupported model"):
        get_model_class("NonExistentModel")


def test_df_forward_shape_and_input_validation() -> None:
    """验证 DF 前向输出形状与非法 seq_len / 输入通道数的防御性报错。"""
    model_cls = get_model_class("DF")
    model = model_cls(num_class=7, seq_len=5000)
    model.eval()

    x = torch.randn(3, 5000, 1)
    mask = torch.ones(3, 5000, dtype=torch.bool)
    with torch.no_grad():
        logits = model(x, mask)
    assert logits.shape == (3, 7)

    with pytest.raises(ValueError, match="seq_len"):
        model_cls(num_class=7, seq_len=3000)

    with pytest.raises(ValueError, match="expects"):
        model(torch.randn(2, 5000, 2))


def test_df_strict_checkpoint_roundtrip(tmp_path: Path) -> None:
    """验证 DF 保存的 state_dict 可经 load_checkpoint_state_dict 与 strict=True 精确重载。"""
    torch.manual_seed(42)
    model_cls = get_model_class("DF")
    source = model_cls(num_class=4, seq_len=5000).eval()
    probe = torch.randn(2, 5000, 1)
    with torch.no_grad():
        expected = source(probe)

    ckpt_path = tmp_path / "df_checkpoint.pth"
    torch.save(source.state_dict(), ckpt_path)

    restored = model_cls(num_class=4, seq_len=5000).eval()
    state_dict = load_checkpoint_state_dict(ckpt_path, map_location="cpu")
    restored.load_state_dict(state_dict, strict=True)
    with torch.no_grad():
        actual = restored(probe)
    assert torch.equal(expected, actual)

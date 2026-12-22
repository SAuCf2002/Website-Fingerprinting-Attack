"""早期基线模型（AWF / TikTok / VarCNN / ARES / TMWF）契约与端到端闭环测试。

覆盖工单 #21–#25 验收标准：
1. 模型注册表惰性加载与显式必选参数校验（缺失 `seq_len`/`num_tabs` 快速抛出 `TypeError`）；
2. 各模型前向输出形状、非法 `seq_len` / 通道数 / 类别数防御性报错；
3. ARES 训练期随机平移受 PyTorch 种子控制且评估期严格确定；TMWF 多标签 query 数量适配；
4. `strict=True` 权重保存与重载数值精确一致；
5. 通过统一 `Engine` 在合成 HDF5 Model Feature Dataset 上跑通训练、权重落盘与评估闭环。
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from conftest import create_synthetic_dataset, make_engine_config, make_paths
from engine import Engine
from model import REGISTERED_MODELS, get_model_class
from util.checkpoint import load_checkpoint_state_dict
from util.workspace import RunWorkspace

EARLY_BASELINES: tuple[tuple[str, int, int, str, float, dict[str, int]], ...] = (
    ("AWF", 3_000, 1, "RMSprop", 8e-4, {}),
    ("TikTok", 5_000, 1, "Adamax", 2e-3, {}),
    ("VarCNN", 5_000, 2, "Adam", 1e-3, {}),
    ("ARES", 10_000, 1, "Adam", 5e-4, {}),
    ("TMWF", 30_720, 1, "Adam", 5e-4, {"num_tabs": 1}),
)


@pytest.mark.parametrize(
    ("model_name", "seq_len", "num_channels", "_opt", "_lr", "extra_init"),
    EARLY_BASELINES,
)
def test_early_baseline_registry_forward_and_validation(
    model_name: str,
    seq_len: int,
    num_channels: int,
    _opt: str,
    _lr: float,
    extra_init: dict[str, int],
) -> None:
    """验证 5 个基线模型均已注册、拒绝缺失必选参数、前向形状正确且拦截非法输入。"""
    assert model_name in REGISTERED_MODELS
    model_cls = get_model_class(model_name)

    # 遵循单一事实来源原则：缺失 seq_len 等必选维度参数时必须快速抛出 TypeError
    with pytest.raises(TypeError):
        model_cls(num_class=4)

    model = model_cls(num_class=5, seq_len=seq_len, **extra_init).eval()
    x = torch.randn(2, seq_len, num_channels)
    mask = torch.ones(2, seq_len, dtype=torch.bool)
    with torch.no_grad():
        logits = model(x, mask)
    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()

    with pytest.raises(ValueError, match="num_class"):
        model_cls(num_class=0, seq_len=seq_len, **extra_init)
    with pytest.raises(ValueError, match="seq_len"):
        model_cls(num_class=5, seq_len=seq_len - 10, **extra_init)
    with pytest.raises(ValueError, match="expects"):
        model(torch.randn(2, seq_len, num_channels + 1))


@pytest.mark.parametrize(
    ("model_name", "seq_len", "num_channels", "_opt", "_lr", "extra_init"),
    EARLY_BASELINES,
)
def test_early_baseline_strict_checkpoint_roundtrip(
    tmp_path: Path,
    model_name: str,
    seq_len: int,
    num_channels: int,
    _opt: str,
    _lr: float,
    extra_init: dict[str, int],
) -> None:
    """验证 5 个基线模型保存的 state_dict 均可通过 strict=True 精确重载并复现前向输出。"""
    torch.manual_seed(123)
    model_cls = get_model_class(model_name)
    source = model_cls(num_class=4, seq_len=seq_len, **extra_init).eval()
    probe = torch.randn(2, seq_len, num_channels)
    with torch.no_grad():
        expected = source(probe)

    ckpt_path = tmp_path / f"{model_name.lower()}_checkpoint.pth"
    torch.save(source.state_dict(), ckpt_path)

    restored = model_cls(num_class=4, seq_len=seq_len, **extra_init).eval()
    state_dict = load_checkpoint_state_dict(ckpt_path, map_location="cpu")
    restored.load_state_dict(state_dict, strict=True)
    with torch.no_grad():
        actual = restored(probe)
    assert torch.equal(expected, actual)


def test_ares_eval_is_deterministic_and_train_roll_is_seed_controlled() -> None:
    """验证 ARES 评估期无随机平移（两次前向严格一致），训练期平移受 PyTorch 随机种子控制。"""
    model_cls = get_model_class("ARES")
    model = model_cls(num_class=4, seq_len=10_000)
    probe = torch.randn(2, 10_000, 1)

    model.eval()
    with torch.no_grad():
        eval_out_1 = model(probe)
        eval_out_2 = model(probe)
    assert torch.equal(eval_out_1, eval_out_2)

    model.train()
    torch.manual_seed(99)
    train_out_a = model(probe)
    torch.manual_seed(99)
    train_out_b = model(probe)
    assert torch.equal(train_out_a, train_out_b)


def test_tmwf_supports_multitab_queries_and_rejects_invalid_num_tabs() -> None:
    """验证 TMWF 根据 num_tabs 创建解码器 query 并在多标签场景输出 (B, num_class)。"""
    model_cls = get_model_class("TMWF")
    with pytest.raises(TypeError):
        model_cls(num_class=4, seq_len=30_720)
    with pytest.raises(ValueError, match="num_tabs"):
        model_cls(num_class=4, seq_len=30_720, num_tabs=0)

    model = model_cls(num_class=6, seq_len=30_720, num_tabs=3).eval()
    assert model.query_pos_embed.shape == (3, 256)
    with torch.no_grad():
        logits = model(torch.randn(2, 30_720, 1))
    assert logits.shape == (2, 6)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    ("model_name", "seq_len", "num_channels", "optimizer_name", "lr", "_extra_init"),
    EARLY_BASELINES,
)
def test_early_baseline_end_to_end_engine_train_and_eval(
    tmp_path: Path,
    model_name: str,
    seq_len: int,
    num_channels: int,
    optimizer_name: str,
    lr: float,
    _extra_init: dict[str, int],
) -> None:
    """验证 5 个基线模型均可通过统一 Engine 完成合成特征集训练、权重落盘与纯评估重载。"""
    paths = make_paths(tmp_path)
    dataset_id = f"SYN_{model_name}"
    dataset_dir = paths.data_root / dataset_id
    # TMWF 额外覆盖多标签（num_tabs=2）路径以同时校验 query_pos_embed 透传与 MultiLabelSoftMarginLoss
    num_tabs = 2 if model_name == "TMWF" else 1
    create_synthetic_dataset(
        dataset_dir,
        num_samples=4,
        seq_len=seq_len,
        num_channels=num_channels,
        num_class=4,
        num_tabs=num_tabs,
    )

    workspace = RunWorkspace.from_params(
        paths,
        model=model_name,
        dataset_id=dataset_id,
        description="smoke",
        weight_decay=0.0,
        itr=1,
        itr_idx=0,
    )
    train_cfg = make_engine_config(
        dataset_dir,
        model=model_name,
        is_training=True,
        train_overrides={
            "train_epochs": 1,
            "optimizer": optimizer_name,
            "learning_rate": lr,
        },
    )
    with Engine(train_cfg) as engine:
        train_metrics = engine.run(workspace)

    assert workspace.checkpoint_path.is_file()
    assert train_metrics.primary_score >= 0.0

    # 纯评估模式从落盘权重 strict=True 重载并复现测试结果
    eval_cfg = make_engine_config(dataset_dir, model=model_name, is_training=False)
    with Engine(eval_cfg) as engine:
        eval_metrics = engine.run(workspace)
    assert eval_metrics.primary_score == pytest.approx(train_metrics.primary_score)

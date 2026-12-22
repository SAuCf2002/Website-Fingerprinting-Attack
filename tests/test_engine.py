"""统一网站指纹分类引擎（engine/ 接缝）契约与行为测试。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from conftest import create_synthetic_dataset as _create_synthetic_df_dataset
from conftest import make_engine_config as _make_test_config
from conftest import make_paths as _make_paths
from conftest import make_train_config as _make_train_config

from data_provider import DatasetMetadata
from engine import Engine, EngineConfig
from util.checkpoint import load_checkpoint_state_dict
from util.metrics import EvalMetrics
from util.workspace import RunWorkspace


class _TinyLinearModel(nn.Module):
    """极小线性测试模型，便于快速验证 Engine 接缝边界行为。"""

    def __init__(self, metadata: DatasetMetadata) -> None:
        super().__init__()
        self.proj = nn.Linear(metadata.seq_len * metadata.num_channels, metadata.num_class)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        del padding_mask
        return self.proj(x.reshape(x.shape[0], -1))


def test_df_engine_run_train_test_checkpoint_and_probs_loop(tmp_path: Path) -> None:
    """验证 Engine.run() 在极小合成数据上跑通训练、验证、测试、checkpoint 保存/strict重载、报告与概率导出。"""
    dataset_dir = tmp_path / "data" / "synthetic_df"
    _create_synthetic_df_dataset(dataset_dir, num_samples=6, seq_len=5000, num_class=3)

    paths = _make_paths(tmp_path)
    dump_path = tmp_path / "probs" / "df_test_probs.npz"
    config = _make_test_config(dataset_dir, dump_probs_path=dump_path)
    workspace = RunWorkspace.for_setting(paths, "DF_synth_unit_wd0.0_it1_0")

    with Engine(config) as engine:
        metrics = engine.run(workspace)

        assert isinstance(metrics, EvalMetrics)
        assert metrics.primary_metric_name == "F1"
        assert workspace.checkpoint_path.is_file()
        assert workspace.report_path.is_file()
        assert workspace.summary_path.is_file()
        assert dump_path.is_file()

        assert "accuracy" in metrics and "f1" in metrics and "total_loss" in metrics
        saved_probs = np.load(dump_path)
        assert saved_probs["probs"].shape == (6, 3)
        assert saved_probs["labels"].shape == (6, 3)

        # 验证保存的权重可经 strict=True 无损重载
        state_dict = load_checkpoint_state_dict(workspace.checkpoint_path, map_location="cpu")
        engine.model.load_state_dict(state_dict, strict=True)


def test_eval_only_mode_does_not_require_train_split_or_train_config(tmp_path: Path) -> None:
    """验证纯评估模式无需 TrainConfig 且仅需 TEST 数据集。"""
    dataset_dir = tmp_path / "data" / "test_only_df"
    _create_synthetic_df_dataset(dataset_dir, splits=("TEST",), num_samples=4, seq_len=5000, num_class=3)

    paths = _make_paths(tmp_path)
    # 纯评估调用方直接构造 EngineConfig，无需填写任何训练超参
    config = EngineConfig(
        model="DF",
        dataset_root=dataset_dir,
        data_type="MTAF",
        device="cpu",
        batch_size=2,
        num_workers=0,
        use_amp=False,
    )
    assert not config.is_training
    workspace = RunWorkspace.for_setting(paths, "DF_eval_only")

    with Engine(config) as engine:
        assert engine.metadata.num_class == 3
        assert engine.metadata.seq_len == 5000
        metrics = engine.test(workspace)
        assert isinstance(metrics, EvalMetrics)
        assert 0.0 <= metrics["accuracy"] <= 1.0


def test_optional_model_hooks_are_delegated(tmp_path: Path) -> None:
    """验证模型实现可选钩子时，引擎正确委托自定义训练/评估损失、原型准备与 logits 映射。"""
    dataset_dir = tmp_path / "data" / "tiny_hooks"
    _create_synthetic_df_dataset(dataset_dir, num_samples=4, seq_len=16, num_class=2)

    hook_calls = {"train_loss": 0, "eval_loss": 0, "prepare_eval": 0, "predict_logits": 0}

    class HookedDummyModel(nn.Module):
        def __init__(self, metadata: DatasetMetadata) -> None:
            super().__init__()
            self.proj = nn.Linear(metadata.seq_len * metadata.num_channels, metadata.num_class)

        def forward(
            self,
            x: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del padding_mask
            main = self.proj(x.reshape(x.shape[0], -1))
            aux = main * 0.5
            return main, aux

        def compute_train_loss(
            self,
            outputs: tuple[torch.Tensor, torch.Tensor],
            labels: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del padding_mask
            hook_calls["train_loss"] += 1
            main, aux = outputs
            return nn.functional.cross_entropy(main, labels) + 0.5 * nn.functional.cross_entropy(aux, labels)

        def compute_eval_loss(
            self,
            outputs: tuple[torch.Tensor, torch.Tensor],
            labels: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del padding_mask
            hook_calls["eval_loss"] += 1
            return nn.functional.cross_entropy(outputs[0], labels)

        def prepare_eval(self, train_loader, device: torch.device) -> None:
            del train_loader, device
            hook_calls["prepare_eval"] += 1

        def predict_logits(self, outputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            hook_calls["predict_logits"] += 1
            return outputs[0]

    paths = _make_paths(tmp_path)
    config = _make_test_config(dataset_dir, model="HookedDummy", train_overrides={"learning_rate": 1e-2})
    workspace = RunWorkspace.for_setting(paths, "hooked")

    with Engine(config, model_factory=HookedDummyModel) as engine:
        engine.run(workspace)

    assert hook_calls["train_loss"] > 0
    assert hook_calls["eval_loss"] > 0
    assert hook_calls["prepare_eval"] >= 2  # vali + test 各调用一次
    assert hook_calls["predict_logits"] > 0


def test_gradient_accumulation_and_validation_guards(tmp_path: Path) -> None:
    """验证梯度累积（含尾部非整除窗口）、非法累积步数拒绝与空训练批保护。"""
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        _make_train_config(gradient_accumulation_steps=0)

    dataset_dir = tmp_path / "data" / "grad_accum"
    # 6 样本、batch_size=2 共 3 步；accum_steps=2 覆盖整除边界（step 2）与尾部边界（step 3）
    _create_synthetic_df_dataset(dataset_dir, num_samples=6, seq_len=16, num_class=3)
    paths = _make_paths(tmp_path)
    workspace = RunWorkspace.for_setting(paths, "grad_accum_run")

    config = _make_test_config(
        dataset_dir,
        model="TinyLinear",
        batch_size=2,
        train_overrides={"gradient_accumulation_steps": 2, "train_epochs": 1},
    )
    with Engine(config, model_factory=_TinyLinearModel) as engine:
        assert isinstance(engine.model, _TinyLinearModel)
        before = engine.model.proj.weight.detach().clone()
        metrics = engine.run(workspace)
        after = engine.model.proj.weight.detach().clone()
        assert not torch.equal(before, after)
        assert np.isfinite(metrics.total_loss)

    # batch_size > num_samples 且 drop_last=True 触发 0 batches 保护
    empty_batch_cfg = _make_test_config(dataset_dir, model="TinyLinear", batch_size=10)
    with Engine(empty_batch_cfg, model_factory=_TinyLinearModel) as engine:
        with pytest.raises(RuntimeError, match="0 batches"):
            engine.train(workspace)


def test_non_finite_train_loss_and_gradient_are_skipped(tmp_path: Path) -> None:
    """验证训练中出现非有限 loss 或非有限梯度时跳过更新且不污染参数。"""
    dataset_dir = tmp_path / "data" / "nonfinite_train"
    _create_synthetic_df_dataset(dataset_dir, num_samples=6, seq_len=16, num_class=2)
    paths = _make_paths(tmp_path)

    class FlakyStepModel(_TinyLinearModel):
        def __init__(self, metadata: DatasetMetadata) -> None:
            super().__init__(metadata)
            self.step_count = 0

        def compute_train_loss(self, outputs, labels, padding_mask=None):
            del padding_mask
            self.step_count += 1
            base = nn.functional.cross_entropy(outputs, labels)
            if self.step_count == 1:
                # 第 1 步返回 NaN loss，触发非有限 loss 跳过
                return base * float("nan")
            if self.step_count == 2:
                # 第 2 步注入 NaN 梯度，触发 clip_grad_norm_ 非有限梯度跳过
                self.proj.weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))
            return base

    config = _make_test_config(dataset_dir, model="FlakyStep", batch_size=2)
    workspace = RunWorkspace.for_setting(paths, "flaky_step")

    with Engine(config, model_factory=FlakyStepModel) as engine:
        assert isinstance(engine.model, FlakyStepModel)
        metrics = engine.run(workspace)
        assert torch.isfinite(engine.model.proj.weight).all()
        assert np.isfinite(metrics.total_loss)


def test_non_finite_validation_loss_stops_training_early(tmp_path: Path) -> None:
    """验证验证阶段出现非有限损失时立即中止训练，不继续跑完剩余轮次。"""
    dataset_dir = tmp_path / "data" / "nonfinite_val"
    _create_synthetic_df_dataset(dataset_dir, num_samples=4, seq_len=16, num_class=2)
    paths = _make_paths(tmp_path)

    class NanEvalModel(_TinyLinearModel):
        def compute_eval_loss(self, outputs, labels, padding_mask=None):
            del outputs, labels, padding_mask
            return torch.tensor(float("nan"))

    config = _make_test_config(
        dataset_dir,
        model="NanEval",
        batch_size=2,
        train_overrides={"train_epochs": 5, "patience": 5},
    )
    workspace = RunWorkspace.for_setting(paths, "nan_eval")

    with Engine(config, model_factory=NanEvalModel) as engine:
        stats = engine.train(workspace)
        assert stats.completed_epochs == 1


def test_use_pretrained_resumes_from_workspace_checkpoint(tmp_path: Path) -> None:
    """验证 use_pretrained=True 续训流程：加载已有工作区权重并继承历史最佳分数。"""
    dataset_dir = tmp_path / "data" / "resume_ds"
    _create_synthetic_df_dataset(dataset_dir, num_samples=4, seq_len=16, num_class=2)
    paths = _make_paths(tmp_path)
    workspace = RunWorkspace.for_setting(paths, "resume_run")

    config = _make_test_config(dataset_dir, model="TinyLinear", batch_size=2)
    with Engine(config, model_factory=_TinyLinearModel) as engine:
        engine.run(workspace)
    assert workspace.checkpoint_path.is_file()
    assert workspace.report_path.is_file()
    assert workspace.state_path.is_file()

    # 将 run_state.json 中的历史最佳验证分写为 1.0，续训时若当前分数未超越则不覆盖原权重
    import json

    saved_before = load_checkpoint_state_dict(workspace.checkpoint_path, map_location="cpu")
    state = workspace.read_state()
    assert state is not None
    state["best_val_score"] = 1.0
    workspace.state_path.write_text(json.dumps(state), encoding="utf-8")

    with Engine(config, model_factory=_TinyLinearModel) as engine:
        engine.run(workspace, use_pretrained=True)

    saved_after = load_checkpoint_state_dict(workspace.checkpoint_path, map_location="cpu")
    for key, tensor in saved_before.items():
        assert torch.equal(saved_after[key], tensor)


def test_multitab_end_to_end_training_and_eval(tmp_path: Path) -> None:
    """验证多标签页（num_tabs=2）端到端训练、AP@2 早停、概率导出与报告回读。"""
    dataset_dir = tmp_path / "data" / "multitab_ds"
    _create_synthetic_df_dataset(
        dataset_dir,
        num_samples=6,
        seq_len=16,
        num_class=4,
        num_tabs=2,
    )
    paths = _make_paths(tmp_path)
    dump_path = tmp_path / "probs" / "mt_probs.npz"
    workspace = RunWorkspace.for_setting(paths, "TinyLinear_MT2_unit_wd0.0_it1_0")
    config = _make_test_config(
        dataset_dir,
        model="TinyLinear",
        batch_size=2,
        dump_probs_path=dump_path,
        train_overrides={"label_smoothing": 0.1},
    )

    with Engine(config, model_factory=_TinyLinearModel) as engine:
        metrics = engine.run(workspace)

    assert isinstance(metrics, EvalMetrics)
    assert metrics.is_multitab
    assert metrics.primary_metric_name == "AP@2"
    state = workspace.read_state()
    assert state is not None
    assert state["test_primary_score"] == pytest.approx(metrics.primary_score, abs=1e-4)
    assert state["best_val_score"] is not None
    assert workspace.read_best_metric(num_tabs=2) == pytest.approx(state["best_val_score"], abs=1e-6)

    saved = np.load(dump_path)
    assert saved["probs"].shape == (6, 4)
    assert saved["labels"].shape == (6, 4)
    assert (saved["probs"] >= 0.0).all() and (saved["probs"] <= 1.0).all()


def test_cuda_device_fails_fast_when_unavailable(tmp_path: Path) -> None:
    """验证默认/显式请求 cuda 且当前无可用 GPU 时直接报错，不静默降级到 CPU。"""
    if torch.cuda.is_available():
        pytest.skip("CUDA is available in this environment")

    dataset_dir = tmp_path / "data" / "no_cuda"
    _create_synthetic_df_dataset(dataset_dir, splits=("TEST",), num_samples=2, seq_len=5000, num_class=2)
    config = _make_test_config(dataset_dir, is_training=False, device="cuda")

    with pytest.raises(RuntimeError, match="CUDA"):
        Engine(config)

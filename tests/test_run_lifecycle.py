"""Run Workspace 权重与结果生命周期契约（经 `Engine.run()` 接缝观察产物目录）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from conftest import create_synthetic_dataset, make_engine_config, make_paths

from data_provider import DatasetMetadata
from engine import Engine
from util.workspace import RunWorkspace


class _ScriptedModel(nn.Module):
    """极小线性模型；`prepare_eval` 每轮评估触发一次，据此按脚本注入异常。"""

    nan_evals: frozenset[int] = frozenset()
    crash_eval: int | None = None

    def __init__(self, metadata: DatasetMetadata) -> None:
        """按数据集元数据构造单层线性分类器。"""
        super().__init__()
        self.proj = nn.Linear(metadata.seq_len * metadata.num_channels, metadata.num_class)
        self.eval_count = 0

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """展平输入后线性分类。"""
        del padding_mask
        return self.proj(x.reshape(x.shape[0], -1))

    def prepare_eval(self, train_loader, device: torch.device) -> None:
        """评估轮次计数，按脚本模拟中断。"""
        del train_loader, device
        self.eval_count += 1
        if self.eval_count == self.crash_eval:
            raise KeyboardInterrupt

    def compute_eval_loss(self, outputs, labels, padding_mask=None):
        """脚本指定的评估轮返回 NaN 损失。"""
        del padding_mask
        loss = nn.functional.cross_entropy(outputs, labels)
        return loss * float("nan") if self.eval_count in self.nan_evals else loss


def _factory(*, nan_evals=(), crash_eval=None):
    """构造带脚本化异常的模型工厂。"""

    def build(metadata: DatasetMetadata) -> _ScriptedModel:
        model = _ScriptedModel(metadata)
        model.nan_evals = frozenset(nan_evals)
        model.crash_eval = crash_eval
        return model

    return build


@pytest.fixture
def setup(tmp_path: Path):
    """合成数据集、隔离工作区与训练配置。"""
    dataset_dir = tmp_path / "data" / "ds"
    create_synthetic_dataset(dataset_dir, num_samples=4, seq_len=16, num_class=2)
    workspace = RunWorkspace.for_setting(make_paths(tmp_path), "run")
    config = make_engine_config(dataset_dir, model="Scripted", train_overrides={"train_epochs": 3})
    return dataset_dir, workspace, config


def _run(config, workspace, factory=None, **kwargs):
    """经 `Engine.run()` 接缝执行一次实验。"""
    with Engine(config, model_factory=factory or _factory()) as engine:
        return engine.run(workspace, **kwargs)


def _snapshot(workspace: RunWorkspace) -> dict[str, bytes]:
    """读取工作区内受保护产物的原始字节。"""
    paths = (workspace.checkpoint_path, workspace.report_path, workspace.state_path, workspace.summary_path)
    return {path.name: path.read_bytes() for path in paths}


def test_run_that_saves_no_weights_fails_and_leaves_previous_run_untouched(setup) -> None:
    """没存出权重的运行报错，且上一次运行的产物原样保留。"""
    _, workspace, config = setup
    _run(config, workspace)
    before = _snapshot(workspace)

    with pytest.raises(RuntimeError, match="没有存出任何权重"):
        _run(config, workspace, _factory(nan_evals={1}))

    assert _snapshot(workspace) == before


def test_non_finite_after_a_save_tests_best_weights_and_records_reason(setup) -> None:
    """已存权重后出现非有限损失：照常测试并记录中止原因。"""
    _, workspace, config = setup
    _run(config, workspace, _factory(nan_evals={2}))

    assert "非有限" in workspace.read_state()["abort_reason"]
    assert "Aborted:" in workspace.report_path.read_text(encoding="utf-8")


def test_first_overwrite_removes_the_previous_training_report(setup) -> None:
    """首次覆盖权重时旧训练报告与状态一并删除。"""
    _, workspace, config = setup
    _run(config, workspace)

    # 第二次运行在首次存权重之后被中断：目录里不得出现新权重配旧报告
    with pytest.raises(KeyboardInterrupt):
        _run(config, workspace, _factory(crash_eval=2))

    assert workspace.checkpoint_path.is_file()
    assert not workspace.report_path.exists()
    assert not workspace.state_path.exists()
    assert workspace.summary_path.is_file()


def test_resume_that_never_improves_tests_the_resumed_weights(setup) -> None:
    """续训无提升时用续训权重测试，且不读历史分数。"""
    _, workspace, config = setup
    _run(config, workspace)
    weights_before = workspace.checkpoint_path.read_bytes()
    # 伪造一个无法超越的历史分数：续训不得读取任何历史文件
    workspace.state_path.write_text('{"num_tabs": 1, "best_val_score": 1e9}', encoding="utf-8")
    frozen = make_engine_config(
        config.dataset_root,
        model="Scripted",
        train_overrides={"train_epochs": 2, "learning_rate": 1e-12},
    )

    _run(frozen, workspace, use_pretrained=True)

    assert workspace.checkpoint_path.read_bytes() == weights_before
    state = workspace.read_state()
    assert state is not None
    assert state["best_val_score"] <= 1.0
    assert state["abort_reason"] is None


def test_resume_rejects_weights_with_non_finite_validation(setup) -> None:
    """续训权重验证结果非有限时报错且不改动产物。"""
    _, workspace, config = setup
    _run(config, workspace)
    before = _snapshot(workspace)

    with pytest.raises(RuntimeError, match="续训权重"):
        _run(config, workspace, _factory(nan_evals={1}), use_pretrained=True)

    assert _snapshot(workspace) == before


def test_evaluation_writes_a_record_and_never_rewrites_training_results(setup, tmp_path: Path) -> None:
    """纯评估只写 Evaluation Record，不改写训练结果。"""
    dataset_dir, workspace, config = setup
    _run(config, workspace)
    report = workspace.report_path.read_bytes()
    state = workspace.state_path.read_bytes()
    evaluation = make_engine_config(dataset_dir, model="Scripted", is_training=False)
    record_path = workspace.checkpoint_dir / "eval_p100.json"

    _run(evaluation, workspace)

    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["time_percent"] == 100
    assert record["checkpoint"] == str(workspace.checkpoint_path.resolve())
    assert "f1" in record["test_metrics"]
    assert record["timestamp"]

    # 外部权重评估到同一工作区：记录按百分比命名并覆盖，训练结果保持原样
    external = tmp_path / "external.pth"
    external.write_bytes(workspace.checkpoint_path.read_bytes())
    _run(evaluation, workspace, pretrained_model=external)

    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["checkpoint"] == str(external.resolve())
    assert workspace.report_path.read_bytes() == report
    assert workspace.state_path.read_bytes() == state
    assert str(external.resolve()) in workspace.summary_path.read_text(encoding="utf-8")

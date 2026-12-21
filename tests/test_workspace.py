"""Run Workspace 深模块（util.workspace）接缝契约测试。"""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

from util.metrics import EvalMetrics
from util.paths import ProjectPaths
from util.workspace import RunSummary, RunWorkspace


def _make_paths(tmp_path: Path) -> ProjectPaths:
    return ProjectPaths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "checkpoints",
        output_root=tmp_path / "results",
    )


def test_workspace_from_params_formats_generic_and_optional_tags(tmp_path: Path) -> None:
    """验证 RunWorkspace.from_params 确定性命名（通用字段、省略 label_smoothing、extra_tags）。"""
    paths = _make_paths(tmp_path)

    ws_std = RunWorkspace.from_params(
        paths,
        model="STMWF",
        dataset_id="DF95",
        description="undefended",
        label_smoothing=0.0,
        weight_decay=0.0,
        itr=1,
        itr_idx=0,
    )
    assert ws_std.setting == "STMWF_DF95_undefended_ls0.0_wd0.0_it1_0"
    assert ws_std.checkpoint_path == paths.checkpoint_root / ws_std.setting / "checkpoint.pth"
    assert ws_std.process_log_path == paths.checkpoint_root / ws_std.setting / "process.txt"
    assert ws_std.report_path == paths.checkpoint_root / ws_std.setting / "test_results.txt"
    assert ws_std.summary_path == paths.output_root / ws_std.setting / "result_classification.txt"

    ws_no_ls = RunWorkspace.from_params(
        paths,
        model="Holmes",
        dataset_id="DF95",
        description="undefended",
        weight_decay=0.0,
        itr=1,
        itr_idx=0,
    )
    assert ws_no_ls.setting == "Holmes_DF95_undefended_wd0.0_it1_0"

    ws_tags = RunWorkspace.from_params(
        paths,
        model="CountMambaCNN",
        dataset_id="ATOM18",
        description="undefended",
        label_smoothing=0.05,
        weight_decay=0.05,
        itr=1,
        itr_idx=0,
        extra_tags=("attn16-4", "", "preln"),
    )
    assert ws_tags.setting == "CountMambaCNN_ATOM18_undefended_attn16-4_preln_ls0.05_wd0.05_it1_0"


def test_capture_logs_mirrors_and_preserves_pytest_capsys(tmp_path: Path, capsys) -> None:
    """验证 capture_logs 同时写入 process.txt 与原流，且退出时恢复进入前流而非 sys.__stdout__。"""
    paths = _make_paths(tmp_path)
    ws = RunWorkspace.for_setting(paths, "tee_demo")

    stdout_before = sys.stdout
    stderr_before = sys.stderr

    # disabled 模式不创建文件且不触碰标准流
    with ws.capture_logs(enabled=False) as disabled_path:
        assert disabled_path is None
        assert sys.stdout is stdout_before
    assert not ws.process_log_path.exists()

    with ws.capture_logs(enabled=True) as log_path:
        assert log_path == ws.process_log_path
        print("hello-workspace-stdout")
        print("hello-workspace-stderr", file=sys.stderr)

    # 退出后必须精确恢复到进入前的 pytest 捕获流
    assert sys.stdout is stdout_before
    assert sys.stderr is stderr_before

    # 验证 capsys 依然正常工作，未被 sys.__stdout__ 破坏
    print("after-capture-still-captured")
    captured = capsys.readouterr()
    assert "hello-workspace-stdout" in captured.out
    assert "after-capture-still-captured" in captured.out
    assert "hello-workspace-stderr" in captured.err

    log_content = ws.process_log_path.read_text(encoding="utf-8")
    assert "hello-workspace-stdout" in log_content
    assert "hello-workspace-stderr" in log_content
    assert "after-capture-still-captured" not in log_content


def test_resolve_checkpoint_semantics_across_fresh_resume_and_external_modes(tmp_path: Path) -> None:
    """验证全新训练、本地续训、外部微调与外部纯评估 4 种 checkpoint 解析语义。"""
    paths = _make_paths(tmp_path)
    model = nn.Linear(4, 2)
    expected = model.state_dict()

    # 1) 全新训练：创建目录、不加载权重、无历史基线
    ws_fresh = RunWorkspace.for_setting(paths, "fresh_run")
    res_fresh = ws_fresh.resolve_checkpoint(is_training=True)
    assert res_fresh.state_dict is None
    assert res_fresh.best_score is None
    assert res_fresh.loaded_path is None
    assert res_fresh.save_path == ws_fresh.checkpoint_path
    assert ws_fresh.checkpoint_dir.is_dir()

    # 2) 本地续训：加载工作区权重并读取同目录历史 test_results.txt 基线
    torch.save(expected, ws_fresh.checkpoint_path)
    ws_fresh.report_path.write_text("F1: 0.880000\n", encoding="utf-8")
    res_resume = ws_fresh.resolve_checkpoint(is_training=True, use_pretrained=True, num_tabs=1)
    assert res_resume.best_score == pytest.approx(0.88)
    assert res_resume.loaded_path == ws_fresh.checkpoint_path
    for key, ref in expected.items():
        assert torch.equal(res_resume.state_dict[key], ref)

    # 3) 外部微调（封装 dict 格式）：加载外部权重，但绝不继承当前目录旧 test_results.txt 基线
    external_ckpt = tmp_path / "external" / "best.pt"
    external_ckpt.parent.mkdir(parents=True)
    torch.save({"model": expected, "epoch": 10}, external_ckpt)

    res_finetune = ws_fresh.resolve_checkpoint(
        is_training=True,
        pretrained_model=external_ckpt,
        use_pretrained=True,
        num_tabs=1,
    )
    assert res_finetune.best_score is None
    assert res_finetune.loaded_path == external_ckpt
    assert res_finetune.save_path == ws_fresh.checkpoint_path
    for key, ref in expected.items():
        assert torch.equal(res_finetune.state_dict[key], ref)

    # 4) 外部纯评估：loaded_path 指向外部文件（供报告统计真实体积），且不提前创建空目录
    ws_ext_eval = RunWorkspace.for_setting(paths, "external_eval_run")
    res_ext_eval = ws_ext_eval.resolve_checkpoint(
        is_training=False,
        pretrained_model=external_ckpt,
        num_tabs=1,
    )
    assert res_ext_eval.best_score is None
    assert res_ext_eval.loaded_path == external_ckpt
    assert not ws_ext_eval.checkpoint_dir.exists()


def test_record_result_and_read_best_metric_roundtrip(tmp_path: Path) -> None:
    """验证单标签与多标签评估报告写入、汇总追加、真实权重体积统计与历史指标回读。"""
    paths = _make_paths(tmp_path)

    # 单标签工作区 + 外部权重体积校验
    ext_ckpt = tmp_path / "external_weights.pth"
    ext_ckpt.write_bytes(b"0" * 1024)
    ws_single = RunWorkspace.for_setting(paths, "DF_DF95_undefended_ls0.0_wd0.0_it1_0")
    single_summary = RunSummary(
        setting=ws_single.setting,
        metrics=EvalMetrics(
            num_tabs=1,
            values={
                "total_loss": 0.12,
                "accuracy": 0.95,
                "recall": 0.94,
                "precision": 0.96,
                "f1": 0.948125,
                "tpr": 0.94,
                "fpr": 0.001,
            },
        ),
        num_params=12345,
        train_loss=0.10,
        vali_loss=0.11,
        total_train_time=125.0,
        train_epochs=5,
        checkpoint_file=ext_ckpt,
    )
    report_text = ws_single.record_result(single_summary)
    assert "Model Size: 0.00MB" in report_text
    assert ws_single.read_best_metric(num_tabs=1) == pytest.approx(0.948125)
    assert ws_single.setting in ws_single.summary_path.read_text(encoding="utf-8")

    # 多标签工作区
    ws_multi = RunWorkspace.for_setting(paths, "RF_MT3_undefended_ls0.0_wd0.0_it1_0")
    multi_summary = RunSummary(
        setting=ws_multi.setting,
        metrics=EvalMetrics(
            num_tabs=3,
            values={"total_loss": 0.30, "p@num_tabs": 82.5, "ap@num_tabs": 79.125},
        ),
        num_params=54321,
    )
    ws_multi.record_result(multi_summary)
    assert ws_multi.read_best_metric(num_tabs=3) == pytest.approx(79.125)

    # 缺失报告返回 None
    ws_empty = RunWorkspace.for_setting(paths, "missing_run")
    assert ws_empty.read_best_metric(num_tabs=1) is None

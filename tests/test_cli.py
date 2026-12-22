"""统一 CLI 入口（run.py）端到端测试。"""
from __future__ import annotations

from pathlib import Path

from conftest import create_synthetic_dataset
import run


def test_cli_train_then_eval_end_to_end_with_log_redirection(tmp_path: Path) -> None:
    """验证 run.main 跑通 DF 训练→保存→日志留痕→纯测试模式 strict=True 重载完整闭环。"""
    data_root = tmp_path / "data"
    ckpt_root = tmp_path / "checkpoints"
    out_root = tmp_path / "results"
    dataset_id = "DF_Synth_Unit"
    create_synthetic_dataset(
        data_root / dataset_id,
        num_samples=4,
        seq_len=5000,
        num_channels=1,
        num_class=2,
        seed=123,
    )

    train_argv = [
        "--model", "DF",
        "--dataset_id", dataset_id,
        "--description", "e2e",
        "--data_root", str(data_root),
        "--checkpoint_root", str(ckpt_root),
        "--output_root", str(out_root),
        "--is_training", "True",
        "--device", "cpu",
        "--train_epochs", "1",
        "--batch_size", "2",
        "--learning_rate", "0.001",
        "--redirect_output_to_checkpoint", "True",
    ]
    train_results = run.main(train_argv)
    assert len(train_results) == 1
    assert 0.0 <= train_results[0]["accuracy"] <= 1.0

    # 验证日志重定向记录了排序后的 CLI 参数留痕，且 checkpoint 与结果报告均已落盘
    setting_dir = next(ckpt_root.iterdir())
    process_log = (setting_dir / "process.txt").read_text(encoding="utf-8")
    assert "dataset_id: DF_Synth_Unit" in process_log
    assert (setting_dir / "checkpoint.pth").is_file()
    assert (setting_dir / "test_results.txt").is_file()

    # 纯评估模式自动加载上述 checkpoint 并复用同一 setting 输出一致指标
    eval_argv = [
        "--model", "DF",
        "--dataset_id", dataset_id,
        "--description", "e2e",
        "--data_root", str(data_root),
        "--checkpoint_root", str(ckpt_root),
        "--output_root", str(out_root),
        "--is_training", "False",
        "--device", "cpu",
        "--batch_size", "2",
    ]
    eval_results = run.main(eval_argv)
    assert len(eval_results) == 1
    assert eval_results[0]["accuracy"] == train_results[0]["accuracy"]
    assert abs(eval_results[0]["total_loss"] - train_results[0]["total_loss"]) < 1e-6


def test_cli_model_kwargs_seam_immutability_extra_tags_and_fail_fast(tmp_path: Path) -> None:
    """验证 CountMambaCNN 开关经 run.py → EngineConfig.model_kwargs → build_model 透传，且误传给其他模型快速报错。"""
    import pytest

    from data_provider import DatasetMetadata
    from engine.config import build_model
    from util.paths import resolve_project_paths

    paths = resolve_project_paths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "ckpt",
        output_root=tmp_path / "out",
    )

    # 1. CountMambaCNN 显式开关透传与目录区分标签
    parsed = run.build_parser().parse_args([
        "--model", "CountMambaCNN",
        "--dataset_id", "ATOM18_Syn",
        "--is_training", "False",
        "--device", "cpu",
        "--count_pre_ln", "True",
        "--count_attention_pools", "1,1",
    ])
    cfg = run._build_engine_config(parsed, paths)
    assert cfg.model_kwargs["count_pre_ln"] is True
    assert cfg.model_kwargs["count_attention_pools"] == "1,1"
    with pytest.raises(TypeError):
        cfg.model_kwargs["count_pre_ln"] = False  # type: ignore[index]
    assert run._collect_extra_tags(parsed) == ("preln", "attn1-1")

    # 默认开关不污染目录名
    parsed_default = run.build_parser().parse_args([
        "--model", "CountMambaCNN",
        "--dataset_id", "ATOM18_Syn",
        "--is_training", "False",
        "--device", "cpu",
    ])
    assert run._collect_extra_tags(parsed_default) == ()

    # 2. 误将 CountMambaCNN 专属开关传给 DF 时，build_model 立即抛出 ValueError 快速失败
    meta_df = DatasetMetadata(
        num_class=5,
        seq_len=5000,
        num_tabs=1,
        num_channels=1,
        num_samples=4,
        is_multitab=False,
    )
    with pytest.raises(ValueError, match="does not accept model_kwargs"):
        build_model("DF", meta_df, model_kwargs={"count_pre_ln": True})

    # 3. 经 build_model 透传 model_kwargs 可正确构造 133-key 因果 CountMambaCNN
    from test_model_countmambacnn import _FakeMamba3Block

    meta_cmc = DatasetMetadata(
        num_class=10,
        seq_len=128,
        num_tabs=1,
        num_channels=18,
        num_samples=4,
        is_multitab=False,
    )
    cmc = build_model(
        "CountMambaCNN",
        meta_cmc,
        model_kwargs={
            "count_pre_ln": True,
            "count_attention_pools": "1,1",
            "mamba_factory": _FakeMamba3Block,
        },
    )
    assert cmc.causal is True
    assert cmc.pre_ln is True
    assert len(cmc.state_dict()) == 133

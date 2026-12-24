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


def test_cli_model_arg_seam_coercion_extra_tags_lazy_import_and_fail_fast(tmp_path: Path) -> None:
    """验证通用 --model_arg 透传、类型自动转换、确定性 extra_tags、惰性导入及快速失败契约。"""
    import sys

    import pytest

    from data_provider import DatasetMetadata
    from engine.config import build_model
    from util.cli import format_model_arg_tags, parse_model_args
    from util.paths import resolve_project_paths

    paths = resolve_project_paths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "ckpt",
        output_root=tmp_path / "out",
    )

    # 1. 已移除的模型专属 flag 不再被解析器接受
    parser = run.build_parser()
    for removed_flag in ("--count_pre_ln", "--count_attention_pools", "--prefix_mask_mode"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([
                "--model", "CountMambaCNN",
                "--dataset_id", "ATOM18_Syn",
                "--is_training", "False",
                removed_flag, "True",
            ])
        assert exc_info.value.code == 2

    # 2. 解析 --model_arg 与生成 extra_tags 保持惰性导入，不提前导入模型子包
    saved_cmc_mods = {
        name: mod for name, mod in sys.modules.items()
        if name == "model.CountMambaCNN" or name.startswith("model.CountMambaCNN.")
    }
    for name in list(saved_cmc_mods):
        sys.modules.pop(name, None)
    try:
        parsed = parser.parse_args([
            "--model", "CountMambaCNN",
            "--dataset_id", "ATOM18_Syn",
            "--is_training", "False",
            "--device", "cpu",
            "--model_arg", "count_pre_ln=True",
            "--model_arg", "count_attention_pools=1,1",
            "--model_arg", "dropout=0.25",
            "--model_arg", "wtcm_num_rows=17",
            "--model_arg", "prefix_mask_mode=valid",
        ])
        cfg = run._build_engine_config(parsed, paths)
        assert cfg.model_kwargs["count_pre_ln"] == "True"
        assert cfg.model_kwargs["count_attention_pools"] == "1,1"
        assert cfg.model_kwargs["dropout"] == "0.25"
        assert cfg.model_kwargs["wtcm_num_rows"] == "17"
        assert cfg.model_kwargs["prefix_mask_mode"] == "valid"
        with pytest.raises(TypeError):
            cfg.model_kwargs["count_pre_ln"] = "False"  # type: ignore[index]

        tags = format_model_arg_tags(parse_model_args(parsed.model_arg))
        assert tags == (
            "count_attention_pools=1-1",
            "count_pre_ln=True",
            "dropout=0.25",
            "prefix_mask_mode=valid",
            "wtcm_num_rows=17",
        )
        # 尚未调用 build_model 时，model.CountMambaCNN 仍未加载
        assert "model.CountMambaCNN" not in sys.modules
    finally:
        sys.modules.update(saved_cmc_mods)

    # 3. 重复传入同一 --model_arg 键时后者覆盖前者；格式非法立即报 ValueError
    assert parse_model_args(["count_pre_ln=True", "count_pre_ln=False"]) == {"count_pre_ln": "False"}
    assert format_model_arg_tags({}) == ()
    for bad_arg in ("no_equals", "=value", "123bad=1"):
        with pytest.raises(ValueError, match="model_arg"):
            parse_model_args([bad_arg])

    # 4. 误将未知键或不可转换值传给 build_model 时，立即抛出 ValueError 快速失败
    meta_df = DatasetMetadata(
        num_class=5,
        seq_len=5000,
        num_tabs=1,
        num_channels=1,
        num_samples=4,
        is_multitab=False,
        feature_shape=(5000, 1),
    )
    with pytest.raises(ValueError, match="does not accept model_kwargs"):
        build_model("DF", meta_df, model_kwargs={"count_pre_ln": "True"})

    # 5. build_model 按目标模型 __init__ 注解自动转换 bool/int/float/str，并拒绝非法字符串值
    from test_model_countmambacnn import _FakeMamba3Block

    meta_cmc = DatasetMetadata(
        num_class=10,
        seq_len=128,
        num_tabs=1,
        num_channels=18,
        num_samples=4,
        is_multitab=False,
        feature_shape=(128, 18),
    )
    cmc = build_model(
        "CountMambaCNN",
        meta_cmc,
        model_kwargs={
            "count_pre_ln": "True",
            "count_attention_pools": "1,1",
            "dropout": "0.25",
            "wtcm_num_rows": "17",
            "prefix_mask_mode": "valid",
            "mamba_factory": _FakeMamba3Block,
        },
    )
    assert cmc.causal is True
    assert cmc.pre_ln is True
    assert cmc.input_rows == 17
    assert cmc.prefix_mask_mode == "valid"
    assert len(cmc.state_dict()) == 133

    # 非法 bool / int / float 字符串快速失败
    with pytest.raises(ValueError):
        build_model("CountMambaCNN", meta_cmc, model_kwargs={"count_pre_ln": "not_a_bool", "mamba_factory": _FakeMamba3Block})
    with pytest.raises(ValueError):
        build_model("CountMambaCNN", meta_cmc, model_kwargs={"wtcm_num_rows": "abc", "mamba_factory": _FakeMamba3Block})
    with pytest.raises(ValueError):
        build_model("CountMambaCNN", meta_cmc, model_kwargs={"dropout": "nan_str", "mamba_factory": _FakeMamba3Block})


def _log_run_argv(tmp_path: Path, *extra: str) -> list[str]:
    """构造开启日志镜像的极小 DF 运行参数（同一 `tmp_path` 落到同一 Run Workspace）。"""
    data_dir = tmp_path / "data" / "DF_Synth_Log"
    if not data_dir.exists():
        create_synthetic_dataset(data_dir, num_samples=4, seq_len=5000, num_class=2)
    return [
        "--model", "DF",
        "--dataset_id", "DF_Synth_Log",
        "--data_root", str(tmp_path / "data"),
        "--checkpoint_root", str(tmp_path / "checkpoints"),
        "--output_root", str(tmp_path / "results"),
        "--device", "cpu",
        "--train_epochs", "1",
        "--batch_size", "2",
        "--redirect_output_to_checkpoint", "True",
        *extra,
    ]


def _read_process_log(tmp_path: Path) -> str:
    """读取唯一 Run Workspace 中的 `process.txt`。"""
    return next((tmp_path / "checkpoints").iterdir()).joinpath("process.txt").read_text(encoding="utf-8")


def test_cli_eval_run_appends_to_training_log(tmp_path: Path) -> None:
    """纯评估运行追加写日志，训练日志保留。"""
    run.main(_log_run_argv(tmp_path, "--is_training", "True"))
    train_log = _read_process_log(tmp_path)

    run.main(_log_run_argv(tmp_path, "--is_training", "False"))

    log = _read_process_log(tmp_path)
    assert log.startswith(train_log)
    assert "is_training: False" in log[len(train_log):]


def test_cli_resume_run_appends_to_training_log(tmp_path: Path) -> None:
    """续训运行追加写日志，此前的训练日志保留。"""
    run.main(_log_run_argv(tmp_path, "--is_training", "True"))
    train_log = _read_process_log(tmp_path)

    run.main(_log_run_argv(tmp_path, "--is_training", "True", "--use_pretrained", "True"))

    log = _read_process_log(tmp_path)
    assert log.startswith(train_log)
    assert "use_pretrained: True" in log[len(train_log):]


def test_cli_fresh_training_overwrites_previous_log(tmp_path: Path) -> None:
    """全新训练覆盖旧日志。"""
    run.main(_log_run_argv(tmp_path, "--is_training", "True"))
    log_path = next((tmp_path / "checkpoints").iterdir()) / "process.txt"
    log_path.write_text("stale-log-marker\n", encoding="utf-8")

    run.main(_log_run_argv(tmp_path, "--is_training", "True"))

    log = _read_process_log(tmp_path)
    assert "stale-log-marker" not in log
    assert "is_training: True" in log

"""统一 CLI 入口（run.py）端到端测试。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from conftest import create_synthetic_dataset, write_h5_split

import engine.config as engine_config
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


class _LinearProbe(nn.Module):
    """只依赖类别数的极小线性模型。"""

    def __init__(self, num_class: int) -> None:
        """按类别数构造分类头。"""
        super().__init__()
        self.head = nn.Linear(16, num_class)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """展平输入后线性分类。"""
        del padding_mask
        return self.head(x.reshape(x.shape[0], -1))


def _probe_argv(tmp_path: Path, *extra: str) -> list[str]:
    """探针模型的 `run.py` 参数。"""
    return [
        "--model", "DF",
        "--dataset_id", "ds",
        "--data_root", str(tmp_path / "data"),
        "--checkpoint_root", str(tmp_path / "checkpoints"),
        "--output_root", str(tmp_path / "results"),
        "--device", "cpu",
        "--batch_size", "2",
        "--train_epochs", "1",
        *extra,
    ]


def _write_splits(dataset_dir: Path, train_y: np.ndarray, test_y: np.ndarray) -> None:
    """写入 TEST 标签分布可与 TRAIN 不同的合成数据集。"""
    dataset_dir.mkdir(parents=True)
    for split, y in (("TRAIN", train_y), ("VALID", train_y), ("TEST", test_y)):
        X = np.random.default_rng(0).standard_normal((len(y), 16, 1))
        write_h5_split(dataset_dir / f"{split}.h5", X, y, last_indexs=np.full(len(y), 15))


def _multihot(*active: tuple[int, ...]) -> np.ndarray:
    """按每条样本的激活类别构造 4 类多标签矩阵。"""
    y = np.zeros((len(active), 4), dtype=np.int64)
    for row, classes in enumerate(active):
        y[row, list(classes)] = 1
    return y


@pytest.fixture
def probe_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """让模型注册表返回极小探针模型。"""
    monkeypatch.setattr(engine_config, "get_model_class", lambda _name: _LinearProbe)


@pytest.mark.usefixtures("probe_model")
def test_evaluation_uses_the_tab_count_recorded_by_training(tmp_path: Path) -> None:
    """TEST 的最大激活标签数小于 TRAIN 时，纯评估仍按训练时的 K 计算。"""
    _write_splits(
        tmp_path / "data" / "ds",
        _multihot((0, 1, 2), (1, 2, 3), (0, 3), (1, 2)),
        _multihot((0, 1), (2, 3)),
    )
    run.main(_probe_argv(tmp_path, "--is_training", "True"))

    metrics = run.main(_probe_argv(tmp_path, "--is_training", "False"))[0]
    assert metrics.primary_metric_name == "AP@3"



@pytest.mark.usefixtures("probe_model")
def test_evaluation_builds_the_model_with_the_recorded_class_count(tmp_path: Path) -> None:
    """TEST 缺少编号最大的类别时，纯评估仍按训练时的类别数构造模型。"""
    _write_splits(tmp_path / "data" / "ds", np.array([0, 1, 2, 2]), np.array([0, 1]))
    run.main(_probe_argv(tmp_path, "--is_training", "True"))

    assert run.main(_probe_argv(tmp_path, "--is_training", "False"))[0].primary_metric_name == "F1"


@pytest.mark.usefixtures("probe_model")
def test_evaluation_of_a_workspace_without_a_record_warns_and_infers_from_test(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """旧工作区没有记录时沿用从 TEST 推断的行为并告警。"""
    _write_splits(
        tmp_path / "data" / "ds",
        _multihot((0, 1, 2), (1, 2, 3), (0, 3), (1, 2)),
        _multihot((0, 1), (2, 3)),
    )
    run.main(_probe_argv(tmp_path, "--is_training", "True"))
    next((tmp_path / "checkpoints").glob("*/task_shape.json")).unlink()
    capsys.readouterr()

    metrics = run.main(_probe_argv(tmp_path, "--is_training", "False"))[0]

    assert metrics.primary_metric_name == "AP@2"
    assert "[Warning]" in capsys.readouterr().out


@pytest.mark.usefixtures("probe_model")
def test_external_weights_keep_the_tab_count_of_the_test_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """外部权重跨标签页数评估时按 TEST 的 K 计算，并打印记录与数据两边的值。"""
    _write_splits(
        tmp_path / "data" / "ds",
        _multihot((0, 1, 2), (1, 2, 3), (0, 3), (1, 2)),
        _multihot((0, 1), (2, 3)),
    )
    run.main(_probe_argv(tmp_path, "--is_training", "True"))
    checkpoint = next((tmp_path / "checkpoints").glob("*/checkpoint.pth"))
    capsys.readouterr()

    metrics = run.main(
        _probe_argv(
            tmp_path, "--is_training", "False", "--description", "other",
            "--pretrained_model", str(checkpoint),
        )
    )[0]

    assert metrics.primary_metric_name == "AP@2"
    out = capsys.readouterr().out
    assert "num_class=4, num_tabs=3" in out
    assert "num_class=4, num_tabs=2" in out


@pytest.mark.usefixtures("probe_model")
def test_evaluation_rejects_data_with_more_classes_than_recorded(tmp_path: Path) -> None:
    """待评数据的类别超出本工作区训练记录时明确报错。"""
    dataset_dir = tmp_path / "data" / "ds"
    _write_splits(dataset_dir, np.array([0, 1, 1, 0]), np.array([0, 1]))
    run.main(_probe_argv(tmp_path, "--is_training", "True"))
    # 训练之后把 TEST 换成多出类别 2 的数据
    write_h5_split(
        dataset_dir / "TEST.h5", np.zeros((2, 16, 1)), np.array([0, 2]), last_indexs=np.full(2, 15)
    )

    with pytest.raises(ValueError, match="类别"):
        run.main(_probe_argv(tmp_path, "--is_training", "False"))


@pytest.mark.usefixtures("probe_model")
@pytest.mark.parametrize(
    ("switch", "mentions_rename"), [("False", False), ("True", True)], ids=["plain", "suffixed"]
)
def test_resume_without_weights_warns_and_trains_from_scratch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], switch: str, mentions_rename: bool
) -> None:
    """续训找不到权重时指明目录并告警，照常从头训练。"""
    _write_splits(tmp_path / "data" / "ds", np.array([0, 1, 1, 0]), np.array([0, 1]))

    run.main(
        _probe_argv(
            tmp_path, "--is_training", "True", "--use_pretrained", "True", "--prefix_sampling", switch
        )
    )

    out = capsys.readouterr().out
    directory = next((tmp_path / "checkpoints").iterdir())
    warning = next(line for line in out.splitlines() if "[Warning]" in line)
    assert str(directory) in warning
    assert ("改名" in warning) is mentions_rename
    assert (directory / "checkpoint.pth").is_file()

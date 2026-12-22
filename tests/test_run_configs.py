"""`run_configs/launcher.py` 共享启动器与 `run_configs/df.py` 扁平启动脚本单元测试。

所有测试统一经由 `run_model_launcher` / `df.main` 与可注入 `runner` seam 验证行为，
不依赖内部私有拼装函数，也不在测试中拉起真实训练子进程。
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

import run
from run_configs import countmamba as countmamba_launcher
from run_configs import countmambacnn as countmambacnn_launcher
from run_configs import df as df_launcher
from run_configs.launcher import PROJECT_ROOT, ModelLaunchSpec, run_model_launcher


def test_df_launcher_emits_valid_run_cli_args_via_runner_seam() -> None:
    """验证 DF 启动器经 runner seam 发出的完整命令可被 `run.build_parser()` 无误解析。"""
    recorded: list[tuple[list[str], Path]] = []

    def fake_runner(cmd: list[str], cwd: Path) -> None:
        recorded.append((cmd, cwd))

    exit_code = df_launcher.main(
        [
            "--datasets",
            "DF_Undefended",
            "--description",
            "smoke",
            "--is_training",
            "False",
            "--device",
            "cpu",
            "--data_root",
            "/tmp/wfa_data",
            "--checkpoint_root",
            "/tmp/wfa_ckpt",
            "--output_root",
            "/tmp/wfa_out",
        ],
        runner=fake_runner,
    )

    assert exit_code == 0
    assert len(recorded) == 1
    cmd, cwd = recorded[0]
    assert cwd == PROJECT_ROOT
    assert cmd[0] == sys.executable
    assert Path(cmd[1]).name == "run.py"

    parsed = run.build_parser().parse_args(cmd[2:])
    assert parsed.model == "DF"
    assert parsed.dataset_id == "DF_Undefended"
    assert parsed.description == "smoke"
    assert parsed.is_training is False
    assert parsed.device == "cpu"
    assert parsed.data_root == "/tmp/wfa_data"
    assert parsed.checkpoint_root == "/tmp/wfa_ckpt"
    assert parsed.output_root == "/tmp/wfa_out"


def test_dry_run_prints_suite_commands_without_invoking_runner(capsys) -> None:
    """验证 `--dry-run` 按所选套件打印全部命令且绝不触发 runner 执行。"""
    called = False

    def fail_if_called(cmd: list[str], cwd: Path) -> None:
        nonlocal called
        called = True

    exit_code = df_launcher.main(["--suite", "standard", "--dry-run"], runner=fail_if_called)

    assert exit_code == 0
    assert called is False
    out = capsys.readouterr().out
    assert f"[{len(df_launcher.STANDARD_DATASETS)}/{len(df_launcher.STANDARD_DATASETS)}]" in out
    assert "--model DF" in out
    assert "run.py" in out


def test_inline_list_base_args_expand_cartesian_with_unique_descriptions() -> None:
    """验证模型 `base_args` 中的列表值按笛卡尔积展开并仅将扫参维度拼入 description 后缀。"""
    spec = ModelLaunchSpec(
        name="SweepDemo",
        base_args={
            "model": "DF",
            "learning_rate": ["0.001", "0.002"],
            "batch_size": ["64", "128"],
        },
        suites={"demo": ("DS_A",)},
        default_suite="demo",
        default_description="demo",
    )
    recorded_cmds: list[list[str]] = []

    exit_code = run_model_launcher(
        spec,
        ["--suite", "demo"],
        runner=lambda cmd, _cwd: recorded_cmds.append(cmd),
    )

    assert exit_code == 0
    assert len(recorded_cmds) == 4
    parsed_runs = [run.build_parser().parse_args(cmd[2:]) for cmd in recorded_cmds]
    descriptions = [item.description for item in parsed_runs]
    assert descriptions == [
        "demo_learning_rate0.001_batch_size64",
        "demo_learning_rate0.001_batch_size128",
        "demo_learning_rate0.002_batch_size64",
        "demo_learning_rate0.002_batch_size128",
    ]
    assert {(item.learning_rate, item.batch_size) for item in parsed_runs} == {
        (0.001, 64),
        (0.001, 128),
        (0.002, 64),
        (0.002, 128),
    }


def test_passthrough_args_forward_verbatim_without_polluting_description() -> None:
    """验证 `--` 后的透传参数原样转发给 `run.py` 且不污染 description，同时 `--` 前拼写错误立即报错。"""
    recorded_cmds: list[list[str]] = []

    exit_code = df_launcher.main(
        [
            "--datasets",
            "DF_Undefended",
            "--description",
            "clean",
            "--",
            "--itr",
            "3",
            "--seed",
            "42",
            "--use_amp",
            "True",
        ],
        runner=lambda cmd, _cwd: recorded_cmds.append(cmd),
    )

    assert exit_code == 0
    assert len(recorded_cmds) == 1
    parsed = run.build_parser().parse_args(recorded_cmds[0][2:])
    assert parsed.description == "clean"
    assert parsed.itr == 3
    assert parsed.seed == 42
    assert parsed.use_amp is True

    # `--` 之前出现未知选项（含已移除的 --grid）时由 argparse 立即拦截
    with pytest.raises(SystemExit) as exc_info:
        df_launcher.main(["--grid", "learning_rate=0.001"], runner=lambda cmd, _cwd: None)
    assert exc_info.value.code == 2


def test_batch_execution_is_fail_fast_on_runner_error() -> None:
    """验证批量任务中某项执行失败时立即中止，不再执行后续数据集。"""
    executed_datasets: list[str] = []

    def failing_runner(cmd: list[str], _cwd: Path) -> None:
        parsed = run.build_parser().parse_args(cmd[2:])
        executed_datasets.append(parsed.dataset_id)
        if parsed.dataset_id == "DS_1":
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

    with pytest.raises(subprocess.CalledProcessError):
        df_launcher.main(["--datasets", "DS_1", "DS_2", "DS_3"], runner=failing_runner)

    assert executed_datasets == ["DS_1"]


def test_invalid_launch_spec_and_empty_sweep_list_raise_value_error() -> None:
    """验证非法套件配置与空扫参列表在启动前立即抛出 ValueError。"""
    with pytest.raises(ValueError, match="at least one suite"):
        ModelLaunchSpec(
            name="Bad",
            base_args={"model": "DF"},
            suites={},
            default_suite="standard",
            default_description="bad",
        )

    with pytest.raises(ValueError, match="default_suite"):
        ModelLaunchSpec(
            name="Bad",
            base_args={"model": "DF"},
            suites={"custom": ("DS_1",)},
            default_suite="standard",
            default_description="bad",
        )

    empty_sweep_spec = ModelLaunchSpec(
        name="EmptySweep",
        base_args={"model": "DF", "learning_rate": []},
        suites={"custom": ("DS_1",)},
        default_suite="custom",
        default_description="empty",
    )
    with pytest.raises(ValueError, match="must not be empty"):
        run_model_launcher(empty_sweep_spec, ["--dry-run"])


@pytest.mark.parametrize(
    ("launcher_mod", "expected_model", "expected_prefix"),
    [
        (countmamba_launcher, "CountMamba", True),
        (countmambacnn_launcher, "CountMambaCNN", True),
    ],
)
def test_countmamba_family_launchers_emit_valid_run_cli_args(
    launcher_mod,
    expected_model: str,
    expected_prefix: bool,
) -> None:
    """验证 CountMamba / CountMambaCNN 启动器发出的命令可被 run.build_parser() 无误解析。"""
    recorded: list[list[str]] = []
    exit_code = launcher_mod.main(
        ["--datasets", "SYN_DS", "--dry-run"],
        runner=lambda cmd, _cwd: recorded.append(cmd),
    )
    assert exit_code == 0
    assert recorded == []

    exit_code = launcher_mod.main(
        ["--datasets", "SYN_DS"],
        runner=lambda cmd, _cwd: recorded.append(cmd),
    )
    assert exit_code == 0
    assert len(recorded) == 1
    parsed = run.build_parser().parse_args(recorded[0][2:])
    assert parsed.model == expected_model
    assert parsed.dataset_id == "SYN_DS"
    assert parsed.prefix_sampling is expected_prefix
    if expected_model == "CountMambaCNN":
        assert parsed.count_pre_ln is True
    else:
        assert parsed.count_pre_ln is False

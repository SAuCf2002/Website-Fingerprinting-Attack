"""`run_configs/launcher.py` 共享启动器与 `run_configs/df.py` 扁平启动脚本单元测试。

所有测试统一经由 `run_model_launcher` / `df.main` 与可注入 `runner` seam 验证行为，
不依赖内部私有拼装函数，也不在测试中拉起真实训练子进程。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import run
from run_configs import ares as ares_launcher
from run_configs import awf as awf_launcher
from run_configs import countmamba as countmamba_launcher
from run_configs import countmambacnn as countmambacnn_launcher
from run_configs import df as df_launcher
from run_configs import tiktok as tiktok_launcher
from run_configs import tmwf as tmwf_launcher
from run_configs import varcnn as varcnn_launcher
from run_configs.launcher import (
    PROJECT_ROOT,
    LaunchStageSpec,
    ModelLaunchSpec,
    run_model_launcher,
)
from util.paths import resolve_project_paths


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
        (countmamba_launcher, "CountMamba", (False, True)),
        (countmambacnn_launcher, "CountMambaCNN", (False, True)),
    ],
)
def test_countmamba_family_launchers_emit_valid_run_cli_args(
    launcher_mod,
    expected_model: str,
    expected_prefix: tuple[bool, bool],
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
    # (按列数采样, 按时间百分比采样)：两个启动器都使用按时间百分比截断
    assert (parsed.prefix_sampling, parsed.train_time_prefix) == expected_prefix
    if expected_model == "CountMambaCNN":
        assert parsed.model_arg == ["count_pre_ln=True"]
    else:
        assert parsed.model_arg == []


def test_multistage_launcher_chains_deterministic_checkpoint_in_dry_run_and_exec(
    tmp_path: Path,
    capsys,
) -> None:
    """验证多阶段 LaunchStageSpec 自动通过 RunWorkspace 确定性串联 Stage 1 -> Stage 2 --pretrained_model。"""
    from util.cli import format_model_arg_tags, parse_model_args
    from util.paths import resolve_project_paths
    from util.workspace import RunWorkspace

    ckpt_root = tmp_path / "ckpt"
    spec = ModelLaunchSpec(
        name="TwoStageDemo",
        base_args={
            "model": "CountMambaCNN",
            "weight_decay": "0.01",
            "label_smoothing": "0.05",
        },
        model_args={"count_pre_ln": "True"},
        suites={"demo": ("DS_TWO_STAGE",)},
        default_suite="demo",
        default_description="two_stage",
        stages=(
            LaunchStageSpec(
                name="pretrain",
                args={"train_epochs": "30", "learning_rate": "0.001"},
            ),
            LaunchStageSpec(
                name="finetune",
                args={"train_epochs": "10", "learning_rate": "0.0001"},
                model_args={"prefix_mask_mode": "valid"},
                chain_from_previous=True,
            ),
        ),
    )

    paths = resolve_project_paths(checkpoint_root=ckpt_root)
    expected_stage1_ckpt = RunWorkspace.from_params(
        paths,
        model="CountMambaCNN",
        dataset_id="DS_TWO_STAGE",
        description="two_stage_pretrain",
        weight_decay=0.01,
        itr=1,
        itr_idx=0,
        label_smoothing=0.05,
        extra_tags=format_model_arg_tags(parse_model_args(["count_pre_ln=True"])),
    ).checkpoint_path

    # 1. --dry-run 打印两条完整命令（含精确 --pretrained_model 路径）且不触发 runner
    dry_cmds: list[list[str]] = []
    exit_code = run_model_launcher(
        spec,
        ["--suite", "demo", "--checkpoint_root", str(ckpt_root), "--dry-run"],
        runner=lambda cmd, _cwd: dry_cmds.append(cmd),
    )
    assert exit_code == 0
    assert dry_cmds == []
    out = capsys.readouterr().out
    assert "[1/2] DS_TWO_STAGE (two_stage_pretrain)" in out
    assert "[2/2] DS_TWO_STAGE (two_stage_finetune)" in out
    assert "--pretrained_model" in out
    assert str(expected_stage1_ckpt) in out

    # 2. 真实执行（注入 runner）发出两条可被 run.build_parser() 无误解析的命令
    recorded_cmds: list[list[str]] = []
    exit_code = run_model_launcher(
        spec,
        ["--suite", "demo", "--checkpoint_root", str(ckpt_root)],
        runner=lambda cmd, _cwd: recorded_cmds.append(cmd),
    )
    assert exit_code == 0
    assert len(recorded_cmds) == 2

    stage1 = run.build_parser().parse_args(recorded_cmds[0][2:])
    stage2 = run.build_parser().parse_args(recorded_cmds[1][2:])
    assert stage1.description == "two_stage_pretrain"
    assert stage1.pretrained_model is None
    assert stage1.train_epochs == 30
    assert stage1.learning_rate == 0.001
    assert stage1.model_arg == ["count_pre_ln=True"]

    assert stage2.description == "two_stage_finetune"
    assert stage2.pretrained_model == str(expected_stage1_ckpt)
    assert stage2.train_epochs == 10
    assert stage2.learning_rate == 0.0001
    assert stage2.model_arg == ["count_pre_ln=True", "prefix_mask_mode=valid"]

    # 纯评估时各阶段读自己工作区的权重，不得串联上一阶段
    eval_cmds: list[list[str]] = []
    run_model_launcher(
        spec,
        ["--suite", "demo", "--checkpoint_root", str(ckpt_root), "--is_training", "False"],
        runner=lambda cmd, _cwd: eval_cmds.append(cmd),
    )
    assert [run.build_parser().parse_args(cmd[2:]).pretrained_model for cmd in eval_cmds] == [None, None]

    # 经 `--` 透传的 --is_training False 同样不得串联
    passthrough_cmds: list[list[str]] = []
    run_model_launcher(
        spec,
        ["--suite", "demo", "--checkpoint_root", str(ckpt_root), "--", "--is_training", "False"],
        runner=lambda cmd, _cwd: passthrough_cmds.append(cmd),
    )
    assert [run.build_parser().parse_args(cmd[2:]).pretrained_model for cmd in passthrough_cmds] == [None, None]

    # 3. 串联阶段遇到 --itr > 1 快速报错；首阶段设置 chain_from_previous=True 在构造期即报错
    with pytest.raises(ValueError, match="itr=1"):
        run_model_launcher(
            spec,
            ["--suite", "demo", "--checkpoint_root", str(ckpt_root), "--dry-run", "--", "--itr", "2"],
        )

    with pytest.raises(ValueError, match="first stage"):
        ModelLaunchSpec(
            name="BadChain",
            base_args={"model": "DF"},
            suites={"demo": ("DS_1",)},
            default_suite="demo",
            default_description="bad",
            stages=(LaunchStageSpec(name="only", chain_from_previous=True),),
        )


@pytest.mark.parametrize(
    ("launcher_mod", "expected_model", "expected_opt", "expected_lr", "expected_bs"),
    [
        (awf_launcher, "AWF", "RMSprop", 0.0008, 128),
        (tiktok_launcher, "TikTok", "Adamax", 0.002, 128),
        (varcnn_launcher, "VarCNN", "Adam", 0.001, 128),
        (ares_launcher, "ARES", "Adam", 0.0005, 80),
        (tmwf_launcher, "TMWF", "Adam", 0.0005, 128),
    ],
)
def test_early_baseline_launchers_emit_valid_run_cli_args(
    launcher_mod,
    expected_model: str,
    expected_opt: str,
    expected_lr: float,
    expected_bs: int,
) -> None:
    """验证 5 个早期基线扁平启动器发出的命令可被 run.build_parser() 无误解析且套件完整。"""
    assert len(launcher_mod.STANDARD_DATASETS) == 9
    assert len(launcher_mod.MULTITAB_DATASETS) == 8

    recorded: list[list[str]] = []
    assert launcher_mod.main(["--datasets", "SYN_DS", "--dry-run"], runner=lambda cmd, _cwd: recorded.append(cmd)) == 0
    assert recorded == []

    assert launcher_mod.main(["--datasets", "SYN_DS"], runner=lambda cmd, _cwd: recorded.append(cmd)) == 0
    assert len(recorded) == 1
    parsed = run.build_parser().parse_args(recorded[0][2:])
    assert parsed.model == expected_model
    assert parsed.dataset_id == "SYN_DS"
    assert parsed.optimizer == expected_opt
    assert parsed.learning_rate == pytest.approx(expected_lr)
    assert parsed.batch_size == expected_bs


@pytest.mark.parametrize(
    ("overrides", "expected_tags"),
    [
        ([], ""),
        (["--learning_rate", "0.5", "--optimizer", "AdamW", "--batch_size", "3"], ""),
        (["--train_time_prefix", "False", "--prefix_sampling", "False"], ""),
        (["--train_time_prefix", "True"], "_train_time_prefix=True"),
        (["--prefix_sampling", "True"], "_prefix_sampling=True"),
    ],
)
def test_workspace_name_marks_only_non_default_prefix_switches(
    tmp_path: Path, overrides: list[str], expected_tags: str
) -> None:
    """前缀开关偏离 `run.py` 默认值时实验目录追加后缀，其余超参不影响目录名。"""
    args = run.build_parser().parse_args(
        ["--model", "DF", "--dataset_id", "ds", "--is_training", "True", *overrides]
    )

    workspace = run.build_workspace(args, resolve_project_paths(checkpoint_root=tmp_path), itr_idx=0)

    assert workspace.setting == f"DF_ds_baseline{expected_tags}_ls0.0_wd0.0_it1_0"


def test_countmamba_launcher_evaluation_reads_the_directory_it_trained_into(tmp_path: Path) -> None:
    """启动器的训练与纯评估命令落在同一实验目录。"""
    settings: list[str] = []

    def record(cmd: list[str], _cwd: Path) -> None:
        args = run.build_parser().parse_args(cmd[2:])
        paths = resolve_project_paths(checkpoint_root=tmp_path)
        settings.append(run.build_workspace(args, paths, itr_idx=0).setting)

    for is_training in ("True", "False"):
        countmamba_launcher.main(["--datasets", "ds", "--is_training", is_training], runner=record)

    assert settings[0] == settings[1]
    assert "_train_time_prefix=True_" in settings[0]


def test_multistage_chaining_follows_a_non_default_prefix_switch(tmp_path: Path) -> None:
    """后一阶段串联到前一阶段带开关后缀的实验目录。"""
    spec = ModelLaunchSpec(
        name="Chain",
        base_args={"model": "DF"},
        suites={"demo": ("ds",)},
        default_suite="demo",
        default_description="chain",
        stages=(
            LaunchStageSpec(name="pretrain", args={"train_time_prefix": "True"}),
            LaunchStageSpec(name="finetune", chain_from_previous=True),
        ),
    )
    commands: list[list[str]] = []

    run_model_launcher(
        spec, ["--checkpoint_root", str(tmp_path)], runner=lambda cmd, _cwd: commands.append(cmd)
    )

    stage2 = run.build_parser().parse_args(commands[1][2:])
    assert stage2.pretrained_model == str(
        tmp_path / "DF_ds_chain_pretrain_train_time_prefix=True_ls0.0_wd0.0_it1_0" / "checkpoint.pth"
    )

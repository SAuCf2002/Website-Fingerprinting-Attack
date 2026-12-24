"""扁平模型批量启动器共享深模块：统一封装套件选择、代码内列表扫参、参数透传与命令执行。

遵循 ADR-0002：各 `run_configs/<model>.py` 仅声明模型专属 `ModelLaunchSpec`，以其 `main` 作为
入口，由本模块调用根目录 `run.py`，不生成中间脚本、不硬编码宿主机绝对路径。
"""
from __future__ import annotations

import argparse
import functools
import itertools
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeAlias

from util.cli import str2bool
from util.paths import resolve_project_paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ParamValue: TypeAlias = str | Sequence[str]
CommandRunner: TypeAlias = Callable[[list[str], Path], object]

# 各模型套件共用的数据集名称片段（顺序即执行顺序）
SEQUENCE_DEFENSES: tuple[str, ...] = (
    "Undefended",
    "Undefended_Open",
    "RB",
    "BD",
    "BWR",
    "FRONT",
    "WTFPAD",
    "RegulaTor",
    "Tamaraw",
)
COUNT_DEFENSES: tuple[str, ...] = ("Undefended", "RB", "BD", "BWR", "WTFPAD", "RegulaTor", "LAD")
MULTITAB_SCENARIOS: tuple[str, ...] = tuple(
    f"{world}_{tabs}tab" for world in ("closed", "open") for tabs in range(2, 6)
)


def dataset_ids(prefix: str, names: Sequence[str], suffix: str = "") -> tuple[str, ...]:
    """生成套件的 `dataset_id` 序列。

    使用时机：
        各 `run_configs/<model>.py` 声明套件时调用。

    参数：
        prefix (str): 名称前缀（如 `'DF_ARES'`），与名称片段以 `_` 连接。
        names (Sequence[str]): 防御名或多标签场景名序列。
        suffix (str): 可选特征后缀（如 `'Direction5000'`）；空串表示不追加。

    返回：
        tuple[str, ...]: 按 `names` 顺序排列的 `dataset_id`。
    """
    tail = f"_{suffix}" if suffix else ""
    return tuple(f"{prefix}_{name}{tail}" for name in names)


@dataclass(frozen=True)
class LaunchStageSpec:
    """多阶段批量启动器中的单个顺序阶段规格（如预训练 -> 微调）。

    使用时机：
        当单一模型需要多阶段训练配方（如 STMWF 两阶段预训练/微调）时，在 `ModelLaunchSpec.stages`
        中顺序声明多个 `LaunchStageSpec`，由启动器在外部通过 `--pretrained_model` 自动串联，
        无需向核心单阶段 `engine/train_loop.py` 注入任何单模型特例（ADR-0004）。

    参数：
        name (str): 阶段标识名（非空，默认同时作为实验 `description` 后缀）。
        args (Mapping[str, str]): 本阶段覆盖 `base_args` 的 `run.py` 参数映射。
        model_args (Mapping[str, str]): 本阶段覆盖或追加的 `--model_arg` 键值映射。
        chain_from_previous (bool): 是否自动将上一阶段的确定性 `RunWorkspace.checkpoint_path`
            通过 `--pretrained_model` 注入本阶段命令，默认 `False`（首阶段禁止设为 `True`）；
            仅训练运行串联，纯评估时各阶段读自己工作区的权重。
        description_suffix (str | None): 可选自定义描述后缀；`None` 时默认使用 `name`，
            传入空字符串 `""` 时不追加后缀。
    """

    name: str
    args: Mapping[str, str] = field(default_factory=dict)
    model_args: Mapping[str, str] = field(default_factory=dict)
    chain_from_previous: bool = False
    description_suffix: str | None = None

    def __post_init__(self) -> None:
        """校验阶段名称非空。"""
        if not self.name or not self.name.strip():
            raise ValueError("LaunchStageSpec.name must be a non-empty string.")


@dataclass(frozen=True)
class ModelLaunchSpec:
    """单个模型的声明式批量启动规格。

    使用时机：
        每个 `run_configs/<model>.py` 在模块顶层构造一个不可变实例，以 `main` 方法
        驱动批量训练或评估。

    参数：
        name (str): 模型展示名称（用于 CLI 帮助说明，例如 `'DF'`）。
        base_args (Mapping[str, ParamValue]): 模型专属基础参数字典；将任意值写成字符串列表
            （如 `"learning_rate": ["0.001", "0.002"]`）即可按笛卡尔积自动展开扫参。
        suites (Mapping[str, Sequence[str]]): 预设数据集套件映射（套件名 → `dataset_id` 序列）。
        default_suite (str): 未指定 `--suite` 和 `--datasets` 时默认选用的套件名。
        default_description (str): 未指定 `--description` 时的默认实验描述前缀。
        model_args (Mapping[str, ParamValue]): 可选模型专属 `--model_arg KEY=VALUE` 字典，
            同样支持列表值自动笛卡尔积扫参。
        stages (Sequence[LaunchStageSpec]): 可选顺序多阶段配置；为空时按单阶段执行。
    """

    name: str
    base_args: Mapping[str, ParamValue]
    suites: Mapping[str, Sequence[str]]
    default_suite: str
    default_description: str
    model_args: Mapping[str, ParamValue] = field(default_factory=dict)
    stages: Sequence[LaunchStageSpec] = ()

    def __post_init__(self) -> None:
        """校验套件配置非空、默认套件存在，且多阶段首阶段不依赖前置阶段权重。"""
        if not self.suites:
            raise ValueError(f"ModelLaunchSpec({self.name!r}) must define at least one suite.")
        if self.default_suite not in self.suites:
            raise ValueError(
                f"default_suite {self.default_suite!r} not found in suites "
                f"{tuple(self.suites.keys())!r}."
            )
        if self.stages and self.stages[0].chain_from_previous:
            raise ValueError(
                f"ModelLaunchSpec({self.name!r}): first stage {self.stages[0].name!r} "
                "cannot set chain_from_previous=True."
            )

    def main(
        self,
        argv: Sequence[str] | None = None,
        *,
        runner: CommandRunner | None = None,
    ) -> int:
        """启动脚本入口：顺序执行或演练（`--dry-run`）本规格的批量任务。

        使用时机：
            各 `run_configs/<model>.py` 以 `main = <SPEC>.main` 暴露，供 `python -m` 与测试调用。

        参数：
            argv (Sequence[str] | None): 同 `run_model_launcher`。
            runner (CommandRunner | None): 同 `run_model_launcher`。

        返回：
            int: 进程退出码，`0` 表示全部任务成功完成。
        """
        return run_model_launcher(self, argv, runner=runner)


def _default_runner(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
    """默认命令执行适配器：在项目根目录以 fail-fast 模式调用子进程。

    使用时机：
        生产运行 `run_model_launcher` 且未注入自定义 `runner` 时使用。

    参数：
        cmd (list[str]): 完整命令行参数列表（以 Python 解释器开头）。
        cwd (Path): 子进程工作目录（固定为仓库根目录）。

    返回：
        subprocess.CompletedProcess[bytes]: 子进程执行结果；非零退出码时抛出 `CalledProcessError`。
    """
    return subprocess.run(cmd, cwd=cwd, check=True)


def _split_passthrough_argv(argv: Sequence[str] | None) -> tuple[list[str], list[str]]:
    """按首个 `--` 分隔启动器参数与透传给 `run.py` 的额外参数。

    使用时机：
        `run_model_launcher` 解析命令行前调用，确保 `--` 之前仍执行严格的 `argparse` 校验
        （拼写错误立即报错），而 `--` 之后的参数原样追加给 `run.py`。

    参数：
        argv (Sequence[str] | None): 待解析参数列表；为 None 时从 `sys.argv[1:]` 读取。

    返回：
        tuple[list[str], list[str]]: `(launcher_argv, extra_run_argv)` 二元组。
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in raw_argv:
        return raw_argv, []
    sep_index = raw_argv.index("--")
    return raw_argv[:sep_index], raw_argv[sep_index + 1 :]


def _expand_inline_grid(
    base_args: Mapping[str, ParamValue],
    model_args: Mapping[str, ParamValue] | None = None,
) -> list[tuple[str, dict[str, str], dict[str, str]]]:
    """将 `base_args` 与 `model_args` 中的列表项按笛卡尔积展开为 `(tag, args, model_args)` 列表。

    使用时机：
        `run_model_launcher` 构建任务列表前调用。人类手动扫参时直接在 `base_args` 或
        `model_args` 中把任意参数写成列表；若全部参数均为单值字符串，则退化为单组配置。

    参数：
        base_args (Mapping[str, ParamValue]): 通用 `run.py` 参数字典，值可为单值字符串或非空字符串序列。
        model_args (Mapping[str, ParamValue] | None): 可选 `--model_arg` 参数字典，同样支持列表扫参。

    返回：
        list[tuple[str, dict[str, str], dict[str, str]]]: 每项为
            `(唯一扫参后缀, 展开后的通用参数字典, 展开后的 model_args 字典)`；
            若任一扫参列表为空则抛出 `ValueError`。
    """
    fixed_args: dict[str, str] = {}
    fixed_model_args: dict[str, str] = {}
    sweep_axes: list[tuple[str, str, list[str]]] = []

    for kind, source, fixed_target in (
        ("arg", base_args, fixed_args),
        ("model_arg", {} if model_args is None else model_args, fixed_model_args),
    ):
        for key, value in source.items():
            if isinstance(value, str):
                fixed_target[key] = value
            else:
                candidates = [str(item) for item in value]
                if not candidates:
                    raise ValueError(f"Sweep list for {key!r} must not be empty.")
                sweep_axes.append((kind, key, candidates))

    if not sweep_axes:
        return [("", fixed_args, fixed_model_args)]

    expanded: list[tuple[str, dict[str, str], dict[str, str]]] = []
    for combo in itertools.product(*(axis[2] for axis in sweep_axes)):
        merged_args = dict(fixed_args)
        merged_model_args = dict(fixed_model_args)
        tag_parts: list[str] = []
        for (kind, key, _), val in zip(sweep_axes, combo):
            if kind == "arg":
                merged_args[key] = val
            else:
                merged_model_args[key] = val
            # 仅将参与扫参的维度拼入 description 后缀，确保不同超参组合拥有独立实验目录
            tag_parts.append(f"{key}{val.replace('/', '-').replace(',', '-')}")
        expanded.append(("_".join(tag_parts), merged_args, merged_model_args))
    return expanded


def _build_run_argv(
    *,
    base_params: Mapping[str, str],
    model_args: Mapping[str, str],
    dataset_id: str,
    description: str,
    is_training: bool,
    device: str,
    data_root: str | None,
    checkpoint_root: str | None,
    output_root: str | None,
    extra_run_argv: Sequence[str],
    pretrained_model: str | None = None,
) -> list[str]:
    """为单个实验任务拼装传给 `run.py` 的完整参数列表。

    使用时机：
        `run_model_launcher` 遍历每个 `(dataset_id, grid_combo, stage)` 组合时调用。

    参数：
        base_params (Mapping[str, str]): 已展开的单组纯字符串通用参数（可含阶段覆盖）。
        model_args (Mapping[str, str]): 已展开的模型专属 `--model_arg` 键值字典。
        dataset_id (str): 目标数据集标识目录名。
        description (str): 含可选扫参/阶段后缀的实验描述标签。
        is_training (bool): True 表示训练+测试，False 表示纯评估（若 `base_params` 未显式覆盖）。
        device (str): 运行设备标识（如 `'cuda'` 或 `'cpu'`）。
        data_root (str | None): 可选数据集根目录覆盖值。
        checkpoint_root (str | None): 可选权重根目录覆盖值。
        output_root (str | None): 可选输出根目录覆盖值。
        extra_run_argv (Sequence[str]): 通过 `--` 透传给 `run.py` 的附加参数列表。
        pretrained_model (str | None): 可选由前置阶段串联注入的外部预训练权重路径。

    返回：
        list[str]: 不含 `python` 与 `run.py` 前缀的命令行参数列表。
    """
    params = dict(base_params)
    params["dataset_id"] = dataset_id
    params["description"] = description
    params["is_training"] = str(is_training)
    params["device"] = device
    if data_root:
        params["data_root"] = data_root
    if checkpoint_root:
        params["checkpoint_root"] = checkpoint_root
    if output_root:
        params["output_root"] = output_root
    if pretrained_model is not None:
        params["pretrained_model"] = pretrained_model

    argv: list[str] = []
    for key, value in params.items():
        argv.extend((f"--{key}", str(value)))
    for key, value in sorted(model_args.items()):
        argv.extend(("--model_arg", f"{key}={value}"))
    # 透传参数附在末尾，按 argparse 规则可自然覆盖同名基础参数而不污染 description
    argv.extend(extra_run_argv)
    return argv


def _is_training_argv(run_argv: Sequence[str]) -> bool:
    """按 `run.py` 解析规则判断最终命令是否为训练运行。"""
    import run as cli_run

    return bool(cli_run.build_parser().parse_args(list(run_argv)).is_training)


def _derive_stage_checkpoint_path(stage_run_argv: Sequence[str]) -> Path:
    """复用 `run.build_parser()` 与 `RunWorkspace.from_params()` 确定性推导阶段权重路径。

    使用时机：
        多阶段启动器在执行（或 `--dry-run` 演练）完上一阶段后，为下一个设置了
        `chain_from_previous=True` 的阶段计算 `--pretrained_model` 路径。

    参数：
        stage_run_argv (Sequence[str]): 上一阶段传给 `run.py` 的完整参数列表。

    返回：
        Path: 上一阶段工作区的确定性 `checkpoint.pth` 路径；若 `itr != 1` 则抛出 `ValueError`。
    """
    import run as cli_run

    parsed = cli_run.build_parser().parse_args(list(stage_run_argv))
    if parsed.itr != 1:
        raise ValueError(
            f"Multi-stage launcher chaining requires itr=1, got itr={parsed.itr}."
        )
    paths = resolve_project_paths(
        data_root=parsed.data_root,
        checkpoint_root=parsed.checkpoint_root,
        output_root=parsed.output_root,
    )
    workspace = cli_run.build_workspace(parsed, paths, itr_idx=parsed.itr_start)
    return workspace.checkpoint_path


def run_model_launcher(
    spec: ModelLaunchSpec,
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner | None = None,
) -> int:
    """按模型启动规格解析 CLI、展开代码内列表扫参并顺序执行（或 `--dry-run` 演练）任务。

    使用时机：
        `ModelLaunchSpec.main` 委托本函数；单元测试可通过注入
        `runner` 拦截实际发出的命令行而无需拉起真实子进程。

    参数：
        spec (ModelLaunchSpec): 目标模型的声明式启动规格。
        argv (Sequence[str] | None): 可选命令行参数列表；为 None 时从 `sys.argv[1:]` 读取。
            支持在 `--` 后附带任意额外参数原样透传给 `run.py`。
        runner (CommandRunner | None): 可选命令执行器适配器；为 None 时使用 fail-fast
            的 `subprocess.run(..., cwd=PROJECT_ROOT, check=True)`。

    返回：
        int: 进程退出码，`0` 表示全部任务顺序完成（若某个任务失败则由 `runner` 直接抛错中止）。
    """
    launcher_argv, extra_run_argv = _split_passthrough_argv(argv)

    parser = argparse.ArgumentParser(
        description=f"Batch launcher for {spec.name} experiments (append `-- ...` to forward extra args to run.py)"
    )
    parser.add_argument(
        "--suite",
        type=str,
        default=spec.default_suite,
        choices=tuple(spec.suites.keys()),
        help=f"预设数据集套件（默认 {spec.default_suite}）",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="显式指定要运行的 dataset_id 列表（传入后覆盖 --suite）",
    )
    parser.add_argument(
        "--description",
        type=str,
        default=spec.default_description,
        help=f"实验描述标签（默认 {spec.default_description}）",
    )
    parser.add_argument("--is_training", type=str2bool, default=True, help="是否训练模式")
    parser.add_argument("--device", type=str, default="cuda", help="运行设备（默认 cuda）")
    parser.add_argument("--data_root", type=str, default=None, help="数据集根目录")
    parser.add_argument("--checkpoint_root", type=str, default=None, help="权重根目录")
    parser.add_argument("--output_root", type=str, default=None, help="输出根目录")
    parser.add_argument("--dry-run", action="store_true", help="仅打印将要执行的命令而不实际运行")
    args = parser.parse_args(launcher_argv)

    datasets = tuple(args.datasets) if args.datasets else tuple(spec.suites[args.suite])
    grid_runs = _expand_inline_grid(spec.base_args, spec.model_args)
    stages: tuple[LaunchStageSpec | None, ...] = tuple(spec.stages) if spec.stages else (None,)
    total_runs = len(datasets) * len(grid_runs) * len(stages)
    run_script = str(PROJECT_ROOT / "run.py")
    active_runner = _default_runner if runner is None else runner

    run_index = 0
    for dataset_id in datasets:
        for grid_tag, resolved_params, resolved_model_args in grid_runs:
            base_desc = f"{args.description}_{grid_tag}" if grid_tag else args.description
            prev_stage_argv: list[str] | None = None
            for stage in stages:
                run_index += 1
                if stage is None:
                    stage_params = resolved_params
                    stage_model_args = resolved_model_args
                    desc = base_desc
                    chains = False
                else:
                    stage_params = {**resolved_params, **stage.args}
                    stage_model_args = {**resolved_model_args, **stage.model_args}
                    suffix = stage.name if stage.description_suffix is None else stage.description_suffix
                    desc = f"{base_desc}_{suffix}" if suffix else base_desc
                    chains = stage.chain_from_previous

                build_argv = functools.partial(
                    _build_run_argv,
                    base_params=stage_params,
                    model_args=stage_model_args,
                    dataset_id=dataset_id,
                    description=desc,
                    is_training=args.is_training,
                    device=args.device,
                    data_root=args.data_root,
                    checkpoint_root=args.checkpoint_root,
                    output_root=args.output_root,
                    extra_run_argv=extra_run_argv,
                )
                run_argv = build_argv()
                # 是否训练以最终命令为准（`--` 透传可覆盖启动器参数）；纯评估时各阶段读自己的权重
                if chains and prev_stage_argv is not None and _is_training_argv(run_argv):
                    chained_ckpt = str(_derive_stage_checkpoint_path(prev_stage_argv))
                    run_argv = build_argv(pretrained_model=chained_ckpt)
                prev_stage_argv = run_argv
                cmd = [sys.executable, run_script, *run_argv]
                cmd_str = " ".join(shlex.quote(part) for part in cmd)
                print(f"[{run_index}/{total_runs}] {dataset_id} ({desc})")
                print(f"  {cmd_str}")
                if not args.dry_run:
                    active_runner(cmd, PROJECT_ROOT)

    return 0

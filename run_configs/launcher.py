"""扁平模型批量启动器共享深模块：统一封装套件选择、代码内列表扫参、参数透传与命令执行。

遵循 ADR-0002：各 `run_configs/<model>.py` 仅声明模型专属 `ModelLaunchSpec` 并委托本模块
调用根目录 `run.py`，不生成中间脚本、不硬编码宿主机绝对路径。
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import itertools
from pathlib import Path
import shlex
import subprocess
import sys
from typing import TypeAlias

from util.cli import str2bool

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ParamValue: TypeAlias = str | Sequence[str]
CommandRunner: TypeAlias = Callable[[list[str], Path], object]


@dataclass(frozen=True)
class ModelLaunchSpec:
    """单个模型的声明式批量启动规格。

    使用时机：
        每个 `run_configs/<model>.py` 在模块顶层构造一个不可变实例，交给
        `run_model_launcher` 驱动批量训练或评估。

    参数：
        name (str): 模型展示名称（用于 CLI 帮助说明，例如 `'DF'`）。
        base_args (Mapping[str, ParamValue]): 模型专属基础参数字典；将任意值写成字符串列表
            （如 `"learning_rate": ["0.001", "0.002"]`）即可按笛卡尔积自动展开扫参。
        suites (Mapping[str, Sequence[str]]): 预设数据集套件映射（套件名 → `dataset_id` 序列）。
        default_suite (str): 未指定 `--suite` 和 `--datasets` 时默认选用的套件名。
        default_description (str): 未指定 `--description` 时的默认实验描述前缀。
    """

    name: str
    base_args: Mapping[str, ParamValue]
    suites: Mapping[str, Sequence[str]]
    default_suite: str
    default_description: str

    def __post_init__(self) -> None:
        """校验套件配置非空且默认套件存在。"""
        if not self.suites:
            raise ValueError(f"ModelLaunchSpec({self.name!r}) must define at least one suite.")
        if self.default_suite not in self.suites:
            raise ValueError(
                f"default_suite {self.default_suite!r} not found in suites "
                f"{tuple(self.suites.keys())!r}."
            )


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
) -> list[tuple[str, dict[str, str]]]:
    """将模型基础参数字典中的列表项按笛卡尔积展开为 `(description_suffix, params)` 列表。

    使用时机：
        `run_model_launcher` 构建任务列表前调用。人类手动扫参时直接在 `base_args`
        中把任意参数写成列表；若全部参数均为单值字符串，则退化为 `[("", fixed_params)]`。

    参数：
        base_args (Mapping[str, ParamValue]): 模型基础参数字典，值可为单值字符串或非空字符串序列。

    返回：
        list[tuple[str, dict[str, str]]]: 每项为 `(唯一扫参后缀, 展开后的纯字符串参数字典)`；
            若任一扫参列表为空则抛出 `ValueError`。
    """
    fixed_params: dict[str, str] = {}
    sweep_axes: dict[str, list[str]] = {}

    for key, value in base_args.items():
        if isinstance(value, str):
            fixed_params[key] = value
        else:
            candidates = [str(item) for item in value]
            if not candidates:
                raise ValueError(f"Sweep list for {key!r} must not be empty.")
            sweep_axes[key] = candidates

    if not sweep_axes:
        return [("", fixed_params)]

    axis_keys = list(sweep_axes.keys())
    expanded: list[tuple[str, dict[str, str]]] = []
    for combo in itertools.product(*(sweep_axes[key] for key in axis_keys)):
        combo_overrides = dict(zip(axis_keys, combo))
        merged = {**fixed_params, **combo_overrides}
        # 仅将参与扫参的维度拼入 description 后缀，确保不同超参组合拥有独立实验目录
        tag = "_".join(f"{key}{val.replace('/', '-')}" for key, val in combo_overrides.items())
        expanded.append((tag, merged))
    return expanded


def _build_run_argv(
    *,
    base_params: Mapping[str, str],
    dataset_id: str,
    description: str,
    is_training: bool,
    device: str,
    data_root: str | None,
    checkpoint_root: str | None,
    output_root: str | None,
    extra_run_argv: Sequence[str],
) -> list[str]:
    """为单个实验任务拼装传给 `run.py` 的完整参数列表。

    使用时机：
        `run_model_launcher` 遍历每个 `(dataset_id, grid_combo)` 组合时调用。

    参数：
        base_params (Mapping[str, str]): 已展开的单组纯字符串模型基础参数。
        dataset_id (str): 目标数据集标识目录名。
        description (str): 含可选扫参后缀的实验描述标签。
        is_training (bool): True 表示训练+测试，False 表示纯评估。
        device (str): 运行设备标识（如 `'cuda'` 或 `'cpu'`）。
        data_root (str | None): 可选数据集根目录覆盖值。
        checkpoint_root (str | None): 可选权重根目录覆盖值。
        output_root (str | None): 可选输出根目录覆盖值。
        extra_run_argv (Sequence[str]): 通过 `--` 透传给 `run.py` 的附加参数列表。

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

    argv: list[str] = []
    for key, value in params.items():
        argv.extend((f"--{key}", str(value)))
    # 透传参数附在末尾，按 argparse 规则可自然覆盖同名基础参数而不污染 description
    argv.extend(extra_run_argv)
    return argv


def run_model_launcher(
    spec: ModelLaunchSpec,
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner | None = None,
) -> int:
    """按模型启动规格解析 CLI、展开代码内列表扫参并顺序执行（或 `--dry-run` 演练）任务。

    使用时机：
        各 `run_configs/<model>.py` 的 `main()` 直接委托本函数；单元测试可通过注入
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
    grid_runs = _expand_inline_grid(spec.base_args)
    total_runs = len(datasets) * len(grid_runs)
    run_script = str(PROJECT_ROOT / "run.py")
    active_runner = _default_runner if runner is None else runner

    run_index = 0
    for dataset_id in datasets:
        for grid_tag, resolved_params in grid_runs:
            run_index += 1
            desc = f"{args.description}_{grid_tag}" if grid_tag else args.description
            run_argv = _build_run_argv(
                base_params=resolved_params,
                dataset_id=dataset_id,
                description=desc,
                is_training=args.is_training,
                device=args.device,
                data_root=args.data_root,
                checkpoint_root=args.checkpoint_root,
                output_root=args.output_root,
                extra_run_argv=extra_run_argv,
            )
            cmd = [sys.executable, run_script, *run_argv]
            cmd_str = " ".join(shlex.quote(part) for part in cmd)
            print(f"[{run_index}/{total_runs}] {dataset_id} ({desc})")
            print(f"  {cmd_str}")
            if not args.dry_run:
                active_runner(cmd, PROJECT_ROOT)

    return 0

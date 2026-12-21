"""DF (Deep Fingerprinting) 扁平批量启动脚本。

遵循 ADR-0002：直接按任务列表调用统一入口 `run.py`，不生成中间 shell/py 产物，
不硬编码宿主机绝对路径（所有根目录由 CLI 参数或 `WFA_*` 环境变量注入）。
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import shlex
import subprocess
import sys

from util.cli import str2bool

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# DF 权威训练超参默认配置（与论文及 experiments/DF 验证配方一致）
DF_BASE_ARGS: dict[str, str] = {
    "model": "DF",
    "data": "MTAF",
    "itr": "1",
    "itr_start": "0",
    "seed": "226",
    "num_workers": "4",
    "use_amp": "False",
    "train_epochs": "150",
    "batch_size": "128",
    "gradient_accumulation_steps": "1",
    "learning_rate": "0.002",
    "warmup_epoch": "0",
    "lradj": "constant",
    "patience": "50",
    "early_stop_mode": "strict",
    "optimizer": "Adam",
    "label_smoothing": "0.0",
    "weight_decay": "0.0",
    "redirect_output_to_checkpoint": "True",
}

STANDARD_DATASETS: tuple[str, ...] = (
    "DF_DF_Undefended_Direction5000",
    "DF_DF_Undefended_Open_Direction5000",
    "DF_DF_RB_Direction5000",
    "DF_DF_BD_Direction5000",
    "DF_DF_BWR_Direction5000",
    "DF_DF_FRONT_Direction5000",
    "DF_DF_WTFPAD_Direction5000",
    "DF_DF_RegulaTor_Direction5000",
    "DF_DF_Tamaraw_Direction5000",
)

MULTITAB_DATASETS: tuple[str, ...] = (
    "DF_ARES_closed_2tab_Direction5000",
    "DF_ARES_closed_3tab_Direction5000",
    "DF_ARES_closed_4tab_Direction5000",
    "DF_ARES_closed_5tab_Direction5000",
    "DF_ARES_open_2tab_Direction5000",
    "DF_ARES_open_3tab_Direction5000",
    "DF_ARES_open_4tab_Direction5000",
    "DF_ARES_open_5tab_Direction5000",
)


def build_run_argv(
    *,
    dataset_id: str,
    description: str = "df",
    is_training: bool = True,
    device: str = "cuda",
    data_root: str | None = None,
    checkpoint_root: str | None = None,
    output_root: str | None = None,
    extra_overrides: dict[str, str] | None = None,
) -> list[str]:
    """为单个 DF 实验任务构造传给 `run.py` 的参数列表。

    使用时机：
        批量启动前拼装标准命令行参数，也可被单元测试直接传入 `run.build_parser().parse_args()` 校验。

    参数：
        dataset_id (str): 目标数据集标识目录名。
        description (str): 实验描述标签，默认 `'df'`。
        is_training (bool): True 表示训练+测试，False 表示纯测试评估。
        device (str): 运行设备，默认 `'cuda'`。
        data_root (str | None): 可选数据集根目录覆盖值。
        checkpoint_root (str | None): 可选权重根目录覆盖值。
        output_root (str | None): 可选输出根目录覆盖值。
        extra_overrides (dict[str, str] | None): 可选的附加超参覆盖字典。

    返回：
        list[str]: 不含 `python` 与 `run.py` 前缀的纯命令行参数列表。
    """
    params = dict(DF_BASE_ARGS)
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
    if extra_overrides:
        params.update(extra_overrides)

    argv: list[str] = []
    for key, value in params.items():
        argv.extend((f"--{key}", str(value)))
    return argv


def main(argv: Sequence[str] | None = None) -> int:
    """顺序执行或演练（`--dry-run`）DF 批量训练/评估任务。

    使用时机：
        在命令行运行 `python run_configs/df.py --suite standard [--dry-run]`。

    参数：
        argv (Sequence[str] | None): 可选命令行参数列表；为 None 时从 `sys.argv[1:]` 读取。

    返回：
        int: 进程退出码，`0` 表示全部任务成功完成。
    """
    parser = argparse.ArgumentParser(description="Batch launcher for DF experiments")
    parser.add_argument(
        "--suite",
        type=str,
        default="standard",
        choices=("standard", "multitab"),
        help="预设数据集组合（standard 单标签 / multitab 多标签）",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="显式指定要运行的 dataset_id 列表（传入后覆盖 --suite）",
    )
    parser.add_argument("--description", type=str, default="df", help="实验描述标签")
    parser.add_argument("--is_training", type=str2bool, default=True, help="是否训练模式")
    parser.add_argument("--device", type=str, default="cuda", help="运行设备（默认 cuda）")
    parser.add_argument("--data_root", type=str, default=None, help="数据集根目录")
    parser.add_argument("--checkpoint_root", type=str, default=None, help="权重根目录")
    parser.add_argument("--output_root", type=str, default=None, help="输出根目录")
    parser.add_argument("--dry-run", action="store_true", help="仅打印将要执行的命令而不实际运行")
    args = parser.parse_args(argv)

    datasets = (
        tuple(args.datasets)
        if args.datasets
        else (STANDARD_DATASETS if args.suite == "standard" else MULTITAB_DATASETS)
    )
    run_script = str(PROJECT_ROOT / "run.py")

    for index, dataset_id in enumerate(datasets, start=1):
        run_argv = build_run_argv(
            dataset_id=dataset_id,
            description=args.description,
            is_training=args.is_training,
            device=args.device,
            data_root=args.data_root,
            checkpoint_root=args.checkpoint_root,
            output_root=args.output_root,
        )
        cmd = [sys.executable, run_script, *run_argv]
        cmd_str = " ".join(shlex.quote(part) for part in cmd)
        print(f"[{index}/{len(datasets)}] {dataset_id}")
        print(f"  {cmd_str}")
        if not args.dry_run:
            subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

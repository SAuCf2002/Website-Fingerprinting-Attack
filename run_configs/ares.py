"""ARES (Trans-WF) 扁平批量启动脚本。

遵循 ADR-0002：仅声明 ARES 专属基础参数与预设数据集套件，并委托 `run_configs.launcher`
顺序调用根目录统一入口 `run.py`。
"""
from __future__ import annotations

from collections.abc import Sequence

from run_configs.launcher import CommandRunner, ModelLaunchSpec, ParamValue, run_model_launcher

# ARES 专属训练配置（与 run.py 通用默认值一致的参数不在此重复声明）
ARES_BASE_ARGS: dict[str, ParamValue] = {
    "model": "ARES",
    "optimizer": "Adam",
    "learning_rate": "0.0005",
    "lradj": "constant",
    "batch_size": "80",
    "train_epochs": "150",
    "patience": "50",
    "num_workers": "4",
    "redirect_output_to_checkpoint": "True",
}

STANDARD_DATASETS: tuple[str, ...] = (
    "ARES_DF_Undefended_Direction10000",
    "ARES_DF_Undefended_Open_Direction10000",
    "ARES_DF_RB_Direction10000",
    "ARES_DF_BD_Direction10000",
    "ARES_DF_BWR_Direction10000",
    "ARES_DF_FRONT_Direction10000",
    "ARES_DF_WTFPAD_Direction10000",
    "ARES_DF_RegulaTor_Direction10000",
    "ARES_DF_Tamaraw_Direction10000",
)

MULTITAB_DATASETS: tuple[str, ...] = (
    "ARES_closed_2tab_Direction10000",
    "ARES_closed_3tab_Direction10000",
    "ARES_closed_4tab_Direction10000",
    "ARES_closed_5tab_Direction10000",
    "ARES_open_2tab_Direction10000",
    "ARES_open_3tab_Direction10000",
    "ARES_open_4tab_Direction10000",
    "ARES_open_5tab_Direction10000",
)

ARES_LAUNCH_SPEC = ModelLaunchSpec(
    name="ARES",
    base_args=ARES_BASE_ARGS,
    suites={
        "standard": STANDARD_DATASETS,
        "multitab": MULTITAB_DATASETS,
    },
    default_suite="standard",
    default_description="ares_transwf",
)


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner | None = None,
) -> int:
    """顺序执行或演练（`--dry-run`）ARES 批量训练/评估任务。

    使用时机：
        在仓库根目录运行 `python -m run_configs.ares --suite standard [--dry-run] [-- --seed 42]`。

    参数：
        argv (Sequence[str] | None): 可选命令行参数列表；为 None 时从 `sys.argv[1:]` 读取。
        runner (CommandRunner | None): 可选命令执行器适配器（供测试注入）；默认使用子进程调用。

    返回：
        int: 进程退出码，`0` 表示全部任务成功完成。
    """
    return run_model_launcher(ARES_LAUNCH_SPEC, argv, runner=runner)


if __name__ == "__main__":
    raise SystemExit(main())

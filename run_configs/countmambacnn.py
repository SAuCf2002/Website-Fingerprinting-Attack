"""CountMambaCNN（ATOM18 / 17 行兼容）扁平批量启动脚本。

遵循 ADR-0002：仅声明 CountMambaCNN 专属基础参数与预设数据集套件，并委托
`run_configs.launcher` 顺序调用根目录统一入口 `run.py`。
"""
from __future__ import annotations

from collections.abc import Sequence

from run_configs.launcher import CommandRunner, ModelLaunchSpec, ParamValue, run_model_launcher

# 与 experiments/CountMambaCNN_ATOM18/configs/default.json 对齐的专属训练配置
# 手动扫参时，可直接将任意值改为列表（例如 "learning_rate": ["0.0001", "0.0002"]）。
COUNTMAMBACNN_BASE_ARGS: dict[str, ParamValue] = {
    "model": "CountMambaCNN",
    "optimizer": "AdamW",
    "learning_rate": "0.0002",
    "lradj": "cosine",
    "warmup_epoch": "10",
    "batch_size": "64",
    "gradient_accumulation_steps": "2",
    "train_epochs": "150",
    "patience": "50",
    "weight_decay": "0.05",
    "label_smoothing": "0.05",
    "use_amp": "True",
    "num_workers": "8",
    "train_time_prefix": "True",
    "redirect_output_to_checkpoint": "True",
}

STANDARD_DATASETS: tuple[str, ...] = (
    "CountMambaCNN_ATOM18_DF_Undefended",
    "CountMambaCNN_ATOM18_DF_RB",
    "CountMambaCNN_ATOM18_DF_BD",
    "CountMambaCNN_ATOM18_DF_BWR",
    "CountMambaCNN_ATOM18_DF_WTFPAD",
    "CountMambaCNN_ATOM18_DF_RegulaTor",
    "CountMambaCNN_ATOM18_DF_LAD",
)

COUNTMAMBACNN_LAUNCH_SPEC = ModelLaunchSpec(
    name="CountMambaCNN",
    base_args=COUNTMAMBACNN_BASE_ARGS,
    model_args={"count_pre_ln": "True"},
    suites={"standard": STANDARD_DATASETS},
    default_suite="standard",
    default_description="countmambacnn_atom18",
)


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner | None = None,
) -> int:
    """顺序执行或演练（`--dry-run`）CountMambaCNN 批量训练/评估任务。

    使用时机：
        在仓库根目录运行 `python -m run_configs.countmambacnn --suite standard [--dry-run] [-- --seed 0]`。

    参数：
        argv (Sequence[str] | None): 可选命令行参数列表；为 None 时从 `sys.argv[1:]` 读取。
        runner (CommandRunner | None): 可选命令执行器适配器（供测试注入）；默认使用子进程调用。

    返回：
        int: 进程退出码，`0` 表示全部任务成功完成。
    """
    return run_model_launcher(COUNTMAMBACNN_LAUNCH_SPEC, argv, runner=runner)


if __name__ == "__main__":
    raise SystemExit(main())

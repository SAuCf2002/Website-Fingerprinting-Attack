"""CountMamba 扁平批量启动脚本。

遵循 ADR-0002：仅声明 CountMamba 专属基础参数与预设数据集套件，并委托
`run_configs.launcher` 顺序调用根目录统一入口 `run.py`。

默认开启训练期随机时间前缀，数据集须带逐包信息（内嵌的 `events`）。没有逐包信息的旧数据集
用 `-- --train_time_prefix False --prefix_sampling True` 改为按列数采样前缀。
"""
from __future__ import annotations

from collections.abc import Sequence

from run_configs.launcher import CommandRunner, ModelLaunchSpec, ParamValue, run_model_launcher

# 与 experiments/CountMamba/configs/default.json 对齐的专属训练配置
# 手动扫参时，可直接将任意值改为列表（例如 "learning_rate": ["0.001", "0.002"]）。
COUNTMAMBA_BASE_ARGS: dict[str, ParamValue] = {
    "model": "CountMamba",
    "optimizer": "AdamW",
    "learning_rate": "0.002",
    "lradj": "cosine",
    "batch_size": "200",
    "train_epochs": "150",
    "patience": "50",
    "weight_decay": "0.01",
    "label_smoothing": "0.1",
    "num_workers": "4",
    "train_time_prefix": "True",
    "redirect_output_to_checkpoint": "True",
}

STANDARD_DATASETS: tuple[str, ...] = (
    "CountMamba_DF_Undefended",
    "CountMamba_DF_RB",
    "CountMamba_DF_BD",
    "CountMamba_DF_BWR",
    "CountMamba_DF_WTFPAD",
    "CountMamba_DF_RegulaTor",
    "CountMamba_DF_LAD",
)

COUNTMAMBA_LAUNCH_SPEC = ModelLaunchSpec(
    name="CountMamba",
    base_args=COUNTMAMBA_BASE_ARGS,
    suites={"standard": STANDARD_DATASETS},
    default_suite="standard",
    default_description="countmamba",
)


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner | None = None,
) -> int:
    """顺序执行或演练（`--dry-run`）CountMamba 批量训练/评估任务。

    使用时机：
        在仓库根目录运行 `python -m run_configs.countmamba --suite standard [--dry-run] [-- --seed 0]`。

    参数：
        argv (Sequence[str] | None): 可选命令行参数列表；为 None 时从 `sys.argv[1:]` 读取。
        runner (CommandRunner | None): 可选命令执行器适配器（供测试注入）；默认使用子进程调用。

    返回：
        int: 进程退出码，`0` 表示全部任务成功完成。
    """
    return run_model_launcher(COUNTMAMBA_LAUNCH_SPEC, argv, runner=runner)


if __name__ == "__main__":
    raise SystemExit(main())

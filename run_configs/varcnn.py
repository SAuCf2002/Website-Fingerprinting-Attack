"""VarCNN 扁平批量启动脚本。

遵循 ADR-0002：仅声明 VarCNN 专属基础参数与预设数据集套件，并由 `run_configs.launcher`
顺序调用根目录统一入口 `run.py`。

在仓库根目录运行 `python -m run_configs.varcnn --suite standard [--dry-run] [-- --seed 42]`。
"""
from __future__ import annotations

from run_configs.launcher import (
    MULTITAB_SCENARIOS,
    SEQUENCE_DEFENSES,
    ModelLaunchSpec,
    ParamValue,
    dataset_ids,
)

# VarCNN 论文完整训练超参配置（显式固化以便实验复现与手动扫参）
VARCNN_BASE_ARGS: dict[str, ParamValue] = {
    "model": "VarCNN",
    "optimizer": "Adam",
    "learning_rate": "0.001",
    "lradj": "constant",
    "batch_size": "128",
    "train_epochs": "150",
    "patience": "50",
    "num_workers": "4",
    "redirect_output_to_checkpoint": "True",
}

STANDARD_DATASETS = dataset_ids("VarCNN_DF", SEQUENCE_DEFENSES, "DT5000")
MULTITAB_DATASETS = dataset_ids("VarCNN_ARES", MULTITAB_SCENARIOS, "DT5000")

VARCNN_LAUNCH_SPEC = ModelLaunchSpec(
    name="VarCNN",
    base_args=VARCNN_BASE_ARGS,
    suites={
        "standard": STANDARD_DATASETS,
        "multitab": MULTITAB_DATASETS,
    },
    default_suite="standard",
    default_description="varcnn",
)

main = VARCNN_LAUNCH_SPEC.main


if __name__ == "__main__":
    raise SystemExit(main())

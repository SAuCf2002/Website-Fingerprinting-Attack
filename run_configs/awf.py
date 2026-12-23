"""AWF (Automated Website Fingerprinting) 扁平批量启动脚本。

遵循 ADR-0002：仅声明 AWF 专属基础参数与预设数据集套件，并由 `run_configs.launcher`
顺序调用根目录统一入口 `run.py`。

在仓库根目录运行 `python -m run_configs.awf --suite standard [--dry-run] [-- --seed 42]`。
"""
from __future__ import annotations

from run_configs.launcher import (
    MULTITAB_SCENARIOS,
    SEQUENCE_DEFENSES,
    ModelLaunchSpec,
    ParamValue,
    dataset_ids,
)

# AWF 论文完整训练超参配置（显式固化以便实验复现与手动扫参）
AWF_BASE_ARGS: dict[str, ParamValue] = {
    "model": "AWF",
    "optimizer": "RMSprop",
    "learning_rate": "0.0008",
    "lradj": "constant",
    "batch_size": "128",
    "train_epochs": "150",
    "patience": "50",
    "num_workers": "4",
    "redirect_output_to_checkpoint": "True",
}

STANDARD_DATASETS = dataset_ids("AWF_DF", SEQUENCE_DEFENSES, "Direction3000")
MULTITAB_DATASETS = dataset_ids("AWF_ARES", MULTITAB_SCENARIOS, "Direction3000")

AWF_LAUNCH_SPEC = ModelLaunchSpec(
    name="AWF",
    base_args=AWF_BASE_ARGS,
    suites={
        "standard": STANDARD_DATASETS,
        "multitab": MULTITAB_DATASETS,
    },
    default_suite="standard",
    default_description="awf",
)

main = AWF_LAUNCH_SPEC.main


if __name__ == "__main__":
    raise SystemExit(main())

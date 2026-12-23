"""TikTok 扁平批量启动脚本。

遵循 ADR-0002：仅声明 TikTok 专属基础参数与预设数据集套件，并由 `run_configs.launcher`
顺序调用根目录统一入口 `run.py`。

在仓库根目录运行 `python -m run_configs.tiktok --suite standard [--dry-run] [-- --seed 42]`。
"""
from __future__ import annotations

from run_configs.launcher import (
    MULTITAB_SCENARIOS,
    SEQUENCE_DEFENSES,
    ModelLaunchSpec,
    ParamValue,
    dataset_ids,
)

# TikTok 论文完整训练超参配置（显式固化以便实验复现与手动扫参）
TIKTOK_BASE_ARGS: dict[str, ParamValue] = {
    "model": "TikTok",
    "optimizer": "Adamax",
    "learning_rate": "0.002",
    "lradj": "constant",
    "batch_size": "128",
    "train_epochs": "150",
    "patience": "50",
    "num_workers": "4",
    "redirect_output_to_checkpoint": "True",
}

STANDARD_DATASETS = dataset_ids("TikTok_DF", SEQUENCE_DEFENSES, "DT5000")
MULTITAB_DATASETS = dataset_ids("TikTok_ARES", MULTITAB_SCENARIOS, "DT5000")

TIKTOK_LAUNCH_SPEC = ModelLaunchSpec(
    name="TikTok",
    base_args=TIKTOK_BASE_ARGS,
    suites={
        "standard": STANDARD_DATASETS,
        "multitab": MULTITAB_DATASETS,
    },
    default_suite="standard",
    default_description="tiktok",
)

main = TIKTOK_LAUNCH_SPEC.main


if __name__ == "__main__":
    raise SystemExit(main())

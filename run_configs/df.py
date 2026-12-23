"""DF (Deep Fingerprinting) 扁平批量启动脚本。

遵循 ADR-0002：仅声明 DF 专属基础参数与预设数据集套件，并由 `run_configs.launcher`
顺序调用根目录统一入口 `run.py`。

在仓库根目录运行 `python -m run_configs.df --suite standard [--dry-run] [-- --seed 42]`。
"""
from __future__ import annotations

from run_configs.launcher import (
    MULTITAB_SCENARIOS,
    SEQUENCE_DEFENSES,
    ModelLaunchSpec,
    ParamValue,
    dataset_ids,
)

# DF 专属训练配置（与 run.py 通用默认值一致的参数不在此重复声明）
# 手动扫参时，可直接将任意值改为列表（例如 "learning_rate": ["0.001", "0.002"]），
# 多个列表会自动按笛卡尔积展开并为每组生成独立 description 后缀。
DF_BASE_ARGS: dict[str, ParamValue] = {
    "model": "DF",
    "optimizer": "Adam",
    "learning_rate": "0.002",
    "lradj": "constant",
    "batch_size": "128",
    "train_epochs": "150",
    "patience": "50",
    "num_workers": "4",
    "redirect_output_to_checkpoint": "True",
}

STANDARD_DATASETS = dataset_ids("DF_DF", SEQUENCE_DEFENSES, "Direction5000")
MULTITAB_DATASETS = dataset_ids("DF_ARES", MULTITAB_SCENARIOS, "Direction5000")

DF_LAUNCH_SPEC = ModelLaunchSpec(
    name="DF",
    base_args=DF_BASE_ARGS,
    suites={
        "standard": STANDARD_DATASETS,
        "multitab": MULTITAB_DATASETS,
    },
    default_suite="standard",
    default_description="df",
)

main = DF_LAUNCH_SPEC.main


if __name__ == "__main__":
    raise SystemExit(main())

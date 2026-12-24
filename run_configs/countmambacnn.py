"""CountMambaCNN（ATOM18）扁平批量启动脚本。

遵循 ADR-0002：仅声明 CountMambaCNN 专属基础参数与预设数据集套件，并由 `run_configs.launcher`
顺序调用根目录统一入口 `run.py`。

在仓库根目录运行 `python -m run_configs.countmambacnn --suite standard [--dry-run] [-- --seed 0]`。

默认开启训练期随机时间前缀，数据集须带逐包信息：有防御的 ATOM18 数据集内嵌，无防御的须追加
`-- --time_index_dir <独立索引目录>`（自带逐包信息的数据集会忽略它，整套可一次运行）。
没有逐包信息的旧数据集（含 17 行表示，时间截断不支持）用
`-- --train_time_prefix False --prefix_sampling True` 改为按列数采样前缀。
"""
from __future__ import annotations

from run_configs.launcher import COUNT_DEFENSES, ModelLaunchSpec, ParamValue, dataset_ids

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

STANDARD_DATASETS = dataset_ids("CountMambaCNN_ATOM18_DF", COUNT_DEFENSES)

COUNTMAMBACNN_LAUNCH_SPEC = ModelLaunchSpec(
    name="CountMambaCNN",
    base_args=COUNTMAMBACNN_BASE_ARGS,
    model_args={"count_pre_ln": "True"},
    suites={"standard": STANDARD_DATASETS},
    default_suite="standard",
    default_description="countmambacnn_atom18",
)

main = COUNTMAMBACNN_LAUNCH_SPEC.main


if __name__ == "__main__":
    raise SystemExit(main())

"""统一网站指纹训练与评估引擎包（唯一对外接缝）。

对外仅暴露 `Engine`、`EngineConfig`、`TrainConfig` 以及模型无关前缀监督工具；
内部按职责拆分为配置/构建（`config`）、模型钩子与默认分类损失（`hooks`）、
通用前缀监督（`prefix_supervision`）、优化器（`optimizer`）、调度与早停（`scheduler`）、
评估循环（`eval_loop`）、训练循环（`train_loop`）与生命周期编排（`engine`）。
"""
from __future__ import annotations

from engine.config import EngineConfig, TrainConfig
from engine.engine import Engine
from engine.prefix_supervision import (
    compute_k50_prefix_loss,
    downsample_padding_mask,
    sample_batch_prefixes,
)

__all__ = [
    "Engine",
    "EngineConfig",
    "TrainConfig",
    "compute_k50_prefix_loss",
    "downsample_padding_mask",
    "sample_batch_prefixes",
]

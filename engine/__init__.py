"""统一网站指纹训练与评估引擎包（唯一对外接缝）。

对外仅暴露 `Engine`、`EngineConfig` 与 `TrainConfig`；
内部按职责拆分为配置/构建（`config`）、模型钩子与默认分类损失（`hooks`）、
优化器（`optimizer`）、调度与早停（`scheduler`）、评估循环（`eval_loop`）、
训练循环（`train_loop`）与生命周期编排（`engine`）。
"""
from __future__ import annotations

from engine.config import EngineConfig, TrainConfig
from engine.engine import Engine

__all__ = [
    "Engine",
    "EngineConfig",
    "TrainConfig",
]

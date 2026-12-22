"""统一网站指纹训练与评估引擎包（唯一运行时对外接缝）。

对外暴露 `Engine`、`EngineConfig`、`TrainConfig`、`TrainStats` 与 `SUPPORTED_OPTIMIZERS`；
内部前缀监督工具（`engine.prefix_supervision`）由 `engine.hooks.ModelHooks` 单向适配调用，
不要求模型包反向导入 `engine`。
"""
from __future__ import annotations

from engine.config import EngineConfig, TrainConfig
from engine.engine import Engine
from engine.optimizer import SUPPORTED_OPTIMIZERS
from engine.train_loop import TrainStats

__all__ = [
    "Engine",
    "EngineConfig",
    "SUPPORTED_OPTIMIZERS",
    "TrainConfig",
    "TrainStats",
]

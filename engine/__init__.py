"""统一网站指纹训练与评估引擎包（唯一对外接缝）。

对外仅暴露 `Engine`、`EngineConfig`、`build_model` 与 `resolve_device`；
内部按职责拆分为配置/构建（`config`）、可选模型钩子（`hooks`）、评估循环（`eval_loop`）、
训练循环（`train_loop`）与生命周期编排（`engine`）。
"""
from __future__ import annotations

from engine.config import EngineConfig, build_model, resolve_device
from engine.engine import Engine

__all__ = [
    "Engine",
    "EngineConfig",
    "build_model",
    "resolve_device",
]

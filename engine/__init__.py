"""统一网站指纹训练与评估引擎包（唯一运行时对外接缝）。

对外仅暴露 `Engine`、`EngineConfig`、`TrainConfig` 与 `TrainStats`；
模型损失辅助函数（`compute_masked_prefix_loss`、`downsample_padding_mask`）
位于 `engine.prefix_supervision` 独立接缝下，供模型 `compute_train_loss` 钩子按需导入。
"""
from __future__ import annotations

from engine.config import EngineConfig, TrainConfig
from engine.engine import Engine
from engine.train_loop import TrainStats

__all__ = [
    "Engine",
    "EngineConfig",
    "TrainConfig",
    "TrainStats",
]

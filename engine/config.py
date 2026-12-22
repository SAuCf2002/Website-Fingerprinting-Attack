"""引擎不可变配置（`EngineConfig` / `TrainConfig`）与惰性模型构造器。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import inspect
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch.nn as nn

from data_provider import DatasetMetadata
from model import get_model_class


@dataclass(frozen=True)
class TrainConfig:
    """训练专属不可变超参配置（仅训练模式需要，无重复默认值，由 CLI 入口统一显式传入）。

    使用时机：
        当任务需要执行训练循环时，由 `run.py` 或测试构造并挂载到 `EngineConfig.train`；
        纯评估模式将 `EngineConfig.train` 置为 `None`，彻底免去填写无关训练超参的负担。
    """

    train_epochs: int
    learning_rate: float
    weight_decay: float
    optimizer: str
    lradj: str
    warmup_epoch: int
    skip_warmup: bool
    patience: int
    early_stop_mode: str
    label_smoothing: float
    gradient_accumulation_steps: int
    grad_clip_norm: float
    shuffle_val: bool
    max_samples: int | float | None
    prefix_sampling: bool
    min_prefix_len: int
    prefix_mask_mode: str

    def __post_init__(self) -> None:
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}."
            )
        if self.min_prefix_len < 1:
            raise ValueError(f"min_prefix_len must be >= 1, got {self.min_prefix_len}.")
        if self.prefix_mask_mode not in ("padding", "valid"):
            raise ValueError(
                f"prefix_mask_mode must be 'padding' or 'valid', got {self.prefix_mask_mode!r}."
            )


@dataclass(frozen=True)
class EngineConfig:
    """单次训练或评估任务的不可变运行配置（通用字段 + 可选 `train: TrainConfig`）。

    使用时机：
        由 `run.py` 解析命令行参数后组装，或由测试代码直接构造并传入 `Engine`。
        - 训练模式：`train` 为非空 `TrainConfig` 实例；
        - 纯评估模式：`train=None`（仅需填写 7 个通用必填字段）。
    """

    model: str
    dataset_root: Path
    data_type: str
    device: str
    batch_size: int
    num_workers: int
    use_amp: bool
    dump_probs_path: Path | None = None
    train: TrainConfig | None = None
    model_kwargs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        """将 `model_kwargs` 冻结为只读 `MappingProxyType`，保证配置完全不可变。"""
        object.__setattr__(self, "model_kwargs", MappingProxyType(dict(self.model_kwargs)))

    @property
    def is_training(self) -> bool:
        """当前配置是否启用训练模式（等价于 `self.train is not None`）。"""
        return self.train is not None


def build_model(
    model_name: str,
    metadata: DatasetMetadata,
    *,
    model_kwargs: Mapping[str, Any] | None = None,
) -> nn.Module:
    """按注册名称惰性加载模型类，绑定 `DatasetMetadata` 并校验透传的模型专属开关。

    使用时机：
        `Engine` 读取只读数据集元数据后实例化网络时调用（内部辅助函数）。

    参数：
        model_name (str): 模型注册表中的标准模型名称（如 `'DF'`、`'CountMambaCNN'`）。
        metadata (DatasetMetadata): 只读数据集显式暴露的类别数、序列长度、通道数等元数据。
        model_kwargs (Mapping[str, Any] | None): 可选模型专属构造参数（如 `count_pre_ln`、
            `count_attention_pools`）；若包含目标模型 `__init__` 不接受的键，立即抛出 `ValueError`。

    返回：
        nn.Module: 实例化并转为 `float32` 的模型对象。
    """
    model_cls = get_model_class(model_name)
    available_kwargs: dict[str, Any] = {
        "num_class": metadata.num_class,
        "seq_len": metadata.seq_len,
        "num_tabs": metadata.num_tabs,
        "num_channels": metadata.num_channels,
    }
    # 仅传入目标模型 __init__ 显式声明的元数据参数，避免不同模型构造签名耦合
    signature = inspect.signature(model_cls.__init__)
    accepted: dict[str, Any] = {
        name: value
        for name, value in available_kwargs.items()
        if name in signature.parameters
    }

    if model_kwargs:
        unsupported = sorted(key for key in model_kwargs if key not in signature.parameters)
        if unsupported:
            raise ValueError(
                f"Model {model_name!r} does not accept model_kwargs {unsupported}; "
                f"supported parameters: {sorted(p for p in signature.parameters if p != 'self')}."
            )
        accepted.update(model_kwargs)

    return model_cls(**accepted).float()

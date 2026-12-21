"""引擎不可变配置、GPU 优先设备校验与惰性模型构造器。"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any

import torch.nn as nn

from data_provider.dataset import DatasetMetadata
from model import get_model_class
from util.runtime import resolve_device


@dataclass(frozen=True)
class EngineConfig:
    """单次训练或评估任务的不可变运行配置（无重复默认值，由 CLI 入口统一提供并显式传入）。

    使用时机：
        由 `run.py` 解析命令行参数后完整组装，或由测试代码显式构造并传入 `Engine`。
        所有字段均不设默认值，避免与 `run.py` 默认值产生双份真相或漏传参数被静默掩盖。
    """

    model: str
    dataset_root: Path
    data_type: str
    is_training: bool
    device: str
    batch_size: int
    num_workers: int
    shuffle_val: bool
    max_samples: int | float | None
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
    use_amp: bool
    dump_probs_path: Path | None


def build_model(model_name: str, metadata: DatasetMetadata) -> nn.Module:
    """按注册名称惰性加载模型类，并从 `DatasetMetadata` 绑定其声明的显式构造参数。

    使用时机：
        `Engine` 读取只读数据集元数据后实例化网络时调用。

    参数：
        model_name (str): 模型注册表中的标准模型名称（如 `'DF'`）。
        metadata (DatasetMetadata): 只读数据集显式暴露的类别数、序列长度、通道数等元数据。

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
    # 仅传入目标模型 __init__ 显式声明的参数，避免不同模型构造签名耦合
    signature = inspect.signature(model_cls.__init__)
    accepted = {
        name: value
        for name, value in available_kwargs.items()
        if name in signature.parameters
    }
    return model_cls(**accepted).float()

"""引擎不可变配置、GPU 优先设备校验与惰性模型构造器。"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from data_provider.dataset import DatasetMetadata
from model import get_model_class


@dataclass(frozen=True)
class EngineConfig:
    """单次训练或评估任务的不可变运行配置（显式替代旧版 `args: Any` 透传）。

    使用时机：
        由 `run.py` 解析命令行参数后组装，或由测试代码直接构造并传入 `Engine`。
    """

    model: str
    dataset_root: Path
    data_type: str = "MTAF"
    is_training: bool = True
    device: str = "cuda"
    batch_size: int = 128
    num_workers: int = 0
    shuffle_val: bool = False
    max_samples: int | float | None = None
    train_epochs: int = 150
    learning_rate: float = 2e-3
    weight_decay: float = 0.0
    optimizer: str = "Adam"
    lradj: str = "constant"
    warmup_epoch: int = 0
    skip_warmup: bool = False
    patience: int = 50
    early_stop_mode: str = "strict"
    label_smoothing: float = 0.0
    gradient_accumulation_steps: int = 1
    grad_clip_norm: float = 1.0
    use_amp: bool = False
    dump_probs_path: Path | None = None


def resolve_device(device_spec: str) -> torch.device:
    """将设备字符串解析为 `torch.device`，请求 CUDA 且无可用 GPU 时立即报错。

    使用时机：
        由 `run.py` 与 `Engine.__init__` 共享调用，确保 GPU 优先策略与失败语义完全一致，
        不做静默 CPU 降级。

    参数：
        device_spec (str): 目标设备描述，默认 `'cuda'`（也可指定 `'cuda:0'`，或在单元测试中显式传入 `'cpu'`）。

    返回：
        torch.device: 校验通过的 PyTorch 设备对象；请求 CUDA 而不可用时抛出 `RuntimeError`。
    """
    device = torch.device(device_spec)
    if device.type == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() == 0):
        raise RuntimeError(
            f"CUDA device {device_spec!r} was requested, but no CUDA GPU is available."
        )
    return device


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

"""引擎不可变配置（`EngineConfig` / `TrainConfig`）与惰性模型构造器。"""
from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType, UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

import torch.nn as nn

from data_provider import DatasetMetadata
from model import get_model_class
from util.cli import str2bool

# 早停模式 -> 最小提升阈值（CLI `--early_stop_mode` 的可选值来源）
EARLY_STOP_DELTAS: Mapping[str, float] = MappingProxyType({"strict": 1e-5, "loose": 1e-2})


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
    # 训练期按时间百分比随机截断（ADR-0005），与按列数的 prefix_sampling 互斥
    train_time_prefix: bool

    def __post_init__(self) -> None:
        if self.early_stop_mode not in EARLY_STOP_DELTAS:
            raise ValueError(f"early_stop_mode must be 'strict' or 'loose', got {self.early_stop_mode!r}.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}."
            )
        if self.min_prefix_len < 1:
            raise ValueError(f"min_prefix_len must be >= 1, got {self.min_prefix_len}.")
        if self.train_time_prefix and self.prefix_sampling:
            raise ValueError("train_time_prefix and prefix_sampling cannot both be enabled.")


@dataclass(frozen=True)
class EngineConfig:
    """单次训练或评估任务的不可变运行配置（通用字段 + 可选 `train: TrainConfig`）。

    使用时机：
        由 `run.py` 解析命令行参数后组装，或由测试代码直接构造并传入 `Engine`。
        - 训练模式：`train` 为非空 `TrainConfig` 实例；
        - 纯评估模式：`train=None`（仅需填写 10 个通用必填字段）。
    """

    model: str
    dataset_root: Path
    data_type: str
    device: str
    batch_size: int
    num_workers: int
    use_amp: bool
    # 打开数据后顺序通读所用文件以预热页缓存
    prewarm_cache: bool
    # 测试集时间百分比（100 即全长）与独立逐包索引目录（None 即内嵌于数据文件）
    test_time_percent: float
    time_index_dir: Path | None
    dump_probs_path: Path | None = None
    train: TrainConfig | None = None
    model_kwargs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        """校验训练与时间截断的组合，并将 `model_kwargs` 冻结为只读 `MappingProxyType`，保证配置完全不可变。"""
        object.__setattr__(self, "model_kwargs", MappingProxyType(dict(self.model_kwargs)))
        if self.train is not None and self.test_time_percent != 100:
            raise ValueError(
                "训练报告只记录全长指标；按时间百分比评估请使用 --is_training False "
                f"（收到 test_time_percent={self.test_time_percent}）。"
            )

    @property
    def is_training(self) -> bool:
        """当前配置是否启用训练模式（等价于 `self.train is not None`）。"""
        return self.train is not None


def _coerce_string_value(
    key: str,
    raw_value: str,
    annotation: Any,
    default: Any,
) -> Any:
    """按目标模型 `__init__` 参数类型注解将 `--model_arg` 原始字符串转换为目标标量类型。

    使用时机：
        内部辅助函数，由 `build_model` 在处理字符串形式的 `model_kwargs` 时调用。
        支持 `bool`、`int`、`float`、`str` 及其含 `None` 的联合类型（如 `int | None`、
        `str | tuple[int, int]`）；遇到无法转换或不支持的注解类型时立即抛出 `ValueError`。

    参数：
        key (str): 目标参数名（用于构造清晰报错信息）。
        raw_value (str): 来自 CLI `--model_arg KEY=VALUE` 的原始字符串值。
        annotation (Any): 经 `get_type_hints` 解析后的参数类型注解（可能为 `inspect.Parameter.empty`）。
        default (Any): 参数默认值（当注解缺失时回退推断标量类型）。

    返回：
        Any: 转换后的 Python 标量值（`bool`/`int`/`float`/`str`/`None`）。
    """
    candidates: tuple[Any, ...]
    if annotation is inspect.Parameter.empty:
        if isinstance(default, bool):
            candidates = (bool,)
        elif isinstance(default, int):
            candidates = (int,)
        elif isinstance(default, float):
            candidates = (float,)
        elif isinstance(default, str):
            candidates = (str,)
        else:
            raise ValueError(
                f"Cannot infer target type for --model_arg {key!r}={raw_value!r}: "
                "missing type annotation on model __init__."
            )
    else:
        origin = get_origin(annotation)
        candidates = get_args(annotation) if origin in (Union, UnionType) else (annotation,)

    # 支持 Optional / T | None 的显式 "none" 赋值
    if type(None) in candidates and raw_value.strip().lower() == "none":
        return None

    non_none = tuple(c for c in candidates if c is not type(None))
    if Any in non_none:
        return raw_value

    # 按严格度顺序尝试解析：bool 必须先于 int（Python 中 bool 是 int 子类）
    last_error: ValueError | None = None
    for target_type in (bool, int, float, str):
        if target_type not in non_none:
            continue
        try:
            if target_type is bool:
                return str2bool(raw_value)
            if target_type is int:
                return int(raw_value)
            if target_type is float:
                return float(raw_value)
            return raw_value
        except ValueError as exc:
            last_error = exc

    if last_error is not None:
        raise ValueError(
            f"Invalid value for --model_arg {key!r}: {raw_value!r} cannot be converted to {annotation!r}."
        ) from last_error

    raise ValueError(
        f"Unsupported type annotation {annotation!r} for --model_arg {key!r}={raw_value!r}; "
        "only bool, int, float, str (and Optional/Union thereof) are supported via CLI."
    )


def build_model(
    model_name: str,
    metadata: DatasetMetadata,
    *,
    model_kwargs: Mapping[str, Any] | None = None,
) -> nn.Module:
    """按注册名称惰性加载模型类，绑定 `DatasetMetadata` 并自动转换校验透传的模型专属开关。

    使用时机：
        `Engine` 读取只读数据集元数据后实例化网络时调用（内部辅助函数）。

    参数：
        model_name (str): 模型注册表中的标准模型名称（如 `'DF'`、`'CountMambaCNN'`）。
        metadata (DatasetMetadata): 只读数据集显式暴露的类别数、序列长度、通道数与特征形状等元数据。
        model_kwargs (Mapping[str, Any] | None): 可选模型专属构造参数；字符串值会按目标模型
            `__init__` 类型注解自动转换为 `bool`/`int`/`float`/`str`（含 `None` 联合类型），
            未知键或非法值立即抛出 `ValueError`。

    返回：
        nn.Module: 实例化并转为 `float32` 的模型对象。
    """
    model_cls = get_model_class(model_name)
    available_kwargs: dict[str, Any] = {
        "num_class": metadata.num_class,
        "seq_len": metadata.seq_len,
        "num_tabs": metadata.num_tabs,
        "num_channels": metadata.num_channels,
        "feature_shape": metadata.feature_shape,
    }
    # 仅传入目标模型 __init__ 显式声明的元数据参数，避免不同模型构造签名耦合
    signature = inspect.signature(model_cls.__init__)
    accepted: dict[str, Any] = {
        name: value
        for name, value in available_kwargs.items()
        if name in signature.parameters
    }

    if model_kwargs:
        valid_params = {
            name
            for name, param in signature.parameters.items()
            if name != "self"
            and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        unsupported = sorted(key for key in model_kwargs if key not in valid_params)
        if unsupported:
            raise ValueError(
                f"Model {model_name!r} does not accept model_kwargs {unsupported}; "
                f"supported parameters: {sorted(valid_params)}."
            )
        try:
            # 某些模型可能含仅在 TYPE_CHECKING 下定义的前向注解，解析失败时回退为单参数原始注解/默认值推断
            type_hints = get_type_hints(model_cls.__init__)
        except Exception:
            type_hints = {}
        for key, value in model_kwargs.items():
            if isinstance(value, str):
                param = signature.parameters[key]
                annotation = type_hints.get(key, param.annotation)
                accepted[key] = _coerce_string_value(key, value, annotation, param.default)
            else:
                accepted[key] = value

    return model_cls(**accepted).float()

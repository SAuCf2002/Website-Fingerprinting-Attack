"""双格式 Checkpoint 加载器：透明支持纯 OrderedDict 与封装 dict（含 'model' 键）。"""
from __future__ import annotations

import os
import pickle
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import torch


def unwrap_state_dict(checkpoint: Any) -> OrderedDict[str, torch.Tensor]:
    """将已反序列化的 checkpoint 对象解包为纯净的 `OrderedDict[str, Tensor]`。

    使用时机：
        刚执行完 `torch.load` 后调用，兼容两种已存权重格式：
        1. 纯 `OrderedDict` / `dict[str, Tensor]`（如 CountMamba、DF、RF、Holmes、STMWF 的 `checkpoint.pth`）；
        2. 封装 `dict`（如 CountMambaCNN_ATOM18 的 `best.pt`，权重存放在 `checkpoint["model"]`，
           同时附带 `config`、`epoch`、`valid` 等元数据）。

    参数：
        checkpoint (Any): `torch.load` 返回的原始对象。

    返回：
        OrderedDict[str, torch.Tensor]: 可直接传给 `model.load_state_dict(..., strict=True)` 的权重字典，
            原样保留所有 `float32` 参数与 `int64` buffer（如 `num_batches_tracked`），不做任何数值或 dtype 修改。
            若输入不是有效映射或包含非张量条目，抛出 `ValueError`。
    """
    if not isinstance(checkpoint, Mapping) or len(checkpoint) == 0:
        raise ValueError(
            f"Expected a non-empty mapping checkpoint, got {type(checkpoint).__name__}."
        )

    # 判断是否为封装格式：存在 'model' 键且其值不是张量（避免误把名为 'model' 的权重张量当作外壳）
    if "model" in checkpoint and not isinstance(checkpoint["model"], torch.Tensor):
        candidate = checkpoint["model"]
        if not isinstance(candidate, Mapping) or len(candidate) == 0:
            raise ValueError(
                "Wrapper checkpoint 'model' entry must be a non-empty state_dict mapping."
            )
    else:
        candidate = checkpoint

    # 逐项校验键值均为 (str, Tensor)，确保保留原 dtype（含 float32 与 int64）和键序
    state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Invalid state_dict entry {key!r}: expected (str, torch.Tensor), "
                f"got ({type(key).__name__}, {type(value).__name__})."
            )
        state_dict[key] = value
    return state_dict


def load_checkpoint_state_dict(
    load_path: str | os.PathLike[str],
    map_location: str | torch.device = "cpu",
) -> OrderedDict[str, torch.Tensor]:
    """从磁盘安全加载 checkpoint 文件并透明解包为 `OrderedDict` 权重字典。

    使用时机：
        评估推理、续训加载预训练权重，或离线权重校验/重映射脚本读取 `.pth`/`.pt` 文件时调用。

    参数：
        load_path (str | os.PathLike[str]): 磁盘上的 checkpoint 文件路径。
        map_location (str | torch.device): 张量映射的目标设备，默认 `"cpu"` 以避免意外占用 GPU 显存。

    返回：
        OrderedDict[str, torch.Tensor]: 解包后的纯权重字典。文件不存在时抛出 `FileNotFoundError`。
    """
    path = os.fspath(load_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"[Error] Checkpoint not found: {path}")

    # 优先以安全模式 weights_only=True 加载；若封装 dict 中含非张量元数据导致反序列化受限，再回退到 weights_only=False
    try:
        raw = torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError):
        raw = torch.load(path, map_location=map_location, weights_only=False)

    return unwrap_state_dict(raw)

"""双格式 Checkpoint 加载器：透明支持纯 OrderedDict 与封装 dict（含 'model' 键）。"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import os
import pickle
import re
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


def get_checkpoint_indicator(results_file: str | os.PathLike[str], num_tabs: int) -> float | None:
    """从历史 `test_results.txt` 中解析上次保存的最佳核心指标分数。

    使用时机：
        断点续训或基于已有权重微调时调用，用于初始化 `EarlyStopping.best_score`，
        防止微调初期较低的验证分数覆盖已有的更优 checkpoint。

    参数：
        results_file (str | os.PathLike[str]): `test_results.txt` 文本路径。
        num_tabs (int): 标签页数量；`num_tabs == 1` 时匹配 `F1`，`num_tabs > 1` 时匹配 `AP@{num_tabs}`。

    返回：
        float | None: 解析到的历史最佳指标值；文件不存在或未匹配到时返回 None。
    """
    path = os.fspath(results_file)
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as handle:
            content = handle.read()
        if num_tabs > 1:
            # 多标签任务以 AP@K 为早停和最优模型判据
            match = re.search(rf"AP@{num_tabs}[=:]\s*([\d.]+)", content, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                print(f"[EarlyStopping] Loaded previous best AP@{num_tabs}: {score:.4f}")
                return score
        else:
            # 单标签任务以 macro-F1 为早停和最优模型判据
            match = re.search(r"F1[=:]\s*([\d.]+)", content, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                print(f"[EarlyStopping] Loaded previous best F1: {score:.4f}")
                return score
    except Exception:
        print("[Warning] Failed to parse previous best metric; starting from scratch.")
    return None


def resolve_checkpoint(
    checkpoint_root: str | os.PathLike[str],
    setting: str,
    *,
    is_training: bool,
    pretrained_model: str | os.PathLike[str] | None = None,
    use_pretrained: bool = False,
    num_tabs: int = 1,
    map_location: str | torch.device = "cpu",
) -> tuple[OrderedDict[str, torch.Tensor] | None, float | None, str]:
    """根据运行模式解析本次实验的权重保存路径，并按需加载已有权重与历史最佳分数。

    使用时机：
        实验启动入口（`run.py`）在构建模型后、开始训练或测试前调用。
        - 若指定了 `pretrained_model`：加载该外部权重，但保存路径仍指向当前 `setting` 目录；
        - 若为测试模式（`not is_training`）或开启续训且本地权重存在：加载当前 `setting` 下的权重；
        - 若为全新训练：不加载权重，仅创建目录并返回保存路径。

    参数：
        checkpoint_root (str | os.PathLike[str]): 权重根目录路径（来自 `util.paths.resolve_checkpoint_root`）。
        setting (str): 由 `get_setting` 生成的当前实验唯一目录名。
        is_training (bool): 当前是否为训练模式；False 表示纯评估/测试模式。
        pretrained_model (str | os.PathLike[str] | None): 可选的外部预训练权重文件路径。
        use_pretrained (bool): 训练模式下是否尝试从当前 `setting` 目录续训，默认 False。
        num_tabs (int): 标签页数量，用于解析历史 `test_results.txt` 指标（1 解析 F1，>1 解析 AP@K）。
        map_location (str | torch.device): 加载权重时的设备映射，默认 `"cpu"`。

    返回：
        tuple[OrderedDict[str, torch.Tensor] | None, float | None, str]:
            三元组 `(state_dict, pretrained_best_score, checkpoint_path)`：
            - `state_dict`: 加载并解包后的权重字典；全新训练时为 None；
            - `pretrained_best_score`: 历史最佳指标（供早停参考）；无记录或全新训练时为 None；
            - `checkpoint_path`: 本次实验用于保存最佳权重的目标 `.pth` 路径。
    """
    root = os.fspath(checkpoint_root)
    checkpoint_path = os.path.join(root, setting, "checkpoint.pth")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    if pretrained_model:
        load_path = os.fspath(pretrained_model)
    elif not is_training or (use_pretrained and os.path.exists(checkpoint_path)):
        load_path = checkpoint_path
    else:
        return None, None, checkpoint_path

    print(f"[Model] Loading checkpoint: {load_path}")
    state_dict = load_checkpoint_state_dict(load_path, map_location=map_location)

    results_file = os.path.join(root, setting, "test_results.txt")
    pretrained_best_score = get_checkpoint_indicator(results_file, num_tabs)
    return state_dict, pretrained_best_score, checkpoint_path

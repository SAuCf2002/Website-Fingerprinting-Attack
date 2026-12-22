"""优化器工厂：按名称构建优化器，并自动为 bias / 1D / 归一化层 / 显式标记参数豁免权重衰减。"""
from __future__ import annotations

from typing import Any

import torch
from torch import optim

# 支持的优化器类型映射表与注册名元组（供 CLI `--optimizer` 提前校验）
_OPTIMIZER_MAP = {
    "AdamW": optim.AdamW,
    "Adam": optim.Adam,
    "RAdam": optim.RAdam,
    "Adamax": optim.Adamax,
    "RMSprop": optim.RMSprop,
}
SUPPORTED_OPTIMIZERS: tuple[str, ...] = tuple(_OPTIMIZER_MAP.keys())


def _is_no_decay_param(
    name: str,
    param: torch.Tensor,
    explicit_no_decay: set[str],
) -> bool:
    """判断单个参数是否应豁免权重衰减（`weight_decay = 0.0`）。

    使用时机：
        内部辅助函数，由 `build_param_groups` 遍历每个可训练参数时调用。
        遵循主流深度学习约定：模型 `no_weight_decay()` 声明参数、偏置、1D 参数（含位置/缩放向量）、
        归一化层参数及显式标记参数不做权重衰减。

    参数：
        name (str): 参数在模型中的完整名称（如 `'stages.0.norm.weight'`）。
        param (torch.Tensor): 参数张量本身。
        explicit_no_decay (set[str]): 模型通过 `no_weight_decay()` 声明的免衰减参数名集合。

    返回：
        bool: True 表示豁免权重衰减（设为 `0.0`），False 表示施加常规 `weight_decay`。
    """
    # 支持模型通过 no_weight_decay() 或 param._no_weight_decay = True 显式声明免衰减
    if name in explicit_no_decay or name.rsplit(".", 1)[-1] in explicit_no_decay:
        return True
    if getattr(param, "_no_weight_decay", False):
        return True
    if param.ndim == 1:
        return True
    lower = name.lower()
    if lower.endswith(".bias") or lower == "bias":
        return True
    if any(norm in lower for norm in ("norm", "ln", "bn", "layer_norm", "batch_norm")):
        return True
    return False


def build_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """将模型可训练参数拆分为 `decay` 与 `no_decay` 两个参数组。

    使用时机：
        由 `get_optimizer` 调用；当外部脚本需要检查模型权重衰减分组时也可直接调用。

    参数：
        model (torch.nn.Module): 待分组参数的 PyTorch 模型。
        weight_decay (float): 常规权重参数的衰减系数（豁免组固定为 `0.0`）。

    返回：
        list[dict[str, Any]]: 非空的参数组列表，每项包含 `name`、`weight_decay`、`params`。
    """
    no_weight_decay_fn = getattr(model, "no_weight_decay", None)
    explicit_no_decay: set[str] = (
        set(no_weight_decay_fn()) if callable(no_weight_decay_fn) else set()
    )

    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        # 跳过已冻结（requires_grad=False）的参数
        if not param.requires_grad:
            continue
        if _is_no_decay_param(name, param, explicit_no_decay):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"name": "decay", "weight_decay": float(weight_decay), "params": decay_params})
    if no_decay_params:
        groups.append({"name": "no_decay", "weight_decay": 0.0, "params": no_decay_params})
    return groups


def get_optimizer(
    model: torch.nn.Module,
    *,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float = 0.0,
) -> optim.Optimizer:
    """根据显式超参为任意模型构建优化器，并自动应用权重衰减豁免规则。

    使用时机：
        实验引擎在训练初始化阶段调用，创建本轮训练使用的优化器实例。

    参数：
        model (torch.nn.Module): 待训练的 PyTorch 模型实例。
        optimizer_name (str): 优化器名称，支持 `'AdamW'`、`'Adam'`、`'RAdam'`、`'Adamax'`、`'RMSprop'`。
        learning_rate (float): 初始学习率，必须 > 0。
        weight_decay (float): 常规参数的权重衰减系数，默认 `0.0`（必须 >= 0）。

    返回：
        torch.optim.Optimizer: 配置好 `decay` / `no_decay` 参数组的优化器实例。
            遇到不支持的优化器名或非法数值参数时抛出 `ValueError`。
    """
    optimizer_cls = _OPTIMIZER_MAP.get(optimizer_name)
    if optimizer_cls is None:
        raise ValueError(f"Unsupported optimizer type: {optimizer_name!r}")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")

    param_groups = build_param_groups(model, weight_decay=weight_decay)
    for group in param_groups:
        wd_str = f", wd={group['weight_decay']:.4f}" if group["weight_decay"] > 0 else ""
        print(f"  [Optimizer] {group['name']}: params={len(group['params'])}{wd_str}")

    return optimizer_cls(param_groups, lr=learning_rate)

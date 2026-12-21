"""优化器工厂：支持权重衰减豁免规则与可选的分层学习率衰减（Layer-wise LR Decay）。"""
from __future__ import annotations

from typing import Any

import torch
from torch import optim

# 支持的优化器类型映射表
_OPTIMIZER_MAP = {
    "AdamW": optim.AdamW,
    "Adam": optim.Adam,
    "RAdam": optim.RAdam,
    "Adamax": optim.Adamax,
    "RMSprop": optim.RMSprop,
}


def get_optimizer(model: torch.nn.Module, args: Any) -> optim.Optimizer:
    """根据参数配置为模型构建优化器，并自动应用权重衰减豁免与可选分层学习率分组。

    使用时机：
        实验引擎在开始训练前（`train()` 初始化阶段）调用，创建本轮训练使用的优化器实例。

    参数：
        model (torch.nn.Module): 待训练的 PyTorch 模型实例。
        args (Any): 参数对象，需包含以下属性：
            - `optimizer` (str): 优化器名称（`'AdamW'`/`'Adam'`/`'RAdam'`/`'Adamax'`/`'RMSprop'`）；
            - `learning_rate` (float): 基础学习率；
            - `weight_decay` (float): 权重衰减系数；
            - `use_layer_decay` (bool): 是否启用分层学习率衰减；
            - `layer_decay` (float): 分层学习率衰减底数（如 `0.75`）；
            - `model` (str, 可选): 模型名称（仅在开启 `use_layer_decay=True` 且模型未实现自定义钩子时用于分层）。

    返回：
        torch.optim.Optimizer: 配置好 `param_groups`（含 `lr_scale` 与 `weight_decay`）的优化器实例。
            遇到不支持的优化器名时抛出 `ValueError`。
    """
    param_groups = param_groups_lrd(
        model=model,
        weight_decay=args.weight_decay,
        use_layer_decay=args.use_layer_decay,
        layer_decay=args.layer_decay,
        model_name=getattr(args, "model", ""),
    )

    for group in param_groups:
        decay_label = "decay" if group["weight_decay"] > 0 else "no_decay"
        wd_str = f", wd={group['weight_decay']:.4f}" if group["weight_decay"] > 0 else ""
        print(
            f"  [Optimizer] {group['name']} ({decay_label}): "
            f"lr_scale={group['lr_scale']:.4f}, params={len(group['params'])}{wd_str}"
        )

    optimizer_cls = _OPTIMIZER_MAP.get(args.optimizer)
    if optimizer_cls is None:
        raise ValueError(f"Unsupported optimizer type: {args.optimizer!r}")
    return optimizer_cls(param_groups, lr=args.learning_rate)


def param_groups_lrd(
    model: torch.nn.Module,
    weight_decay: float,
    use_layer_decay: bool,
    layer_decay: float,
    model_name: str = "",
) -> list[dict[str, Any]]:
    """将模型的可训练参数拆分为带 `weight_decay` 和 `lr_scale` 属性的参数组列表。

    使用时机：
        由 `get_optimizer` 调用；当外部脚本需要单独检查或自定义优化器参数分组时也可直接调用。
        注意：`use_layer_decay=False` 时不依赖任何模型名映射，任意 `nn.Module` 均可直接使用。

    参数：
        model (torch.nn.Module): 待分组参数的模型。
        weight_decay (float): 常规权重参数的衰减系数（豁免组固定为 `0.0`）。
        use_layer_decay (bool): 是否按层深对不同模块施加递减学习率缩放。
        layer_decay (float): 分层衰减系数 `d`（第 `i` 层缩放因子为 `d^(num_layers - i)`，越靠近输入层越小）。
        model_name (str): 模型名称，默认为空字符串，仅 `use_layer_decay=True` 时作为回退分层依据。

    返回：
        list[dict[str, Any]]: 可直接传给 PyTorch 优化器的参数组列表，每项包含
            `name`、`lr_scale`、`weight_decay`、`params` 四个键。
    """
    if use_layer_decay:
        num_layers, num_stages = _calculate_num_layers(model, model_name)
        print(
            f"[Optimizer] Layer-wise LR decay enabled: "
            f"num_layers={num_layers}, num_stages={num_stages}, layer_decay={layer_decay}"
        )
        # 浅层（靠近输入，layer_id 小）使用更小的学习率缩放因子，深层/分类头使用更接近 1.0 的学习率
        layer_scales = [layer_decay ** (num_layers - i) for i in range(num_layers + 1)]
    else:
        num_layers = 1
        layer_scales = [1.0, 1.0]
        print("[Optimizer] Layer-wise LR decay disabled (lr_scale=1.0 for all layers)")

    param_groups: dict[str, dict[str, Any]] = {}
    for name, param in model.named_parameters():
        # 跳过已冻结（requires_grad=False）的参数
        if not param.requires_grad:
            continue

        if _should_not_decay(name, param):
            flag_decay = "no_decay"
            this_decay = 0.0
        else:
            flag_decay = "decay"
            this_decay = weight_decay

        layer_id = _get_layer_id(model, name, num_layers, model_name) if use_layer_decay else 0
        lr_scale = layer_scales[layer_id] if use_layer_decay else 1.0
        group_name = f"layer_{layer_id}_{flag_decay}"

        if group_name not in param_groups:
            param_groups[group_name] = {
                "name": group_name,
                "lr_scale": lr_scale,
                "weight_decay": this_decay,
                "params": [],
            }
        param_groups[group_name]["params"].append(param)

    return list(param_groups.values())


def _should_not_decay(name: str, param: torch.Tensor) -> bool:
    """判断单个参数是否应豁免权重衰减（weight_decay = 0）。

    使用时机：
        内部辅助函数，由 `param_groups_lrd` 遍历每个可训练参数时调用。
        遵循主流深度学习约定：偏置、1D 参数（含位置/缩放向量）、归一化层参数及显式标记参数不做权重衰减。

    参数：
        name (str): 参数在模型中的完整名称（如 `'stages.0.norm.weight'`）。
        param (torch.Tensor): 参数张量本身。

    返回：
        bool: True 表示豁免权重衰减（设为 0.0），False 表示施加常规 `weight_decay`。
    """
    # 支持模型在特定参数上通过 param._no_weight_decay = True 显式声明免衰减（如 Mamba A_log / D）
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


def _calculate_num_layers(model: torch.nn.Module, model_name: str) -> tuple[int, int]:
    """计算模型用于分层学习率衰减的逻辑层数与主干 stage 数。

    使用时机：
        内部辅助函数，仅在 `use_layer_decay=True` 时调用。
        优先调用模型自身的 `get_num_layers()` 协议方法；否则回退到保留模型的内置结构规则。

    参数：
        model (torch.nn.Module): 模型实例。
        model_name (str): 模型名称。

    返回：
        tuple[int, int]: `(num_layers, num_stages)`，分别表示总逻辑层数和主干块/阶段数。
    """
    if hasattr(model, "get_num_layers"):
        num_layers = int(model.get_num_layers())
        return num_layers, max(num_layers - 2, 0)
    if model_name == "CountMambaCNN" and hasattr(model, "stages"):
        num_stages = len(model.stages)
        return num_stages + 2, num_stages
    if model_name == "CountMamba" and hasattr(model, "blocks"):
        num_stages = len(model.blocks)
        return num_stages + 2, num_stages
    if model_name == "ARES" and hasattr(model, "topm_mhsa"):
        num_stages = len(model.topm_mhsa.nets)
        return num_stages + 2, num_stages
    return 1, 0


def _get_layer_id(model: torch.nn.Module, name: str, num_layers: int, model_name: str) -> int:
    """根据参数名映射该参数所属的逻辑层索引 `layer_id`。

    使用时机：
        内部辅助函数，仅在 `use_layer_decay=True` 时由 `param_groups_lrd` 调用。
        优先调用模型自身的 `get_layer_id(name, num_layers)` 协议方法；否则按内置规则划分（嵌入层=0，主干=1..S，输出头=num_layers-1）。

    参数：
        model (torch.nn.Module): 模型实例。
        name (str): 参数完整名称。
        num_layers (int): 由 `_calculate_num_layers` 返回的总逻辑层数。
        model_name (str): 模型名称。

    返回：
        int: 该参数对应的层索引 `layer_id`。若内置模型遇到无法识别的参数名，抛出 `ValueError`。
    """
    if hasattr(model, "get_layer_id"):
        return int(model.get_layer_id(name, num_layers))

    if model_name == "CountMambaCNN":
        if "patch_embed" in name or name == "pos_embed":
            return 0
        if "stages." in name:
            return int(name.split(".")[1]) + 1
        if "head" in name:
            return num_layers - 1
        raise ValueError(f"Unable to assign layer id for CountMambaCNN parameter {name!r}.")

    if model_name == "CountMamba":
        if name.startswith(("patch_embed.", "local_model.", "cls_token", "pos_embed")):
            return 0
        if name.startswith("blocks."):
            return int(name.split(".")[1]) + 1
        if name.startswith(("fc_norm.", "fc.")):
            return num_layers - 1
        raise ValueError(f"Unable to assign layer id for CountMamba parameter {name!r}.")

    if model_name == "ARES":
        if name.startswith(("profiling.", "pos_embed")):
            return 0
        if name.startswith("topm_mhsa.nets."):
            return int(name.split(".")[2]) + 1
        if name.startswith("mlp."):
            return num_layers - 1
        raise ValueError(f"Unable to assign layer id for ARES parameter {name!r}.")

    return 0

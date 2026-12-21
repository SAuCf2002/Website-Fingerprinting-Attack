"""Optimizer factory with weight-decay exclusions and optional layer-wise LR decay."""
from __future__ import annotations

from typing import Any

import torch
from torch import optim

_OPTIMIZER_MAP = {
    "AdamW": optim.AdamW,
    "Adam": optim.Adam,
    "RAdam": optim.RAdam,
    "Adamax": optim.Adamax,
    "RMSprop": optim.RMSprop,
}


def get_optimizer(model: torch.nn.Module, args: Any) -> optim.Optimizer:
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
    if use_layer_decay:
        num_layers, num_stages = _calculate_num_layers(model, model_name)
        print(
            f"[Optimizer] Layer-wise LR decay enabled: "
            f"num_layers={num_layers}, num_stages={num_stages}, layer_decay={layer_decay}"
        )
        layer_scales = [layer_decay ** (num_layers - i) for i in range(num_layers + 1)]
    else:
        num_layers = 1
        layer_scales = [1.0, 1.0]
        print("[Optimizer] Layer-wise LR decay disabled (lr_scale=1.0 for all layers)")

    param_groups: dict[str, dict[str, Any]] = {}
    for name, param in model.named_parameters():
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

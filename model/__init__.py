"""Website Fingerprinting 模型惰性注册表。

按需通过 `importlib.import_module` 延迟导入目标模型子包，避免导入纯 PyTorch 模型
（如 DF）时触发 `mamba_ssm` 等可选重型依赖的加载错误。
"""
from __future__ import annotations

import importlib
from typing import Type

import torch.nn as nn

# 模型名 -> 自包含模型子包路径映射（后续工单按需追加新迁入模型）
_MODEL_MODULES: dict[str, str] = {
    "AWF": "model.AWF",
    "TikTok": "model.TikTok",
    "VarCNN": "model.VarCNN",
    "ARES": "model.ARES",
    "TMWF": "model.TMWF",
    "DF": "model.DF",
    "CountMamba": "model.CountMamba",
    "CountMambaCNN": "model.CountMambaCNN",
}

REGISTERED_MODELS: tuple[str, ...] = tuple(_MODEL_MODULES.keys())


def get_model_class(model_name: str) -> Type[nn.Module]:
    """按模型名称惰性加载并返回对应子包导出的 `Model` 类。

    使用时机：
        实验引擎构造网络前调用，替代旧版 `exp_basic.py` 中启动即导入全部模型的静态字典。

    参数：
        model_name (str): 注册表中的标准模型名称（如 `'DF'`）。

    返回：
        Type[nn.Module]: 目标模型子包统一导出的 `Model` 类；未注册模型名抛出 `ValueError`。
    """
    module_path = _MODEL_MODULES.get(model_name)
    if module_path is None:
        raise ValueError(
            f"Unsupported model {model_name!r}; registered models: {list(REGISTERED_MODELS)}."
        )
    module = importlib.import_module(module_path)
    return module.Model

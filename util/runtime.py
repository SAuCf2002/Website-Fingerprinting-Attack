"""运行时环境配置工具：统一管理确定性随机种子与 CUDA GPU 设备校验/加速开关。"""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int, *, use_cuda: bool = False) -> None:
    """统一设置 Python、NumPy 与 PyTorch（及可选 CUDA）的随机种子。

    使用时机：
        每次实验迭代开始、离线数据划分或推理复现脚本启动时调用。

    参数：
        seed (int): 整数随机种子。
        use_cuda (bool): 是否同时设置 CUDA 随机种子，默认 False。

    返回：
        None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_spec: str, *, configure_cuda: bool = False) -> torch.device:
    """解析目标运行设备；请求 CUDA 且无可用 GPU 时立即报错，并可按需启用 CUDA 加速选项。

    使用时机：
        由 `run.py`（仅校验设备）、`Engine`（传入 `configure_cuda=True`）及下游推理脚本统一调用，
        保证 GPU 优先策略与失败语义单一一致，不做静默 CPU 降级。

    参数：
        device_spec (str): 目标设备字符串，如 `'cuda'`、`'cuda:0'`（或在单元测试中显式传入 `'cpu'`）。
        configure_cuda (bool): 当解析结果为 CUDA 设备时，是否启用 `cudnn.benchmark` 与 `TF32` 加速，默认 False。

    返回：
        torch.device: 校验通过的 PyTorch 设备对象；请求 CUDA 而不可用时抛出 `RuntimeError`。
    """
    device = torch.device(device_spec)
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            raise RuntimeError(
                f"CUDA device {device_spec!r} was requested, but no CUDA GPU is available."
            )
        if configure_cuda:
            # 启用 cuDNN 自动算法寻优与 TF32 加速，最大化训练与推理吞吐
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    return device

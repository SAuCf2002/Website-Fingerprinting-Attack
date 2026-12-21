"""无梯度评估循环：统一服务验证与测试阶段的前向推理、损失汇总与指标计算。"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader

from data_provider.dataset import DatasetMetadata
from data_provider.factory import unpack_batch
from engine.hooks import ModelHooks
from util.metrics import get_metrics


@dataclass(frozen=True)
class EvalResult:
    """单次验证或测试评估的不可变汇总结果。

    使用时机：
        由 `run_eval_loop` 返回，供 `Engine.validate()` 与 `Engine.test()` 消费，
        避免评估结果通过可变实例属性隐式传递。
    """

    logits: torch.Tensor
    labels: torch.Tensor
    loss: float
    metrics: dict[str, float]


def run_eval_loop(
    *,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hooks: ModelHooks,
    metadata: DatasetMetadata,
    use_amp: bool,
    train_loader_provider: Callable[[], DataLoader],
) -> EvalResult:
    """在指定 DataLoader 上执行只读无梯度前向评估，返回全量 logits、标签、加权损失与指标。

    使用时机：
        训练循环每轮验证（经 `run_train_loop`）以及 `Engine.validate()` / `Engine.test()` 调用。

    参数：
        model (nn.Module): 待评估模型。
        loader (DataLoader): 验证集或测试集数据加载器。
        device (torch.device): 当前计算设备（CUDA GPU 或显式指定的测试 CPU）。
        hooks (ModelHooks): 模型钩子适配器（负责可选 `prepare_eval`、评估损失与 logits 提取）。
        metadata (DatasetMetadata): 数据集元数据（用于计算单/多标签指标）。
        use_amp (bool): 是否在 CUDA 上启用自动混合精度推理。
        train_loader_provider (Callable[[], DataLoader]): 惰性提供训练集加载器的回调（仅在模型声明 `prepare_eval` 时触发）。

    返回：
        EvalResult: 包含 CPU 上汇总后的 `logits`、`labels`、样本加权平均 `loss` 与 `metrics` 字典。
    """
    hooks.prepare_eval(train_loader_provider, device)
    model.eval()
    amp_context = autocast("cuda") if (use_amp and device.type == "cuda") else nullcontext()

    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    weighted_loss_sum = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_data in loader:
            batch_x, labels, padding_mask = unpack_batch(device, batch_data)
            with amp_context:
                raw_outputs = model(batch_x, padding_mask)
                loss = hooks.compute_eval_loss(raw_outputs, labels, padding_mask)

            logits = hooks.extract_logits(raw_outputs)
            batch_size = int(labels.shape[0])
            weighted_loss_sum += float(loss.detach().item()) * batch_size
            total_samples += batch_size
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

    avg_loss = weighted_loss_sum / total_samples if total_samples > 0 else float("nan")
    cat_logits = torch.cat(all_logits, dim=0)
    cat_labels = torch.cat(all_labels, dim=0)
    metrics = get_metrics(
        cat_logits,
        cat_labels,
        avg_loss,
        num_tabs=metadata.num_tabs,
        num_classes=metadata.num_class,
    )
    return EvalResult(logits=cat_logits, labels=cat_labels, loss=avg_loss, metrics=metrics)

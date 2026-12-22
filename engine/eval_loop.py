"""无梯度评估循环：统一服务验证与测试阶段的前向推理、损失汇总与指标计算。"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader

from data_provider import DatasetMetadata, prepare_batch
from engine.hooks import ModelHooks
from util.metrics import EvalMetrics, compute_eval_metrics


@dataclass(frozen=True)
class LoopContext:
    """引擎内部训练与评估循环共享的不可变运行上下文。

    使用时机：
        由 `Engine.__init__` 一次性组装并传入 `run_train_loop` 与 `run_eval_loop`，
        收窄内部循环参数列表，避免在 `Engine` 与循环之间散弹式透传相同依赖。
    """

    model: nn.Module
    device: torch.device
    hooks: ModelHooks
    metadata: DatasetMetadata
    use_amp: bool
    train_loader_provider: Callable[[], DataLoader]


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
    metrics: EvalMetrics


def run_eval_loop(
    ctx: LoopContext,
    *,
    loader: DataLoader,
) -> EvalResult:
    """在指定 DataLoader 上执行只读无梯度前向评估，返回全量 logits、标签、加权损失与指标。

    使用时机：
        训练循环每轮验证（经 `run_train_loop`）以及 `Engine.validate()` / `Engine.test()` 调用。

    参数：
        ctx (LoopContext): 包含模型、设备、钩子、元数据、AMP 开关与惰性训练集回调的内部上下文。
        loader (DataLoader): 验证集或测试集数据加载器。

    返回：
        EvalResult: 包含 CPU 上汇总后的 `logits`、`labels`、样本加权平均 `loss` 与 `metrics` 字典。
    """
    ctx.hooks.prepare_eval(ctx.train_loader_provider, ctx.device)
    ctx.model.eval()
    amp_context = autocast("cuda") if (ctx.use_amp and ctx.device.type == "cuda") else nullcontext()

    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    weighted_loss_sum = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_data in loader:
            batch_x, labels, padding_mask = prepare_batch(ctx.device, batch_data)
            with amp_context:
                raw_outputs = ctx.model(batch_x, padding_mask)
                loss = ctx.hooks.compute_eval_loss(raw_outputs, labels, padding_mask)

            logits = ctx.hooks.extract_logits(raw_outputs)
            batch_size = int(labels.shape[0])
            weighted_loss_sum += float(loss.detach().item()) * batch_size
            total_samples += batch_size
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

    if total_samples == 0:
        raise RuntimeError("Evaluation DataLoader produced 0 batches.")

    avg_loss = weighted_loss_sum / total_samples
    cat_logits = torch.cat(all_logits, dim=0)
    cat_labels = torch.cat(all_labels, dim=0)
    metrics = compute_eval_metrics(
        cat_logits,
        cat_labels,
        avg_loss,
        num_tabs=ctx.metadata.num_tabs,
        num_classes=ctx.metadata.num_class,
    )
    return EvalResult(logits=cat_logits, labels=cat_labels, loss=avg_loss, metrics=metrics)

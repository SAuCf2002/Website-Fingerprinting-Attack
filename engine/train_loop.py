"""统一训练循环：封装学习率调度、CUDA AMP、梯度累积/裁剪、早停与最佳权重重载。"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from data_provider import prepare_batch
from engine.config import EARLY_STOP_DELTAS, EngineConfig, TrainConfig
from engine.eval_loop import EvalResult, LoopContext
from engine.optimizer import get_optimizer
from engine.prefix_supervision import sample_batch_prefixes
from engine.scheduler import EarlyStopping, LearningRateScheduler
from util.metrics import primary_metric_name
from util.workspace import RunWorkspace, TaskShape


@dataclass(frozen=True)
class TrainStats:
    """单次训练结束后的不可变统计快照（由 `Engine.train()` 显式返回）。

    使用时机：
        由 `run_train_loop` 返回并经 `Engine.train()` 显式传递给 `Engine.test()` 写入评估报告，
        避免依赖隐藏实例状态。
    """

    last_train_loss: float
    last_vali_loss: float
    total_train_time: float
    completed_epochs: int
    best_val_score: float | None
    abort_reason: str | None


def _train_one_epoch(
    ctx: LoopContext,
    *,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler | None,
    config: TrainConfig,
    epoch: int,
) -> float:
    """训练一个 epoch（在线前缀采样、AMP、梯度累积/裁剪），返回有限批损失的均值（全部非有限时为 nan）。"""
    model = ctx.model
    # scaler 非空即启用 AMP
    amp_context = autocast("cuda") if scaler is not None else nullcontext()
    train_steps = len(loader)
    accum_steps = config.gradient_accumulation_steps
    batch_losses: list[float] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for step_idx, batch_data in enumerate(loader):
        batch_x, labels, padding_mask = prepare_batch(ctx.device, batch_data)
        if config.prefix_sampling:
            # 仅在训练期显式启用在线前缀采样；验证/测试与默认单位置模型不受影响
            batch_x, padding_mask = sample_batch_prefixes(
                batch_x,
                padding_mask,
                min_prefix_len=config.min_prefix_len,
            )
        with amp_context:
            outputs = model(batch_x, padding_mask)
            loss = ctx.hooks.compute_train_loss(outputs, labels, padding_mask)

        loss_value = float(loss.detach().item())
        if not math.isfinite(loss_value):
            print(
                f"[Warning] Epoch {epoch} step {step_idx + 1}: "
                f"non-finite loss ({loss_value}), skipping."
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        batch_losses.append(loss_value)
        scaled_loss = loss / accum_steps
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        is_step_boundary = ((step_idx + 1) % accum_steps == 0) or ((step_idx + 1) == train_steps)
        if not is_step_boundary:
            continue

        if scaler is not None:
            scaler.unscale_(optimizer)
        try:
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config.grad_clip_norm,
                error_if_nonfinite=True,
            )
        except RuntimeError as exc:
            if "non-finite" not in str(exc).lower():
                raise
            print(
                f"[Warning] Epoch {epoch} step {step_idx + 1}: "
                "non-finite gradient, skipping update."
            )
            if scaler is not None:
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            continue

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return sum(batch_losses) / len(batch_losses) if batch_losses else float("nan")


def run_train_loop(
    ctx: LoopContext,
    *,
    train_loader: DataLoader,
    validate_fn: Callable[[], EvalResult],
    config: EngineConfig,
    workspace: RunWorkspace,
    resumed: bool,
) -> TrainStats:
    """执行单循环训练流程并在结束时将验证集最优权重以 `strict=True` 重载回模型。

    使用时机：
        由 `Engine.train()` 调用。

    参数：
        ctx (LoopContext): 包含模型、设备、钩子、元数据、AMP 开关的共享内部运行上下文。
        train_loader (DataLoader): 训练集数据加载器。
        validate_fn (Callable[[], EvalResult]): 每个 epoch 结束后触发验证评估的回调。
        config (EngineConfig): 包含非空 `train: TrainConfig` 与 `batch_size` 的引擎配置。
        workspace (RunWorkspace): 本次迭代的隔离产物工作区（提供最佳权重归属）。
        resumed (bool): 模型是否已载入工作区现有权重续训；是则先在验证集评分作为早停基线。

    返回：
        TrainStats: 包含最终训练/验证损失、最佳验证集指标、总耗时、实际完成轮数与提前中止原因的不可变快照。
            续训权重验证结果非有限，或本次没有任何可用权重时抛出 `RuntimeError`。
    """
    train_config = config.train
    if train_config is None:
        raise RuntimeError("run_train_loop() requires EngineConfig.train to be set.")
    model = ctx.model
    device = ctx.device
    metadata = ctx.metadata
    setting = workspace.setting

    if len(train_loader) == 0:
        raise RuntimeError(
            f"TRAIN DataLoader produced 0 batches (samples={metadata.num_samples}, "
            f"batch_size={config.batch_size}, drop_last=True)."
        )

    metric_name = primary_metric_name(metadata.num_tabs)
    best_checkpoint = workspace.open_best_checkpoint(
        resumed=resumed, task_shape=TaskShape(metadata.num_class, metadata.num_tabs)
    )
    baseline: float | None = None
    if resumed:
        # 基线只认当场评出的验证分数，不读任何历史文件，保证它对应这份权重
        resumed_result = validate_fn()
        baseline = resumed_result.metrics.primary_score
        if not (math.isfinite(resumed_result.loss) and math.isfinite(baseline)):
            raise RuntimeError(f"续训权重在验证集上的损失或分数非有限（{setting}）。")
        print(f"[EarlyStopping] Resume baseline {metric_name}={baseline:.4f}")

    early_stopping = EarlyStopping(
        patience=train_config.patience,
        delta=EARLY_STOP_DELTAS[train_config.early_stop_mode],
        metric_name=metric_name,
        best_score=baseline,
        verbose=True,
    )
    lr_scheduler = LearningRateScheduler(
        lradj=train_config.lradj,
        train_epochs=train_config.train_epochs,
        learning_rate=train_config.learning_rate,
        warmup_epoch=train_config.warmup_epoch,
        skip_warmup=train_config.skip_warmup,
    )
    optimizer = get_optimizer(
        model,
        optimizer_name=train_config.optimizer,
        learning_rate=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    scaler = GradScaler("cuda") if ctx.use_amp and device.type == "cuda" else None

    train_start = time.time()
    last_train_loss = float("nan")
    last_vali_loss = float("nan")
    epochs_run = 0
    abort_reason: str | None = None

    for epoch in range(train_config.train_epochs):
        epochs_run = epoch + 1
        lr_scheduler.step(optimizer, epochs_run)
        epoch_start = time.time()
        last_train_loss = _train_one_epoch(
            ctx,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            config=train_config,
            epoch=epochs_run,
        )
        val_result = validate_fn()
        last_vali_loss = val_result.loss
        elapsed = time.time() - epoch_start

        val_score = val_result.metrics.primary_score
        print(
            f"[Train] {setting} | Epoch {epochs_run}/{train_config.train_epochs} ({elapsed:.2f}s) | "
            f"train_loss={last_train_loss:.4f} vali_loss={last_vali_loss:.4f} {metric_name}={val_score:.4f}"
        )

        if not math.isfinite(last_vali_loss):
            abort_reason = f"第 {epochs_run} 轮验证损失非有限，提前中止训练"
            print(f"[EarlyStopping] {abort_reason}。")
            break

        # engine.scheduler.EarlyStopping 约定 val_score 越大越优，直接传入正指标值
        if early_stopping(val_score):
            best_checkpoint.save(model)
        if early_stopping.early_stop:
            print(f"[EarlyStopping] No improvement for {train_config.patience} epochs; stopping.")
            break

    # 本次没有可用权重时抛错：不测试、不写任何结果
    model.load_state_dict(best_checkpoint.load_state_dict(device), strict=True)

    return TrainStats(
        last_train_loss=last_train_loss,
        last_vali_loss=last_vali_loss,
        total_train_time=time.time() - train_start,
        completed_epochs=epochs_run,
        best_val_score=early_stopping.best_score,
        abort_reason=abort_reason,
    )

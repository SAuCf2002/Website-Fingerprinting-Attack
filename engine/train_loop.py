"""统一训练循环：封装学习率调度、CUDA AMP、梯度累积/裁剪、早停与最佳权重重载。"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
import math
import os
import time

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from data_provider import DatasetMetadata, unpack_batch
from engine.config import EngineConfig
from engine.eval_loop import EvalResult
from engine.hooks import ModelHooks
from engine.optimizer import get_optimizer
from engine.prefix_supervision import sample_batch_prefixes
from engine.scheduler import EarlyStopping, LearningRateScheduler
from util.checkpoint import load_checkpoint_state_dict
from util.metrics import primary_metric_name
from util.workspace import RunWorkspace


@dataclass(frozen=True)
class TrainStats:
    """单次训练结束后的不可变统计快照（替代散落在实例上的可变 `last_*` 字段）。

    使用时机：
        由 `run_train_loop` 返回并保存于 `Engine`，供后续 `test()` 写入评估报告。
    """

    last_train_loss: float
    last_vali_loss: float
    total_train_time: float
    completed_epochs: int


def run_train_loop(
    *,
    model: nn.Module,
    train_loader: DataLoader,
    validate_fn: Callable[[], EvalResult],
    config: EngineConfig,
    workspace: RunWorkspace,
    metadata: DatasetMetadata,
    device: torch.device,
    hooks: ModelHooks,
    pretrained_best_score: float | None = None,
) -> TrainStats:
    """执行单循环训练流程并在结束时将验证集最优权重以 `strict=True` 重载回模型。

    使用时机：
        由 `Engine.train()` 调用。

    参数：
        model (nn.Module): 已迁移至 `device` 的待训练模型。
        train_loader (DataLoader): 训练集数据加载器。
        validate_fn (Callable[[], EvalResult]): 每个 epoch 结束后触发验证评估的回调。
        config (EngineConfig): 包含非空 `train: TrainConfig`、`batch_size` 与 `use_amp` 的引擎配置。
        workspace (RunWorkspace): 本次迭代的隔离产物工作区（提供 `setting` 与 `checkpoint_path`）。
        metadata (DatasetMetadata): 训练集显式元数据。
        device (torch.device): 当前计算设备。
        hooks (ModelHooks): 模型钩子适配器。
        pretrained_best_score (float | None): 可选续训历史最佳指标（用于初始化 `EarlyStopping`）。

    返回：
        TrainStats: 包含最终训练/验证损失、总耗时与实际完成轮数的不可变快照。
    """
    train_config = config.train
    if train_config is None:
        raise RuntimeError("run_train_loop() requires EngineConfig.train to be set.")
    batch_size = config.batch_size
    use_amp = config.use_amp
    setting = workspace.setting
    ckpt_path = os.fspath(workspace.checkpoint_path)
    parent = os.path.dirname(ckpt_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    train_steps = len(train_loader)
    if train_steps == 0:
        raise RuntimeError(
            f"TRAIN DataLoader produced 0 batches (samples={metadata.num_samples}, "
            f"batch_size={batch_size}, drop_last=True)."
        )

    delta = 1e-2 if train_config.early_stop_mode == "loose" else 1e-5
    metric_name = primary_metric_name(metadata.num_tabs)
    early_stopping = EarlyStopping(
        patience=train_config.patience,
        delta=delta,
        metric_name=metric_name,
        best_score=pretrained_best_score,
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

    amp_enabled = use_amp and device.type == "cuda"
    scaler = GradScaler("cuda") if amp_enabled else None
    amp_context = autocast("cuda") if amp_enabled else nullcontext()
    accum_steps = train_config.gradient_accumulation_steps

    train_start = time.time()
    last_train_loss = float("nan")
    last_vali_loss = float("nan")
    epochs_run = 0

    for epoch in range(train_config.train_epochs):
        epochs_run = epoch + 1
        lr_scheduler.step(optimizer, epochs_run)
        model.train()
        epoch_start = time.time()
        batch_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch_data in enumerate(train_loader):
            batch_x, labels, padding_mask = unpack_batch(device, batch_data)
            if train_config.prefix_sampling:
                # 仅在训练期显式启用在线前缀采样；验证/测试与默认单位置模型不受影响
                batch_x, padding_mask = sample_batch_prefixes(
                    batch_x,
                    padding_mask,
                    min_prefix_len=train_config.min_prefix_len,
                )
            with amp_context:
                outputs = model(batch_x, padding_mask)
                loss = hooks.compute_train_loss(outputs, labels, padding_mask)

            loss_value = float(loss.detach().item())
            if not math.isfinite(loss_value):
                print(
                    f"[Warning] Epoch {epochs_run} step {step_idx + 1}: "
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
                    max_norm=train_config.grad_clip_norm,
                    error_if_nonfinite=True,
                )
            except RuntimeError as exc:
                if "non-finite" not in str(exc).lower():
                    raise
                print(
                    f"[Warning] Epoch {epochs_run} step {step_idx + 1}: "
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

        last_train_loss = sum(batch_losses) / len(batch_losses) if batch_losses else float("nan")
        val_result = validate_fn()
        last_vali_loss = val_result.loss
        elapsed = time.time() - epoch_start

        val_score = val_result.metrics.primary_score
        print(
            f"[Train] {setting} | Epoch {epochs_run}/{train_config.train_epochs} ({elapsed:.2f}s) | "
            f"train_loss={last_train_loss:.4f} vali_loss={last_vali_loss:.4f} {metric_name}={val_score:.4f}"
        )

        if not math.isfinite(last_vali_loss):
            print("[EarlyStopping] Non-finite validation loss detected; stopping training.")
            break

        # engine.scheduler.EarlyStopping 约定 val_score 越大越优，直接传入正指标值
        early_stopping(val_score, model, ckpt_path)
        if early_stopping.early_stop:
            print(f"[EarlyStopping] No improvement for {train_config.patience} epochs; stopping.")
            break

    if os.path.exists(ckpt_path):
        best_state = load_checkpoint_state_dict(ckpt_path, map_location=device)
        model.load_state_dict(best_state, strict=True)
    else:
        print(f"[Warning] Best checkpoint not found at {ckpt_path}; keeping final weights.")

    return TrainStats(
        last_train_loss=last_train_loss,
        last_vali_loss=last_vali_loss,
        total_train_time=time.time() - train_start,
        completed_epochs=epochs_run,
    )

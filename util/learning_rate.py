"""Early stopping tracker and learning-rate scheduler."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


class EarlyStopping:
    """Stop training when the monitored validation score stops improving."""

    def __init__(
        self,
        patience: int = 10,
        delta: float = 0.0,
        metric_name: str = "metric",
        best_score: float | None = None,
        verbose: bool = False,
    ) -> None:
        self.patience = patience
        self.delta = delta
        self.metric_name = metric_name
        self.best_score = best_score
        self.verbose = verbose

        self.counter = 0
        self.early_stop = False
        self.val_loss_min = np.inf if best_score is None else best_score

    def __call__(self, val_loss: float, model: torch.nn.Module, checkpoint_path: str) -> None:
        score = abs(val_loss)
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, checkpoint_path)
        elif score <= self.best_score + self.delta:
            self.counter += 1
            print(
                f"[EarlyStopping] Counter {self.counter}/{self.patience}, "
                f"current {self.metric_name}={score:.4f} <= best={self.best_score:.4f}"
            )
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, checkpoint_path)
            self.counter = 0

    def save_checkpoint(self, val_loss: float, model: torch.nn.Module, checkpoint_path: str) -> None:
        if self.verbose:
            print(
                f"[EarlyStopping] {self.metric_name} improved "
                f"{self.val_loss_min:.4f} -> {abs(val_loss):.4f}. Saving checkpoint..."
            )
        torch.save(model.state_dict(), checkpoint_path)
        self.val_loss_min = abs(val_loss)


class LearningRateScheduler:
    """Epoch-level learning-rate scheduler supporting cosine, custom piecewise, and constant modes."""

    def __init__(self, args: Any) -> None:
        self.lradj = args.lradj
        self.train_epochs = args.train_epochs
        self.learning_rate = args.learning_rate
        if getattr(args, "pretrained_model", None) and args.warmup_epoch > 0:
            print("[Optimizer] Skipping warmup when resuming from pretrained checkpoint")
            self.warmup_epoch = 0
        else:
            self.warmup_epoch = args.warmup_epoch
        self._compute_lr_schedule()

    def _compute_lr_schedule(self) -> None:
        self.lr_adjust: dict[int, float] = {}
        if self.lradj == "cosine":
            min_lr = self.learning_rate * 0.01
            for epoch in range(1, self.train_epochs + 1):
                if epoch <= self.warmup_epoch:
                    warmup_min_lr = self.learning_rate * 0.1
                    lr = warmup_min_lr + (self.learning_rate - warmup_min_lr) * epoch / self.warmup_epoch
                else:
                    decay_span = max(self.train_epochs - self.warmup_epoch, 1)
                    progress = (epoch - self.warmup_epoch - 1) / decay_span
                    lr = self.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))
                    lr = max(lr, min_lr)
                self.lr_adjust[epoch] = lr
        elif self.lradj == "custom":
            for epoch in range(1, self.train_epochs + 1):
                if epoch <= self.warmup_epoch:
                    warmup_min_lr = self.learning_rate * 0.1
                    lr = warmup_min_lr + (self.learning_rate - warmup_min_lr) * epoch / self.warmup_epoch
                elif epoch <= 30 + self.warmup_epoch:
                    lr = self.learning_rate
                elif epoch <= 60 + self.warmup_epoch:
                    lr = self.learning_rate - (self.learning_rate * 0.9) * (epoch - 30 - self.warmup_epoch) / 30
                elif epoch <= 90 + self.warmup_epoch:
                    lr = self.learning_rate * 0.1 - (self.learning_rate * 0.09) * (epoch - 60 - self.warmup_epoch) / 30
                elif epoch <= 100 + self.warmup_epoch:
                    lr = self.learning_rate * 0.01 - (self.learning_rate * 0.009) * (epoch - 90 - self.warmup_epoch) / 10
                else:
                    lr = self.learning_rate * 0.001
                self.lr_adjust[epoch] = lr
        else:
            self.lr_adjust = {epoch: self.learning_rate for epoch in range(1, self.train_epochs + 1)}

    def step(self, optimizer: torch.optim.Optimizer, epoch: int) -> None:
        if epoch not in self.lr_adjust:
            return
        base_lr = self.lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            lr_scale = param_group.get("lr_scale", 1.0)
            param_group["lr"] = base_lr * lr_scale

        if epoch <= self.warmup_epoch:
            print(f"[Optimizer] Warmup {epoch}/{self.warmup_epoch} base_lr={base_lr:.6f}")
        else:
            min_lr_val = min(group["lr"] for group in optimizer.param_groups)
            max_lr_val = max(group["lr"] for group in optimizer.param_groups)
            print(f"[Optimizer] base_lr={base_lr:.6f}, effective_lr_range={min_lr_val:.6f}..{max_lr_val:.6f}")

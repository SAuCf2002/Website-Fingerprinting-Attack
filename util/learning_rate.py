"""早停监控器（EarlyStopping）与按 Epoch 预计算的学习率调度器（LearningRateScheduler）。"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


class EarlyStopping:
    """基于验证集核心指标的早停与最佳权重保存器。

    使用时机：
        训练循环初始化时实例化，并在每个 epoch 验证结束后调用实例 `early_stopping(val_score, model, ckpt_path)`。
        当监控指标（取绝对值，越大越优，如 `F1` 或 `AP@K`）连续 `patience` 轮未超过 `best_score + delta` 时，
        将 `self.early_stop` 置为 True 通知训练循环提前终止。
    """

    def __init__(
        self,
        patience: int = 10,
        delta: float = 0.0,
        metric_name: str = "metric",
        best_score: float | None = None,
        verbose: bool = False,
    ) -> None:
        """初始化早停监控器。

        参数：
            patience (int): 允许验证指标连续无提升的最大轮数，默认 10。
            delta (float): 判定为“有效提升”的最小增量阈值，默认 0.0。
            metric_name (str): 监控指标名称（仅用于日志打印，如 `'F1'` 或 `'AP@2'`）。
            best_score (float | None): 可选的初始最佳分数（续训时传入历史最佳指标以防覆盖更优权重）。
            verbose (bool): 为 True 时在每次保存最佳权重时打印提升详情。

        返回：
            None
        """
        self.patience = patience
        self.delta = delta
        self.metric_name = metric_name
        self.best_score = best_score
        self.verbose = verbose

        self.counter = 0
        self.early_stop = False
        self.val_loss_min = np.inf if best_score is None else best_score

    def __call__(self, val_loss: float, model: torch.nn.Module, checkpoint_path: str) -> None:
        """评估当前 epoch 的验证指标，按需保存最佳权重或累加早停计数。

        使用时机：
            训练循环每个 epoch 跑完验证集后调用一次。

        参数：
            val_loss (float): 当前 epoch 的验证分数（内部取 `abs(val_loss)`，兼容历史传 `-F1` 或 `+F1` 习惯，越大越优）。
            model (torch.nn.Module): 当前模型实例（指标创新高时保存其 `state_dict()`）。
            checkpoint_path (str): 最佳权重保存的目标文件路径。

        返回：
            None: 原地更新 `self.best_score`、`self.counter`、`self.early_stop`，并在创新高时落盘权重。
        """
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
        """将当前模型权重以纯 `OrderedDict` 格式保存到磁盘。

        使用时机：
            由 `__call__` 在验证分数刷新历史最优时内部调用。

        参数：
            val_loss (float): 当前刷新纪录的验证分数。
            model (torch.nn.Module): 待保存权重的模型。
            checkpoint_path (str): 目标 `.pth` 保存路径。

        返回：
            None
        """
        if self.verbose:
            print(
                f"[EarlyStopping] {self.metric_name} improved "
                f"{self.val_loss_min:.4f} -> {abs(val_loss):.4f}. Saving checkpoint..."
            )
        torch.save(model.state_dict(), checkpoint_path)
        self.val_loss_min = abs(val_loss)


class LearningRateScheduler:
    """按 Epoch 预计算学习率表的调度器，支持 `cosine`、`custom` 分段线性衰减与 `constant` 恒定学习率。

    使用时机：
        训练开始前实例化，并在每个 epoch 开始（或结束）时调用 `scheduler.step(optimizer, epoch)`（1-indexed）。
        若参数组携带分层学习率 `lr_scale`，更新时会自动按 `base_lr * lr_scale` 缩放。
    """

    def __init__(self, args: Any) -> None:
        """初始化调度器并预计算全部 `1..train_epochs` 的基础学习率表。

        参数：
            args (Any): 参数对象，需包含以下属性：
                - `lradj` (str): 调度策略，`'cosine'`（余弦退火）、`'custom'`（分段衰减）或其他值（恒定学习率）；
                - `train_epochs` (int): 总训练轮数；
                - `learning_rate` (float): 峰值/初始基础学习率；
                - `warmup_epoch` (int): 线性预热轮数（0 表示无预热）；
                - `pretrained_model` (str | None, 可选): 若加载外部预训练权重微调，则自动跳过 warmup。

        返回：
            None
        """
        self.lradj = args.lradj
        self.train_epochs = args.train_epochs
        self.learning_rate = args.learning_rate
        # 从外部预训练权重续训/微调时跳过 warmup，避免初期极小学习率浪费轮数或扰乱已有表征
        if getattr(args, "pretrained_model", None) and args.warmup_epoch > 0:
            print("[Optimizer] Skipping warmup when resuming from pretrained checkpoint")
            self.warmup_epoch = 0
        else:
            self.warmup_epoch = args.warmup_epoch
        self._compute_lr_schedule()

    def _warmup_lr(self, epoch: int) -> float:
        """计算预热阶段第 `epoch` 轮的线性递增学习率（从 `0.1 * lr` 升至 `1.0 * lr`）。

        使用时机：
            内部辅助函数，由 `_compute_lr_schedule` 在 `epoch <= self.warmup_epoch` 时调用。

        参数：
            epoch (int): 当前 1-indexed 轮次编号。

        返回：
            float: 该预热轮次的基础学习率。
        """
        warmup_min_lr = self.learning_rate * 0.1
        return warmup_min_lr + (self.learning_rate - warmup_min_lr) * epoch / self.warmup_epoch

    def _compute_lr_schedule(self) -> None:
        """根据 `self.lradj` 策略预计算 `self.lr_adjust` 映射表（`epoch -> base_lr`）。

        使用时机：
            内部初始化函数，由 `__init__` 调用。

        参数：
            无（读取实例属性）。

        返回：
            None: 原地填充 `self.lr_adjust` 字典。
        """
        self.lr_adjust: dict[int, float] = {}
        if self.lradj == "cosine":
            # 余弦退火下限固定为初始学习率的 1%
            min_lr = self.learning_rate * 0.01
            for epoch in range(1, self.train_epochs + 1):
                if epoch <= self.warmup_epoch:
                    lr = self._warmup_lr(epoch)
                else:
                    decay_span = max(self.train_epochs - self.warmup_epoch, 1)
                    progress = (epoch - self.warmup_epoch - 1) / decay_span
                    lr = self.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))
                    lr = max(lr, min_lr)
                self.lr_adjust[epoch] = lr
        elif self.lradj == "custom":
            # 分段线性衰减：保持 30 轮 -> 30 轮降至 0.1x -> 30 轮降至 0.01x -> 10 轮降至 0.001x -> 恒定 0.001x
            for epoch in range(1, self.train_epochs + 1):
                if epoch <= self.warmup_epoch:
                    lr = self._warmup_lr(epoch)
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
        """将预计算的第 `epoch` 轮学习率写入优化器所有参数组。

        使用时机：
            训练循环中每进入一个新 epoch 时调用（传入 1-indexed 的 `epoch + 1`）。

        参数：
            optimizer (torch.optim.Optimizer): 当前训练使用的优化器实例。
            epoch (int): 1-indexed 轮次编号（超出 `1..train_epochs` 时静默忽略）。

        返回：
            None: 原地更新每个 `param_group['lr'] = base_lr * param_group.get('lr_scale', 1.0)`。
        """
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

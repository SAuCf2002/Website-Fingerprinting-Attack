"""早停监控器（EarlyStopping）与按 Epoch 预计算的学习率调度器（LearningRateScheduler）。"""
from __future__ import annotations

import math

import torch

_VALID_LRADJ = ("cosine", "constant")


class EarlyStopping:
    """基于验证集核心指标（越大越优，如 F1 / AP@K）的早停与最佳权重保存器。

    使用时机：
        训练循环初始化时实例化，并在每个 epoch 验证结束后调用 `early_stopping(val_score, model, ckpt_path)`。
        当监控指标连续 `patience` 轮未超过 `best_score + delta` 时，将 `self.early_stop` 置为 True 通知训练提前终止。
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
            patience (int): 允许验证指标连续无提升的最大轮数，必须 >= 1，默认 10。
            delta (float): 判定为“有效提升”的最小增量阈值，默认 0.0。
            metric_name (str): 监控指标名称（仅用于日志打印，如 `'F1'` 或 `'AP@2'`）。
            best_score (float | None): 可选的初始最佳分数（续训时传入历史最佳指标以防覆盖更优权重）。
            verbose (bool): 为 True 时在每次保存最佳权重时打印提升详情。

        返回：
            None
        """
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}.")
        self.patience = patience
        self.delta = delta
        self.metric_name = metric_name
        self.best_score = None if best_score is None else abs(float(best_score))
        self.verbose = verbose

        self.counter = 0
        self.early_stop = False

    def __call__(self, val_score: float, model: torch.nn.Module, checkpoint_path: str) -> None:
        """评估当前 epoch 的验证分数，按需保存最佳权重或累加早停计数。

        使用时机：
            训练循环每个 epoch 跑完验证集后调用一次。

        参数：
            val_score (float): 当前 epoch 的验证分数（越大越优，如 `F1` 或 `AP@K`；内部取 `abs` 以兼容历史负值传参）。
            model (torch.nn.Module): 当前模型实例（指标创新高时保存其 `state_dict()`）。
            checkpoint_path (str): 最佳权重保存的目标文件路径。

        返回：
            None: 原地更新 `self.best_score`、`self.counter`、`self.early_stop`，并在创新高时落盘权重。
        """
        score = abs(float(val_score))
        if self.best_score is None:
            self.save_checkpoint(score, model, checkpoint_path)
            self.best_score = score
        elif score <= self.best_score + self.delta:
            self.counter += 1
            print(
                f"[EarlyStopping] Counter {self.counter}/{self.patience}, "
                f"current {self.metric_name}={score:.4f} <= best={self.best_score:.4f}"
            )
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.save_checkpoint(score, model, checkpoint_path)
            self.best_score = score
            self.counter = 0

    def save_checkpoint(self, score: float, model: torch.nn.Module, checkpoint_path: str) -> None:
        """将当前模型权重以纯 `OrderedDict` 格式保存到磁盘。

        使用时机：
            由 `__call__` 在验证分数刷新历史最优时内部调用。

        参数：
            score (float): 当前刷新纪录的验证分数。
            model (torch.nn.Module): 待保存权重的模型。
            checkpoint_path (str): 目标 `.pth` 保存路径。

        返回：
            None
        """
        if self.verbose:
            prev = "None" if self.best_score is None else f"{self.best_score:.4f}"
            print(
                f"[EarlyStopping] {self.metric_name} improved "
                f"{prev} -> {score:.4f}. Saving checkpoint..."
            )
        torch.save(model.state_dict(), checkpoint_path)


class LearningRateScheduler:
    """按 Epoch 预计算学习率表的调度器，仅保留项目实际使用的 `cosine`（支持可选 warmup）与 `constant` 策略。

    使用时机：
        训练开始前实例化，并在每个 epoch 开始时调用 `scheduler.step(optimizer, epoch)`（1-indexed）。
        若参数组携带分层学习率 `lr_scale`，更新时会自动按 `base_lr * lr_scale` 缩放。
    """

    def __init__(
        self,
        lradj: str,
        train_epochs: int,
        learning_rate: float,
        warmup_epoch: int = 0,
        skip_warmup: bool = False,
    ) -> None:
        """初始化调度器并预计算全部 `1..train_epochs` 的基础学习率表。

        参数：
            lradj (str): 调度策略，仅允许 `'cosine'`（带可选线性预热的余弦退火）或 `'constant'`（恒定学习率）。
            train_epochs (int): 总训练轮数，必须 >= 1。
            learning_rate (float): 峰值/初始基础学习率，必须 > 0。
            warmup_epoch (int): 线性预热轮数，必须 >= 0，默认 0（仅对 `'cosine'` 生效）。
            skip_warmup (bool): 是否跳过预热（如加载外部预训练权重微调时传 True），默认 False。

        返回：
            None: 若 `lradj` 非法或数值参数不合法，抛出 `ValueError`。
        """
        if lradj not in _VALID_LRADJ:
            raise ValueError(f"Unsupported lradj {lradj!r}; expected one of {_VALID_LRADJ}.")
        if train_epochs < 1:
            raise ValueError(f"train_epochs must be >= 1, got {train_epochs}.")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
        if warmup_epoch < 0:
            raise ValueError(f"warmup_epoch must be >= 0, got {warmup_epoch}.")

        self.lradj = lradj
        self.train_epochs = train_epochs
        self.learning_rate = float(learning_rate)
        if skip_warmup and warmup_epoch > 0:
            print("[Optimizer] Skipping warmup as requested")
            self.warmup_epoch = 0
        else:
            self.warmup_epoch = warmup_epoch

        self._compute_lr_schedule()

    def _compute_lr_schedule(self) -> None:
        """根据 `self.lradj` 预计算 `self.lr_adjust` 映射表（`1..train_epochs -> base_lr`）。

        使用时机：
            内部初始化函数，由 `__init__` 调用。

        参数：
            无（读取实例属性）。

        返回：
            None: 原地填充 `self.lr_adjust` 字典。
        """
        if self.lradj == "constant":
            self.lr_adjust: dict[int, float] = {
                epoch: self.learning_rate for epoch in range(1, self.train_epochs + 1)
            }
            return

        # cosine 策略：可选前 warmup_epoch 轮从 0.1*lr 线性升至 lr，随后余弦退火至 0.01*lr 下限
        min_lr = self.learning_rate * 0.01
        warmup_min_lr = self.learning_rate * 0.1
        decay_span = max(self.train_epochs - self.warmup_epoch, 1)
        self.lr_adjust = {}
        for epoch in range(1, self.train_epochs + 1):
            if epoch <= self.warmup_epoch:
                lr = warmup_min_lr + (self.learning_rate - warmup_min_lr) * epoch / self.warmup_epoch
            else:
                progress = (epoch - self.warmup_epoch - 1) / decay_span
                lr = self.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))
                lr = max(lr, min_lr)
            self.lr_adjust[epoch] = lr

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

        if self.lradj == "cosine" and epoch <= self.warmup_epoch:
            print(f"[Optimizer] Warmup {epoch}/{self.warmup_epoch} base_lr={base_lr:.6f}")
        else:
            min_lr_val = min(group["lr"] for group in optimizer.param_groups)
            max_lr_val = max(group["lr"] for group in optimizer.param_groups)
            print(f"[Optimizer] base_lr={base_lr:.6f}, effective_lr_range={min_lr_val:.6f}..{max_lr_val:.6f}")

"""统一分类实验引擎：单一主循环驱动训练、验证、测试、Checkpoint 存取与可选模型钩子。

设计说明：
- 遵循 ADR-0002，所有网站指纹分类模型均复用本引擎的单一主循环；
- 默认路径直接接入 `util.loss.ClassificationLoss` 完成标准 2D 单标签/多标签训练与评估；
- 通过可选轻量模型钩子（`compute_train_loss`、`compute_eval_loss`、`prepare_eval`、`predict_logits`）
  无侵入承接特殊模型（如 CountMamba* 3D K50 前缀监督、Holmes 原型余弦分类、STMWF 双头 BCE 与类别切片）；
- 默认以 CUDA GPU 运行并充分利用 GPU 加速（`pin_memory`、`non_blocking`、可选 AMP）；
  若请求 CUDA 而环境中无 GPU，立即显式报错，不做静默 CPU 降级。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import inspect
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from data_provider.dataset import DatasetMetadata, FeatureDataset
from data_provider.factory import create_dataloader, unpack_batch
from model import get_model_class
from util.checkpoint import load_checkpoint_state_dict
from util.loss import ClassificationLoss
from util.metrics import get_metrics
from util.optimizer import get_optimizer
from util.paths import ProjectPaths
from util.probs import dump_probs
from util.report import RunSummary, print_result, write_result
from util.scheduler import EarlyStopping, LearningRateScheduler


@dataclass(frozen=True)
class ExperimentConfig:
    """单次分类实验的不可变运行配置（显式替代旧版 `args: Any` 透传）。

    使用时机：
        由 `run.py` 在解析命令行参数后组装，或由测试代码直接构造，传入 `ClassificationExperiment`。
    """

    model: str
    dataset_root: Path
    data_type: str = "MTAF"
    is_training: bool = True
    device: str = "cuda"
    batch_size: int = 128
    num_workers: int = 0
    shuffle_val: bool = False
    max_samples: int | float | None = None
    train_epochs: int = 150
    learning_rate: float = 2e-3
    weight_decay: float = 0.0
    optimizer: str = "Adam"
    lradj: str = "constant"
    warmup_epoch: int = 0
    skip_warmup: bool = False
    patience: int = 50
    early_stop_mode: str = "strict"
    label_smoothing: float = 0.0
    gradient_accumulation_steps: int = 1
    grad_clip_norm: float = 1.0
    use_amp: bool = False
    dump_probs_path: Path | None = None


def _resolve_device(device_spec: str) -> torch.device:
    """将设备字符串解析为 `torch.device`，请求 CUDA 且无可用 GPU 时立即报错。

    使用时机：
        内部辅助函数，由 `ClassificationExperiment.__init__` 调用。

    参数：
        device_spec (str): 目标设备描述，默认 `'cuda'`（也可指定 `'cuda:0'`，或在单元测试中显式传入 `'cpu'`）。

    返回：
        torch.device: 校验通过的 PyTorch 设备对象；请求 CUDA 而不可用时抛出 `RuntimeError`。
    """
    device = torch.device(device_spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {device_spec!r} was requested, but torch.cuda.is_available() is False."
        )
    return device


def build_model(model_name: str, metadata: DatasetMetadata) -> nn.Module:
    """按注册名称惰性加载模型类，并从 `DatasetMetadata` 绑定其声明的显式构造参数。

    使用时机：
        `ClassificationExperiment` 在读取数据集元数据后实例化网络时调用。

    参数：
        model_name (str): 注册表中的标准模型名称（如 `'DF'`）。
        metadata (DatasetMetadata): 由只读数据集显式暴露的维度与类别元数据。

    返回：
        nn.Module: 实例化并转为 `float32` 的模型对象。
    """
    model_cls = get_model_class(model_name)
    available_kwargs: dict[str, Any] = {
        "num_class": metadata.num_class,
        "seq_len": metadata.seq_len,
        "num_tabs": metadata.num_tabs,
        "num_channels": metadata.num_channels,
    }
    signature = inspect.signature(model_cls.__init__)
    accepted = {
        name: value
        for name, value in available_kwargs.items()
        if name in signature.parameters
    }
    return model_cls(**accepted).float()


class ClassificationExperiment:
    """统一网站指纹分类实验引擎（支持训练、验证、测试与可选模型钩子）。

    使用时机：
        由 `run.py` 每次随机种子迭代时实例化，或在集成测试中直接构造以驱动单次实验闭环。
        建议使用 `with ClassificationExperiment(...) as exp:` 确保数据集文件句柄及时关闭。
    """

    def __init__(
        self,
        config: ExperimentConfig,
        paths: ProjectPaths,
        *,
        model_factory: Callable[[DatasetMetadata], nn.Module] | None = None,
    ) -> None:
        """初始化设备、只读数据管道、模型实例与默认分类损失模块。

        参数：
            config (ExperimentConfig): 不可变实验超参配置。
            paths (ProjectPaths): 由 `util.paths.resolve_project_paths` 解析的项目根目录快照。
            model_factory (Callable[[DatasetMetadata], nn.Module] | None): 可选模型构造回调
                （主要用于单元测试注入自定义钩子模型；为 None 时通过模型注册表 `build_model` 构造）。

        返回：
            None
        """
        if config.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {config.gradient_accumulation_steps}."
            )
        self.config = config
        self.paths = paths
        self.device = _resolve_device(config.device)
        self._pin_memory = self.device.type == "cuda"

        self.train_data: FeatureDataset | None = None
        self.train_loader: DataLoader | None = None
        self.vali_data: FeatureDataset | None = None
        self.vali_loader: DataLoader | None = None
        self.test_data: FeatureDataset
        self.test_loader: DataLoader

        # 训练模式打开 TRAIN/VAL/TEST；纯评估模式仅打开 TEST，不再为了推断维度被迫加载 TRAIN
        if config.is_training:
            self.train_data, self.train_loader = self._open_split("TRAIN")
            self.vali_data, self.vali_loader = self._open_split("VAL", shuffle=config.shuffle_val)
        self.test_data, self.test_loader = self._open_split("TEST", shuffle=False)

        self.metadata: DatasetMetadata = (
            self.train_data.metadata if self.train_data is not None else self.test_data.metadata
        )
        model = model_factory(self.metadata) if model_factory is not None else build_model(config.model, self.metadata)
        self.model: nn.Module = model.to(self.device)
        self.criterion = ClassificationLoss(
            num_tabs=self.metadata.num_tabs,
            label_smoothing=config.label_smoothing,
        )

        self.last_train_loss: float | None = None
        self.last_vali_loss: float | None = None
        self.total_train_time: float | None = None
        self.completed_epochs: int | None = None

    def _open_split(
        self,
        flag: str,
        *,
        shuffle: bool | None = None,
    ) -> tuple[FeatureDataset, DataLoader]:
        """按当前实验配置打开指定数据划分的只读数据集与 DataLoader。

        使用时机：
            内部辅助函数，由 `__init__` 和评估前按需加载训练集原型时调用。

        参数：
            flag (str): 划分名称（`'TRAIN'`、`'VAL'`、`'TEST'`）。
            shuffle (bool | None): 可选是否打乱；为 None 时遵循工厂默认策略。

        返回：
            tuple[FeatureDataset, DataLoader]: 对应划分的数据集与加载器。
        """
        max_samples = self.config.max_samples if flag.upper() in ("VAL", "VALID") else None
        return create_dataloader(
            root_path=self.config.dataset_root,
            flag=flag,
            batch_size=self.config.batch_size,
            data_type=self.config.data_type,
            num_workers=self.config.num_workers,
            shuffle=shuffle,
            max_samples=max_samples,
            pin_memory=self._pin_memory,
        )

    def _compute_train_loss(
        self,
        outputs: Any,
        labels: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算单批训练损失：若模型实现 `compute_train_loss` 钩子则委托，否则走通用 `ClassificationLoss`。

        使用时机：
            训练循环前向传播结束后调用。

        参数：
            outputs (Any): 模型前向输出（默认 `(B, C)` logits，或特殊模型的元组/3D 张量）。
            labels (torch.Tensor): 当前批次真实标签。
            padding_mask (torch.Tensor): 当前批次有效位置布尔掩码 `(B, L)`。

        返回：
            torch.Tensor: 可反向传播的标量训练损失张量。
        """
        hook = getattr(self.model, "compute_train_loss", None)
        if callable(hook):
            return hook(outputs, labels, padding_mask=padding_mask)
        return self.criterion.train_loss(outputs, labels)

    def _compute_eval_loss(
        self,
        outputs: Any,
        labels: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算单批评估损失：若模型实现 `compute_eval_loss` 钩子则委托，否则走无平滑 `ClassificationLoss`。

        使用时机：
            验证与测试循环中每个批次前向传播后调用。

        参数：
            outputs (Any): 模型在 eval 模式下的前向输出。
            labels (torch.Tensor): 当前批次真实标签。
            padding_mask (torch.Tensor): 当前批次有效位置布尔掩码 `(B, L)`。

        返回：
            torch.Tensor: 标量评估损失张量。
        """
        hook = getattr(self.model, "compute_eval_loss", None)
        if callable(hook):
            return hook(outputs, labels, padding_mask=padding_mask)
        return self.criterion.eval_loss(outputs, labels)

    def _extract_logits(self, outputs: Any) -> torch.Tensor:
        """将模型评估输出规范化为 `(B, num_class)` logits 张量。

        使用时机：
            验证与测试循环汇总预测结果前调用，支持特殊模型通过 `predict_logits` 钩子
            完成原型余弦相似度分类或有效类别切片。

        参数：
            outputs (Any): 模型前向输出。

        返回：
            torch.Tensor: 形状 `(B, num_class)` 的类别得分张量。
        """
        hook = getattr(self.model, "predict_logits", None)
        if callable(hook):
            return hook(outputs)
        return outputs

    def _prepare_model_for_eval(self) -> None:
        """若模型实现 `prepare_eval(train_loader, device)` 钩子，则在验证/测试前调用（如 Holmes 构建原型）。

        使用时机：
            由 `_evaluate` 在进入评估循环前调用。

        参数：
            无

        返回：
            None
        """
        hook = getattr(self.model, "prepare_eval", None)
        if not callable(hook):
            return
        # 纯评估模式下仅在模型真正声明需要训练集原型时才按需打开不打乱的 TRAIN 数据
        if self.train_loader is None:
            self.train_data, self.train_loader = self._open_split("TRAIN", shuffle=False)
        hook(self.train_loader, self.device)

    def train(
        self,
        setting: str,
        *,
        checkpoint_path: str | os.PathLike[str],
        pretrained_best_score: float | None = None,
    ) -> nn.Module:
        """执行统一训练主循环（含学习率调度、梯度累积、可选 CUDA AMP、早停与最佳权重重载）。

        使用时机：
            训练模式启动后由 `run.py` 或集成测试调用。

        参数：
            setting (str): 当前实验唯一标识目录名（用于日志展示）。
            checkpoint_path (str | os.PathLike[str]): 最佳模型权重的保存路径（`.pth`）。
            pretrained_best_score (float | None): 续训场景下历史最佳指标，用于初始化 `EarlyStopping`。

        返回：
            nn.Module: 已加载验证集最优权重的模型实例。
        """
        if self.train_loader is None or self.vali_loader is None:
            raise RuntimeError("train() requires is_training=True with TRAIN and VAL dataloaders.")

        ckpt_path = os.fspath(checkpoint_path)
        parent = os.path.dirname(ckpt_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        delta = 1e-2 if self.config.early_stop_mode == "loose" else 1e-5
        metric_name = f"AP@{self.metadata.num_tabs}" if self.metadata.is_multitab else "F1"
        early_stopping = EarlyStopping(
            patience=self.config.patience,
            delta=delta,
            metric_name=metric_name,
            best_score=pretrained_best_score,
            verbose=True,
        )
        lr_scheduler = LearningRateScheduler(
            lradj=self.config.lradj,
            train_epochs=self.config.train_epochs,
            learning_rate=self.config.learning_rate,
            warmup_epoch=self.config.warmup_epoch,
            skip_warmup=self.config.skip_warmup,
        )
        optimizer = get_optimizer(
            self.model,
            optimizer_name=self.config.optimizer,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        use_amp = self.config.use_amp and self.device.type == "cuda"
        scaler = GradScaler("cuda") if use_amp else None
        accum_steps = self.config.gradient_accumulation_steps
        train_steps = len(self.train_loader)
        if train_steps == 0:
            raise RuntimeError(
                f"TRAIN DataLoader produced 0 batches (samples={self.metadata.num_samples}, "
                f"batch_size={self.config.batch_size}, drop_last=True)."
            )

        train_start = time.time()
        last_train_loss = float("nan")
        last_vali_loss = float("nan")
        epochs_run = 0

        for epoch in range(self.config.train_epochs):
            epochs_run = epoch + 1
            lr_scheduler.step(optimizer, epochs_run)
            self.model.train()
            epoch_start = time.time()
            batch_losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)

            for step_idx, batch_data in enumerate(self.train_loader):
                batch_x, labels, padding_mask = unpack_batch(self.device, batch_data)

                if use_amp:
                    with autocast("cuda"):
                        outputs = self.model(batch_x, padding_mask)
                        loss = self._compute_train_loss(outputs, labels, padding_mask)
                else:
                    outputs = self.model(batch_x, padding_mask)
                    loss = self._compute_train_loss(outputs, labels, padding_mask)

                loss_value = float(loss.detach().item())
                if not math.isfinite(loss_value):
                    print(f"[Warning] Epoch {epochs_run} step {step_idx + 1}: non-finite loss ({loss_value}), skipping.")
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
                        self.model.parameters(),
                        max_norm=self.config.grad_clip_norm,
                        error_if_nonfinite=True,
                    )
                except RuntimeError as exc:
                    if "non-finite" not in str(exc).lower():
                        raise
                    print(f"[Warning] Epoch {epochs_run} step {step_idx + 1}: non-finite gradient, skipping update.")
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
            val_metrics = self.validate()
            last_vali_loss = val_metrics["total_loss"]
            elapsed = time.time() - epoch_start

            val_score = val_metrics["ap@num_tabs"] if self.metadata.is_multitab else val_metrics["f1"]
            print(
                f"[Train] {setting} | Epoch {epochs_run}/{self.config.train_epochs} ({elapsed:.2f}s) | "
                f"train_loss={last_train_loss:.4f} vali_loss={last_vali_loss:.4f} {metric_name}={val_score:.4f}"
            )

            if not math.isfinite(last_vali_loss):
                print("[EarlyStopping] Non-finite validation loss detected; stopping training.")
                break

            # util.scheduler.EarlyStopping 约定 val_score 越大越优，直接传入正指标值
            early_stopping(val_score, self.model, ckpt_path)
            if early_stopping.early_stop:
                print(f"[EarlyStopping] No improvement for {self.config.patience} epochs; stopping.")
                break

        self.total_train_time = time.time() - train_start
        self.last_train_loss = last_train_loss
        self.last_vali_loss = last_vali_loss
        self.completed_epochs = epochs_run

        if os.path.exists(ckpt_path):
            best_state = load_checkpoint_state_dict(ckpt_path, map_location=self.device)
            self.model.load_state_dict(best_state, strict=True)
        else:
            print(f"[Warning] Best checkpoint not found at {ckpt_path}; keeping final weights.")
        return self.model

    def _evaluate(self, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor, float]:
        """在给定 DataLoader 上执行只读无梯度前向评估，汇总全量 logits、标签与样本加权平均损失。

        使用时机：
            内部共享评估辅助函数，由 `validate()` 与 `test()` 调用，避免验证/测试循环逻辑重复。

        参数：
            loader (DataLoader): 待评估的数据加载器（验证集或测试集）。

        返回：
            tuple[torch.Tensor, torch.Tensor, float]: `(all_logits[CPU], all_labels[CPU], avg_loss)`。
        """
        self._prepare_model_for_eval()
        self.model.eval()
        use_amp = self.config.use_amp and self.device.type == "cuda"

        all_logits: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        weighted_loss_sum = 0.0
        total_samples = 0

        with torch.no_grad():
            for batch_data in loader:
                batch_x, labels, padding_mask = unpack_batch(self.device, batch_data)
                if use_amp:
                    with autocast("cuda"):
                        raw_outputs = self.model(batch_x, padding_mask)
                        loss = self._compute_eval_loss(raw_outputs, labels, padding_mask)
                else:
                    raw_outputs = self.model(batch_x, padding_mask)
                    loss = self._compute_eval_loss(raw_outputs, labels, padding_mask)

                logits = self._extract_logits(raw_outputs)
                batch_size = int(labels.shape[0])
                weighted_loss_sum += float(loss.detach().item()) * batch_size
                total_samples += batch_size
                all_logits.append(logits.detach().cpu())
                all_labels.append(labels.detach().cpu())

        avg_loss = weighted_loss_sum / total_samples if total_samples > 0 else float("nan")
        return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0), avg_loss

    def validate(self) -> dict[str, float]:
        """在验证集上评估当前模型并返回统一指标字典。

        使用时机：
            训练循环每个 epoch 结束后调用，或外部单独评估验证集时调用。

        参数：
            无

        返回：
            dict[str, float]: 由 `util.metrics.get_metrics` 返回的评估指标字典。
        """
        if self.vali_loader is None:
            raise RuntimeError("validate() requires a VAL dataloader (is_training=True).")
        logits, labels, vali_loss = self._evaluate(self.vali_loader)
        return get_metrics(
            logits,
            labels,
            vali_loss,
            num_tabs=self.metadata.num_tabs,
            num_classes=self.metadata.num_class,
        )

    def test(
        self,
        setting: str,
        *,
        checkpoint_path: str | os.PathLike[str] | None = None,
    ) -> dict[str, float]:
        """在测试集上评估模型、可选导出概率分布，并打印与持久化标准评估报告。

        使用时机：
            训练完成后或纯评估模式加载预训练权重后由 `run.py` 调用。

        参数：
            setting (str): 当前实验目录名，用于定位 `test_results.txt` 与 `result_classification.txt`。
            checkpoint_path (str | os.PathLike[str] | None): 可选权重文件路径，仅用于报告中记录文件体积。

        返回：
            dict[str, float]: 测试集评估指标字典。
        """
        logits, labels, test_loss = self._evaluate(self.test_loader)

        if self.config.dump_probs_path is not None:
            dump_probs(logits, labels, self.metadata.num_tabs, self.config.dump_probs_path)

        metrics = get_metrics(
            logits,
            labels,
            test_loss,
            num_tabs=self.metadata.num_tabs,
            num_classes=self.metadata.num_class,
        )
        num_params = sum(param.numel() for param in self.model.parameters())
        summary = RunSummary(
            setting=setting,
            num_tabs=self.metadata.num_tabs,
            metrics=metrics,
            num_params=num_params,
            train_loss=self.last_train_loss,
            vali_loss=self.last_vali_loss,
            total_train_time=self.total_train_time,
            train_epochs=self.completed_epochs,
            checkpoint_file=checkpoint_path,
        )
        print_result(summary)

        report_path = self.paths.checkpoint_root / setting / "test_results.txt"
        summary_path = self.paths.output_root / setting / "result_classification.txt"
        write_result(summary, report_path, summary_path)
        return metrics

    def close(self) -> None:
        """安全关闭所有已打开的数据集底层文件句柄。

        使用时机：
            实验结束或异常退出清理阶段调用。

        参数：
            无

        返回：
            None
        """
        for dataset in (self.train_data, self.vali_data, self.test_data):
            if dataset is not None:
                dataset.close()

    def __enter__(self) -> ClassificationExperiment:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

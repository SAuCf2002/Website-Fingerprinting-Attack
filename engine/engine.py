"""统一网站指纹分类引擎：收口数据管道生命周期、Checkpoint 加载与训练/评估编排。"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn

from data_provider import (
    FULL_LENGTH,
    RANDOM_PREFIX,
    DatasetMetadata,
    FeatureDataBundle,
    TimeSelection,
)
from engine.config import EngineConfig, build_model
from engine.eval_loop import EvalResult, LoopContext, run_eval_loop
from engine.hooks import ModelHooks
from engine.train_loop import TrainStats, run_train_loop
from util.metrics import EvalMetrics, dump_probs
from util.runtime import resolve_device
from util.workspace import RunSummary, RunWorkspace, TaskShape


class Engine:
    """统一网站指纹训练与评估引擎（`engine/` 对外核心深模块）。

    使用时机：
        生产入口 `run.py` 通过 `with Engine(config) as engine: engine.run(workspace, ...)`
        一站式完成权重解析、加载、可选训练与测试报告输出；单元测试或专用脚本也可直接调用
        `train()`、`validate()` 与 `test()`。
    """

    def __init__(
        self,
        config: EngineConfig,
        *,
        model_factory: Callable[[DatasetMetadata], nn.Module] | None = None,
        task_shape: TaskShape | None = None,
    ) -> None:
        """初始化设备、只读数据管道、模型实例与可选钩子适配器。

        参数：
            config (EngineConfig): 不可变引擎配置。
            model_factory (Callable[[DatasetMetadata], nn.Module] | None): 可选模型构造回调
                （主要用于单元测试注入自定义钩子模型；为 None 时通过模型注册表 `build_model` 构造）。
            task_shape (TaskShape | None): 纯评估时传入训练记录的任务规模，覆盖从数据推断的值。

        返回：
            None
        """
        self.config = config
        self.device = resolve_device(config.device, configure_cuda=True)
        train_cfg = config.train
        self._data = FeatureDataBundle(
            root_path=config.dataset_root,
            data_type=config.data_type,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            pin_memory=self.device.type == "cuda",
            include_train=train_cfg is not None,
            shuffle_val=False if train_cfg is None else train_cfg.shuffle_val,
            val_max_samples=None if train_cfg is None else train_cfg.max_samples,
            train_time_selection=(
                RANDOM_PREFIX if train_cfg is not None and train_cfg.train_time_prefix else FULL_LENGTH
            ),
            test_time_selection=TimeSelection(config.test_time_percent),
            time_index_dir=config.time_index_dir,
            prewarm_cache=config.prewarm_cache,
        )
        self.metadata: DatasetMetadata = self._data.metadata
        if task_shape is not None:
            if self.metadata.num_class > task_shape.num_class:
                self._data.close()
                raise ValueError(
                    f"评估数据有 {self.metadata.num_class} 个类别，超过权重训练记录的 "
                    f"{task_shape.num_class} 个类别，请检查数据集与权重是否匹配。"
                )
            self.metadata = replace(
                self.metadata, num_class=task_shape.num_class, num_tabs=task_shape.num_tabs
            )
        try:
            model = (
                model_factory(self.metadata)
                if model_factory is not None
                else build_model(
                    config.model,
                    self.metadata,
                    model_kwargs=config.model_kwargs,
                )
            )
            self.model: nn.Module = model.to(self.device)
            self._hooks = ModelHooks(
                self.model,
                num_tabs=self.metadata.num_tabs,
                label_smoothing=0.0 if train_cfg is None else train_cfg.label_smoothing,
            )
            self._loop_ctx = LoopContext(
                model=self.model,
                device=self.device,
                hooks=self._hooks,
                metadata=self.metadata,
                use_amp=config.use_amp,
                train_loader_provider=self._data.get_eval_train_loader,
            )
        except Exception:
            # 模型构造或设备迁移失败时立即释放已打开的只读 HDF5 句柄
            self._data.close()
            raise

    def run(
        self,
        workspace: RunWorkspace,
        *,
        pretrained_model: str | os.PathLike[str] | None = None,
        use_pretrained: bool = False,
    ) -> EvalMetrics:
        """一站式执行完整实验流程：解析与加载权重、按需训练、测试评估与显存清理。

        使用时机：
            生产 CLI 入口 `run.py` 的唯一调用接缝，通过 `RunWorkspace` 隔离所有产物目录读写。

        参数：
            workspace (RunWorkspace): 本次迭代的隔离产物工作区。
            pretrained_model (str | os.PathLike[str] | None): 可选外部预训练权重路径。
            use_pretrained (bool): 训练模式下是否尝试从当前工作区续训。

        返回：
            EvalMetrics: 最终测试集强类型评估指标值对象（兼容只读字典访问）。
        """
        resolution = workspace.prepare_checkpoint(
            is_training=self.config.is_training,
            pretrained_model=pretrained_model,
            use_pretrained=use_pretrained,
            map_location=self.device,
        )
        if resolution.state_dict is not None:
            self.model.load_state_dict(resolution.state_dict, strict=True)

        train_stats: TrainStats | None = None
        reported_checkpoint: Path | None
        if self.config.is_training:
            print("========== Start Training ==========")
            train_stats = self.train(
                workspace,
                resumed=resolution.resumed,
            )
            reported_checkpoint = resolution.save_path
        else:
            # 纯评估模式按实际加载的权重文件统计体积（例如外部 pretrained_model）
            reported_checkpoint = resolution.loaded_path

        print("========== Start Testing ==========")
        metrics = self.test(
            workspace,
            checkpoint_file=reported_checkpoint,
            train_stats=train_stats,
        )

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return metrics

    def train(
        self,
        workspace: RunWorkspace,
        *,
        resumed: bool,
    ) -> TrainStats:
        """执行训练主循环并返回不可变 `TrainStats`，结束时重载验证集最优权重。

        使用时机：
            由 `run()` 在训练模式下调用，或由细粒度测试直接调用。

        参数：
            workspace (RunWorkspace): 本次迭代的隔离产物工作区（提供最佳权重归属）。
            resumed (bool): 模型是否已载入工作区现有权重续训。

        返回：
            TrainStats: 包含最终训练/验证损失、总耗时、实际完成轮数与提前中止原因的不可变快照。
        """
        train_loader = self._data.train_loader
        val_loader = self._data.val_loader
        if not self.config.is_training or train_loader is None or val_loader is None:
            raise RuntimeError("train() requires EngineConfig.train with TRAIN and VAL dataloaders.")

        return run_train_loop(
            self._loop_ctx,
            train_loader=train_loader,
            validate_fn=self._evaluate_val,
            config=self.config,
            workspace=workspace,
            resumed=resumed,
        )

    def _evaluate_val(self) -> EvalResult:
        """在验证集上无梯度评估并返回完整 `EvalResult`，供训练循环与 `validate()` 共用。"""
        val_loader = self._data.val_loader
        if val_loader is None:
            raise RuntimeError("validate() requires a VAL dataloader (is_training=True).")
        return run_eval_loop(self._loop_ctx, loader=val_loader)

    def validate(self) -> EvalMetrics:
        """在验证集上评估当前模型并返回不可变 `EvalMetrics`。

        使用时机：
            外部脚本或测试需要单独评估验证集指标时调用。

        参数：
            无

        返回：
            EvalMetrics: 由 `util.metrics.compute_eval_metrics` 返回的强类型评估指标对象。
        """
        return self._evaluate_val().metrics

    def test(
        self,
        workspace: RunWorkspace,
        *,
        checkpoint_file: str | os.PathLike[str] | None = None,
        train_stats: TrainStats | None = None,
    ) -> EvalMetrics:
        """在测试集上评估模型、可选导出概率分布，并委托工作区持久化结果。

        训练配置写训练报告与状态文件；纯评估配置只写 Evaluation Record，不改动训练结果。

        使用时机：
            由 `run()` 或细粒度测试调用。

        参数：
            workspace (RunWorkspace): 本次迭代的隔离产物工作区。
            checkpoint_file (str | os.PathLike[str] | None): 可选实际评估权重路径，仅用于记录文件体积。
            train_stats (TrainStats | None): 可选由 `train()` 返回的训练统计快照，用于写入报告。

        返回：
            EvalMetrics: 测试集强类型评估指标对象。
        """
        eval_result = run_eval_loop(self._loop_ctx, loader=self._data.test_loader)

        if self.config.dump_probs_path is not None:
            dump_probs(
                eval_result.logits,
                eval_result.labels,
                self.metadata.num_tabs,
                self.config.dump_probs_path,
            )

        num_params = sum(param.numel() for param in self.model.parameters())
        summary = RunSummary(
            setting=workspace.setting,
            metrics=eval_result.metrics,
            num_params=num_params,
            train_loss=None if train_stats is None else train_stats.last_train_loss,
            vali_loss=None if train_stats is None else train_stats.last_vali_loss,
            best_val_score=None if train_stats is None else train_stats.best_val_score,
            total_train_time=None if train_stats is None else train_stats.total_train_time,
            train_epochs=None if train_stats is None else train_stats.completed_epochs,
            checkpoint_file=checkpoint_file,
            abort_reason=None if train_stats is None else train_stats.abort_reason,
        )
        if self.config.is_training:
            workspace.record_result(summary)
        else:
            workspace.record_evaluation(summary, time_percent=self.config.test_time_percent)
        return eval_result.metrics

    def close(self) -> None:
        """安全关闭所有已打开的数据集底层 HDF5 文件句柄。

        使用时机：
            实验结束或异常退出清理阶段调用。

        参数：
            无

        返回：
            None
        """
        self._data.close()

    def __enter__(self) -> Engine:
        """进入上下文管理器并返回当前引擎实例。"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出上下文管理器时自动关闭所有已打开的数据集句柄。"""
        self.close()

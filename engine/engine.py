"""统一网站指纹分类引擎：收口数据管道生命周期、Checkpoint 加载与训练/评估编排。"""
from __future__ import annotations

from collections.abc import Callable
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_provider.dataset import DatasetMetadata, FeatureDataset, normalize_split_flag
from data_provider.factory import create_dataloader
from engine.config import EngineConfig, build_model, resolve_device
from engine.eval_loop import EvalResult, run_eval_loop
from engine.hooks import ModelHooks
from engine.train_loop import TrainStats, run_train_loop
from util.checkpoint import resolve_checkpoint
from util.paths import ProjectPaths
from util.probs import dump_probs
from util.report import RunSummary, print_result, write_result


class Engine:
    """统一网站指纹训练与评估引擎（`engine/` 对外核心深模块）。

    使用时机：
        生产入口 `run.py` 通过 `with Engine(config, paths) as engine: engine.run(...)`
        一站式完成权重解析、加载、可选训练与测试报告输出；单元测试或专用脚本也可直接调用
        `train()`、`validate()` 与 `test()`。
    """

    def __init__(
        self,
        config: EngineConfig,
        paths: ProjectPaths,
        *,
        model_factory: Callable[[DatasetMetadata], nn.Module] | None = None,
    ) -> None:
        """初始化设备、只读数据管道、模型实例与可选钩子适配器。

        参数：
            config (EngineConfig): 不可变引擎配置。
            paths (ProjectPaths): 由 `util.paths.resolve_project_paths` 解析的项目三大根目录。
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
        self.device = resolve_device(config.device)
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
        model = (
            model_factory(self.metadata)
            if model_factory is not None
            else build_model(config.model, self.metadata)
        )
        self.model: nn.Module = model.to(self.device)
        self._hooks = ModelHooks(
            self.model,
            num_tabs=self.metadata.num_tabs,
            label_smoothing=config.label_smoothing,
        )
        self._train_stats: TrainStats | None = None

    def _open_split(
        self,
        flag: str,
        *,
        shuffle: bool | None = None,
    ) -> tuple[FeatureDataset, DataLoader]:
        """按当前引擎配置打开指定数据划分的只读数据集与 DataLoader。

        使用时机：
            内部辅助函数，由 `__init__` 与 `_get_or_open_train_loader` 调用。

        参数：
            flag (str): 数据划分名称（`'TRAIN'`、`'VAL'`、`'TEST'`）。
            shuffle (bool | None): 是否打乱；为 None 时遵循工厂默认策略。

        返回：
            tuple[FeatureDataset, DataLoader]: 对应划分的数据集与加载器。
        """
        max_samples = self.config.max_samples if normalize_split_flag(flag) == "VALID" else None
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

    def _get_or_open_train_loader(self) -> DataLoader:
        """按需返回训练集 DataLoader（纯评估模式下仅在模型声明 `prepare_eval` 时延迟打开）。

        使用时机：
            作为 `train_loader_provider` 回调传给 `run_eval_loop`。

        参数：
            无

        返回：
            DataLoader: 可用于构建类别原型（如 Holmes）的训练集加载器。
        """
        if self.train_loader is None:
            self.train_data, self.train_loader = self._open_split("TRAIN", shuffle=False)
        return self.train_loader

    def run(
        self,
        setting: str,
        *,
        pretrained_model: str | os.PathLike[str] | None = None,
        use_pretrained: bool = False,
    ) -> dict[str, float]:
        """一站式执行完整实验流程：解析与加载权重、按需训练、测试评估与显存清理。

        使用时机：
            生产 CLI 入口 `run.py` 的唯一调用接缝，将 checkpoint 加载完全收口在 `engine/` 内部。

        参数：
            setting (str): 由 `util.setting.get_setting` 生成的实验唯一目录名。
            pretrained_model (str | os.PathLike[str] | None): 可选外部预训练权重路径。
            use_pretrained (bool): 训练模式下是否尝试从当前 `setting` 目录续训。

        返回：
            dict[str, float]: 最终测试集评估指标字典。
        """
        state_dict, pretrained_best_score, checkpoint_path = resolve_checkpoint(
            self.paths.checkpoint_root,
            setting,
            is_training=self.config.is_training,
            pretrained_model=pretrained_model,
            use_pretrained=use_pretrained,
            num_tabs=self.metadata.num_tabs,
            map_location=self.device,
        )
        if state_dict is not None:
            self.model.load_state_dict(state_dict, strict=True)

        if self.config.is_training:
            print("========== Start Training ==========")
            self.train(
                setting,
                checkpoint_path=checkpoint_path,
                pretrained_best_score=pretrained_best_score,
            )

        print("========== Start Testing ==========")
        metrics = self.test(setting, checkpoint_path=checkpoint_path)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return metrics

    def train(
        self,
        setting: str,
        *,
        checkpoint_path: str | os.PathLike[str],
        pretrained_best_score: float | None = None,
    ) -> nn.Module:
        """执行训练主循环并记录不可变 `TrainStats`，结束时重载验证集最优权重。

        使用时机：
            由 `run()` 在训练模式下调用，或由细粒度测试直接调用。

        参数：
            setting (str): 当前实验目录名。
            checkpoint_path (str | os.PathLike[str]): 最佳权重保存路径（`.pth`）。
            pretrained_best_score (float | None): 可选续训历史最佳指标。

        返回：
            nn.Module: 已加载验证集最优权重的模型实例。
        """
        if self.train_loader is None or self.vali_loader is None:
            raise RuntimeError("train() requires is_training=True with TRAIN and VAL dataloaders.")

        self._train_stats = run_train_loop(
            model=self.model,
            train_loader=self.train_loader,
            validate_fn=self._evaluate_val,
            config=self.config,
            metadata=self.metadata,
            device=self.device,
            hooks=self._hooks,
            setting=setting,
            checkpoint_path=checkpoint_path,
            pretrained_best_score=pretrained_best_score,
        )
        return self.model

    def _evaluate_val(self) -> EvalResult:
        """在验证集上执行无梯度评估并返回完整 `EvalResult`。

        使用时机：
            内部回调，供 `run_train_loop` 与 `validate()` 共用。

        参数：
            无

        返回：
            EvalResult: 验证集评估结果快照。
        """
        if self.vali_loader is None:
            raise RuntimeError("validate() requires a VAL dataloader (is_training=True).")
        return run_eval_loop(
            model=self.model,
            loader=self.vali_loader,
            device=self.device,
            hooks=self._hooks,
            metadata=self.metadata,
            use_amp=self.config.use_amp,
            train_loader_provider=self._get_or_open_train_loader,
        )

    def validate(self) -> dict[str, float]:
        """在验证集上评估当前模型并返回统一指标字典。

        使用时机：
            外部脚本或测试需要单独评估验证集指标时调用。

        参数：
            无

        返回：
            dict[str, float]: 由 `util.metrics.get_metrics` 返回的评估指标字典。
        """
        return self._evaluate_val().metrics

    def test(
        self,
        setting: str,
        *,
        checkpoint_path: str | os.PathLike[str] | None = None,
    ) -> dict[str, float]:
        """在测试集上评估模型、可选导出概率分布，并打印与持久化标准评估报告。

        使用时机：
            由 `run()` 或细粒度测试调用。

        参数：
            setting (str): 当前实验目录名，用于定位报告输出路径。
            checkpoint_path (str | os.PathLike[str] | None): 可选权重路径，仅用于记录文件体积。

        返回：
            dict[str, float]: 测试集评估指标字典。
        """
        eval_result = run_eval_loop(
            model=self.model,
            loader=self.test_loader,
            device=self.device,
            hooks=self._hooks,
            metadata=self.metadata,
            use_amp=self.config.use_amp,
            train_loader_provider=self._get_or_open_train_loader,
        )

        if self.config.dump_probs_path is not None:
            dump_probs(
                eval_result.logits,
                eval_result.labels,
                self.metadata.num_tabs,
                self.config.dump_probs_path,
            )

        num_params = sum(param.numel() for param in self.model.parameters())
        stats = self._train_stats
        summary = RunSummary(
            setting=setting,
            num_tabs=self.metadata.num_tabs,
            metrics=eval_result.metrics,
            num_params=num_params,
            train_loss=None if stats is None else stats.last_train_loss,
            vali_loss=None if stats is None else stats.last_vali_loss,
            total_train_time=None if stats is None else stats.total_train_time,
            train_epochs=None if stats is None else stats.completed_epochs,
            checkpoint_file=checkpoint_path,
        )
        print_result(summary)

        report_path = self.paths.checkpoint_root / setting / "test_results.txt"
        summary_path = self.paths.output_root / setting / "result_classification.txt"
        write_result(summary, report_path, summary_path)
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
        for dataset in (self.train_data, self.vali_data, self.test_data):
            if dataset is not None:
                dataset.close()

    def __enter__(self) -> Engine:
        """进入上下文管理器并返回当前引擎实例。"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出上下文管理器时自动关闭所有已打开的数据集句柄。"""
        self.close()

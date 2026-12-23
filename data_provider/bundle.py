"""多划分只读 Model Feature Dataset 生命周期管理与批次设备迁移。

本模块将原分散在 `Engine` 与工厂函数中的划分打开、验证集截断路由、纯评估模式懒加载训练集、
HDF5 文件句柄统一释放以及数据集类型注册表收口为单一深模块 `FeatureDataBundle`。
"""
from __future__ import annotations

import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol, cast

import torch
from torch.utils.data import DataLoader, Dataset

from data_provider.dataset import (
    DatasetMetadata,
    FeatureDataset,
    HolmesTAFDataset,
    normalize_split_flag,
)


class FeatureDatasetProtocol(Protocol):
    """只读特征数据集协议：约束 `DATASET_REGISTRY` 中所有适配器的最小接缝。

    使用时机：
        为 `DATASET_REGISTRY` 与 `FeatureDataBundle` 提供静态类型约束，
        确保后续新增适配器（如 `HolmesTAF`）满足统一构造、元数据读取与句柄释放契约。
    """

    def __init__(
        self,
        root_path: str | os.PathLike[str],
        flag: str = "TRAIN",
        max_samples: int | float | None = None,
        *,
        time_percent: float | None = None,
        time_index_dir: str | os.PathLike[str] | None = None,
        random_time_prefix: bool = False,
    ) -> None: ...

    @property
    def source_files(self) -> tuple[Path, ...]: ...

    @property
    def metadata(self) -> DatasetMetadata: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def close(self) -> None: ...


# 按张量布局注册的只读数据集表（单一事实来源，供 CLI `--data` 与 `FeatureDataBundle` 共享，模型无关）
DATASET_REGISTRY: dict[str, type[FeatureDatasetProtocol]] = {
    "MTAF": FeatureDataset,
    "HolmesTAF": HolmesTAFDataset,
}


def prepare_batch(
    device: torch.device,
    batch_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 DataLoader 产出的批次张量异步迁移至目标计算设备。

    使用时机：
        训练、验证、测试循环每次迭代取出一批数据时调用；配合 `pin_memory=True`
        时通过 `non_blocking=True` 隐藏 CPU→GPU 传输延迟。

    参数：
        device (torch.device): 目标运行设备（通常为 CUDA GPU）。
        batch_data (tuple[torch.Tensor, torch.Tensor, torch.Tensor]): `(batch_x, labels, padding_mask)`。

    返回：
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 位于 `device` 上的
            `(batch_x[float32], labels, padding_mask[bool])`。
    """
    batch_x, labels, padding_mask = batch_data
    non_blocking = device.type == "cuda"
    return (
        batch_x.to(device=device, dtype=torch.float32, non_blocking=non_blocking),
        labels.to(device=device, non_blocking=non_blocking),
        padding_mask.to(device=device, dtype=torch.bool, non_blocking=non_blocking),
    )


def _prewarm_files(paths: Iterable[Path]) -> None:
    """按顺序只读通读各文件一遍使其进入页缓存，并打印文件数、字节数与耗时。"""
    buffer = bytearray(16 * 1024 * 1024)
    files = list(dict.fromkeys(paths))
    total = 0
    start = time.perf_counter()
    for path in files:
        with open(path, "rb", buffering=0) as handle:
            while read := handle.readinto(buffer):
                total += read
    print(f"[Prewarm] {len(files)} files, {total} bytes in {time.perf_counter() - start:.1f}s")


class FeatureDataBundle:
    """多划分只读 Model Feature Dataset 运行时句柄（`data_provider/` 对外核心深模块）。

    使用时机：
        由 `Engine` 或评估脚本通过 `with FeatureDataBundle(...) as data:` 一次性打开所需数据划分：
        - 训练模式（`include_train=True`）：打开 `TRAIN`（`shuffle=True, drop_last=True`）、
          `VALID`（按需应用 `val_max_samples` 与 `shuffle_val`）与 `TEST`；
        - 纯评估模式（`include_train=False`）：仅打开 `TEST`，若模型在评估前调用 `prepare_eval`
          则通过 `get_eval_train_loader()` 按 `shuffle=False, drop_last=False` 懒打开 `TRAIN`。
        退出上下文或初始化中途失败时自动关闭全部底层 HDF5 文件句柄。
    """

    def __init__(
        self,
        *,
        root_path: str | os.PathLike[str],
        data_type: str,
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
        include_train: bool,
        shuffle_val: bool = False,
        val_max_samples: int | float | None = None,
        test_time_percent: float | None = None,
        time_index_dir: str | os.PathLike[str] | None = None,
        train_time_prefix: bool = False,
        prewarm_cache: bool = False,
    ) -> None:
        """初始化只读数据划分并聚合显式 `DatasetMetadata`。

        参数：
            root_path (str | os.PathLike[str]): Model Feature Dataset 所在目录路径。
            data_type (str): 数据集注册名（须存在于 `DATASET_REGISTRY`）。
            batch_size (int): DataLoader 批大小，必须 >= 1。
            num_workers (int): DataLoader 子进程数。
            pin_memory (bool): 是否启用页锁定内存以加速主机到 GPU 传输。
            include_train (bool): 是否打开训练与验证划分；False 表示纯评估模式。
            shuffle_val (bool): 验证集是否打乱样本，默认 False。
            val_max_samples (int | float | None): 仅作用于验证集的可选只读样本数上限。
            test_time_percent (float | None): 仅作用于测试集的时间百分比截断（ADR-0005）；
                `None` 或 100 表示全长。TRAIN 与 VALID 不受影响。
            time_index_dir (str | os.PathLike[str] | None): 独立逐包索引目录；`None` 表示内嵌。
            train_time_prefix (bool): 仅作用于训练批次的随机时间前缀（ADR-0005）；VALID、TEST 与
                评估准备用的 TRAIN 不受影响。
            prewarm_cache (bool): 打开划分后是否顺序只读通读本次用到的文件以预热页缓存。

        返回：
            None: 参数非法抛出 `ValueError`；缺少 `.h5` 文件抛出 `FileNotFoundError` 并释放已打开句柄。
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        dataset_cls = DATASET_REGISTRY.get(data_type)
        if dataset_cls is None:
            raise ValueError(
                f"Unsupported data_type {data_type!r}; available: {sorted(DATASET_REGISTRY)}."
            )

        self._root_path = root_path
        self._dataset_cls = dataset_cls
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._pin_memory = pin_memory
        self._train_time_prefix = train_time_prefix

        self._train_dataset: FeatureDatasetProtocol | None = None
        self._train_loader: DataLoader | None = None
        self._eval_train_dataset: FeatureDatasetProtocol | None = None
        self._eval_train_loader: DataLoader | None = None
        self._val_dataset: FeatureDatasetProtocol | None = None
        self._val_loader: DataLoader | None = None
        self._test_dataset: FeatureDatasetProtocol | None = None
        self._test_loader: DataLoader

        try:
            if include_train:
                self._train_dataset, self._train_loader = self._open_split(
                    "TRAIN",
                    shuffle=True,
                    drop_last=True,
                    random_time_prefix=train_time_prefix,
                    time_index_dir=time_index_dir,
                )
                self._val_dataset, self._val_loader = self._open_split(
                    "VALID",
                    shuffle=shuffle_val,
                    drop_last=False,
                    max_samples=val_max_samples,
                )
            self._test_dataset, self._test_loader = self._open_split(
                "TEST",
                shuffle=False,
                drop_last=False,
                time_percent=test_time_percent,
                time_index_dir=time_index_dir,
            )
            if prewarm_cache:
                opened = (self._train_dataset, self._val_dataset, self._test_dataset)
                _prewarm_files(path for ds in opened if ds is not None for path in ds.source_files)
        except Exception:
            # 任一划分打开失败时立即回收此前已打开的 HDF5 句柄，避免句柄泄漏
            self.close()
            raise

        self._metadata: DatasetMetadata = (
            self._train_dataset.metadata
            if self._train_dataset is not None
            else self._test_dataset.metadata
        )

    def _open_split(
        self,
        flag: str,
        *,
        shuffle: bool,
        drop_last: bool,
        max_samples: int | float | None = None,
        time_percent: float | None = None,
        time_index_dir: str | os.PathLike[str] | None = None,
        random_time_prefix: bool = False,
    ) -> tuple[FeatureDatasetProtocol, DataLoader]:
        """按显式策略打开单个只读划分并构造对应 PyTorch DataLoader。

        使用时机：
            内部辅助函数，由 `__init__` 与 `get_eval_train_loader` 调用。

        参数：
            flag (str): 数据划分名称（`'TRAIN'`、`'VAL'`/`'VALID'`、`'TEST'`）。
            shuffle (bool): 是否打乱样本顺序。
            drop_last (bool): 是否丢弃最后一个不足 `batch_size` 的尾批。
            max_samples (int | float | None): 可选只读样本数上限。
            time_percent (float | None): 可选时间百分比截断。
            time_index_dir (str | os.PathLike[str] | None): 可选独立逐包索引目录。
            random_time_prefix (bool): 是否每次读取随机抽取时间百分比。

        返回：
            tuple[FeatureDatasetProtocol, DataLoader]: `(dataset, dataloader)` 二元组。
        """
        normalized_flag = normalize_split_flag(flag)
        dataset = self._dataset_cls(
            root_path=self._root_path,
            flag=normalized_flag,
            max_samples=max_samples,
            time_percent=time_percent,
            time_index_dir=time_index_dir,
            random_time_prefix=random_time_prefix,
        )
        loader = self._build_loader(dataset, shuffle=shuffle, drop_last=drop_last)
        return dataset, loader

    def _build_loader(
        self,
        dataset: FeatureDatasetProtocol,
        *,
        shuffle: bool,
        drop_last: bool,
    ) -> DataLoader:
        """为已打开的数据集实例按显式策略构造 PyTorch DataLoader。"""
        # 直接使用 PyTorch 默认 collate_fn 堆叠 `(feature, label, padding_mask)` 三元组
        return DataLoader(
            cast(Dataset, dataset),
            batch_size=self._batch_size,
            shuffle=shuffle,
            num_workers=self._num_workers,
            drop_last=drop_last,
            pin_memory=self._pin_memory,
            persistent_workers=self._num_workers > 0,
            prefetch_factor=4 if self._num_workers > 0 else None,
        )

    @property
    def metadata(self) -> DatasetMetadata:
        """返回当前数据集的只读元数据快照（训练模式取自 `TRAIN`，纯评估模式取自 `TEST`）。"""
        return self._metadata

    @property
    def train_loader(self) -> DataLoader | None:
        """返回训练集 DataLoader；纯评估模式尚未懒打开时为 None。"""
        return self._train_loader

    @property
    def val_loader(self) -> DataLoader | None:
        """返回验证集 DataLoader；纯评估模式下为 None。"""
        return self._val_loader

    @property
    def test_loader(self) -> DataLoader:
        """返回测试集 DataLoader（始终可用，`shuffle=False, drop_last=False`）。"""
        return self._test_loader

    def get_eval_train_loader(self) -> DataLoader:
        """获取供评估前准备（如 Holmes `prepare_eval` 构建类别原型）使用的训练集 DataLoader。

        使用时机：
            作为 `train_loader_provider` 回调传给 `run_eval_loop`；若当前处于纯评估模式，
            仅在模型确实声明 `prepare_eval` 时才懒打开 `TRAIN`，并使用 `shuffle=False, drop_last=False`
            确保原型统计覆盖全量训练样本。

        参数：
            无

        返回：
            DataLoader: 已就绪的训练集 DataLoader。
        """
        if self._eval_train_loader is None:
            # 训练用 TRAIN 会随机截断时，评估准备须另开一个全长读取的只读实例
            if self._train_dataset is None or self._train_time_prefix:
                self._eval_train_dataset, self._eval_train_loader = self._open_split(
                    "TRAIN",
                    shuffle=False,
                    drop_last=False,
                )
            else:
                # 训练模式复用已打开的只读 TRAIN 数据集，但独立构造不打乱、不丢尾批的评估 loader
                self._eval_train_loader = self._build_loader(
                    self._train_dataset,
                    shuffle=False,
                    drop_last=False,
                )
        return self._eval_train_loader

    def close(self) -> None:
        """幂等地关闭所有已打开的底层 HDF5 文件句柄。

        使用时机：
            退出上下文管理器、实验结束或初始化异常回滚时调用。

        参数：
            无

        返回：
            None
        """
        for attr in ("_train_dataset", "_eval_train_dataset", "_val_dataset", "_test_dataset"):
            dataset = getattr(self, attr, None)
            if dataset is not None:
                dataset.close()
                setattr(self, attr, None)

    def __enter__(self) -> FeatureDataBundle:
        """进入上下文管理器并返回当前数据束实例。"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出上下文管理器时自动释放全部已打开的只读文件句柄。"""
        self.close()

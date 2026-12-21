"""DataLoader 工厂与批次设备迁移辅助（显式参数接口，无 args 透传）。"""
from __future__ import annotations

import os
from typing import Type

import torch
from torch.utils.data import DataLoader, Dataset

from data_provider.dataset import FeatureDataset, normalize_split_flag

# 数据集类型注册表（单一事实来源，后续工单按需追加如 HolmesTAF）
DATASET_REGISTRY: dict[str, Type[Dataset]] = {
    "MTAF": FeatureDataset,
}


def collate_feature_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将多条 `(feature, label, padding_mask)` 样本堆叠为一个批次张量三元组。

    使用时机：
        作为 `DataLoader` 的默认 `collate_fn` 使用。

    参数：
        batch (list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]): 单个批次内的样本列表。

    返回：
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: `(batch_x, labels, padding_masks)`。
    """
    features, labels, masks = zip(*batch)
    return (
        torch.stack(features, dim=0),
        torch.stack(labels, dim=0),
        torch.stack(masks, dim=0),
    )


def unpack_batch(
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


def create_dataloader(
    *,
    root_path: str | os.PathLike[str],
    flag: str,
    batch_size: int,
    data_type: str = "MTAF",
    num_workers: int = 0,
    shuffle: bool | None = None,
    max_samples: int | float | None = None,
    pin_memory: bool = True,
) -> tuple[FeatureDataset, DataLoader]:
    """按显式参数构造只读数据集及对应的 PyTorch DataLoader。

    使用时机：
        实验引擎初始化 `TRAIN`、`VAL`、`TEST` 数据管道时调用。
        默认仅对 `TRAIN` 启用 `shuffle=True` 与 `drop_last=True`，确保验证与测试
        始终覆盖全部样本且结果可复现；默认启用 `pin_memory=True` 加速 GPU 数据搬运。

    参数：
        root_path (str | os.PathLike[str]): Model Feature Dataset 所在目录。
        flag (str): 数据划分标识（`'TRAIN'`、`'VAL'`/`'VALID'`、`'TEST'`）。
        batch_size (int): 批大小，必须 >= 1。
        data_type (str): 数据集注册名，默认 `'MTAF'`（须存在于 `DATASET_REGISTRY`）。
        num_workers (int): DataLoader 子进程数，默认 `0`。
        shuffle (bool | None): 是否打乱样本；为 `None` 时 `TRAIN` 为 True、`VALID`/`TEST` 为 False。
        max_samples (int | float | None): 可选只读样本数上限。
        pin_memory (bool): 是否启用页锁定内存以加速主机到 GPU 传输，默认 True。

    返回：
        tuple[FeatureDataset, DataLoader]: `(dataset, dataloader)` 二元组。
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    dataset_cls = DATASET_REGISTRY.get(data_type)
    if dataset_cls is None:
        raise ValueError(
            f"Unsupported data_type {data_type!r}; available: {sorted(DATASET_REGISTRY)}."
        )

    normalized_flag = normalize_split_flag(flag)
    is_train = normalized_flag == "TRAIN"
    resolved_shuffle = is_train if shuffle is None else shuffle

    dataset = dataset_cls(
        root_path=root_path,
        flag=normalized_flag,
        max_samples=max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=resolved_shuffle,
        num_workers=num_workers,
        drop_last=is_train,
        collate_fn=collate_feature_batch,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return dataset, loader

"""严格只读的 Model Feature Dataset 数据加载包。

提供显式数据集元数据（DatasetMetadata）、只读特征数据集（FeatureDataset）、
DataLoader 工厂（create_dataloader）与批次设备搬运辅助（unpack_batch）。
"""
from __future__ import annotations

from data_provider.dataset import DatasetMetadata, FeatureDataset
from data_provider.factory import DATASET_REGISTRY, create_dataloader, unpack_batch

__all__ = [
    "DATASET_REGISTRY",
    "DatasetMetadata",
    "FeatureDataset",
    "create_dataloader",
    "unpack_batch",
]

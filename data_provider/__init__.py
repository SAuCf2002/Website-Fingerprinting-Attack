"""严格只读的 Model Feature Dataset 数据加载包。

提供显式数据集元数据（DatasetMetadata）、只读特征数据集（FeatureDataset）、
多划分生命周期管理深模块（FeatureDataBundle）、数据集注册表（DATASET_REGISTRY）
与批次设备搬运辅助（prepare_batch）。
"""
from __future__ import annotations

from data_provider.bundle import (
    DATASET_REGISTRY,
    FeatureDataBundle,
    FeatureDatasetProtocol,
    prepare_batch,
)
from data_provider.dataset import (
    HOLMES_TAF_LAYOUT,
    MTAF_LAYOUT,
    DatasetMetadata,
    FeatureDataset,
    HolmesTAFDataset,
    TensorLayout,
)
from data_provider.time_prefix import FULL_LENGTH, RANDOM_PREFIX, TimeSelection

__all__ = [
    "DATASET_REGISTRY",
    "DatasetMetadata",
    "FeatureDataBundle",
    "FeatureDataset",
    "FeatureDatasetProtocol",
    "FULL_LENGTH",
    "HOLMES_TAF_LAYOUT",
    "HolmesTAFDataset",
    "MTAF_LAYOUT",
    "RANDOM_PREFIX",
    "TensorLayout",
    "TimeSelection",
    "prepare_batch",
]

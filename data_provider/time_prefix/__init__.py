"""读取时的时间前缀截断（Exact Raw-Time Prefix Protocol，ADR-0005），严格只读。

按特征缓存自身携带的元数据识别表示并重建样本，不按模型名分支（ADR-0004）。
支持：ATOM18（`atom18`）、原生缓存的方向序列与计数矩阵（`events`）。
"""
from __future__ import annotations

from pathlib import Path

import torch

from data_provider.time_prefix.atom18 import Atom18TimePrefix
from data_provider.time_prefix.base import TimePrefix
from data_provider.time_prefix.events import open_event_time_prefix

# 训练期随机前缀的百分比范围：每次读取在其中连续均匀抽取
_TRAIN_PERCENT_MIN, _TRAIN_PERCENT_MAX = 10.0, 100.0

__all__ = ["TimePrefix", "draw_train_time_percent", "open_time_prefix"]


def open_time_prefix(feature_path: Path, time_index_dir: Path | None) -> TimePrefix:
    """按缓存元数据识别表示，返回对应的时间前缀读取器。

    使用时机：
        `FeatureDataset` 需要按时间百分比读取时，构造期调用一次。

    参数：
        feature_path (Path): 特征缓存 `<root>/<split>.h5` 路径。
        time_index_dir (Path | None): 独立逐包索引目录（内含同名划分文件）；None 表示逐包信息
            内嵌于特征缓存。带 `events` 数据集的原生缓存只支持内嵌。

    返回：
        TimePrefix: 读取器；缺少逐包信息或表示不受支持时抛出 `ValueError`，索引文件不存在
            抛出 `FileNotFoundError`，绝不退回按列截断。
    """
    import h5py

    with h5py.File(feature_path, "r", locking=False) as features:
        has_events = "events" in features
    if not has_events:
        return Atom18TimePrefix(feature_path, time_index_dir)
    if time_index_dir is not None:
        raise ValueError(
            f"{feature_path}: this cache embeds its per-packet `events`; do not pass a separate time index."
        )
    return open_event_time_prefix(feature_path)


def draw_train_time_percent() -> float:
    """抽取一次训练读取用的时间百分比。

    使用时机：
        `FeatureDataset` 开启训练期随机时间前缀时，每读一条样本调用一次。使用 PyTorch 的
        全局随机流：单进程时由 `set_seed` 决定；多进程时 DataLoader 按同一基础种子为各
        worker 分配独立的流，常驻 worker 的流跨 epoch 延续。

    参数：
        无

    返回：
        float: `[10, 100)` 内均匀分布的百分比；会推进当前进程的 PyTorch 随机状态。
    """
    fraction = torch.rand((), dtype=torch.float64).item()
    return _TRAIN_PERCENT_MIN + (_TRAIN_PERCENT_MAX - _TRAIN_PERCENT_MIN) * fraction

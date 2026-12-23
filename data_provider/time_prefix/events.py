"""原生特征缓存的时间前缀：用内嵌逐包 `events` 重建样本。

表示由 `events` 的字段与单样本形状识别。截止时间按原始 `float64` 时间戳计算，可见包保持
原始文件顺序（时间戳允许乱序），再按该表示的原生变换重建整条样本。
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from data_provider.time_prefix.base import (
    PACKET_LIMIT,
    PREFIX_PROTOCOLS,
    TimePrefix,
    attr_text,
    check_record_counts,
)
from data_provider.time_prefix.count_matrix import COUNT_MATRIX_SHAPE, count_matrix

# 重建函数：(可见包 events) -> (float32 样本, Valid Extent)
_Rebuild = Callable[[np.ndarray], tuple[np.ndarray, int]]


def _direction_sequence(events: np.ndarray) -> tuple[np.ndarray, int]:
    """方向序列 `(5000, 1)`：按原始顺序写入可见包方向。"""
    feature = np.zeros((PACKET_LIMIT, 1), dtype=np.float32)
    feature[: len(events), 0] = events["direction"]
    return feature, max(len(events) - 1, 0)


# (events 字段集合, 单样本形状) -> 重建函数
_REPRESENTATIONS: dict[tuple[frozenset[str], tuple[int, ...]], _Rebuild] = {
    (frozenset({"raw_time", "direction"}), (PACKET_LIMIT, 1)): _direction_sequence,
    (
        frozenset({"raw_time", "native_bin", "code", "cluster_count", "length"}),
        COUNT_MATRIX_SHAPE,
    ): count_matrix,
}


class _EventTimePrefix(TimePrefix):
    """按可见包整条重建的原生缓存读取器。"""

    def __init__(
        self, source_path: Path, rebuild: _Rebuild, minimum: np.ndarray, maximum: np.ndarray, counts: np.ndarray
    ) -> None:
        """保存重建函数与逐样本时间范围、包数。"""
        super().__init__(source_path)
        self._rebuild = rebuild
        self._minimum, self._maximum, self._counts = minimum, maximum, counts

    def _truncate(
        self, source: Any, index: int, feature: np.ndarray, full_extent: int, time_percent: float
    ) -> tuple[np.ndarray, int]:
        """挑出截止时间内的包并重建。"""
        events = source["events"][index, : int(self._counts[index])]
        minimum, maximum = float(self._minimum[index]), float(self._maximum[index])
        cutoff = minimum + (time_percent / 100.0) * (maximum - minimum)
        return self._rebuild(events[events["raw_time"] <= cutoff])


def open_event_time_prefix(feature_path: Path) -> TimePrefix:
    """校验原生缓存并返回读取器。

    使用时机：
        `open_time_prefix` 发现特征缓存带 `events` 数据集时调用。

    参数：
        feature_path (Path): 原生特征缓存划分文件；须含 `events`、`record_counts`、
            `min_times` 与 `last_indexs`（此处为 Observation End Time，秒）。

    返回：
        TimePrefix: 读取器；协议、表示或数据集不符时抛出 `ValueError`。
    """
    import h5py

    with h5py.File(feature_path, "r", locking=False) as features:
        required_keys = ("min_times", "last_indexs", "record_counts")
        missing = [key for key in required_keys if key not in features]
        if missing:
            raise ValueError(
                f"{feature_path}: time truncation needs per-packet information, but {missing} are missing."
            )
        protocol = attr_text(features, "prefix_protocol")
        if protocol not in PREFIX_PROTOCOLS:
            raise ValueError(f"{feature_path}: unsupported prefix_protocol {protocol!r}.")
        events = features["events"]
        fields = frozenset(events.dtype.names or ())
        shape = features["X"].shape[1:]
        rebuild = _REPRESENTATIONS.get((fields, shape))
        n = features["X"].shape[0]
        if rebuild is None or events.shape != (n, PACKET_LIMIT):
            raise ValueError(
                f"{feature_path}: time truncation cannot rebuild this representation "
                f"(events fields {sorted(fields)}, events shape {events.shape}, sample shape {shape})."
            )
        minimum, maximum, counts = (np.asarray(features[key][:]) for key in required_keys)
    if any(values.shape != (n,) for values in (minimum, maximum, counts)):
        raise ValueError(f"{feature_path}: per-sample time metadata must have length {n}.")
    check_record_counts(counts, feature_path)
    return _EventTimePrefix(feature_path, rebuild, minimum, maximum, counts)

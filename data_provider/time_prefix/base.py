"""时间前缀读取器的公共行为：截止时间公式与只读句柄生命周期。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

# 逐包信息约定：每条 trace 至多前 5000 个包，时间戳保持 float64 原值
PACKET_LIMIT = 5000
PREFIX_PROTOCOLS = (
    "defended-first5000-native-exact-time-v1",
    "undefended-first5000-native-exact-time-v2",
)


def attr_text(handle: Any, name: str) -> str | None:
    """读取字符串属性（兼容 bytes 存储）。"""
    value = handle.attrs.get(name)
    return value.decode() if isinstance(value, bytes) else value


def check_record_counts(counts: np.ndarray, source_path: Path) -> None:
    """确认每条样本的包数落在 `[1, 5000]`。"""
    if np.any((counts < 1) | (counts > PACKET_LIMIT)):
        raise ValueError(f"{source_path}: record_counts must lie in [1, {PACKET_LIMIT}].")


def cutoff_time(first_time: float, last_time: float, time_percent: float) -> float:
    """按协议计算单条 trace 的截止时间。

    使用时机：
        各表示的读取器挑选可见包之前调用，时间戳恰好等于返回值的包可见。

    参数：
        first_time (float): 首包时间戳（秒，`float64`）。
        last_time (float): 末包时间戳（秒，`float64`）。
        time_percent (float): 按首末包时长保留的百分比。

    返回：
        float: 截止时间（秒）。
    """
    return first_time + (time_percent / 100.0) * (last_time - first_time)


class TimePrefix(ABC):

    """单个划分的时间前缀读取器（懒打开只读句柄，兼容多进程 DataLoader）。

    使用时机：
        由 `open_time_prefix` 构造，之后每条样本调用一次 `apply()`。子类只需实现 `_truncate`。
    """

    def __init__(self, source_path: Path) -> None:
        """记录逐包信息所在文件。

        参数：
            source_path (Path): 含逐包信息的 `.h5` 文件（数据文件本身或独立索引）。

        返回：
            None
        """
        self.source_path = source_path
        self._file: Any = None

    def apply(
        self,
        index: int,
        feature: np.ndarray,
        full_extent: int,
        time_percent: float,
    ) -> tuple[np.ndarray, int]:
        """截断单条样本。

        使用时机：
            `FeatureDataset` 在所选划分需要截断时，每读一条样本调用一次。

        参数：
            index (int): 样本行号。
            feature (np.ndarray): 该样本的完整特征矩阵（`float32` 可写副本，可能被原地改写）。
            full_extent (int): 完整 trace 的 Valid Extent。
            time_percent (float): 保留的时长百分比，范围 `(0, 100)`；全长读取不经过本对象。

        返回：
            tuple[np.ndarray, int]: 截断后的矩阵与 Valid Extent。
        """
        if self._file is None:
            import h5py

            self._file = h5py.File(self.source_path, "r", locking=False)
        return self._truncate(self._file, index, feature, full_extent, time_percent)

    @abstractmethod
    def _truncate(
        self, source: Any, index: int, feature: np.ndarray, full_extent: int, time_percent: float
    ) -> tuple[np.ndarray, int]:
        """读取逐包信息并返回截断结果。"""

    def close(self) -> None:
        """关闭逐包信息的只读句柄（幂等）。

        使用时机：
            `FeatureDataset.close()` 释放资源时调用；之后再次 `apply()` 会重新打开。

        参数：
            无

        返回：
            None
        """
        if self._file is not None:
            self._file.close()
            self._file = None

    def __getstate__(self) -> dict[str, Any]:
        """序列化前剥离不可跨进程传递的 HDF5 句柄。"""
        return {**self.__dict__, "_file": None}

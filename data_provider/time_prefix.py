"""读取时的时间前缀截断（Exact Raw-Time Prefix Protocol，ADR-0005），严格只读。

按特征缓存自身携带的元数据识别表示并重建边界列，不按模型名分支（ADR-0004）。
当前支持 ATOM18 表示。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

# 训练期随机前缀的百分比范围：每次读取在其中连续均匀抽取
_TRAIN_PERCENT_MIN, _TRAIN_PERCENT_MAX = 10.0, 100.0

_ATOM18_CAPACITY = 8192
_ATOM18_CHANNELS = 18
_ATOM18_WINDOW_SECONDS = 0.02
_ATOM18_ATTRS = {"representation_version": "atom18-20ms-v1", "variant": "full", "storage": "log1p"}

# 逐包信息约定：每条 trace 至多前 5000 个包，时间戳保持 float64 原值
_PACKET_LIMIT = 5000
_PACKET_KEYS = ("records", "native_bins", "record_counts")
_INDEX_VERSION = "native-atom-time-index-v2"
_INDEX_PROTOCOLS = (
    "defended-first5000-native-exact-time-v1",
    "undefended-first5000-native-exact-time-v2",
)
# 独立索引须与特征缓存逐行一致的字段；前两项必备，其余两侧都有时比对
_REQUIRED_ROW_KEYS = ("y", "last_indexs")
_OPTIONAL_ROW_KEYS = ("source_trace_id", "parent_trace_id")


def _attr_text(handle: Any, name: str) -> str | None:
    """读取字符串属性（兼容 bytes 存储）。"""
    value = handle.attrs.get(name)
    return value.decode() if isinstance(value, bytes) else value


def _check_same_rows(features: Any, index: Any, index_path: Path) -> None:
    """确认独立索引与特征缓存逐行对应。"""
    keys = _REQUIRED_ROW_KEYS + tuple(k for k in _OPTIONAL_ROW_KEYS if k in features and k in index)
    for key in keys:
        if key not in features or key not in index or not np.array_equal(features[key][:], index[key][:]):
            raise ValueError(f"{index_path}: rows do not match the feature cache on {key!r}.")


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


def rebuild_atom18_prefix(
    feature: np.ndarray,
    full_extent: int,
    records: np.ndarray,
    bins: np.ndarray,
    time_percent: float,
) -> tuple[np.ndarray, int]:
    """从完整 ATOM18 缓存矩阵得到按时间百分比截断后的矩阵与 Valid Extent。

    使用时机：
        `Atom18TimePrefix.apply()` 读出单条样本的逐包信息后调用。

    参数：
        feature (np.ndarray): 完整缓存矩阵 `(8192, 18)`，`float32`、`log1p` 存储；原地改写。
        full_extent (int): 完整 trace 的 Valid Extent（列下标）。
        records (np.ndarray): 该 trace 的 `(时间戳秒, 带符号长度)`，`float64`、按时间稳定排序。
        bins (np.ndarray): 与 `records` 对齐的 20ms 列下标（可超出容量）。
        time_percent (float): 保留的时长百分比，范围 `(0, 100)`。

    返回：
        tuple[np.ndarray, int]: 截断后的矩阵与 Valid Extent。
    """
    times = records[:, 0]
    cutoff = times[0] + (time_percent / 100.0) * (times[-1] - times[0])
    visible = int(np.searchsorted(times, cutoff, side="right"))
    boundary = int(bins[visible - 1])
    # 截止时间落在容量之外：缓存内的全部列本就可见
    if boundary >= _ATOM18_CAPACITY:
        return feature, full_extent

    feature[boundary + 1 :] = 0
    start = int(np.searchsorted(bins, boundary, side="left"))
    signed = records[start:visible, 1]
    incoming = (signed < 0).astype(np.int64)
    lengths = np.abs(signed)
    size_bucket = np.where(lengths < 512, 0, np.where(lengths < 1024, 1, 2))
    raw = np.zeros(_ATOM18_CHANNELS, dtype=np.float64)
    # 通道 0-5：按长度档与方向计包数
    np.add.at(raw, 2 * size_bucket + incoming, 1)
    # 通道 6-13：列内同向连续段（每列重新起算）按长度分档计数
    run_starts = np.r_[0, np.flatnonzero(np.diff(incoming)) + 1]
    run_sizes = np.diff(np.r_[run_starts, len(incoming)])
    run_bucket = np.where(
        run_sizes == 1, 0, np.where(run_sizes < 4, 1, np.where(run_sizes < 8, 2, 3))
    )
    np.add.at(raw, 6 + 2 * run_bucket + incoming[run_starts], 1)
    # 通道 14：距上一个非空列的列数
    raw[14] = 0 if start == 0 else boundary - int(bins[start - 1])
    # 通道 15-17：三种间隔阈值下的到达簇数（时间相对首包，严格大于阈值才分簇）
    gaps = np.diff(times[start:visible] - times[0])
    raw[15:18] = [
        1 + np.count_nonzero(gaps > _ATOM18_WINDOW_SECONDS * scale) for scale in (0.1, 0.01, 0.001)
    ]
    feature[boundary] = np.log1p(raw).astype(np.float32)
    return feature, boundary


class Atom18TimePrefix:
    """单个划分的 ATOM18 时间前缀读取器（懒打开只读句柄，兼容多进程 DataLoader）。

    使用时机：
        `FeatureDataset` 被要求按时间百分比读取时构造，之后每条样本调用一次 `apply()`。
    """

    def __init__(self, feature_path: Path, time_index_dir: Path | None) -> None:
        """定位并校验逐包信息；不满足时直接报错，绝不退回按列截断。

        参数：
            feature_path (Path): 特征缓存 `<root>/<split>.h5` 路径。
            time_index_dir (Path | None): 独立逐包索引目录（内含同名划分文件）；
                None 表示逐包信息内嵌于特征缓存。

        返回：
            None: 索引文件不存在抛出 `FileNotFoundError`；缺少逐包信息、表示或协议不符、
                与特征缓存行不对应时抛出 `ValueError`。
        """
        import h5py

        self.source_path = feature_path if time_index_dir is None else time_index_dir / feature_path.name
        self._file: Any = None
        if not self.source_path.is_file():
            raise FileNotFoundError(f"Per-packet time index not found: expected {self.source_path}.")

        with (
            h5py.File(feature_path, "r", locking=False) as features,
            h5py.File(self.source_path, "r", locking=False) as source,
        ):
            missing = [key for key in _PACKET_KEYS if key not in source]
            if missing:
                raise ValueError(
                    f"{self.source_path}: time truncation needs per-packet information, "
                    f"but {missing} are missing."
                )
            actual = {key: _attr_text(features, key) for key in _ATOM18_ATTRS}
            shape = features["X"].shape[1:]
            if actual != _ATOM18_ATTRS or shape != (_ATOM18_CAPACITY, _ATOM18_CHANNELS):
                raise ValueError(
                    f"{feature_path}: time truncation can only rebuild the full atom18-20ms-v1 "
                    f"representation, got attributes {actual} and sample shape {shape}."
                )
            version, protocol = _attr_text(source, "version"), _attr_text(source, "prefix_protocol")
            if version != _INDEX_VERSION or protocol not in _INDEX_PROTOCOLS:
                raise ValueError(
                    f"{self.source_path}: unsupported per-packet index "
                    f"(version={version!r}, prefix_protocol={protocol!r})."
                )
            n = features["X"].shape[0]
            records = source["records"]
            if (
                records.shape != (n, _PACKET_LIMIT, 2)
                or records.dtype != np.float64
                or source["native_bins"].shape != (n, _PACKET_LIMIT)
                or source["record_counts"].shape != (n,)
            ):
                raise ValueError(f"{self.source_path}: malformed per-packet datasets for {n} samples.")
            self._counts = np.asarray(source["record_counts"][:])
            if np.any((self._counts < 1) | (self._counts > _PACKET_LIMIT)):
                raise ValueError(f"{self.source_path}: record_counts must lie in [1, {_PACKET_LIMIT}].")
            if time_index_dir is not None:
                _check_same_rows(features, source, self.source_path)

    def apply(
        self,
        index: int,
        feature: np.ndarray,
        full_extent: int,
        time_percent: float,
    ) -> tuple[np.ndarray, int]:
        """截断单条样本。

        参数：
            index (int): 样本行号。
            feature (np.ndarray): 该样本的完整缓存矩阵（可写副本，会被原地改写）。
            full_extent (int): 完整 trace 的 Valid Extent。
            time_percent (float): 保留的时长百分比；100 时原样返回、不读逐包信息。

        返回：
            tuple[np.ndarray, int]: 截断后的矩阵与 Valid Extent。
        """
        if time_percent == 100:
            return feature, full_extent
        if self._file is None:
            import h5py

            self._file = h5py.File(self.source_path, "r", locking=False)
        count = int(self._counts[index])
        return rebuild_atom18_prefix(
            feature,
            full_extent,
            self._file["records"][index, :count],
            self._file["native_bins"][index, :count],
            time_percent,
        )

    def close(self) -> None:
        """关闭只读句柄（幂等）。"""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __getstate__(self) -> dict[str, Any]:
        """序列化前剥离不可跨进程传递的 HDF5 句柄。"""
        return {**self.__dict__, "_file": None}

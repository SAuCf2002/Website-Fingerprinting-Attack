"""读取时的时间前缀截断（Exact Raw-Time Prefix Protocol，ADR-0005），严格只读。

按数据文件自身携带的元数据识别表示并重建样本，不按模型名分支（ADR-0004）。
支持：ATOM18（`atom18`）、原生数据集的方向序列与计数矩阵（`events`）。
"""
from __future__ import annotations

from pathlib import Path

from data_provider.time_prefix.atom18 import PACKET_KEYS, Atom18TimePrefix
from data_provider.time_prefix.base import TimePrefix
from data_provider.time_prefix.events import open_event_time_prefix
from data_provider.time_prefix.selection import FULL_LENGTH, RANDOM_PREFIX, TimeSelection

__all__ = ["FULL_LENGTH", "RANDOM_PREFIX", "TimePrefix", "TimeSelection", "open_time_prefix"]


def open_time_prefix(feature_path: Path, time_index_dir: Path | None) -> TimePrefix:
    """按数据文件元数据识别表示，返回对应的时间前缀读取器。

    使用时机：
        `FeatureDataset` 需要按时间百分比读取时，构造期调用一次。

    参数：
        feature_path (Path): Model Feature Dataset 划分文件 `<root>/<split>.h5`。
        time_index_dir (Path | None): 独立逐包索引目录（内含同名划分文件）；None 表示逐包信息
            内嵌于数据文件。数据文件自带逐包信息时忽略该目录并打印提示，使整套数据集可以
            用同一组启动参数运行。

    返回：
        TimePrefix: 读取器；缺少逐包信息或表示不受支持时抛出 `ValueError`，索引文件不存在
            抛出 `FileNotFoundError`，绝不退回按列截断。
    """
    import h5py

    with h5py.File(feature_path, "r", locking=False) as features:
        has_events = "events" in features
        embedded = has_events or all(key in features for key in PACKET_KEYS)
    if embedded and time_index_dir is not None:
        print(f"[TimePrefix] {feature_path}: per-packet information is embedded; ignoring --time_index_dir.")
        time_index_dir = None
    if has_events:
        return open_event_time_prefix(feature_path)
    return Atom18TimePrefix(feature_path, time_index_dir)

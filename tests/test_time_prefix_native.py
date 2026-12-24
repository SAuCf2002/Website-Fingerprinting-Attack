"""原生 Model Feature Dataset（逐包 `events` 内嵌）的读取时时间截断契约测试。

期望值全部按协议手工推算，不复用被测实现的计算方式。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import COUNT_MATRIX_EVENTS, DIRECTION_EVENTS, write_native_split

from data_provider import RANDOM_PREFIX, FeatureDataset, TimeSelection
from util.runtime import set_seed

# (时间戳秒, 带符号长度)，按原始文件顺序；时间戳乱序
DIRECTION_TRACE = [(0.0, 100.0), (3.0, -100.0), (1.0, -100.0), (10.0, 100.0)]


def _write_direction(root: Path) -> None:
    """写入方向序列数据集。"""
    write_native_split(
        root / "TEST.h5", [DIRECTION_TRACE], events_dtype=DIRECTION_EVENTS, sample_shape=(5000, 1)
    )


def test_direction_prefix_keeps_visible_packets_in_original_order(tmp_path: Path) -> None:
    """按原始时间戳挑选可见包、保持原始顺序，Valid Extent 为末个可见包下标。"""
    _write_direction(tmp_path)

    for percent, expected in ((35, [1, -1, -1]), (20, [1, -1])):
        with FeatureDataset(root_path=tmp_path, flag="TEST", time_selection=TimeSelection(percent), time_index_dir=None) as dataset:
            feature, _, mask = dataset[0]
        x = feature.numpy()[:, 0]
        np.testing.assert_array_equal(x[: len(expected)], expected)
        assert not x[len(expected) :].any()
        assert int(mask.sum()) == len(expected) and mask[: len(expected)].all()


def _write_count_matrix(root: Path, traces: list[list[tuple[float, float]]], split: str = "TEST") -> None:
    """写入计数矩阵数据集。"""
    write_native_split(
        root / f"{split}.h5", traces, events_dtype=COUNT_MATRIX_EVENTS, sample_shape=(2700, 8)
    )


def _read(root: Path, percent: float, index: int = 0) -> tuple[np.ndarray, int]:
    """读取一条截断样本，返回矩阵与 Valid Extent。"""
    with FeatureDataset(root_path=root, flag="TEST", time_selection=TimeSelection(percent), time_index_dir=None) as dataset:
        feature, _, mask = dataset[index]
    extent = int(mask.sum()) - 1
    assert mask[: extent + 1].all()
    return feature.numpy(), extent


def _matrix(columns: dict[int, dict[int, int]]) -> np.ndarray:
    """把手工统计的 {列: {通道: 计数}} 转为 log1p 存储矩阵。"""
    expected = np.zeros((2700, 8), dtype=np.float32)
    for column, counts in columns.items():
        for channel, count in counts.items():
            expected[column, channel] = np.log1p(np.float32(count))
    return expected


# 列宽 120/2700 ≈ 0.04444s，簇间隔阈值为列宽的十分之一；通道 = 2*长度档 + (出向)
ORDERED_TRACE = [
    (0.000, 100.0),
    (0.010, -600.0),
    (0.011, 1500.0),
    (0.100, -100.0),
    (0.120, 100.0),
    (0.200, 100.0),
]


def test_count_matrix_prefix_counts_only_visible_packets(tmp_path: Path) -> None:
    """边界列只统计截止时间内的包；通道 6 为距前一非空列的列数，通道 7 为到达簇数。"""
    _write_count_matrix(tmp_path, [ORDERED_TRACE])

    # 截止 0.101s：第 2 列只见 -100 这一个包
    feature, extent = _read(tmp_path, 50.5)

    np.testing.assert_array_equal(
        feature, _matrix({0: {1: 1, 2: 1, 5: 1, 7: 2}, 2: {0: 1, 6: 2, 7: 1}})
    )
    assert extent == 2


def test_count_matrix_prefix_keeps_the_original_order_of_unsorted_timestamps(tmp_path: Path) -> None:
    """时间戳乱序时按原始顺序重跑整条变换：回访的列覆盖间隔与簇数，不能只补边界列。"""
    trace = [(0.10, 100.0), (0.01, -100.0), (0.02, 100.0), (0.11, -100.0), (0.30, 100.0)]
    _write_count_matrix(tmp_path, [trace])

    # 截止 0.01 + 0.5*0.29 = 0.155s，保留前四个包
    feature, extent = _read(tmp_path, 50)

    np.testing.assert_array_equal(
        feature, _matrix({0: {0: 1, 1: 1, 7: 2}, 2: {0: 1, 1: 1, 6: 2, 7: 1}})
    )
    assert extent == 2


def test_count_matrix_valid_extent_follows_the_last_visible_packet(tmp_path: Path) -> None:
    """Valid Extent 是原始顺序末个可见包所在列，即使更靠后的列已有数据。"""
    _write_count_matrix(tmp_path, [[(0.10, 100.0), (0.01, 100.0), (0.30, 100.0)]])

    feature, extent = _read(tmp_path, 50)

    # 首包在第 2 列：从未访问的第 0 列先记 1 个簇，随后回访第 0 列时覆盖
    np.testing.assert_array_equal(feature, _matrix({0: {1: 1, 7: 1}, 2: {1: 1, 6: 2, 7: 1}}))
    assert extent == 0


def test_count_matrix_bins_timestamps_in_float32(tmp_path: Path) -> None:
    """分箱沿用原生 float32 运算：0.088888888s 落在第 2 列（float64 除法会得到第 1 列）。"""
    _write_count_matrix(tmp_path, [[(0.0, 100.0), (0.088888888, 100.0), (1.0, 100.0)]])

    _, extent = _read(tmp_path, 50)

    assert extent == 2


@pytest.mark.parametrize(
    ("events_dtype", "shape"),
    [(DIRECTION_EVENTS, (5000, 1)), (COUNT_MATRIX_EVENTS, (2700, 8))],
    ids=["direction", "count_matrix"],
)
def test_full_length_reads_stored_features(tmp_path: Path, events_dtype: np.dtype, shape: tuple[int, int]) -> None:
    """p=100 直接使用存储的特征与 Valid Extent。"""
    write_native_split(tmp_path / "TEST.h5", [ORDERED_TRACE], events_dtype=events_dtype, sample_shape=shape)

    feature, extent = _read(tmp_path, 100)

    assert (feature == 7).all()
    assert extent == len(ORDERED_TRACE) - 1


@pytest.mark.parametrize(
    ("events_dtype", "shape"),
    [(DIRECTION_EVENTS, (5000, 1)), (COUNT_MATRIX_EVENTS, (2700, 8))],
    ids=["direction", "count_matrix"],
)
def test_random_prefix_on_native_datasets_is_reproducible(
    tmp_path: Path, events_dtype: np.dtype, shape: tuple[int, int]
) -> None:
    """训练期随机截断在两类原生数据集上每次重新抽取，且由种子复现。"""
    trace = [(float(second), 100.0) for second in range(101)]
    write_native_split(tmp_path / "TRAIN.h5", [trace], events_dtype=events_dtype, sample_shape=shape)

    def reads() -> list[torch.Tensor]:
        """固定种子后连续读取 20 次，返回各次的掩码。"""
        set_seed(5)
        with FeatureDataset(root_path=tmp_path, flag="TRAIN", time_selection=RANDOM_PREFIX, time_index_dir=None) as dataset:
            return [dataset[0][2] for _ in range(20)]

    first, second = reads(), reads()

    assert all(torch.equal(a, b) for a, b in zip(first, second))
    extents = {int(mask.sum()) for mask in first}
    assert len(extents) > 10 and max(extents) < (101 if shape == (5000, 1) else 2251)


@pytest.mark.parametrize(
    "events_dtype",
    [
        np.dtype([("raw_time", "<f8"), ("native_bin", "<i4"), ("direction", "u1")]),
        np.dtype([("raw_time", "<f8"), ("time", "<f4"), ("direction", "i1")]),
    ],
    ids=["load_histogram", "offset_times"],
)
def test_unsupported_event_representations_are_rejected(tmp_path: Path, events_dtype: np.dtype) -> None:
    """其他原生数据集的 events 布局直接报错，不退回按列截断。"""
    write_native_split(tmp_path / "TEST.h5", [ORDERED_TRACE], events_dtype=events_dtype, sample_shape=(1800, 2))

    with pytest.raises(ValueError, match="cannot rebuild"):
        FeatureDataset(root_path=tmp_path, flag="TEST", time_selection=TimeSelection(50), time_index_dir=None)


def test_time_index_dir_is_ignored_for_embedded_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """原生数据集自带逐包信息，同时指定独立索引目录时使用内嵌信息并提示。"""
    _write_direction(tmp_path)

    with FeatureDataset(
        root_path=tmp_path, flag="TEST", time_selection=TimeSelection(35), time_index_dir=tmp_path / "index"
    ) as dataset:
        _, _, mask = dataset[0]

    assert int(mask.sum()) == 3
    assert "ignoring --time_index_dir" in capsys.readouterr().out

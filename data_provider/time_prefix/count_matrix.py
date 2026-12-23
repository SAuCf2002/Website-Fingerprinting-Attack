"""原生计数矩阵变换的 numpy 实现（逐位等价于原版的逐包循环）。

逐列语义依赖包的原始顺序：时间戳乱序时会回访更早的列，"跨列间隔"与"到达簇数"以最后一次
写入为准。因此按可见包整条重跑变换，而不是在完整缓存上只补边界列。
"""
from __future__ import annotations

import numpy as np

COUNT_MATRIX_SHAPE = (2700, 8)
_NUM_COLUMNS, _NUM_CHANNELS = COUNT_MATRIX_SHAPE
_GAP_CHANNEL, _CLUSTER_CHANNEL = 6, 7
# 原版在 float32 上分箱和比较间隔，float64 运算会把边界包分到别的列
_WINDOW_SECONDS = np.float32(120.0 / _NUM_COLUMNS)
_CLUSTER_GAP_SECONDS = np.float32(120.0 / _NUM_COLUMNS * 0.1)


def _last_write_wins(matrix: np.ndarray, channel: int, columns: np.ndarray, values: np.ndarray) -> None:
    """同一列被多次写入时只保留最后一次的值。"""
    unique, reversed_first = np.unique(columns[::-1], return_index=True)
    matrix[channel, unique] = values[::-1][reversed_first]


def count_matrix(events: np.ndarray) -> tuple[np.ndarray, int]:
    """由逐包事件计算计数矩阵。

    使用时机：
        计数矩阵表示按时间百分比截断时，对每条样本的可见包调用。

    参数：
        events (np.ndarray): 可见包的结构化数组（原始顺序，至少一个包），使用其
            `raw_time`（秒）与带符号的 `length` 字段。

    返回：
        tuple[np.ndarray, int]: `(2700, 8)` 的 `float32`、`log1p` 矩阵，以及末个包所在列
            （Valid Extent）。
    """
    times = events["raw_time"].astype(np.float32)
    lengths = events["length"].astype(np.float32)
    columns = np.clip(np.floor(times / _WINDOW_SECONDS), 0, _NUM_COLUMNS - 1).astype(np.int64)
    # 通道 0-5：长度档（每 512 一档，最高第 2 档）与方向
    codes = 2 * np.minimum((np.abs(lengths) // 512).astype(np.int64), 2) + (lengths >= 0)
    matrix = np.bincount(codes * _NUM_COLUMNS + columns, minlength=_NUM_CHANNELS * _NUM_COLUMNS)
    matrix = matrix.reshape(_NUM_CHANNELS, _NUM_COLUMNS).astype(np.float32)

    # 把同列的连续包合并为段；每段的簇数 = 1 + 段内超过阈值的间隔数
    new_run = np.r_[True, columns[1:] != columns[:-1]]
    run_starts = np.flatnonzero(new_run)
    run_columns = columns[run_starts]
    big_gap = np.r_[False, np.diff(times) > _CLUSTER_GAP_SECONDS] & ~new_run
    clusters = 1 + np.add.reduceat(big_gap.astype(np.int64), run_starts)
    previous = np.r_[0, run_columns[:-1]]
    # 原版从第 0 列起步：首包不在第 0 列时，第 0 列也记为离开过一个簇
    if run_columns[0] != 0:
        _last_write_wins(matrix, _CLUSTER_CHANNEL, np.r_[0, run_columns], np.r_[1, clusters])
    else:
        _last_write_wins(matrix, _CLUSTER_CHANNEL, run_columns, clusters)
    # 跨列间隔记在进入的列上，回退时记 0
    entered = run_columns != previous
    _last_write_wins(
        matrix, _GAP_CHANNEL, run_columns[entered], np.maximum(run_columns - previous, 0)[entered]
    )
    return np.log1p(matrix).T.astype(np.float32), int(columns[-1])

"""单个划分读取时保留多长的时间前缀：全长、固定百分比或逐次随机抽取。"""
from __future__ import annotations

from dataclasses import dataclass

import torch

# 训练期随机前缀的百分比范围：每次读取在其中连续均匀抽取
_TRAIN_PERCENT_MIN, _TRAIN_PERCENT_MAX = 10.0, 100.0


@dataclass(frozen=True)
class TimeSelection:
    """一个划分的时间前缀选取方式（Exact Raw-Time Prefix Protocol，ADR-0005）。

    使用时机：
        打开 `FeatureDataset` 或 `FeatureDataBundle` 时显式传入。全长与随机抽取直接使用
        `FULL_LENGTH`、`RANDOM_PREFIX` 常量；固定百分比按需构造。

    参数：
        percent (float | None): 按单条 trace 自身时长保留的百分比 `(0, 100]`，100 表示全长；
            `None` 表示每次读取样本都在 10%–100% 内重新抽取。

    返回：
        None: 百分比越界时抛出 `ValueError`。
    """

    percent: float | None

    def __post_init__(self) -> None:
        if self.percent is not None and not 0 < self.percent <= 100:
            raise ValueError(f"time_percent must lie in (0, 100], got {self.percent}.")

    @property
    def truncates(self) -> bool:
        """是否需要按逐包信息截断（全长时直接使用存储的特征）。"""
        return self.percent != 100

    def percent_for_read(self) -> float:
        """给出本次读取样本所用的时间百分比。

        使用时机：
            `FeatureDataset` 在 `truncates` 为真时每读一条样本调用一次。随机抽取使用 PyTorch 的
            全局随机流：单进程时由 `set_seed` 决定；多进程时 DataLoader 按同一基础种子为各
            worker 分配独立的流，常驻 worker 的流跨 epoch 延续。

        参数：
            无

        返回：
            float: 固定百分比原样返回；随机选取返回 `[10, 100)` 内均匀分布的值，并推进当前
                进程的 PyTorch 随机状态。
        """
        if self.percent is not None:
            return self.percent
        fraction = torch.rand((), dtype=torch.float64).item()
        return _TRAIN_PERCENT_MIN + (_TRAIN_PERCENT_MAX - _TRAIN_PERCENT_MIN) * fraction


FULL_LENGTH = TimeSelection(100.0)
RANDOM_PREFIX = TimeSelection(None)

"""严格只读的 Model Feature Dataset 加载器与显式元数据定义。

本模块仅负责从已离线构建好的分块 `.h5` Model Feature Dataset 读取张量样本，
不执行任何磁盘写入、防御模拟或命令行参数反向修改。按时间百分比读取时的前缀截断
（ADR-0005，固定百分比或训练期逐次随机抽取）只在内存中进行，从不回写。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from data_provider.time_prefix import TimePrefix, draw_train_time_percent, open_time_prefix

# 支持的划分名规范化映射（外部可传 VAL/VALID/TRAIN/TEST 等大小写形式）
_SPLIT_ALIASES: dict[str, str] = {
    "TRAIN": "TRAIN",
    "VAL": "VALID",
    "VALID": "VALID",
    "VALIDATION": "VALID",
    "TEST": "TEST",
}


@dataclass(frozen=True)
class TensorLayout:
    """只读 Model Feature Dataset 特征张量 `X` 的维度布局描述。

    使用时机：
        用于参数化 `FeatureDataset` 的期望维度与时间/通道轴索引，使 3D `MTAF` `(N, L, C)`
        与 4D `HolmesTAF` `(N, 3, 2, L)` 共享同一套懒打开、分块缓存、多进程安全的只读 HDF5 实现。

    参数：
        ndim (int): 批量特征张量 `X`（含样本维 0）的总维度数，必须 `>= 2`。
        time_axis (int): 时间步轴在 `X` 中的维度索引，范围 `[1, ndim - 1]`。
        channel_axis (int): 特征通道轴在 `X` 中的维度索引，范围 `[1, ndim - 1]` 且不得与 `time_axis` 相同。

    返回：
        None: 构造期若维度或轴索引越界/冲突，在 `__post_init__` 抛出 `ValueError`。
    """

    ndim: int
    time_axis: int
    channel_axis: int

    def __post_init__(self) -> None:
        if self.ndim < 2:
            raise ValueError(f"TensorLayout.ndim must be >= 2, got {self.ndim}.")
        if not (1 <= self.time_axis < self.ndim):
            raise ValueError(
                f"TensorLayout.time_axis must be in [1, {self.ndim - 1}], got {self.time_axis}."
            )
        if not (1 <= self.channel_axis < self.ndim):
            raise ValueError(
                f"TensorLayout.channel_axis must be in [1, {self.ndim - 1}], got {self.channel_axis}."
            )
        if self.time_axis == self.channel_axis:
            raise ValueError(
                f"TensorLayout.time_axis and channel_axis must differ, both got {self.time_axis}."
            )


# 标准只读 Model Feature Dataset 张量布局常量
MTAF_LAYOUT = TensorLayout(ndim=3, time_axis=1, channel_axis=2)
HOLMES_TAF_LAYOUT = TensorLayout(ndim=4, time_axis=3, channel_axis=1)


@dataclass(frozen=True)
class DatasetMetadata:
    """只读 Model Feature Dataset 的显式维度与任务元数据快照。

    使用时机：
        由 `FeatureDataset.__init__` 在打开数据文件时自动推导并通过 `.metadata` 暴露，
        供实验引擎构造模型、配置损失函数和评估指标，替代旧版静默改写 `args` 的隐式契约。
    """

    num_class: int
    num_tabs: int
    seq_len: int
    num_channels: int
    num_samples: int
    is_multitab: bool
    feature_shape: tuple[int, ...]


def normalize_split_flag(flag: str) -> str:
    """将外部传入的划分名称规范化为磁盘文件名对应的标准划分标识。

    使用时机：
        `FeatureDataset` 定位 `TRAIN`/`VALID`/`TEST` 文件及 `FeatureDataBundle` 决定
        shuffle / drop_last 策略前调用。

    参数：
        flag (str): 原始划分名称，如 `'TRAIN'`、`'VAL'`、`'VALID'`、`'TEST'`（忽略大小写）。

    返回：
        str: 规范化后的标准标识（`'TRAIN'`、`'VALID'` 或 `'TEST'`）；非法值抛出 `ValueError`。
    """
    normalized = _SPLIT_ALIASES.get(flag.strip().upper())
    if normalized is None:
        raise ValueError(f"Unsupported dataset split flag: {flag!r}.")
    return normalized


def _resolve_sample_limit(total_samples: int, max_samples: int | float | None) -> int:
    """根据可选 `max_samples` 计算实际使用的样本数量上限。

    使用时机：
        内部辅助函数，由 `FeatureDataset.__init__` 在只读切片样本数时调用。

    参数：
        total_samples (int): 磁盘数据文件中的总样本条数。
        max_samples (int | float | None): 样本上限；`None` 表示全量，
            `(0, 1]` 浮点数表示按比例截取，`> 1` 数值表示取前 `int(max_samples)` 条。

    返回：
        int: 截断到 `[1, total_samples]` 范围内的有效样本数；非法非正数抛出 `ValueError`。
    """
    if max_samples is None:
        return total_samples
    if max_samples <= 0:
        raise ValueError(f"max_samples must be > 0, got {max_samples}.")
    if isinstance(max_samples, float) and max_samples <= 1.0:
        limit = int(total_samples * max_samples)
    else:
        limit = int(max_samples)
    return max(1, min(limit, total_samples))


def _infer_label_metadata(y_array: np.ndarray) -> tuple[int, int, bool]:
    """从标签数组 `y` 推导类别数、标签页数以及是否为多标签任务。

    使用时机：
        内部辅助函数，由 `FeatureDataset.__init__` 在构造 `DatasetMetadata` 时调用。

    参数：
        y_array (np.ndarray): 已读取到内存的标签数组；单标签为 `(N,)` 整数索引，
            多标签为 `(N, C)` 二值矩阵。

    返回：
        tuple[int, int, bool]: `(num_class, num_tabs, is_multitab)` 三元组。
    """
    if y_array.ndim == 2 and y_array.shape[1] > 1:
        num_class = int(y_array.shape[1])
        # 遍历全部样本统计单条样本最大激活标签数，避免开集多标签第 0 条恰好全 0/单激活导致误判
        max_active = int(np.max(np.sum(y_array > 0, axis=1))) if y_array.shape[0] > 0 else 2
        num_tabs = max(2, max_active)
        return num_class, num_tabs, True

    flat = y_array.reshape(-1)
    # 单标签优先按最大类别索引 + 1 与唯一类数取较大值，避免极小验证/测试子集漏掉某个类导致输出维偏小
    num_class = int(max(int(np.max(flat)) + 1, len(np.unique(flat)))) if flat.size > 0 else 0
    return num_class, 1, False


class FeatureDataset(Dataset):
    """严格只读的 HDF5（`.h5`）Model Feature Dataset。

    使用时机：
        训练、验证和测试阶段按需逐块读取已离线生成好的分块 `.h5` 特征数据集
        （含 `X`、`y`，以及给出 Valid Extent 的 `native_last_indexs` 或整数 `last_indexs`；
        原生特征缓存的 `last_indexs` 是 Observation End Time，此时只读 `native_last_indexs`）。
        支持上下文管理器或显式 `close()` 释放 HDF5 文件句柄，并兼容多进程 DataLoader。
    """

    def __init__(
        self,
        root_path: str | os.PathLike[str],
        flag: str = "TRAIN",
        max_samples: int | float | None = None,
        *,
        layout: TensorLayout = MTAF_LAYOUT,
        time_percent: float | None = None,
        time_index_dir: str | os.PathLike[str] | None = None,
        random_time_prefix: bool = False,
    ) -> None:
        """初始化只读 HDF5 特征数据集并提取显式 `DatasetMetadata`。

        参数：
            root_path (str | os.PathLike[str]): 包含 `TRAIN.h5`/`VALID.h5`/`TEST.h5` 的目录路径。
            flag (str): 数据划分标识（`'TRAIN'`、`'VAL'`/`'VALID'`、`'TEST'`），默认 `'TRAIN'`。
            max_samples (int | float | None): 可选只读样本截断上限（`None` 为全量，
                `(0, 1]` 浮点为比例，`> 1` 为绝对条数）。
            layout (TensorLayout): 特征张量 `X` 的维度布局描述，默认 3D `MTAF_LAYOUT`。
            time_percent (float | None): 按 Exact Raw-Time Prefix Protocol 保留的时长百分比
                `(0, 100]`；`None` 或 100 表示直接使用缓存特征。
            time_index_dir (str | os.PathLike[str] | None): 独立逐包索引目录；`None` 表示
                逐包信息内嵌于特征缓存。仅在需要时间截断时读取。
            random_time_prefix (bool): 训练期随机时间前缀：每次读取样本都在 10%–100% 内重新
                抽取百分比并截断；不能与 `time_percent` 同时指定。

        返回：
            None: 若目录中不存在对应的 `.h5` 文件抛出 `FileNotFoundError`；若张量维度不符，
                或 Valid Extent 缺失、非整数、越界，则关闭句柄并抛出 `ValueError`。
                要求时间截断但 `time_percent` 越界或缺少可用的逐包信息时同样报错。
        """
        self.root_path = Path(root_path)
        self.flag = normalize_split_flag(flag)
        self._layout = layout
        self._h5_path = self.root_path / f"{self.flag}.h5"
        self._h5_file: Any = None
        self._X: Any = None
        self._y: np.ndarray
        self._valid_extents: np.ndarray
        self._time_percent = time_percent
        self._random_time_prefix = random_time_prefix
        self._time_prefix: TimePrefix | None = None

        if time_percent is not None and not 0 < time_percent <= 100:
            raise ValueError(f"time_percent must lie in (0, 100], got {time_percent}.")
        if random_time_prefix and time_percent is not None:
            raise ValueError("random_time_prefix draws its own percentage; do not pass time_percent.")
        if not self._h5_path.is_file():
            raise FileNotFoundError(
                f"Model Feature Dataset not found: expected {self._h5_path}."
            )

        h5_file, x_dataset = self._ensure_h5_open()
        y_all = np.asarray(h5_file["y"][:])
        # 原生特征缓存的 last_indexs 是 Observation End Time，Valid Extent 另存于 native_last_indexs
        extent_key = "native_last_indexs" if "native_last_indexs" in h5_file else "last_indexs"
        if extent_key not in h5_file:
            self.close()
            raise ValueError(
                f"{self._h5_path}: cannot determine the Valid Extent: neither native_last_indexs "
                "nor an integer last_indexs is present (an Observation End Time cannot replace it)."
            )
        extent_all = np.asarray(h5_file[extent_key][:])

        if x_dataset.ndim != self._layout.ndim:
            shape = x_dataset.shape
            self.close()
            raise ValueError(
                f"Expected {self._layout.ndim}D feature tensor X for layout {self._layout}, got shape {shape}."
            )

        total_samples = int(x_dataset.shape[0])
        if total_samples == 0:
            self.close()
            raise ValueError(f"Dataset split {self.flag} in {self.root_path} is empty.")

        seq_len = int(x_dataset.shape[self._layout.time_axis])
        num_channels = int(x_dataset.shape[self._layout.channel_axis])
        feature_shape = tuple(int(dim) for dim in x_dataset.shape[1:])

        if extent_all.ndim != 1 or extent_all.shape[0] != total_samples:
            self.close()
            raise ValueError(
                f"Expected 1D {extent_key} (Valid Extent) of length {total_samples}, "
                f"got shape {extent_all.shape}."
            )
        if not np.issubdtype(extent_all.dtype, np.integer):
            self.close()
            raise ValueError(
                f"{self._h5_path}: {extent_key} has dtype {extent_all.dtype}, so it may hold "
                "Observation End Time (seconds) rather than the Valid Extent; "
                "an integer Valid Extent column index is required."
            )
        if bool(np.any((extent_all < 0) | (extent_all >= seq_len))):
            min_idx = int(np.min(extent_all))
            max_idx = int(np.max(extent_all))
            self.close()
            raise ValueError(
                f"{extent_key} (Valid Extent) must lie in [0, {seq_len - 1}], "
                f"got range [{min_idx}, {max_idx}]."
            )

        # 始终基于全量标签推导类别数，防止 max_samples 截断子集丢失类别总数信息
        num_class, num_tabs, is_multitab = _infer_label_metadata(y_all)
        self._num_samples = _resolve_sample_limit(total_samples, max_samples)
        self._y = y_all[: self._num_samples]
        self._valid_extents = extent_all[: self._num_samples]

        if random_time_prefix or (time_percent is not None and time_percent < 100):
            index_dir = None if time_index_dir is None else Path(time_index_dir)
            try:
                self._time_prefix = open_time_prefix(self._h5_path, index_dir)
            except Exception:
                self.close()
                raise

        self._metadata = DatasetMetadata(
            num_class=num_class,
            num_tabs=num_tabs,
            seq_len=seq_len,
            num_channels=num_channels,
            num_samples=self._num_samples,
            is_multitab=is_multitab,
            feature_shape=feature_shape,
        )

    @property
    def metadata(self) -> DatasetMetadata:
        """返回当前数据集的只读元数据快照。

        使用时机：
            外部调用方需要读取 `num_class`、`num_tabs`、`seq_len`、`num_channels` 等信息时访问。

        参数：
            无

        返回：
            DatasetMetadata: 不可变数据集元数据对象。
        """
        return self._metadata

    @property
    def source_files(self) -> tuple[Path, ...]:
        """本数据集读取时会访问的全部文件。

        使用时机：
            `FeatureDataBundle` 做缓存预热前收集文件清单。

        参数：
            无

        返回：
            tuple[Path, ...]: 特征缓存，以及时间截断所用的独立逐包索引（若有）。
        """
        if self._time_prefix is None or self._time_prefix.source_path == self._h5_path:
            return (self._h5_path,)
        return (self._h5_path, self._time_prefix.source_path)

    def _ensure_h5_open(self) -> tuple[Any, Any]:
        """按需打开底层只读 HDF5 文件句柄（兼容多进程 DataLoader 懒打开）。

        使用时机：
            内部辅助函数，由 `__init__` 与 `__getitem__` 在访问特征矩阵前调用。

        参数：
            无

        返回：
            tuple[Any, Any]: 已打开的 `(h5_file, X_dataset)` 二元组。
        """
        if self._h5_file is None:
            import h5py

            # 只读模式下关闭 HDF5 文件锁（locking=False），消除多 worker 竞争并配置读缓存
            self._h5_file = h5py.File(
                self._h5_path,
                "r",
                locking=False,
                rdcc_nbytes=512 * 1024 * 1024,
                rdcc_nslots=200003,
            )
            self._X = self._h5_file["X"]
        return self._h5_file, self._X

    def __getstate__(self) -> dict[str, Any]:
        """序列化前剥离不可跨进程传递的 HDF5 文件句柄，供子进程懒打开。"""
        state = self.__dict__.copy()
        state["_h5_file"] = None
        state["_X"] = None
        return state

    def __len__(self) -> int:
        """返回当前数据集（经 `max_samples` 截断后）的样本总数。"""
        return self._num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """按索引只读返回单条样本 `(feature, label, padding_mask)`。

        使用时机：
            由 PyTorch `DataLoader` 或单样本检查代码通过 `dataset[i]` 调用。

        参数：
            index (int): 样本下标，范围 `[0, len(self))`。

        返回：
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - `feature`: `float32` 张量，形状与 `metadata.feature_shape` 一致（如 3D `(seq_len, num_channels)` 或 4D `(3, 2, seq_len)`）；
                - `label`: 单标签为 0 维 `int64` 标量张量，多标签为 `(num_class,)` `float32` 张量；
                - `padding_mask`: `bool` 张量，形状 `(seq_len,)`，有效前缀位置为 True，其余为 False。
        """
        _, x_dataset = self._ensure_h5_open()
        raw_x = np.array(x_dataset[index], dtype=np.float32, copy=True)
        extent = int(self._valid_extents[index])
        if self._time_prefix is not None:
            percent = draw_train_time_percent() if self._random_time_prefix else self._time_percent
            assert percent is not None  # 构造期保证：固定截断必带百分比
            raw_x, extent = self._time_prefix.apply(index, raw_x, extent, percent)
        feature = torch.from_numpy(raw_x)

        if self._metadata.is_multitab:
            label = torch.tensor(self._y[index], dtype=torch.float32)
        else:
            # 使用 .item() 兼容单标签 (N,) 与 (N, 1) 两种存储形状及 NumPy 2.x
            label = torch.tensor(int(np.asarray(self._y[index]).item()), dtype=torch.long)

        seq_len = self._metadata.seq_len
        padding_mask = torch.zeros(seq_len, dtype=torch.bool)
        # Valid Extent 是闭区间末位列下标（构造期已校验范围），有效长度为其 + 1
        padding_mask[: extent + 1] = True

        return feature, label, padding_mask

    def close(self) -> None:
        """安全关闭底层打开的 `.h5` 文件句柄。

        使用时机：
            实验结束或单元测试清理阶段调用，避免 Windows/Linux 文件句柄泄漏。

        参数：
            无

        返回：
            None
        """
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None
            self._X = None
        if self._time_prefix is not None:
            self._time_prefix.close()

    def __enter__(self) -> FeatureDataset:
        """进入上下文管理器并返回当前数据集实例。"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出上下文管理器时自动关闭底层只读文件句柄。"""
        self.close()


class HolmesTAFDataset(FeatureDataset):
    """4D `HolmesTAF` 布局 `(N, 3, 2, L)` 只读特征数据集薄适配器。

    使用时机：
        由 `DATASET_REGISTRY['HolmesTAF']` 注册并供 `FeatureDataBundle` 按布局名实例化，
        完全复用 `FeatureDataset` 的只读 HDF5 懒打开、分块缓存、多进程 pickle 与掩码契约。
    """

    def __init__(
        self,
        root_path: str | os.PathLike[str],
        flag: str = "TRAIN",
        max_samples: int | float | None = None,
        *,
        time_percent: float | None = None,
        time_index_dir: str | os.PathLike[str] | None = None,
        random_time_prefix: bool = False,
    ) -> None:
        """以 4D `HOLMES_TAF_LAYOUT` 初始化只读 HDF5 特征数据集。

        参数：
            root_path (str | os.PathLike[str]): 包含 `TRAIN.h5`/`VALID.h5`/`TEST.h5` 的目录路径。
            flag (str): 数据划分标识（`'TRAIN'`、`'VAL'`/`'VALID'`、`'TEST'`），默认 `'TRAIN'`。
            max_samples (int | float | None): 可选只读样本截断上限。
            time_percent (float | None): 同 `FeatureDataset`。
            time_index_dir (str | os.PathLike[str] | None): 同 `FeatureDataset`。
            random_time_prefix (bool): 同 `FeatureDataset`。

        返回：
            None
        """
        super().__init__(
            root_path=root_path,
            flag=flag,
            max_samples=max_samples,
            layout=HOLMES_TAF_LAYOUT,
            time_percent=time_percent,
            time_index_dir=time_index_dir,
            random_time_prefix=random_time_prefix,
        )

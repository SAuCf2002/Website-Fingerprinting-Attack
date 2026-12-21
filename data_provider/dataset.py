"""严格只读的 Model Feature Dataset 加载器与显式元数据定义。

本模块仅负责从已离线构建好的 `.h5` 或 `.npz` Model Feature Dataset 读取张量样本，
不执行任何磁盘写入、防御模拟、在线随机截断或命令行参数反向修改。
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

# 支持的划分名规范化映射（外部可传 VAL/VALID/TRAIN/TEST 等大小写形式）
_SPLIT_ALIASES: dict[str, str] = {
    "TRAIN": "TRAIN",
    "VAL": "VALID",
    "VALID": "VALID",
    "VALIDATION": "VALID",
    "TEST": "TEST",
}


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


def normalize_split_flag(flag: str) -> str:
    """将外部传入的划分名称规范化为磁盘文件名对应的标准划分标识。

    使用时机：
        `FeatureDataset` 定位 `TRAIN`/`VALID`/`TEST` 文件及 `create_dataloader` 决定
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
    """严格只读的 Model Feature Dataset（支持 `.h5` 与 `.npz` 格式）。

    使用时机：
        训练、验证和测试阶段读取已离线生成好的特征数据集（含 `X`、`y` 及可选 `last_indexs`）。
        支持上下文管理器或显式 `close()` 释放 HDF5 文件句柄，并兼容多进程 DataLoader。
    """

    def __init__(
        self,
        root_path: str | os.PathLike[str],
        flag: str = "TRAIN",
        max_samples: int | float | None = None,
    ) -> None:
        """初始化只读特征数据集并提取显式 `DatasetMetadata`。

        参数：
            root_path (str | os.PathLike[str]): 包含 `TRAIN/VALID/TEST` `.h5` 或 `.npz` 文件的目录路径。
            flag (str): 数据划分标识（`'TRAIN'`、`'VAL'`/`'VALID'`、`'TEST'`），默认 `'TRAIN'`。
            max_samples (int | float | None): 可选只读样本截断上限（`None` 为全量，
                `(0, 1]` 浮点为比例，`> 1` 为绝对条数）。

        返回：
            None: 若目录中既无 `.npz` 也无 `.h5`，抛出 `FileNotFoundError`。
        """
        self.root_path = Path(root_path)
        self.flag = normalize_split_flag(flag)
        self._h5_path: Path | None = None
        self._npz_path: Path | None = None
        self._h5_file: Any = None
        self._npz_file: Any = None
        self._X: Any = None
        self._y: np.ndarray
        self._last_indexs: np.ndarray | None = None

        npz_path = self.root_path / f"{self.flag}.npz"
        h5_path = self.root_path / f"{self.flag}.h5"

        if npz_path.is_file():
            self._npz_path = npz_path
            self._ensure_data_open()
            y_all = np.asarray(self._npz_file["y"])
            last_all = np.asarray(self._npz_file["last_indexs"]) if "last_indexs" in self._npz_file else None
        elif h5_path.is_file():
            self._h5_path = h5_path
            self._ensure_data_open()
            y_all = np.asarray(self._h5_file["y"][:])
            last_all = np.asarray(self._h5_file["last_indexs"][:]) if "last_indexs" in self._h5_file else None
        else:
            raise FileNotFoundError(
                f"Model Feature Dataset not found: expected {npz_path} or {h5_path}."
            )

        if self._X.ndim != 3:
            self.close()
            raise ValueError(f"Expected 3D feature tensor X (N, L, C), got shape {self._X.shape}.")

        total_samples = int(self._X.shape[0])
        if total_samples == 0:
            self.close()
            raise ValueError(f"Dataset split {self.flag} in {self.root_path} is empty.")

        # 始终基于全量标签推导类别数，防止 max_samples 截断子集丢失类别总数信息
        num_class, num_tabs, is_multitab = _infer_label_metadata(y_all)
        self._num_samples = _resolve_sample_limit(total_samples, max_samples)
        self._y = y_all[: self._num_samples]
        self._last_indexs = None if last_all is None else last_all[: self._num_samples]

        self._metadata = DatasetMetadata(
            num_class=num_class,
            num_tabs=num_tabs,
            seq_len=int(self._X.shape[1]),
            num_channels=int(self._X.shape[2]),
            num_samples=self._num_samples,
            is_multitab=is_multitab,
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

    def _ensure_data_open(self) -> None:
        """按需打开底层只读 HDF5 或 NPZ 文件句柄（兼容多进程 DataLoader 懒打开）。

        使用时机：
            内部辅助函数，由 `__init__` 与 `__getitem__` 在访问特征矩阵前调用。

        参数：
            无

        返回：
            None
        """
        if self._h5_path is not None and self._h5_file is None:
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
        elif self._npz_path is not None and self._npz_file is None:
            # 使用只读内存映射打开 .npz，避免无谓拷贝磁盘大数组
            self._npz_file = np.load(self._npz_path, mmap_mode="r", allow_pickle=False)
            self._X = self._npz_file["X"]

    def __getstate__(self) -> dict[str, Any]:
        """序列化前剥离不可跨进程传递的 HDF5 / NPZ 文件句柄，供子进程懒打开。"""
        state = self.__dict__.copy()
        state["_h5_file"] = None
        state["_npz_file"] = None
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
                - `feature`: `float32` 张量，形状 `(seq_len, num_channels)`；
                - `label`: 单标签为 0 维 `int64` 标量张量，多标签为 `(num_class,)` `float32` 张量；
                - `padding_mask`: `bool` 张量，形状 `(seq_len,)`，有效前缀位置为 True，其余为 False。
        """
        self._ensure_data_open()
        raw_x = np.array(self._X[index], dtype=np.float32, copy=True)
        feature = torch.from_numpy(raw_x)

        if self._metadata.is_multitab:
            label = torch.tensor(self._y[index], dtype=torch.float32)
        else:
            # 使用 .item() 兼容单标签 (N,) 与 (N, 1) 两种存储形状及 NumPy 2.x
            label = torch.tensor(int(np.asarray(self._y[index]).item()), dtype=torch.long)

        seq_len = self._metadata.seq_len
        padding_mask = torch.zeros(seq_len, dtype=torch.bool)
        if self._last_indexs is None:
            padding_mask[:] = True
        else:
            # last_index 为闭区间末位索引，因此有效长度是 last_index + 1，并裁剪到 [0, seq_len]
            valid_end = min(max(int(self._last_indexs[index]) + 1, 0), seq_len)
            padding_mask[:valid_end] = True

        return feature, label, padding_mask

    def close(self) -> None:
        """安全关闭底层打开的 `.h5` 或 `.npz` 文件句柄。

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
        if self._npz_file is not None:
            self._npz_file.close()
            self._npz_file = None
            self._X = None

    def __enter__(self) -> FeatureDataset:
        """进入上下文管理器并返回当前数据集实例。"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出上下文管理器时自动关闭底层只读文件句柄。"""
        self.close()

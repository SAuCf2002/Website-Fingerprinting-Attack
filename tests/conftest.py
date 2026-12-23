"""测试套件共享合成数据与配置构造函数（统一测试夹具）。

使用时机：
    供 `tests/` 下各契约测试直接导入，避免在多个测试文件间重复编写
    `ProjectPaths`、`TrainConfig`、`EngineConfig` 与合成 HDF5 数据集生成逻辑。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from engine import EngineConfig, TrainConfig
from util.paths import ProjectPaths


def make_paths(tmp_path: Path) -> ProjectPaths:
    """在 pytest 临时目录下构造隔离的三级 `ProjectPaths`。

    参数：
        tmp_path (Path): pytest 提供的临时根目录。

    返回：
        ProjectPaths: 指向 `data`、`checkpoints`、`results` 子目录的路径对象。
    """
    return ProjectPaths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "checkpoints",
        output_root=tmp_path / "results",
    )


def make_train_config(**overrides: Any) -> TrainConfig:
    """显式组装完整 `TrainConfig`，仅按需覆盖测试关注的训练超参。

    参数：
        **overrides: 需要覆盖的 `TrainConfig` 字段键值。

    返回：
        TrainConfig: 不可变训练配置实例。
    """
    base = TrainConfig(
        train_epochs=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        optimizer="Adam",
        lradj="constant",
        warmup_epoch=0,
        skip_warmup=False,
        patience=2,
        early_stop_mode="strict",
        label_smoothing=0.0,
        gradient_accumulation_steps=1,
        grad_clip_norm=1.0,
        shuffle_val=False,
        max_samples=None,
        prefix_sampling=False,
        min_prefix_len=1,
    )
    return replace(base, **overrides) if overrides else base


def make_engine_config(
    dataset_root: Path,
    *,
    is_training: bool = True,
    train_overrides: dict[str, Any] | None = None,
    **overrides: Any,
) -> EngineConfig:
    """显式组装 `EngineConfig`（纯评估模式时 `train=None`）。

    参数：
        dataset_root (Path): 合成 Model Feature Dataset 所在目录。
        is_training (bool): 是否构造训练模式配置，默认 `True`。
        train_overrides (dict[str, Any] | None): 训练模式下传递给 `make_train_config` 的覆盖参数。
        **overrides: 需要覆盖的 `EngineConfig` 字段键值。

    返回：
        EngineConfig: 不可变引擎配置实例。
    """
    train_cfg = make_train_config(**(train_overrides or {})) if is_training else None
    base = EngineConfig(
        model="DF",
        dataset_root=dataset_root,
        data_type="MTAF",
        device="cpu",
        batch_size=2,
        num_workers=0,
        use_amp=False,
        dump_probs_path=None,
        train=train_cfg,
    )
    return replace(base, **overrides) if overrides else base


def write_h5_split(
    path: Path,
    X: np.ndarray,
    y: np.ndarray,
    last_indexs: np.ndarray | None = None,
    native_last_indexs: np.ndarray | None = None,
) -> None:
    """在指定路径写入单个合成 HDF5 Model Feature Dataset 划分文件。

    参数：
        path (Path): 目标 `.h5` 文件路径（如 `TRAIN.h5`）。
        X (np.ndarray): 特征张量，形状 `(N, L, C)`，会被转换为 `float32`。
        y (np.ndarray): 标签数组（单标签 `(N,)` 或多标签 `(N, num_class)`）。
        last_indexs (np.ndarray | None): 可选 `(N,)`，按原 dtype 写入：整数为 Valid Extent
            列下标，浮点为原生缓存的 Observation End Time（秒）。
        native_last_indexs (np.ndarray | None): 可选原生缓存的 Valid Extent 列下标 `(N,)`。

    返回：
        None
    """
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=X.astype(np.float32))
        handle.create_dataset("y", data=y)
        if last_indexs is not None:
            handle.create_dataset("last_indexs", data=last_indexs)
        if native_last_indexs is not None:
            handle.create_dataset("native_last_indexs", data=native_last_indexs)


def create_synthetic_dataset(
    dataset_dir: Path,
    *,
    splits: tuple[str, ...] = ("TRAIN", "VALID", "TEST"),
    num_samples: int = 6,
    seq_len: int = 5000,
    num_channels: int = 1,
    num_class: int = 3,
    num_tabs: int = 1,
    last_indexs: list[int] | np.ndarray | None = None,
    seed: int = 7,
    distribution: str = "binary",
) -> None:
    """在临时目录中写入单标签或多标签合成 HDF5 Model Feature Dataset。

    参数：
        dataset_dir (Path): 数据集目录路径（不存在时自动创建）。
        splits (tuple[str, ...]): 需要写入的划分名元组。
        num_samples (int): 每个划分的样本数。
        seq_len (int): 序列长度。
        num_channels (int): 特征通道数。
        num_class (int): 类别总数。
        num_tabs (int): 标签页数（`1` 为单标签，`>1` 为多标签）。
        last_indexs (list[int] | np.ndarray | None): 可选固定有效末位索引；`None` 表示全长有效。
        seed (int): NumPy 随机种子。
        distribution (str): 合成特征分布，支持 `'binary'`（±1）或 `'normal'`（标准正态）。

    返回：
        None
    """
    rng = np.random.default_rng(seed)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        if distribution == "normal":
            X = rng.normal(size=(num_samples, seq_len, num_channels)).astype(np.float32)
        elif distribution == "binary":
            X = rng.choice([-1.0, 1.0], size=(num_samples, seq_len, num_channels)).astype(np.float32)
        else:
            raise ValueError(f"Unsupported distribution: {distribution!r}.")

        y: np.ndarray
        if num_tabs > 1:
            y_multi = np.zeros((num_samples, num_class), dtype=np.int64)
            for idx in range(num_samples):
                for tab in range(num_tabs):
                    y_multi[idx, (idx + tab) % num_class] = 1
            y = y_multi
        else:
            y = np.arange(num_samples, dtype=np.int64) % num_class

        ends = (
            np.full(num_samples, seq_len - 1, dtype=np.int64)
            if last_indexs is None
            else np.asarray(last_indexs, dtype=np.int64)
        )
        write_h5_split(dataset_dir / f"{split}.h5", X, y, ends)

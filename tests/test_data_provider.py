"""只读数据加载层契约测试（data_provider 接缝）。"""
from __future__ import annotations

from pathlib import Path
import pickle

import h5py
import numpy as np
import pytest
import torch

from data_provider.dataset import DatasetMetadata, FeatureDataset
from data_provider.factory import create_dataloader, unpack_batch


def _write_h5_split(
    path: Path,
    X: np.ndarray,
    y: np.ndarray,
    last_indexs: np.ndarray | None = None,
) -> None:
    """在临时目录中写入最小合成 H5 Model Feature Dataset。"""
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=X.astype(np.float32))
        handle.create_dataset("y", data=y)
        if last_indexs is not None:
            handle.create_dataset("last_indexs", data=last_indexs.astype(np.int64))


def test_h5_single_label_metadata_and_read_only(tmp_path: Path) -> None:
    """验证单标签 H5 加载器严格只读且显式暴露完整 DatasetMetadata 与正确掩码。"""
    X = np.arange(6 * 16 * 2, dtype=np.float32).reshape(6, 16, 2)
    y = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    last_indexs = np.array([0, 3, 15, 7, 10, 5], dtype=np.int64)
    h5_path = tmp_path / "TRAIN.h5"
    _write_h5_split(h5_path, X, y, last_indexs)
    before_files = set(tmp_path.iterdir())
    before_stat = (h5_path.stat().st_size, h5_path.stat().st_mtime_ns)

    dataset = FeatureDataset(root_path=tmp_path, flag="TRAIN")
    try:
        meta = dataset.metadata
        assert isinstance(meta, DatasetMetadata)
        assert meta.num_class == 3
        assert meta.num_tabs == 1
        assert meta.seq_len == 16
        assert meta.num_channels == 2
        assert meta.num_samples == 6
        assert meta.is_multitab is False

        sample_x, sample_y, mask = dataset[1]
        assert sample_x.shape == (16, 2)
        assert sample_x.dtype == torch.float32
        assert sample_y.item() == 1
        assert mask.shape == (16,)
        assert mask.dtype == torch.bool
        # last_index=3 表示前 4 个位置（0, 1, 2, 3）有效
        assert mask[:4].all()
        assert not mask[4:].any()
    finally:
        dataset.close()

    assert set(tmp_path.iterdir()) == before_files
    assert (h5_path.stat().st_size, h5_path.stat().st_mtime_ns) == before_stat


def test_h5_multitab_metadata_and_default_full_mask(tmp_path: Path) -> None:
    """验证多标签 H5 加载器正确推断 num_tabs，并在缺失 last_indexs 时默认全长有效。"""
    X = np.ones((5, 12, 1), dtype=np.float32)
    y = np.array(
        [
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=np.int64,
    )
    _write_h5_split(tmp_path / "VALID.h5", X, y)

    with FeatureDataset(root_path=tmp_path, flag="VAL") as dataset:
        meta = dataset.metadata
        assert meta.num_class == 4
        assert meta.num_tabs == 2
        assert meta.seq_len == 12
        assert meta.num_channels == 1
        assert meta.num_samples == 5
        assert meta.is_multitab is True

        sample_x, sample_y, mask = dataset[0]
        assert sample_x.shape == (12, 1)
        assert sample_y.shape == (4,)
        assert sample_y.dtype == torch.float32
        assert mask.shape == (12,)
        assert mask.all()


def test_create_dataloader_drop_last_only_for_train_and_max_samples(tmp_path: Path) -> None:
    """验证仅 TRAIN 丢弃尾批，VAL/TEST 保留全量样本，且支持 max_samples 与 unpack_batch。"""
    X = np.zeros((5, 8, 1), dtype=np.float32)
    y = np.array([0, 1, 0, 1, 0], dtype=np.int64)
    last_indexs = np.full(5, 7, dtype=np.int64)
    for split in ("TRAIN", "VALID", "TEST"):
        _write_h5_split(tmp_path / f"{split}.h5", X, y, last_indexs)

    train_ds, train_loader = create_dataloader(
        root_path=tmp_path,
        flag="TRAIN",
        batch_size=2,
        data_type="MTAF",
        num_workers=0,
        pin_memory=False,
    )
    val_ds, val_loader = create_dataloader(
        root_path=tmp_path,
        flag="VAL",
        batch_size=2,
        data_type="MTAF",
        num_workers=0,
        max_samples=3,
        pin_memory=False,
    )
    test_ds, test_loader = create_dataloader(
        root_path=tmp_path,
        flag="TEST",
        batch_size=2,
        data_type="MTAF",
        num_workers=0,
        pin_memory=False,
    )
    try:
        # 5 条样本、batch_size=2：TRAIN 丢弃尾批剩 4 条；TEST 保留全部 5 条
        assert sum(batch[0].shape[0] for batch in train_loader) == 4
        assert sum(batch[0].shape[0] for batch in val_loader) == 3
        assert sum(batch[0].shape[0] for batch in test_loader) == 5

        first_batch = next(iter(test_loader))
        bx, by, bmask = unpack_batch(torch.device("cpu"), first_batch)
        assert bx.shape == (2, 8, 1)
        assert by.shape == (2,)
        assert bmask.shape == (2, 8)
        assert bmask.dtype == torch.bool
    finally:
        train_ds.close()
        val_ds.close()
        test_ds.close()


def test_missing_dataset_file_raises_file_not_found(tmp_path: Path) -> None:
    """验证目录中缺少对应 .h5 文件时明确抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        FeatureDataset(root_path=tmp_path, flag="TEST")


def test_open_world_multitab_infers_num_tabs_across_all_rows_and_h5_is_picklable(tmp_path: Path) -> None:
    """验证开集多标签（首行全 0 监控标签）能正确推导 num_tabs，且 H5 数据集支持多进程 pickle 懒打开。"""
    X = np.ones((3, 10, 1), dtype=np.float32)
    # 首行 0 个激活监控标签（开集背景样本），后续行有 2 个激活标签
    y = np.array([[0, 0, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int64)
    _write_h5_split(tmp_path / "TEST.h5", X, y)

    with FeatureDataset(root_path=tmp_path, flag="TEST") as dataset:
        assert dataset.metadata.num_tabs == 2
        assert dataset.metadata.is_multitab is True

        restored = pickle.loads(pickle.dumps(dataset))
        try:
            fx, fy, fmask = restored[1]
            assert fx.shape == (10, 1)
            assert fy.tolist() == [1.0, 0.0, 1.0, 0.0]
            assert fmask.all()
        finally:
            restored.close()


def test_single_label_column_vector_shape_is_supported(tmp_path: Path) -> None:
    """验证单标签 (N, 1) 列向量存储格式可正确读取为标量 long 标签（兼容 NumPy 2.x）。"""
    X = np.zeros((3, 8, 1), dtype=np.float32)
    y = np.array([[0], [2], [1]], dtype=np.int64)
    _write_h5_split(tmp_path / "TEST.h5", X, y)

    with FeatureDataset(root_path=tmp_path, flag="TEST") as dataset:
        assert dataset.metadata.num_class == 3
        assert dataset.metadata.num_tabs == 1
        assert dataset.metadata.is_multitab is False
        _, label, _ = dataset[1]
        assert label.ndim == 0
        assert label.item() == 2

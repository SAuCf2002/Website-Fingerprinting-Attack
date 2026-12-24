"""只读数据加载层契约测试（data_provider 接缝）。"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import write_h5_split as _write_h5_split

from data_provider import (
    DATASET_REGISTRY,
    FULL_LENGTH,
    DatasetMetadata,
    FeatureDataBundle,
    FeatureDataset,
    prepare_batch,
)


def test_h5_single_label_metadata_and_read_only(tmp_path: Path) -> None:
    """验证单标签 H5 加载器严格只读且显式暴露完整 DatasetMetadata 与正确掩码。"""
    X = np.arange(6 * 16 * 2, dtype=np.float32).reshape(6, 16, 2)
    y = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    last_indexs = np.array([0, 3, 15, 7, 10, 5], dtype=np.int64)
    h5_path = tmp_path / "TRAIN.h5"
    _write_h5_split(h5_path, X, y, last_indexs)
    before_files = set(tmp_path.iterdir())
    before_stat = (h5_path.stat().st_size, h5_path.stat().st_mtime_ns)

    dataset = FeatureDataset(root_path=tmp_path, flag="TRAIN", time_selection=FULL_LENGTH, time_index_dir=None)
    try:
        meta = dataset.metadata
        assert isinstance(meta, DatasetMetadata)
        assert meta.num_class == 3
        assert meta.num_tabs == 1
        assert meta.seq_len == 16
        assert meta.num_channels == 2
        assert meta.num_samples == 6
        assert meta.is_multitab is False
        assert meta.feature_shape == (16, 2)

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


def test_h5_multitab_metadata_and_full_mask(tmp_path: Path) -> None:
    """验证多标签 H5 加载器正确推断 num_tabs，末列下标的 Valid Extent 对应全长掩码。"""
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
    _write_h5_split(tmp_path / "VALID.h5", X, y, np.full(5, 11))

    with FeatureDataset(root_path=tmp_path, flag="VAL", time_selection=FULL_LENGTH, time_index_dir=None) as dataset:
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


def test_feature_data_bundle_training_mode_and_prepare_batch(tmp_path: Path) -> None:
    """验证训练模式 FeatureDataBundle 仅对 TRAIN 丢弃尾批、仅对 VALID 截断 max_samples，并支持 prepare_batch。"""
    X = np.zeros((5, 8, 1), dtype=np.float32)
    y = np.array([0, 1, 0, 1, 0], dtype=np.int64)
    last_indexs = np.full(5, 7, dtype=np.int64)
    for split in ("TRAIN", "VALID", "TEST"):
        _write_h5_split(tmp_path / f"{split}.h5", X, y, last_indexs)

    with FeatureDataBundle(
        root_path=tmp_path,
        data_type="MTAF",
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        include_train=True,
        shuffle_val=False,
        train_time_selection=FULL_LENGTH,
        test_time_selection=FULL_LENGTH,
        time_index_dir=None,
        prewarm_cache=False,
        val_max_samples=3,
    ) as bundle:
        assert bundle.metadata.num_samples == 5
        assert bundle.train_loader is not None
        assert bundle.val_loader is not None

        # 5 条样本、batch_size=2：TRAIN 丢弃尾批剩 4 条；VALID 截断为 3 条；TEST 保留全部 5 条
        assert sum(batch[0].shape[0] for batch in bundle.train_loader) == 4
        assert sum(batch[0].shape[0] for batch in bundle.val_loader) == 3
        assert sum(batch[0].shape[0] for batch in bundle.test_loader) == 5

        first_batch = next(iter(bundle.test_loader))
        bx, by, bmask = prepare_batch(torch.device("cpu"), first_batch)
        assert bx.shape == (2, 8, 1)
        assert by.shape == (2,)
        assert bmask.shape == (2, 8)
        assert bmask.dtype == torch.bool


def test_feature_data_bundle_eval_only_and_lazy_eval_train_loader(tmp_path: Path) -> None:
    """验证纯评估模式仅打开 TEST，且懒打开评估用 TRAIN 时采用 shuffle=False, drop_last=False 覆盖全量样本。"""
    X_train = np.arange(5 * 8 * 1, dtype=np.float32).reshape(5, 8, 1)
    y_train = np.array([0, 1, 2, 0, 1], dtype=np.int64)
    X_test = np.zeros((3, 8, 1), dtype=np.float32)
    y_test = np.array([0, 1, 2], dtype=np.int64)
    _write_h5_split(tmp_path / "TRAIN.h5", X_train, y_train, np.full(5, 7))
    _write_h5_split(tmp_path / "TEST.h5", X_test, y_test, np.full(3, 7))

    with FeatureDataBundle(
        root_path=tmp_path,
        data_type="MTAF",
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        include_train=False,
        shuffle_val=False,
        val_max_samples=None,
        train_time_selection=FULL_LENGTH,
        test_time_selection=FULL_LENGTH,
        time_index_dir=None,
        prewarm_cache=False,
    ) as bundle:
        assert bundle.train_loader is None
        assert bundle.val_loader is None
        assert bundle.metadata.num_samples == 3
        assert sum(batch[0].shape[0] for batch in bundle.test_loader) == 3

        eval_train_loader = bundle.get_eval_train_loader()
        # 5 条样本、batch_size=2：纯评估懒加载不丢弃尾批，确保原型统计覆盖 100% 训练样本且顺序确定
        batches = list(eval_train_loader)
        assert sum(batch[0].shape[0] for batch in batches) == 5
        collected_y = torch.cat([batch[1] for batch in batches]).tolist()
        assert collected_y == [0, 1, 2, 0, 1]


def test_feature_data_bundle_closes_opened_handles_on_partial_init_failure(tmp_path: Path) -> None:
    """验证训练模式初始化中途缺少 VALID.h5 失败时，已打开的 TRAIN.h5 句柄会被自动关闭。"""
    X = np.zeros((4, 8, 1), dtype=np.float32)
    y = np.array([0, 1, 0, 1], dtype=np.int64)
    train_path = tmp_path / "TRAIN.h5"
    _write_h5_split(train_path, X, y, np.full(4, 7))

    with pytest.raises(FileNotFoundError):
        FeatureDataBundle(
            root_path=tmp_path,
            data_type="MTAF",
            batch_size=2,
            num_workers=0,
            pin_memory=False,
            include_train=True,
            shuffle_val=False,
            val_max_samples=None,
            train_time_selection=FULL_LENGTH,
            test_time_selection=FULL_LENGTH,
            time_index_dir=None,
            prewarm_cache=False,
        )

    # 若 TRAIN.h5 句柄未释放，Windows 下删除文件会抛出 PermissionError
    train_path.unlink()
    assert not train_path.exists()


def test_missing_dataset_file_raises_file_not_found(tmp_path: Path) -> None:
    """验证目录中缺少对应 .h5 文件时明确抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        FeatureDataset(root_path=tmp_path, flag="TEST", time_selection=FULL_LENGTH, time_index_dir=None)


def test_open_world_multitab_infers_num_tabs_across_all_rows_and_h5_is_picklable(tmp_path: Path) -> None:
    """验证开集多标签（首行全 0 监控标签）能正确推导 num_tabs，且 H5 数据集支持多进程 pickle 懒打开。"""
    X = np.ones((3, 10, 1), dtype=np.float32)
    # 首行 0 个激活监控标签（开集背景样本），后续行有 2 个激活标签
    y = np.array([[0, 0, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int64)
    _write_h5_split(tmp_path / "TEST.h5", X, y, np.full(3, 9))

    with FeatureDataset(root_path=tmp_path, flag="TEST", time_selection=FULL_LENGTH, time_index_dir=None) as dataset:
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
    _write_h5_split(tmp_path / "TEST.h5", X, y, np.full(3, 7))

    with FeatureDataset(root_path=tmp_path, flag="TEST", time_selection=FULL_LENGTH, time_index_dir=None) as dataset:
        assert dataset.metadata.num_class == 3
        assert dataset.metadata.num_tabs == 1
        assert dataset.metadata.is_multitab is False
        _, label, _ = dataset[1]
        assert label.ndim == 0
        assert label.item() == 2


@pytest.mark.parametrize(
    ("data_type", "sample_shape", "expected_seq_len", "expected_channels"),
    [
        ("MTAF", (16, 2), 16, 2),
        ("HolmesTAF", (3, 2, 16), 16, 3),
    ],
)
def test_nd_layout_adapters_metadata_mask_eval_train_loader_and_build_model_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_type: str,
    sample_shape: tuple[int, ...],
    expected_seq_len: int,
    expected_channels: int,
) -> None:
    """参数化验证 MTAF(3D) 与 HolmesTAF(4D) 布局元数据、last_indexs 掩码、不丢尾批与 feature_shape 注入。"""
    import torch.nn as nn

    import engine.config as engine_config

    X = np.arange(5 * int(np.prod(sample_shape)), dtype=np.float32).reshape((5, *sample_shape))
    y = np.array([0, 1, 2, 0, 1], dtype=np.int64)
    last_indexs = np.array([0, 3, 15, 7, 10], dtype=np.int64)
    for split in ("TRAIN", "VALID", "TEST"):
        _write_h5_split(tmp_path / f"{split}.h5", X, y, last_indexs)

    assert data_type in DATASET_REGISTRY
    with FeatureDataBundle(
        root_path=tmp_path,
        data_type=data_type,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        include_train=False,
        shuffle_val=False,
        val_max_samples=None,
        train_time_selection=FULL_LENGTH,
        test_time_selection=FULL_LENGTH,
        time_index_dir=None,
        prewarm_cache=False,
    ) as bundle:
        meta = bundle.metadata
        assert meta.feature_shape == sample_shape
        assert meta.seq_len == expected_seq_len
        assert meta.num_channels == expected_channels
        assert meta.num_class == 3

        # 验证单样本形状与 last_indexs 掩码对齐
        eval_train_loader = bundle.get_eval_train_loader()
        batches = list(eval_train_loader)
        assert sum(batch[0].shape[0] for batch in batches) == 5
        bx, _by, bmask = prepare_batch(torch.device("cpu"), batches[0])
        assert tuple(bx.shape) == (2, *sample_shape)
        assert bmask.shape == (2, expected_seq_len)
        assert bmask[0].sum().item() == 1
        assert bmask[1].sum().item() == 4

        # 验证 build_model 自动向声明 feature_shape 的模型注入该元数据字段
        class _FeatureShapeAwareModel(nn.Module):
            def __init__(self, num_class: int, feature_shape: tuple[int, ...]) -> None:
                super().__init__()
                self.num_class = num_class
                self.feature_shape = feature_shape
                self.dummy = nn.Linear(1, num_class)

        monkeypatch.setattr(engine_config, "get_model_class", lambda _name: _FeatureShapeAwareModel)
        built = engine_config.build_model("FakeND", meta)
        assert built.feature_shape == sample_shape
        assert built.num_class == 3


def test_nd_layout_dimension_mismatch_and_invalid_last_indexs_fail_fast(tmp_path: Path) -> None:
    """验证张量维度与注册布局不匹配或 last_indexs 越界时快速报错并释放 HDF5 文件句柄。"""
    X_3d = np.zeros((3, 12, 2), dtype=np.float32)
    y = np.array([0, 1, 2], dtype=np.int64)
    h5_3d = tmp_path / "TRAIN.h5"
    _write_h5_split(h5_3d, X_3d, y, np.full(3, 11))

    with pytest.raises(ValueError, match="4D"):
        FeatureDataset(
            root_path=tmp_path,
            flag="TRAIN",
            layout=DATASET_REGISTRY["HolmesTAF"],
            time_selection=FULL_LENGTH,
            time_index_dir=None,
        )
    # 句柄已正确关闭，删除文件不会在 Windows 下触发 PermissionError
    h5_3d.unlink()

    # last_indexs 越界（>= seq_len 或 < 0）均快速报错并释放句柄
    X_4d = np.zeros((3, 3, 2, 10), dtype=np.float32)
    h5_bad = tmp_path / "TEST.h5"
    _write_h5_split(h5_bad, X_4d, y, last_indexs=np.array([0, 10, 5], dtype=np.int64))
    with pytest.raises(ValueError, match="last_indexs"):
        FeatureDataset(
            root_path=tmp_path,
            flag="TEST",
            layout=DATASET_REGISTRY["HolmesTAF"],
            time_selection=FULL_LENGTH,
            time_index_dir=None,
        )
    h5_bad.unlink()


def test_eval_train_loader_keeps_tail_batch_in_training_mode(tmp_path: Path) -> None:
    """验证训练模式下 get_eval_train_loader 不丢尾批，与纯评估模式语义一致。"""
    X = np.zeros((5, 8, 1), dtype=np.float32)
    y = np.array([0, 1, 2, 0, 1], dtype=np.int64)
    for split in ("TRAIN", "VALID", "TEST"):
        _write_h5_split(tmp_path / f"{split}.h5", X, y, np.full(5, 7))

    with FeatureDataBundle(
        root_path=tmp_path,
        data_type="MTAF",
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        include_train=True,
        shuffle_val=False,
        val_max_samples=None,
        train_time_selection=FULL_LENGTH,
        test_time_selection=FULL_LENGTH,
        time_index_dir=None,
        prewarm_cache=False,
    ) as bundle:
        # 训练 loader 启用 drop_last=True -> 仅产出 2 个满批（4 个样本）
        assert bundle.train_loader is not None
        assert sum(batch[0].shape[0] for batch in bundle.train_loader) == 4
        # 评估准备用的训练 loader 必须覆盖全部 5 个样本（drop_last=False）
        eval_train_loader = bundle.get_eval_train_loader()
        assert eval_train_loader is not bundle.train_loader
        assert sum(batch[0].shape[0] for batch in eval_train_loader) == 5


def test_native_cache_mask_uses_native_last_indexs(tmp_path: Path) -> None:
    """原生 Model Feature Dataset 中 `last_indexs` 是 Observation End Time，Valid Extent 取自 `native_last_indexs`。"""
    X = np.zeros((2, 16, 1), dtype=np.float32)
    y = np.array([0, 1], dtype=np.int64)
    _write_h5_split(
        tmp_path / "TEST.h5",
        X,
        y,
        last_indexs=np.array([2.5, 9.75], dtype=np.float64),
        native_last_indexs=np.array([11, 15], dtype=np.int32),
    )

    with FeatureDataset(root_path=tmp_path, flag="TEST", time_selection=FULL_LENGTH, time_index_dir=None) as dataset:
        assert [int(dataset[i][2].sum()) for i in range(2)] == [12, 16]
        assert dataset[0][2][:12].all()


def test_float_last_indexs_without_native_is_rejected(tmp_path: Path) -> None:
    """缺少 `native_last_indexs` 时浮点 `last_indexs` 含义是秒，不得当作列下标。"""
    X = np.zeros((2, 16, 1), dtype=np.float32)
    y = np.array([0, 1], dtype=np.int64)
    _write_h5_split(tmp_path / "TEST.h5", X, y, last_indexs=np.array([2.5, 9.75]))

    with pytest.raises(ValueError, match="Observation End Time.*Valid Extent"):
        FeatureDataset(root_path=tmp_path, flag="TEST", time_selection=FULL_LENGTH, time_index_dir=None)


def test_missing_last_indexs_is_rejected(tmp_path: Path) -> None:
    """无任何 Valid Extent 字段时报错，不再把整条序列视为有效。"""
    X = np.zeros((2, 16, 1), dtype=np.float32)
    y = np.array([0, 1], dtype=np.int64)
    _write_h5_split(tmp_path / "TEST.h5", X, y)

    with pytest.raises(ValueError, match="Valid Extent.*Observation End Time"):
        FeatureDataset(root_path=tmp_path, flag="TEST", time_selection=FULL_LENGTH, time_index_dir=None)

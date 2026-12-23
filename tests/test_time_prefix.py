"""读取时按时间百分比截断（Exact Raw-Time Prefix Protocol）契约测试。

合成 ATOM18 缓存中的期望值全部按协议手工推算，不复用被测实现的计算方式。
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn
from conftest import write_atom18_split

import engine.config as engine_config
import run
from data_provider import FeatureDataBundle, FeatureDataset
from util.paths import resolve_project_paths

# 手工样例：(时间戳秒, 带符号长度)；20ms 分箱后依次落在列 0、0、2、2、2、5
TRACE = [
    (10.000, 100.0),
    (10.001, 100.0),
    (10.050, -600.0),
    (10.0501, -1500.0),
    (10.052, 600.0),
    (10.101, -100.0),
]
# p=50.5 时截止时间约为 10.0510：列 2 只可见两个入向包（600、1500 字节，间隔 0.1ms）
BOUNDARY_COUNTS = {3: 1, 5: 1, 9: 1, 14: 2, 15: 1, 16: 1, 17: 2}


def _expected_column(counts: dict[int, int]) -> np.ndarray:
    """把手工统计的通道计数转为 log1p 存储列。"""
    column = np.zeros(18, dtype=np.float32)
    for channel, count in counts.items():
        column[channel] = np.log1p(count)
    return column


def test_prefix_rebuilds_boundary_column_from_visible_packets(tmp_path: Path) -> None:
    """边界列只由截止时间内的包重算，更早的列沿用缓存，更晚的列清零。"""
    write_atom18_split(tmp_path / "TEST.h5", [TRACE])

    with FeatureDataset(root_path=tmp_path, flag="TEST", time_percent=50.5) as dataset:
        feature, _, mask = dataset[0]
    cached, _, _ = _read_full(tmp_path)

    x = feature.numpy()
    np.testing.assert_array_equal(x[:2], cached[:2])
    np.testing.assert_array_equal(x[2], _expected_column(BOUNDARY_COUNTS))
    assert not x[3:].any()
    assert int(mask.sum()) == 3 and mask[:3].all()


def test_prefix_output_does_not_depend_on_future_packets(tmp_path: Path) -> None:
    """可见部分相同而未来不同的两条 trace，截断结果逐位一致（零未来信息泄露）。"""
    other_future = [*TRACE[:4], (10.0515, 1400.0), (10.055, 50.0), (10.101, 900.0)]
    write_atom18_split(tmp_path / "TEST.h5", [TRACE, other_future], fills=[0.5, 0.5])

    with FeatureDataset(root_path=tmp_path, flag="TEST", time_percent=50.5) as dataset:
        first, second = dataset[0], dataset[1]

    np.testing.assert_array_equal(first[0].numpy(), second[0].numpy())
    np.testing.assert_array_equal(first[2].numpy(), second[2].numpy())


def test_cutoff_is_inclusive_and_relative_to_the_trace_duration(tmp_path: Path) -> None:
    """百分比相对首末包时长计算，时间戳恰好等于截止时间的包可见。"""
    write_atom18_split(tmp_path / "TEST.h5", [[(1.0, 100.0), (1.25, 100.0), (1.5, 100.0)]])

    with FeatureDataset(root_path=tmp_path, flag="TEST", time_percent=50) as dataset:
        _, _, mask = dataset[0]

    # 1.25s 相对首包 0.25s，落在第 12 列
    assert int(mask.sum()) == 13


def test_cutoff_beyond_capacity_keeps_the_cached_matrix(tmp_path: Path) -> None:
    """截止时间超出 ATOM18 容量（8192 列）时，缓存内的全部列本就可见。"""
    write_atom18_split(tmp_path / "TEST.h5", [[(0.0, 100.0), (100.0, 100.0), (200.0, 100.0), (400.0, 100.0)]])

    with FeatureDataset(root_path=tmp_path, flag="TEST", time_percent=50) as dataset:
        feature, _, mask = dataset[0]
    cached, _, _ = _read_full(tmp_path)

    np.testing.assert_array_equal(feature.numpy(), cached)
    assert int(mask.sum()) == 5001


def _read_full(root: Path, index: int = 0):
    """直接读取缓存中的完整样本。"""
    with h5py.File(root / "TEST.h5", "r") as handle:
        return handle["X"][index], int(handle["y"][index]), int(handle["last_indexs"][index])


def test_separate_time_index_matches_embedded_layout(tmp_path: Path) -> None:
    """无防御数据的逐包信息在独立索引目录，结果与内嵌存放一致。"""
    write_atom18_split(tmp_path / "embedded" / "TEST.h5", [TRACE, TRACE[2:]])
    write_atom18_split(
        tmp_path / "plain" / "TEST.h5",
        [TRACE, TRACE[2:]],
        time_index_path=tmp_path / "index" / "TEST.h5",
    )

    with (
        FeatureDataset(root_path=tmp_path / "embedded", flag="TEST", time_percent=50.5) as embedded,
        FeatureDataset(
            root_path=tmp_path / "plain",
            flag="TEST",
            time_percent=50.5,
            time_index_dir=tmp_path / "index",
        ) as separate,
    ):
        for i in range(2):
            np.testing.assert_array_equal(separate[i][0].numpy(), embedded[i][0].numpy())
            np.testing.assert_array_equal(separate[i][2].numpy(), embedded[i][2].numpy())


@pytest.mark.parametrize("time_percent", [None, 100])
def test_full_length_uses_the_cache_and_needs_no_packet_information(
    tmp_path: Path, time_percent: float | None
) -> None:
    """p=100 直接使用缓存特征，没有逐包信息也能读取。"""
    write_atom18_split(
        tmp_path / "TEST.h5", [TRACE], time_index_path=tmp_path / "index" / "TEST.h5"
    )

    with FeatureDataset(root_path=tmp_path, flag="TEST", time_percent=time_percent) as dataset:
        feature, _, mask = dataset[0]
    cached, _, _ = _read_full(tmp_path)

    np.testing.assert_array_equal(feature.numpy(), cached)
    assert int(mask.sum()) == 6


def test_truncation_without_packet_information_is_rejected(tmp_path: Path) -> None:
    """缺少逐包信息时报错，不退回按列截断。"""
    write_atom18_split(
        tmp_path / "TEST.h5", [TRACE], time_index_path=tmp_path / "index" / "TEST.h5"
    )

    with pytest.raises(ValueError, match="per-packet"):
        FeatureDataset(root_path=tmp_path, flag="TEST", time_percent=50)


def test_missing_time_index_file_is_reported(tmp_path: Path) -> None:
    """指定的索引目录缺少对应划分文件时报错。"""
    write_atom18_split(tmp_path / "TEST.h5", [TRACE])

    with pytest.raises(FileNotFoundError, match="index"):
        FeatureDataset(
            root_path=tmp_path, flag="TEST", time_percent=50, time_index_dir=tmp_path / "index"
        )


@pytest.mark.parametrize("field", ["y", "last_indexs", "source_trace_id"])
def test_time_index_from_another_split_is_rejected(tmp_path: Path, field: str) -> None:
    """独立索引与特征缓存逐行不对应时报错。"""
    index_path = tmp_path / "index" / "TEST.h5"
    write_atom18_split(tmp_path / "TEST.h5", [TRACE, TRACE], time_index_path=index_path)
    with h5py.File(index_path, "a") as handle:
        handle[field][1] = {"y": 0, "last_indexs": 7, "source_trace_id": "other"}[field]

    with pytest.raises(ValueError, match=field):
        FeatureDataset(
            root_path=tmp_path, flag="TEST", time_percent=50, time_index_dir=index_path.parent
        )


@pytest.mark.parametrize(
    ("target", "attribute"),
    [("representation_version", "atom18"), ("prefix_protocol", "per-packet")],
)
def test_truncation_rejects_unknown_representation_or_protocol(
    tmp_path: Path, target: str, attribute: str
) -> None:
    """不认识的特征表示或逐包协议一律报错，不套用 ATOM18 重建。"""
    write_atom18_split(tmp_path / "TEST.h5", [TRACE])
    with h5py.File(tmp_path / "TEST.h5", "a") as handle:
        handle.attrs[target] = "something-else"

    with pytest.raises(ValueError, match=attribute):
        FeatureDataset(root_path=tmp_path, flag="TEST", time_percent=50)


@pytest.mark.parametrize("time_percent", [0, -1, 100.5, float("nan")])
def test_time_percent_outside_range_is_rejected(tmp_path: Path, time_percent: float) -> None:
    """百分比必须落在 (0, 100]。"""
    write_atom18_split(tmp_path / "TEST.h5", [TRACE])

    with pytest.raises(ValueError, match="time_percent"):
        FeatureDataset(root_path=tmp_path, flag="TEST", time_percent=time_percent)


def test_truncated_reading_is_picklable_and_never_writes(tmp_path: Path) -> None:
    """已打开句柄的数据集可序列化给 worker；读取不新增也不改动任何文件。"""
    write_atom18_split(
        tmp_path / "TEST.h5", [TRACE], time_index_path=tmp_path / "index" / "TEST.h5"
    )
    snapshot = _file_stats(tmp_path)

    with FeatureDataset(
        root_path=tmp_path, flag="TEST", time_percent=50.5, time_index_dir=tmp_path / "index"
    ) as dataset:
        first = dataset[0]
        restored = pickle.loads(pickle.dumps(dataset))
        try:
            np.testing.assert_array_equal(restored[0][0].numpy(), first[0].numpy())
        finally:
            restored.close()

    assert _file_stats(tmp_path) == snapshot


def _file_stats(root: Path) -> dict[str, tuple[int, int]]:
    """记录目录内全部文件的大小与修改时间。"""
    return {
        str(path): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


def test_only_the_test_split_is_truncated(tmp_path: Path) -> None:
    """数据束只截断 TEST：训练、验证与评估准备用的 TRAIN 保持全长。"""
    for split in ("TRAIN", "VALID", "TEST"):
        write_atom18_split(tmp_path / f"{split}.h5", [TRACE, TRACE])

    with FeatureDataBundle(
        root_path=tmp_path,
        data_type="MTAF",
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        include_train=True,
        test_time_percent=50.5,
    ) as bundle:
        loaders = (bundle.train_loader, bundle.val_loader, bundle.get_eval_train_loader())
        for loader in loaders:
            assert loader is not None
            assert next(iter(loader))[2].sum(dim=1).tolist() == [6, 6]
        assert next(iter(bundle.test_loader))[2].sum(dim=1).tolist() == [3, 3]


class _MaskProbe(nn.Module):
    """记录每批 Valid Extent 长度的极小分类器。"""

    seen: list[int] = []

    def __init__(self, num_class: int) -> None:
        """按类别数构造单层线性分类器。"""
        super().__init__()
        self.proj = nn.Linear(18, num_class)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """记录有效长度后对时间维求和分类。"""
        assert padding_mask is not None
        _MaskProbe.seen += padding_mask.sum(dim=1).tolist()
        return self.proj(x.sum(dim=1))


def _cli_argv(tmp_path: Path, *extra: str) -> list[str]:
    """拼出指向 `tmp_path` 的统一 CLI 参数。"""
    return [
        "--model", "DF",
        "--dataset_id", "atom",
        "--data_root", str(tmp_path / "data"),
        "--checkpoint_root", str(tmp_path / "checkpoints"),
        "--output_root", str(tmp_path / "results"),
        "--device", "cpu",
        "--batch_size", "2",
        *extra,
    ]


def test_cli_percentage_evaluation_writes_its_own_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--test_time_percent` 评估截断后的 TEST，写 eval_p<百分比>.json 且不动训练报告。"""
    monkeypatch.setattr(engine_config, "get_model_class", lambda _name: _MaskProbe)
    write_atom18_split(
        tmp_path / "data" / "atom" / "TEST.h5",
        [TRACE, TRACE],
        time_index_path=tmp_path / "index" / "TEST.h5",
    )
    weights = tmp_path / "weights.pth"
    torch.save(_MaskProbe(2).state_dict(), weights)
    _MaskProbe.seen = []
    argv = _cli_argv(
        tmp_path,
        "--is_training", "False",
        "--pretrained_model", str(weights),
        "--time_index_dir", str(tmp_path / "index"),
    )
    workspace = run.build_workspace(
        run.build_parser().parse_args(argv),
        resolve_project_paths(
            checkpoint_root=str(tmp_path / "checkpoints"), output_root=str(tmp_path / "results")
        ),
        itr_idx=0,
    )
    workspace.checkpoint_dir.mkdir(parents=True)
    workspace.report_path.write_text("training report", encoding="utf-8")

    run.main([*argv, "--test_time_percent", "50.5"])
    run.main(argv)

    assert _MaskProbe.seen == [3, 3, 6, 6]
    for name, percent in (("eval_p50.5.json", 50.5), ("eval_p100.json", 100)):
        record = json.loads((workspace.checkpoint_dir / name).read_text(encoding="utf-8"))
        assert record["time_percent"] == percent
    assert workspace.report_path.read_text(encoding="utf-8") == "training report"


def test_training_run_rejects_a_truncated_test_percentage(tmp_path: Path) -> None:
    """训练报告只记录全长指标；按百分比评估须用纯评估模式。"""
    with pytest.raises(ValueError, match="is_training"):
        run.main(_cli_argv(tmp_path, "--is_training", "True", "--test_time_percent", "50"))

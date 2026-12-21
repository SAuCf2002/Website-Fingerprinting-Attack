"""统一网站指纹分类引擎（engine/ 接缝）契约与模型钩子测试。"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn

from data_provider.dataset import DatasetMetadata
from engine import Engine, EngineConfig
from util.checkpoint import load_checkpoint_state_dict
from util.paths import ProjectPaths


def _create_synthetic_df_dataset(
    dataset_dir: Path,
    *,
    splits: tuple[str, ...] = ("TRAIN", "VALID", "TEST"),
    num_samples: int = 6,
    seq_len: int = 5000,
    num_class: int = 3,
) -> None:
    """在临时目录中写入极小合成 DF 方向特征数据集（Model Feature Dataset）。"""
    rng = np.random.default_rng(7)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        X = rng.choice([-1.0, 1.0], size=(num_samples, seq_len, 1)).astype(np.float32)
        y = np.arange(num_samples, dtype=np.int64) % num_class
        last_indexs = np.full(num_samples, seq_len - 1, dtype=np.int64)
        with h5py.File(dataset_dir / f"{split}.h5", "w") as handle:
            handle.create_dataset("X", data=X)
            handle.create_dataset("y", data=y)
            handle.create_dataset("last_indexs", data=last_indexs)


def _make_test_config(dataset_root: Path, **overrides) -> EngineConfig:
    """在测试中显式组装完整 EngineConfig，按需覆盖关注的字段。"""
    params = dict(
        model="DF",
        dataset_root=dataset_root,
        data_type="MTAF",
        is_training=True,
        device="cpu",
        batch_size=2,
        num_workers=0,
        shuffle_val=False,
        max_samples=None,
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
        use_amp=False,
        dump_probs_path=None,
    )
    params.update(overrides)
    return EngineConfig(**params)


def test_df_engine_run_train_test_checkpoint_and_probs_loop(tmp_path: Path) -> None:
    """验证 Engine.run() 在极小合成数据上跑通训练、验证、测试、checkpoint 保存/strict重载、报告与概率导出。"""
    dataset_dir = tmp_path / "data" / "synthetic_df"
    _create_synthetic_df_dataset(dataset_dir, num_samples=6, seq_len=5000, num_class=3)

    paths = ProjectPaths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "checkpoints",
        output_root=tmp_path / "results",
    )
    dump_path = tmp_path / "probs" / "df_test_probs.npz"
    config = _make_test_config(dataset_dir, dump_probs_path=dump_path)

    setting = "DF_synth_unit_wd0.0_it1_0"
    ckpt_path = paths.checkpoint_root / setting / "checkpoint.pth"

    with Engine(config, paths) as engine:
        metrics = engine.run(setting)

        assert ckpt_path.is_file()
        assert (paths.checkpoint_root / setting / "test_results.txt").is_file()
        assert (paths.output_root / setting / "result_classification.txt").is_file()
        assert dump_path.is_file()

        assert "accuracy" in metrics and "f1" in metrics and "total_loss" in metrics
        saved_probs = np.load(dump_path)
        assert saved_probs["probs"].shape == (6, 3)
        assert saved_probs["labels"].shape == (6, 3)

        # 验证保存的权重可经 strict=True 无损重载
        state_dict = load_checkpoint_state_dict(ckpt_path, map_location="cpu")
        engine.model.load_state_dict(state_dict, strict=True)


def test_eval_only_mode_does_not_require_train_split(tmp_path: Path) -> None:
    """验证纯评估模式仅需 TEST 数据集，不再隐式加载 TRAIN 来推断维度元数据。"""
    dataset_dir = tmp_path / "data" / "test_only_df"
    _create_synthetic_df_dataset(dataset_dir, splits=("TEST",), num_samples=4, seq_len=5000, num_class=3)

    paths = ProjectPaths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "checkpoints",
        output_root=tmp_path / "results",
    )
    config = _make_test_config(dataset_dir, is_training=False)

    with Engine(config, paths) as engine:
        assert engine.metadata.num_class == 3
        assert engine.metadata.seq_len == 5000
        metrics = engine.test("DF_eval_only")
        assert 0.0 <= metrics["accuracy"] <= 1.0


def test_optional_model_hooks_are_delegated(tmp_path: Path) -> None:
    """验证模型实现可选钩子时，引擎正确委托自定义训练/评估损失、原型准备与 logits 映射。"""
    dataset_dir = tmp_path / "data" / "tiny_hooks"
    _create_synthetic_df_dataset(dataset_dir, num_samples=4, seq_len=16, num_class=2)

    hook_calls = {"train_loss": 0, "eval_loss": 0, "prepare_eval": 0, "predict_logits": 0}

    class HookedDummyModel(nn.Module):
        def __init__(self, metadata: DatasetMetadata) -> None:
            super().__init__()
            self.proj = nn.Linear(metadata.seq_len * metadata.num_channels, metadata.num_class)

        def forward(
            self,
            x: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del padding_mask
            main = self.proj(x.reshape(x.shape[0], -1))
            aux = main * 0.5
            return main, aux

        def compute_train_loss(
            self,
            outputs: tuple[torch.Tensor, torch.Tensor],
            labels: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del padding_mask
            hook_calls["train_loss"] += 1
            main, aux = outputs
            return nn.functional.cross_entropy(main, labels) + 0.5 * nn.functional.cross_entropy(aux, labels)

        def compute_eval_loss(
            self,
            outputs: tuple[torch.Tensor, torch.Tensor],
            labels: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del padding_mask
            hook_calls["eval_loss"] += 1
            return nn.functional.cross_entropy(outputs[0], labels)

        def prepare_eval(self, train_loader, device: torch.device) -> None:
            del train_loader, device
            hook_calls["prepare_eval"] += 1

        def predict_logits(self, outputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            hook_calls["predict_logits"] += 1
            return outputs[0]

    paths = ProjectPaths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "checkpoints",
        output_root=tmp_path / "results",
    )
    config = _make_test_config(dataset_dir, model="HookedDummy", learning_rate=1e-2)

    with Engine(config, paths, model_factory=HookedDummyModel) as engine:
        engine.run("hooked")

    assert hook_calls["train_loss"] > 0
    assert hook_calls["eval_loss"] > 0
    assert hook_calls["prepare_eval"] >= 2  # vali + test 各调用一次
    assert hook_calls["predict_logits"] > 0


def test_cuda_device_fails_fast_when_unavailable(tmp_path: Path) -> None:
    """验证默认/显式请求 cuda 且当前无可用 GPU 时直接报错，不静默降级到 CPU。"""
    if torch.cuda.is_available():
        pytest.skip("CUDA is available in this environment")

    dataset_dir = tmp_path / "data" / "no_cuda"
    _create_synthetic_df_dataset(dataset_dir, splits=("TEST",), num_samples=2, seq_len=5000, num_class=2)
    paths = ProjectPaths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "checkpoints",
        output_root=tmp_path / "results",
    )
    config = _make_test_config(dataset_dir, is_training=False, device="cuda")

    with pytest.raises(RuntimeError, match="CUDA"):
        Engine(config, paths)

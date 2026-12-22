"""通用前缀监督契约测试（K50 有效掩码采样损失、下采样对齐与 2D 在线前缀采样）。"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn

from data_provider.dataset import DatasetMetadata
from engine import (
    Engine,
    EngineConfig,
    TrainConfig,
    compute_masked_prefix_loss,
    downsample_padding_mask,
)
from engine.prefix_supervision import sample_batch_prefixes
import run as cli_run
from util.paths import ProjectPaths
from util.workspace import RunWorkspace


def _create_prefix_dataset(
    dataset_dir: Path,
    *,
    num_samples: int = 6,
    seq_len: int = 24,
    num_channels: int = 2,
    num_class: int = 3,
    last_indexs: list[int] | None = None,
) -> None:
    """在临时目录中写入含可变有效长度的合成 HDF5 Model Feature Dataset。"""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    for split in ("TRAIN", "VALID", "TEST"):
        X = rng.normal(size=(num_samples, seq_len, num_channels)).astype(np.float32)
        y = np.arange(num_samples, dtype=np.int64) % num_class
        if last_indexs is None:
            ends = np.full(num_samples, seq_len - 1, dtype=np.int64)
        else:
            ends = np.asarray(last_indexs, dtype=np.int64)
        with h5py.File(dataset_dir / f"{split}.h5", "w") as handle:
            handle.create_dataset("X", data=X)
            handle.create_dataset("y", data=y)
            handle.create_dataset("last_indexs", data=ends)


def _make_train_config(**overrides) -> TrainConfig:
    """在测试中显式组装完整 `TrainConfig`，按需覆盖待测训练超参。

    参数：
        **overrides: 需要覆盖的 `TrainConfig` 字段键值。

    返回：
        TrainConfig: 不可变训练配置实例。
    """
    params = dict(
        train_epochs=1,
        learning_rate=1e-2,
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
    params.update(overrides)
    return TrainConfig(**params)


def _make_paths(tmp_path: Path) -> ProjectPaths:
    """在临时目录下构造隔离的 `ProjectPaths` 三级根目录。

    参数：
        tmp_path (Path): pytest 提供的临时目录。

    返回：
        ProjectPaths: 指向临时子目录的路径配置对象。
    """
    return ProjectPaths(
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "checkpoints",
        output_root=tmp_path / "results",
    )


def test_downsample_padding_mask_divisible_nondivisible_and_guards() -> None:
    """验证输入掩码下采样对齐在整除、非整除、全空行及非法参数上的契约。"""
    # 整除：2700 -> 450（CountMamba 典型 6x 下采样），前 13 步有效 -> ceil(13/6)=3 步有效
    mask_2700 = torch.zeros((2, 2700), dtype=torch.bool)
    mask_2700[0, :13] = True
    # 第 2 行全空
    down_450 = downsample_padding_mask(mask_2700, 450)
    assert down_450.shape == (2, 450)
    assert down_450.dtype == torch.bool
    assert down_450[0, :3].all() and not down_450[0, 3:].any()
    assert not down_450[1].any()

    # 非整除：10 -> 4
    mask_10 = torch.zeros((1, 10), dtype=torch.bool)
    mask_10[0, :3] = True
    down_4 = downsample_padding_mask(mask_10, 4)
    assert down_4.shape == (1, 4)
    assert down_4[0, :2].all() and not down_4[0, 2:].any()

    # 等长原样保留
    assert torch.equal(downsample_padding_mask(mask_10, 10), mask_10)

    with pytest.raises(ValueError, match="2D"):
        downsample_padding_mask(torch.ones(4, dtype=torch.bool), 2)
    with pytest.raises(ValueError, match="target_len"):
        downsample_padding_mask(mask_10, 0)


def test_k50_prefix_loss_zero_padding_leakage_and_nan_isolation() -> None:
    """验证 padding 位置即便含 NaN/极端值也绝不泄露至损失或梯度，且有效位正确回传梯度。"""
    torch.manual_seed(0)
    outputs = torch.randn(3, 12, 4)
    # 在 padding 位置注入 NaN 与极大值，验证完全不会被索引进入损失计算
    outputs[0, 4:] = float("nan")
    outputs[1, 1:] = 1e9
    outputs[2, :] = float("nan")  # 全空样本：应被安全跳过，梯度全 0
    outputs.requires_grad_(True)

    valid_mask = torch.zeros((3, 12), dtype=torch.bool)
    valid_mask[0, :4] = True
    valid_mask[1, :1] = True
    # valid_mask[2] 全 False

    labels = torch.tensor([1, 3, 0], dtype=torch.long)
    loss = compute_masked_prefix_loss(outputs, labels, valid_mask, num_samples=50)
    assert torch.isfinite(loss)
    loss.backward()

    assert outputs.grad is not None
    # 所有 padding 位梯度必须严格为 0（而非 NaN）
    assert torch.equal(outputs.grad[~valid_mask], torch.zeros_like(outputs.grad[~valid_mask]))
    # 所有被采样的有效位梯度有限且非零（因 valid_count <= 50，全部有效位均参与监督）
    assert torch.isfinite(outputs.grad[valid_mask]).all()
    assert (outputs.grad[0, :4].abs().sum(dim=-1) > 0).all()
    assert (outputs.grad[1, :1].abs().sum(dim=-1) > 0).all()


def test_k50_prefix_loss_samples_at_most_k_without_replacement() -> None:
    """验证当有效长度大于 num_samples 时每样本最多采样 K 个不重复位置并回传梯度。"""
    torch.manual_seed(42)
    outputs = torch.randn(2, 80, 5, requires_grad=True)
    valid_mask = torch.zeros((2, 80), dtype=torch.bool)
    valid_mask[0, :70] = True
    valid_mask[1, :12] = True  # 不足 K=50，应全量安全截断为 12 个位置

    labels = torch.tensor([[0], [4]], dtype=torch.long)
    loss = compute_masked_prefix_loss(
        outputs,
        labels,
        valid_mask,
        num_samples=50,
        label_smoothing=0.1,
    )
    loss.backward()

    grad_nonzero_0 = outputs.grad[0].abs().sum(dim=-1) > 0
    grad_nonzero_1 = outputs.grad[1].abs().sum(dim=-1) > 0
    assert int(grad_nonzero_0.sum().item()) == 50
    assert not grad_nonzero_0[70:].any()
    assert int(grad_nonzero_1.sum().item()) == 12
    assert not grad_nonzero_1[12:].any()


def test_k50_prefix_loss_multitab_and_all_empty_guard() -> None:
    """验证多标签模式下的 K50 损失计算及全空批次报错保护。"""
    outputs = torch.randn(2, 10, 4, requires_grad=True)
    valid_mask = torch.zeros((2, 10), dtype=torch.bool)
    valid_mask[0, :3] = True
    valid_mask[1, :5] = True
    labels = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=torch.float32)

    loss = compute_masked_prefix_loss(
        outputs,
        labels,
        valid_mask,
        num_samples=2,
        num_tabs=2,
        label_smoothing=0.05,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert int((outputs.grad[0].abs().sum(dim=-1) > 0).sum().item()) == 2
    assert int((outputs.grad[1].abs().sum(dim=-1) > 0).sum().item()) == 2

    empty_mask = torch.zeros((2, 10), dtype=torch.bool)
    with pytest.raises(ValueError, match="no True positions"):
        compute_masked_prefix_loss(outputs.detach(), labels, empty_mask, num_samples=2, num_tabs=2)


def test_sample_batch_prefixes_contract_and_immutability() -> None:
    """验证在线前缀采样严格受限于原有效掩码、防 NaN 污染、兼容非连续 mask 且不原地修改源张量。"""
    torch.manual_seed(7)
    batch_x = torch.ones((4, 16, 2), dtype=torch.float32)
    # 在 padding 位置注入 NaN，验证 torch.where 隔离不发生 NaN 传播
    batch_x[1, 8:] = float("nan")
    batch_x[2, 1:] = float("inf")
    batch_x[3, :] = float("nan")
    batch_x_orig = batch_x.clone()
    padding_mask = torch.zeros((4, 16), dtype=torch.bool)
    padding_mask[0, :16] = True
    padding_mask[1, :8] = True
    padding_mask[2, :1] = True  # 边界长度 1
    # padding_mask[3] 全 False（边界长度 0）

    masked_x, prefix_mask = sample_batch_prefixes(batch_x, padding_mask, min_prefix_len=4)

    # 源张量未被原地修改（equal_nan=True 处理测试注入的 NaN）
    assert torch.equal(batch_x_orig[padding_mask], batch_x[padding_mask])
    assert torch.isnan(batch_x[3]).all()
    # 新掩码严格为原有效掩码子集
    assert not (prefix_mask & ~padding_mask).any()
    # 有效长度满足下限与上限约束
    assert 4 <= int(prefix_mask[0].sum().item()) <= 16
    assert 4 <= int(prefix_mask[1].sum().item()) <= 8
    assert int(prefix_mask[2].sum().item()) == 1
    assert int(prefix_mask[3].sum().item()) == 0
    # 被截断与 padding 位置特征全部置零且全张量有限
    assert torch.isfinite(masked_x).all()
    assert torch.equal(masked_x[~prefix_mask], torch.zeros_like(masked_x[~prefix_mask]))
    assert torch.equal(masked_x[prefix_mask], batch_x[prefix_mask])

    # 验证非连续 mask（含前导 False）仍严格满足 min_prefix_len 下界
    non_contig_x = torch.ones((1, 10, 1), dtype=torch.float32)
    non_contig_mask = torch.tensor([[False, False, True, False, True, True, True, False, True, False]])
    _, nc_prefix_mask = sample_batch_prefixes(non_contig_x, non_contig_mask, min_prefix_len=3)
    assert not (nc_prefix_mask & ~non_contig_mask).any()
    assert 3 <= int(nc_prefix_mask.sum().item()) <= 5

    # 验证默认 min_prefix_len=1 可正常工作，非法参数快速报错
    _, min1_mask = sample_batch_prefixes(batch_x[:1], padding_mask[:1], min_prefix_len=1)
    assert 1 <= int(min1_mask.sum().item()) <= 16
    with pytest.raises(ValueError, match="min_prefix_len"):
        sample_batch_prefixes(batch_x[:1], padding_mask[:1], min_prefix_len=0)


def test_engine_integrates_3d_prefix_models_and_optional_2d_prefix_sampling(tmp_path: Path) -> None:
    """验证合成 3D（feature_mask 与 padding_mask 下采样两类适配器）及 2D 在线前缀采样端到端契约。"""
    dataset_dir = tmp_path / "data" / "prefix_synth"
    _create_prefix_dataset(
        dataset_dir,
        num_samples=6,
        seq_len=24,
        num_channels=2,
        num_class=3,
        last_indexs=[23, 15, 9, 4, 20, 12],
    )
    paths = _make_paths(tmp_path)

    # 适配器 A：模拟 CountMambaCNN 自带 output-level feature_mask 的 3D 钩子模型
    class DummyFeatureMask3DModel(nn.Module):
        def __init__(self, metadata: DatasetMetadata) -> None:
            super().__init__()
            self.proj = nn.Linear(metadata.num_channels, metadata.num_class)
            self._last_feature_mask: torch.Tensor | None = None

        def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
            # 4x 下采样输出：(B, L/4, C)
            pooled = x.reshape(x.shape[0], 6, 4, x.shape[2]).mean(dim=2)
            logits_3d = self.proj(pooled)
            if self.training:
                assert padding_mask is not None
                self._last_feature_mask = downsample_padding_mask(padding_mask, logits_3d.shape[1])
                return logits_3d
            return logits_3d.mean(dim=1)

        def compute_train_loss(
            self,
            outputs: torch.Tensor,
            labels: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del padding_mask
            assert self._last_feature_mask is not None
            return compute_masked_prefix_loss(
                outputs,
                labels,
                self._last_feature_mask,
                num_samples=50,
            )

    cfg_3d = EngineConfig(
        model="Dummy3D",
        dataset_root=dataset_dir,
        data_type="MTAF",
        device="cpu",
        batch_size=2,
        num_workers=0,
        use_amp=False,
        train=_make_train_config(),
    )
    with Engine(cfg_3d, model_factory=DummyFeatureMask3DModel) as engine:
        before = engine.model.proj.weight.detach().clone()
        engine.run(RunWorkspace.for_setting(paths, "dummy_3d_feature_mask"))
        after = engine.model.proj.weight.detach().clone()
        assert not torch.equal(before, after)

    # 适配器 A2：模拟 CountMamba 在 compute_train_loss 中接收输入级 padding_mask 并下采样对齐
    class DummyPaddingMask3DModel(nn.Module):
        def __init__(self, metadata: DatasetMetadata) -> None:
            super().__init__()
            self.proj = nn.Linear(metadata.num_channels, metadata.num_class)
            self.hook_saw_padding_mask = False

        def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
            del padding_mask
            pooled = x.reshape(x.shape[0], 6, 4, x.shape[2]).mean(dim=2)
            logits_3d = self.proj(pooled)
            return logits_3d if self.training else logits_3d.mean(dim=1)

        def compute_train_loss(
            self,
            outputs: torch.Tensor,
            labels: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            assert padding_mask is not None
            self.hook_saw_padding_mask = True
            down_mask = downsample_padding_mask(padding_mask, outputs.shape[1])
            return compute_masked_prefix_loss(outputs, labels, down_mask, num_samples=50)

    with Engine(cfg_3d, model_factory=DummyPaddingMask3DModel) as engine:
        before = engine.model.proj.weight.detach().clone()
        engine.run(RunWorkspace.for_setting(paths, "dummy_3d_padding_mask"))
        after = engine.model.proj.weight.detach().clone()
        assert engine.model.hook_saw_padding_mask
        assert not torch.equal(before, after)

    # 适配器 B：模拟 2D 模型在训练期开启/关闭在线前缀采样，且评估期绝不触发采样
    seen_train_lengths: list[int] = []
    seen_eval_lengths: list[int] = []

    class Dummy2DObserverModel(nn.Module):
        def __init__(self, metadata: DatasetMetadata) -> None:
            super().__init__()
            self.proj = nn.Linear(metadata.seq_len * metadata.num_channels, metadata.num_class)

        def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
            assert padding_mask is not None
            lengths = padding_mask.sum(dim=1).tolist()
            if self.training:
                seen_train_lengths.extend(lengths)
            else:
                seen_eval_lengths.extend(lengths)
            return self.proj(x.reshape(x.shape[0], -1))

    # 1) 默认关闭：训练期严格保留原始有效长度，不被修改
    cfg_default = EngineConfig(
        model="Dummy2D",
        dataset_root=dataset_dir,
        data_type="MTAF",
        device="cpu",
        batch_size=2,
        num_workers=0,
        use_amp=False,
        train=_make_train_config(prefix_sampling=False),
    )
    with Engine(cfg_default, model_factory=Dummy2DObserverModel) as engine:
        engine.run(RunWorkspace.for_setting(paths, "dummy_2d_default"))
    assert sorted(seen_train_lengths) == [5, 10, 13, 16, 21, 24]
    expected_eval = [5, 10, 13, 16, 21, 24] * 2  # vali + test 各一遍
    assert sorted(seen_eval_lengths) == sorted(expected_eval)

    # 2) 开启在线前缀采样：训练期出现截断前缀，但验证与测试期仍保持完整原始长度
    seen_train_lengths.clear()
    seen_eval_lengths.clear()
    torch.manual_seed(0)
    cfg_prefix = EngineConfig(
        model="Dummy2D",
        dataset_root=dataset_dir,
        data_type="MTAF",
        device="cpu",
        batch_size=2,
        num_workers=0,
        use_amp=False,
        train=_make_train_config(prefix_sampling=True, min_prefix_len=2),
    )
    with Engine(cfg_prefix, model_factory=Dummy2DObserverModel) as engine:
        engine.run(RunWorkspace.for_setting(paths, "dummy_2d_prefix_sampling"))
    assert all(length >= 2 for length in seen_train_lengths)
    assert sum(seen_train_lengths) < sum([5, 10, 13, 16, 21, 24])
    assert sorted(seen_eval_lengths) == sorted(expected_eval)


def test_cli_prefix_sampling_defaults_and_config_guard() -> None:
    """验证 CLI 是 prefix_sampling 默认值的单一事实来源，且非法配置与损失参数快速失败。"""
    args = cli_run.build_parser().parse_args(
        ["--model", "DF", "--dataset_id", "demo", "--is_training", "True"]
    )
    assert args.prefix_sampling is False
    assert args.min_prefix_len == 1

    with pytest.raises(ValueError, match="min_prefix_len"):
        _make_train_config(min_prefix_len=0)

    valid_3d = torch.zeros((2, 4, 3))
    valid_mask = torch.ones((2, 4), dtype=torch.bool)
    labels = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="3D"):
        compute_masked_prefix_loss(valid_3d[:, 0, :], labels, valid_mask)
    with pytest.raises(ValueError, match="match"):
        compute_masked_prefix_loss(valid_3d, labels, valid_mask[:, :2])
    with pytest.raises(ValueError, match="num_samples"):
        compute_masked_prefix_loss(valid_3d, labels, valid_mask, num_samples=0)
    with pytest.raises(ValueError, match="label_smoothing"):
        compute_masked_prefix_loss(valid_3d, labels, valid_mask, label_smoothing=1.0)

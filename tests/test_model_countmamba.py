"""CountMamba 延迟 CUDA 导入隔离、60-key 权重契约、K50 前缀监督与流式推理单元测试。"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from model import REGISTERED_MODELS, get_model_class
from util.checkpoint import load_checkpoint_state_dict

if TYPE_CHECKING:
    from model.CountMamba.model import Model as CountMambaModel


class _FakeMamba2Block(nn.Module):
    """纯 PyTorch 轻量替身块，精确保持 CountMamba Mamba2Block 全部 8 个权重键名与形状。"""

    def __init__(self, layer_idx: int, d_model: int = 256, headdim: int = 64) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = d_model
        self.d_state = 128
        self.d_conv = 4
        self.d_inner = 2 * d_model
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.nheads
        conv_dim = self.d_inner + 2 * self.d_state

        self.dt_bias = nn.Parameter(torch.zeros(self.nheads))
        self.A_log = nn.Parameter(torch.zeros(self.nheads))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)
        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            kernel_size=self.d_conv,
            groups=conv_dim,
            padding=self.d_conv - 1,
            bias=True,
        )
        self.norm = nn.LayerNorm(self.d_inner, elementwise_affine=True, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        zxbcdt = self.in_proj(u)
        hidden = self.norm(zxbcdt[..., : self.d_inner])
        return self.out_proj(hidden)

    def allocate_step_cache(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        return (torch.zeros(batch_size, 1, device=self.in_proj.weight.device),)

    def step(
        self,
        u_t: torch.Tensor,
        state: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        out = self.forward(u_t.unsqueeze(1)).squeeze(1)
        return out, state


def test_countmamba_lazy_import_isolated_without_mamba_ssm() -> None:
    """验证屏蔽 mamba_ssm 与 causal_conv1d 后仍可安全导入框架、DF 与 CountMamba 模块。"""
    assert "CountMamba" in REGISTERED_MODELS
    with patch.dict(sys.modules, {"mamba_ssm": None, "causal_conv1d": None}):
        mod = importlib.import_module("model.CountMamba")
        assert hasattr(mod, "Model")
        df_cls = get_model_class("DF")
        assert df_cls is not None
        cm_cls = get_model_class("CountMamba")
        assert cm_cls is mod.Model


def test_countmamba_state_dict_has_exact_60_keys_and_strict_roundtrip(tmp_path: Path) -> None:
    """验证 CountMamba 权重字典精确保持 60 个键名，且可经 strict=True 无损重载。"""
    model_cls = get_model_class("CountMamba")
    source = model_cls(
        num_class=95,
        seq_len=2700,
        num_channels=8,
        num_tabs=1,
        block_factory=_FakeMamba2Block,
    ).eval()
    sd = source.state_dict()
    assert len(sd) == 60
    assert sd["patch_embed.proj.weight"].shape == (256, 1, 8, 1)
    assert sd["pos_embed"].shape == (1, 451, 256)
    assert sd["fc.weight"].shape == (95, 256)
    assert sd["local_model.bn1.num_batches_tracked"].dtype == torch.int64

    ckpt_path = tmp_path / "countmamba.pth"
    torch.save(sd, ckpt_path)
    restored = model_cls(
        num_class=95,
        seq_len=2700,
        num_channels=8,
        num_tabs=1,
        block_factory=_FakeMamba2Block,
    ).eval()
    loaded = load_checkpoint_state_dict(ckpt_path, map_location="cpu")
    restored.load_state_dict(loaded, strict=True)

    probe = torch.randn(2, 60, 8)
    mask = torch.ones(2, 60, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(source(probe, mask), restored(probe, mask))


def test_countmamba_k50_prefix_loss_and_padding_isolation() -> None:
    """验证 CountMamba 经 ModelHooks 单向接入 K50 掩码损失，且模型零反向导入 engine。"""
    from engine.hooks import ModelHooks

    model_cls = get_model_class("CountMamba")
    model = model_cls(
        num_class=7,
        seq_len=120,
        num_channels=8,
        num_tabs=1,
        early_stage=True,
        block_factory=_FakeMamba2Block,
    )
    assert model.prefix_supervision_samples == 50
    assert not hasattr(model, "compute_train_loss")
    model.train()

    x = torch.randn(2, 120, 8)
    mask = torch.zeros(2, 120, dtype=torch.bool)
    mask[0, :36] = True
    mask[1, :72] = True
    labels = torch.tensor([1, 4], dtype=torch.long)

    outputs = model(x, mask)
    assert outputs.shape == (2, 20, 7)

    # 在无效输出时间步注入 NaN，校验经 ModelHooks（默认 padding 模式）计算 K50 损失仍有限且零泄露
    poisoned = outputs.detach().clone().requires_grad_(True)
    with torch.no_grad():
        poisoned[0, 6:] = float("nan")
        poisoned[1, 12:] = float("nan")
    hooks = ModelHooks(model, num_tabs=1, label_smoothing=0.1)
    loss = hooks.compute_train_loss(poisoned, labels, padding_mask=mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert poisoned.grad is not None
    assert torch.equal(poisoned.grad[0, 6:], torch.zeros_like(poisoned.grad[0, 6:]))
    assert torch.equal(poisoned.grad[1, 12:], torch.zeros_like(poisoned.grad[1, 12:]))


def test_countmamba_multitab_and_validation_errors() -> None:
    """验证多标签 LocalProfiling 分支及非法构造参数的防御性报错。"""
    model_cls = get_model_class("CountMamba")
    with pytest.raises(ValueError, match="divisible by 6"):
        model_cls(num_class=5, seq_len=100, block_factory=_FakeMamba2Block)
    with pytest.raises(ValueError, match="early-stage multi-label"):
        model_cls(num_class=5, seq_len=2700, num_tabs=2, early_stage=True, block_factory=_FakeMamba2Block)

    mt_model = cast(
        "CountMambaModel",
        model_cls(
            num_class=5,
            seq_len=2700,
            num_channels=8,
            num_tabs=2,
            early_stage=False,
            block_factory=_FakeMamba2Block,
        ).eval(),
    )
    x = torch.randn(2, 2700, 8)
    mask = torch.ones(2, 2700, dtype=torch.bool)
    with torch.no_grad():
        logits = mt_model(x, mask)
    assert logits.shape == (2, 5)
    with pytest.raises(RuntimeError, match="single-label"):
        mt_model.reset_step_cache()


def test_countmamba_single_label_streaming_step_outputs() -> None:
    """验证单标签 CountMamba 统一流式接口（stream_forward、逐列/分块 step、显式 Streaming State 与不变式）。"""
    model_cls = get_model_class("CountMamba")
    model = cast(
        "CountMambaModel",
        model_cls(
            num_class=5,
            seq_len=60,
            num_channels=8,
            num_tabs=1,
            block_factory=_FakeMamba2Block,
        ).eval(),
    )
    x = torch.randn(2, 24, 8)
    mask = torch.ones(2, 24, dtype=torch.bool)
    step_logits, step_confs, step_positions = model.stream_forward(x, mask)
    assert step_positions == [6, 12, 18, 24]
    assert len(step_logits) == 4
    assert all(item.shape == (2, 5) for item in step_logits)
    assert all(item.shape == (2,) for item in step_confs)

    # 有效长度为 6 的倍数时，stream_forward 末步 logits 应与 forward(x, mask) 数值等价
    with torch.no_grad():
        full_logits = model(x, mask)
    assert torch.allclose(step_logits[-1], full_logits, atol=1e-5)

    # mask 可省略（与 CountMambaCNN.stream_forward 接口一致）
    no_mask_logits, _, no_mask_positions = model.stream_forward(x)
    assert no_mask_positions == step_positions
    for expected, actual in zip(step_logits, no_mask_logits):
        assert torch.equal(expected, actual)

    # 逐列调用 step(x[:, t:t+1]) 应与 stream_forward() 产出完全一致
    model.reset_step_cache()
    manual_logits: list[torch.Tensor] = []
    manual_positions: list[int] = []
    for t in range(24):
        out_logits, _, out_pos = model.step(x[:, t : t + 1])
        manual_logits.extend(out_logits)
        manual_positions.extend(out_pos)
    assert manual_positions == step_positions
    for expected, actual in zip(step_logits, manual_logits):
        assert torch.equal(expected, actual)

    # 显式调用方持有 Streaming State 分块推进应与 stream_forward() 严格一致
    chunk1_logits, _, chunk1_pos, state = model.step(x[:, :12], return_state=True)
    chunk2_logits, _, chunk2_pos, state = model.step(x[:, 12:24], state=state, return_state=True)
    assert chunk1_pos + chunk2_pos == step_positions
    for expected, actual in zip(step_logits, chunk1_logits + chunk2_logits):
        assert torch.equal(expected, actual)

    # 混合长度批次下已结束样本尾部含 NaN 时不得污染历史累积特征，且冻结输出与单独流式一致
    mixed_x = x.clone()
    mixed_mask = torch.zeros(2, 24, dtype=torch.bool)
    mixed_mask[0, :12] = True
    mixed_mask[1, :18] = True
    mixed_x[0, 12:] = float("nan")
    mixed_x[1, 18:] = float("nan")
    mixed_logits, mixed_confs, mixed_pos = model.stream_forward(mixed_x, mixed_mask)
    assert mixed_pos == [6, 12, 18]
    assert all(torch.isfinite(item).all() for item in mixed_logits)
    assert all(torch.isfinite(item).all() for item in mixed_confs)
    # 样本 0 在第 12 列结束，第 18 列的冻结输出应与第 12 列严格一致
    assert torch.equal(mixed_logits[2][0], mixed_logits[1][0])

    # 非法调用契约校验
    with pytest.raises(ValueError, match="return_state=True"):
        # 故意构造重载外的非法组合，验证运行时校验
        model.step(x[:, :6], state=state)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="batch/device/dtype"):
        model.step(torch.randn(1, 6, 8), state=state, return_state=True)
    with pytest.raises(ValueError, match="batch/device/dtype"):
        model.step(torch.randn(2, 6, 8, dtype=torch.float64), state=state, return_state=True)
    with pytest.raises(ValueError, match="seq_len"):
        model.step(torch.randn(2, 40, 8), state=state, return_state=True)
    ended_mask = torch.tensor([[True, False, True, False, False, False], [True, True, True, True, True, True]])
    with pytest.raises(ValueError, match="resume"):
        model.step(x[:, :6], ended_mask, return_state=True)
    model.train()
    with pytest.raises(RuntimeError, match="eval mode"):
        model.step(x[:, :6])

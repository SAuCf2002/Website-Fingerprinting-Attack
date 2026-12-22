"""CountMambaCNN 延迟导入隔离、133/125-key 与 ATOM18/17 行不变式、因果 1/1 单测与 K50 校验。"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import REGISTERED_MODELS, get_model_class
from model.CountMambaCNN.attention import (
    CrossChannelAttention,
    PrefixAttentionState,
    PrefixOneCrossChannelAttention,
)
from model.CountMambaCNN.model import ParallelBlock, StreamState
from util.checkpoint import load_checkpoint_state_dict

if TYPE_CHECKING:
    from model.CountMambaCNN.model import Model as CountMambaCNNModel


class _FakeMamba3Block(nn.Module):
    """纯 PyTorch 因果 Mamba3 替身块，保持与真实 Mamba3 完全一致的 9 个权重键名。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.d_model = channels
        self.d_state = 128
        self.d_inner = 2 * channels
        self.headdim = 64
        self.nheads = self.d_inner // self.headdim
        self.num_rope_angles = self.d_state // 2
        d_in_proj = 2 * self.d_inner + 2 * self.d_state + 3 * self.nheads + self.num_rope_angles

        self.in_proj = nn.Linear(channels, d_in_proj, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads))
        self.B_bias = nn.Parameter(torch.ones(self.nheads, 1, self.d_state))
        self.C_bias = nn.Parameter(torch.ones(self.nheads, 1, self.d_state))
        self.B_norm = nn.LayerNorm(self.d_state, elementwise_affine=True, bias=False)
        self.C_norm = nn.LayerNorm(self.d_state, elementwise_affine=True, bias=False)
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = nn.LayerNorm(self.d_inner, elementwise_affine=True, bias=False)
        self.out_proj = nn.Linear(self.d_inner, channels, bias=False)

    def _compute(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        proj = self.in_proj(u)
        z, x, b_mat, c_mat = torch.split(
            proj[..., : 2 * self.d_inner + 2 * self.d_state],
            [self.d_inner, self.d_inner, self.d_state, self.d_state],
            dim=-1,
        )
        scale = (
            self.B_norm(b_mat + self.B_bias.mean()).mean(dim=-1, keepdim=True)
            + self.C_norm(c_mat + self.C_bias.mean()).mean(dim=-1, keepdim=True)
            + self.dt_bias.mean()
            + self.D.mean()
        ) * 0.1
        y = self.norm(F.silu(z) * x + scale)
        out = self.out_proj(y)
        return out, y

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._compute(u)

    def allocate_step_cache(self, batch_size: int) -> tuple[torch.Tensor]:
        return (torch.zeros(batch_size, 1, device=self.in_proj.weight.device),)

    def step(self, u_t: torch.Tensor, state: tuple[torch.Tensor]) -> tuple[torch.Tensor, tuple[torch.Tensor]]:
        out, _ = self._compute(u_t.unsqueeze(1))
        return out.squeeze(1), state


def _make_model(
    *,
    num_class: int = 95,
    seq_len: int = 128,
    wtcm_num_rows: int = 18,
    count_attention_pools: str | tuple[int, int] = "16,4",
    count_pre_ln: bool = False,
    dropout: float = 0.0,
    droppath: float = 0.0,
    early_stage: bool = True,
    prefix_mask_mode: str = "padding",
) -> CountMambaCNNModel:
    model_cls = get_model_class("CountMambaCNN")
    return cast(
        "CountMambaCNNModel",
        model_cls(
            num_class=num_class,
            seq_len=seq_len,
            wtcm_num_rows=wtcm_num_rows,
            count_attention_pools=count_attention_pools,
            count_pre_ln=count_pre_ln,
            dropout=dropout,
            droppath=droppath,
            early_stage=early_stage,
            prefix_mask_mode=prefix_mask_mode,
            mamba_factory=_FakeMamba3Block,
        ),
    )


def test_countmambacnn_lazy_import_isolated_without_mamba_or_triton() -> None:
    """验证屏蔽 mamba_ssm 与 triton 后仍可安全导入框架与 CountMambaCNN。"""
    assert "CountMambaCNN" in REGISTERED_MODELS
    with patch.dict(sys.modules, {"mamba_ssm": None, "triton": None}):
        mod = importlib.import_module("model.CountMambaCNN")
        assert hasattr(mod, "Model")
        assert get_model_class("CountMambaCNN") is mod.Model


@pytest.mark.parametrize(
    ("wtcm_num_rows", "count_pre_ln", "expected_keys"),
    [
        (18, True, 133),
        (18, False, 125),
        (17, True, 133),
        (17, False, 125),
    ],
)
def test_countmambacnn_key_counts_rows_and_dual_format_checkpoint_roundtrip(
    tmp_path: Path,
    wtcm_num_rows: int,
    count_pre_ln: bool,
    expected_keys: int,
) -> None:
    """验证 ATOM18/17 行与 pre_ln 组合的 133/125 key 不变式及封装 best.pt/纯 OrderedDict 直载。"""
    source = _make_model(
        seq_len=128,
        wtcm_num_rows=wtcm_num_rows,
        count_pre_ln=count_pre_ln,
    ).eval()
    sd = source.state_dict()
    assert len(sd) == expected_keys
    assert sd["patch_embed.proj.proj.weight"].shape == (256, 1, wtcm_num_rows, 1)
    assert "pos_embed" in sd

    wrapper_path = tmp_path / "best.pt"
    raw_path = tmp_path / "checkpoint.pth"
    torch.save({"model": sd, "config": {"epochs": 150}, "epoch": 1}, wrapper_path)
    torch.save(sd, raw_path)

    probe = torch.randn(2, 64, wtcm_num_rows)
    mask = torch.ones(2, 64, dtype=torch.bool)
    with torch.no_grad():
        expected = source(probe, mask)

    for ckpt in (wrapper_path, raw_path):
        restored = _make_model(
            seq_len=128,
            wtcm_num_rows=wtcm_num_rows,
            count_pre_ln=count_pre_ln,
        ).eval()
        restored.load_state_dict(load_checkpoint_state_dict(ckpt, map_location="cpu"), strict=True)
        with torch.no_grad():
            assert torch.equal(expected, restored(probe, mask))


def test_countmambacnn_causal_attention_prefix_and_step() -> None:
    """验证 1/1 因果跨通道注意力的整段前缀模式与 O(1) 增量 `step()` 数值一致。"""
    model = _make_model(seq_len=65, wtcm_num_rows=17, count_attention_pools="1,1").eval()
    stage0 = model.stages[0]
    assert isinstance(stage0, ParallelBlock)
    assert isinstance(stage0.crosschannelattention, PrefixOneCrossChannelAttention)
    attention = stage0.crosschannelattention.eval()
    x, y = torch.randn(1, 256, 7), torch.randn(1, 256, 7)
    with torch.no_grad():
        expected = attention(x, y)
        state = None
        for t in range(7):
            cnn, mamba, state = attention.step(x[..., t], y[..., t], state)
            torch.testing.assert_close(cnn, expected[0][..., t], atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(mamba, expected[1][..., t], atol=2e-6, rtol=2e-5)
            channel = attention.crosschannelattention_cnn
            avg = F.relu(x[..., : t + 1].mean(-1))
            maximum = F.relu(x[..., : t + 1].max(-1).values)
            torch.testing.assert_close(channel(x)[..., t], channel.compute_channel_weights(avg, maximum))
    assert state is not None
    assert isinstance(state[0], PrefixAttentionState)
    assert state[0].sum.shape == (1, 256)


def test_countmambacnn_causal_suffix_isolation_train_and_eval() -> None:
    """验证 1/1 因果模式下修改未来输入（col >= 33）绝不影响前两个发射步（8, 24）。"""
    model = _make_model(
        seq_len=65,
        wtcm_num_rows=17,
        count_attention_pools="1,1",
        dropout=0.1,
        droppath=0.2,
    )
    x = torch.randn(1, 65, 17)
    other = x.clone()
    other[:, 33:] = torch.randn_like(other[:, 33:]) * 10
    mask = torch.ones(1, 65, dtype=torch.bool)

    for training in (False, True):
        model.train(training)
        with torch.no_grad():
            torch.manual_seed(4)
            out_a = model(x, mask, return_per_step=True)
            torch.manual_seed(4)
            out_b = model(other, mask, return_per_step=True)
        torch.testing.assert_close(out_a[:, :2], out_b[:, :2], atol=0, rtol=0)


def test_countmambacnn_causal_all_stride_phases_forward_step_chunks() -> None:
    """验证 1/1 因果模式下整段前向、逐列 step 与任意分块 step 完全一致。"""
    model = _make_model(
        seq_len=65,
        wtcm_num_rows=17,
        count_attention_pools="1,1",
        count_pre_ln=True,
    ).eval()
    x = torch.randn(1, 57, 17)
    with torch.no_grad():
        model.reset_step_cache()
        outputs: list[torch.Tensor] = []
        positions: list[int] = []
        for t in range(57):
            logits, _, emitted = model.step(x[:, t : t + 1])
            outputs.extend(logits)
            positions.extend(emitted)
        assert positions == [8, 24, 40, 56]
        for idx, pos in enumerate(positions):
            expected = model(x[:, :pos], torch.ones(1, pos, dtype=torch.bool))
            torch.testing.assert_close(outputs[idx], expected, atol=1e-5, rtol=3e-5)

        model.reset_step_cache()
        chunk_outputs: list[torch.Tensor] = []
        chunk_positions: list[int] = []
        for start, end in ((0, 3), (3, 9), (9, 26), (26, 41), (41, 57)):
            logits, _, emitted = model.step(x[:, start:end])
            chunk_outputs.extend(logits)
            chunk_positions.extend(emitted)
        assert chunk_positions == positions
        torch.testing.assert_close(torch.stack(outputs), torch.stack(chunk_outputs), atol=0, rtol=0)


def test_countmambacnn_causal_variable_lengths_external_states_and_guards() -> None:
    """验证变长掩码冻结、外部 state 隔离、以及 warmup/eval/global-mode 防御性报错。"""
    model = _make_model(seq_len=65, wtcm_num_rows=17, count_attention_pools="1,1").eval()
    x = torch.randn(2, 49, 17)
    mask = torch.arange(49).unsqueeze(0) < torch.tensor([[9], [49]])

    with torch.no_grad():
        logits, _, positions, state = model.step(x, mask, return_state=True)
        assert isinstance(state, StreamState)
        assert state.columns == 49
        assert positions == [8, 24, 40]
        torch.testing.assert_close(logits[-1], model(x, mask), atol=1e-5, rtol=3e-5)
        for out in logits[1:]:
            torch.testing.assert_close(out[0], logits[0][0], atol=0, rtol=0)
        with pytest.raises(ValueError, match="resume"):
            model.step(torch.randn(2, 1, 17), state=state, return_state=True)

        assert model.step(torch.randn(1, 7, 17))[2] == []
        with pytest.raises(ValueError, match="at least 8"):
            model(torch.randn(1, 7, 17), torch.ones(1, 7, dtype=torch.bool))

    model.train()
    with pytest.raises(RuntimeError, match="eval"):
        model.step(torch.randn(1, 1, 17))

    global_model = _make_model(seq_len=65, wtcm_num_rows=17, count_attention_pools="16,4").eval()
    global_stage0 = global_model.stages[0]
    assert isinstance(global_stage0, ParallelBlock)
    assert isinstance(global_stage0.crosschannelattention, CrossChannelAttention)
    with pytest.raises(RuntimeError, match="1,1"):
        global_model.step(torch.randn(1, 8, 17))
    with pytest.raises(RuntimeError, match="non-causal"):
        global_stage0.crosschannelattention.step(
            torch.randn(1, 256),
            torch.randn(1, 256),
        )


def test_countmambacnn_causal_backward_and_k50_prefix_loss() -> None:
    """验证因果模式下 ModelHooks 强制使用 output_valid_mask，且 K50 反向传播所有参数获有限梯度。"""
    from engine.hooks import ModelHooks

    model = _make_model(
        seq_len=65,
        wtcm_num_rows=18,
        count_attention_pools="1,1",
        count_pre_ln=True,
    )
    assert model.prefix_supervision_samples == 50
    assert not hasattr(model, "compute_train_loss")
    model.train()

    # 长度 17：通用 padding 下采样为 (17+15)//16=2，而因果模式仅发射 1 步 (17//8+1)//2=1；
    # 即使 prefix_mask_mode="padding"，因果模式仍必须强制走 output_valid_mask 隔离第 2 槽位！
    x = torch.randn(2, 48, 18)
    mask = torch.zeros(2, 48, dtype=torch.bool)
    mask[0, :17] = True
    mask[1, :48] = True
    labels = torch.tensor([0, 3], dtype=torch.long)

    outputs = model(x, mask)
    assert outputs.shape == (2, 3, 95)

    hooks = ModelHooks(model, num_tabs=1, label_smoothing=0.05)
    poisoned = outputs.detach().clone().requires_grad_(True)
    with torch.no_grad():
        poisoned[0, 1:] = float("nan")
    loss_isolated = hooks.compute_train_loss(poisoned, labels, padding_mask=mask)
    assert torch.isfinite(loss_isolated)
    loss_isolated.backward()
    assert poisoned.grad is not None
    assert torch.equal(poisoned.grad[0, 1:], torch.zeros_like(poisoned.grad[0, 1:]))

    # 正常全链路反向传播
    loss = hooks.compute_train_loss(outputs, labels, padding_mask=mask)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [
        name for name, p in model.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all()
    ]
    assert missing == []


def test_prefix_mask_mode_encapsulated_in_countmambacnn_and_hook_fallback() -> None:
    """验证 prefix_mask_mode 收口在 CountMambaCNN 构造参数，且 ModelHooks 统一按 output_valid_mask 返回值回退。"""
    from engine.hooks import ModelHooks

    mask = torch.zeros(2, 48, dtype=torch.bool)
    mask[0, :17] = True
    mask[1, :48] = True

    # 1. CountMambaCNN 因果模式无论 prefix_mask_mode 为何均返回严格因果布尔掩码
    causal_pad = _make_model(seq_len=65, count_attention_pools="1,1", prefix_mask_mode="padding")
    causal_mask = causal_pad.output_valid_mask(mask, 3)
    assert causal_mask is not None
    assert causal_mask[0].tolist() == [True, False, False]

    # 2. CountMambaCNN 非因果模式：默认 padding 返回 None（委托引擎通用下采样），valid 返回显式掩码
    non_causal_pad = _make_model(seq_len=65, count_attention_pools="16,4", prefix_mask_mode="padding")
    assert non_causal_pad.output_valid_mask(mask, 3) is None

    non_causal_valid = _make_model(seq_len=65, count_attention_pools="16,4", prefix_mask_mode="valid")
    valid_mask = non_causal_valid.output_valid_mask(mask, 3)
    assert valid_mask is not None
    assert valid_mask[0].tolist() == [True, True, False]

    # 3. 非法 prefix_mask_mode 立即在模型构造期报 ValueError
    with pytest.raises(ValueError, match="prefix_mask_mode"):
        _make_model(seq_len=65, prefix_mask_mode="invalid")

    # 4. ModelHooks 仅依据 output_valid_mask 返回 Tensor 或 None 决策，不探测 model.causal
    class _ReturnNoneMaskModel(nn.Module):
        prefix_supervision_samples = 50

        def __init__(self, return_tensor: bool) -> None:
            super().__init__()
            self.return_tensor = return_tensor
            self.calls = 0

        def output_valid_mask(self, padding_mask: torch.Tensor, feature_count: int) -> torch.Tensor | None:
            self.calls += 1
            if not self.return_tensor:
                return None
            out = torch.zeros((padding_mask.shape[0], feature_count), dtype=torch.bool, device=padding_mask.device)
            out[:, 0] = True
            return out

    out = torch.randn(2, 4, 5, requires_grad=True)
    labels = torch.tensor([0, 1])
    in_mask = torch.ones(2, 16, dtype=torch.bool)

    probe_none = _ReturnNoneMaskModel(return_tensor=False)
    loss_none = ModelHooks(probe_none, num_tabs=1).compute_train_loss(out, labels, padding_mask=in_mask)
    assert probe_none.calls == 1
    assert torch.isfinite(loss_none)

    probe_tensor = _ReturnNoneMaskModel(return_tensor=True)
    out2 = out.detach().clone().requires_grad_(True)
    with torch.no_grad():
        out2[:, 1:] = float("nan")
    hooks_tensor = ModelHooks(probe_tensor, num_tabs=1)
    # 5. 验证 ModelHooks 在 __init__ 期一次性绑定钩子：后续移除模型属性不影响已绑定的钩子
    probe_tensor.output_valid_mask = None  # type: ignore[assignment]
    loss_tensor = hooks_tensor.compute_train_loss(out2, labels, padding_mask=in_mask)
    assert probe_tensor.calls == 1
    assert torch.isfinite(loss_tensor)


def test_countmambacnn_global_and_causal_weights_are_mutually_loadable() -> None:
    """验证 16/4 全局与 1/1 因果模型拥有完全一致的权重键结构，可 strict=True 互载。"""
    global_model = _make_model(seq_len=65, wtcm_num_rows=18, count_attention_pools="16,4", count_pre_ln=True)
    causal_model = _make_model(seq_len=65, wtcm_num_rows=18, count_attention_pools="1,1", count_pre_ln=True)
    causal_model.load_state_dict(global_model.state_dict(), strict=True)


def test_countmambacnn_training_resume_and_label_smoothing_forwarding(tmp_path: Path) -> None:
    """验证封装 best.pt 权重续训闭环与 ModelHooks label_smoothing 透传生效。"""
    from engine.hooks import ModelHooks

    torch.manual_seed(7)
    model = _make_model(seq_len=65, wtcm_num_rows=18, count_attention_pools="16,4", count_pre_ln=True)
    model.train()
    x = torch.randn(2, 48, 18)
    mask = torch.ones(2, 48, dtype=torch.bool)
    labels = torch.tensor([1, 2], dtype=torch.long)

    hooks_zero = ModelHooks(model, num_tabs=1, label_smoothing=0.0)
    hooks_smooth = ModelHooks(model, num_tabs=1, label_smoothing=0.2)
    outputs = model(x, mask)
    torch.manual_seed(11)
    loss_zero = hooks_zero.compute_train_loss(outputs, labels, padding_mask=mask)
    torch.manual_seed(11)
    loss_smooth = hooks_smooth.compute_train_loss(outputs, labels, padding_mask=mask)
    assert not torch.isclose(loss_zero, loss_smooth)

    # 保存封装格式 checkpoint，新建实例 strict=True 重载并继续 K50 反向更新
    ckpt_path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": {"epochs": 150}, "epoch": 5}, ckpt_path)

    resumed = _make_model(seq_len=65, wtcm_num_rows=18, count_attention_pools="16,4", count_pre_ln=True)
    resumed.load_state_dict(load_checkpoint_state_dict(ckpt_path, map_location="cpu"), strict=True)
    resumed.train()
    before = resumed.head.fc.weight.detach().clone()
    opt = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
    resumed_loss = hooks_smooth.compute_train_loss(resumed(x, mask), labels, padding_mask=mask)
    assert torch.isfinite(resumed_loss)
    opt.zero_grad()
    resumed_loss.backward()
    opt.step()
    assert not torch.equal(before, resumed.head.fc.weight)


def test_countmambacnn_stream_forward_requires_causal_pools_and_matches_step() -> None:
    """验证 CountMambaCNN.stream_forward 仅在 1,1 严格因果模式下允许进入且与 step 增量结果一致。"""
    global_model = _make_model(seq_len=65, wtcm_num_rows=18, count_attention_pools="16,4").eval()
    x = torch.randn(2, 24, 18)
    mask = torch.ones(2, 24, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="1,1"):
        global_model.stream_forward(x, mask)

    causal_model = _make_model(seq_len=65, wtcm_num_rows=18, count_attention_pools="1,1").eval()
    logits_a, confs_a, pos_a = causal_model.stream_forward(x, mask)
    causal_model.reset_step_cache()
    logits_b, confs_b, pos_b = causal_model.step(x, mask)
    assert pos_a == pos_b == [8, 24]
    for la, lb in zip(logits_a, logits_b):
        assert torch.equal(la, lb)
    for ca, cb in zip(confs_a, confs_b):
        assert torch.equal(ca, cb)

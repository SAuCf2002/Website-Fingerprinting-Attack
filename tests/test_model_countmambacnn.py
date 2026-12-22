"""CountMambaCNN 延迟导入隔离、133/125-key 与 ATOM18/17 行不变式、因果 1/1 单测与 K50 校验。"""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import REGISTERED_MODELS, get_model_class
from model.CountMambaCNN.attention import PrefixAttentionState
from model.CountMambaCNN.model import StreamState
from util.checkpoint import load_checkpoint_state_dict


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
) -> nn.Module:
    model_cls = get_model_class("CountMambaCNN")
    return model_cls(
        num_class=num_class,
        seq_len=seq_len,
        wtcm_num_rows=wtcm_num_rows,
        count_attention_pools=count_attention_pools,
        count_pre_ln=count_pre_ln,
        dropout=dropout,
        droppath=droppath,
        early_stage=early_stage,
        mamba_factory=_FakeMamba3Block,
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
    attention = model.stages[0].crosschannelattention.eval()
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
            torch.testing.assert_close(channel(x)[..., t], channel.describe(avg, maximum))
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
        outputs, positions = [], []
        for t in range(57):
            logits, _, emitted = model.step(x[:, t : t + 1])
            outputs.extend(logits)
            positions.extend(emitted)
        assert positions == [8, 24, 40, 56]
        for idx, pos in enumerate(positions):
            expected = model(x[:, :pos], torch.ones(1, pos, dtype=torch.bool))
            torch.testing.assert_close(outputs[idx], expected, atol=1e-5, rtol=3e-5)

        model.reset_step_cache()
        chunk_outputs, chunk_positions = [], []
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
    with pytest.raises(RuntimeError, match="1,1"):
        global_model.step(torch.randn(1, 8, 17))
    with pytest.raises(RuntimeError, match="non-causal"):
        global_model.stages[0].crosschannelattention.step(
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

    hooks = ModelHooks(model, num_tabs=1, label_smoothing=0.05, prefix_mask_mode="padding")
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


def test_prefix_mask_mode_padding_default_and_valid_opt_in() -> None:
    """验证非因果模型默认使用 padding_mask 下采样，显式 prefix_mask_mode='valid' 时适配 output_valid_mask。"""
    import run as cli_run
    from engine.hooks import ModelHooks

    parsed_default = cli_run.build_parser().parse_args(
        ["--model", "CountMambaCNN", "--dataset_id", "SYN", "--is_training", "True"]
    )
    assert parsed_default.prefix_mask_mode == "padding"
    parsed_valid = cli_run.build_parser().parse_args(
        [
            "--model",
            "CountMambaCNN",
            "--dataset_id",
            "SYN",
            "--is_training",
            "True",
            "--prefix_mask_mode",
            "valid",
        ]
    )
    assert parsed_valid.prefix_mask_mode == "valid"

    class _CustomMaskModel(nn.Module):
        prefix_supervision_samples = 50
        causal = False

        def __init__(self) -> None:
            super().__init__()
            self.called = False

        def output_valid_mask(self, padding_mask: torch.Tensor, feature_count: int) -> torch.Tensor:
            self.called = True
            return torch.ones((padding_mask.shape[0], feature_count), dtype=torch.bool, device=padding_mask.device)

    probe = _CustomMaskModel()
    out = torch.randn(2, 4, 5)
    labels = torch.tensor([0, 1])
    mask = torch.ones(2, 16, dtype=torch.bool)

    ModelHooks(probe, num_tabs=1, prefix_mask_mode="padding").compute_train_loss(out, labels, padding_mask=mask)
    assert probe.called is False

    ModelHooks(probe, num_tabs=1, prefix_mask_mode="valid").compute_train_loss(out, labels, padding_mask=mask)
    assert probe.called is True


def test_models_have_zero_reverse_engine_imports() -> None:
    """守卫单向依赖约束：model/CountMamba 与 model/CountMambaCNN 源码中不得反向导入 engine。"""
    root = Path(__file__).resolve().parent.parent / "model"
    for pkg in ("CountMamba", "CountMambaCNN"):
        for py_file in (root / pkg).glob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            assert "from engine" not in source and "import engine" not in source, (
                f"{py_file} must not reverse-import engine"
            )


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

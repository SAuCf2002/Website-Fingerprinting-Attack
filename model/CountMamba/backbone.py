"""CountMamba 的 Mamba2 状态空间块（延迟导入 `mamba_ssm` / `causal-conv1d` / Triton 内核）。

模块顶层仅依赖标准 PyTorch，确保无 GPU 或未安装 `mamba_ssm` 的环境可安全导入
`model.CountMamba` 及其他纯 PyTorch 模型。
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _import_mamba2_ops() -> tuple[Any, Any]:
    """延迟导入 Mamba2 所需的 Triton `RMSNormGated` 与 `mamba_split_conv1d_scan_combined`。

    使用时机：
        仅在真正实例化或前向调用 `Mamba2Block` 时触发，避免阻塞无 GPU 环境导入。

    参数：
        无

    返回：
        tuple[Any, Any]: `(RMSNormGated, mamba_split_conv1d_scan_combined)` 二元组。
    """
    try:
        from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
        from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined
    except ImportError as exc:
        raise ImportError(
            "CountMamba requires 'mamba_ssm' (and its Triton/causal-conv1d runtime) "
            "to instantiate or run Mamba2Block on CUDA."
        ) from exc
    return RMSNormGated, mamba_split_conv1d_scan_combined


class Mamba2Block(nn.Module):
    """基于 `mamba_ssm` SSD 内核的单层 Mamba2 块（支持整段 `forward` 与逐 patch `step`）。

    使用时机：
        由 `CountMamba.Model` 堆叠 `depth` 层（默认 3 层）构成序列建模主干。
        保留与旧版权重完全一致的参数名（`in_proj`、`conv1d`、`dt_bias`、`A_log`、`D`、`norm`、`out_proj`）。
    """

    def __init__(
        self,
        layer_idx: int,
        d_model: int = 256,
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        chunk_size: int = 256,
    ) -> None:
        """初始化 Mamba2 块参数并延迟加载 `RMSNormGated`。

        参数：
            layer_idx (int): 当前层索引（从 0 开始）。
            d_model (int): 模型隐藏维度，默认 `256`。
            d_state (int): SSM 状态维度，默认 `128`。
            d_conv (int): 局部深度可分离 1D 卷积核宽度，默认 `4`。
            expand (int): 内部通道扩展倍数，默认 `2`。
            headdim (int): 每个注意力/SSM 头维度，默认 `64`。
            chunk_size (int): SSD 分块扫描块大小，默认 `256`。

        返回：
            None
        """
        super().__init__()
        rms_norm_gated, _ = _import_mamba2_ops()

        self.layer_idx = layer_idx
        self.d_model = d_model
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        self.chunk_size = chunk_size

        d_in_proj = 2 * self.d_inner + 2 * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)

        conv_dim = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=True,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
        )
        self.act = nn.SiLU()

        # dt 初始化为 log-uniform [0.001, 0.1]，保持与原论文一致
        dt = torch.exp(
            torch.rand(self.nheads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        dt = torch.clamp(dt, min=0.0001)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        setattr(self.dt_bias, "_no_weight_decay", True)

        a_init = torch.empty(self.nheads, dtype=torch.float32).uniform_(1.0, 1.1)
        self.A_log = nn.Parameter(torch.log(a_init).float())
        setattr(self.A_log, "_no_weight_decay", True)

        self.D = nn.Parameter(torch.ones(self.nheads))
        setattr(self.D, "_no_weight_decay", True)

        self.norm = rms_norm_gated(
            self.d_inner,
            eps=1e-5,
            norm_before_gate=False,
            group_size=self.d_inner,
        )
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """执行融合 Triton SSD 扫描前向传播：`(B, L, d_model) -> (B, L, d_model)`。

        使用时机：
            训练及整段评估时由 `CountMamba.Model.forward` 逐层调用。

        参数：
            u (torch.Tensor): 输入序列张量，形状 `(B, L, d_model)`。

        返回：
            torch.Tensor: 与输入同形状的 Mamba2 输出张量 `(B, L, d_model)`。
        """
        _, scan_fn = _import_mamba2_ops()
        zxbcdt = self.in_proj(u)
        a_neg = -torch.exp(self.A_log.float())
        return scan_fn(
            zxbcdt,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            self.dt_bias,
            a_neg,
            D=self.D,
            chunk_size=self.chunk_size,
            seq_idx=None,
            activation="silu",
            rmsnorm_weight=self.norm.weight,
            rmsnorm_eps=self.norm.eps,
            outproj_weight=self.out_proj.weight,
            outproj_bias=self.out_proj.bias,
            headdim=self.headdim,
            ngroups=1,
            norm_before_gate=False,
        )

    def allocate_step_cache(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """分配单步递推所需的 `(conv_state, ssm_state)` 缓存。

        使用时机：
            流式推理首个 patch 到达时由 `CountMamba.Model._step_column` 调用。

        参数：
            batch_size (int): 当前批次大小。

        返回：
            tuple[torch.Tensor, torch.Tensor]: `(conv_state, ssm_state)` 二元组。
        """
        device = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype
        conv_dim = self.d_inner + 2 * self.d_state
        conv_state = torch.zeros(batch_size, conv_dim, self.d_conv, device=device, dtype=dtype)
        ssm_state = torch.zeros(
            batch_size,
            self.nheads,
            self.headdim,
            self.d_state,
            device=device,
            dtype=dtype,
        )
        return (conv_state, ssm_state)

    def step(
        self,
        u_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """执行 SSD 单步递推并更新 `(conv_state, ssm_state)`。

        使用时机：
            流式推理时由 `CountMamba.Model._step_column` 按 patch 逐层调用。

        参数：
            u_t (torch.Tensor): 当前 patch 特征，形状 `(B, d_model)`。
            state (tuple[torch.Tensor, torch.Tensor]): 上一步缓存的 `(conv_state, ssm_state)`。

        返回：
            tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
                `(当前步输出 (B, d_model), 更新后的 state)`。
        """
        conv_state, ssm_state = state
        dtype = u_t.dtype

        zxbcdt = self.in_proj(u_t)
        z, xbc, dt = torch.split(
            zxbcdt,
            [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads],
            dim=-1,
        )

        # 滚动因果卷积窗口并做逐通道点积
        conv_state = torch.roll(conv_state, shifts=-1, dims=-1)
        conv_state[:, :, -1] = xbc
        xbc = torch.sum(conv_state * self.conv1d.weight.squeeze(1), dim=-1)
        if self.conv1d.bias is not None:
            xbc = xbc + self.conv1d.bias
        xbc = self.act(xbc).to(dtype=dtype)

        x, b_mat, c_mat = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], dim=-1)
        a_neg = -torch.exp(self.A_log.float())

        dt = F.softplus(dt + self.dt_bias.to(dtype=dt.dtype))
        d_a = torch.exp(dt * a_neg)
        x = x.reshape(x.shape[0], self.nheads, self.headdim)
        dbx = torch.einsum("bh,bn,bhp->bhpn", dt, b_mat, x)

        ssm_state = ssm_state * d_a.unsqueeze(-1).unsqueeze(-1) + dbx
        y = torch.einsum("bhpn,bn->bhp", ssm_state.to(dtype), c_mat)
        y = y + self.D.to(dtype).unsqueeze(-1) * x
        y = y.reshape(y.shape[0], self.d_inner)
        y = self.norm(y, z)
        out = self.out_proj(y)
        return out, (conv_state, ssm_state)

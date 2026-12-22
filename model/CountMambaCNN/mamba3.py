"""CountMambaCNN 的 Mamba3 SISO 状态空间块（延迟导入 `mamba_ssm` 与 `triton` 内核）。

模块顶层仅依赖标准 PyTorch，确保无 GPU 或未安装 `mamba_ssm` / `triton` 的环境
可安全导入 `model.CountMambaCNN` 及其他纯 PyTorch 模型。
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _import_mamba3_ops() -> tuple[Any, Any, Any | None]:
    """延迟导入 Mamba3 所需的 `RMSNormGated`、`mamba3_siso_combined` 与可选 MIMO 内核。

    使用时机：
        仅在真正实例化或前向调用 `Mamba3` 时触发，避免阻塞无 GPU 环境导入。

    参数：
        无

    返回：
        tuple[Any, Any, Any | None]: `(RMSNormGated, mamba3_siso_combined, mamba3_mimo_combined)`。
    """
    try:
        from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
        from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined
    except ImportError as exc:
        raise ImportError(
            "CountMambaCNN requires 'mamba_ssm' and 'triton' (Mamba3 SISO kernels) "
            "to instantiate or run Mamba3 on CUDA."
        ) from exc

    try:
        from mamba_ssm.ops.tilelang.mamba3.mamba3_mimo import mamba3_mimo as mamba3_mimo_combined
    except ImportError:
        mamba3_mimo_combined = None
    return RMSNormGated, mamba3_siso_combined, mamba3_mimo_combined


class Mamba3(nn.Module):
    """基于 Triton `mamba3_siso_combined` 内核的 Mamba3 状态空间块。

    使用时机：
        由 `ParallelBlock` 堆叠 2 层（全模型共 4 层 SISO），保持与旧版权重完全一致的键名
        （`in_proj`、`dt_bias`、`B_bias`、`C_bias`、`B_norm`、`C_norm`、`D`、`norm`、`out_proj`）。
    """

    def __init__(
        self,
        d_model: int,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        d_state: int = 128,
        A_floor: float = 1e-4,
        is_outproj_norm: bool = False,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        rope_fraction: float = 0.5,
        is_mimo: bool = False,
        mimo_rank: int = 4,
        chunk_size: int = 64,
        use_D: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """初始化 Mamba3 参数并延迟加载 Triton `RMSNormGated`。

        参数：
            d_model (int): 输入/输出隐藏维度。
            expand (int): 内部扩展倍数，默认 `2`。
            headdim (int): 单头维度，默认 `64`。
            ngroups (int): B/C 分组数，默认 `1`。
            d_state (int): 状态维度，默认 `128`。
            A_floor (float): 衰减系数下界，默认 `1e-4`。
            is_outproj_norm (bool): 是否在 `out_proj` 前执行门控 RMSNorm。
            dt_min (float): `dt` 初始化下界。
            dt_max (float): `dt` 初始化上界。
            dt_init_floor (float): `dt` 最小截断值。
            rope_fraction (float): RoPE 旋转维度占比（`0.5` 或 `1.0`）。
            is_mimo (bool): 是否启用 MIMO 模式（CountMambaCNN 固定为 `False`）。
            mimo_rank (int): MIMO 秩（SISO 下强制置 `1`）。
            chunk_size (int): 分块扫描块大小，默认 `64`。
            use_D (bool): 是否启用可学习跳跃参数 `D`。
            device (torch.device | str | None): 参数创建设备。
            dtype (torch.dtype | None): 参数创建数据类型。

        返回：
            None
        """
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        rms_norm_gated, _, mamba3_mimo_combined = _import_mamba3_ops()

        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.headdim = headdim
        self.chunk_size = chunk_size
        self.A_floor = A_floor
        self.is_outproj_norm = is_outproj_norm
        self.is_mimo = is_mimo
        self.mimo_rank = mimo_rank if is_mimo else 1

        if self.is_mimo and mamba3_mimo_combined is None:
            raise ImportError("Mamba3 MIMO mode requires TileLang kernels.")

        self.d_inner = int(self.expand * self.d_model)
        if self.d_inner % self.headdim != 0:
            raise ValueError(f"d_inner ({self.d_inner}) must be divisible by headdim ({self.headdim}).")
        self.nheads = self.d_inner // self.headdim
        self.num_bc_heads = ngroups

        if rope_fraction not in (0.5, 1.0):
            raise ValueError(f"rope_fraction must be 0.5 or 1.0, got {rope_fraction}.")
        self.rotary_dim_divisor = int(2 / rope_fraction)
        self.split_tensor_size = int(d_state * rope_fraction)
        if self.split_tensor_size % 2 != 0:
            self.split_tensor_size -= 1
        self.num_rope_angles = self.split_tensor_size // 2
        if self.num_rope_angles <= 0:
            raise ValueError(f"num_rope_angles must be > 0, got {self.num_rope_angles}.")

        d_in_proj = (
            2 * self.d_inner
            + 2 * self.d_state * self.num_bc_heads * self.mimo_rank
            + 3 * self.nheads
            + self.num_rope_angles
        )
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False, **factory_kwargs)

        dt = torch.exp(
            torch.rand(self.nheads, device=device, dtype=torch.float32) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        dt_bias = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(dt_bias, requires_grad=True)
        self.dt_bias._no_weight_decay = True

        self.B_bias = nn.Parameter(
            1 + torch.zeros((self.nheads, self.mimo_rank, self.d_state), dtype=torch.float32, device=device),
            requires_grad=True,
        )
        self.C_bias = nn.Parameter(
            1 + torch.zeros((self.nheads, self.mimo_rank, self.d_state), dtype=torch.float32, device=device),
            requires_grad=True,
        )

        self.B_norm = rms_norm_gated(self.d_state, eps=1e-5, **factory_kwargs)
        self.C_norm = rms_norm_gated(self.d_state, eps=1e-5, **factory_kwargs)

        if self.is_mimo:
            self.mimo_x = nn.Parameter(
                torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device) / self.mimo_rank,
                requires_grad=True,
            )
            self.mimo_z = nn.Parameter(
                torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device),
                requires_grad=True,
            )
            self.mimo_o = nn.Parameter(
                torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device) / self.mimo_rank,
                requires_grad=True,
            )

        if use_D:
            self.D = nn.Parameter(torch.ones(self.nheads, device=device))
            self.D._no_weight_decay = True
        else:
            self.register_buffer("D", torch.zeros(self.nheads, device=device))

        if self.is_outproj_norm:
            self.norm = rms_norm_gated(
                self.d_inner,
                eps=1e-5,
                norm_before_gate=True,
                group_size=self.headdim,
                **factory_kwargs,
            )

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False, **factory_kwargs)

    def _project_inputs(
        self,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """投影并拆分 Mamba3 SISO 所需的输入张量。"""
        zxbc = self.in_proj(u)
        bc_size = self.d_state * self.num_bc_heads * self.mimo_rank
        z, x, b_mat, c_mat, dd_dt, dd_a, trap, angles = torch.split(
            zxbc,
            [
                self.d_inner,
                self.d_inner,
                bc_size,
                bc_size,
                self.nheads,
                self.nheads,
                self.nheads,
                self.num_rope_angles,
            ],
            dim=-1,
        )
        batch, length = u.shape[0], u.shape[1]
        z = z.reshape(batch, length, self.nheads, self.headdim)
        x = x.reshape(batch, length, self.nheads, self.headdim)
        b_mat = b_mat.reshape(batch, length, self.mimo_rank, self.num_bc_heads, self.d_state)
        c_mat = c_mat.reshape(batch, length, self.mimo_rank, self.num_bc_heads, self.d_state)
        trap = trap.transpose(1, 2)

        a_val = torch.clamp(-F.softplus(dd_a.to(torch.float32)), max=-self.A_floor)
        dt = F.softplus(dd_dt + self.dt_bias)
        adt = (a_val * dt).transpose(1, 2)
        dt = dt.transpose(1, 2)
        angles = angles.unsqueeze(-2).expand(-1, -1, self.nheads, -1).to(torch.float32)

        b_mat = self.B_norm(b_mat)
        c_mat = self.C_norm(c_mat)
        return z, x, b_mat, c_mat, adt, dt, trap, angles

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """执行整段 Mamba3 SISO 扫描：`(B, L, d_model) -> (out, ssm_y)`。

        使用时机：
            由 `ParallelBlock.forward` 调用。

        参数：
            u (torch.Tensor): 输入序列张量，形状 `(B, L, d_model)`。

        返回：
            tuple[torch.Tensor, torch.Tensor]: `(out, ssm_y)` 二元组，形状均为 `(B, L, d_model)` / `(B, L, d_inner)`。
        """
        _, siso_fn, _ = _import_mamba3_ops()
        z, x, b_mat, c_mat, adt, dt, trap, angles = self._project_inputs(u)

        y = siso_fn(
            Q=c_mat.squeeze(2),
            K=b_mat.squeeze(2),
            V=x,
            ADT=adt,
            DT=dt,
            Trap=trap,
            Q_bias=self.C_bias.squeeze(1),
            K_bias=self.B_bias.squeeze(1),
            Angles=angles,
            D=self.D,
            Z=z if not self.is_outproj_norm else None,
            chunk_size=self.chunk_size,
        )
        batch, length = y.shape[0], y.shape[1]
        y = y.reshape(batch, length, self.d_inner)
        if self.is_outproj_norm:
            y = self.norm(y, z.reshape(batch, length, self.d_inner))
        ssm_y = y.to(x.dtype)
        return self.out_proj(ssm_y), ssm_y

    def allocate_step_cache(
        self,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """分配 Mamba3 SISO 流式推理所需的四个持久状态张量。"""
        device = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype
        angle_dt_state = torch.zeros(
            (batch_size, self.nheads, self.num_rope_angles),
            device=device,
            dtype=torch.float32,
        )
        ssm_state = torch.zeros(
            (batch_size, self.nheads, self.headdim, self.d_state),
            device=device,
            dtype=torch.float32,
        )
        k_state = torch.zeros(
            (batch_size, 1, self.nheads, self.d_state),
            device=device,
            dtype=dtype,
        )
        v_state = torch.zeros(
            (batch_size, self.nheads, self.headdim),
            device=device,
            dtype=dtype,
        )
        return (angle_dt_state, ssm_state, k_state, v_state)

    def step(
        self,
        u_t: torch.Tensor,
        states: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """执行单步 Mamba3 SISO 递推并更新四个持久状态张量。"""
        _, siso_fn, _ = _import_mamba3_ops()
        angle_dt_state, ssm_state, k_state, v_state = states
        z, x, b_mat, c_mat, adt, dt, trap, angles = self._project_inputs(u_t.unsqueeze(1))

        y, last_angle, last_state, last_k, last_v, *_ = siso_fn(
            Q=c_mat.squeeze(2),
            K=b_mat.squeeze(2),
            V=x,
            ADT=adt,
            DT=dt,
            Trap=trap,
            Q_bias=self.C_bias.squeeze(1),
            K_bias=self.B_bias.squeeze(1),
            Angles=angles,
            D=self.D,
            Z=z if not self.is_outproj_norm else None,
            chunk_size=self.chunk_size,
            Input_States=(angle_dt_state, ssm_state, k_state.squeeze(1), v_state),
            return_final_states=True,
        )
        batch, length = y.shape[0], y.shape[1]
        y = y.reshape(batch, length, self.d_inner)
        if self.is_outproj_norm:
            y = self.norm(y, z.reshape(batch, length, self.d_inner))
        out = self.out_proj(y.to(x.dtype)).squeeze(1)
        return out, (last_angle, last_state, last_k.unsqueeze(1), last_v)

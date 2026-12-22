"""模型无关的通用前缀监督工具：3D 有效掩码 K50 无放回采样损失与 2D 样本级在线前缀采样。

设计说明：
- 保持 `engine.hooks.ClassificationLoss` 为纯 2D 模型无关默认损失，不重新引入 3D 维度嗅探；
- `downsample_padding_mask` 将输入级 `(B, L_in)` 有效掩码安全映射至输出级 `(B, L_out)`，
  确保纯 padding 窗口永不被标记为有效；
- `compute_masked_prefix_loss` 仅索引 `valid_mask == True` 的位置，按样本无放回采样至多
  `num_samples` 个有效位置并计算每样本均值损失，保证 padding 位置零泄露且零梯度回传；
- `sample_batch_prefixes` 在训练期按样本随机截断至有效前缀，同时更新 `padding_mask`
  与置零被截断特征，不修改 DataLoader 只读源张量。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def downsample_padding_mask(padding_mask: torch.Tensor, target_len: int) -> torch.Tensor:
    """将输入级布尔有效掩码 `(B, L_in)` 下采样对齐为输出序列长度 `(B, target_len)`。

    使用时机：
        当 3D 输出序列模型（如 `CountMamba`）仅持有输入级 `padding_mask` 而未自带
        `feature_mask` 时，在调用 `compute_masked_prefix_loss` 前先调用本函数对齐长度。

    参数：
        padding_mask (torch.Tensor): 布尔或可转布尔的 2D 有效掩码，形状 `(B, L_in)`，
            有效位置为 `True`，padding 位置为 `False`。
        target_len (int): 模型 3D 输出的时间步长度 `L_out`，必须 `>= 1`。

    返回：
        torch.Tensor: 与 `padding_mask` 同设备的 2D 布尔掩码，形状 `(B, target_len)`。
            若某输出步对应的输入窗口内包含至少一个有效位置则为 `True`，纯 padding 窗口为 `False`。
    """
    if padding_mask.ndim != 2:
        raise ValueError(f"padding_mask must be 2D (B, L_in), got shape {tuple(padding_mask.shape)}.")
    if target_len < 1:
        raise ValueError(f"target_len must be >= 1, got {target_len}.")

    mask_bool = padding_mask.bool()
    batch_size, src_len = mask_bool.shape
    if src_len == target_len:
        return mask_bool
    if src_len == 0:
        return torch.zeros((batch_size, target_len), dtype=torch.bool, device=mask_bool.device)

    # 整除时直接 reshape 求 any，避免浮点索引误差与额外内核开销
    if src_len % target_len == 0:
        stride = src_len // target_len
        return mask_bool.reshape(batch_size, target_len, stride).any(dim=-1)

    # 非整除时按 [floor(j * L_in / L_out), ceil((j + 1) * L_in / L_out)) 计算窗口前缀和
    prefix_counts = torch.zeros((batch_size, src_len + 1), dtype=torch.long, device=mask_bool.device)
    prefix_counts[:, 1:] = torch.cumsum(mask_bool.long(), dim=1)
    steps = torch.arange(target_len, device=mask_bool.device, dtype=torch.long)
    starts = (steps * src_len) // target_len
    ends = ((steps + 1) * src_len + target_len - 1) // target_len
    ends = torch.maximum(ends, starts + 1).clamp(max=src_len)
    return (prefix_counts[:, ends] - prefix_counts[:, starts]) > 0


def compute_masked_prefix_loss(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    num_samples: int = 50,
    num_tabs: int = 1,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """在 3D 序列 logits 上基于有效掩码按样本无放回采样至多 K 个位置并计算均值分类损失。

    使用时机：
        供 `CountMamba`、`CountMambaCNN` 及其他输出 `(B, L_out, C)` 的模型在
        `compute_train_loss(outputs, labels, padding_mask=...)` 钩子中调用。
        - 若模型自身产生输出级 `feature_mask`（如 `CountMambaCNN`），直接传入 `valid_mask=feature_mask`；
        - 若模型仅持有输入级 `padding_mask`（如 `CountMamba`），先经 `downsample_padding_mask` 对齐后再传入。

    参数：
        outputs (torch.Tensor): 3D 分类 logits 张量，形状 `(B, L_out, C)`。
        labels (torch.Tensor): 真实标签；单标签为 `(B,)` 或 `(B, 1)` 类别索引，
            多标签（`num_tabs > 1`）为 `(B, C)` 二值矩阵。
        valid_mask (torch.Tensor): 输出级布尔有效掩码，形状 `(B, L_out)`，有效位置为 `True`。
        num_samples (int): 每个样本最多无放回采样的有效位置数 `K`，必须 `>= 1`，默认 `50`。
        num_tabs (int): 标签页数量；`1` 表示单标签多分类，`> 1` 表示多标签分类，默认 `1`。
        label_smoothing (float): 标签平滑系数，范围 `[0.0, 1.0)`，默认 `0.0`。

    返回：
        torch.Tensor: 可反向传播的标量损失张量。仅索引 `valid_mask == True` 的位置，
            确保 padding 位置（即使包含 `NaN`/`Inf`）零泄露、梯度严格为 `0`。
    """
    if outputs.ndim != 3:
        raise ValueError(f"outputs must be 3D (B, L_out, C), got shape {tuple(outputs.shape)}.")
    if valid_mask.ndim != 2:
        raise ValueError(f"valid_mask must be 2D (B, L_out), got shape {tuple(valid_mask.shape)}.")
    if outputs.shape[:2] != valid_mask.shape:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} must match outputs[:2] "
            f"{tuple(outputs.shape[:2])}."
        )
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    if num_tabs < 1:
        raise ValueError(f"num_tabs must be >= 1, got {num_tabs}.")
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {label_smoothing}.")

    batch_size = int(outputs.shape[0])
    device = outputs.device
    mask_bool = valid_mask.to(device=device, dtype=torch.bool)
    target = labels.to(device=device)
    is_multitab = num_tabs > 1

    if is_multitab:
        if target.ndim != 2 or target.shape != (batch_size, outputs.shape[2]):
            raise ValueError(
                f"Multi-label targets must have shape ({batch_size}, {outputs.shape[2]}), "
                f"got {tuple(target.shape)}."
            )
        target_float = target.float()
        if label_smoothing > 0.0:
            # 将二值目标 0/1 向 0.5 收缩，与 ClassificationLoss 保持一致
            target_float = target_float * (1.0 - label_smoothing) + 0.5 * label_smoothing
    else:
        flat_target = target.long().reshape(-1)
        if flat_target.shape[0] != batch_size:
            raise ValueError(
                f"Single-label targets must contain {batch_size} entries, got {flat_target.shape[0]}."
            )

    sample_losses: list[torch.Tensor] = []
    for idx in range(batch_size):
        valid_indices = torch.nonzero(mask_bool[idx], as_tuple=False).reshape(-1)
        valid_count = int(valid_indices.numel())
        if valid_count == 0:
            # 单条样本无有效位时跳过，避免 padding 泄露进入损失或梯度
            continue

        if valid_count <= num_samples:
            selected = valid_indices
        else:
            perm = torch.randperm(valid_count, device=device)[:num_samples]
            selected = valid_indices[perm]

        # 仅按 selected gather 有效位置 logits，padding 位置完全不参与计算图
        selected_logits = outputs[idx, selected].float()
        if is_multitab:
            expanded_target = target_float[idx : idx + 1].expand(selected_logits.shape[0], -1)
            loss_i = F.multilabel_soft_margin_loss(selected_logits, expanded_target)
        else:
            expanded_target = flat_target[idx : idx + 1].expand(selected_logits.shape[0])
            loss_i = F.cross_entropy(selected_logits, expanded_target, label_smoothing=label_smoothing)
        sample_losses.append(loss_i)

    if not sample_losses:
        raise ValueError("valid_mask contains no True positions in the entire batch.")

    # 按样本等权求均值，避免超长样本在梯度贡献上压倒短前缀样本
    return torch.stack(sample_losses).mean()


def sample_batch_prefixes(
    batch_x: torch.Tensor,
    padding_mask: torch.Tensor,
    *,
    min_prefix_len: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在训练期对批次样本执行模型无关的随机有效前缀截断（不原地修改输入张量）。

    使用时机：
        由 `engine.train_loop.run_train_loop` 在 `train_config.prefix_sampling=True` 时统一触发，
        使标准 2D 模型（忽略 `padding_mask`）与感知掩码的序列模型均可复用同一在线前缀采样契约。
        验证与测试阶段绝不调用本函数。

    参数：
        batch_x (torch.Tensor): 输入特征批次张量，形状至少为 2D `(B, L, ...)`。
        padding_mask (torch.Tensor): 输入级布尔有效掩码，形状 `(B, L)`。
        min_prefix_len (int): 随机前缀采样的最小有效长度下限，必须 `>= 1`，默认 `1`。

    返回：
        tuple[torch.Tensor, torch.Tensor]:
            - `masked_x`: 与 `batch_x` 同形状同 dtype 的新张量，被截断位置已置零；
            - `prefix_mask`: 与 `padding_mask` 同形状的布尔掩码，严格为原 `padding_mask` 的子集。
    """
    if batch_x.ndim < 2:
        raise ValueError(f"batch_x must be at least 2D (B, L, ...), got shape {tuple(batch_x.shape)}.")
    if padding_mask.ndim != 2 or padding_mask.shape != batch_x.shape[:2]:
        raise ValueError(
            f"padding_mask shape {tuple(padding_mask.shape)} must match batch_x[:2] "
            f"{tuple(batch_x.shape[:2])}."
        )
    if min_prefix_len < 1:
        raise ValueError(f"min_prefix_len must be >= 1, got {min_prefix_len}.")

    device = batch_x.device
    mask_bool = padding_mask.to(device=device, dtype=torch.bool)
    batch_size, seq_len = mask_bool.shape
    valid_lens = mask_bool.sum(dim=1)

    # 下界不超过样本自身有效长度；有效长度为 0 或 1 的边界样本保持不变
    lower_bounds = torch.clamp(valid_lens, max=min_prefix_len)
    span = (valid_lens - lower_bounds + 1).clamp(min=1).float()
    offsets = torch.floor(torch.rand(batch_size, device=device) * span).long()
    cutoffs = torch.where(valid_lens > 1, lower_bounds + offsets, valid_lens)

    # 按累计有效位计数截取前 cutoffs 个有效位置，兼容非连续 mask 且绝不将 padding 翻转为 True
    valid_rank = torch.cumsum(mask_bool.long(), dim=1)
    prefix_mask = mask_bool & (valid_rank <= cutoffs.unsqueeze(1))

    expand_shape = (batch_size, seq_len) + (1,) * (batch_x.ndim - 2)
    # 使用 torch.where 而非乘 0，防止被截断/padding 位置中的 NaN 或 Inf 污染输出
    masked_x = torch.where(
        prefix_mask.reshape(expand_shape),
        batch_x,
        torch.zeros_like(batch_x),
    )
    return masked_x, prefix_mask

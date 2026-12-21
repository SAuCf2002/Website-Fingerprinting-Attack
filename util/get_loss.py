"""训练与评估损失计算助手：支持标准分类、多标签平滑与 3D 序列有效位 K50 前缀监督。"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _valid_only_temporal_loss(
    outputs: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    feature_mask: torch.Tensor,
    num_aug: int,
) -> torch.Tensor:
    """在 3D 逐时间步 logits 上，仅从 `feature_mask` 标记的有效位置无放回采样至多 `num_aug` 个位置计算损失。

    使用时机：
        内部辅助函数，由 `get_train_loss` 在传入 `feature_mask` 时调用（典型场景：CountMambaCNN 的有效前缀 K50 监督）。

    参数：
        outputs (torch.Tensor): 逐时间步模型输出 logits，形状 `(B, T, C)`。
        label (torch.Tensor): 样本级真实类别标签，形状 `(B,)` 或 `(B, 1)`。
        criterion (torch.nn.Module): 单标签分类损失函数（如 `CrossEntropyLoss`）。
        feature_mask (torch.Tensor): 布尔有效位置掩码，形状 `(B, T)`，True 表示有效前缀特征位。
        num_aug (int): 每条样本最多采样的有效时间步数 K（如 50）。

    返回：
        torch.Tensor: 在所有被采样的有效位置上汇总计算的标量损失张量。
            若形状不匹配或存在全无效样本，抛出 `ValueError`。
    """
    if outputs.dim() != 3 or feature_mask.shape != outputs.shape[:2]:
        raise ValueError("feature_mask must match 3D temporal logits shape (B, T).")

    valid = feature_mask.to(device=outputs.device, dtype=torch.bool)
    if not valid.any(dim=1).all():
        missing = torch.nonzero(~valid.any(dim=1), as_tuple=True)[0].tolist()
        raise ValueError(f"Samples {missing} have no valid feature positions.")

    count = min(int(num_aug), outputs.shape[1])
    # 为有效位赋 [0, 1) 随机分、无效位赋 2.0，取最小 topk 等价于优先从有效位无放回随机采样
    scores = torch.rand(valid.shape, device=outputs.device).masked_fill(~valid, 2.0)
    indices = scores.topk(count, dim=1, largest=False).indices
    # 当某样本有效位置总数 < count 时，selected 过滤掉补进来的无效位置，确保绝不监督 padding 位
    selected = valid.gather(1, indices)

    rows = torch.arange(outputs.shape[0], device=outputs.device).unsqueeze(1)
    selected_logits = outputs[rows, indices][selected]
    selected_labels = label.reshape(-1, 1).expand_as(indices)[selected]
    return criterion(selected_logits.float(), selected_labels.long())


def get_train_loss(
    outputs: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    num_tabs: int,
    args: Any,
    padding_mask: torch.Tensor | None = None,
    feature_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """统一计算单个训练批次的损失值。

    使用时机：
        训练主循环（`train()`）每次前向传播后调用，自动适配以下四种监督形态：
        1. 带 `feature_mask` 的 3D 序列 valid-only K50 前缀监督（如 CountMambaCNN）；
        2. 多标签任务（`num_tabs > 1`，可选手动平滑软标签）；
        3. 不带 `feature_mask` 的 3D 序列 `padding_mask` 下采样随机 K50 监督（如 CountMamba）；
        4. 标准 2D 单标签分类监督。

    参数：
        outputs (torch.Tensor): 模型前向输出，形状 `(B, C)` 或 `(B, T, C)`。
        label (torch.Tensor): 真实标签；单标签为 `(B,)`/`(B, 1)`，多标签为 `(B, C)`。
        criterion (torch.nn.Module): 由 `get_criterion` 创建的损失函数。
        num_tabs (int): 标签页数。
        args (Any): 参数对象，需包含 `num_aug`、`use_label_smoothing`、`label_smoothing`。
        padding_mask (torch.Tensor | None): 原始输入级填充掩码（1 有效 / 0 填充），3D 序列且无 `feature_mask` 时必填。
        feature_mask (torch.Tensor | None): 特征级有效位置布尔掩码 `(B, T)`，优先级高于 `padding_mask`。

    返回：
        torch.Tensor: 可反向传播的标量训练损失张量。
    """
    if feature_mask is not None:
        if num_tabs != 1:
            raise ValueError("Temporal feature_mask loss requires num_tabs == 1.")
        return _valid_only_temporal_loss(outputs, label, criterion, feature_mask, args.num_aug)

    if num_tabs > 1:
        if args.use_label_smoothing:
            # MultiLabelSoftMarginLoss 原生不含 smoothing 参数，此处将二值目标向 0.5 线性平滑
            label_smooth = label.float() * (1.0 - args.label_smoothing) + args.label_smoothing * 0.5
            return criterion(outputs, label_smooth)
        return criterion(outputs, label.float())

    if args.num_aug > 1 and outputs.dim() == 3:
        batch_size, seq_len, num_classes = outputs.shape
        if padding_mask is None:
            raise ValueError("3D temporal logits require padding_mask or feature_mask.")
        count = min(int(args.num_aug), seq_len)
        # 将输入级 padding_mask 通过自适应平均池化对齐到特征序列长度 seq_len
        mask_down = F.adaptive_avg_pool1d(padding_mask.float().unsqueeze(1), seq_len).squeeze(1)
        # 有效区间得分落在 [0, 1)，填充区间加罚项 +2.0 落在 [2, 3)，排序后优先采样有效位置
        noise = torch.rand(batch_size, seq_len, device=outputs.device) + (1.0 - mask_down) * 2.0
        index_keep = torch.argsort(noise, dim=1)[:, :count]
        outs_masked = torch.gather(
            outputs,
            dim=1,
            index=index_keep.unsqueeze(-1).expand(-1, -1, num_classes),
        )
        # 同一样本采出的 count 个时间步共享该样本的真实类别标签
        label_rep = label.reshape(batch_size, 1).expand(batch_size, count)
        return criterion(
            outs_masked.contiguous().view(-1, num_classes).float(),
            label_rep.contiguous().view(-1).long(),
        )

    # 使用 reshape(-1) 而非 squeeze(-1)，确保 batch_size == 1 时一维标签 (1,) 不会被压成 0 维标量
    return criterion(outputs.float(), label.long().reshape(-1))


def get_test_loss(
    output: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    num_tabs: int,
) -> torch.Tensor:
    """计算单个验证或测试批次的评估损失（不做时间步随机采样或标签平滑）。

    使用时机：
        验证循环（`vali()`）和测试循环（`test()`）中每个批次前向传播后调用。

    参数：
        output (torch.Tensor): 模型在 eval 模式下输出的 logits，形状 `(B, C)`。
        label (torch.Tensor): 真实标签；单标签为 `(B,)`/`(B, 1)`，多标签为 `(B, C)`。
        criterion (torch.nn.Module): 损失函数实例。
        num_tabs (int): 标签页数。

    返回：
        torch.Tensor: 当前批次的标量评估损失张量。
    """
    if num_tabs > 1:
        return criterion(output, label.float().to(output.device))
    return criterion(output, label.long().reshape(-1).to(output.device))

"""Training and evaluation loss helpers (standard, multi-tab, and valid-only K50 prefix)."""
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
    if outputs.dim() != 3 or feature_mask.shape != outputs.shape[:2]:
        raise ValueError("feature_mask must match 3D temporal logits shape (B, T).")

    valid = feature_mask.to(device=outputs.device, dtype=torch.bool)
    if not valid.any(dim=1).all():
        missing = torch.nonzero(~valid.any(dim=1), as_tuple=True)[0].tolist()
        raise ValueError(f"Samples {missing} have no valid feature positions.")

    count = min(int(num_aug), outputs.shape[1])
    scores = torch.rand(valid.shape, device=outputs.device).masked_fill(~valid, 2.0)
    indices = scores.topk(count, dim=1, largest=False).indices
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
    if feature_mask is not None:
        if num_tabs != 1:
            raise ValueError("Temporal feature_mask loss requires num_tabs == 1.")
        return _valid_only_temporal_loss(outputs, label, criterion, feature_mask, args.num_aug)

    if num_tabs > 1:
        if args.use_label_smoothing:
            label_smooth = label.float() * (1.0 - args.label_smoothing) + args.label_smoothing * 0.5
            return criterion(outputs, label_smooth)
        return criterion(outputs, label.float())

    if args.num_aug > 1 and outputs.dim() == 3:
        batch_size, seq_len, num_classes = outputs.shape
        if padding_mask is None:
            raise ValueError("3D temporal logits require padding_mask or feature_mask.")
        count = min(int(args.num_aug), seq_len)
        mask_down = F.adaptive_avg_pool1d(padding_mask.float().unsqueeze(1), seq_len).squeeze(1)
        noise = torch.rand(batch_size, seq_len, device=outputs.device) + (1.0 - mask_down) * 2.0
        index_keep = torch.argsort(noise, dim=1)[:, :count]
        outs_masked = torch.gather(
            outputs,
            dim=1,
            index=index_keep.unsqueeze(-1).expand(-1, -1, num_classes),
        )
        label_rep = label.reshape(batch_size, 1).expand(batch_size, count)
        return criterion(
            outs_masked.contiguous().view(-1, num_classes).float(),
            label_rep.contiguous().view(-1).long(),
        )

    return criterion(outputs.float(), label.long().reshape(-1))


def get_test_loss(
    output: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    num_tabs: int,
) -> torch.Tensor:
    if num_tabs > 1:
        return criterion(output, label.float().to(output.device))
    return criterion(output, label.long().reshape(-1).to(output.device))

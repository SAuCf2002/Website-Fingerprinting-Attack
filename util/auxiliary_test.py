"""Lightweight training diagnostics: progress, output stats, invalid-loss, zero-grad, GPU memory."""
from __future__ import annotations

import time
from typing import Any

import torch


def print_training_progress_perbatch(
    i: int,
    epoch: int,
    loss: torch.Tensor,
    train_epochs: int,
    train_steps: int,
    time_now: float,
    iter_count: int,
) -> tuple[float, int]:
    print(f"\titers: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}")
    speed = (time.time() - time_now) / max(iter_count, 1)
    left_time = speed * ((train_epochs - epoch) * train_steps - i)
    print(f"\tspeed: {speed:.4f}s/iter; left time: {left_time:.4f}s")
    return time.time(), 0


def print_output_distribution_perepoch(outputs: torch.Tensor, label: torch.Tensor, num_tabs: int) -> None:
    with torch.no_grad():
        probs = torch.sigmoid(outputs)
        if num_tabs > 1:
            print(
                f"[Diag] sigmoid_mean={probs.mean().item():.4f} "
                f"label_positive={label.float().mean().item():.4f} "
                f"std={outputs.std().item():.4f} "
                f"max={outputs.max().item():.4f} "
                f"min={outputs.min().item():.4f}"
            )
        else:
            print(
                f"[Diag] sigmoid_mean={probs.mean().item():.4f} "
                f"std={outputs.std().item():.4f} "
                f"max={outputs.max().item():.4f} "
                f"min={outputs.min().item():.4f}"
            )


def invalid_loss_perbatch(
    args: Any,
    epoch: int,
    batch_index: int,
    train_steps: int,
    invalid_batch_count: int,
) -> tuple[bool, int]:
    invalid_batch_count += 1
    invalid_batch_rate = invalid_batch_count / (batch_index + 1)
    if batch_index < 5 or batch_index % 50 == 0:
        print(
            f"[WARNING] epoch={epoch + 1} batch={batch_index + 1} invalid loss "
            f"(rate={invalid_batch_rate:.1%})"
        )
    if invalid_batch_rate > 0.5 and batch_index > train_steps / 2 and (epoch + 1) > args.warmup_epoch:
        print(f"[EarlyStopping] epoch={epoch + 1} invalid loss rate {invalid_batch_rate:.1%} > 50%; stopping.")
        return True, invalid_batch_count
    return False, invalid_batch_count


def zero_grad_perepoch(model: torch.nn.Module, epoch: int, batch_index: int) -> bool:
    embed_norms: list[torch.Tensor] = []
    backbone_norms: list[torch.Tensor] = []
    head_norms: list[torch.Tensor] = []
    other_norms: list[torch.Tensor] = []
    zero_grad_params = 0
    total_params = 0

    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        param_norm = p.grad.data.norm(2)
        total_params += 1
        if param_norm < 1e-12:
            zero_grad_params += 1

        if any(k in name for k in ("embedding", "patch_embed", "profiling", "local_model", "pos_embed", "stem", "posemb", "femb")) or name.startswith("first_layer."):
            embed_norms.append(param_norm)
        elif any(k in name for k in ("mamba", "stages", "blocks", "topm_mhsa", "encoder", "decoder", "extract")) or name.startswith(("features.", "feature_extraction.")):
            backbone_norms.append(param_norm)
        elif any(k in name for k in ("out_layer", "fc_norm", "fc.", "cls_token", "head", "attention")) or name.startswith(("mlp.", "classifier.", "MLP_att.")):
            head_norms.append(param_norm)
        else:
            other_norms.append(param_norm)

    def _l2(norms: list[torch.Tensor]) -> float:
        return torch.stack([n.pow(2) for n in norms]).sum().sqrt().item() if norms else 0.0

    embed_norm = _l2(embed_norms)
    backbone_norm = _l2(backbone_norms)
    head_norm = _l2(head_norms)
    other_norm = _l2(other_norms)
    total_norm = (embed_norm ** 2 + backbone_norm ** 2 + head_norm ** 2 + other_norm ** 2) ** 0.5
    zero_ratio = zero_grad_params / max(total_params, 1) * 100.0

    print(
        f"[Diag] epoch={epoch + 1} batch={batch_index + 1} "
        f"grad_norm total={total_norm:.4f} embed={embed_norm:.4f} "
        f"backbone={backbone_norm:.4f} head={head_norm:.4f} "
        f"zero_grad={zero_ratio:.1f}%"
    )
    if zero_ratio > 50.0:
        print(f"[EarlyStopping] epoch={epoch + 1} zero-grad ratio {zero_ratio:.1f}% > 50%; stopping.")
        return True
    return False


def print_gpu_memory_perepoch() -> None:
    if not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info()
    used = total - free
    print(f"[GPU] memory: {used / 1024**3:.2f} / {total / 1024**3:.2f} GiB")


def print_vali_stats_perbatch(i: int, loss: torch.Tensor, output: torch.Tensor) -> None:
    if i >= 3 and not torch.isnan(loss) and not torch.isinf(loss):
        return
    print(
        f"[Diag] val_batch={i + 1} loss={loss.item():.4f} "
        f"output=[{output.min().item():.4f}, {output.max().item():.4f}] "
        f"std={output.std().item():.4f} nan={torch.isnan(output).sum().item()}"
    )


def print_stage_stats_perepoch(x: torch.Tensor, stage_name: str, batch_index: int) -> None:
    n_nan = torch.isnan(x).sum().item()
    if batch_index != 0 and n_nan == 0:
        return
    with torch.no_grad():
        msg = (
            f"[Diag] {stage_name}: shape={tuple(x.shape)} "
            f"range=[{x.min().item():.4f}, {x.max().item():.4f}] mean={x.mean().item():.4f}"
        )
        if n_nan > 0:
            msg += f" nan={n_nan}/{x.numel()}"
        print(msg)

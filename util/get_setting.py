"""Experiment setting directory name generator."""
from __future__ import annotations

from typing import Any


def get_setting(args: Any, ii: int) -> str:
    """Build a deterministic setting identifier for checkpoints and result logs."""
    if args.model == "CountMambaCNN":
        pools = getattr(args, "count_attention_pools", "16,4")
        attention = "attn1-1_prefix" if pools == "1,1" else "attn16-4_global"
        if getattr(args, "count_pre_ln", False):
            attention += "_preln"
        # Preserve legacy architecture tag for existing CountMambaCNN checkpoint directory parity.
        return (
            f"{args.model}_{args.dataset_id}_{args.description}"
            f"_m3siso_on1_rf1_cs64_stem8_b2x2_{attention}"
            f"_do{args.dropout}_dp{args.droppath}"
            f"_ls{args.label_smoothing}_wd{args.weight_decay}"
            f"_it{args.itr}_{ii}"
        )

    if args.model == "Holmes":
        return (
            f"{args.model}_{args.dataset_id}_{args.description}"
            f"_wd{args.weight_decay}_it{args.itr}_{ii}"
        )

    return (
        f"{args.model}_{args.dataset_id}_{args.description}"
        f"_ls{args.label_smoothing}_wd{args.weight_decay}"
        f"_it{args.itr}_{ii}"
    )

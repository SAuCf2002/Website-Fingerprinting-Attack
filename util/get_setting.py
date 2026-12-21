"""实验运行目录名（setting）生成器，用于隔离不同模型与超参组合的权重和日志。"""
from __future__ import annotations

from typing import Any


def get_setting(args: Any, ii: int) -> str:
    """根据模型名、数据集标识、实验描述与关键超参拼装确定性的实验目录名。

    使用时机：
        统一入口（`run.py`）每次迭代（seed 循环）开始时调用，生成的 `setting` 字符串
        将作为 `checkpoints/<setting>/` 和 `results/<setting>/` 的子目录名。

    参数：
        args (Any): 命令行参数对象，需包含 `model`、`dataset_id`、`description`、`weight_decay`、`itr`；
            非 `Holmes` 模型还需包含 `label_smoothing`；
            `CountMambaCNN` 还需包含 `dropout`、`droppath`（以及可选的 `count_attention_pools`、`count_pre_ln`）。
        ii (int): 当前重复实验的迭代序号（从 0 开始，用于区分同配置下的多次随机种子运行）。

    返回：
        str: 确定性的实验目录名称字符串。
    """
    if args.model == "CountMambaCNN":
        pools = getattr(args, "count_attention_pools", "16,4")
        attention = "attn1-1_prefix" if pools == "1,1" else "attn16-4_global"
        if getattr(args, "count_pre_ln", False):
            attention += "_preln"
        # 保留历史 CountMambaCNN 架构标签段，确保与已有权重目录命名规则一致
        return (
            f"{args.model}_{args.dataset_id}_{args.description}"
            f"_m3siso_on1_rf1_cs64_stem8_b2x2_{attention}"
            f"_do{args.dropout}_dp{args.droppath}"
            f"_ls{args.label_smoothing}_wd{args.weight_decay}"
            f"_it{args.itr}_{ii}"
        )

    if args.model == "Holmes":
        # Holmes 使用 SupConLoss，不含 label_smoothing 超参
        return (
            f"{args.model}_{args.dataset_id}_{args.description}"
            f"_wd{args.weight_decay}_it{args.itr}_{ii}"
        )

    return (
        f"{args.model}_{args.dataset_id}_{args.description}"
        f"_ls{args.label_smoothing}_wd{args.weight_decay}"
        f"_it{args.itr}_{ii}"
    )

"""Website-Fingerprinting-Attack 统一训练与评估 CLI 入口。

职责：
1. 解析精简后的模型、数据、路径、优化器、学习率与评估参数（零 `_MC`/`Mamba3*`/`MambaPrint` 残留）；
2. 通过 `util.paths.resolve_project_paths` 执行三级路径解析（CLI > 环境变量 > 相对默认目录）；
3. 默认启用 CUDA GPU 加速配置（`cudnn.benchmark`、`allow_tf32`），不静默降级至 CPU；
4. 在多种子迭代循环内管理日志重定向、内联打印排序后的参数留痕、加载/保存权重，并驱动
   `exp.classification.ClassificationExperiment` 执行训练与测试。
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import random

import numpy as np
import torch

from data_provider.factory import DATASET_REGISTRY
from exp.classification import ClassificationExperiment, ExperimentConfig
from model import REGISTERED_MODELS
from util.checkpoint import resolve_checkpoint
from util.cli import str2bool
from util.paths import ProjectPaths, resolve_project_paths
from util.setting import get_setting
from util.tee import output_redirection, restore_output


def build_parser() -> argparse.ArgumentParser:
    """构建统一 CLI 参数解析器。

    使用时机：
        由 `main()` 启动时调用，也可供单元测试或启动脚本校验生成命令的参数合法性。

    参数：
        无

    返回：
        argparse.ArgumentParser: 已注册全部通用训练/评估参数的解析器实例。
    """
    parser = argparse.ArgumentParser(description="Website-Fingerprinting-Attack Unified Trainer")

    # 模型与数据标识
    parser.add_argument("--model", type=str, required=True, choices=REGISTERED_MODELS, help="模型名称")
    parser.add_argument("--dataset_id", type=str, required=True, help="数据集标识符（同时用于默认数据目录与 setting 命名）")
    parser.add_argument(
        "--data",
        type=str,
        default="MTAF",
        choices=sorted(DATASET_REGISTRY.keys()),
        help="只读数据集类型注册名",
    )
    parser.add_argument("--description", type=str, default="baseline", help="实验描述标签")
    parser.add_argument(
        "--root_path",
        type=str,
        default=None,
        help="可选具体 Model Feature Dataset 目录；未指定时默认取 <data_root>/<dataset_id>",
    )

    # 三级路径注入参数（CLI > 环境变量 > 相对默认目录）
    parser.add_argument("--data_root", type=str, default=None, help="数据集根目录（覆盖 WFA_DATA_ROOT）")
    parser.add_argument("--checkpoint_root", type=str, default=None, help="权重根目录（覆盖 WFA_CHECKPOINT_ROOT）")
    parser.add_argument("--output_root", type=str, default=None, help="结果输出根目录（覆盖 WFA_OUTPUT_ROOT）")

    # 运行模式、设备与迭代种子
    parser.add_argument("--is_training", type=str2bool, required=True, help="True 为训练+测试，False 为纯评估测试")
    parser.add_argument("--device", type=str, default="cuda", help="运行设备（默认 cuda，仅在显式指定时使用其他设备）")
    parser.add_argument("--itr", type=int, default=1, help="重复运行次数")
    parser.add_argument("--itr_start", type=int, default=0, help="重复运行起始索引")
    parser.add_argument("--seed", type=int, default=226, help="基础随机种子")
    parser.add_argument(
        "--redirect_output_to_checkpoint",
        type=str2bool,
        default=False,
        help="是否将 stdout/stderr 同步写入 <checkpoint_root>/<setting>/process.txt",
    )

    # Checkpoint 续训与外部预训练权重
    parser.add_argument("--use_pretrained", type=str2bool, default=False, help="训练模式下是否从当前 setting 续训")
    parser.add_argument("--pretrained_model", type=str, default=None, help="外部预训练权重文件路径")

    # 训练与优化超参
    parser.add_argument("--train_epochs", type=int, default=150, help="最大训练轮数")
    parser.add_argument("--batch_size", type=int, default=128, help="批大小")
    parser.add_argument("--learning_rate", type=float, default=2e-3, help="初始/峰值学习率")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="权重衰减系数")
    parser.add_argument("--optimizer", type=str, default="Adam", help="优化器类型")
    parser.add_argument("--lradj", type=str, default="constant", choices=("cosine", "constant"), help="学习率调度策略")
    parser.add_argument("--warmup_epoch", type=int, default=0, help="余弦退火前的线性预热轮数")
    parser.add_argument("--skip_warmup", type=str2bool, default=False, help="微调时是否跳过预热")
    parser.add_argument("--patience", type=int, default=50, help="早停容忍轮数")
    parser.add_argument(
        "--early_stop_mode",
        type=str,
        default="strict",
        choices=("strict", "loose"),
        help="早停最小提升阈值模式（strict=1e-5, loose=1e-2）",
    )
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="训练期标签平滑系数")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0, help="梯度 L2 裁剪上限")
    parser.add_argument("--use_amp", type=str2bool, default=False, help="是否在 CUDA 上启用自动混合精度训练")

    # DataLoader 与评估选项
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader 子进程数")
    parser.add_argument("--shuffle_val", type=str2bool, default=False, help="验证集是否打乱")
    parser.add_argument("--max_samples", type=float, default=None, help="验证集最大样本数或比例")
    parser.add_argument("--dump_probs_path", type=str, default=None, help="测试集概率与标签导出 .npz 路径")

    return parser


def _set_seed(seed: int, use_cuda: bool) -> None:
    """设置 Python、NumPy 与 PyTorch 的确定性随机种子。

    使用时机：
        每次迭代（`itr_idx`）开始前调用。

    参数：
        seed (int): 本次迭代使用的整数随机种子。
        use_cuda (bool): 是否同时同步设置 CUDA 随机种子。

    返回：
        None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _configure_cuda_acceleration(device_spec: str) -> None:
    """当目标设备为 CUDA 时校验 GPU 可用性并启用高性能内核选项。

    使用时机：
        CLI 解析参数后、进入实验迭代前调用；若请求 CUDA 但无可用 GPU 立即抛出 `RuntimeError`。

    参数：
        device_spec (str): 目标设备字符串（如 `'cuda'`、`'cuda:0'`）。

    返回：
        None
    """
    device = torch.device(device_spec)
    if device.type != "cuda":
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        raise RuntimeError(
            f"CUDA device {device_spec!r} requested, but no CUDA GPU is available."
        )
    # 启用 cuDNN 自动算法寻优与 TF32 加速，最大化训练与推理吞吐
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def _build_experiment_config(args: argparse.Namespace, paths: ProjectPaths) -> ExperimentConfig:
    """将已解析的 CLI 参数与路径快照转换为不可变 `ExperimentConfig`。

    使用时机：
        内部辅助函数，由 `main()` 在启动 `ClassificationExperiment` 前调用。

    参数：
        args (argparse.Namespace): `build_parser().parse_args(...)` 的输出。
        paths (ProjectPaths): 由 `resolve_project_paths` 解析的项目根目录。

    返回：
        ExperimentConfig: 供实验引擎使用的显式不可变配置。
    """
    dataset_root = (
        Path(args.root_path).expanduser()
        if args.root_path
        else paths.data_root / args.dataset_id
    )
    dump_probs_path = Path(args.dump_probs_path).expanduser() if args.dump_probs_path else None
    return ExperimentConfig(
        model=args.model,
        dataset_root=dataset_root,
        data_type=args.data,
        is_training=args.is_training,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle_val=args.shuffle_val,
        max_samples=args.max_samples,
        train_epochs=args.train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        lradj=args.lradj,
        warmup_epoch=args.warmup_epoch,
        skip_warmup=args.skip_warmup,
        patience=args.patience,
        early_stop_mode=args.early_stop_mode,
        label_smoothing=args.label_smoothing,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        grad_clip_norm=args.grad_clip_norm,
        use_amp=args.use_amp,
        dump_probs_path=dump_probs_path,
    )


def main(argv: Sequence[str] | None = None) -> list[dict[str, float]]:
    """统一 CLI 主入口：解析参数、配置设备与路径，并按迭代执行训练/测试闭环。

    使用时机：
        命令行直接执行 `python run.py ...`，或由集成测试通过 `run.main([...])` 调用。

    参数：
        argv (Sequence[str] | None): 可选命令行参数列表；为 None 时从 `sys.argv[1:]` 读取。

    返回：
        list[dict[str, float]]: 每次迭代在测试集上获得的指标字典列表。
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    _configure_cuda_acceleration(args.device)
    paths = resolve_project_paths(
        data_root=args.data_root,
        checkpoint_root=args.checkpoint_root,
        output_root=args.output_root,
    )
    config = _build_experiment_config(args, paths)
    use_cuda = torch.device(args.device).type == "cuda"

    all_results: list[dict[str, float]] = []
    for itr_idx in range(args.itr_start, args.itr_start + args.itr):
        # 使用加法偏移 seed + itr_idx，避免 itr_idx=0 时所有基础种子都退化为 0
        itr_seed = args.seed + itr_idx
        _set_seed(itr_seed, use_cuda=use_cuda)

        setting = get_setting(
            model=args.model,
            dataset_id=args.dataset_id,
            description=args.description,
            weight_decay=args.weight_decay,
            itr=args.itr,
            itr_idx=itr_idx,
            label_smoothing=args.label_smoothing,
        )

        try:
            if args.redirect_output_to_checkpoint:
                output_redirection(paths.checkpoint_root / setting / "process.txt")

            # 按 #10 架构清理约定：在日志重定向后内联打印排序后的参数键值对用于运行留痕
            print(f"[Config] Experiment setting={setting}, seed={itr_seed}")
            for key, value in sorted(vars(args).items()):
                print(f"  {key}: {value}")

            with ClassificationExperiment(config, paths) as exp:
                state_dict, pretrained_best_score, checkpoint_path = resolve_checkpoint(
                    paths.checkpoint_root,
                    setting,
                    is_training=args.is_training,
                    pretrained_model=args.pretrained_model,
                    use_pretrained=args.use_pretrained,
                    num_tabs=exp.metadata.num_tabs,
                    map_location=exp.device,
                )
                if state_dict is not None:
                    exp.model.load_state_dict(state_dict, strict=True)

                if args.is_training:
                    print("========== Start Training ==========")
                    exp.train(
                        setting,
                        checkpoint_path=checkpoint_path,
                        pretrained_best_score=pretrained_best_score,
                    )

                print("========== Start Testing ==========")
                metrics = exp.test(setting, checkpoint_path=checkpoint_path)
                all_results.append(metrics)

                if use_cuda:
                    torch.cuda.empty_cache()
        finally:
            if args.redirect_output_to_checkpoint:
                restore_output()

    return all_results


if __name__ == "__main__":
    main()

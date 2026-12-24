"""Website-Fingerprinting-Attack 统一训练与评估 CLI 入口。

职责：
1. 解析精简后的模型、数据、路径、优化器、学习率与评估参数；
2. 通过 `util.paths.resolve_project_paths` 执行三级路径解析（CLI > 环境变量 > 相对默认目录）；
3. 通过 `util.runtime` 校验设备并默认启用 CUDA GPU 加速配置（`cudnn.benchmark`、`allow_tf32`），不静默降级至 CPU；
4. 在多种子迭代循环内管理日志重定向、内联打印排序后的参数留痕，并委托 `engine.Engine.run` 执行训练与测试。
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

from data_provider import DATASET_REGISTRY
from engine import (
    EARLY_STOP_DELTAS,
    SUPPORTED_LRADJ,
    SUPPORTED_OPTIMIZERS,
    Engine,
    EngineConfig,
    TrainConfig,
)
from model import REGISTERED_MODELS
from util.cli import format_model_arg_tags, parse_model_args, str2bool
from util.metrics import EvalMetrics
from util.paths import ProjectPaths, resolve_project_paths
from util.runtime import resolve_device, set_seed
from util.workspace import RunWorkspace, TaskShape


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

    # 读取时时间前缀截断（ADR-0005；严格只读）
    parser.add_argument(
        "--test_time_percent",
        type=float,
        default=100.0,
        help="TEST 按单条 trace 自身时长保留的百分比 (0, 100]；低于 100 仅支持纯评估模式",
    )
    parser.add_argument(
        "--time_index_dir",
        type=str,
        default=None,
        help="独立逐包索引目录（含同名 .h5 划分）；数据文件自带逐包信息时忽略",
    )

    parser.add_argument(
        "--train_time_prefix",
        type=str2bool,
        default=False,
        help="训练期每次读取样本都在 10%%~100%% 内随机抽取时间百分比并截断（需逐包信息）",
    )
    parser.add_argument(
        "--prewarm_cache",
        type=str2bool,
        default=False,
        help="开始前顺序只读通读本次用到的数据文件以预热页缓存（默认关闭）",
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
    parser.add_argument(
        "--optimizer",
        type=str,
        default="Adam",
        choices=SUPPORTED_OPTIMIZERS,
        help="优化器类型",
    )
    parser.add_argument("--lradj", type=str, default="constant", choices=SUPPORTED_LRADJ, help="学习率调度策略")
    parser.add_argument("--warmup_epoch", type=int, default=0, help="余弦退火前的线性预热轮数")
    parser.add_argument("--skip_warmup", type=str2bool, default=False, help="微调时是否跳过预热")
    parser.add_argument("--patience", type=int, default=50, help="早停容忍轮数")
    parser.add_argument(
        "--early_stop_mode",
        type=str,
        default="strict",
        choices=tuple(EARLY_STOP_DELTAS),
        help="早停最小提升阈值模式（strict=1e-5, loose=1e-2）",
    )
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="训练期标签平滑系数")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0, help="梯度 L2 裁剪上限")
    parser.add_argument("--use_amp", type=str2bool, default=False, help="是否在 CUDA 上启用自动混合精度训练")
    parser.add_argument(
        "--prefix_sampling",
        type=str2bool,
        default=False,
        help="训练期是否启用样本级在线前缀采样（默认 False，不影响标准单位置模型）",
    )
    parser.add_argument(
        "--min_prefix_len",
        type=int,
        default=1,
        help="在线前缀采样最小有效长度下限（仅在 --prefix_sampling True 时生效）",
    )

    # DataLoader 与评估选项
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader 子进程数")
    parser.add_argument("--shuffle_val", type=str2bool, default=False, help="验证集是否打乱")
    parser.add_argument("--max_samples", type=float, default=None, help="验证集最大样本数或比例")
    parser.add_argument("--dump_probs_path", type=str, default=None, help="测试集概率与标签导出 .npz 路径")

    # 模型无关通用参数透传接缝（ADR-0004：按目标模型 __init__ 类型注解自动转换并校验）
    parser.add_argument(
        "--model_arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="模型专属可选参数（可重复传入，格式 KEY=VALUE；自动按目标模型 __init__ 注解转换类型）",
    )

    return parser


def _build_engine_config(
    args: argparse.Namespace,
    paths: ProjectPaths,
    *,
    model_kwargs: dict[str, str] | None = None,
) -> EngineConfig:
    """将已解析的 CLI 参数与路径快照转换为不可变 `EngineConfig`。

    使用时机：
        内部辅助函数，由 `main()` 在启动 `Engine` 前调用。

    参数：
        args (argparse.Namespace): `build_parser().parse_args(...)` 的输出。
        paths (ProjectPaths): 由 `resolve_project_paths` 解析的项目根目录。
        model_kwargs (dict[str, str] | None): 可选预解析的 `--model_arg` 字典；为 None 时从 `args.model_arg` 解析。

    返回：
        EngineConfig: 供统一引擎使用的显式不可变配置。
    """
    dataset_root = (
        Path(args.root_path).expanduser()
        if args.root_path
        else paths.data_root / args.dataset_id
    )
    dump_probs_path = Path(args.dump_probs_path).expanduser() if args.dump_probs_path else None
    resolved_model_kwargs = (
        parse_model_args(args.model_arg) if model_kwargs is None else model_kwargs
    )
    # TrainConfig 字段名与 CLI 参数名一一对应，新增训练超参只需改 parser 与 TrainConfig
    train_config = (
        TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
        if args.is_training
        else None
    )
    return EngineConfig(
        model=args.model,
        dataset_root=dataset_root,
        data_type=args.data,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=args.use_amp,
        prewarm_cache=args.prewarm_cache,
        dump_probs_path=dump_probs_path,
        train=train_config,
        model_kwargs=resolved_model_kwargs,
        test_time_percent=args.test_time_percent,
        time_index_dir=Path(args.time_index_dir).expanduser() if args.time_index_dir else None,
    )


def build_workspace(
    args: argparse.Namespace,
    paths: ProjectPaths,
    *,
    itr_idx: int,
    extra_tags: Sequence[str] | None = None,
) -> RunWorkspace:
    """根据已解析的 CLI 参数与路径快照构造确定性 `RunWorkspace`（单一事实来源）。

    使用时机：
        由 `main()` 在每次迭代循环中调用，并由 `run_configs/launcher.py` 复用以推导
        多阶段串联时前置阶段的确定性 `checkpoint_path`。

    参数：
        args (argparse.Namespace): `build_parser().parse_args(...)` 的输出。
        paths (ProjectPaths): 由 `resolve_project_paths` 解析的项目根目录。
        itr_idx (int): 当前迭代序号（从 `itr_start` 起）。
        extra_tags (Sequence[str] | None): 可选预计算标签元组；为 None 时从 `args.model_arg` 推导。

    返回：
        RunWorkspace: 绑定到确定性实验目录的工作区实例。
    """
    resolved_tags = (
        format_model_arg_tags(parse_model_args(args.model_arg))
        if extra_tags is None
        else extra_tags
    )
    # 训练期前缀开关偏离默认值时单独成目录，避免覆盖另一种配方的权重；默认配置的目录名不变
    parser = build_parser()
    switch_tags = [
        f"{name}={getattr(args, name)}"
        for name in ("train_time_prefix", "prefix_sampling")
        if getattr(args, name) != parser.get_default(name)
    ]
    return RunWorkspace.from_params(
        paths,
        model=args.model,
        dataset_id=args.dataset_id,
        description=args.description,
        weight_decay=args.weight_decay,
        itr=args.itr,
        itr_idx=itr_idx,
        label_smoothing=args.label_smoothing,
        extra_tags=[*resolved_tags, *switch_tags],
    )


def main(argv: Sequence[str] | None = None) -> list[EvalMetrics]:
    """统一 CLI 主入口：解析参数、配置设备与路径，并按迭代执行训练/测试闭环。

    使用时机：
        命令行直接执行 `python run.py ...`，或由集成测试通过 `run.main([...])` 调用。

    参数：
        argv (Sequence[str] | None): 可选命令行参数列表；为 None 时从 `sys.argv[1:]` 读取。

    返回：
        list[EvalMetrics]: 每次迭代在测试集上获得的不可变指标值对象列表（兼容只读字典访问）。
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # 提前校验设备可用性以便在创建工作区前快速失败；CUDA TF32/cuDNN 配置由 Engine 统一执行
    use_cuda = resolve_device(args.device).type == "cuda"
    paths = resolve_project_paths(
        data_root=args.data_root,
        checkpoint_root=args.checkpoint_root,
        output_root=args.output_root,
    )
    model_args = parse_model_args(args.model_arg)
    extra_tags = format_model_arg_tags(model_args)
    config = _build_engine_config(args, paths, model_kwargs=model_args)

    all_results: list[EvalMetrics] = []
    for itr_idx in range(args.itr_start, args.itr_start + args.itr):
        # 使用加法偏移 seed + itr_idx，避免 itr_idx=0 时所有基础种子都退化为 0
        itr_seed = args.seed + itr_idx
        set_seed(itr_seed, use_cuda=use_cuda)

        workspace = build_workspace(args, paths, itr_idx=itr_idx, extra_tags=extra_tags)

        # 只有全新训练覆盖旧日志；纯评估与续训追加写，保住此前的训练日志
        log_mode = "w" if args.is_training and not args.use_pretrained else "a"
        with workspace.capture_logs(enabled=args.redirect_output_to_checkpoint, mode=log_mode):
            # 在日志重定向后打印按键名排序的参数键值对，用于运行留痕
            print(f"[Config] Experiment setting={workspace.setting}, seed={itr_seed}")
            for key, value in sorted(vars(args).items()):
                print(f"  {key}: {value}")

            # 纯评估本工作区权重时沿用训练记录，避免 TEST 标签分布改变模型形状或 K；
            # 外部权重可能用于跨标签页数评估，仍按 TEST 推断，记录只用于提示差异
            record = None if args.is_training else workspace.read_task_shape(args.pretrained_model)
            external = bool(args.pretrained_model)
            with Engine(config, task_shape=None if external else record) as engine:
                inferred = TaskShape(engine.metadata.num_class, engine.metadata.num_tabs)
                if external and record is not None and record != inferred:
                    print(
                        f"[Warning] 外部权重的训练记录为 num_class={record.num_class}, num_tabs={record.num_tabs}，"
                        f"按 TEST 推断的 num_class={inferred.num_class}, num_tabs={inferred.num_tabs} 评估。"
                    )
                metrics = engine.run(
                    workspace,
                    pretrained_model=args.pretrained_model,
                    use_pretrained=args.use_pretrained,
                )
                all_results.append(metrics)

    return all_results


if __name__ == "__main__":
    main()

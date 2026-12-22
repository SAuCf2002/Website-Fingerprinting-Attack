"""可选轻量模型钩子适配器与默认分类损失（ClassificationLoss）。

设计说明：
- 默认路径使用内置的模型无关 `ClassificationLoss`（单标签 CrossEntropyLoss / 多标签 MultiLabelSoftMarginLoss）；
- 训练期按需应用 `label_smoothing`，验证/测试期始终计算无平滑标准损失；
- 当模型实现了可选钩子（`compute_train_loss`、`compute_eval_loss`、`predict_logits`、
  `prepare_eval`）时，由 `ModelHooks` 统一分发，承接 CountMamba* 3D K50 监督、
  Holmes 原型余弦分类、STMWF 双头 BCE 与类别切片等特殊训练/评估配方。
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from typing import Any, Protocol

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class ModelHookProtocol(Protocol):
    """可选单向模型钩子静态协议（仅文档与静态类型约束，模型按需实现任意子集，零反向导入 `engine/`）。

    使用时机：
        作为 `ModelHooks` 与模型包之间的显式单向契约：模型无需继承本协议，
        仅按需实现所需钩子方法或属性，`ModelHooks.__init__` 在初始化期一次性完成绑定。
    """

    prefix_supervision_samples: int

    def compute_train_loss(
        self,
        outputs: Any,
        labels: torch.Tensor,
        *,
        padding_mask: torch.Tensor,
        label_smoothing: float = ...,
    ) -> torch.Tensor: ...

    def compute_eval_loss(
        self,
        outputs: Any,
        labels: torch.Tensor,
        *,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor: ...

    def predict_logits(self, outputs: Any) -> torch.Tensor: ...

    def prepare_eval(self, train_loader: DataLoader, device: torch.device) -> None: ...

    def output_valid_mask(
        self,
        padding_mask: torch.Tensor,
        feature_count: int,
    ) -> torch.Tensor | None: ...

    def no_weight_decay(self) -> Iterable[str]: ...


def normalize_classification_targets(
    labels: torch.Tensor,
    *,
    device: torch.device,
    is_multitab: bool,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """将原始标签规范化为损失计算所需的设备、dtype、形状及可选多标签平滑形式。

    使用时机：
        由 `ClassificationLoss`（2D 默认损失）与 `engine.prefix_supervision.compute_masked_prefix_loss`
        （3D 有效掩码前缀损失）共用，确保单/多标签目标转换与平滑规则保持单一事实来源。

    参数：
        labels (torch.Tensor): 真实标签；单标签为 `(B,)` 或 `(B, 1)`，多标签为 `(B, C)`。
        device (torch.device): 目标计算设备（与 logits 一致）。
        is_multitab (bool): 是否为多标签任务（`num_tabs > 1`）。
        label_smoothing (float): 多标签平滑系数（仅在 `is_multitab=True` 时生效），默认 `0.0`。

    返回：
        torch.Tensor: 位于 `device` 上的规范化目标张量（单标签 `int64 (B,)`，多标签 `float32 (B, C)`）。
    """
    target = labels.to(device)
    if is_multitab:
        target_float = target.float()
        if label_smoothing > 0.0:
            # 将二值目标 0/1 向 0.5 收缩：y_smooth = y * (1 - eps) + 0.5 * eps
            target_float = target_float * (1.0 - label_smoothing) + 0.5 * label_smoothing
        return target_float
    # 使用 reshape(-1) 而非 squeeze(-1)，确保 batch_size == 1 时 (1,) 标签不会被压成 0 维标量
    return target.long().reshape(-1)


class ClassificationLoss:
    """单标签与多标签通用分类损失模块（一次配置，训练/评估复用）。

    使用时机：
        作为 `ModelHooks` 的默认分类损失实现，在引擎初始化阶段按当前数据集的
        `num_tabs` 与 `label_smoothing` 实例化一次。
    """

    def __init__(self, num_tabs: int = 1, label_smoothing: float = 0.0) -> None:
        """初始化分类损失模块并预构建训练/评估使用的底层 PyTorch 准则。

        参数：
            num_tabs (int): 标签页数量；`1` 表示单标签多分类，`> 1` 表示多标签分类。必须 >= 1。
            label_smoothing (float): 仅在训练期生效的标签平滑系数，范围 `[0.0, 1.0)`，默认 `0.0`。

        返回：
            None: 若 `num_tabs < 1` 或 `label_smoothing` 不在 `[0.0, 1.0)` 内，抛出 `ValueError`。
        """
        if num_tabs < 1:
            raise ValueError(f"num_tabs must be >= 1, got {num_tabs}.")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {label_smoothing}.")

        self.num_tabs = num_tabs
        self.label_smoothing = float(label_smoothing)

        if self.is_multitab:
            # MultiLabelSoftMarginLoss 不内置 label_smoothing，训练期通过目标向 0.5 线性插值实现平滑
            self._train_criterion: nn.Module = nn.MultiLabelSoftMarginLoss()
            self._eval_criterion: nn.Module = self._train_criterion
        else:
            # 单标签训练期按配置启用 label_smoothing，评估期始终使用无平滑 CrossEntropyLoss 以便跨实验对比
            self._train_criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
            self._eval_criterion = nn.CrossEntropyLoss()

    @property
    def is_multitab(self) -> bool:
        """判断当前配置是否为多标签任务（`num_tabs > 1`）。"""
        return self.num_tabs > 1

    def train_loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """计算单个训练批次的标量损失（按配置启用 `label_smoothing`）。

        使用时机：
            训练主循环每次前向传播得到 2D logits `(B, C)` 且模型未定义自定义钩子时调用。

        参数：
            outputs (torch.Tensor): 模型输出 logits，形状 `(B, C)`。
            labels (torch.Tensor): 真实标签；单标签为 `(B,)` 或 `(B, 1)` 类别索引，
                多标签为 `(B, C)` 二值矩阵。若与 `outputs` 不在同一设备会自动迁移。

        返回：
            torch.Tensor: 可反向传播的标量训练损失张量。
        """
        logits = outputs.float()
        target = normalize_classification_targets(
            labels,
            device=outputs.device,
            is_multitab=self.is_multitab,
            label_smoothing=self.label_smoothing,
        )
        return self._train_criterion(logits, target)

    def eval_loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """计算单个验证或测试批次的标量损失（始终无标签平滑）。

        使用时机：
            验证与测试循环每个批次前向传播后且模型未定义自定义钩子时调用。

        参数：
            outputs (torch.Tensor): 模型在 eval 模式下输出的 logits，形状 `(B, C)`。
            labels (torch.Tensor): 真实标签；单标签为 `(B,)` 或 `(B, 1)`，多标签为 `(B, C)`。

        返回：
            torch.Tensor: 当前批次的无平滑标量评估损失张量。
        """
        logits = outputs.float()
        target = normalize_classification_targets(
            labels,
            device=outputs.device,
            is_multitab=self.is_multitab,
        )
        return self._eval_criterion(logits, target)


class ModelHooks:
    """将模型可选钩子与默认分类损失封装为单一内部适配器。

    使用时机：
        由 `Engine.__init__` 实例化一次，并透传给 `run_train_loop` 与 `run_eval_loop`，
        使训练/评估循环无需关心具体模型是否定义了自定义钩子。
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        num_tabs: int,
        label_smoothing: float = 0.0,
    ) -> None:
        """初始化模型钩子适配器：一次性绑定模型可选钩子并构造默认分类损失。

        参数：
            model (nn.Module): 待运行的 PyTorch 模型实例（可按 `ModelHookProtocol` 实现任意可选钩子）。
            num_tabs (int): 标签页数量（1 为单标签，>1 为多标签）。
            label_smoothing (float): 默认训练损失的标签平滑系数，纯评估模式默认为 0.0。

        返回：
            None
        """
        self._model = model
        self._default_loss = ClassificationLoss(
            num_tabs=num_tabs,
            label_smoothing=label_smoothing,
        )

        # 初始化期一次性绑定全部可选钩子，避免在训练/评估热循环中反复执行 getattr 与签名反射
        train_loss_hook = getattr(model, "compute_train_loss", None)
        self._compute_train_loss_fn: Callable[..., torch.Tensor] | None = (
            train_loss_hook if callable(train_loss_hook) else None
        )
        self._train_loss_accepts_label_smoothing: bool = (
            "label_smoothing" in inspect.signature(self._compute_train_loss_fn).parameters
            if self._compute_train_loss_fn is not None
            else False
        )

        eval_loss_hook = getattr(model, "compute_eval_loss", None)
        self._compute_eval_loss_fn: Callable[..., torch.Tensor] | None = (
            eval_loss_hook if callable(eval_loss_hook) else None
        )

        predict_logits_hook = getattr(model, "predict_logits", None)
        self._predict_logits_fn: Callable[[Any], torch.Tensor] | None = (
            predict_logits_hook if callable(predict_logits_hook) else None
        )

        prepare_eval_hook = getattr(model, "prepare_eval", None)
        self._prepare_eval_fn: Callable[[DataLoader, torch.device], None] | None = (
            prepare_eval_hook if callable(prepare_eval_hook) else None
        )

        output_valid_mask_hook = getattr(model, "output_valid_mask", None)
        self._output_valid_mask_fn: Callable[[torch.Tensor, int], torch.Tensor | None] | None = (
            output_valid_mask_hook if callable(output_valid_mask_hook) else None
        )

        prefix_k = getattr(model, "prefix_supervision_samples", None)
        self._prefix_supervision_samples: int | None = None if prefix_k is None else int(prefix_k)

    def _resolve_prefix_valid_mask(
        self,
        padding_mask: torch.Tensor,
        out_len: int,
    ) -> torch.Tensor:
        """为 3D 前缀监督解析输出级布尔有效掩码 `(B, out_len)`。

        使用时机：
            内部辅助方法，由 `compute_train_loss` 在处理声明了 `prefix_supervision_samples`
            的 3D 序列模型输出时调用。严格遵守模型无关统一规则：若模型实现了 `output_valid_mask`
            且返回非 `None` 掩码张量则直接采用，否则统一回退至通用 `downsample_padding_mask`。

        参数：
            padding_mask (torch.Tensor): 输入级布尔有效掩码 `(B, L_in)`。
            out_len (int): 模型 3D 输出的时间步长度 `L_out`。

        返回：
            torch.Tensor: 与输出长度对齐的布尔有效掩码 `(B, out_len)`。
        """
        if self._output_valid_mask_fn is not None:
            resolved = self._output_valid_mask_fn(padding_mask, out_len)
            if resolved is not None:
                return resolved

        from engine.prefix_supervision import downsample_padding_mask

        return downsample_padding_mask(padding_mask, out_len)

    def compute_train_loss(
        self,
        outputs: Any,
        labels: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算单批训练损失（自定义损失钩子 > 声明式 3D K50 前缀监督 > 默认 2D 分类损失）。

        使用时机：
            训练循环每次前向传播结束后调用。

        参数：
            outputs (Any): 模型前向输出（常规为 `(B, C)` logits，或特殊模型的元组/3D 张量）。
            labels (torch.Tensor): 当前批次真实标签。
            padding_mask (torch.Tensor): 当前批次有效位置布尔掩码 `(B, L)`。

        返回：
            torch.Tensor: 可反向传播的标量训练损失张量。
        """
        if self._compute_train_loss_fn is not None:
            # 若模型钩子显式声明 label_smoothing，则透传引擎统一配置值（避免 CLI 参数被静默忽略）
            if self._train_loss_accepts_label_smoothing:
                return self._compute_train_loss_fn(
                    outputs,
                    labels,
                    padding_mask=padding_mask,
                    label_smoothing=self._default_loss.label_smoothing,
                )
            return self._compute_train_loss_fn(outputs, labels, padding_mask=padding_mask)

        if (
            self._prefix_supervision_samples is not None
            and isinstance(outputs, torch.Tensor)
            and outputs.ndim == 3
        ):
            from engine.prefix_supervision import compute_masked_prefix_loss

            valid_mask = self._resolve_prefix_valid_mask(padding_mask, outputs.shape[1])
            return compute_masked_prefix_loss(
                outputs,
                labels,
                valid_mask,
                num_samples=self._prefix_supervision_samples,
                num_tabs=self._default_loss.num_tabs,
                label_smoothing=self._default_loss.label_smoothing,
            )

        return self._default_loss.train_loss(outputs, labels)

    def compute_eval_loss(
        self,
        outputs: Any,
        labels: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算单批评估损失（优先委托模型 `compute_eval_loss` 钩子，否则走无平滑默认损失）。

        使用时机：
            验证与测试循环每个批次前向传播结束后调用。

        参数：
            outputs (Any): 模型在 eval 模式下的前向输出。
            labels (torch.Tensor): 当前批次真实标签。
            padding_mask (torch.Tensor): 当前批次有效位置布尔掩码 `(B, L)`。

        返回：
            torch.Tensor: 标量评估损失张量。
        """
        if self._compute_eval_loss_fn is not None:
            return self._compute_eval_loss_fn(outputs, labels, padding_mask=padding_mask)
        return self._default_loss.eval_loss(outputs, labels)

    def extract_logits(self, outputs: Any) -> torch.Tensor:
        """将评估前向输出规范化为 `(B, num_class)` logits 张量。

        使用时机：
            评估循环汇总预测结果前调用，支持特殊模型通过 `predict_logits` 钩子
            完成原型余弦分类或有效类别切片。

        参数：
            outputs (Any): 模型原始前向输出。

        返回：
            torch.Tensor: 形状 `(B, num_class)` 的类别得分张量。
        """
        if self._predict_logits_fn is not None:
            return self._predict_logits_fn(outputs)
        return outputs

    def prepare_eval(
        self,
        train_loader_provider: Callable[[], DataLoader],
        device: torch.device,
    ) -> None:
        """若模型实现 `prepare_eval(train_loader, device)` 钩子，则在评估前按需调用。

        使用时机：
            `run_eval_loop` 开始前调用；仅当模型实际声明该钩子时才触发 `train_loader_provider`，
            避免普通模型在纯评估模式下加载训练集。

        参数：
            train_loader_provider (Callable[[], DataLoader]): 惰性提供训练集 DataLoader 的回调。
            device (torch.device): 当前计算设备。

        返回：
            None
        """
        if self._prepare_eval_fn is None:
            return
        self._prepare_eval_fn(train_loader_provider(), device)

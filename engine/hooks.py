"""可选轻量模型钩子适配器：统一收口特殊模型扩展与默认分类损失回退。

设计说明：
- 默认路径委托给模型无关的 `util.loss.ClassificationLoss`；
- 当模型实现了可选钩子（`compute_train_loss`、`compute_eval_loss`、`predict_logits`、
  `prepare_eval`）时，由本模块统一分发，承接 CountMamba* 3D K50 监督、Holmes 原型余弦分类、
  STMWF 双头 BCE 与类别切片等特殊训练/评估配方。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from util.loss import ClassificationLoss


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
        """初始化模型钩子适配器与默认分类损失模块。

        参数：
            model (nn.Module): 待运行的 PyTorch 模型实例。
            num_tabs (int): 标签页数量（1 为单标签，>1 为多标签）。
            label_smoothing (float): 默认训练损失的标签平滑系数。

        返回：
            None
        """
        self._model = model
        self._default_loss = ClassificationLoss(
            num_tabs=num_tabs,
            label_smoothing=label_smoothing,
        )

    def compute_train_loss(
        self,
        outputs: Any,
        labels: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算单批训练损失（优先委托模型 `compute_train_loss` 钩子，否则走默认损失）。

        使用时机：
            训练循环每次前向传播结束后调用。

        参数：
            outputs (Any): 模型前向输出（常规为 `(B, C)` logits，或特殊模型的元组/3D 张量）。
            labels (torch.Tensor): 当前批次真实标签。
            padding_mask (torch.Tensor): 当前批次有效位置布尔掩码 `(B, L)`。

        返回：
            torch.Tensor: 可反向传播的标量训练损失张量。
        """
        hook = getattr(self._model, "compute_train_loss", None)
        if callable(hook):
            return hook(outputs, labels, padding_mask=padding_mask)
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
        hook = getattr(self._model, "compute_eval_loss", None)
        if callable(hook):
            return hook(outputs, labels, padding_mask=padding_mask)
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
        hook = getattr(self._model, "predict_logits", None)
        if callable(hook):
            return hook(outputs)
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
        hook = getattr(self._model, "prepare_eval", None)
        if not callable(hook):
            return
        hook(train_loader_provider(), device)

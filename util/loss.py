"""通用分类损失深模块（ClassificationLoss）：统一封装单标签与多标签的训练/评估损失。

设计说明：
- 本模块完全模型无关，仅负责通用 2D 单标签（CrossEntropyLoss）与多标签（MultiLabelSoftMarginLoss）分类损失；
- 训练期按需应用 label_smoothing，验证/测试期始终计算无平滑标准损失；
- 模型专属损失配方（如 CountMamba / CountMambaCNN 的 3D K50 前缀监督、Holmes 的 SupConLoss、
  STMWF 的双头 100 类 BCE）按 ADR-0002 归属各自模型目录的可选轻量钩子，不混入本模块。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ClassificationLoss:
    """单标签与多标签通用分类损失模块（一次配置，训练/评估复用）。

    使用时机：
        实验引擎初始化阶段按当前数据集的 `num_tabs` 与 `label_smoothing` 实例化一次；
        训练循环调用 `train_loss(outputs, labels)`，验证/测试循环调用 `eval_loss(outputs, labels)`。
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
        """判断当前配置是否为多标签任务（`num_tabs > 1`）。

        使用时机：
            需要查询当前损失实例属于单标签还是多标签模式时读取。

        参数：
            无

        返回：
            bool: `num_tabs > 1` 时返回 True，否则返回 False。
        """
        return self.num_tabs > 1

    def train_loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """计算单个训练批次的标量损失（按配置启用 `label_smoothing`）。

        使用时机：
            训练主循环（`train()`）每次前向传播得到 2D logits `(B, C)` 后调用。

        参数：
            outputs (torch.Tensor): 模型输出 logits，形状 `(B, C)`。
            labels (torch.Tensor): 真实标签；单标签为 `(B,)` 或 `(B, 1)` 类别索引，
                多标签为 `(B, C)` 二值矩阵。若与 `outputs` 不在同一设备会自动迁移。

        返回：
            torch.Tensor: 可反向传播的标量训练损失张量。
        """
        logits = outputs.float()
        target = labels.to(outputs.device)
        if self.is_multitab:
            target_float = target.float()
            if self.label_smoothing > 0.0:
                # 将二值目标 0/1 向 0.5 收缩：y_smooth = y * (1 - eps) + 0.5 * eps
                target_float = target_float * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            return self._train_criterion(logits, target_float)
        # 使用 reshape(-1) 而非 squeeze(-1)，确保 batch_size == 1 时 (1,) 标签不会被压成 0 维标量
        return self._train_criterion(logits, target.long().reshape(-1))

    def eval_loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """计算单个验证或测试批次的标量损失（始终无标签平滑）。

        使用时机：
            验证循环（`vali()`）和测试循环（`test()`）中每个批次前向传播后调用。

        参数：
            outputs (torch.Tensor): 模型在 eval 模式下输出的 logits，形状 `(B, C)`。
            labels (torch.Tensor): 真实标签；单标签为 `(B,)` 或 `(B, 1)`，多标签为 `(B, C)`。

        返回：
            torch.Tensor: 当前批次的无平滑标量评估损失张量。
        """
        logits = outputs.float()
        target = labels.to(outputs.device)
        if self.is_multitab:
            return self._eval_criterion(logits, target.float())
        return self._eval_criterion(logits, target.long().reshape(-1))

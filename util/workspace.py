"""实验产物工作区（Run Workspace）：收口目录命名、日志分流、Checkpoint 解析与评估报告读写。"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from util.checkpoint import load_checkpoint_state_dict
from util.metrics import EvalMetrics
from util.paths import ProjectPaths


@dataclass(frozen=True)
class CheckpointResolution:
    """一次运行在启动阶段解析出的权重加载与保存信息快照。

    使用时机：
        由 `RunWorkspace.prepare_checkpoint()` 返回，供 `Engine.run()` 决定加载哪些权重、
        这些权重是否为同目录续训，以及最终测试报告应统计哪个权重文件的磁盘体积。
    """

    state_dict: OrderedDict[str, torch.Tensor] | None
    resumed: bool
    save_path: Path
    loaded_path: Path | None


@dataclass(frozen=True)
class RunSummary:
    """单次实验评估结果的不可变汇总快照。

    使用时机：
        测试阶段（`Engine.test()`）结束后组装；训练运行交给 `RunWorkspace.record_result()`，
        纯评估交给 `RunWorkspace.record_evaluation()`。
    """

    setting: str
    metrics: EvalMetrics
    num_params: int
    train_loss: float | None = None
    vali_loss: float | None = None
    best_val_score: float | None = None
    total_train_time: float | None = None
    train_epochs: int | None = None
    checkpoint_file: str | os.PathLike[str] | None = None
    abort_reason: str | None = None


@dataclass(frozen=True)
class TaskShape:
    """训练时的任务规模；纯评估沿用它，而不是从 TEST 标签重新推断。"""

    num_class: int
    num_tabs: int


class _TeeStream:
    """内部标准输出/错误分流器：将写入内容同时透传给原流并实时刷新到日志文件。

    使用时机：
        由 `RunWorkspace.capture_logs()` 在上下文内部创建，退出时自动恢复原流并关闭文件。
    """

    def __init__(self, terminal, file) -> None:
        """初始化分流器。

        参数：
            terminal (TextIO): 进入上下文前的原输出流（如当前 `sys.stdout` / pytest 捕获流）。
            file (TextIO): 已打开的目标日志文件句柄。

        返回：
            None
        """
        self.terminal = terminal
        self.file = file

    @property
    def encoding(self) -> str:
        """代理底层流编码，兼容 `tqdm` 等依赖标准 `TextIO` 属性的库。"""
        return getattr(self.terminal, "encoding", "utf-8")

    def isatty(self) -> bool:
        """代理底层流 TTY 状态判断，兼容进度条与终端着色工具。"""
        return bool(getattr(self.terminal, "isatty", lambda: False)())

    def write(self, message: str) -> int:
        """同步写入原输出流与日志文件，并立即刷新文件缓冲区。

        参数：
            message (str): 待写入字符串片段。

        返回：
            int: 写入的字符数（满足 `io.TextIOBase.write` 契约）。
        """
        self.terminal.write(message)
        self.file.write(message)
        # 立即 flush，防止长训练任务异常中止时丢失末尾报错信息
        self.file.flush()
        return len(message)

    def flush(self) -> None:
        """同时刷新原输出流与日志文件缓冲区。"""
        self.terminal.flush()
        self.file.flush()


def _format_setting(
    *,
    model: str,
    dataset_id: str,
    description: str,
    weight_decay: float,
    itr: int,
    itr_idx: int,
    label_smoothing: float | None = None,
    extra_tags: Sequence[str] = (),
) -> str:
    """拼装实验目录名 `{model}_{dataset_id}_{description}[_{tags}][_ls{..}]_wd{..}_it{itr}_{idx}`。"""
    parts = [model, dataset_id, description]
    parts.extend(tag for tag in extra_tags if tag)
    if label_smoothing is not None:
        parts.append(f"ls{label_smoothing}")
    parts.append(f"wd{weight_decay}")
    parts.append(f"it{itr}_{itr_idx}")
    return "_".join(parts)


def _finite_float_or_none(value: object) -> float | None:
    """将有限数值转为 `float`，非数值或 `NaN`/`Inf` 统一归为 `None`（保障严格 JSON 兼容）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _metrics_payload(metrics: EvalMetrics) -> dict[str, Any]:
    """训练状态文件与 Evaluation Record 共用的指标字段。"""
    return {
        "num_tabs": metrics.num_tabs,
        "primary_metric": metrics.primary_metric_name,
        "test_primary_score": _finite_float_or_none(metrics.primary_score),
        "test_metrics": {key: _finite_float_or_none(val) for key, val in metrics.items()},
    }


def _get_file_size_mb(file_path: str | os.PathLike[str] | None) -> float | None:
    """返回文件大小（MB）；路径为 None 或文件不存在时返回 None。"""
    if file_path is None:
        return None
    path = Path(file_path)
    if not path.is_file():
        return None
    return path.stat().st_size / 1024 / 1024


def format_report(summary: RunSummary, *, timestamp: str | None = None) -> str:
    """将 `RunSummary` 渲染为标准文本评估报告（纯函数，无磁盘 I/O）。

    使用时机：
        由 `RunWorkspace.record_result()` / `record_evaluation()` 调用生成落盘文本，也可在测试中直接校验格式。

    参数：
        summary (RunSummary): 实验汇总数据快照。
        timestamp (str | None): 可选自定义时间戳；为 None 时使用当前本地时间。

    返回：
        str: 带尾部换行符的完整文本报告块。
    """
    ts = timestamp or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 60,
        "Test Results",
        "=" * 60,
        f"Test Time: {ts}",
        f"Setting: {summary.setting}",
        f"Train Loss: {summary.train_loss:.6f}" if summary.train_loss is not None else "Train Loss: N/A",
        f"Vali Loss:  {summary.vali_loss:.6f}" if summary.vali_loss is not None else "Vali Loss:  N/A",
        f"Test Loss:  {summary.metrics.total_loss:.6f}",
        *summary.metrics.format_lines(decimals=6),
    ]
    if summary.total_train_time is not None:
        hours = int(summary.total_train_time // 3600)
        minutes = int((summary.total_train_time % 3600) // 60)
        seconds = int(summary.total_train_time % 60)
        lines.append(f"Train Time: {hours}h {minutes}m {seconds}s ({summary.total_train_time:.2f}s)")
        if summary.train_epochs and summary.train_epochs > 0:
            lines.append(f"Avg Time/Epoch: {summary.total_train_time / summary.train_epochs:.2f}s")
    else:
        lines.append("Train Time: N/A")

    lines.append(f"Model Parameters: {summary.num_params}")
    size = _get_file_size_mb(summary.checkpoint_file)
    lines.append(f"Model Size: {size:.2f}MB" if size is not None else "Model Size: N/A")
    if summary.abort_reason is not None:
        lines.append(f"Aborted: {summary.abort_reason}")
    lines.append("=" * 60)
    return "\n".join(lines) + "\n"


def _print_result(summary: RunSummary) -> None:
    """在终端打印测试指标、模型参数量与权重文件大小。"""
    for line in summary.metrics.format_lines(decimals=4):
        print(f"[Result] {line}")
    print(f"[Result] Parameters: {summary.num_params}")
    size = _get_file_size_mb(summary.checkpoint_file)
    print(f"[Result] Checkpoint Size: {size:.2f}MB" if size is not None else "[Result] Checkpoint Size: N/A")


class BestCheckpoint:
    """单次训练运行对工作区最佳权重的归属：只有本次存出或续训接管的权重才可加载。

    使用时机：
        由 `RunWorkspace.open_best_checkpoint()` 在训练开始时构造，供训练主循环使用；
        早停逻辑只判断分数是否提升，存取权重一律经由本对象。
    """

    def __init__(self, workspace: RunWorkspace, *, resumed: bool, task_shape: TaskShape) -> None:
        """绑定工作区。

        参数：
            workspace (RunWorkspace): 权重所在的工作区。
            resumed (bool): 为 True 时接管工作区现有权重作为本次的初始最佳。
            task_shape (TaskShape): 随首次存出的权重记录的训练任务规模。

        返回：
            None
        """
        self._workspace = workspace
        self._available = resumed
        self._overwritten = False
        self._task_shape = task_shape

    def save(self, model: torch.nn.Module) -> None:
        """保存当前模型为最佳权重。

        参数：
            model (torch.nn.Module): 待保存 `state_dict()` 的模型。

        返回：
            None: 本次第一次写入前删除旧训练报告与状态文件，避免新权重配旧报告
                （历史报告全文仍保留在汇总文件中）。
        """
        workspace = self._workspace
        workspace.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # 先完整写到临时文件再原子替换：写入失败或中断时旧权重与旧报告保持原样
        staging = workspace.checkpoint_path.with_suffix(".pth.tmp")
        torch.save(model.state_dict(), staging)
        if not self._overwritten:
            workspace.report_path.unlink(missing_ok=True)
            workspace.state_path.unlink(missing_ok=True)
            workspace.task_shape_path.unlink(missing_ok=True)
            self._overwritten = True
        os.replace(staging, workspace.checkpoint_path)
        # 权重落位后再记录：中途中断最多缺记录（评估时告警），不会留下与权重不符的记录
        if not workspace.task_shape_path.is_file():
            workspace._write_json(workspace.task_shape_path, asdict(self._task_shape))
        self._available = True

    def load_state_dict(self, map_location: str | torch.device) -> OrderedDict[str, torch.Tensor]:
        """读取本次运行的最佳权重。

        参数：
            map_location (str | torch.device): 张量加载目标设备。

        返回：
            OrderedDict[str, torch.Tensor]: 解包后的权重；本次没有任何可用权重时抛出 `RuntimeError`。
        """
        if not self._available:
            raise RuntimeError(
                f"本次运行没有存出任何权重（{self._workspace.setting}），"
                "拒绝加载工作区中遗留的旧权重。"
            )
        return load_checkpoint_state_dict(self._workspace.checkpoint_path, map_location=map_location)


@dataclass(frozen=True)
class RunWorkspace:
    """单次实验迭代的隔离产物工作区（Run Workspace 深模块）。

    使用时机：
        `run.py` 在每次迭代开始时通过 `RunWorkspace.from_params()` 构造工作区，
        使用 `with workspace.capture_logs(...)` 镜像过程日志，并将工作区作为唯一产物接缝
        传入 `Engine.run(workspace, ...)`；单元测试可直接调用 `RunWorkspace.for_setting()`。
    """

    setting: str
    checkpoint_dir: Path
    output_dir: Path

    @classmethod
    def for_setting(cls, paths: ProjectPaths, setting: str) -> RunWorkspace:
        """基于已有 `setting` 名称与项目根目录构造 `RunWorkspace`。

        使用时机：
            单元测试或已知显式 `setting` 字符串的脚本中快速构造工作区。

        参数：
            paths (ProjectPaths): 项目三大根目录对象（读取 `checkpoint_root` 与 `output_root`）。
            setting (str): 唯一实验标识目录名。

        返回：
            RunWorkspace: 绑定到对应产物目录的工作区实例。
        """
        return cls(
            setting=setting,
            checkpoint_dir=paths.checkpoint_root / setting,
            output_dir=paths.output_root / setting,
        )

    @classmethod
    def from_params(
        cls,
        paths: ProjectPaths,
        *,
        model: str,
        dataset_id: str,
        description: str,
        weight_decay: float,
        itr: int,
        itr_idx: int,
        label_smoothing: float | None = None,
        extra_tags: Sequence[str] = (),
    ) -> RunWorkspace:
        """根据实验元信息自动生成确定性 `setting` 并构造 `RunWorkspace`。

        使用时机：
            统一入口 `run.py` 每次迭代循环开始时调用。

        参数：
            paths (ProjectPaths): 项目三大根目录对象。
            model (str): 模型名称。
            dataset_id (str): 数据集标识。
            description (str): 实验描述。
            weight_decay (float): 权重衰减系数。
            itr (int): 计划总重复迭代次数。
            itr_idx (int): 当前迭代序号（从 0 开始）。
            label_smoothing (float | None): 可选标签平滑系数；为 None 时省略 `_ls...` 段。
            extra_tags (Sequence[str]): 可选附加变体标签序列。

        返回：
            RunWorkspace: 绑定到确定性 `setting` 子目录的工作区实例。
        """
        setting = _format_setting(
            model=model,
            dataset_id=dataset_id,
            description=description,
            weight_decay=weight_decay,
            itr=itr,
            itr_idx=itr_idx,
            label_smoothing=label_smoothing,
            extra_tags=extra_tags,
        )
        return cls.for_setting(paths, setting)

    @property
    def checkpoint_path(self) -> Path:
        """当前工作区最佳权重保存路径（`<checkpoint_dir>/checkpoint.pth`）。"""
        return self.checkpoint_dir / "checkpoint.pth"

    @property
    def process_log_path(self) -> Path:
        """当前工作区终端过程日志文件路径（`<checkpoint_dir>/process.txt`）。"""
        return self.checkpoint_dir / "process.txt"

    @property
    def report_path(self) -> Path:
        """当前工作区实验专属评估报告路径（`<checkpoint_dir>/test_results.txt`）。"""
        return self.checkpoint_dir / "test_results.txt"

    @property
    def state_path(self) -> Path:
        """当前工作区结构化机读运行状态路径（`<checkpoint_dir>/run_state.json`）。"""
        return self.checkpoint_dir / "run_state.json"

    @property
    def summary_path(self) -> Path:
        """当前工作区汇总评估结果追加路径（`<output_dir>/result_classification.txt`）。"""
        return self.output_dir / "result_classification.txt"

    @property
    def task_shape_path(self) -> Path:
        """当前工作区训练任务规模记录路径（`<checkpoint_dir>/task_shape.json`）。"""
        return self.checkpoint_dir / "task_shape.json"

    def read_task_shape(self, pretrained_model: str | os.PathLike[str] | None = None) -> TaskShape | None:
        """读取待评权重旁的任务规模记录（指定外部权重时读它所在目录）；没有记录返回 None，本工作区缺记录时告警。"""
        checkpoint = Path(pretrained_model) if pretrained_model else self.checkpoint_path
        record = checkpoint.parent / self.task_shape_path.name
        if not record.is_file():
            if not pretrained_model:
                print(f"[Warning] 没有训练任务规模记录 {record}，改从 TEST 标签推断类别数与标签页数。")
            return None
        return TaskShape(**json.loads(record.read_text(encoding="utf-8")))

    def open_best_checkpoint(self, *, resumed: bool, task_shape: TaskShape) -> BestCheckpoint:
        """为一次训练运行开启最佳权重归属。

        参数：
            resumed (bool): 是否接管工作区现有权重（同目录续训）。
            task_shape (TaskShape): 随首次存出的权重记录的训练任务规模。

        返回：
            BestCheckpoint: 本次运行专属的权重存取对象。
        """
        return BestCheckpoint(self, resumed=resumed, task_shape=task_shape)

    @contextmanager
    def capture_logs(self, *, enabled: bool = True, mode: str = "w") -> Iterator[Path | None]:
        """在上下文内将当前 `sys.stdout`/`sys.stderr` 同步镜像到 `process.txt`，退出时精准恢复原流。

        使用时机：
            `run.py` 在每次迭代开始时包裹配置打印与 `Engine.run()`；
            退出时恢复进入前的 `sys.stdout`/`sys.stderr`（而非 `sys.__stdout__`），
            确保在 pytest `capsys` 等进程内捕获环境下完全安全。

        参数：
            enabled (bool): 是否开启日志镜像；为 False 时不触碰标准流且直接产出 None。
            mode (str): 日志文件打开模式，默认 `'w'`（覆盖写）；追加写可传 `'a'`。

        返回：
            Iterator[Path | None]: 开启时产出 `process.txt` 路径，关闭时产出 None。
        """
        if not enabled:
            yield None
            return

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        prev_stdout = sys.stdout
        prev_stderr = sys.stderr
        # stdout 与 stderr 共享同一文件句柄，避免双句柄维护各自写偏移导致日志互相覆盖
        log_handle = self.process_log_path.open(mode, encoding="utf-8")
        try:
            sys.stdout = _TeeStream(prev_stdout, log_handle)
            sys.stderr = _TeeStream(prev_stderr, log_handle)
            print(f"[Info] Output mirrored to {self.process_log_path}")
            yield self.process_log_path
        finally:
            sys.stdout = prev_stdout
            sys.stderr = prev_stderr
            log_handle.close()

    def prepare_checkpoint(
        self,
        *,
        is_training: bool,
        pretrained_model: str | os.PathLike[str] | None = None,
        use_pretrained: bool = False,
        map_location: str | torch.device = "cpu",
    ) -> CheckpointResolution:
        """按运行模式解析本次实验的权重加载来源与保存路径。

        使用时机：
            `Engine.run()` 启动阶段调用，严格区分外部预训练权重与同目录续训语义：
            - 指定外部 `pretrained_model`：加载该外部文件，`loaded_path` 指向外部文件；
              不继承任何早停基线；
              纯评估模式也不提前创建空的 `checkpoint_dir`。
            - 纯评估模式（未指定外部权重）：加载当前工作区 `checkpoint.pth`。
            - 同目录续训（`is_training=True` 且 `use_pretrained=True` 且本地权重存在）：
              加载当前工作区 `checkpoint.pth`，早停基线由训练循环当场在 VALID 上评出。
            - 全新训练：创建 `checkpoint_dir` 并返回空权重。

        参数：
            is_training (bool): 是否为训练模式；False 表示纯评估模式。
            pretrained_model (str | os.PathLike[str] | None): 可选外部预训练权重路径。
            use_pretrained (bool): 训练模式下是否尝试从当前工作区续训，默认 False。
            map_location (str | torch.device): 张量加载目标设备，默认 `'cpu'`。

        返回：
            CheckpointResolution: 包含解包后权重、续训标记、保存路径与实际加载路径的不可变快照。
        """
        if pretrained_model:
            load_path = Path(pretrained_model)
            if is_training:
                self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Model] Loading checkpoint: {load_path}")
            state_dict = load_checkpoint_state_dict(load_path, map_location=map_location)
            return CheckpointResolution(
                state_dict=state_dict,
                resumed=False,
                save_path=self.checkpoint_path,
                loaded_path=load_path,
            )

        if not is_training:
            print(f"[Model] Loading checkpoint: {self.checkpoint_path}")
            state_dict = load_checkpoint_state_dict(self.checkpoint_path, map_location=map_location)
            return CheckpointResolution(
                state_dict=state_dict,
                resumed=False,
                save_path=self.checkpoint_path,
                loaded_path=self.checkpoint_path,
            )

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if use_pretrained and self.checkpoint_path.is_file():
            print(f"[Model] Loading checkpoint: {self.checkpoint_path}")
            state_dict = load_checkpoint_state_dict(self.checkpoint_path, map_location=map_location)
            return CheckpointResolution(
                state_dict=state_dict,
                resumed=True,
                save_path=self.checkpoint_path,
                loaded_path=self.checkpoint_path,
            )

        if use_pretrained:
            # 带开关后缀的目录是后来的命名，此前的权重还在不带后缀的旧目录里
            suffixed = any(tag in self.setting for tag in ("_train_time_prefix=", "_prefix_sampling="))
            hint = "；此前训练的权重若在不带开关后缀的旧目录里，需先改名为本目录再续训" if suffixed else ""
            print(f"[Warning] 续训找不到权重 {self.checkpoint_path}，改为从头训练{hint}。")

        return CheckpointResolution(
            state_dict=None,
            resumed=False,
            save_path=self.checkpoint_path,
            loaded_path=None,
        )

    def read_state(self) -> dict[str, Any] | None:
        """读取工作区结构化运行状态 `run_state.json`。

        使用时机：
            供下游统计/绘图脚本直接读取机读指标，无需正则抓取 `test_results.txt`。

        参数：
            无

        返回：
            dict[str, Any] | None: 解析后的 JSON 字典；文件不存在或解析失败时返回 None。
        """
        if not self.state_path.is_file():
            return None
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def record_result(self, summary: RunSummary) -> str:
        """打印测试指标、写入训练报告与状态文件并追加汇总文件。

        使用时机：
            训练运行的 `Engine.test()` 计算完测试集指标后调用。

        参数：
            summary (RunSummary): 实验汇总数据快照。

        返回：
            str: 实际写入磁盘的完整文本报告正文。
        """
        _print_result(summary)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        report_text = format_report(summary, timestamp=timestamp)

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(report_text, encoding="utf-8")
        print(f"[File] Saved test results to {self.report_path}")

        state_payload: dict[str, Any] = {
            "schema_version": 1,
            "setting": summary.setting,
            "timestamp": timestamp,
            **_metrics_payload(summary.metrics),
            "best_val_score": _finite_float_or_none(summary.best_val_score),
            "train_loss": _finite_float_or_none(summary.train_loss),
            "vali_loss": _finite_float_or_none(summary.vali_loss),
            "total_train_time": _finite_float_or_none(summary.total_train_time),
            "train_epochs": summary.train_epochs,
            "num_params": summary.num_params,
            "checkpoint_size_mb": _finite_float_or_none(_get_file_size_mb(summary.checkpoint_file)),
            "abort_reason": summary.abort_reason,
        }
        self._write_json(self.state_path, state_payload)
        print(f"[File] Saved structured run state to {self.state_path}")

        self._append_summary(report_text)
        return report_text

    def record_evaluation(self, summary: RunSummary, *, time_percent: float) -> Path:
        """写入一份 Evaluation Record 并追加汇总文件，不改动训练报告与状态文件。

        使用时机：
            纯评估运行的 `Engine.test()` 计算完测试集指标后调用。

        参数：
            summary (RunSummary): 评估汇总快照，`checkpoint_file` 为被评权重。
            time_percent (float): 评估所用的时间百分比（全长为 100）。

        返回：
            Path: `<checkpoint_dir>/eval_p<百分比>.json`；同名记录直接覆盖。
        """
        _print_result(summary)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        checkpoint = (
            None if summary.checkpoint_file is None else str(Path(summary.checkpoint_file).resolve())
        )
        record_path = self.checkpoint_dir / f"eval_p{time_percent:g}.json"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._write_json(
            record_path,
            {
                "setting": summary.setting,
                "timestamp": timestamp,
                "time_percent": time_percent,
                "checkpoint": checkpoint,
                **_metrics_payload(summary.metrics),
                "num_params": summary.num_params,
            },
        )
        print(f"[File] Saved evaluation record to {record_path}")

        report_text = format_report(summary, timestamp=timestamp)
        self._append_summary(f"{report_text}Checkpoint: {checkpoint}\nTime Percent: {time_percent:g}\n")
        return record_path

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        """以统一格式写出 UTF-8 JSON（先写临时文件再原子替换，中断时不留半份内容）。"""
        staging = path.with_name(path.name + ".tmp")
        staging.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(staging, path)

    def _append_summary(self, text: str) -> None:
        """将报告正文追加到汇总文件。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.summary_path.open("a", encoding="utf-8") as handle:
            handle.write(text)
        print(f"[File] Appended test results to {self.summary_path}")

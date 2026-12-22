"""实验产物工作区（Run Workspace）：收口目录命名、日志分流、Checkpoint 解析与评估报告读写。"""
from __future__ import annotations

import datetime
import os
import re
import sys
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import datetime
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import torch

from util.checkpoint import load_checkpoint_state_dict
from util.metrics import EvalMetrics, primary_metric_name
from util.paths import ProjectPaths


@dataclass(frozen=True)
class CheckpointResolution:
    """一次运行在启动阶段解析出的权重加载与保存信息快照。

    使用时机：
        由 `RunWorkspace.prepare_checkpoint()` 返回，供 `Engine.run()` 决定加载哪些权重、
        是否继承历史早停基线，以及最终测试报告应统计哪个权重文件的磁盘体积。
    """

    state_dict: OrderedDict[str, torch.Tensor] | None
    best_score: float | None
    save_path: Path
    loaded_path: Path | None


@dataclass(frozen=True)
class RunSummary:
    """单次实验评估结果的不可变汇总快照。

    使用时机：
        测试阶段（`Engine.test()`）结束后组装，交给 `RunWorkspace.record_result()` 打印并落盘。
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
    """根据显式实验元信息拼装确定性的模型无关实验目录名。

    使用时机：
        内部辅助函数，由 `RunWorkspace.from_params()` 调用。

    参数：
        model (str): 模型名称（如 `'DF'`、`'STMWF'`、`'CountMambaCNN'`）。
        dataset_id (str): 数据集标识（如 `'DF95'`、`'ATOM18'`）。
        description (str): 实验简短描述（如 `'undefended'`、`'lad_insert20'`）。
        weight_decay (float): 权重衰减系数。
        itr (int): 计划总重复迭代次数。
        itr_idx (int): 当前迭代序号（从 0 开始）。
        label_smoothing (float | None): 可选标签平滑系数；为 None 时省略 `_ls...` 段。
        extra_tags (Sequence[str]): 可选附加变体标签序列，空字符串会被忽略。

    返回：
        str: `{model}_{dataset_id}_{description}[_{extra_tags}][_ls{label_smoothing}]_wd{weight_decay}_it{itr}_{itr_idx}`。
    """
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


def _get_file_size_mb(file_path: str | os.PathLike[str] | None) -> float | None:
    """获取指定权重文件的磁盘占用大小（单位：MB）。

    使用时机：
        内部辅助函数，供报告格式化与终端打印共享。

    参数：
        file_path (str | os.PathLike[str] | None): 权重文件路径；为 None 或不存在时返回 None。

    返回：
        float | None: 文件大小（MB），或 None。
    """
    if file_path is None:
        return None
    path = Path(file_path)
    if not path.is_file():
        return None
    return path.stat().st_size / 1024 / 1024


def format_report(summary: RunSummary, *, timestamp: str | None = None) -> str:
    """将 `RunSummary` 渲染为标准文本评估报告（纯函数，无磁盘 I/O）。

    使用时机：
        由 `RunWorkspace.record_result()` 调用生成落盘文本，也可在测试中直接校验格式。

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
    lines.append("=" * 60)
    return "\n".join(lines) + "\n"


def _print_result(summary: RunSummary) -> None:
    """在终端打印测试集评估指标、模型参数量与权重文件大小。

    使用时机：
        内部辅助函数，由 `RunWorkspace.record_result()` 调用。

    参数：
        summary (RunSummary): 实验汇总数据快照。

    返回：
        None
    """
    for line in summary.metrics.format_lines(decimals=4):
        print(f"[Result] {line}")
    print(f"[Result] Parameters: {summary.num_params}")
    size = _get_file_size_mb(summary.checkpoint_file)
    print(f"[Result] Checkpoint Size: {size:.2f}MB" if size is not None else "[Result] Checkpoint Size: N/A")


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
        num_tabs: int = 1,
        map_location: str | torch.device = "cpu",
    ) -> CheckpointResolution:
        """按运行模式解析本次实验的权重加载来源、早停历史基线与保存路径。

        使用时机：
            `Engine.run()` 启动阶段调用，严格区分外部预训练权重与同目录续训语义：
            - 指定外部 `pretrained_model`：加载该外部文件，`loaded_path` 指向外部文件；
              不读取当前工作区的历史 `test_results.txt`（避免微调被旧实验分数锁死早停）；
              纯评估模式也不提前创建空的 `checkpoint_dir`。
            - 纯评估模式（未指定外部权重）：加载当前工作区 `checkpoint.pth`。
            - 同目录续训（`is_training=True` 且 `use_pretrained=True` 且本地权重存在）：
              加载当前工作区 `checkpoint.pth`，并解析同目录 `test_results.txt` 作为早停基线。
            - 全新训练：创建 `checkpoint_dir` 并返回空权重与空基线。

        参数：
            is_training (bool): 是否为训练模式；False 表示纯评估模式。
            pretrained_model (str | os.PathLike[str] | None): 可选外部预训练权重路径。
            use_pretrained (bool): 训练模式下是否尝试从当前工作区续训，默认 False。
            num_tabs (int): 标签页数，仅在同目录续训时用于解析 `F1` 或 `AP@K`。
            map_location (str | torch.device): 张量加载目标设备，默认 `'cpu'`。

        返回：
            CheckpointResolution: 包含解包后权重、历史基线、保存路径与实际加载路径的不可变快照。
        """
        if pretrained_model:
            load_path = Path(pretrained_model)
            if is_training:
                self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Model] Loading checkpoint: {load_path}")
            state_dict = load_checkpoint_state_dict(load_path, map_location=map_location)
            return CheckpointResolution(
                state_dict=state_dict,
                best_score=None,
                save_path=self.checkpoint_path,
                loaded_path=load_path,
            )

        if not is_training:
            print(f"[Model] Loading checkpoint: {self.checkpoint_path}")
            state_dict = load_checkpoint_state_dict(self.checkpoint_path, map_location=map_location)
            return CheckpointResolution(
                state_dict=state_dict,
                best_score=None,
                save_path=self.checkpoint_path,
                loaded_path=self.checkpoint_path,
            )

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if use_pretrained and self.checkpoint_path.is_file():
            print(f"[Model] Loading checkpoint: {self.checkpoint_path}")
            state_dict = load_checkpoint_state_dict(self.checkpoint_path, map_location=map_location)
            best_score = self.read_best_metric(num_tabs=num_tabs)
            return CheckpointResolution(
                state_dict=state_dict,
                best_score=best_score,
                save_path=self.checkpoint_path,
                loaded_path=self.checkpoint_path,
            )

        return CheckpointResolution(
            state_dict=None,
            best_score=None,
            save_path=self.checkpoint_path,
            loaded_path=None,
        )

    def read_state(self) -> dict[str, Any] | None:
        """读取工作区结构化运行状态 `run_state.json`。

        使用时机：
            供 `read_best_metric()` 恢复验证集早停基线，以及下游统计/绘图脚本直接读取
            机读指标而无需正则抓取 `test_results.txt`。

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
        """打印测试指标、写入 `test_results.txt` / `run_state.json` 并追加汇总文件。

        使用时机：
            `Engine.test()` 计算完测试集指标后调用。纯评估模式（`best_val_score=None`）
            若工作区已有同 `num_tabs` 的 `run_state.json`，会自动保留其历史 `best_val_score`，
            避免纯评估覆盖训练期留存的验证集早停基线。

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

        best_val_score = _finite_float_or_none(summary.best_val_score)
        if best_val_score is None:
            # 纯评估模式不覆盖已有训练记录的验证集最优分数，保证后续续训基线语义不被污染
            prev_state = self.read_state()
            if prev_state is not None and prev_state.get("num_tabs") == summary.metrics.num_tabs:
                best_val_score = _finite_float_or_none(prev_state.get("best_val_score"))

        state_payload: dict[str, Any] = {
            "schema_version": 1,
            "setting": summary.setting,
            "timestamp": timestamp,
            "num_tabs": summary.metrics.num_tabs,
            "primary_metric": summary.metrics.primary_metric_name,
            "best_val_score": best_val_score,
            "test_primary_score": _finite_float_or_none(summary.metrics.primary_score),
            "test_metrics": {
                key: _finite_float_or_none(val) for key, val in summary.metrics.items()
            },
            "train_loss": _finite_float_or_none(summary.train_loss),
            "vali_loss": _finite_float_or_none(summary.vali_loss),
            "total_train_time": _finite_float_or_none(summary.total_train_time),
            "train_epochs": summary.train_epochs,
            "num_params": summary.num_params,
            "checkpoint_size_mb": _finite_float_or_none(_get_file_size_mb(summary.checkpoint_file)),
        }
        self.state_path.write_text(
            json.dumps(state_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[File] Saved structured run state to {self.state_path}")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        # 直接复用内存中的 report_text 追加写入汇总文件，避免多余的二次磁盘读取
        with self.summary_path.open("a", encoding="utf-8") as handle:
            handle.write(report_text)
        print(f"[File] Appended test results to {self.summary_path}")

        return report_text

    def read_best_metric(self, *, num_tabs: int = 1) -> float | None:
        """读取工作区历史最佳早停基线（优先 `run_state.json` 的 `best_val_score`，兜底旧文本）。

        使用时机：
            同目录续训时由 `prepare_checkpoint()` 调用，为 `EarlyStopping` 恢复历史最佳基线。
            优先读取结构化 `run_state.json` 中记录的验证集最佳指标 `best_val_score`，
            从而彻底分离验证集早停基线与测试集评估结果；若 `run_state.json` 缺失则回退
            解析历史 `test_results.txt`。

        参数：
            num_tabs (int): 标签页数；`1` 匹配 `F1`，`> 1` 匹配 `AP@{num_tabs}`。

        返回：
            float | None: 解析到的指标浮点数；文件不存在或解析失败时返回 None。
        """
        metric_label = primary_metric_name(num_tabs)
        state = self.read_state()
        if state is not None and state.get("num_tabs") == num_tabs:
            val_score = _finite_float_or_none(state.get("best_val_score"))
            if val_score is not None:
                print(f"[EarlyStopping] Loaded previous best val {metric_label}: {val_score:.4f}")
                return val_score
            test_score = _finite_float_or_none(state.get("test_primary_score"))
            if test_score is not None:
                print(f"[EarlyStopping] Loaded previous test {metric_label}: {test_score:.4f}")
                return test_score

        if not self.report_path.is_file():
            return None

        try:
            content = self.report_path.read_text(encoding="utf-8")
            match = re.search(rf"{re.escape(metric_label)}[=:]\s*([\d.]+)", content, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                print(f"[EarlyStopping] Loaded previous best {metric_label}: {score:.4f}")
                return score
        except Exception:
            print("[Warning] Failed to parse previous best metric; starting from scratch.")
        return None

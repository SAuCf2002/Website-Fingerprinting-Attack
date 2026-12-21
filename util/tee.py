"""标准输出/错误分流重定向工具：将终端日志同步实时写入过程日志文件。"""
from __future__ import annotations

import os
import sys

# 保存进程启动时的原始标准输出与标准错误流，避免多次重定向产生嵌套包装
_ORIGINAL_STDOUT = sys.__stdout__
_ORIGINAL_STDERR = sys.__stderr__


class TeeOutput:
    """类似 Unix `tee` 的流包装器，将写入内容同时输出到终端和文件。

    使用时机：
        由 `output_redirection` 内部实例化并替换 `sys.stdout` / `sys.stderr`。
    """

    def __init__(self, terminal, file) -> None:
        """初始化分流输出对象。

        参数：
            terminal (TextIO): 原始终端输出流（如 `sys.__stdout__` 或 `sys.__stderr__`）。
            file (TextIO): 已打开的目标日志文件句柄。

        返回：
            None
        """
        self.terminal = terminal
        self.file = file

    @property
    def encoding(self) -> str:
        """代理底层终端编码，兼容 `tqdm` 等依赖标准 `TextIO` 属性的库。"""
        return getattr(self.terminal, "encoding", "utf-8")

    def isatty(self) -> bool:
        """代理底层终端 TTY 状态判断，兼容进度条与终端着色工具。"""
        return bool(getattr(self.terminal, "isatty", lambda: False)())

    def write(self, message: str) -> int:
        """将消息同时写入终端与日志文件并立即刷新文件缓冲区。

        使用时机：
            由 Python `print()` 或标准输出写入自动触发。

        参数：
            message (str): 待输出的字符串片段。

        返回：
            int: 写入的字符长度（符合 `io.TextIOBase.write` 契约）。
        """
        self.terminal.write(message)
        self.file.write(message)
        # 立即 flush 保证长训练任务异常中断时日志文件不丢失最后几行报错
        self.file.flush()
        return len(message)

    def flush(self) -> None:
        """同时刷新终端与文件缓冲区。

        使用时机：
            由 Python 运行时或显式 `sys.stdout.flush()` 调用。

        参数：
            无

        返回：
            None
        """
        self.terminal.flush()
        self.file.flush()


def restore_output() -> None:
    """关闭当前重定向日志文件句柄，并将 `sys.stdout` / `sys.stderr` 恢复为原始流。

    使用时机：
        实验结束清理阶段或单元测试收尾时调用，防止全局标准输出句柄泄漏。

    参数：
        无

    返回：
        None
    """
    if isinstance(sys.stdout, TeeOutput) and not sys.stdout.file.closed:
        sys.stdout.file.close()
    if isinstance(sys.stderr, TeeOutput) and not sys.stderr.file.closed:
        sys.stderr.file.close()
    sys.stdout = _ORIGINAL_STDOUT
    sys.stderr = _ORIGINAL_STDERR


def output_redirection(log_file: str | os.PathLike[str], mode: str = "w") -> None:
    """将当前进程的 `sys.stdout` 和 `sys.stderr` 重定向为同时输出到终端与指定日志文件。

    使用时机：
        每次实验迭代开始时（确定了 `setting` 输出目录后）调用，将完整训练/评估日志保存到 `process.txt`。

    参数：
        log_file (str | os.PathLike[str]): 目标日志文件路径（父目录不存在时会自动创建）。
        mode (str): 文件打开模式，默认 `'w'`（覆盖写）；续训追加时可传 `'a'`。

    返回：
        None: 原地替换 `sys.stdout` 与 `sys.stderr`；若之前已重定向则会先安全关闭旧日志文件句柄，防止跨迭代串写。
    """
    path = os.fspath(log_file)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # 若上一次迭代已打开 TeeOutput，先关闭旧文件句柄避免句柄泄漏与跨实验串写
    restore_output()
    # stdout 与 stderr 共享同一文件句柄，避免双句柄各自维护写偏移量导致内容互相覆盖
    log = open(path, mode, encoding="utf-8")
    sys.stdout = TeeOutput(_ORIGINAL_STDOUT, log)
    sys.stderr = TeeOutput(_ORIGINAL_STDERR, log)
    print(f"[Info] Output mirrored to {path}")

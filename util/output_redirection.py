"""Tee stdout/stderr output to both terminal and a log file."""
from __future__ import annotations

import os
import sys

_ORIGINAL_STDOUT = sys.__stdout__
_ORIGINAL_STDERR = sys.__stderr__


class TeeOutput:
    def __init__(self, terminal, file) -> None:
        self.terminal = terminal
        self.file = file

    def write(self, message: str) -> None:
        self.terminal.write(message)
        self.file.write(message)
        self.file.flush()

    def flush(self) -> None:
        self.terminal.flush()
        self.file.flush()


def output_redirection(log_file: str | os.PathLike[str], mode: str = "w") -> None:
    path = os.fspath(log_file)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if isinstance(sys.stdout, TeeOutput) and not sys.stdout.file.closed:
        sys.stdout.file.close()
    log = open(path, mode, encoding="utf-8")
    sys.stdout = TeeOutput(_ORIGINAL_STDOUT, log)
    sys.stderr = TeeOutput(_ORIGINAL_STDERR, log)
    print(f"[Info] Output mirrored to {path}")

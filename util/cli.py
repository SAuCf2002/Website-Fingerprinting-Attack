"""命令行布尔参数解析工具（供 argparse `type=str2bool` 使用）。"""
from __future__ import annotations


def str2bool(v: bool | str) -> bool:
    """将常见布尔字符串或 bool 值稳健转换为 Python `bool`。

    使用时机：
        在 `argparse.ArgumentParser.add_argument(..., type=str2bool)` 中注册布尔型命令行选项，
        避免原生 `type=bool` 将非空字符串 `'false'` 误判为 `True` 的常见陷阱。

    参数：
        v (bool | str): 待解析值；支持 `'yes'`/`'true'`/`'t'`/`'y'`/`'1'` 与
            `'no'`/`'false'`/`'f'`/`'n'`/`'0'`（忽略大小写与首尾空白），或直接传入 `bool`。

    返回：
        bool: 转换后的布尔值；遇到无法识别的字符串时抛出 `ValueError`。
    """
    if isinstance(v, bool):
        return v
    lower = v.strip().lower()
    if lower in ("yes", "true", "t", "y", "1"):
        return True
    if lower in ("no", "false", "f", "n", "0"):
        return False
    raise ValueError(f"Invalid boolean value: {v!r}")

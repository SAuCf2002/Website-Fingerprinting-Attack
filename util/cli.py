"""命令行参数解析辅助工具（布尔解析、`--model_arg` 解析与工作区标签格式化）。"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

_TAG_SEPARATOR_RE = re.compile(r"[,/\\:\s]+")


def str2bool(v: bool | str) -> bool:
    """将常见布尔字符串或 bool 值稳健转换为 Python `bool`。

    使用时机：
        在 `argparse.ArgumentParser.add_argument(..., type=str2bool)` 中注册布尔型命令行选项，
        以及在 `engine.config.build_model` 中自动转换 `bool` 类型 `--model_arg` 字符串值，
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


def parse_model_args(raw_args: Sequence[str]) -> dict[str, str]:
    """将可重复传入的 `--model_arg KEY=VALUE` 字符串序列解析为原始键值字典。

    使用时机：
        由 `run.py` 在解析命令行参数时调用，并由 `run_configs/launcher.py` 在推导
        多阶段 `RunWorkspace` 路径时复用，保持解析与重复键覆盖规则的单一事实来源。
        若同一 key 重复出现，后者覆盖前者，以自然兼容启动器 `--` 透传覆盖语义。

    参数：
        raw_args (Sequence[str]): 原始 `KEY=VALUE` 字符串序列。

    返回：
        dict[str, str]: 校验键名合法后的原始字符串键值映射；遇到缺少 `=` 或非法 Python
            标识符键名时立即抛出 `ValueError`。
    """
    parsed: dict[str, str] = {}
    for item in raw_args:
        key, sep, value = item.partition("=")
        if not sep or not key or not key.isidentifier():
            raise ValueError(
                f"Invalid --model_arg entry {item!r}; expected KEY=VALUE with a valid identifier key."
            )
        parsed[key] = value
    return parsed


def format_model_arg_tags(model_args: Mapping[str, str]) -> tuple[str, ...]:
    """根据已解析的 `--model_arg` 映射生成确定性、文件系统安全的 `RunWorkspace` 区分标签。

    使用时机：
        由 `run.py` 与 `run_configs/launcher.py` 构造 `RunWorkspace.from_params(..., extra_tags=...)`
        前调用，确保不同模型变体拥有互不覆盖的确定性实验目录，且无需提前导入模型或编写样板钩子。

    参数：
        model_args (Mapping[str, str]): 已解析的模型专属参数原始字符串映射。

    返回：
        tuple[str, ...]: 按键名字典序排列的 `key=sanitized_value` 标签元组（空映射返回空元组）。
    """
    tags: list[str] = []
    for key, value in sorted(model_args.items()):
        # 将逗号、路径分隔符、冒号与空白统一替换为连字符，保证跨平台目录名安全且确定
        sanitized = _TAG_SEPARATOR_RE.sub("-", value.strip())
        tags.append(f"{key}={sanitized}")
    return tuple(tags)

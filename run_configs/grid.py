"""扁平启动脚本共享的超参数网格展开工具（纯标准库，零额外依赖）。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import itertools


def parse_grid_specs(specs: Sequence[str] | None) -> dict[str, list[str]]:
    """解析命令行 `--grid key=v1,v2 ...` 参数为候选值字典。

    使用时机：
        各模型启动脚本解析 `--grid` 命令行选项时调用。

    参数：
        specs (Sequence[str] | None): 形如 `['learning_rate=1e-3,2e-3', 'batch_size=64,128']` 的列表。

    返回：
        dict[str, list[str]]: 参数名到非空候选值列表的映射；格式非法时抛出 `ValueError`。
    """
    grid: dict[str, list[str]] = {}
    if not specs:
        return grid
    for item in specs:
        if "=" not in item:
            raise ValueError(f"Invalid --grid entry {item!r}; expected 'key=v1,v2'.")
        key, raw_values = item.split("=", 1)
        key = key.strip()
        values = [value.strip() for value in raw_values.split(",") if value.strip()]
        if not key or not values:
            raise ValueError(f"Invalid --grid entry {item!r}; key and values must be non-empty.")
        grid[key] = values
    return grid


def expand_param_grid(
    grid: Mapping[str, Sequence[str]],
) -> list[tuple[str, dict[str, str]]]:
    """将超参数候选字典按笛卡尔积展开为 `(description_suffix, overrides)` 列表。

    使用时机：
        各模型批量启动脚本循环执行实验前调用：
        - 当 `grid` 为空时返回 `[("", {})]`，退化为普通单配置批量运行；
        - 当 `grid` 非空时，为每组超参生成唯一 `description_suffix` 拼入 `--description`，
          防止不同超参组合（如不同学习率）落入同一 `checkpoints/<setting>/` 目录互相覆盖。

    参数：
        grid (Mapping[str, Sequence[str]]): 参数名到候选值序列的映射。

    返回：
        list[tuple[str, dict[str, str]]]: 每项为 `(后缀标签, 覆盖参数字典)`。
    """
    active = {key: list(values) for key, values in grid.items() if values}
    if not active:
        return [("", {})]

    keys = list(active.keys())
    expanded: list[tuple[str, dict[str, str]]] = []
    for combo in itertools.product(*(active[key] for key in keys)):
        overrides = {key: str(val) for key, val in zip(keys, combo)}
        # 将路径分隔符等特殊字符替换为 '-'，确保后缀可安全拼入实验目录名
        tag = "_".join(f"{key}{val.replace('/', '-')}" for key, val in overrides.items())
        expanded.append((tag, overrides))
    return expanded

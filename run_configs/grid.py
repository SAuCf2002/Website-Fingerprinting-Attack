"""扁平启动脚本共享的超参数网格展开工具（纯标准库，支持代码内列表值与 CLI --grid）。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import itertools
from typing import TypeAlias

ParamValue: TypeAlias = str | Sequence[str]


def parse_grid_specs(specs: Sequence[str] | None) -> dict[str, list[str]]:
    """解析命令行 `--grid key=v1,v2 ...` 参数为候选值字典（供 AI/自动化脚本调用）。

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


def expand_config_grid(
    base_args: Mapping[str, ParamValue],
    extra_grid: Mapping[str, Sequence[str]] | None = None,
) -> list[tuple[str, dict[str, str]]]:
    """将配置字典中的列表项与可选 `--grid` 合并按笛卡尔积展开为 `(description_suffix, params)` 列表。

    使用时机：
        各模型批量启动脚本循环执行实验前调用：
        - 人类使用：直接在 `BASE_ARGS` 中把任意参数值写成列表（如 `"learning_rate": ["0.001", "0.002"]`），
          多个列表自动生成笛卡尔积；
        - AI/自动化使用：通过 `extra_grid`（来自 `--grid`）动态覆盖扫参维度而无需改代码；
        - 若全部参数均为单值字符串且 `extra_grid` 为空，返回 `[("", dict(base_args))]`（单次运行）。

    参数：
        base_args (Mapping[str, str | Sequence[str]]): 模型基础参数字典，值可为单值字符串或候选列表。
        extra_grid (Mapping[str, Sequence[str]] | None): 可选命令行 `--grid` 覆盖字典。

    返回：
        list[tuple[str, dict[str, str]]]: 每项为 `(唯一后缀标签, 展开后的纯字符串参数字典)`。
    """
    fixed_params: dict[str, str] = {}
    sweep_axes: dict[str, list[str]] = {}

    for key, value in base_args.items():
        if isinstance(value, str):
            fixed_params[key] = value
        else:
            candidates = [str(v) for v in value]
            if not candidates:
                raise ValueError(f"Sweep list for {key!r} must not be empty.")
            sweep_axes[key] = candidates

    if extra_grid:
        for key, values in extra_grid.items():
            candidates = [str(v) for v in values]
            if not candidates:
                raise ValueError(f"Sweep list for {key!r} must not be empty.")
            fixed_params.pop(key, None)
            sweep_axes[key] = candidates

    if not sweep_axes:
        return [("", fixed_params)]

    axis_keys = list(sweep_axes.keys())
    expanded: list[tuple[str, dict[str, str]]] = []
    for combo in itertools.product(*(sweep_axes[key] for key in axis_keys)):
        combo_overrides = {key: val for key, val in zip(axis_keys, combo)}
        merged = {**fixed_params, **combo_overrides}
        # 仅将参与扫参的维度拼入 description 后缀，确保不同超参组合拥有独立目录
        tag = "_".join(f"{key}{val.replace('/', '-')}" for key, val in combo_overrides.items())
        expanded.append((tag, merged))
    return expanded

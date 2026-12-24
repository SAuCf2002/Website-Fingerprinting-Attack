"""三级路径解析契约：CLI 显式参数 > 环境变量 > 相对默认目录（不读取 .env 文件）。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

# 三个标准根目录对应的环境变量名
ENV_DATA_ROOT = "WFA_DATA_ROOT"
ENV_CHECKPOINT_ROOT = "WFA_CHECKPOINT_ROOT"
ENV_OUTPUT_ROOT = "WFA_OUTPUT_ROOT"

# 未指定 CLI 参数和环境变量时使用的相对默认目录
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_CHECKPOINT_ROOT = Path("checkpoints")
DEFAULT_OUTPUT_ROOT = Path("results")


__all__ = [
    "ENV_DATA_ROOT",
    "ENV_CHECKPOINT_ROOT",
    "ENV_OUTPUT_ROOT",
    "DEFAULT_DATA_ROOT",
    "DEFAULT_CHECKPOINT_ROOT",
    "DEFAULT_OUTPUT_ROOT",
    "ProjectPaths",
    "resolve_project_paths",
]


@dataclass(frozen=True)
class ProjectPaths:
    """解析后的项目三大根目录只读快照（数据集、权重、输出）。"""

    data_root: Path
    checkpoint_root: Path
    output_root: Path


def _normalize_candidate(value: str | os.PathLike[str] | None) -> Path | None:
    """去除首尾空白并展开 `~`；None 或空白返回 None。"""
    if value is None:
        return None
    text = os.fspath(value).strip()
    if not text:
        return None
    # 展开用户主目录符号（如 ~/autodl-tmp/...），但不强制转为绝对路径以保留相对默认语义
    return Path(text).expanduser()


def _resolve_path(
    cli_value: str | os.PathLike[str] | None,
    *,
    env_var: str,
    default: Path,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """解析单个根目录：CLI 值 > 进程环境变量（不读 `.env`）> 默认值；`environ` 供测试注入。"""
    # 第一级：CLI 显式传入参数优先级最高
    resolved = _normalize_candidate(cli_value)
    if resolved is not None:
        return resolved

    # 第二级：读取进程环境变量（不读取 .env 文件）
    source_env = os.environ if environ is None else environ
    resolved = _normalize_candidate(source_env.get(env_var))
    if resolved is not None:
        return resolved

    # 第三级：回退到相对默认路径
    return default


def resolve_project_paths(
    *,
    data_root: str | os.PathLike[str] | None = None,
    checkpoint_root: str | os.PathLike[str] | None = None,
    output_root: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> ProjectPaths:
    """一次性解析数据集、权重和输出三个项目根目录（CLI > 环境变量 > 相对默认目录）。

    使用时机：
        统一 CLI 入口（如 `run.py`）启动初始化阶段，统一解析全部路径配置并注入后续模块。

    参数：
        data_root (str | os.PathLike[str] | None): CLI 显式指定的数据集根目录。
        checkpoint_root (str | os.PathLike[str] | None): CLI 显式指定的权重根目录。
        output_root (str | os.PathLike[str] | None): CLI 显式指定的输出根目录。
        environ (Mapping[str, str] | None): 可选环境变量映射，默认读取 `os.environ`。

    返回：
        ProjectPaths: 包含 `data_root`、`checkpoint_root`、`output_root` 的不可变数据类。
    """
    return ProjectPaths(
        data_root=_resolve_path(
            data_root,
            env_var=ENV_DATA_ROOT,
            default=DEFAULT_DATA_ROOT,
            environ=environ,
        ),
        checkpoint_root=_resolve_path(
            checkpoint_root,
            env_var=ENV_CHECKPOINT_ROOT,
            default=DEFAULT_CHECKPOINT_ROOT,
            environ=environ,
        ),
        output_root=_resolve_path(
            output_root,
            env_var=ENV_OUTPUT_ROOT,
            default=DEFAULT_OUTPUT_ROOT,
            environ=environ,
        ),
    )

"""三级路径解析契约：CLI 显式参数 > 环境变量 > 相对默认目录（不读取 .env 文件）。"""
from __future__ import annotations

from dataclasses import dataclass
import os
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


@dataclass(frozen=True)
class ProjectPaths:
    """解析后的项目三大根目录只读快照（数据集、权重、输出）。"""

    data_root: Path
    checkpoint_root: Path
    output_root: Path


def _normalize_candidate(value: str | os.PathLike[str] | None) -> Path | None:
    """将候选路径规范化为 Path 对象；若为空或全空白字符串则返回 None。

    使用时机：
        内部辅助函数，由 `resolve_path` 在逐级检查 CLI/环境变量/默认值时调用。

    参数：
        value (str | os.PathLike[str] | None): 待检查的原始路径候选值。

    返回：
        Path | None: 去除首尾空白并展开 `~` 后的 Path；若输入为 None 或空白则返回 None。
    """
    if value is None:
        return None
    text = os.fspath(value).strip()
    if not text:
        return None
    # 展开用户主目录符号（如 ~/autodl-tmp/...），但不强制转为绝对路径以保留相对默认语义
    return Path(text).expanduser()


def resolve_path(
    cli_value: str | os.PathLike[str] | None = None,
    *,
    env_var: str | None = None,
    default: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """按三级优先级解析单个路径：CLI 显式参数 > 环境变量 > 相对默认值。

    使用时机：
        任何需要外部路径注入的入口脚本或模块，避免在源码中硬编码宿主机绝对路径。
        注意：本函数直接读取进程环境变量，不会解析磁盘上的 `.env` 文件。

    参数：
        cli_value (str | os.PathLike[str] | None): 最高优先级，来自命令行显式传入的路径参数。
        env_var (str | None): 第二优先级，待读取的环境变量名（如 `"WFA_DATA_ROOT"`）。
        default (str | os.PathLike[str] | None): 最低优先级，前两级均缺失或为空白时的回退默认路径。
        environ (Mapping[str, str] | None): 可选自定义环境变量映射（主要用于单元测试注入）；
            为 None 时默认读取 `os.environ`。

    返回：
        Path: 按优先级命中的规范化路径对象。若三级均为空则抛出 `ValueError`。
    """
    # 第一级：CLI 显式传入参数优先级最高
    resolved = _normalize_candidate(cli_value)
    if resolved is not None:
        return resolved

    # 第二级：读取进程环境变量（不读取 .env 文件）
    if env_var:
        source_env = os.environ if environ is None else environ
        resolved = _normalize_candidate(source_env.get(env_var))
        if resolved is not None:
            return resolved

    # 第三级：回退到相对默认路径
    resolved = _normalize_candidate(default)
    if resolved is not None:
        return resolved

    raise ValueError(
        f"Unable to resolve path: CLI value, env var {env_var!r}, and default are all empty."
    )


def resolve_data_root(
    cli_value: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """解析数据集根目录（优先级：CLI > WFA_DATA_ROOT > ./data）。

    使用时机：
        数据准备脚本或数据加载器需要定位 Raw Trace / Defended Trace / Model Feature Dataset 根目录时调用。

    参数：
        cli_value (str | os.PathLike[str] | None): CLI 显式指定的数据根目录。
        environ (Mapping[str, str] | None): 可选环境变量映射，默认读取 `os.environ`。

    返回：
        Path: 解析后的数据集根目录路径。
    """
    return resolve_path(
        cli_value,
        env_var=ENV_DATA_ROOT,
        default=DEFAULT_DATA_ROOT,
        environ=environ,
    )


def resolve_checkpoint_root(
    cli_value: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """解析模型权重根目录（优先级：CLI > WFA_CHECKPOINT_ROOT > ./checkpoints）。

    使用时机：
        训练保存最佳权重或评估加载预训练权重，需要定位权重根目录时调用。

    参数：
        cli_value (str | os.PathLike[str] | None): CLI 显式指定的权重根目录。
        environ (Mapping[str, str] | None): 可选环境变量映射，默认读取 `os.environ`。

    返回：
        Path: 解析后的权重根目录路径。
    """
    return resolve_path(
        cli_value,
        env_var=ENV_CHECKPOINT_ROOT,
        default=DEFAULT_CHECKPOINT_ROOT,
        environ=environ,
    )


def resolve_output_root(
    cli_value: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """解析实验结果输出根目录（优先级：CLI > WFA_OUTPUT_ROOT > ./results）。

    使用时机：
        保存评估文本报告、日志或概率导出文件，需要定位输出根目录时调用。

    参数：
        cli_value (str | os.PathLike[str] | None): CLI 显式指定的输出根目录。
        environ (Mapping[str, str] | None): 可选环境变量映射，默认读取 `os.environ`。

    返回：
        Path: 解析后的输出根目录路径。
    """
    return resolve_path(
        cli_value,
        env_var=ENV_OUTPUT_ROOT,
        default=DEFAULT_OUTPUT_ROOT,
        environ=environ,
    )


def resolve_project_paths(
    *,
    data_root: str | os.PathLike[str] | None = None,
    checkpoint_root: str | os.PathLike[str] | None = None,
    output_root: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> ProjectPaths:
    """一次性解析数据集、权重和输出三个项目根目录。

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
        data_root=resolve_data_root(data_root, environ=environ),
        checkpoint_root=resolve_checkpoint_root(checkpoint_root, environ=environ),
        output_root=resolve_output_root(output_root, environ=environ),
    )

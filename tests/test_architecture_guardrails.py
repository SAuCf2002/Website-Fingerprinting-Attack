"""全仓库架构依赖守卫测试（AST 静态扫描 `model/<ModelName>/*.py`）。

覆盖以下机械性约束（无需依赖人工 code-review 肉眼排查）：
1. 零反向依赖：任意模型包不得导入 `engine`（单向依赖 `engine/ -> model/`）；
2. 零跨模型导入（ADR-0001）：`model/<A>/` 不得导入 `model.<B>`；
3. 延迟 CUDA / 轻量依赖隔离：模型模块顶层不得直接导入 `mamba_ssm`、`triton`、`causal_conv1d`、`timm`。
"""
from __future__ import annotations

import ast
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent.parent / "model"
FORBIDDEN_TOP_LEVEL_DEPS = frozenset({"mamba_ssm", "triton", "causal_conv1d", "timm"})


def _iter_model_files() -> list[tuple[str, Path]]:
    """收集 `model/<ModelName>/` 下的全部 Python 源文件（排除 `__pycache__`）。"""
    files: list[tuple[str, Path]] = []
    for pkg_dir in sorted(MODEL_ROOT.iterdir()):
        if not pkg_dir.is_dir() or pkg_dir.name.startswith("__"):
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" not in py_file.parts:
                files.append((pkg_dir.name, py_file))
    return files


def _imported_module_names(node: ast.AST) -> list[str]:
    """从单条 Import / ImportFrom AST 节点提取完整模块名列表。"""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]
    return []


def test_model_packages_obey_unidirectional_and_self_contained_imports() -> None:
    """校验所有模型包零反向导入 engine，且零跨模型 `model.<Other>` 导入。"""
    model_files = _iter_model_files()
    assert model_files, "Expected at least one model package under model/."

    violations: list[str] = []
    for model_name, py_file in model_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            for mod_name in _imported_module_names(node):
                parts = mod_name.split(".")
                if parts[0] == "engine":
                    violations.append(f"{py_file.relative_to(MODEL_ROOT.parent)} imports {mod_name!r} (reverse dep)")
                elif parts[0] == "model" and len(parts) >= 2 and parts[1] != model_name:
                    violations.append(
                        f"{py_file.relative_to(MODEL_ROOT.parent)} imports {mod_name!r} (cross-model dep)"
                    )

    assert violations == [], "Architecture import violations:\n" + "\n".join(violations)


def test_model_packages_defer_heavy_cuda_and_vision_imports() -> None:
    """校验所有模型包顶层不直接导入 mamba_ssm / triton / causal_conv1d / timm。"""
    violations: list[str] = []
    for _model_name, py_file in _iter_model_files():
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        # 仅检查模块顶层语句（函数/方法体内的延迟导入合法）
        for stmt in tree.body:
            if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            for mod_name in _imported_module_names(stmt):
                top_pkg = mod_name.split(".")[0]
                if top_pkg in FORBIDDEN_TOP_LEVEL_DEPS:
                    violations.append(
                        f"{py_file.relative_to(MODEL_ROOT.parent)} has top-level import {mod_name!r}"
                    )

    assert violations == [], "Top-level heavy dependency violations:\n" + "\n".join(violations)

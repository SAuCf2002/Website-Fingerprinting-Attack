"""实验运行目录名（setting）生成器：模型无关的通用目录命名模板。"""
from __future__ import annotations

from collections.abc import Sequence


def get_setting(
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
    """根据显式实验元信息拼装确定性的实验目录名，用于隔离权重与日志产物。

    使用时机：
        统一入口（`run.py`）每次迭代（随机种子循环）开始时调用，生成的 `setting` 字符串
        将作为 `checkpoints/<setting>/` 和 `results/<setting>/` 的子目录名。
        本函数完全模型无关：不含模型名分支，需要区分特定变体时由调用方通过 `extra_tags` 传入。

    参数：
        model (str): 模型名称（如 `'DF'`、`'STMWF'`、`'CountMambaCNN'`）。
        dataset_id (str): 数据集标识（如 `'DF95'`、`'ATOM18'`）。
        description (str): 本次实验简短描述（如 `'undefended'`、`'lad_insert20'`）。
        weight_decay (float): 权重衰减系数。
        itr (int): 计划总重复迭代次数。
        itr_idx (int): 当前迭代序号（从 0 开始）。
        label_smoothing (float | None): 可选标签平滑系数；为 None 时省略 `_ls...` 字段（如 Holmes）。
        extra_tags (Sequence[str]): 可选的附加变体标签序列（如 `('attn16-4', 'preln')`），空字符串会被自动忽略。

    返回：
        str: 确定性的实验目录名称字符串，格式为
            `{model}_{dataset_id}_{description}[_{extra_tags}][_ls{label_smoothing}]_wd{weight_decay}_it{itr}_{itr_idx}`。
    """
    parts = [model, dataset_id, description]
    parts.extend(tag for tag in extra_tags if tag)
    if label_smoothing is not None:
        parts.append(f"ls{label_smoothing}")
    parts.append(f"wd{weight_decay}")
    parts.append(f"it{itr}_{itr_idx}")
    return "_".join(parts)

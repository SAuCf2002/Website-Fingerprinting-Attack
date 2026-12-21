"""格式化打印实验解析后的全部命令行参数。"""
from __future__ import annotations

from typing import Any


def print_args(args: Any) -> None:
    """按字母顺序逐行打印 `args` 中的所有参数键值对，便于日志留痕与复现排查。

    使用时机：
        统一入口（`run.py`）解析完命令行参数并完成日志重定向后、正式训练/测试前调用。

    参数：
        args (Any): `argparse.Namespace` 或任意支持 `vars(args)` 的配置对象。

    返回：
        None: 直接打印到标准输出。
    """
    print("=" * 60)
    print("Experiment Arguments")
    print("=" * 60)
    for key, value in sorted(vars(args).items()):
        print(f"  {key:<30} {value}")
    print("=" * 60)

"""Pretty-print resolved experiment arguments."""
from __future__ import annotations

from typing import Any


def print_args(args: Any) -> None:
    print("=" * 60)
    print("Experiment Arguments")
    print("=" * 60)
    for key, value in sorted(vars(args).items()):
        print(f"  {key:<30} {value}")
    print("=" * 60)

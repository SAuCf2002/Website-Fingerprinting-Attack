"""Boolean CLI argument parser for argparse."""
from __future__ import annotations


def str2bool(v: bool | str) -> bool:
    if isinstance(v, bool):
        return v
    lower = v.strip().lower()
    if lower in ("yes", "true", "t", "y", "1"):
        return True
    if lower in ("no", "false", "f", "n", "0"):
        return False
    raise ValueError(f"Invalid boolean value: {v!r}")

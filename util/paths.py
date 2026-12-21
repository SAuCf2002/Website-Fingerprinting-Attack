"""Three-tier path resolution: explicit CLI argument > environment variable > relative default."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping

ENV_DATA_ROOT = "WFA_DATA_ROOT"
ENV_CHECKPOINT_ROOT = "WFA_CHECKPOINT_ROOT"
ENV_OUTPUT_ROOT = "WFA_OUTPUT_ROOT"

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_CHECKPOINT_ROOT = Path("checkpoints")
DEFAULT_OUTPUT_ROOT = Path("results")


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved root directories for datasets, checkpoints, and outputs."""

    data_root: Path
    checkpoint_root: Path
    output_root: Path


def _normalize_candidate(value: str | os.PathLike[str] | None) -> Path | None:
    if value is None:
        return None
    text = os.fspath(value).strip()
    if not text:
        return None
    return Path(text).expanduser()


def resolve_path(
    cli_value: str | os.PathLike[str] | None = None,
    *,
    env_var: str | None = None,
    default: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a path with priority: CLI argument > environment variable > default.

    Does not read any `.env` file from disk.
    """
    resolved = _normalize_candidate(cli_value)
    if resolved is not None:
        return resolved

    if env_var:
        source_env = os.environ if environ is None else environ
        resolved = _normalize_candidate(source_env.get(env_var))
        if resolved is not None:
            return resolved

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
    return ProjectPaths(
        data_root=resolve_data_root(data_root, environ=environ),
        checkpoint_root=resolve_checkpoint_root(checkpoint_root, environ=environ),
        output_root=resolve_output_root(output_root, environ=environ),
    )

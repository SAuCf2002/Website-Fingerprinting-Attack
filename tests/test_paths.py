"""Contract tests for the three-tier path resolution module (util.paths)."""
from pathlib import Path

import pytest

from util.paths import (
    DEFAULT_CHECKPOINT_ROOT,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT_ROOT,
    ENV_CHECKPOINT_ROOT,
    ENV_DATA_ROOT,
    ENV_OUTPUT_ROOT,
    ProjectPaths,
    resolve_checkpoint_root,
    resolve_data_root,
    resolve_output_root,
    resolve_path,
    resolve_project_paths,
)


def test_cli_argument_overrides_environment_and_default():
    env = {ENV_DATA_ROOT: "/env/data"}
    resolved = resolve_data_root("/cli/data", environ=env)
    assert resolved == Path("/cli/data")


def test_environment_variable_overrides_default_when_cli_omitted():
    env = {
        ENV_DATA_ROOT: "/env/data",
        ENV_CHECKPOINT_ROOT: "/env/ckpts",
        ENV_OUTPUT_ROOT: "/env/outputs",
    }
    paths = resolve_project_paths(environ=env)
    assert paths == ProjectPaths(
        data_root=Path("/env/data"),
        checkpoint_root=Path("/env/ckpts"),
        output_root=Path("/env/outputs"),
    )


def test_relative_defaults_used_when_cli_and_env_absent():
    paths = resolve_project_paths(environ={})
    assert paths.data_root == DEFAULT_DATA_ROOT
    assert paths.checkpoint_root == DEFAULT_CHECKPOINT_ROOT
    assert paths.output_root == DEFAULT_OUTPUT_ROOT
    assert not paths.data_root.is_absolute()
    assert not paths.checkpoint_root.is_absolute()
    assert not paths.output_root.is_absolute()


def test_blank_cli_and_env_values_fall_through_to_next_tier():
    env = {ENV_CHECKPOINT_ROOT: "   "}
    assert resolve_checkpoint_root("  ", environ=env) == DEFAULT_CHECKPOINT_ROOT
    assert resolve_output_root("", environ={ENV_OUTPUT_ROOT: "/env/out"}) == Path("/env/out")


def test_library_does_not_read_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("WFA_DATA_ROOT=/should/not/be/loaded\n", encoding="utf-8")
    monkeypatch.delenv(ENV_DATA_ROOT, raising=False)
    assert resolve_data_root() == DEFAULT_DATA_ROOT


def test_resolve_path_raises_when_all_tiers_missing():
    with pytest.raises(ValueError):
        resolve_path(None, env_var="WFA_UNSET_VAR", default=None, environ={})

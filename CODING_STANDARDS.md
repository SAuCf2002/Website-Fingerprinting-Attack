# Coding Standards

Judgement-call standards enforced during implementation and `code-review` (Standards axis). Mechanical checks belong in `pyproject.toml` / tooling rather than prose.

## Architecture & Interfaces

- **Narrow explicit interfaces**: Pass explicit parameters or frozen dataclasses (`EngineConfig`, `DatasetMetadata`, `ModelLaunchSpec`) instead of `args: Any`.
- **Single source of truth for defaults**: Universal CLI defaults live in `run.py`; model-specific optional switches live solely in that model's `__init__` (passed via `--model_arg KEY=VALUE`). Required `DatasetMetadata` parameters (`num_class`, `seq_len`, `num_tabs`, `num_channels`, `feature_shape`), internal dataclasses, engine modules, and data loaders omit duplicated defaults so missing arguments fail fast with `TypeError`.
- **Model-agnostic backbone (ADR-0004)**: Backbone modules (`run.py`, `engine/`, `data_provider/`, `util/`, `run_configs/launcher.py`) must never contain model-name branches, per-model CLI flags, or single-model workflow special cases (e.g. multi-stage training for one model). Models adapt to the backbone strictly through generic seams (`--model_arg` with deterministic workspace tags, typed unidirectional `ModelHooks`, layout-based `DATASET_REGISTRY`, and external launcher stage chaining via `--pretrained_model`).
- **Deep modules behind one seam**: Organize multi-file packages (`engine/`, `data_provider/`, `run_configs/`) behind a small `__init__.py` seam. Avoid shallow pass-through modules that fail the deletion test.
- **Self-contained models (ADR-0001)**: Each `model/<ModelName>/` exports `Model`, imports zero cross-model layers, never reverse-imports `engine/` (training loss and K50 prefix supervision are adapted unidirectionally by `engine.hooks.ModelHooks`), and uses lazy registration in `model/__init__.py` so optional CUDA/Mamba dependencies stay isolated. Simple models (e.g. `DF`) may stay in a single `model.py`; when a model warrants splitting into sibling modules, use flat canonical names without a `layers/` subfolder: `model.py` (macro composition), `stem.py` (input embedding/initial downsampling), `backbone.py` (primary sequence/backbone block), `head.py` (fusion/pooling/classifier head), plus optional substantial branches (e.g. `cnn.py`, `attention.py`).
- **Readable naming + key-only remapping (ADR-0003)**: Name new model attributes clearly for readability; preserve tensor shapes and numerical semantics, and adapt legacy checkpoint keys via `scripts/remap_checkpoints.py` (planned in #32, not yet in the repository) rather than preserving confusing legacy attribute names.

## Runtime & Data Contracts

- **GPU-first execution**: Default to `device="cuda"` and enable CUDA acceleration (`pin_memory`, `non_blocking`, `cudnn.benchmark`, `allow_tf32`, optional AMP). Fail fast with `RuntimeError` when CUDA is requested but unavailable—never silently fall back to CPU. Reserve explicit `device="cpu"` for tiny synthetic unit tests.
- **Read-only HDF5 (`.h5`) datasets**: `data_provider/` reads chunked `.h5` **Model Feature Datasets** strictly read-only (no `.npz` training datasets, no disk writes, no online defense simulation, no hidden mutation of runtime config). The only online transform is read-time prefix truncation under the **Exact Raw-Time Prefix Protocol** (ADR-0005), including the per-read random percentage used in training: computed in memory, never written back. Any other augmentation stays offline.
- **Path injection contract**: Never hardcode host absolute paths; resolve roots via `util.paths.resolve_project_paths` (CLI > `WFA_*` env var > relative default).
- **Declarative batch launchers**: Each model launch script under `run_configs/<model>.py` defines a `ModelLaunchSpec` (with optional `model_args` and sequential `LaunchStageSpec` `stages`) and exposes its `main` (which delegates to `run_configs.launcher.run_model_launcher`; invoked as `python -m run_configs.<model>`). Support inline list values in `base_args` and `model_args` for Cartesian hyperparameter sweeps.

## Documentation & Comments

- **Chinese docstrings & inline comments**: Every new or refactored module, public class/method, and non-trivial function has a Chinese docstring, **one line by default**. Expand only where something is non-obvious (when to use it, side effects, failure modes), and describe a parameter or return value only where its name and type do not say it. Add concise Chinese inline comments on key or non-obvious logic. Existing longer docstrings need no rewrite.
- **Domain terminology**: Use canonical terms from `GLOSSARY.md` (`Raw Trace`, `Defended Trace`, `Traffic Defense`, `Model Feature Dataset`, `Offline Augmentation`, `CountMambaCNN`, `ATOM18`, `Exact Raw-Time Prefix Protocol`, `Key-Only Checkpoint Remapping`).

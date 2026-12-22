# Model-Agnostic Backbone Over Per-Model Special Cases

Backbone modules (`run.py`, `engine/`, `data_provider/`, `util/`, `run_configs/launcher.py`) must remain strictly model-agnostic: adding a new model must never require editing backbone logic, adding model-specific CLI flags to `run.py`, or introducing model-name branches. Instead, models adapt to the backbone through narrow, generic seams: repeatable `--model_arg KEY=VALUE` passthrough (auto-coerced from the target model's `__init__` type hints and deterministically tagged into `RunWorkspace`), a typed unidirectional `ModelHooks` protocol, layout-parameterized read-only HDF5 adapters in `data_provider/`, and external launcher chaining via `--pretrained_model` for single-model multi-stage recipes (such as `STMWF`).

## Considered Options

- **Add per-model CLI flags and multi-stage loops directly to `run.py` and `engine/train_loop.py`**: Rejected because every new model with custom switches (`CountMambaCNN`, `STMWF`, `Holmes`, `MultiTabRF`) would force repeated backbone edits, and embedding a two-stage training loop into `engine/train_loop.py` for only 1 of 11 models (`STMWF`) violates the "one adapter is a hypothetical seam" rule.
- **Dynamic two-stage CLI registration (`ModelOptionSpec` + `parse_known_args`)**: Rejected as unnecessary parser complexity compared to a single generic `--model_arg KEY=VALUE` seam that validates keys and types against the target model's `__init__`.

## Consequences

- `run.py` owns only universal CLI defaults and parses generic `--model_arg KEY=VALUE` entries (deriving deterministic `RunWorkspace` `extra_tags` directly from passed `--model_arg` pairs without requiring models to implement custom tag hooks); each model's `__init__` is the single source of truth for its own optional model-specific kwargs (while required `DatasetMetadata` fields like `num_class` / `seq_len` / `num_tabs` remain default-free).
- `engine/train_loop.py` stays strictly single-stage; multi-stage workflows (such as `STMWF` pretrain → fine-tune) are chained externally in `run_configs/launcher.py` via optional `stages` that reuse `RunWorkspace.from_params` to pass `--pretrained_model`.
- `engine/hooks.py` binds optional model hooks once via a typed `Protocol` without probing model-specific flags (`causal`, `prefix_mask_mode`); models returning `None` from `output_valid_mask()` cleanly fall back to generic `downsample_padding_mask`.
- `data_provider/` registers adapters by tensor layout (e.g. 3D sequence vs. 4D TAF) over one shared read-only HDF5 implementation exposing `feature_shape` alongside `seq_len` and `num_channels`, never by model name.

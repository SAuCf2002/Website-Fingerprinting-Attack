# Unified Single-Entry Training Framework Over Isolated Subprojects

We adopt the legacy single-entry framework (`run.py`, `exp/`, `data_provider/`, `util/`) as the backbone of `Website-Fingerprinting-Attack`, absorbing only the authoritative model architectures, exact raw-time prefix data logic, plotting/summary scripts, and long-lived unit tests from `experiments/`. All 11 models run through a single `run.py` + `exp_classification.py` loop (removing `exp_holmes.py`), with offline augmentations pushed down to `dataset/` and model-specific training recipes (such as STMWF two-stage training or CountMamba K50 prefix supervision) supported via optional lightweight hooks.

## Considered Options

- **Preserve the `experiments/` six-subproject isolated architecture**: Rejected because maintaining six independent Python packages (`python -I`), duplicated utilities, and bespoke batch orchestrators (`run_undefended_prefix.py` / `run_defended_prefix.py`) creates severe maintenance overhead and splits the repository into two incompatible frameworks.
- **Maintain separate `Exp_*` classes per model**: Rejected because model-specific training loops drift quickly; separating trace defense (`defense/`), offline feature engineering & augmentation (`dataset/`), training-time loading (`data_provider/`), and the training loop (`exp/`) keeps the core loop uniform.

## Consequences

- For the 6 core models (`CountMambaCNN`, `CountMamba`, `DF`, `RF`, `Holmes`, `STMWF`), `experiments/` remains the authoritative source of network architecture and tensor semantics so existing checkpoints remain compatible via key-only remapping.
- Batch training entrypoints live in `run_configs/` as one flat `.py` script per model calling root `run.py`, while model-agnostic plotting, metric aggregation, and checkpoint remapping tools live in `scripts/`.
- The unified training/evaluation engine package is named `engine/` (replacing the legacy multi-task `exp/` directory name), exposing a single deep `Engine` seam while organizing config, hooks, train loop, and eval loop internally. Per ADR-0004, `engine/train_loop.py` remains strictly single-stage; single-model multi-stage recipes (such as `STMWF` pretrain → fine-tune) are chained externally via `run_configs/launcher.py` `stages` and `--pretrained_model` rather than in-engine hooks.
- One-off verification scripts are not kept in `tests/`; only long-lived reusable tests remain in the repository.

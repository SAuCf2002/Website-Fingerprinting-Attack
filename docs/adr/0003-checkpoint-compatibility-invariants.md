# Preserve Tensor Semantics and Support Key-Only Checkpoint Remapping

New model implementations under `model/<ModelName>/` prioritize clean, readable attribute names for the unified codebase while preserving exact layer topology, tensor shapes, parameter dtypes (`float32` weights and `int64` buffers), and numerical semantics so all 45 pre-trained checkpoints (`experiments/*/checkpoints/` and legacy `checkpoints/`) load with `strict=True` and zero tensor value modifications—directly when keys already match, or via deterministic 1-to-1 key renaming in `scripts/remap_checkpoints.py` (**Key-Only Checkpoint Remapping**) whenever attribute names are cleaned up.

In particular, `model/STMWF/model.py` intentionally retains `author_output_classes=100` (slicing `[:, :num_class]` at evaluation) so existing 100-class output tensors remain shape-compatible, and `model/CountMambaCNN/` intentionally retains `wtcm_num_rows` / `count_pre_ln` / `count_attention_pools` switches so both ATOM18 (18-row) and legacy 17-row checkpoints remain numerically equivalent.

## Considered Options

- **Force legacy attribute names everywhere for zero-remap loading**: Rejected as an absolute rule after #11 retrospective because preserving confusing or redundant legacy names hurts readability in the clean-room codebase when deterministic key-only remapping is cheap, non-destructive, and lossless.
- **Change STMWF output heads to 95 classes**: Rejected because doing so changes parameter shapes present in all 7 existing STMWF checkpoints, breaking lossless loading and forcing retraining.
- **Unconditionally rewrite all checkpoints in place on disk**: Rejected as unnecessary risk; `scripts/remap_checkpoints.py` reads source checkpoints read-only and writes remapped outputs to a new path.

## Consequences

- `util/checkpoint.py` unwraps both raw `OrderedDict` checkpoints and `CountMambaCNN_ATOM18`'s wrapper `dict` (`obj["model"]`) without altering tensor values or dtypes.
- Whenever a refactored model renames module attributes relative to legacy checkpoints, `scripts/remap_checkpoints.py` provides a deterministic 1-to-1 key mapping that preserves both `float32` weights and `int64` `num_batches_tracked` buffers without modifying source files in place.

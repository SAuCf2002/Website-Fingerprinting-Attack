# Preserve Legacy Parameter Structure and STMWF Legacy Attributes for Key-Only Checkpoint Compatibility

New model implementations under `model/<ModelName>/` must preserve existing `self.<attr>` names, `nn.Sequential` indices, and tensor shapes from the authoritative implementations so the 45 pre-trained checkpoints (`experiments/*/checkpoints/` and legacy `checkpoints/`) load with `strict=True` and zero tensor value modifications—preferring zero-remap direct loading, with `scripts/remap_checkpoints.py` as a non-destructive fallback when key renaming is unavoidable.

In particular, `model/STMWF/model.py` intentionally retains `author_output_classes=100` (slicing `[:, :num_class]` at evaluation) and three attributes unused in `forward()` (`transfor_layer`, `labelEmbedding`, `attention3`), and `model/CountMambaCNN/` intentionally retains the nested `patch_embed.proj.proj` structure and `wtcm_num_rows` / `count_pre_ln` / `count_attention_pools` switches.

## Considered Options

- **Clean up unused layers and change STMWF output heads to 95 classes**: Rejected because doing so changes parameter shapes and drops keys present in all 7 existing STMWF checkpoints, breaking `strict=True` lossless loading and forcing retraining.
- **Unconditionally rewrite all checkpoints into a new format on disk**: Rejected as unnecessary risk and disk duplication when preserving attribute names allows direct `strict=True` loading via a dual-format loader (`OrderedDict` and `best.pt` wrapper `dict`).

## Consequences

- `util/get_checkpoint.py` must unwrap both raw `OrderedDict` checkpoints and `CountMambaCNN_ATOM18`'s wrapper `dict` (`obj["model"]`).
- Any future refactor that renames module attributes must ship a deterministic 1-to-1 key mapping in `scripts/remap_checkpoints.py` that preserves both `float32` weights and `int64` `num_batches_tracked` buffers without modifying source files in place.

# Self-Contained Model Directories Without a Shared Layer Package

We abolish the legacy top-level `layer/` package and require each of the 11 retained models to live in its own self-contained directory under `model/<ModelName>/`, with zero cross-model architecture imports. Within each model directory, `model.py` expresses only the high-level architecture composition, while component implementations live in sibling modules named naturally for that model (splitting repeated or complex blocks into dedicated functions or files as needed).

## Considered Options

- **Keep a shared top-level `layer/` package**: Rejected because cross-model layer reuse caused hidden coupling across experimental branches (`Mamba3*`, `*_MC`, `CountMambaCNN`), making it risky to clean up obsolete architectures or verify weight-key equivalence for individual models.
- **Standardize a fixed `layers/` subfolder name inside every model**: Rejected as unnecessary boilerplate; each model should name its internal sub-modules after its own domain components.

## Consequences

- Removing or refactoring a model never breaks any other model.
- Minor helper blocks may be duplicated across two models if both need similar primitives; this duplication is deliberate and preferred over cross-model coupling.
- Each `model/<ModelName>/__init__.py` exports `Model` as the uniform entry point for framework registration.
- Small single-file models stay in `model.py`; when split, sibling modules follow the flat canonical naming convention in `CODING_STANDARDS.md` (`model.py`, `stem.py`, `backbone.py`, `head.py`, plus optional substantial branches like `cnn.py` or `attention.py`) with zero `layers/` nesting.

# Website Fingerprinting Attack

A unified training, defense simulation, and evaluation domain for Website Fingerprinting Attack (WFA) models over encrypted network traffic traces.

## Language

### Data & Trace Stages

**Raw Trace**:
An undefended sequence of packet directions and timestamps captured from a single website visit, before any defense simulation or model-specific feature extraction.
_Avoid_: Raw dataset, original traffic, undefended H5

**Defended Trace**:
A traffic sequence produced by applying a **Traffic Defense** to a **Raw Trace**, preserving the same trace-level representation prior to model feature extraction.
_Avoid_: Defended dataset, padded features

**Traffic Defense**:
A trace-level perturbation or padding mechanism (such as FRONT, RegulaTor, Tamaraw, TrafficSilver, WTF-PAD, or LAD) that transforms a **Raw Trace** into a **Defended Trace**.
_Avoid_: Augmentation, preprocessing

**Model Feature Dataset**:
A model-ready tensor archive converted offline from **Raw Traces** or **Defended Traces** under a fixed split, consumed read-only during training and evaluation. Time prefixes may be derived from it as it is read under the **Exact Raw-Time Prefix Protocol**, and are never written back.
_Avoid_: Raw dataset, cache

**Offline Augmentation**:
A model-specific offline sample generation step (such as Holmes attribution-based early-stage augmentation) applied when building a **Model Feature Dataset**, rather than during the training loop.
_Avoid_: Online augmentation, training hook

**Valid Extent**:
The last position of a trace's feature representation that holds observed traffic; every position after it is padding.
_Avoid_: Last index (ambiguous with **Observation End Time**), sequence length

**Observation End Time**:
The timestamp, in seconds, up to which a **Raw Trace** or **Defended Trace** has been observed.
_Avoid_: Last index, duration

### Models & Feature Representations

**CountMambaCNN**:
The primary hybrid Mamba-CNN website fingerprinting model architecture.
_Avoid_: ATOM18 (as a model name), MambaCNN

**ATOM18**:
An 18-channel, 20 ms binned traffic feature representation (8192 × 18, `log1p`-scaled) used as a **Model Feature Dataset** format for **CountMambaCNN**.
_Avoid_: ATOM18 model

### Evaluation & Compatibility

**Exact Raw-Time Prefix Protocol**:
A training and evaluation protocol that keeps only the packet records of a **Raw Trace** or **Defended Trace** (within its first 5000) whose exact float64 timestamp does not exceed a cutoff `tau`, and represents only those records in the model's native features. A percentage `p` means `p`% of that trace's own duration, from its first to its last record.
_Avoid_: Fixed-length truncation, packet-count prefix, column-count prefix

**Key-Only Checkpoint Remapping**:
Adapting a pre-trained model checkpoint to a refactored model implementation solely by renaming `state_dict` parameter keys, without modifying any tensor values or numerical semantics.
_Avoid_: Weight conversion, fine-tuning adaptation

**Run Workspace**:
The isolated artifact location for a single training or evaluation iteration, holding its process log, best checkpoint, training report, and **Evaluation Records**. A training run only loads a best checkpoint that it saved itself or explicitly resumed.
_Avoid_: Setting dir, checkpoint dir, output dir

**Evaluation Record**:
The stored result of one evaluation-only run, naming the checkpoint evaluated and the time percentage used; it is kept apart from, and never rewrites, the training report.
_Avoid_: Test report (for evaluation-only runs)

**Streaming State**:
The bounded, caller-owned causal cache carried across incremental inference steps of a strictly causal **CountMambaCNN** sequence without recomputing historical inputs.
_Avoid_: Step dict, stream cache, hidden buffer

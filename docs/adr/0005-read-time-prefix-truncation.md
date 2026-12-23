# Read-Time Prefix Truncation in the Data Loading Layer

The migration spec (#9) placed **Exact Raw-Time Prefix Protocol** truncation entirely in offline dataset preparation. We now also allow the data loading layer to derive time prefixes as it reads a **Model Feature Dataset**, strictly read-only and never writing results back, because training draws a fresh random percentage for every sample on every read, which offline generation cannot reproduce.

## Considered Options

- **Generate every prefix offline**: rejected because only a fixed set of percentages could be stored, which changes the training recipe and multiplies dataset size.
- **Crop feature columns at load time**: rejected because the column straddling the cutoff would include packets after it, leaking future information.

## Consequences

- A **Model Feature Dataset** used this way must carry the per-packet information needed to rebuild the boundary column of its representation.
- The rebuild is specific to the feature representation; per ADR-0004 it must not branch on model names.
- Loading reads more data. On ATOM18 it was about 13–15% slower with a warm page cache (still far above GPU training speed) and 2–3.5 times slower on a cold first pass.

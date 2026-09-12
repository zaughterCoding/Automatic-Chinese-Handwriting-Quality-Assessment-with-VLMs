# Architecture notes

## Current canonical experiment

`train_vlm.py` is the canonical historical VLM experiment for the
skeleton-aware path. SAEM itself is a preprocessing pipeline: it extracts a
skeleton, performs topology cleanup, and creates an adaptive low-contrast
enhancement. The VLM training/inference pipeline can then use the original
image together with that generated structural modality. The two stages must
share exactly the same preprocessing configuration.

The file is retained as the canonical local training entry point. It now avoids
import-time environment mutation, exposes a lightweight CLI, and uses shared
task defaults for data paths, image roots, generation length, validation split,
SAEM cache, and checkpoint thresholds. A later pure packaging pass may split it
into model/data/training modules, but that is no longer required for the
current local training and inference flow.

## Image pipeline

The reusable first-stage functions are in
`handwriting_assessment.preprocessing.saem`. `extract_skeleton` performs the
topology refinement; `overlay_skeleton` creates the adaptive enhancement; and
`ensure_saem_artifacts` provides the shared file-cache boundary used by both
training and inference. Batch traversal is kept in
`scripts/precompute_saem.py`, so the core module remains free of import-time
file I/O and visualization side effects.

## Evaluation

`handwriting_assessment.inference` owns the shared inference path for Task 1
and Task 2. The root `infer.py` command selects the task with `--task`, then
loads task-specific default JSON, image root, output path, SAEM cache path, and
generation length. Separate task-specific inference wrappers are intentionally
omitted to avoid duplicated inference logic.

`handwriting_assessment.metrics` owns Task 1 label normalization and F1
calculation. This prevents explanatory generative output such as `答案：优秀。`
from being incorrectly scored as an unknown class, and avoids mutating label
tensors during decoding. It also owns the Task 2 ROUGE-1/2/L weighted score
used by the paper's generation-task metric.

# Automatic Chinese Handwriting Quality Assessment with VLMs

This repository contains the code for a Chinese hard-pen handwriting quality
assessment project built around Qwen2.5-VL, LoRA fine-tuning, and a deterministic
Skeleton Adaptive Enhancement Module (SAEM).

SAEM is not a trainable model. It is a preprocessing step that creates a
structure-enhanced image from the original handwriting image. During training
and inference, the VLM receives both the original image and the SAEM-enhanced
image as two visual inputs.

## Tasks

- Task 1: classify handwriting quality as `优秀`, `中等`, or `不合格`.
- Task 2: generate a Chinese textual assessment of handwriting quality.

## Repository layout

```text
src/handwriting_assessment/      Reusable package code
src/handwriting_assessment/
  preprocessing/saem.py          Shared SAEM preprocessing module
  inference.py                   Shared Task 1 / Task 2 inference logic
  metrics.py                     Task metrics and label normalization
scripts/precompute_saem.py       Optional batch SAEM preprocessing utility
tests/                           Unit and CLI smoke tests
docs/                            Architecture notes
train_vlm.py                     Training entry point
infer.py                         Unified inference entry point
artifacts/                       Generated outputs and SAEM caches
```

The project intentionally uses one inference command, `infer.py`, for both
tasks. Separate task-specific inference wrappers are omitted because the task is
selected with `--task`.

## Installation

Use Python 3.10 or newer. For local code checks:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,vision,evaluation]"
pytest -q
```

For GPU training or inference, install a CUDA-compatible PyTorch build first,
then install the model-side dependencies:

```powershell
python -m pip install -e ".[gpu]"
```

Install PyTorch from the official command matching your CUDA/runtime
environment. `flash_attention_2` is optional; the default attention backend is
`sdpa` because it is easier to run across machines.

## Data, model, and checkpoint layout

Model weights, LoRA checkpoints, and datasets are not included in this
repository. Prepare them according to their own licenses and place them in a
layout compatible with the task defaults, or pass custom paths through the CLI:

```text
<DATA_ROOT>/
  task1_train.json
  task1_test.json
  task2_train.json
  task2_test.json
  Task1/
  Task2/
<MODEL_DIR>/
<TASK1_LORA_DIR>/
<TASK2_LORA_DIR>/
```

The JSON records are expected to contain the fields used by the original
experiment: `system`, `instruction`, `image`, and `output`.

## SAEM preprocessing

The shared SAEM implementation lives in
`handwriting_assessment.preprocessing.saem`. It extracts a handwriting skeleton,
cleans the topology, and overlays structural information on the original image.
Both training and inference call the same module, so the preprocessing behavior
stays consistent.

You can optionally precompute a cache:

```powershell
$env:PYTHONPATH = "src"
python scripts/precompute_saem.py <DATA_ROOT>/Task1 artifacts/saem/task1
python scripts/precompute_saem.py <DATA_ROOT>/Task2 artifacts/saem/task2
```

If a cache entry is missing, training and inference generate it on demand.

## Training

Select the task with `--task`. The base model path is required and should point
to a local Qwen2.5-VL directory or another compatible local model directory:

```powershell
$env:PYTHONPATH = "src"
python train_vlm.py --task task1 --model-path <MODEL_DIR> --output-dir <TASK1_LORA_OUTPUT_DIR>
python train_vlm.py --task task2 --model-path <MODEL_DIR> --output-dir <TASK2_LORA_OUTPUT_DIR>
```

Useful options:

- `--attn-implementation sdpa`: default and recommended for portability.
- `--attn-implementation flash_attention_2`: use only when Flash-Attention is
  correctly installed.
- `--saem-cache-root artifacts/saem`: where generated SAEM images are cached.
- `--online`: allow Hugging Face online model loading. Offline mode is used by
  default when a prepared model directory is available.
- `--no-liger-kernel`: run without optional Liger kernels.

## Inference

Use the unified inference entry point:

```powershell
$env:PYTHONPATH = "src"
python infer.py --task task1 --model-path <MODEL_DIR> --lora-path <TASK1_LORA_DIR> --output-json outputs/task1.json
python infer.py --task task2 --model-path <MODEL_DIR> --lora-path <TASK2_LORA_DIR> --output-json outputs/task2.json
```

The command loads the base VLM, attaches the task-specific LoRA checkpoint, runs
SAEM preprocessing for each input image, and writes a JSON object keyed by image
file name.

## Validation

Run these checks after changing the code:

```powershell
$env:PYTHONPATH = "src"
python -m compileall -q .
pytest -q
python train_vlm.py --help
python infer.py --help
```

For full metric validation, run inference on the task test split and compare the
predictions with the reference labels/descriptions using
`handwriting_assessment.metrics`. Task 1 uses macro-style per-class precision,
recall, and F1; Task 2 uses the paper's weighted ROUGE-1/2/L score.

## License and assets

This project is released under the MIT License.

The repository contains source code only. Datasets, pretrained model weights,
LoRA adapters, generated outputs, and cache files are not distributed with the
project.

Please make sure that any external dataset, base model, or adapter checkpoint is
used according to its own license and access policy.

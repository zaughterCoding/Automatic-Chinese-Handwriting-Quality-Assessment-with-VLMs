"""Shared Qwen-VL inference helpers for handwriting assessment tasks."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from handwriting_assessment.preprocessing.saem import ensure_saem_artifacts

TaskName = Literal["task1", "task2"]


@dataclass(frozen=True)
class TaskSpec:
    """Default files, directories, and generation settings for one task."""

    name: TaskName
    train_json: str
    train_image_base: str
    input_json: str
    image_base: str
    output_json: str
    saem_cache_dir: str
    max_new_tokens: int
    eval_size: int
    split_seed: int
    save_metric: str
    save_threshold: float


TASK_SPECS: dict[TaskName, TaskSpec] = {
    "task1": TaskSpec(
        name="task1",
        train_json="data/task1_train.json",
        train_image_base="data/Task1/Train/huizong",
        input_json="data/task1_test.json",
        image_base="data/Task1/Test/img",
        output_json="artifacts/predictions/task1.json",
        saem_cache_dir="artifacts/saem/task1/test",
        max_new_tokens=256,
        eval_size=300,
        split_seed=3407,
        save_metric="macro.F1",
        save_threshold=0.9,
    ),
    "task2": TaskSpec(
        name="task2",
        train_json="data/task2_train.json",
        train_image_base="data/Task2/Train/img",
        input_json="data/task2_test.json",
        image_base="data/Task2/Test/img",
        output_json="artifacts/predictions/task2.json",
        saem_cache_dir="artifacts/saem/task2/test",
        max_new_tokens=512,
        eval_size=60,
        split_seed=42,
        save_metric="score",
        save_threshold=0.59,
    ),
}


def get_task_spec(task: str) -> TaskSpec:
    """Return default paths for a task name."""

    normalized = task.lower()
    if normalized not in TASK_SPECS:
        expected = ", ".join(sorted(TASK_SPECS))
        raise ValueError(f"unknown task: {task!r}; expected one of: {expected}")
    return TASK_SPECS[normalized]  # type: ignore[index]


def load_model(model_path: str, lora_path: str | None = None) -> tuple[Any, Any]:
    """Load the processor and optional LoRA adapter lazily."""

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    return processor, model


def build_messages(
    instruction: str,
    original_path: Path,
    enhanced_path: Path,
    system: str,
) -> list[dict[str, Any]]:
    """Build a Qwen vision prompt with original and SAEM-enhanced images."""

    instruction = instruction.replace("<image>", "").strip()
    if not instruction:
        instruction = "请参考原图和SAEM结构增强图对汉字书写质量进行评价。"
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(original_path)},
                {"type": "image", "image": str(enhanced_path)},
                {"type": "text", "text": instruction},
            ],
        },
    ]


def infer_one(
    processor: Any,
    model: Any,
    image_path: str | os.PathLike[str],
    instruction: str,
    cache_dir: str | os.PathLike[str],
    *,
    system: str = "You are a helpful assistant.",
    max_new_tokens: int = 256,
) -> str:
    """Generate one assessment after creating or reusing its SAEM artifact."""

    import torch
    from qwen_vl_utils import process_vision_info

    original_path = Path(image_path)
    enhanced_path = ensure_saem_artifacts(original_path, cache_dir)
    messages = build_messages(instruction, original_path, enhanced_path, system)
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(
        text=[prompt], images=images, videos=videos, return_tensors="pt", padding=True
    ).to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = output_ids[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


def run_json(
    input_json: str | os.PathLike[str],
    output_json: str | os.PathLike[str],
    image_base: str | os.PathLike[str],
    model_path: str,
    lora_path: str | None = None,
    cache_dir: str | os.PathLike[str] = "artifacts/saem/task1/test",
    *,
    max_new_tokens: int = 256,
) -> None:
    """Run inference for a JSON dataset and write ``{filename: prediction}``."""

    with Path(input_json).open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    processor, model = load_model(model_path, lora_path)
    image_root = Path(image_base)
    results: dict[str, str] = {}
    started = time.perf_counter()

    for index, item in enumerate(records, start=1):
        filename = item["image"][0]
        image_path = image_root / filename
        system = item.get("system", "You are a helpful assistant.")
        prediction = infer_one(
            processor,
            model,
            image_path,
            item.get("instruction", "<image>"),
            cache_dir,
            system=system,
            max_new_tokens=max_new_tokens,
        )
        results[filename] = prediction
        elapsed = time.perf_counter() - started
        print(f"[{index}/{len(records)}] {filename}: {prediction} ({elapsed:.1f}s)")

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)


def run_task(
    task: str,
    model_path: str,
    lora_path: str | None = None,
    *,
    input_json: str | None = None,
    output_json: str | None = None,
    image_base: str | None = None,
    saem_cache_dir: str | None = None,
    max_new_tokens: int | None = None,
) -> None:
    """Run one benchmark task using task-aware defaults."""

    spec = get_task_spec(task)
    run_json(
        input_json=input_json or spec.input_json,
        output_json=output_json or spec.output_json,
        image_base=image_base or spec.image_base,
        model_path=model_path,
        lora_path=lora_path,
        cache_dir=saem_cache_dir or spec.saem_cache_dir,
        max_new_tokens=max_new_tokens or spec.max_new_tokens,
    )

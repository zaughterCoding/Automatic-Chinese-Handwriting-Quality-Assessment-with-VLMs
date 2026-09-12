"""Unified inference entry point for Task 1 and Task 2."""

from __future__ import annotations

import argparse

from handwriting_assessment.inference import TASK_SPECS, run_task


def main(default_task: str = "task1") -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASK_SPECS), default=default_task)
    parser.add_argument("--input-json")
    parser.add_argument("--output-json")
    parser.add_argument("--image-base")
    parser.add_argument("--model-path", required=True, help="Path to the local base Qwen2.5-VL model directory.")
    parser.add_argument("--lora-path")
    parser.add_argument("--saem-cache-dir")
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    run_task(**vars(args))


if __name__ == "__main__":
    main()

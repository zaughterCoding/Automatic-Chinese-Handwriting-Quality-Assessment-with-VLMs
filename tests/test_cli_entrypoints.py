import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_help(script: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return subprocess.run(
        [sys.executable, script, "--help"],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_train_help_is_available_without_loading_training_dependencies():
    result = run_help("train_vlm.py")

    assert result.returncode == 0
    assert "--task {task1,task2}" in result.stdout
    assert "--model-path" in result.stdout


def test_infer_help_exposes_task_switch():
    result = run_help("infer.py")

    assert result.returncode == 0
    assert "--task {task1,task2}" in result.stdout
    assert "--lora-path" in result.stdout

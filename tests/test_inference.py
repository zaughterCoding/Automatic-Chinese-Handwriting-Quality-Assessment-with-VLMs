from pathlib import Path

import pytest

from handwriting_assessment.inference import build_messages, get_task_spec


def test_task2_defaults_match_generation_task():
    spec = get_task_spec("task2")

    assert spec.input_json == "data/task2_test.json"
    assert spec.image_base == "data/Task2/Test/img"
    assert spec.train_json == "data/task2_train.json"
    assert spec.train_image_base == "data/Task2/Train/img"
    assert spec.eval_size == 60
    assert spec.save_metric == "score"
    assert spec.max_new_tokens == 512


def test_unknown_task_is_rejected():
    with pytest.raises(ValueError):
        get_task_spec("task3")


def test_build_messages_keeps_original_and_saem_images():
    messages = build_messages(
        "<image>",
        Path("original.jpg"),
        Path("enhanced.jpg"),
        "system prompt",
    )

    content = messages[1]["content"]
    assert messages[0]["content"] == "system prompt"
    assert content[0]["image"] == "original.jpg"
    assert content[1]["image"] == "enhanced.jpg"
    assert "SAEM" in content[2]["text"]

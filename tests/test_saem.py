import cv2
import numpy as np
import pytest

from handwriting_assessment.preprocessing import apply_saem, ensure_saem_artifacts, overlay_skeleton


def test_overlay_skeleton_preserves_shape_and_dtype():
    original = np.full((24, 24, 3), 255, dtype=np.uint8)
    original[10:14, 4:20] = 0
    skeleton = np.zeros((24, 24), dtype=np.uint8)
    skeleton[11:13, 6:18] = 255

    enhanced = overlay_skeleton(original, skeleton)

    assert enhanced.shape == original.shape
    assert enhanced.dtype == np.uint8


def test_overlay_skeleton_rejects_mismatched_size():
    with pytest.raises(ValueError, match="same spatial size"):
        overlay_skeleton(np.zeros((8, 8), dtype=np.uint8), np.zeros((7, 8), dtype=np.uint8))


def test_apply_saem_returns_two_images(monkeypatch):
    image = np.full((32, 32, 3), 255, dtype=np.uint8)
    cv2.line(image, (5, 16), (27, 16), (0, 0, 0), 3)
    monkeypatch.setattr(
        "handwriting_assessment.preprocessing.saem.extract_skeleton",
        lambda image, **_: np.zeros(image.shape[:2], dtype=np.uint8),
    )

    skeleton, enhanced = apply_saem(image)

    assert skeleton.shape == image.shape[:2]
    assert enhanced.shape == image.shape


def test_ensure_saem_artifacts_avoids_same_name_collisions(tmp_path, monkeypatch):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "sample.jpg"
    second = second_dir / "sample.jpg"
    image = np.full((12, 12, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(first), image)
    cv2.imwrite(str(second), image)

    monkeypatch.setattr(
        "handwriting_assessment.preprocessing.saem.apply_saem",
        lambda image: (
            np.zeros(image.shape[:2], dtype=np.uint8),
            np.full_like(image, 127),
        ),
    )

    cache_dir = tmp_path / "cache"
    first_enhanced = ensure_saem_artifacts(first, cache_dir)
    second_enhanced = ensure_saem_artifacts(second, cache_dir)

    assert first_enhanced != second_enhanced
    assert first_enhanced.is_file()
    assert second_enhanced.is_file()


def test_ensure_saem_artifacts_reuses_complete_cache(tmp_path, monkeypatch):
    source = tmp_path / "sample.jpg"
    image = np.full((12, 12, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(source), image)
    calls = {"count": 0}

    def fake_apply_saem(image):
        calls["count"] += 1
        return np.zeros(image.shape[:2], dtype=np.uint8), np.full_like(image, 127)

    monkeypatch.setattr("handwriting_assessment.preprocessing.saem.apply_saem", fake_apply_saem)

    cache_dir = tmp_path / "cache"
    first = ensure_saem_artifacts(source, cache_dir)
    second = ensure_saem_artifacts(source, cache_dir)

    assert first == second
    assert calls["count"] == 1

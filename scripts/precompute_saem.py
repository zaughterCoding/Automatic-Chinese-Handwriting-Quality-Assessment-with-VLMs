"""Precompute SAEM artifacts for an image directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from handwriting_assessment.preprocessing.saem import ensure_saem_artifacts


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    images = sorted(path for path in args.input_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    for index, image_path in enumerate(images, start=1):
        ensure_saem_artifacts(image_path, args.output_dir)
        print(f"[{index}/{len(images)}] {image_path}")
    print(f"SAEM artifacts ready: {len(images)} images -> {args.output_dir}")


if __name__ == "__main__":
    main()

"""Structure-aware Enhancement Module (SAEM).

SAEM is a deterministic preprocessing pipeline, not a trainable model.  It
extracts a stroke skeleton, removes unstable short branches, and injects the
result into the original image with an adaptive low-contrast overlay.
"""

from __future__ import annotations

import os
import hashlib
from pathlib import Path
from typing import Any


NEIGHBORS_8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _circle_boundary(cleaned: Any, point: tuple[int, int]) -> set[tuple[int, int]]:
    """Estimate the local stroke boundary around a skeleton feature point."""
    import cv2
    import numpy as np

    height, width = cleaned.shape
    y, x = point
    radius = 0
    while True:
        candidate = radius + 1
        outside = False
        for theta in range(0, 360, 15):
            angle = np.deg2rad(theta)
            yy = int(round(y + candidate * np.sin(angle)))
            xx = int(round(x + candidate * np.cos(angle)))
            if yy < 0 or yy >= height or xx < 0 or xx >= width or cleaned[yy, xx] == 0:
                outside = True
                break
        if outside:
            break
        radius = candidate

    boundary: set[tuple[int, int]] = set()
    for theta in range(0, 360, 5):
        angle = np.deg2rad(theta)
        yy = int(round(y + radius * np.sin(angle)))
        xx = int(round(x + radius * np.cos(angle)))
        if 0 <= yy < height and 0 <= xx < width:
            boundary.add((yy, xx))
    return boundary


def _polygon_mask(boundary: set[tuple[int, int]], shape: tuple[int, int]) -> Any:
    """Rasterize an unordered circular boundary into a filled mask."""
    import cv2
    import numpy as np

    mask = np.zeros(shape, dtype=np.uint8)
    if not boundary:
        return mask
    points = list(boundary)
    center_y = sum(y for y, _ in points) / len(points)
    center_x = sum(x for _, x in points) / len(points)
    points.sort(key=lambda point: np.arctan2(point[0] - center_y, point[1] - center_x))
    polygon = np.array([[x, y] for y, x in points], dtype=np.int32)
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def _merge_feature_points(cleaned: Any, skeleton: Any, points: list[tuple[int, int]]) -> Any:
    """Merge nearby feature regions and reconnect them to the original skeleton.

    This is the topology-cleanup step from the original experiment script,
    expressed without file I/O or visualization side effects.
    """
    import cv2
    import numpy as np

    height, width = cleaned.shape
    current = skeleton.copy()
    objects = [{"coord": point, "boundary": _circle_boundary(cleaned, point), "merged": False} for point in points]

    while True:
        pair = next(
            (
                (left, right)
                for left in range(len(objects))
                for right in range(left + 1, len(objects))
                if not objects[left]["boundary"].isdisjoint(objects[right]["boundary"])
            ),
            None,
        )
        if pair is None:
            break

        left, right = pair
        first, second = objects[left], objects[right]
        new_coord = (
            (first["coord"][0] + second["coord"][0]) // 2,
            (first["coord"][1] + second["coord"][1]) // 2,
        )
        first_mask = _polygon_mask(first["boundary"], (height, width))
        second_mask = _polygon_mask(second["boundary"], (height, width))
        kernel = np.ones((3, 3), dtype=np.uint8)
        first_inner = cv2.erode(first_mask, kernel, iterations=1)
        second_inner = cv2.erode(second_mask, kernel, iterations=1)
        boundary = {
            point for point in first["boundary"] if second_inner[point] == 0
        } | {
            point for point in second["boundary"] if first_inner[point] == 0
        }

        for obj in (first, second):
            y, x = obj["coord"]
            radius = 0
            for yy, xx in obj["boundary"]:
                radius = max(radius, int(round(((yy - y) ** 2 + (xx - x) ** 2) ** 0.5)))
            if radius:
                yy, xx = np.ogrid[-y : height - y, -x : width - x]
                current[yy**2 + xx**2 <= radius**2] = 0
            obj["merged"] = True

        current[new_coord[0], new_coord[1]] = 255
        merged = {"coord": new_coord, "boundary": boundary, "merged": True}
        objects = [obj for index, obj in enumerate(objects) if index not in pair]
        objects.append(merged)

    for obj in objects:
        if not obj["merged"]:
            continue
        y, x = obj["coord"]
        for boundary_y, boundary_x in obj["boundary"]:
            for dy, dx in NEIGHBORS_8:
                yy, xx = boundary_y + dy, boundary_x + dx
                if 0 <= yy < height and 0 <= xx < width and skeleton[yy, xx] > 0:
                    cv2.line(current, (xx, yy), (x, y), 255, 1)
    return current


def _clean_binary(image: Any, threshold: int, gaussian_kernel: tuple[int, int], morph_kernel: tuple[int, int]) -> Any:
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, gaussian_kernel, 0)
    _, binary = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel)
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


def _feature_points(skeleton: Any) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return endpoints and branch points of a white-on-black skeleton."""
    import numpy as np

    foreground = skeleton > 0
    padded = np.pad(foreground, 1, mode="constant")
    endpoints: list[tuple[int, int]] = []
    branches: list[tuple[int, int]] = []
    for y, x in zip(*np.where(foreground)):
        local = padded[y : y + 3, x : x + 3]
        count = int(local.sum() - 1)
        if count == 1:
            endpoints.append((int(y), int(x)))
        else:
            ring = local.copy()
            ring[1, 1] = False
            values = [ring[dy + 1, dx + 1] for dy, dx in NEIGHBORS_8]
            transitions = sum(not values[i] and values[(i + 1) % 8] for i in range(8))
            if transitions >= 3 and count >= 3:
                branches.append((int(y), int(x)))
    return endpoints, branches


def _remove_short_branches(skeleton: Any, endpoints: list[tuple[int, int]], min_length: int) -> Any:
    import numpy as np

    result = (skeleton > 0).astype(np.uint8)
    height, width = result.shape
    changed = True
    while changed:
        changed = False
        for start in endpoints:
            if not result[start]:
                continue
            path = [start]
            current = start
            while True:
                neighbours = [
                    (current[0] + dy, current[1] + dx)
                    for dy, dx in NEIGHBORS_8
                    if 0 <= current[0] + dy < height
                    and 0 <= current[1] + dx < width
                    and result[current[0] + dy, current[1] + dx]
                    and (current[0] + dy, current[1] + dx) not in path
                ]
                if len(neighbours) != 1:
                    break
                current = neighbours[0]
                path.append(current)
            if len(path) < min_length:
                for y, x in path:
                    result[y, x] = 0
                changed = True
    return result.astype(np.uint8) * 255


def extract_skeleton(
    image: Any,
    *,
    threshold: int = 150,
    gaussian_kernel: tuple[int, int] = (5, 5),
    morph_kernel: tuple[int, int] = (2, 2),
    min_branch_length: int = 5,
) -> Any:
    """Extract and prune a one-pixel white skeleton from an image."""
    from skimage.morphology import skeletonize

    if image is None or getattr(image, "ndim", 0) not in (2, 3):
        raise ValueError("image must be a 2-D grayscale or 3-D BGR array")
    if min_branch_length < 1:
        raise ValueError("min_branch_length must be positive")
    cleaned = _clean_binary(image, threshold, gaussian_kernel, morph_kernel)
    skeleton = skeletonize(cleaned > 0).astype("uint8") * 255
    endpoints, branches = _feature_points(skeleton)
    # The paper's topology refinement merges nearby endpoint/branch regions
    # before pruning short hairs.  Keeping this here makes SAEM deterministic
    # and reusable by both training and inference.
    refined = _merge_feature_points(cleaned, skeleton, endpoints + branches)
    refined_endpoints, _ = _feature_points(refined)
    pruned = _remove_short_branches(refined, refined_endpoints, min_branch_length)
    return skeletonize(pruned > 0).astype("uint8") * 255


def overlay_skeleton(
    original: Any,
    skeleton: Any,
    *,
    alpha: float = 0.18,
    max_ratio: float = 0.35,
    min_radius: int = 1,
) -> Any:
    """Fuse a white-on-black skeleton into the original image adaptively."""
    import cv2
    import numpy as np

    if original is None or skeleton is None:
        raise ValueError("original and skeleton must not be None")
    if not 0 <= alpha <= 1 or max_ratio < 0 or min_radius < 0:
        raise ValueError("invalid overlay parameters")

    if original.ndim == 3:
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        original_color = original.copy()
    elif original.ndim == 2:
        gray = original
        original_color = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError("original must be a 2-D or 3-D image")
    if skeleton.shape[:2] != gray.shape[:2]:
        raise ValueError("original and skeleton must have the same spatial size")

    _, stroke_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    distance = cv2.distanceTransform(stroke_mask, cv2.DIST_L2, 5)
    dilated = np.zeros_like(gray, dtype=np.uint8)
    for y, x in zip(*np.where(skeleton > 0)):
        radius = float(distance[y, x])
        if radius <= 0:
            continue
        size = int(max(min_radius, radius * max_ratio))
        cv2.circle(dilated, (int(x), int(y)), size, 1, -1)

    mask = (dilated > 0) & (stroke_mask > 0)
    shadow = np.array([30, 30, 30], dtype=np.float32)
    enhanced = original_color.astype(np.float32)
    enhanced[mask] = (1 - alpha) * enhanced[mask] + alpha * shadow
    return np.clip(enhanced, 0, 255).astype(np.uint8)


def apply_saem(image: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Return ``(skeleton, enhanced_image)`` for one input image."""
    overlay_options = {key: kwargs.pop(key) for key in ("alpha", "max_ratio", "min_radius") if key in kwargs}
    skeleton = extract_skeleton(image, **kwargs)
    enhanced = overlay_skeleton(image, skeleton, **overlay_options)
    return skeleton, enhanced


def _cache_stem(source: Path) -> str:
    """Build a stable cache stem that avoids collisions for duplicate filenames."""

    resolved = str(source.resolve()).encode("utf-8", errors="surrogatepass")
    digest = hashlib.sha1(resolved).hexdigest()[:12]
    return f"{source.stem}-{digest}"


def _write_image_atomic(path: Path, image: Any) -> None:
    """Write an image through a temporary file before replacing the final path."""

    import cv2

    temp_path = path.with_name(f".{path.name}.tmp{path.suffix}")
    if not cv2.imwrite(str(temp_path), image):
        raise OSError(f"unable to write temporary SAEM artifact: {temp_path}")
    temp_path.replace(path)


def ensure_saem_artifacts(image_path: str | os.PathLike[str], cache_dir: str | os.PathLike[str]) -> Path:
    """Create or reuse the SAEM-enhanced image for ``image_path``."""
    import cv2

    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"input image does not exist: {source}")
    output_dir = Path(cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_stem = _cache_stem(source)
    enhanced_path = output_dir / f"{cache_stem}{source.suffix}"
    skeleton_path = output_dir / f"{cache_stem}.skeleton.png"
    if enhanced_path.is_file() and skeleton_path.is_file():
        return enhanced_path

    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unable to read image: {source}")
    skeleton, enhanced = apply_saem(image)
    _write_image_atomic(skeleton_path, skeleton)
    _write_image_atomic(enhanced_path, enhanced)
    return enhanced_path

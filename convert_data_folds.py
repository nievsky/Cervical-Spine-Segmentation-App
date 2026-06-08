#!/usr/bin/env python3
"""Convert cervical spine point annotations into YOLOv11 segmentation folds.

The script is intentionally deterministic: split membership comes only from the
fold CSV files, and the output directories are wiped before every run.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import shutil
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import cv2
except ImportError as exc:  # pragma: no cover - depends on local environment
    raise SystemExit(
        "OpenCV is required. Install it with: pip install opencv-python"
    ) from exc


LOGGER = logging.getLogger("convert_data_folds")

PROJECT_ROOT = Path(__file__).resolve().parent
FOLD_DIR = PROJECT_ROOT / "Atlas_vertebra_folds"
DATASET_DIR = PROJECT_ROOT / "dataset"

TRAIN_CSV = FOLD_DIR / "train_atlas_vertebra_fold_0.csv"
VAL_CSV = FOLD_DIR / "val_atlas_vertebra_fold_0.csv"

REQUESTED_IMAGE_SOURCE_DIR = DATASET_DIR / "dataset-PNG"
REQUESTED_JSON_SOURCE_DIR = DATASET_DIR / "dataset-JSON"

# This workspace currently uses plural source directory names. Keep the user
# requested names as primary, but support the observed local names explicitly.
FALLBACK_IMAGE_SOURCE_DIR = DATASET_DIR / "datasets-PNG"
FALLBACK_JSON_SOURCE_DIR = DATASET_DIR / "datasets-JSON"

TARGET_DIRS = {
    "train_images": DATASET_DIR / "images" / "train",
    "val_images": DATASET_DIR / "images" / "val",
    "train_labels": DATASET_DIR / "labels" / "train",
    "val_labels": DATASET_DIR / "labels" / "val",
}

CLASS_TO_ID = {
    "C2": 0,
    "C3": 1,
    "C4": 2,
    "C5": 3,
    "C6": 4,
    "C7": 5,
}
CORNER_ORDER = ("top left", "top right", "bottom right", "bottom left")
MIN_POLYGON_POINTS = 3
C2_LABEL_RE = re.compile(r"\b(?:C2|Axis)\b", re.IGNORECASE)
TYPICAL_CLASS_RE = re.compile(r"\b(?P<class>C[3-7])\b", re.IGNORECASE)
TYPICAL_CORNER_RE = re.compile(
    r"^(?P<class>C[3-7])\s+(?P<corner>top left|top right|bottom right|bottom left)$",
    re.IGNORECASE,
)


@dataclass
class SplitStats:
    """Counters for one converted split."""

    requested_images: int = 0
    processed_images: int = 0
    label_files: int = 0
    segment_labels: int = 0
    skipped_missing_image: int = 0
    skipped_missing_json: int = 0
    skipped_unreadable_image: int = 0
    skipped_invalid_json: int = 0
    skipped_empty_vertebrae: int = 0
    skipped_degenerate_vertebrae: int = 0
    duplicate_csv_rows: int = 0
    duplicate_points: int = 0
    out_of_bounds_points: int = 0
    c2_labels_parsed: int = 0
    c2_labels_skipped: int = 0


@dataclass
class ImageParseStats:
    """Counters produced while converting one JSON annotation into YOLO rows."""

    skipped_empty_vertebrae: int = 0
    skipped_degenerate_vertebrae: int = 0
    duplicate_points: int = 0
    out_of_bounds_points: int = 0
    c2_labels_parsed: int = 0
    c2_labels_skipped: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create YOLOv11-seg train/val image and label folders from "
            "Atlas_vertebra fold CSVs and LabelMe JSON point annotations."
        )
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Console logging verbosity. Default: INFO.",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def resolve_existing_dir(primary: Path, fallback: Path, purpose: str) -> Path:
    """Return the expected source directory, accepting one known local variant."""
    if primary.is_dir():
        return primary
    if fallback.is_dir():
        LOGGER.warning(
            "%s directory %s was not found; using local fallback %s",
            purpose,
            primary.relative_to(PROJECT_ROOT),
            fallback.relative_to(PROJECT_ROOT),
        )
        return fallback
    raise FileNotFoundError(
        f"Missing {purpose} directory. Expected {primary} "
        f"(or local fallback {fallback})."
    )


def sanitize_workspace() -> None:
    """Create clean YOLO output directories by deleting only fixed targets."""
    LOGGER.info("Sanitizing YOLO output directories")
    for target in TARGET_DIRS.values():
        if target.exists():
            if not target.is_dir():
                raise NotADirectoryError(f"Target path is not a directory: {target}")
            shutil.rmtree(target, onerror=handle_remove_readonly)
            LOGGER.debug("Removed existing directory: %s", target)
        target.mkdir(parents=True, exist_ok=True)
        LOGGER.debug("Created directory: %s", target)


def handle_remove_readonly(function, path: str, exc_info) -> None:
    """Let shutil.rmtree remove read-only files/directories on Windows."""
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        function(path)
    except Exception:
        raise exc_info[1]


def read_split_csv(csv_path: Path) -> tuple[list[str], int]:
    """Read image filenames from the required image column."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing fold CSV: {csv_path}")

    image_names: list[str] = []
    seen: set[str] = set()
    duplicate_count = 0

    with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or "image" not in reader.fieldnames:
            raise ValueError(f"CSV must contain an 'image' column: {csv_path}")

        for line_number, row in enumerate(reader, start=2):
            raw_name = (row.get("image") or "").strip()
            if not raw_name:
                LOGGER.warning("Skipping empty image value in %s:%d", csv_path, line_number)
                continue

            image_name = Path(raw_name).name
            if image_name in seen:
                duplicate_count += 1
                LOGGER.warning("Skipping duplicate CSV image entry: %s", image_name)
                continue

            seen.add(image_name)
            image_names.append(image_name)

    return image_names, duplicate_count


def load_json(json_path: Path) -> dict:
    with json_path.open("r", encoding="utf-8") as json_file:
        data = json.load(json_file)
    if not isinstance(data, dict):
        raise ValueError("JSON root must be an object")
    return data


def shape_points(shape: dict, json_path: Path) -> list[tuple[float, float]]:
    """Return every numeric coordinate point stored in a LabelMe shape."""
    points = shape.get("points")
    if not isinstance(points, list) or not points:
        LOGGER.debug("Ignoring shape without points in %s: %r", json_path, shape)
        return []

    parsed_points: list[tuple[float, float]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            LOGGER.debug("Ignoring malformed point in %s: %r", json_path, point)
            continue

        try:
            parsed_points.append((float(point[0]), float(point[1])))
        except (TypeError, ValueError):
            LOGGER.debug("Ignoring non-numeric point in %s: %r", json_path, point)

    return parsed_points


def collect_vertebra_points(
    json_path: Path,
) -> tuple[
    dict[str, list[tuple[float, float]]],
    dict[str, dict[str, tuple[float, float]]],
    int,
]:
    """Collect all class points plus standard C3-C7 corner labels.

    C2 is intentionally broad: any shape label containing C2 or Axis contributes
    all its points because the Axis annotations do not consistently use the
    same four-corner schema as C3-C7.
    """
    data = load_json(json_path)
    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        raise ValueError("JSON does not contain a shapes list")

    points_by_class: dict[str, list[tuple[float, float]]] = {
        class_name: [] for class_name in CLASS_TO_ID
    }
    corner_points: dict[str, dict[str, tuple[float, float]]] = {
        class_name: {} for class_name in CLASS_TO_ID if class_name != "C2"
    }

    duplicate_points = 0

    for shape in shapes:
        if not isinstance(shape, dict):
            continue

        raw_label = str(shape.get("label", "")).strip()
        label = " ".join(raw_label.split())
        points = shape_points(shape, json_path)
        if not points:
            continue

        if C2_LABEL_RE.search(label):
            points_by_class["C2"].extend(points)
            continue

        class_match = TYPICAL_CLASS_RE.search(label)
        if not class_match:
            continue

        class_name = class_match.group("class").upper()
        points_by_class[class_name].extend(points)

        corner_match = TYPICAL_CORNER_RE.match(label)
        if corner_match:
            corner = corner_match.group("corner").lower()
            if corner in corner_points[class_name]:
                duplicate_points += 1
                LOGGER.warning(
                    "Duplicate point for %s %s in %s; keeping the first occurrence",
                    class_name,
                    corner,
                    json_path.name,
                )
                continue

            corner_points[class_name][corner] = points[0]

    return points_by_class, corner_points, duplicate_points


def deduplicate_points(points: Iterable[tuple[float, float]]) -> tuple[list[tuple[float, float]], int]:
    """Remove exact repeated coordinates while preserving first occurrence order."""
    unique_points: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    duplicate_count = 0

    for x, y in points:
        key = (round(x, 6), round(y, 6))
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        unique_points.append((x, y))

    return unique_points, duplicate_count


def polygon_signed_area(points: list[tuple[float, float]]) -> float:
    """Return signed shoelace area in image coordinates."""
    area = 0.0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        area += (x1 * y2) - (y1 * x2)
    return area / 2.0


def rotate_to_topmost_point(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Rotate polygon vertices to a stable start point without changing winding."""
    if not points:
        return points
    start_index = min(range(len(points)), key=lambda index: (points[index][1], points[index][0]))
    return points[start_index:] + points[:start_index]


def order_points_geometrically(points: Iterable[tuple[float, float]]) -> tuple[list[tuple[float, float]], int]:
    """Order arbitrary annotation points into a stable clockwise polygon.

    The sort is angular around the point cloud center. In image coordinates
    (x right, y down), increasing atan2 order produces visually clockwise
    winding for ordinary vertebral point clouds.
    """
    unique_points, duplicate_count = deduplicate_points(points)
    if len(unique_points) < MIN_POLYGON_POINTS:
        return unique_points, duplicate_count

    center_x = sum(point[0] for point in unique_points) / len(unique_points)
    center_y = sum(point[1] for point in unique_points) / len(unique_points)

    ordered = sorted(
        unique_points,
        key=lambda point: (
            math.atan2(point[1] - center_y, point[0] - center_x),
            -((point[0] - center_x) ** 2 + (point[1] - center_y) ** 2),
        ),
    )

    # Positive shoelace area corresponds to visually clockwise winding because
    # medical images use image coordinates with y increasing downward.
    if polygon_signed_area(ordered) < 0:
        ordered.reverse()

    return rotate_to_topmost_point(ordered), duplicate_count


def standard_corner_polygon(
    class_name: str,
    corner_points: dict[str, dict[str, tuple[float, float]]],
) -> list[tuple[float, float]] | None:
    """Return the strict corner-suffix polygon for C3-C7 when all corners exist."""
    points_by_corner = corner_points.get(class_name, {})
    if not all(corner in points_by_corner for corner in CORNER_ORDER):
        return None

    return [points_by_corner[corner] for corner in CORNER_ORDER]


def normalize_point(
    point: tuple[float, float],
    width: int,
    height: int,
    image_name: str,
    class_name: str,
    point_index: int,
) -> tuple[float, float, bool]:
    x, y = point
    x_norm = x / width
    y_norm = y / height
    in_bounds = 0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0
    if not in_bounds:
        LOGGER.warning(
            "Out-of-bounds normalized point in %s for %s point %d: x=%.6f y=%.6f",
            image_name,
            class_name,
            point_index,
            x_norm,
            y_norm,
        )
    return x_norm, y_norm, in_bounds


def build_yolo_segments(
    json_path: Path,
    image_name: str,
    width: int,
    height: int,
) -> tuple[list[str], ImageParseStats]:
    """Build YOLO segment lines from adaptive class-wise polygon points."""
    points_by_class, corner_points, duplicate_points = collect_vertebra_points(json_path)
    lines: list[str] = []
    stats = ImageParseStats(duplicate_points=duplicate_points)

    for class_name, class_id in CLASS_TO_ID.items():
        class_points = points_by_class[class_name]
        if not class_points:
            stats.skipped_empty_vertebrae += 1
            if class_name == "C2":
                stats.c2_labels_skipped += 1
            LOGGER.debug("Skipping %s in %s; no coordinate points found", class_name, image_name)
            continue

        if class_name == "C2":
            ordered_points, duplicate_coordinate_points = order_points_geometrically(class_points)
        else:
            ordered_points = standard_corner_polygon(class_name, corner_points)
            if ordered_points is None:
                ordered_points, duplicate_coordinate_points = order_points_geometrically(class_points)
                LOGGER.debug(
                    "Using geometric fallback for %s in %s; found %d point(s), "
                    "but not all standard corners were present",
                    class_name,
                    image_name,
                    len(ordered_points),
                )
            else:
                duplicate_coordinate_points = 0

        stats.duplicate_points += duplicate_coordinate_points
        if len(ordered_points) < MIN_POLYGON_POINTS:
            stats.skipped_degenerate_vertebrae += 1
            if class_name == "C2":
                stats.c2_labels_skipped += 1
            LOGGER.warning(
                "Skipping %s in %s; %d unique point(s) cannot form a YOLO segment polygon",
                class_name,
                image_name,
                len(ordered_points),
            )
            continue

        normalized_values: list[str] = []
        for point_index, point in enumerate(ordered_points, start=1):
            x_norm, y_norm, in_bounds = normalize_point(
                point,
                width,
                height,
                image_name,
                class_name,
                point_index,
            )
            if not in_bounds:
                stats.out_of_bounds_points += 1
            normalized_values.extend((f"{x_norm:.6f}", f"{y_norm:.6f}"))

        lines.append(f"{class_id} {' '.join(normalized_values)}")
        if class_name == "C2":
            stats.c2_labels_parsed += 1

    return lines, stats


def copy_image(source_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, target_path)


def write_label_file(label_path: Path, lines: Iterable[str]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines)
    if content:
        content += "\n"
    label_path.write_text(content, encoding="utf-8", newline="\n")


def process_split(
    split_name: str,
    csv_path: Path,
    image_source_dir: Path,
    json_source_dir: Path,
    image_target_dir: Path,
    label_target_dir: Path,
) -> SplitStats:
    image_names, duplicate_csv_rows = read_split_csv(csv_path)
    stats = SplitStats(
        requested_images=len(image_names),
        duplicate_csv_rows=duplicate_csv_rows,
    )

    LOGGER.info("Processing %s split from %s (%d images)", split_name, csv_path, len(image_names))

    for image_name in image_names:
        image_path = image_source_dir / image_name
        json_path = json_source_dir / f"{Path(image_name).stem}.json"

        if not image_path.is_file():
            stats.skipped_missing_image += 1
            LOGGER.warning("[%s] Missing image: %s", split_name, image_path)
            continue

        if not json_path.is_file():
            stats.skipped_missing_json += 1
            LOGGER.warning("[%s] Missing JSON: %s", split_name, json_path)
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            stats.skipped_unreadable_image += 1
            LOGGER.warning("[%s] OpenCV could not read image: %s", split_name, image_path)
            continue

        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            stats.skipped_unreadable_image += 1
            LOGGER.warning("[%s] Image has invalid dimensions: %s", split_name, image_path)
            continue

        try:
            segment_lines, parse_stats = build_yolo_segments(json_path, image_name, width, height)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            stats.skipped_invalid_json += 1
            LOGGER.warning("[%s] Invalid JSON %s: %s", split_name, json_path, exc)
            continue

        copy_image(image_path, image_target_dir / image_name)
        write_label_file(label_target_dir / f"{Path(image_name).stem}.txt", segment_lines)

        stats.processed_images += 1
        stats.label_files += 1
        stats.segment_labels += len(segment_lines)
        stats.skipped_empty_vertebrae += parse_stats.skipped_empty_vertebrae
        stats.skipped_degenerate_vertebrae += parse_stats.skipped_degenerate_vertebrae
        stats.duplicate_points += parse_stats.duplicate_points
        stats.out_of_bounds_points += parse_stats.out_of_bounds_points
        stats.c2_labels_parsed += parse_stats.c2_labels_parsed
        stats.c2_labels_skipped += parse_stats.c2_labels_skipped

    return stats


def log_split_summary(split_name: str, stats: SplitStats) -> None:
    LOGGER.info("----- %s split summary -----", split_name.upper())
    LOGGER.info("CSV images requested: %d", stats.requested_images)
    LOGGER.info("Successfully processed images copied: %d", stats.processed_images)
    LOGGER.info("Successfully written label files: %d", stats.label_files)
    LOGGER.info("YOLO segment labels written: %d", stats.segment_labels)
    LOGGER.info("C2 labels successfully parsed: %d", stats.c2_labels_parsed)
    LOGGER.info("C2 labels skipped: %d", stats.c2_labels_skipped)
    LOGGER.info("Vertebrae skipped because zero coordinate points were found: %d", stats.skipped_empty_vertebrae)
    LOGGER.info("Vertebrae skipped because fewer than 3 unique points were found: %d", stats.skipped_degenerate_vertebrae)
    LOGGER.info("Duplicate CSV rows skipped: %d", stats.duplicate_csv_rows)
    LOGGER.info("Duplicate annotation points ignored: %d", stats.duplicate_points)
    LOGGER.info("Out-of-bounds normalized points observed: %d", stats.out_of_bounds_points)
    LOGGER.info("Images skipped because source image was missing: %d", stats.skipped_missing_image)
    LOGGER.info("Images skipped because JSON was missing: %d", stats.skipped_missing_json)
    LOGGER.info("Images skipped because image was unreadable: %d", stats.skipped_unreadable_image)
    LOGGER.info("Images skipped because JSON was invalid: %d", stats.skipped_invalid_json)


def log_class_mapping() -> None:
    mapping = ", ".join(f"{class_id}:{class_name}" for class_name, class_id in CLASS_TO_ID.items())
    LOGGER.info("Class mapping: %s", mapping)


def count_files(directory: Path, suffix: str) -> int:
    return sum(1 for path in directory.iterdir() if path.is_file() and path.suffix.lower() == suffix)


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)

    LOGGER.info("Project root: %s", PROJECT_ROOT)
    sanitize_workspace()

    image_source_dir = resolve_existing_dir(
        REQUESTED_IMAGE_SOURCE_DIR,
        FALLBACK_IMAGE_SOURCE_DIR,
        "image source",
    )
    json_source_dir = resolve_existing_dir(
        REQUESTED_JSON_SOURCE_DIR,
        FALLBACK_JSON_SOURCE_DIR,
        "JSON source",
    )
    LOGGER.info("Image source directory: %s", image_source_dir.relative_to(PROJECT_ROOT))
    LOGGER.info("JSON source directory: %s", json_source_dir.relative_to(PROJECT_ROOT))
    log_class_mapping()

    split_stats = {
        "train": process_split(
            "train",
            TRAIN_CSV,
            image_source_dir,
            json_source_dir,
            TARGET_DIRS["train_images"],
            TARGET_DIRS["train_labels"],
        ),
        "val": process_split(
            "val",
            VAL_CSV,
            image_source_dir,
            json_source_dir,
            TARGET_DIRS["val_images"],
            TARGET_DIRS["val_labels"],
        ),
    }

    LOGGER.info("========== FINAL COUNTS ==========")
    for split_name, stats in split_stats.items():
        log_split_summary(split_name, stats)

    filesystem_counts = {
        "train_image_files": count_files(TARGET_DIRS["train_images"], ".png"),
        "val_image_files": count_files(TARGET_DIRS["val_images"], ".png"),
        "train_label_files": count_files(TARGET_DIRS["train_labels"], ".txt"),
        "val_label_files": count_files(TARGET_DIRS["val_labels"], ".txt"),
    }
    LOGGER.info(
        "Filesystem verification: train images=%d, train labels=%d, "
        "val images=%d, val labels=%d",
        filesystem_counts["train_image_files"],
        filesystem_counts["train_label_files"],
        filesystem_counts["val_image_files"],
        filesystem_counts["val_label_files"],
    )

    skipped_total = sum(
        stats.skipped_missing_image
        + stats.skipped_missing_json
        + stats.skipped_unreadable_image
        + stats.skipped_invalid_json
        for stats in split_stats.values()
    )
    if skipped_total:
        LOGGER.warning("Completed with %d skipped CSV images. Review warnings above.", skipped_total)
        return 1

    LOGGER.info("Conversion completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())

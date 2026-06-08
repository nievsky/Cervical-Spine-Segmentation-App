#!/usr/bin/env python3
"""Evaluate a YOLOv11-seg cervical spine model with MONAI metrics.

Pipeline overview:
  1. Locate and load a fine-tuned YOLOv11 segmentation checkpoint.
  2. Iterate through the validation fold images with a tqdm progress bar.
  3. Reconstruct ground-truth class masks from YOLO polygon label files.
  4. Run YOLO inference and convert predicted instance masks into six class masks.
  5. Audit per-image/per-class Dice and IoU with MONAI's DiceMetric and MeanIoU.
  6. Write evaluation_results.csv with the supervisor-compatible column order.
  7. Save visual error-mining overlays for low-Dice or wrong-count predictions.

The script intentionally preserves YOLO's native support for variable polygon
lengths. C2 may be a 3-point polygon, while C3-C7 are commonly 4-point polygons.
All masks are rasterized at the original X-ray spatial resolution before MONAI
metric calculation.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from monai.metrics import DiceMetric, MeanIoU
from ultralytics import YOLO

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - environment dependent
    from ultralytics.utils import TQDM as tqdm


PROJECT_ROOT = Path(__file__).resolve().parent
CLASS_NAMES = {
    0: "C2",
    1: "C3",
    2: "C4",
    3: "C5",
    4: "C6",
    5: "C7",
}
NUM_CLASSES = len(CLASS_NAMES)
MIN_SEGMENT_POINTS = 3
DEFAULT_ERROR_THRESHOLD = 0.75

CSV_COLUMNS = [
    "image_name",
    "dice_mean",
    "iou_mean",
    "dice_class_0",
    "iou_class_0",
    "dice_class_1",
    "iou_class_1",
    "dice_class_2",
    "iou_class_2",
    "dice_class_3",
    "iou_class_3",
    "dice_class_4",
    "iou_class_4",
    "dice_class_5",
    "iou_class_5",
]

OVERLAY_COLORS = {
    0: (0, 255, 255),    # C2 yellow
    1: (0, 128, 255),    # C3 orange
    2: (0, 255, 0),      # C4 green
    3: (255, 128, 0),    # C5 blue
    4: (255, 0, 255),    # C6 magenta
    5: (0, 0, 255),      # C7 red
}


@dataclass(frozen=True)
class EvalConfig:
    model: Path
    image_dir: Path
    label_dir: Path
    image_list_csv: Path | None
    image_column: str
    output_csv: Path
    error_dir: Path
    device: str
    imgsz: int
    conf: float
    iou: float
    error_threshold: float
    max_images: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLOv11-seg validation predictions with MONAI Dice and MeanIoU."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Path to trained best.pt. If omitted, tries models/best.pt, "
            "then the default training output, then newest runs/**/weights/best.pt."
        ),
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "images" / "val",
        help="Validation image directory.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "labels" / "val",
        help="Validation YOLO segmentation label directory.",
    )
    parser.add_argument(
        "--image-list-csv",
        type=Path,
        default=None,
        help=(
            "Optional CSV file used to select the exact images to evaluate. "
            "The evaluator preserves this file order and reads names from --image-column."
        ),
    )
    parser.add_argument(
        "--image-column",
        default="image_name",
        help="Column in --image-list-csv containing image filenames. Default: image_name.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation_results.csv",
        help="CSV path for per-image MONAI metric results.",
    )
    parser.add_argument(
        "--error-dir",
        type=Path,
        default=PROJECT_ROOT / "error_analysis_plots",
        help="Directory for low-quality predicted mask overlays.",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="Ultralytics device value. Default: 0 for the first CUDA GPU.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.70, help="YOLO NMS IoU threshold.")
    parser.add_argument(
        "--error-threshold",
        type=float,
        default=DEFAULT_ERROR_THRESHOLD,
        help="Save overlay if dice_mean falls below this value.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap for quick smoke tests. Omit for full validation evaluation.",
    )
    return parser.parse_args()


def absolute_path(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def find_model_path(requested_model: Path | None) -> Path:
    if requested_model is not None:
        model_path = absolute_path(requested_model)
        if not model_path.is_file():
            raise FileNotFoundError(f"Requested model checkpoint does not exist: {model_path}")
        return model_path

    fixed_candidates = [
        PROJECT_ROOT / "models" / "best.pt",
        PROJECT_ROOT / "runs" / "segment" / "cervical_yolo11s_seg_finetune" / "weights" / "best.pt",
    ]
    for candidate in fixed_candidates:
        if candidate.is_file():
            return candidate

    run_candidates = sorted(
        (PROJECT_ROOT / "runs").glob("**/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if run_candidates:
        return run_candidates[0]

    raise FileNotFoundError(
        "No trained best.pt checkpoint found. Expected models/best.pt or "
        "runs/segment/cervical_yolo11s_seg_finetune/weights/best.pt."
    )


def validate_device(device: str) -> None:
    if device.lower() == "cpu":
        print("WARNING: running evaluation on CPU because --device cpu was requested.")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --device cpu only if CPU evaluation is intended.")

    try:
        device_index = int(device)
    except ValueError as exc:
        raise ValueError(f"Expected numeric CUDA device id or 'cpu', got: {device!r}") from exc

    if device_index >= torch.cuda.device_count():
        raise RuntimeError(
            f"Requested CUDA device {device_index}, but only "
            f"{torch.cuda.device_count()} CUDA device(s) are visible."
        )

    torch.cuda.set_device(device_index)
    torch.cuda.empty_cache()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    print(f"CUDA device: {device_index} ({torch.cuda.get_device_name(device_index)})")
    print(f"Available VRAM: {free_bytes / (1024**3):.2f} GB / {total_bytes / (1024**3):.2f} GB")


def list_validation_images(
    image_dir: Path,
    max_images: int | None,
    image_list_csv: Path | None = None,
    image_column: str = "image_name",
) -> list[Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Validation image directory not found: {image_dir}")

    if image_list_csv is not None:
        if not image_list_csv.is_file():
            raise FileNotFoundError(f"Image-list CSV not found: {image_list_csv}")

        images: list[Path] = []
        missing_images: list[str] = []
        duplicate_names: set[str] = set()
        seen_names: set[str] = set()

        with image_list_csv.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise ValueError(f"Image-list CSV has no header row: {image_list_csv}")
            if image_column not in reader.fieldnames:
                raise ValueError(
                    f"Column {image_column!r} not found in {image_list_csv}. "
                    f"Available columns: {', '.join(reader.fieldnames)}"
                )

            for row_index, row in enumerate(reader, start=2):
                image_name = (row.get(image_column) or "").strip()
                if not image_name:
                    raise ValueError(f"Empty image filename in {image_list_csv}:{row_index}")
                if image_name in seen_names:
                    duplicate_names.add(image_name)
                seen_names.add(image_name)

                image_path = image_dir / image_name
                if not image_path.is_file():
                    missing_images.append(image_name)
                    continue
                images.append(image_path)

        if duplicate_names:
            examples = ", ".join(sorted(duplicate_names)[:10])
            raise ValueError(f"Duplicate image names found in {image_list_csv}: {examples}")
        if missing_images:
            examples = ", ".join(missing_images[:10])
            raise FileNotFoundError(
                f"{len(missing_images)} CSV-listed image(s) were not found in {image_dir}. "
                f"Examples: {examples}"
            )
    else:
        images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() == ".png")

    if not images:
        raise ValueError(f"No .png validation images found in {image_dir}")
    if max_images is not None:
        images = images[:max_images]
    return images


def validate_label_dir(label_dir: Path) -> None:
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Validation label directory not found: {label_dir}")


def polygon_to_pixels(values: list[float], width: int, height: int) -> np.ndarray:
    points = np.asarray(values, dtype=np.float32).reshape(-1, 2)
    points[:, 0] *= width
    points[:, 1] *= height
    points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
    points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
    return points.astype(np.int32)


def load_ground_truth_masks(label_path: Path, width: int, height: int) -> np.ndarray:
    """Rasterize normalized YOLO segment labels into CxHxW binary masks."""
    masks = np.zeros((NUM_CLASSES, height, width), dtype=np.uint8)

    if not label_path.is_file():
        raise FileNotFoundError(f"Missing ground-truth label file: {label_path}")

    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        try:
            class_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"Invalid class id in {label_path}:{line_number}: {parts[0]!r}") from exc

        if class_id not in CLASS_NAMES:
            raise ValueError(f"Class id out of range in {label_path}:{line_number}: {class_id}")

        coordinate_values = [float(value) for value in parts[1:]]
        coordinate_count = len(coordinate_values)
        if coordinate_count < MIN_SEGMENT_POINTS * 2 or coordinate_count % 2:
            raise ValueError(
                f"Invalid polygon coordinate count in {label_path}:{line_number}: {coordinate_count}"
            )
        if any(value < 0.0 or value > 1.0 for value in coordinate_values):
            raise ValueError(f"Non-normalized coordinate found in {label_path}:{line_number}")

        polygon = polygon_to_pixels(coordinate_values, width, height)
        cv2.fillPoly(masks[class_id], [polygon], color=1)

    return masks


def prediction_masks_from_result(result, width: int, height: int) -> tuple[np.ndarray, int]:
    """Convert Ultralytics instance masks into six class-union binary masks."""
    class_masks = np.zeros((NUM_CLASSES, height, width), dtype=np.uint8)

    if result.masks is None or result.boxes is None or result.boxes.cls is None:
        return class_masks, 0

    predicted_classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    raw_masks = result.masks.data.detach().cpu().numpy()
    detection_count = int(len(predicted_classes))

    for instance_index, class_id in enumerate(predicted_classes):
        if class_id not in CLASS_NAMES:
            continue
        if instance_index >= raw_masks.shape[0]:
            continue

        instance_mask = raw_masks[instance_index]
        if instance_mask.shape != (height, width):
            instance_mask = cv2.resize(instance_mask, (width, height), interpolation=cv2.INTER_NEAREST)
        binary_mask = (instance_mask > 0.5).astype(np.uint8)
        class_masks[class_id] = np.maximum(class_masks[class_id], binary_mask)

    return class_masks, detection_count


def compute_monai_scores(pred_masks: np.ndarray, gt_masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-class Dice and IoU using MONAI metrics.

    ignore_empty=False enforces the requested empty-empty fallback behavior:
    MONAI returns 1.0 when both prediction and ground truth are absent, and 0.0
    when ground truth is present but prediction is missing.
    """
    pred_tensor = torch.as_tensor(pred_masks[None], dtype=torch.float32)
    gt_tensor = torch.as_tensor(gt_masks[None], dtype=torch.float32)

    dice_metric = DiceMetric(include_background=True, reduction="none", ignore_empty=False)
    iou_metric = MeanIoU(include_background=True, reduction="none", ignore_empty=False)

    dice_values = dice_metric(pred_tensor, gt_tensor).detach().cpu().numpy()[0]
    iou_values = iou_metric(pred_tensor, gt_tensor).detach().cpu().numpy()[0]

    dice_metric.reset()
    iou_metric.reset()

    return np.nan_to_num(dice_values, nan=1.0), np.nan_to_num(iou_values, nan=1.0)


def overlay_prediction_masks(image_bgr: np.ndarray, pred_masks: np.ndarray, dice_mean: float, count: int) -> np.ndarray:
    """Overlay predicted class masks with translucent colors for error mining."""
    overlay = image_bgr.copy()
    alpha = 0.42

    for class_id in range(NUM_CLASSES):
        mask = pred_masks[class_id].astype(bool)
        if not np.any(mask):
            continue

        color = np.asarray(OVERLAY_COLORS[class_id], dtype=np.uint8)
        colored = np.zeros_like(overlay)
        colored[mask] = color
        overlay = cv2.addWeighted(overlay, 1.0, colored, alpha, 0.0)

        contours, _ = cv2.findContours(
            pred_masks[class_id].astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(overlay, contours, -1, tuple(int(c) for c in OVERLAY_COLORS[class_id]), 2)

    cv2.putText(
        overlay,
        f"dice_mean={dice_mean:.3f} detections={count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"dice_mean={dice_mean:.3f} detections={count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return overlay


def row_from_scores(image_name: str, dice_values: np.ndarray, iou_values: np.ndarray) -> dict[str, str]:
    row: dict[str, str] = {
        "image_name": image_name,
        "dice_mean": f"{float(np.mean(dice_values)):.6f}",
        "iou_mean": f"{float(np.mean(iou_values)):.6f}",
    }
    for class_id in range(NUM_CLASSES):
        row[f"dice_class_{class_id}"] = f"{float(dice_values[class_id]):.6f}"
        row[f"iou_class_{class_id}"] = f"{float(iou_values[class_id]):.6f}"
    return row


def run_evaluation(config: EvalConfig) -> tuple[int, float, float, int]:
    validate_device(config.device)
    validate_label_dir(config.label_dir)
    image_paths = list_validation_images(
        config.image_dir,
        config.max_images,
        config.image_list_csv,
        config.image_column,
    )
    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    config.error_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model checkpoint: {config.model}")
    print(f"Validation images: {config.image_dir}")
    print(f"Validation labels: {config.label_dir}")
    if config.image_list_csv is not None:
        print(f"Image-list CSV: {config.image_list_csv} ({config.image_column})")
        print(f"CSV-selected image count: {len(image_paths)}")
    print(f"Output CSV: {config.output_csv}")
    print(f"Error overlays: {config.error_dir}")
    print(f"Error trigger: dice_mean < {config.error_threshold:.3f} or detection_count != {NUM_CLASSES}")

    model = YOLO(str(config.model))
    if getattr(model, "task", None) != "segment":
        raise RuntimeError(f"Checkpoint task is {getattr(model, 'task', None)!r}; expected 'segment'.")

    dice_means: list[float] = []
    iou_means: list[float] = []
    error_plot_count = 0

    with config.output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for image_path in tqdm(image_paths, desc="Evaluating validation fold", unit="image"):
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise ValueError(f"OpenCV could not read validation image: {image_path}")
            height, width = image_bgr.shape[:2]

            label_path = config.label_dir / f"{image_path.stem}.txt"
            gt_masks = load_ground_truth_masks(label_path, width, height)

            prediction = model.predict(
                source=str(image_path),
                imgsz=config.imgsz,
                conf=config.conf,
                iou=config.iou,
                device=config.device,
                retina_masks=True,
                verbose=False,
            )[0]
            pred_masks, detection_count = prediction_masks_from_result(prediction, width, height)

            dice_values, iou_values = compute_monai_scores(pred_masks, gt_masks)
            dice_mean = float(np.mean(dice_values))
            iou_mean = float(np.mean(iou_values))
            dice_means.append(dice_mean)
            iou_means.append(iou_mean)

            writer.writerow(row_from_scores(image_path.name, dice_values, iou_values))

            if dice_mean < config.error_threshold or detection_count != NUM_CLASSES:
                overlay = overlay_prediction_masks(image_bgr, pred_masks, dice_mean, detection_count)
                overlay_path = (
                    config.error_dir
                    / f"{image_path.stem}_dice_{dice_mean:.3f}_detections_{detection_count}.png"
                )
                cv2.imwrite(str(overlay_path), overlay)
                error_plot_count += 1

    return len(image_paths), float(np.mean(dice_means)), float(np.mean(iou_means)), error_plot_count


def main() -> int:
    args = parse_args()

    try:
        model_path = find_model_path(args.model)
        config = EvalConfig(
            model=model_path,
            image_dir=absolute_path(args.images),
            label_dir=absolute_path(args.labels),
            image_list_csv=absolute_path(args.image_list_csv) if args.image_list_csv is not None else None,
            image_column=args.image_column,
            output_csv=absolute_path(args.output_csv),
            error_dir=absolute_path(args.error_dir),
            device=str(args.device),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            error_threshold=args.error_threshold,
            max_images=args.max_images,
        )
        image_count, dice_mean, iou_mean, error_plot_count = run_evaluation(config)

        print("\nEvaluation complete")
        print(f"Images evaluated: {image_count}")
        print(f"Cumulative average Dice: {dice_mean:.6f}")
        print(f"Cumulative average IoU: {iou_mean:.6f}")
        print(f"CSV written to: {config.output_csv}")
        print(f"Error-analysis overlays saved: {error_plot_count} ({config.error_dir})")
        return 0
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

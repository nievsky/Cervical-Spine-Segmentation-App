#!/usr/bin/env python3
"""Fine-tune YOLOv11s-seg on the cervical spine C2-C7 segmentation dataset.

Expected outputs after a successful run:
  - Best checkpoint:
    runs/segment/cervical_yolo11s_seg_finetune/weights/best.pt
  - Training diagnostics plot:
    runs/segment/cervical_yolo11s_seg_finetune/results.png

This script intentionally fails fast if CUDA, the fold-aligned data.yaml, or
the yolo11s-seg.pt checkpoint are unavailable. It never falls back to CPU or
scratch training.

YOLO segmentation labels natively support variable polygon lengths, so the
mixed label geometry in this dataset is valid: C2 may be represented by a
3-point polygon while C3-C7 are usually represented by 4-point polygons.
"""

from __future__ import annotations

import argparse
import platform
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
EXPECTED_GPU_FRAGMENT = "3070"
MIN_SEGMENT_POINTS = 3
CLASS_NAMES = {
    0: "C2",
    1: "C3",
    2: "C4",
    3: "C5",
    4: "C6",
    5: "C7",
}


@dataclass(frozen=True)
class TrainConfig:
    data: Path = PROJECT_ROOT / "data.yaml"
    weights: Path = PROJECT_ROOT / "yolo11s-seg.pt"
    project: Path = PROJECT_ROOT / "runs" / "segment"
    name: str = "cervical_yolo11s_seg_finetune"

    # Required training constraints.
    epochs: int = 100
    patience: int = 20
    batch: int = 16
    imgsz: int = 640
    device: int = 0

    # Overfitting guardrails and GPU efficiency settings.
    seed: int = 42
    workers: int = 4
    freeze: int = 10
    optimizer: str = "AdamW"
    lr0: float = 0.001
    lrf: float = 0.01
    weight_decay: float = 0.0005
    cos_lr: bool = True
    amp: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune yolo11s-seg.pt on the fold-aligned cervical spine dataset."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=TrainConfig.data,
        help="Path to YOLO data.yaml. Default: ./data.yaml",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=TrainConfig.weights,
        help="Path to pretrained YOLOv11 segmentation weights. Default: ./yolo11s-seg.pt",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=TrainConfig.project,
        help="Directory where Ultralytics run outputs are saved.",
    )
    parser.add_argument(
        "--name",
        default=TrainConfig.name,
        help="Run name under the project directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=TrainConfig.workers,
        help="Dataloader worker count. Reduce to 0 if Windows multiprocessing is unstable.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run environment and dataset validation without launching training.",
    )
    return parser.parse_args()


def absolute_path(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def print_header(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def verify_cuda_device(device_id: int) -> None:
    print_header("CUDA Environment Check")
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Refusing to train on CPU.")

    device_count = torch.cuda.device_count()
    print(f"CUDA device count: {device_count}")
    if device_id >= device_count:
        raise RuntimeError(
            f"Requested device={device_id}, but only {device_count} CUDA device(s) are visible."
        )

    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()
    props = torch.cuda.get_device_properties(device_id)
    free_vram_bytes, visible_total_vram_bytes = torch.cuda.mem_get_info(device_id)
    physical_total_vram_gb = props.total_memory / (1024**3)
    visible_total_vram_gb = visible_total_vram_bytes / (1024**3)
    free_vram_gb = free_vram_bytes / (1024**3)
    gpu_name = torch.cuda.get_device_name(device_id)
    is_expected_gpu = EXPECTED_GPU_FRAGMENT in gpu_name

    print(f"Selected device: cuda:{device_id}")
    print(f"GPU name: {gpu_name}")
    print(f"CUDA capability: {props.major}.{props.minor}")
    print(f"Physical total VRAM: {physical_total_vram_gb:.2f} GB")
    print(f"Visible total VRAM: {visible_total_vram_gb:.2f} GB")
    print(f"Available VRAM before training: {free_vram_gb:.2f} GB")
    print(f"RTX 3070 recognized: {is_expected_gpu}")

    if not is_expected_gpu:
        print(
            "WARNING: CUDA is available, but the selected GPU name does not contain "
            f"'{EXPECTED_GPU_FRAGMENT}'. Training will still use device={device_id}."
        )

    torch.backends.cudnn.benchmark = True


def load_data_yaml(data_yaml: Path) -> dict:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {data_yaml}")

    with data_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"data.yaml must contain a YAML mapping: {data_yaml}")
    return data


def resolve_dataset_entry(data_yaml: Path, config: dict, key: str) -> Path:
    raw_value = config.get(key)
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError(f"data.yaml must define a non-empty '{key}' path")

    dataset_root = config.get("path", ".")
    root_path = Path(dataset_root)
    if not root_path.is_absolute():
        root_path = (data_yaml.parent / root_path).resolve()

    entry_path = Path(raw_value)
    if entry_path.is_absolute():
        return entry_path
    return (root_path / entry_path).resolve()


def matching_label_dir(image_dir: Path) -> Path:
    parts = list(image_dir.parts)
    try:
        image_part_index = parts.index("images")
    except ValueError as exc:
        raise ValueError(
            f"Cannot infer label directory from image path without an 'images' component: {image_dir}"
        ) from exc

    parts[image_part_index] = "labels"
    return Path(*parts)


def validate_label_alignment(image_dir: Path, label_dir: Path) -> tuple[int, int, int, int]:
    image_stems = {
        path.stem for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png"
    }
    label_stems = {
        path.stem for path in label_dir.iterdir() if path.is_file() and path.suffix.lower() == ".txt"
    }
    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems
    return len(image_stems), len(label_stems), len(missing_labels), len(orphan_labels)


def validate_segmentation_labels(label_dir: Path, split: str) -> tuple[int, Counter[str], Counter[int]]:
    """Validate YOLO segment labels with variable polygon lengths.

    Format per row:
      <class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>

    YOLO requires at least 3 points for a polygon. Coordinates must be normalized
    floats in [0, 1]. The point count is intentionally not fixed because C2 can
    be a 3-point polygon while C3-C7 are commonly 4-point polygons.
    """
    valid_class_ids = {str(class_id) for class_id in CLASS_NAMES}
    class_counts: Counter[str] = Counter()
    polygon_point_counts: Counter[int] = Counter()
    total_segments = 0

    for label_path in sorted(label_dir.glob("*.txt")):
        for line_number, raw_line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            line = raw_line.strip()
            if not line:
                raise ValueError(f"Empty label row in {label_path}:{line_number}")

            parts = line.split()
            class_id = parts[0]
            if class_id not in valid_class_ids:
                raise ValueError(
                    f"Invalid class id {class_id!r} in {label_path}:{line_number}; "
                    f"expected one of {sorted(valid_class_ids)}"
                )

            coordinate_count = len(parts) - 1
            if coordinate_count < MIN_SEGMENT_POINTS * 2:
                raise ValueError(
                    f"Too few coordinates in {label_path}:{line_number}; "
                    f"YOLO segments need at least {MIN_SEGMENT_POINTS} points"
                )
            if coordinate_count % 2:
                raise ValueError(f"Odd coordinate count in {label_path}:{line_number}")

            for value_text in parts[1:]:
                try:
                    value = float(value_text)
                except ValueError as exc:
                    raise ValueError(
                        f"Non-numeric coordinate {value_text!r} in {label_path}:{line_number}"
                    ) from exc
                if not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"Coordinate out of normalized range [0, 1] in "
                        f"{label_path}:{line_number}: {value}"
                    )

            point_count = coordinate_count // 2
            class_counts[class_id] += 1
            polygon_point_counts[point_count] += 1
            total_segments += 1

    if total_segments == 0:
        raise ValueError(f"No YOLO segment rows found for {split} split in {label_dir}")

    missing_classes = sorted(valid_class_ids - set(class_counts))
    if missing_classes:
        raise ValueError(f"{split} split has no labels for class id(s): {missing_classes}")

    return total_segments, class_counts, polygon_point_counts


def validate_dataset(data_yaml: Path) -> None:
    print_header("Dataset Check")
    config = load_data_yaml(data_yaml)

    if config.get("nc") != len(CLASS_NAMES):
        raise ValueError(f"data.yaml nc must be {len(CLASS_NAMES)}; found {config.get('nc')!r}")

    names = config.get("names")
    if names != CLASS_NAMES:
        raise ValueError(f"data.yaml names must be exactly {CLASS_NAMES}; found {names!r}")

    for split in ("train", "val"):
        image_dir = resolve_dataset_entry(data_yaml, config, split)
        label_dir = matching_label_dir(image_dir)

        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} image directory: {image_dir}")
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} label directory: {label_dir}")

        image_count, label_count, missing_labels, orphan_labels = validate_label_alignment(
            image_dir, label_dir
        )
        print(f"{split} images: {image_count} ({image_dir})")
        print(f"{split} labels: {label_count} ({label_dir})")

        if image_count == 0:
            raise ValueError(f"No PNG images found in {image_dir}")
        if label_count == 0:
            raise ValueError(f"No TXT labels found in {label_dir}")
        if missing_labels or orphan_labels:
            raise ValueError(
                f"{split} image/label stem mismatch: "
                f"{missing_labels} image(s) without labels, {orphan_labels} label(s) without images"
            )

        total_segments, class_counts, polygon_point_counts = validate_segmentation_labels(
            label_dir,
            split,
        )
        readable_class_counts = {
            CLASS_NAMES[int(class_id)]: count for class_id, count in sorted(class_counts.items())
        }
        print(f"{split} YOLO segment rows: {total_segments}")
        print(f"{split} class counts: {readable_class_counts}")
        print(f"{split} polygon point-count distribution: {dict(sorted(polygon_point_counts.items()))}")

    print(f"Class mapping: {CLASS_NAMES}")
    print("Variable polygon labels: accepted by YOLOv11-seg; no architecture override required")


def validate_weights(weights: Path) -> None:
    print_header("Weights Check")
    if not weights.is_file():
        raise FileNotFoundError(
            f"Missing pretrained checkpoint: {weights}. "
            "Fine-tuning requires yolo11s-seg.pt and will not start from scratch."
        )
    if weights.suffix.lower() != ".pt":
        raise ValueError(f"Expected a .pt checkpoint, got: {weights}")
    print(f"Pretrained checkpoint: {weights}")
    print("Training mode: transfer learning / fine-tuning, not scratch training")


def train(config: TrainConfig) -> Path:
    print_header("Training Configuration")
    print(f"data: {config.data}")
    print(f"weights: {config.weights}")
    print(f"epochs: {config.epochs}")
    print(f"patience: {config.patience}")
    print(f"batch: {config.batch}")
    print(f"imgsz: {config.imgsz}")
    print(f"device: {config.device}")
    print(f"freeze first layers: {config.freeze}")
    print(f"optimizer: {config.optimizer}")
    print(f"AMP enabled: {config.amp}")

    model = YOLO(str(config.weights))
    if getattr(model, "task", None) != "segment":
        raise RuntimeError(
            f"Checkpoint task is {getattr(model, 'task', None)!r}; expected a segmentation checkpoint."
        )

    results = model.train(
        data=str(config.data),
        epochs=config.epochs,
        patience=config.patience,
        batch=config.batch,
        imgsz=config.imgsz,
        device=config.device,
        project=str(config.project),
        name=config.name,
        exist_ok=False,
        pretrained=True,
        seed=config.seed,
        deterministic=True,
        workers=config.workers,
        cache=False,
        amp=config.amp,
        optimizer=config.optimizer,
        lr0=config.lr0,
        lrf=config.lrf,
        weight_decay=config.weight_decay,
        cos_lr=config.cos_lr,
        freeze=config.freeze,
        val=True,
        plots=True,
        save=True,
        save_period=-1,
        verbose=True,
        # Conservative medical-image augmentations. No flips or mosaic mixing:
        # these can create anatomically invalid cervical spine samples.
        degrees=3.0,
        translate=0.05,
        scale=0.15,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.10,
    )

    return Path(results.save_dir).resolve()


def main() -> int:
    args = parse_args()
    config = TrainConfig(
        data=absolute_path(args.data),
        weights=absolute_path(args.weights),
        project=absolute_path(args.project),
        name=args.name,
        workers=args.workers,
    )

    try:
        verify_cuda_device(config.device)
        validate_weights(config.weights)
        validate_dataset(config.data)

        if args.dry_run:
            print_header("Dry Run Complete")
            print("Environment, weights, and dataset checks passed. Training was not launched.")
            return 0

        run_dir = train(config)
        best_checkpoint = run_dir / "weights" / "best.pt"
        results_plot = run_dir / "results.png"

        print_header("Training Complete")
        print(f"Run directory: {run_dir}")
        print(f"Best checkpoint: {best_checkpoint}")
        print(f"Performance diagnostics plot: {results_plot}")
        return 0
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

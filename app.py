#!/usr/bin/env python3
"""Minimal tkinter GUI for cervical spine YOLOv11-seg inference.

The app loads a cervical spine X-ray, runs the fine-tuned YOLOv11-seg checkpoint
from models/best.pt, displays the raw image and segmentation overlay, and can
optionally load a YOLO segmentation label file to calculate per-class Dice/IoU
for visual testing.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
MAX_PREVIEW_SIZE = (400, 400)
MIN_POLYGON_POINTS = 3

CLASS_NAMES = {
    0: "C2",
    1: "C3",
    2: "C4",
    3: "C5",
    4: "C6",
    5: "C7",
}

OVERLAY_COLORS_RGB = {
    0: (255, 210, 0),    # C2
    1: (245, 245, 0),    # C3
    2: (70, 245, 80),    # C4
    3: (55, 165, 235),   # C5
    4: (235, 70, 235),   # C6
    5: (255, 85, 45),    # C7
}


@dataclass(frozen=True)
class MetricRow:
    class_id: int
    class_name: str
    dice: float | None
    iou: float | None
    detections: int


class ImageZoomWindow:
    """Scrollable image window with simple plus/minus zoom controls."""

    def __init__(self, parent: tk.Tk, title: str, image: Image.Image) -> None:
        self.window = tk.Toplevel(parent)
        self.window.title(title)
        self.window.geometry("1000x800")
        self.window.minsize(520, 420)

        self.original_image = image.convert("RGB")
        self.scale = 1.0
        self.photo: ImageTk.PhotoImage | None = None

        self.window.rowconfigure(1, weight=1)
        self.window.columnconfigure(0, weight=1)

        controls = ttk.Frame(self.window, padding=8)
        controls.grid(row=0, column=0, sticky="ew")

        ttk.Button(controls, text="-", width=4, command=self.zoom_out).pack(side="left")
        ttk.Button(controls, text="+", width=4, command=self.zoom_in).pack(side="left", padx=(6, 0))
        ttk.Button(controls, text="100%", command=self.actual_size).pack(side="left", padx=(12, 0))
        ttk.Button(controls, text="Fit", command=self.fit_to_window).pack(side="left", padx=(6, 0))

        self.scale_label = ttk.Label(controls, text="Zoom: 100%")
        self.scale_label.pack(side="left", padx=(16, 0))

        canvas_frame = ttk.Frame(self.window)
        canvas_frame.grid(row=1, column=0, sticky="nsew")
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_frame, background="#202020", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        y_scroll = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.canvas.yview)
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll = ttk.Scrollbar(canvas_frame, orient="horizontal", command=self.canvas.xview)
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)

        self.image_id = self.canvas.create_image(0, 0, anchor="nw")
        self.window.bind("<Control-plus>", lambda _event: self.zoom_in())
        self.window.bind("<Control-equal>", lambda _event: self.zoom_in())
        self.window.bind("<Control-minus>", lambda _event: self.zoom_out())
        self.window.after(100, self.fit_to_window)

    def zoom_in(self) -> None:
        self.scale = min(self.scale * 1.25, 8.0)
        self._redraw()

    def zoom_out(self) -> None:
        self.scale = max(self.scale / 1.25, 0.1)
        self._redraw()

    def actual_size(self) -> None:
        self.scale = 1.0
        self._redraw()

    def fit_to_window(self) -> None:
        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        width, height = self.original_image.size
        self.scale = min(canvas_width / width, canvas_height / height, 1.0)
        self._redraw()

    def _redraw(self) -> None:
        width, height = self.original_image.size
        new_size = (max(int(width * self.scale), 1), max(int(height * self.scale), 1))
        resized = self.original_image.resize(new_size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.itemconfigure(self.image_id, image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, new_size[0], new_size[1]))
        self.scale_label.configure(text=f"Zoom: {self.scale * 100:.0f}%")


class CervicalSegmentationApp:
    """Small desktop interface for YOLOv11-seg cervical X-ray inference."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Cervical Spine Segmentation")
        self.root.geometry("980x780")
        self.root.minsize(900, 700)

        self.model: YOLO | None = None
        self.model_path = DEFAULT_MODEL_PATH
        self.model_lock = threading.Lock()
        self.worker_queue: queue.Queue[tuple[str, object]] = queue.Queue()

        self.input_photo: ImageTk.PhotoImage | None = None
        self.output_photo: ImageTk.PhotoImage | None = None
        self.input_zoom_image: Image.Image | None = None
        self.output_zoom_image: Image.Image | None = None

        self.current_image_path: Path | None = None
        self.current_label_path: Path | None = None
        self.last_pred_masks: np.ndarray | None = None
        self.last_detection_counts: dict[int, int] | None = None
        self.last_raw_rgb: np.ndarray | None = None

        self._build_ui()
        self._reset_metrics()
        self._poll_worker_queue()

    def _model_display_path(self) -> str:
        try:
            return self.model_path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return str(self.model_path)

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        self.top_panel = ttk.Frame(self.root, padding=(14, 12))
        self.top_panel.grid(row=0, column=0, sticky="ew")
        self.top_panel.columnconfigure(0, weight=1)

        self.model_label = ttk.Label(
            self.top_panel,
            text=f"Selected Model: {self._model_display_path()}",
            font=("Segoe UI", 10, "bold"),
        )
        self.model_label.grid(row=0, column=0, sticky="w")

        button_frame = ttk.Frame(self.top_panel)
        button_frame.grid(row=0, column=1, sticky="e")

        self.model_button = ttk.Button(button_frame, text="Load Model", command=self.load_model_file)
        self.model_button.pack(side="left")

        self.load_button = ttk.Button(button_frame, text="Load X-Ray", command=self.load_xray)
        self.load_button.pack(side="left", padx=(8, 0))

        self.label_button = ttk.Button(button_frame, text="Load Label", command=self.load_label)
        self.label_button.pack(side="left", padx=(8, 0))

        self.zoom_input_button = ttk.Button(
            button_frame,
            text="Zoom Input",
            command=lambda: self.open_zoom("input"),
            state="disabled",
        )
        self.zoom_input_button.pack(side="left", padx=(8, 0))

        self.zoom_output_button = ttk.Button(
            button_frame,
            text="Zoom Output",
            command=lambda: self.open_zoom("output"),
            state="disabled",
        )
        self.zoom_output_button.pack(side="left", padx=(8, 0))

        self.status_label = ttk.Label(self.top_panel, text="Ready", foreground="#444444")
        self.status_label.grid(row=1, column=0, columnspan=2, pady=(8, 0), sticky="w")

        self.middle_panel = ttk.Frame(self.root, padding=(14, 0, 14, 10))
        self.middle_panel.grid(row=1, column=0, sticky="nsew")
        self.middle_panel.columnconfigure(0, weight=1, uniform="image_columns")
        self.middle_panel.columnconfigure(1, weight=1, uniform="image_columns")
        self.middle_panel.rowconfigure(0, weight=1)

        self.input_frame = ttk.LabelFrame(self.middle_panel, text="Input", padding=10)
        self.input_frame.grid(row=0, column=0, padx=(0, 7), sticky="nsew")
        self.input_frame.rowconfigure(0, weight=1)
        self.input_frame.columnconfigure(0, weight=1)

        self.output_frame = ttk.LabelFrame(self.middle_panel, text="Output", padding=10)
        self.output_frame.grid(row=0, column=1, padx=(7, 0), sticky="nsew")
        self.output_frame.rowconfigure(0, weight=1)
        self.output_frame.columnconfigure(0, weight=1)

        self.input_label = ttk.Label(
            self.input_frame,
            text="No Image Loaded",
            anchor="center",
            justify="center",
        )
        self.input_label.grid(row=0, column=0, sticky="nsew")

        self.output_label = ttk.Label(
            self.output_frame,
            text="Awaiting Inference",
            anchor="center",
            justify="center",
        )
        self.output_label.grid(row=0, column=0, sticky="nsew")

        self.bottom_panel = ttk.Frame(self.root, padding=(14, 4, 14, 14))
        self.bottom_panel.grid(row=2, column=0, sticky="ew")
        self.bottom_panel.columnconfigure(0, weight=1)

        self.summary_label = ttk.Label(
            self.bottom_panel,
            text="Mean Dice Score: - | Mean IoU Score: -",
            font=("Segoe UI", 10, "bold"),
        )
        self.summary_label.grid(row=0, column=0, sticky="w")

        columns = ("class_name", "dice", "iou", "detections")
        self.metrics_table = ttk.Treeview(
            self.bottom_panel,
            columns=columns,
            show="headings",
            height=6,
        )
        self.metrics_table.heading("class_name", text="Vertebra")
        self.metrics_table.heading("dice", text="Dice")
        self.metrics_table.heading("iou", text="IoU")
        self.metrics_table.heading("detections", text="Detected Masks")
        self.metrics_table.column("class_name", width=120, anchor="center")
        self.metrics_table.column("dice", width=120, anchor="center")
        self.metrics_table.column("iou", width=120, anchor="center")
        self.metrics_table.column("detections", width=140, anchor="center")
        self.metrics_table.grid(row=1, column=0, pady=(8, 0), sticky="ew")

    def load_model_file(self) -> None:
        model_path = filedialog.askopenfilename(
            title="Select YOLO Model Checkpoint",
            initialdir=str(PROJECT_ROOT / "models"),
            filetypes=[
                ("PyTorch checkpoint", "*.pt"),
                ("All files", "*.*"),
            ],
        )
        if not model_path:
            return

        path = Path(model_path)
        if not path.is_file():
            messagebox.showerror("Model Load Error", f"Model file does not exist:\n{path}")
            return

        with self.model_lock:
            self.model_path = path
            self.model = None

        self.model_label.configure(text=f"Selected Model: {self._model_display_path()}")

        if self.current_image_path is None:
            self.status_label.configure(text=f"Selected model: {self._model_display_path()}")
            return

        label_for_worker = None
        if self.current_label_path is not None and self.current_label_path.stem == self.current_image_path.stem:
            label_for_worker = self.current_label_path

        self._start_inference(
            self.current_image_path,
            label_for_worker,
            f"Selected model {self._model_display_path()}; rerunning {self.current_image_path.name}...",
        )

    def load_xray(self) -> None:
        image_path = filedialog.askopenfilename(
            title="Select Cervical Spine X-Ray",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("All files", "*.*"),
            ],
        )
        if not image_path:
            return

        path = Path(image_path)
        try:
            self._display_input_image(path)
        except Exception as exc:
            messagebox.showerror("Image Load Error", f"Could not load image:\n{exc}")
            return

        label_for_worker = None
        if self.current_label_path is not None and self.current_label_path.stem == path.stem:
            label_for_worker = self.current_label_path
        else:
            self.current_label_path = None

        self.current_image_path = path
        self.last_pred_masks = None
        self.last_detection_counts = None
        if label_for_worker is None:
            status_text = f"Running YOLO inference on {path.name}... Load a label after inference to calculate Dice/IoU."
        else:
            status_text = f"Running YOLO inference on {path.name} with label {label_for_worker.name}..."

        self._start_inference(path, label_for_worker, status_text)

    def _start_inference(self, image_path: Path, label_path: Path | None, status_text: str) -> None:
        self._set_output_placeholder("Running inference...")
        self._reset_metrics()
        self._set_busy(True)
        self.status_label.configure(text=status_text)

        worker = threading.Thread(target=self._run_inference_worker, args=(image_path, label_path), daemon=True)
        worker.start()

    def load_label(self) -> None:
        label_path = filedialog.askopenfilename(
            title="Select YOLO Segmentation Label",
            filetypes=[
                ("YOLO label files", "*.txt"),
                ("Text files", "*.txt"),
                ("All files", "*.*"),
            ],
        )
        if not label_path:
            return

        path = Path(label_path)
        if self.current_image_path is not None and path.stem != self.current_image_path.stem:
            proceed = messagebox.askyesno(
                "Label Filename Mismatch",
                (
                    f"Selected label '{path.name}' does not match image "
                    f"'{self.current_image_path.name}'. Continue anyway?"
                ),
            )
            if not proceed:
                return

        self.current_label_path = path
        self.status_label.configure(text=f"Loaded label: {path.name}")

        if self.last_pred_masks is not None and self.last_raw_rgb is not None:
            try:
                self._refresh_metrics_from_loaded_label()
            except Exception as exc:
                messagebox.showerror("Label Load Error", f"Could not evaluate label:\n{exc}")
        elif self.current_image_path is None:
            self.status_label.configure(text=f"Loaded label: {path.name}. Load an X-ray to evaluate it.")

    def open_zoom(self, image_kind: str) -> None:
        if image_kind == "input":
            image = self.input_zoom_image
            title = "Input X-Ray"
        else:
            image = self.output_zoom_image
            title = "Segmentation Output"

        if image is None:
            messagebox.showinfo("No Image", f"No {image_kind} image is available to zoom.")
            return

        ImageZoomWindow(self.root, title, image)

    def _display_input_image(self, image_path: Path) -> None:
        image = Image.open(image_path)
        image = ImageOps.exif_transpose(image).convert("RGB")
        self.input_zoom_image = image.copy()
        self.last_raw_rgb = np.asarray(image, dtype=np.uint8)
        self.input_photo = self._to_tk_preview(image)
        self.input_label.configure(image=self.input_photo, text="")
        self.zoom_input_button.configure(state="normal")

    def _display_output_array(self, rgb_array: np.ndarray) -> None:
        image = Image.fromarray(rgb_array.astype(np.uint8), mode="RGB")
        self.output_zoom_image = image.copy()
        self.output_photo = self._to_tk_preview(image)
        self.output_label.configure(image=self.output_photo, text="")
        self.zoom_output_button.configure(state="normal")

    def _to_tk_preview(self, image: Image.Image) -> ImageTk.PhotoImage:
        preview = image.copy()
        preview.thumbnail(MAX_PREVIEW_SIZE, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(preview)

    def _set_output_placeholder(self, text: str) -> None:
        self.output_photo = None
        self.output_zoom_image = None
        self.output_label.configure(image="", text=text)
        self.zoom_output_button.configure(state="disabled")

    def _set_busy(self, is_busy: bool) -> None:
        state = "disabled" if is_busy else "normal"
        self.model_button.configure(state=state)
        self.load_button.configure(state=state)
        self.label_button.configure(state=state)

    def _load_model(self) -> YOLO:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")

        with self.model_lock:
            if self.model is None:
                self.model = YOLO(str(self.model_path))
            return self.model

    def _run_inference_worker(self, image_path: Path, label_path: Path | None) -> None:
        try:
            raw_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if raw_bgr is None:
                raise ValueError(f"OpenCV could not read image: {image_path}")
            raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
            height, width = raw_rgb.shape[:2]

            model = self._load_model()
            results = model(str(image_path), verbose=False)
            result = results[0]

            pred_masks, detection_counts = self._prediction_masks_from_result(result, width, height)
            gt_masks = self._load_ground_truth_masks(label_path, width, height) if label_path else None

            metric_rows = self._build_metric_rows(pred_masks, gt_masks, detection_counts)
            summary_text = self._build_summary(metric_rows)
            rgb_overlay = self._render_overlay(raw_rgb, pred_masks, gt_masks)

            self.worker_queue.put(
                (
                    "success",
                    {
                        "image_name": image_path.name,
                        "label_name": label_path.name if label_path else None,
                        "raw_rgb": raw_rgb,
                        "rgb_overlay": rgb_overlay,
                        "pred_masks": pred_masks,
                        "detection_counts": detection_counts,
                        "metric_rows": metric_rows,
                        "summary_text": summary_text,
                    },
                )
            )
        except Exception as exc:
            self.worker_queue.put(("error", exc))

    def _prediction_masks_from_result(self, result, width: int, height: int) -> tuple[np.ndarray, dict[int, int]]:
        class_masks = np.zeros((len(CLASS_NAMES), height, width), dtype=np.uint8)
        detection_counts = {class_id: 0 for class_id in CLASS_NAMES}

        if result.masks is None or result.boxes is None or result.boxes.cls is None:
            return class_masks, detection_counts

        predicted_classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        raw_masks = result.masks.data.detach().cpu().numpy()

        for instance_index, class_id in enumerate(predicted_classes):
            if class_id not in CLASS_NAMES:
                continue
            detection_counts[class_id] += 1
            if instance_index >= raw_masks.shape[0]:
                continue

            instance_mask = raw_masks[instance_index]
            if instance_mask.shape != (height, width):
                instance_mask = cv2.resize(instance_mask, (width, height), interpolation=cv2.INTER_NEAREST)
            binary_mask = (instance_mask > 0.5).astype(np.uint8)
            class_masks[class_id] = np.maximum(class_masks[class_id], binary_mask)

        return class_masks, detection_counts

    def _load_ground_truth_masks(self, label_path: Path | None, width: int, height: int) -> np.ndarray | None:
        if label_path is None:
            return None
        if not label_path.is_file():
            raise FileNotFoundError(f"Label file not found: {label_path}")

        masks = np.zeros((len(CLASS_NAMES), height, width), dtype=np.uint8)
        lines = label_path.read_text(encoding="utf-8").splitlines()

        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 1 + MIN_POLYGON_POINTS * 2:
                raise ValueError(f"Too few YOLO polygon values in {label_path.name}:{line_number}")

            try:
                class_id = int(parts[0])
                values = [float(value) for value in parts[1:]]
            except ValueError as exc:
                raise ValueError(f"Invalid numeric value in {label_path.name}:{line_number}") from exc

            if class_id not in CLASS_NAMES:
                raise ValueError(f"Unsupported class id {class_id} in {label_path.name}:{line_number}")
            if len(values) % 2 != 0:
                raise ValueError(f"Odd number of polygon coordinates in {label_path.name}:{line_number}")
            if len(values) < MIN_POLYGON_POINTS * 2:
                raise ValueError(f"Polygon needs at least {MIN_POLYGON_POINTS} points in {label_path.name}:{line_number}")

            points = np.asarray(values, dtype=np.float32).reshape(-1, 2)
            points[:, 0] = np.clip(np.rint(points[:, 0] * width), 0, width - 1)
            points[:, 1] = np.clip(np.rint(points[:, 1] * height), 0, height - 1)
            cv2.fillPoly(masks[class_id], [points.astype(np.int32)], color=1)

        return masks

    def _build_metric_rows(
        self,
        pred_masks: np.ndarray,
        gt_masks: np.ndarray | None,
        detection_counts: dict[int, int],
    ) -> list[MetricRow]:
        rows: list[MetricRow] = []

        for class_id, class_name in CLASS_NAMES.items():
            dice: float | None = None
            iou: float | None = None

            if gt_masks is not None:
                pred = pred_masks[class_id].astype(bool)
                gt = gt_masks[class_id].astype(bool)
                intersection = float(np.logical_and(pred, gt).sum())
                pred_sum = float(pred.sum())
                gt_sum = float(gt.sum())
                union = float(np.logical_or(pred, gt).sum())

                dice = 1.0 if pred_sum + gt_sum == 0 else (2.0 * intersection) / (pred_sum + gt_sum)
                iou = 1.0 if union == 0 else intersection / union

            rows.append(
                MetricRow(
                    class_id=class_id,
                    class_name=class_name,
                    dice=dice,
                    iou=iou,
                    detections=detection_counts.get(class_id, 0),
                )
            )

        return rows

    def _build_summary(self, metric_rows: list[MetricRow]) -> str:
        dice_values = [row.dice for row in metric_rows if row.dice is not None]
        iou_values = [row.iou for row in metric_rows if row.iou is not None]
        if len(dice_values) == len(CLASS_NAMES) and len(iou_values) == len(CLASS_NAMES):
            mean_dice = sum(dice_values) / len(dice_values)
            mean_iou = sum(iou_values) / len(iou_values)
            return f"Mean Dice Score: {mean_dice:.4f} | Mean IoU Score: {mean_iou:.4f}"
        return "Mean Dice Score: - | Mean IoU Score: -"

    def _render_overlay(
        self,
        raw_rgb: np.ndarray,
        pred_masks: np.ndarray,
        gt_masks: np.ndarray | None,
    ) -> np.ndarray:
        overlay = raw_rgb.copy()
        colored = raw_rgb.copy()
        alpha = 0.35

        for class_id, color in OVERLAY_COLORS_RGB.items():
            pred_mask = pred_masks[class_id].astype(bool)
            if np.any(pred_mask):
                colored[pred_mask] = np.asarray(color, dtype=np.uint8)

        overlay = cv2.addWeighted(raw_rgb, 1.0 - alpha, colored, alpha, 0.0)

        for class_id, color in OVERLAY_COLORS_RGB.items():
            pred_u8 = pred_masks[class_id].astype(np.uint8)
            if not np.any(pred_u8):
                continue
            contours, _ = cv2.findContours(pred_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 2)

        if gt_masks is not None:
            for class_id in CLASS_NAMES:
                gt_u8 = gt_masks[class_id].astype(np.uint8)
                if not np.any(gt_u8):
                    continue
                contours, _ = cv2.findContours(gt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (0, 0, 0), 4)
                cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)

            cv2.putText(
                overlay,
                "Prediction: color fill/outline | Ground truth: white outline",
                (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                "Prediction: color fill/outline | Ground truth: white outline",
                (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        return overlay

    def _refresh_metrics_from_loaded_label(self) -> None:
        if self.current_label_path is None:
            return
        if self.last_pred_masks is None or self.last_detection_counts is None or self.last_raw_rgb is None:
            return

        height, width = self.last_raw_rgb.shape[:2]
        gt_masks = self._load_ground_truth_masks(self.current_label_path, width, height)
        metric_rows = self._build_metric_rows(self.last_pred_masks, gt_masks, self.last_detection_counts)
        summary_text = self._build_summary(metric_rows)
        rgb_overlay = self._render_overlay(self.last_raw_rgb, self.last_pred_masks, gt_masks)

        self._display_output_array(rgb_overlay)
        self.summary_label.configure(text=summary_text)
        self._populate_metrics(metric_rows)
        self.status_label.configure(text=f"Metrics calculated against label: {self.current_label_path.name}")

    def _reset_metrics(self) -> None:
        rows = [
            MetricRow(class_id=class_id, class_name=class_name, dice=None, iou=None, detections=0)
            for class_id, class_name in CLASS_NAMES.items()
        ]
        self.summary_label.configure(text="Mean Dice Score: - | Mean IoU Score: -")
        self._populate_metrics(rows)

    def _populate_metrics(self, rows: list[MetricRow]) -> None:
        for item_id in self.metrics_table.get_children():
            self.metrics_table.delete(item_id)

        for row in rows:
            self.metrics_table.insert(
                "",
                "end",
                values=(
                    row.class_name,
                    self._format_metric(row.dice),
                    self._format_metric(row.iou),
                    str(row.detections),
                ),
            )

    def _format_metric(self, value: float | None) -> str:
        return "-" if value is None else f"{value:.4f}"

    def _poll_worker_queue(self) -> None:
        try:
            while True:
                message_type, payload = self.worker_queue.get_nowait()
                if message_type == "success":
                    self._handle_success(payload)
                elif message_type == "error":
                    self._handle_error(payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_worker_queue)

    def _handle_success(self, payload: object) -> None:
        result = payload
        if not isinstance(result, dict):
            self._handle_error(RuntimeError("Invalid worker payload."))
            return

        self.last_raw_rgb = result["raw_rgb"]
        self.last_pred_masks = result["pred_masks"]
        self.last_detection_counts = result["detection_counts"]

        self._display_output_array(result["rgb_overlay"])
        self.summary_label.configure(text=str(result["summary_text"]))
        self._populate_metrics(result["metric_rows"])
        self.status_label.configure(text=f"Inference complete: {result['image_name']}")
        self._set_busy(False)

    def _handle_error(self, payload: object) -> None:
        error = payload if isinstance(payload, Exception) else RuntimeError(str(payload))
        self._set_output_placeholder("Inference Failed")
        self.status_label.configure(text="Inference failed.")
        self._set_busy(False)
        messagebox.showerror("Inference Error", str(error))


def main() -> None:
    root = tk.Tk()
    CervicalSegmentationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

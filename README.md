# Automated Cervical Spine Segmentation in 2D Radiographs

> **_NOTE:_** This repository supports two execution modes. External users can run the complete preprocessing, training, and MONAI evaluation pipeline from the scripts in this project, or bypass training and use the fine-tuned checkpoint tracked at `models/best.pt`.

---

## 0. Quick Start Guide & Setup

This project implements automated instance segmentation of the cervical vertebrae C2-C7 on 2D lateral radiographs. The dataset used in this pipeline follows the Cervical Spine X-ray Atlas (CSXA) V3.0 format, with raw PNG radiographs and expert JSON point annotations. The public dataset description is available through the [Science Data Bank CSXA V3.0 record](https://www.scidb.cn/en/detail?dataSetId=8e3b3d5e60a348ba961e19d48b881c90) and the associated Scientific Data article, [A high-quality dataset featuring classified and annotated cervical spine X-ray atlas](https://www.nature.com/articles/s41597-024-03383-0).

### System Requirements

- Python 3.10+
- Conda or Miniconda
- NVIDIA GPU with CUDA support
- Tested hardware: NVIDIA RTX 3070 Laptop GPU, 8 GB VRAM
- Tested backend: PyTorch CUDA 12.6
- Core libraries: `ultralytics`, `opencv-python`, `monai`, `torch`, `pyyaml`

### Environment Creation

```powershell
conda create -n spine_env python=3.10 -y
conda activate spine_env
```

Install CUDA-enabled PyTorch. The exact command may change across PyTorch releases, so confirm the current selector at [PyTorch Get Started](https://pytorch.org/get-started/locally/). For the CUDA 12.6 environment used here:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Install project libraries:

```powershell
pip install -r requirements.txt
```

The `requirements.txt` file intentionally does not pin the CUDA PyTorch wheel. Install PyTorch first with the command matching your local CUDA backend, then install the project libraries.

Manual equivalent:

```powershell
pip install ultralytics opencv-python monai pillow pyyaml tqdm
```

The evaluation script falls back to Ultralytics' bundled progress wrapper when standalone `tqdm` is unavailable.

### Dataset Layout

Expected source inputs:

```text
Atlas_vertebra_folds/
  train_atlas_vertebra_fold_0.csv
  val_atlas_vertebra_fold_0.csv

dataset/
  dataset-PNG/       # or local fallback: datasets-PNG/
  dataset-JSON/      # or local fallback: datasets-JSON/
```

Generated YOLOv11-seg layout:

```text
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

### Repository Structure & Git Policy

The GitHub repository tracks the runnable source code, fold CSV definitions, report figures, final checkpoint, and comparison result tables. Raw medical images, expert JSON annotations, generated YOLO splits, training-run artifacts, caches, archives, and scratch weights are ignored by `.gitignore`.

See the full structure note:

```text
docs/PROJECT_STRUCTURE.md
```

Tracked model/report artifacts:

```text
models/best.pt
imgs/
runs/evaluation/heqv_rp_multi_10000_fold_0_train/
```

Ignored local-only artifacts:

```text
dataset/datasets-PNG/
dataset/datasets-JSON/
dataset/images/
dataset/labels/
runs/segment/
error_analysis_plots/
yolo11s-seg.pt
```

### Full Pipeline Commands

```powershell
python convert_data_folds.py
python train.py --dry-run
python train.py
python evaluate_pipeline.py
python app.py
```

### Pretrained Evaluation-Only Mode

```powershell
python evaluate_pipeline.py --model models\best.pt
```

### Desktop GUI Mode

```powershell
python app.py
```

The GUI supports selecting a model checkpoint, loading a raw X-ray, zooming the input/output views, and optionally loading the matching YOLO `.txt` label file to overlay ground-truth contours and calculate per-class Dice/IoU for testing.

Key output files:

```text
models/best.pt
runs/segment/cervical_yolo11s_seg_finetune/results.png
evaluation_results.csv
error_analysis_plots/
runs/evaluation/heqv_rp_multi_10000_fold_0_train/
```

---

## 1. Project Overview

The medical objective is to localize and segment the visible cervical vertebrae in lateral 2D radiographs. A bounding-box detector is not sufficient for this task because vertebral morphology is clinically geometric: the model must approximate the bony contour, not merely draw a rectangular region around each vertebra.

This project therefore converts expert vertebral point annotations into YOLO instance-segmentation labels. Each target object is represented as a class-indexed polygon:

| Class ID | Anatomical Class |
|---:|---|
| 0 | C2 |
| 1 | C3 |
| 2 | C4 |
| 3 | C5 |
| 4 | C6 |
| 5 | C7 |

The final model produces independent vertebral instances, allowing downstream geometric auditing, region masking, and class-wise performance analysis.

![Clean YOLOv11-seg qualitative predictions](imgs/clean_qualitative_yolo_predictions.png)

---

## 2. Methodology Selection: YOLOv11-seg vs. TotalSegmentator

YOLOv11-seg was selected because the input modality is native 2D radiography. The network directly consumes PNG X-ray images and predicts instance polygons in the same plane. Ultralytics documents YOLO11 as supporting instance segmentation through the `yolo11*-seg.pt` model family, including training, validation, prediction, and export modes through a unified API [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/).

TotalSegmentator was not selected as the primary model because it is designed around volumetric CT segmentation. The original TotalSegmentator paper describes automatic segmentation of 104 anatomical structures in body CT images using 3D medical imaging volumes [TotalSegmentator paper](https://arxiv.org/abs/2208.05868). Applying a 3D volumetric framework to single-plane lateral radiographs would require synthetic depth assumptions or pseudo-volume construction.

That mismatch introduces two engineering risks:

1. **Dimensionality mismatch.** A single X-ray projection is not a CT volume. Converting it into pseudo-3D form risks data hallucination because no true through-plane anatomy exists.
2. **Runtime latency.** A 2D YOLOv11-seg small model is more appropriate for consumer GPU deployment. The target hardware is an RTX 3070 Laptop GPU with 8 GB VRAM, where real-time or near-real-time inference is feasible.

The chosen method is therefore a 2D native, instance-aware pipeline:

```text
PNG radiograph -> YOLOv11-seg -> class-wise instance polygons -> MONAI mask metrics
```

---

## 3. Data Preprocessing: The Engineering Core

The preprocessing script `convert_data_folds.py` transforms unorganized CSXA-style PNG and JSON files into fold-aligned YOLOv11-seg training directories. It also wipes the four output folders at runtime so stale labels cannot contaminate a new split.

### 3.1 Vertex Ordering: Clockwise Polygonization

The original expert labels store vertebral point annotations in JSON form. If these points are written into YOLO labels in arbitrary order, a polygon can self-intersect. This is the "bow-tie" failure mode: two diagonals cross and the mask rasterizer fills a geometrically invalid region.

For typical subaxial vertebrae C3-C7, the script enforces the anatomical winding order:

```text
Top-Left (TL) -> Top-Right (TR) -> Bottom-Right (BR) -> Bottom-Left (BL)
```

This guarantees a consistent clockwise polygon and prevents the segmentation mask from collapsing into a crossed quadrilateral.

C2 is handled adaptively because the Axis has atypical shape and labels. The script searches for any annotation label containing `C2` or `Axis`, harvests all available coordinates, removes duplicates, and orders the point cloud geometrically around its center. This preserves YOLO's native support for variable polygon lengths. In the regenerated dataset, C2 is often represented by a 3-point polygon while C3-C7 are represented by 4-point polygons.

### 3.2 Coordinate Normalization

YOLO segmentation labels are resolution-independent. Absolute pixel coordinates are normalized by image width $W$ and height $H$:

$$
x_{\text{norm}} = \frac{x}{W}
$$

$$
y_{\text{norm}} = \frac{y}{H}
$$

Each output label row follows:

```text
<class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
```

All floating-point values are formatted to six decimal places.

### 3.3 Data Partitioning via Cross-Validation Folds

Random percentage splitting was deliberately abandoned. The training and validation partitions are derived from supervisor-provided fold vectors:

```text
Atlas_vertebra_folds/train_atlas_vertebra_fold_0.csv
Atlas_vertebra_folds/val_atlas_vertebra_fold_0.csv
```

This matters because medical imaging baselines must be comparable under identical patient/image membership. A random split would produce a different validation distribution and would make results incomparable to supervisor or reference experiments.

The current fold conversion produced:

| Split | Images | Label Files | Segment Rows | C2 Parsed | C2 Skipped |
|---|---:|---:|---:|---:|---:|
| Train | 3970 | 3970 | 23820 | 3970 | 0 |
| Validation | 993 | 993 | 5958 | 993 | 0 |

Class counts after conversion are balanced:

| Class | Train Count | Validation Count |
|---|---:|---:|
| C2 | 3970 | 993 |
| C3 | 3970 | 993 |
| C4 | 3970 | 993 |
| C5 | 3970 | 993 |
| C6 | 3970 | 993 |
| C7 | 3970 | 993 |

---

## 4. The Training Process

The model is fine-tuned from the local checkpoint:

```text
yolo11s-seg.pt
```

This is transfer learning, not scratch training. Low-level image features such as edges, gradients, and bony contours are inherited from the pretrained segmentation backbone. The training step then specializes higher-level features toward cervical vertebral morphology.

Core training parameters:

| Parameter | Value | Purpose |
|---|---:|---|
| Model | `yolo11s-seg.pt` | Small YOLOv11 segmentation checkpoint |
| Epoch budget | 100 | Maximum training capacity |
| Early stopping patience | 20 | Stop when validation $mAP_{50-95}$ stops improving |
| Batch size | 16 | Fits RTX 3070 Laptop 8 GB VRAM |
| Image size | 640 | Standard YOLO training scale |
| Device | 0 | Dedicated CUDA GPU |
| Optimizer | AdamW | Stable fine-tuning optimizer |
| Frozen layers | 10 | Preserve early pretrained feature extractor layers |

Although the maximum capacity was set to 100 epochs, early stopping terminated the run at epoch 41. The best segmentation checkpoint was selected at epoch 16 by mask $mAP_{50-95}$.

![Training curves](imgs/training_results.png)

![Normalized confusion matrix](imgs/confusion_matrix_normalized.png)

Representative training history:

| Epoch | Box Precision | Box Recall | Box mAP50 | Box mAP50-95 | Mask Precision | Mask Recall | Mask mAP50 | Mask mAP50-95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.89323 | 0.91948 | 0.94256 | 0.78413 | 0.89323 | 0.91948 | 0.94256 | 0.73234 |
| 2 | 0.96620 | 0.98851 | 0.99218 | 0.84243 | 0.96618 | 0.98830 | 0.99217 | 0.78208 |
| 3 | 0.98653 | 0.98644 | 0.99296 | 0.84548 | 0.98653 | 0.98644 | 0.99296 | 0.79592 |
| 10 | 0.99257 | 0.99261 | 0.99314 | 0.85769 | 0.99257 | 0.99261 | 0.99314 | 0.82377 |
| 16 | 0.99419 | 0.99272 | 0.99357 | 0.86479 | 0.99419 | 0.99272 | 0.99357 | 0.83015 |
| 20 | 0.99083 | 0.99434 | 0.99285 | 0.86185 | 0.99263 | 0.99258 | 0.99285 | 0.82665 |
| 41 | 0.99393 | 0.99250 | 0.99346 | 0.85836 | 0.99393 | 0.99250 | 0.99346 | 0.82414 |

The training curve shows fast convergence in the first few epochs, followed by a plateau in high object-level precision and recall. The mask $mAP_{50-95}$ stabilizes lower than $mAP_{50}$ because high-overlap thresholds penalize boundary deviations, especially around C2 and the lower C7 silhouette.

---

## 5. Evaluation Foundations

The model is evaluated in two complementary spaces:

1. **Detector space**, reported by YOLO using precision, recall, $mAP_{50}$, and $mAP_{50-95}$.
2. **Pixel mask space**, audited independently using MONAI Dice and IoU on rasterized class masks.

Intersection over Union is defined as:

$$
\text{IoU}(P, G) = \frac{|P \cap G|}{|P \cup G|}
$$

Average Precision is the area under the precision-recall curve:

$$
AP = \int_0^1 p(r)\,dr
$$

Mean Average Precision over classes $C$ and IoU thresholds $T$ is:

$$
mAP = \frac{1}{|C||T|}\sum_{c \in C}\sum_{t \in T} AP_{c,t}
$$

For YOLO-style reporting:

$$
mAP_{50} = mAP \text{ at IoU threshold } 0.50
$$

$$
mAP_{50-95} = \frac{1}{10}\sum_{t \in \{0.50,0.55,\ldots,0.95\}} mAP_t
$$

### 5.1 MONAI Metrics & Pixel-Level Transformation

YOLOv11-seg emits instance outputs. MONAI evaluates binary masks. The evaluation script therefore converts both ground-truth polygons and predicted instance masks into six-channel binary tensors:

$$
M \in \{0,1\}^{6 \times H \times W}
$$

The six channels correspond to:

$$
[C2, C3, C4, C5, C6, C7]
$$

Ground truth is reconstructed by denormalizing YOLO polygon coordinates back into image pixel space and rasterizing closed polygons with OpenCV. Predictions are extracted from the YOLO result object as instance masks, resized to the native radiograph resolution when necessary, thresholded, and unioned per class.

MONAI metrics are then called using:

```python
DiceMetric(include_background=True, reduction="none", ignore_empty=False)
MeanIoU(include_background=True, reduction="none", ignore_empty=False)
```

The `ignore_empty=False` setting implements the required empty-class safety behavior: if a class is absent from both ground truth and prediction, the class receives a perfect background-consensus score of $1.0$. If the class is present in the ground truth but absent in prediction, the score becomes $0.0$.

Dice coefficient:

$$
\text{Dice}(P, G) = \frac{2|P \cap G|}{|P| + |G|}
$$

Intersection over Union:

$$
\text{IoU}(P, G) = \frac{|P \cap G|}{|P| + |G| - |P \cap G|}
$$

Full validation MONAI audit:

| Class | Anatomical Structure | Mean Dice | Mean IoU | Interpretation |
|---:|---|---:|---:|---|
| 0 | C2 | 0.90917 | 0.83770 | Lowest class score; atypical Axis geometry and frequent mandible overlap make C2 harder than block-like vertebrae. |
| 1 | C3 | 0.94695 | 0.90172 | Strong segmentation; occasionally affected by jawbone overlap and ordinal shifts. |
| 2 | C4 | 0.94550 | 0.89960 | Stable subaxial performance. |
| 3 | C5 | 0.94424 | 0.89707 | Stable subaxial performance with minor boundary variation. |
| 4 | C6 | 0.94021 | 0.89285 | Slightly reduced by lower-neck contrast and local overlap. |
| 5 | C7 | 0.93567 | 0.88760 | Lower than C3-C6 due to shoulder washout and partial inferior obscuration. |
| Mean | C2-C7 | 0.93696 | 0.88609 | Strong aggregate validation performance across 993 validation radiographs. |

C2 underperforms the typical C3-C7 vertebrae because it is not a simple quadrilateral block. The Axis contains more irregular upper anatomy and is frequently confounded by mandibular superimposition. C3-C6 behave more consistently because they share a repeated rectangular or trapezoidal morphology. C7 remains harder than central subaxial levels because shoulder structures reduce local radiographic contrast.

### 5.2 Fold-0 Train-Cohort Comparison Against the Supervisor Baseline

Provided table `Atlas-heqv-rp-multi-10000-fold-0-train.csv` was used as a row-aligned reference baseline. The current YOLOv11-seg model was then evaluated on exactly the same 3,970 image filenames, preserving the same row order, and written to:

```text
runs/evaluation/heqv_rp_multi_10000_fold_0_train/Atlas-heqv-rp-multi-10000-fold-0-train_yolo11s_seg.csv
```

The difference table was computed as:

$$
\Delta_{\text{metric}} = \text{metric}_{YOLOv11\text{-}seg} - \text{metric}_{U\text{-}Net\ reference}
$$

and saved to:

```text
runs/evaluation/heqv_rp_multi_10000_fold_0_train/Atlas-heqv-rp-multi-10000-fold-0-train_yolo11s_seg_minus_reference.csv
```

Because the filename explicitly denotes the fold-0 training cohort, this table is best interpreted as a controlled cohort-matched comparison rather than an unbiased holdout-test claim.

| Cohort | Images | Reference Model | YOLOv11-seg | $\Delta$ |
|---|---:|---:|---:|---:|
| Mean Dice | 3,970 | 0.94754 | 0.94518 | -0.00236 |
| Mean IoU | 3,970 | 0.90129 | 0.89729 | -0.00400 |

Class-wise comparison:

| Class | Anatomy | Ref. Dice | YOLO Dice | $\Delta$ Dice | Ref. IoU | YOLO IoU | $\Delta$ IoU |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | C2 | 0.92328 | 0.91970 | -0.00358 | 0.85840 | 0.85252 | -0.00588 |
| 1 | C3 | 0.95248 | 0.95274 | +0.00026 | 0.91053 | 0.91015 | -0.00038 |
| 2 | C4 | 0.95286 | 0.95046 | -0.00240 | 0.91046 | 0.90670 | -0.00377 |
| 3 | C5 | 0.95302 | 0.94786 | -0.00516 | 0.91076 | 0.90229 | -0.00847 |
| 4 | C6 | 0.95128 | 0.95018 | -0.00110 | 0.90782 | 0.90614 | -0.00168 |
| 5 | C7 | 0.95234 | 0.95014 | -0.00220 | 0.90975 | 0.90594 | -0.00382 |

The comparison is close: the reference remains slightly ahead overall, with a mean Dice advantage of $0.00236$ and a mean IoU advantage of $0.00400$. YOLOv11-seg is effectively tied on the central vertebrae and is marginally higher on C3 Dice, but its largest gap appears at C5 IoU. C2 remains the lowest-scoring anatomy in both tables, which is consistent with the atypical Axis shape and its susceptibility to mandibular overlap.

---

## 6. Qualitative Error Analysis: Failure Mode Discovery

The evaluation script automatically saves overlays into `error_analysis_plots/` when:

$$
\text{dice}_{mean} < 0.75
$$

or when:

$$
N_{\text{detected vertebrae}} \ne 6
$$

In the full validation audit:

| Error Mining Signal | Count |
|---|---:|
| Validation images evaluated | 993 |
| Images with $\text{dice}_{mean} < 0.75$ | 8 |
| Saved error overlays | 39 |
| Overlays with 5 detections | 2 |
| Overlays with 6 detections but low Dice | 2 |
| Overlays with 7 detections | 28 |
| Overlays with 8 detections | 7 |

The visual overlays are prediction-only masks placed over the original radiograph. They allow direct inspection of false positives, duplicate class assignments, missing vertebrae, and class-order shifts.

![Severe failure case](imgs/error_3853150.png)

![Ordinal or duplicate-detection failure](imgs/error_0806158.png)

![Under-detection failure](imgs/error_0498136.png)

### 6.1 Ordinal Assignment Errors

The most frequent qualitative error is not complete segmentation failure. Instead, it is ordinal assignment instability among the visually similar subaxial vertebrae. C3-C6 often share near-identical rectangular silhouettes. A local detector can segment the shape correctly while assigning an adjacent class label incorrectly.

This produces two visible patterns:

1. **Double-class labels.** Two predictions may occupy neighboring vertebral spaces while one anatomical label is duplicated.
2. **Sequence shifts.** A missed or duplicated vertebra can shift downstream class identities, so C4 may be predicted over C5, or C5 over C6.

The current YOLO model reasons locally per instance. It does not explicitly enforce the global cervical sequence:

$$
C2 \rightarrow C3 \rightarrow C4 \rightarrow C5 \rightarrow C6 \rightarrow C7
$$

This explains why the mask boundary can be visually good while the class identity or detection count is wrong.

### 6.2 Obscuration & Noise

Two anatomy-specific obscuration regimes dominate low-quality examples:

1. **Mandibular superimposition over C2/C3.** The jawbone overlaps the upper cervical spine in lateral views. This reduces C2 boundary visibility and makes the Axis more likely to fragment or merge with neighboring soft-tissue structures.
2. **Shoulder and muscle washout over C7.** The lower cervical spine is frequently obscured by shoulder mass and low contrast. C7 is therefore more vulnerable to partial masks, missing detections, and low-confidence predictions.

Noise does not affect all classes equally. It is anatomically localized. The central subaxial vertebrae C4-C6 are usually the clearest because they are away from the mandible and above the densest shoulder structures.

---

## 7. Conclusion & Future Work

This project demonstrates a complete, deterministic cervical spine instance segmentation pipeline:

```text
CSXA PNG/JSON inputs
  -> deterministic fold conversion
  -> YOLOv11-seg transfer learning
  -> MONAI pixel-level Dice/IoU audit
  -> automated qualitative error mining
```

The pipeline is valid for six-class segmentation of C2-C7 and achieves strong validation performance:

$$
\overline{\text{Dice}} = 0.93696
$$

$$
\overline{\text{IoU}} = 0.88609
$$

The main remaining limitation is anatomical sequence awareness. YOLOv11-seg can identify local vertebral instances, but it does not explicitly model ordered cervical topology. Future work should therefore prioritize:

1. **Sequence correction post-processing.** Add a lightweight graph or dynamic-programming layer that enforces the anatomical order C2-C7 from cranial to caudal direction.
2. **Hard example mining.** Re-train with oversampling from `error_analysis_plots/`, especially C2 mandibular overlap and C7 shoulder washout examples.
3. **Class-aware confidence calibration.** Use class-specific confidence thresholds because C2 and C7 have different visibility regimes than C3-C6.
4. **Shape priors.** Add geometric plausibility checks for duplicate or missing detections, such as centerline ordering and inter-vertebral spacing constraints.

---

## 8. Desktop GUI Application

The repository includes a lightweight desktop interface in `app.py` for interactive demonstration and local testing. It uses Python's standard `tkinter` and `ttk` widgets, Pillow for image display, OpenCV for mask rasterization, and Ultralytics YOLO for inference.

Launch command:

```powershell
python app.py
```

The GUI starts with the default fine-tuned checkpoint:

```text
models/best.pt
```

Main controls:

| Control | Purpose |
|---|---|
| `Load Model` | Select a different YOLO `.pt` checkpoint from the filesystem. If an X-ray is already loaded, the app reruns inference with the newly selected model. |
| `Load X-Ray` | Select a `.png`, `.jpg`, or `.jpeg` cervical spine radiograph and immediately run segmentation. |
| `Load Label` | Select a matching YOLO segmentation `.txt` file for testing against ground truth. |
| `Zoom Input` | Open the raw X-ray in a scrollable zoom window. |
| `Zoom Output` | Open the prediction overlay in a scrollable zoom window. |

Recommended testing workflow:

1. Run `python app.py`.
2. Confirm the selected model path in the top panel, or click `Load Model` and choose another `.pt` checkpoint.
3. Click `Load X-Ray` and select a radiograph from `dataset/images/val/` or another local image folder.
4. Inspect the model overlay in the output panel.
5. Click `Load Label` and select the matching label file from `dataset/labels/val/` when ground-truth testing is needed.
6. Use `Zoom Input` or `Zoom Output` to inspect fine vertebral boundaries.

When a label is loaded, prediction masks are shown as colored translucent C2-C7 regions, while ground truth is drawn as a white contour. The metrics table then reports per-class Dice and IoU for C2, C3, C4, C5, C6, and C7. Without a label file, the Dice and IoU fields remain blank and the table still reports detected mask counts.

This GUI is intentionally a minimal inspection tool. The production quantitative audit remains `evaluate_pipeline.py`, because that script processes the full validation fold and writes reproducible CSV results.

---

## 9. Additional Resources

Core project references:

- [Cervical Spine X-ray Atlas (CSXA) V3.0, Science Data Bank](https://www.scidb.cn/en/detail?dataSetId=8e3b3d5e60a348ba961e19d48b881c90)
- [CSXA Scientific Data article](https://www.nature.com/articles/s41597-024-03383-0)
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics segmentation task documentation](https://docs.ultralytics.com/tasks/segment/)
- [MONAI metrics documentation](https://docs.monai.io/en/latest/metrics.html)
- [PyTorch CUDA installation selector](https://pytorch.org/get-started/locally/)

Deep learning and medical image segmentation references:

- [Dive into Deep Learning](https://d2l.ai/)
- [DeepLearning.AI AI for Medicine Specialization](https://www.deeplearning.ai/courses/ai-for-medicine-specialization/)
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [TotalSegmentator: robust segmentation of 104 anatomical structures in CT images](https://arxiv.org/abs/2208.05868)
- [Fully automatic cervical vertebrae segmentation framework for X-ray images](https://www.sciencedirect.com/science/article/pii/S0169260717305126)
- [SpineFM: Leveraging Foundation Models for Automatic Spine X-ray Segmentation](https://arxiv.org/abs/2411.00326)

Repository scripts:

| Script | Function |
|---|---|
| `convert_data_folds.py` | Converts CSXA PNG/JSON annotations into deterministic YOLOv11-seg train/validation folders. |
| `train.py` | Fine-tunes `yolo11s-seg.pt` with CUDA checks, early stopping, and overfitting guardrails. |
| `evaluate_pipeline.py` | Runs validation inference, rasterizes predictions and ground truth, computes MONAI Dice/IoU, and saves error overlays. |
| `app.py` | Launches the tkinter desktop GUI for selecting a model, loading an X-ray, zooming outputs, and optionally testing against YOLO label files. |

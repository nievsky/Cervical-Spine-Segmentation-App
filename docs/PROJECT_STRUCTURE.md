# Project Structure

The repository keeps reproducible source code, configuration, report assets, fold definitions, and the final lightweight checkpoint under version control. Raw medical data, generated YOLO splits, training outputs, caches, and scratch model files stay local.

```text
.
├── README.md
├── requirements.txt
├── data.yaml
├── app.py
├── convert_data_folds.py
├── train.py
├── evaluate_pipeline.py
├── Atlas_vertebra_folds/
│   ├── train_atlas_vertebra_fold_*.csv
│   └── val_atlas_vertebra_fold_*.csv
├── dataset/
│   ├── README.md
│   ├── datasets-PNG/       # ignored raw X-ray images
│   ├── datasets-JSON/      # ignored raw expert labels
│   ├── images/             # ignored generated YOLO images
│   └── labels/             # ignored generated YOLO labels
├── imgs/
│   └── report figures tracked by Git
├── models/
│   ├── README.md
│   └── best.pt             # tracked final checkpoint
├── runs/
│   └── evaluation/
│       └── heqv_rp_multi_10000_fold_0_train/
│           ├── Atlas-heqv-rp-multi-10000-fold-0-train_yolo11s_seg.csv
│           └── Atlas-heqv-rp-multi-10000-fold-0-train_yolo11s_seg_minus_reference.csv
└── docs/
    └── PROJECT_STRUCTURE.md
```

## Tracked

- Python entry points: `app.py`, `convert_data_folds.py`, `train.py`, `evaluate_pipeline.py`
- Report and documentation: `README.md`, `docs/PROJECT_STRUCTURE.md`
- Reproducibility configuration: `data.yaml`, `requirements.txt`
- Fold definitions and comparison tables required by the report
- Final report assets in `imgs/`
- Final model checkpoint at `models/best.pt`

## Ignored

- Raw CSXA images and JSON annotations
- Generated `dataset/images/` and `dataset/labels/`
- Root smoke/full evaluation CSVs that can be regenerated
- Error-analysis overlay dumps
- Ultralytics `runs/segment/` training artifacts and scratch weights
- Python caches, local environments, archives, databases, and exported deployment formats

## Recreate Generated Local State

```powershell
python convert_data_folds.py
python train.py --dry-run
python train.py
python evaluate_pipeline.py
python app.py
```

# Dataset Directory

This directory is intentionally not used to store version-controlled medical image data.

Expected local source data:

```text
dataset/
  datasets-PNG/       # raw X-ray PNG files, ignored by Git
  datasets-JSON/      # raw expert annotation JSON files, ignored by Git
```

The preprocessing script generates the YOLOv11-seg training layout:

```text
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

Those generated folders are also ignored by Git because they can be recreated with:

```powershell
python convert_data_folds.py
```

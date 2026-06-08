# Model Directory

This directory stores the final fine-tuned checkpoint used by the report and GUI:

```text
models/best.pt
```

Base checkpoints and experimental weights are ignored by Git. Keep large or temporary files such as `yolo11s-seg.pt`, `last.pt`, exported ONNX/engine files, and scratch checkpoints local unless they are explicitly required for release.

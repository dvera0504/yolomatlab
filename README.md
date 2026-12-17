# From-scratch PyTorch object detector

`train_detector.py` trains a small object detector from scratch. Asteroid is the default dataset and is loaded directly from `asteroid/labels/bbox_train.csv` and `bbox_val.csv`; no conversion step is needed. The CSV boxes are converted to normalized center/width/height targets in memory. Asteroid is treated as one class (Bennu/asteroid).

## Run asteroid training

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe train_detector.py
```

The default run uses 20 epochs. It shows epoch and batch progress, average training loss, and validation precision, recall, F1, and matched-box IoU. Optional settings include `--batch-size`, `--image-size`, and `--preview-count`. Use `--dataset coco8` to train on the original small COCO8 sample.

Outputs are written under `runs/asteroid/`:

- `detector.pt` — trained model weights and configuration
- `training_metrics.csv` — training loss and validation metrics for every epoch
- `training_summary.json` — run details and final/best validation results
- `val_annotated/` — up to 24 validation images, with ground-truth boxes in green and predicted boxes in red

Metrics use a 0.20 confidence threshold and 0.50 IoU threshold. Preview predictions use a lower confidence threshold to make model output visible.


## Faster R-CNN fine-tuning (`rcnn/`)

The `rcnn/` folder fine-tunes a COCO-pretrained torchvision Faster R-CNN on the same asteroid dataset. See [`rcnn/README.md`](rcnn/README.md) for setup, installs, and how to run it.

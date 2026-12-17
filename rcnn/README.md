# Faster R-CNN fine-tuning on the Bennu asteroid dataset

This folder fine-tunes a COCO-pretrained **Faster R-CNN (ResNet-50 FPN)** from torchvision
on the asteroid dataset, which has one class (Bennu). It follows the official
[TorchVision Object Detection Finetuning Tutorial](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html).
The full tutorial is in `torchvision_tutorial.py`.

## Files

| File | What it is |
|---|---|
| `r-cnn.py` | **Main script:** asteroid dataset class, model, training loop, evaluation, checkpoints and a prediction image |
| `engine.py`, `utils.py`, `coco_eval.py`, `coco_utils.py`, `transforms.py` | Helper files from the tutorial ([torchvision/references/detection](https://github.com/pytorch/vision/tree/main/references/detection)) |
| `train.py`, `presets.py`, `group_by_aspect_ratio.py`, `REFERENCE_README.md` | The rest of torchvision's reference detection scripts, kept for reference and not used by `r-cnn.py` |
| `torchvision_tutorial.py` | The tutorial being followed |
| `requirements.txt` | Package versions used on the original machine |

`engine.py` has one small change from upstream: `torch.cuda.amp.autocast(...)` became
`torch.amp.autocast("cuda", ...)`, which removes a deprecation warning.

---

## Setup on a new computer (Windows, PowerShell)

### 1. Install Python
The original machine used **Python 3.14.11** (64-bit). Any Python version that PyTorch
supports will work. Check your version with:
```powershell
python --version
```

### 2. Clone the repo
```powershell
git clone https://github.com/dvera0504/yolomatlab.git
cd yolomatlab
git checkout rcnn-finetuning   # only needed until this branch is merged into main
cd rcnn
```

### 3. Create a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. You can also skip activating
and call `.\.venv\Scripts\python.exe` directly in every command.

### 4. Install PyTorch and torchvision
Choose **one** of these, depending on the machine:

```powershell
# No NVIDIA GPU (CPU only), which is what the original machine used:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU: run nvidia-smi to check, then pick the CUDA build from
# https://pytorch.org/get-started/locally/  For example:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
A GPU makes training **much** faster (see the timings below). `r-cnn.py` uses the GPU
automatically if PyTorch can see one.

### 5. Install the other packages
```powershell
pip install pycocotools matplotlib
```
`pycocotools` runs the COCO mAP evaluation in `engine.evaluate`. `matplotlib` saves
the prediction image. To install the exact versions that were tested, run
`pip install -r requirements.txt` instead (after step 4).

Check that everything installed:
```powershell
python -c "import torch, torchvision, pycocotools, matplotlib; print(torch.__version__, torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
```

### 6. Get the dataset
The dataset (~5.3 GB, ~51,600 files) is **not** in git. A zip of it is in OneDrive:

`OneDrive - The University of Western Ontario\rcnn-asteroid-dataset\datasets.zip`

Unzip it **into this `rcnn` folder**, so the layout looks like this:
```
rcnn/
  r-cnn.py
  datasets/
    classes.txt            (one line: Bennu)
    images/train|val|test/*.jpg   (1024x1024)
    labels/train|val|test/*.txt   (YOLO format: class cx cy w h, normalized)
```
```powershell
tar -xf "$env:USERPROFILE\OneDrive - The University of Western Ontario\rcnn-asteroid-dataset\datasets.zip"
```
To keep the dataset somewhere else, pass `--data-path C:\path\to\datasets` when you run the script.

Split sizes: train 38,499 / val 8,251 / test 4,853. Each image has exactly one asteroid box.

---

## Running training

Run all commands from inside the `rcnn` folder:

```powershell
# Quick run: 1,000 train / 200 val images, 512px, 2 epochs (~1-1.5 h on CPU)
python r-cnn.py --epochs 2 --train-subset 1000 --val-subset 200 --min-size 512

# Bigger run
python r-cnn.py --epochs 3 --train-subset 5000 --val-subset 500 --min-size 512

# Full dataset (realistic only on a GPU)
python r-cnn.py --epochs 10 --batch-size 4
```

Options (`python r-cnn.py --help`):

| Flag | Default | Meaning |
|---|---|---|
| `--data-path` | `datasets` | dataset root folder |
| `--model` | `resnet50` | `resnet50` = COCO-pretrained Faster R-CNN ResNet-50 FPN; `mobilenet` = ImageNet MobileNetV2 backbone with a new detection head (faster, but needs more epochs) |
| `--epochs` | 2 | number of epochs |
| `--batch-size` | 2 | images per step |
| `--lr` | 0.005 | SGD learning rate (momentum 0.9, weight decay 5e-4, StepLR ×0.1 every 3 epochs) |
| `--workers` | 4 | DataLoader worker processes |
| `--train-subset` / `--val-subset` | 0 (all) | use a fixed random subset of N images |
| `--min-size` | 800 | images are resized so the shorter side is this many pixels; 512 is much faster, and the asteroids are large, so little accuracy is lost |
| `--print-freq` | 10 | log every N iterations |
| `--output-dir` | `checkpoints` | where outputs are written |

Outputs in `--output-dir`:
- `resnet50_epoch{N}.pth`: model, optimizer and scheduler state after each epoch
- `prediction.png`: predicted boxes (score > 0.5) drawn on the first test image

After each epoch the script prints COCO-style AP/AR on the validation set.

### Loading a checkpoint later
```python
import torch
from importlib import import_module
rcnn = import_module("r-cnn")               # the filename has a dash, so import it this way
model = rcnn.get_model_detection(num_classes=2, min_size=512)
ckpt = torch.load("checkpoints/resnet50_epoch1.pth", map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model"])
model.eval()
```

### Timings measured on the original laptop (i7-12650H, CPU only)
- Training at 800px: about 3.5 s per image, so one full epoch over 38.5k images takes about **37 h**
- Training at 512px: about 1.9 s per image
- Evaluation at 800px: about 3.3 s per image

On an NVIDIA GPU, expect it to be tens of times faster.

---

## What was changed from the tutorial

- The `Asteroid` dataset reads YOLO-format labels and converts them to the **XYXY pixel**
  boxes that Faster R-CNN needs. It also adds `image_id`, `area` and `iscrowd`, which
  the COCO evaluator needs.
- Labels are `class_id + 1`, because label 0 is reserved for background, so `num_classes = 2`.
- The pretrained box predictor is replaced with a new 2-class `FastRCNNPredictor`.
- Training uses `images/train` and evaluation uses `images/val`, instead of the
  tutorial's random 50-image split.
- The code runs inside `if __name__ == "__main__":`, which Windows needs when
  DataLoader workers are > 0.

## Notes and troubleshooting

- **First run downloads weights** (~160 MB) to `%USERPROFILE%\.cache\torch\hub\checkpoints`.
  Corporate networks sometimes block `download.pytorch.org`. If that happens, copy that file
  from another computer into the same folder.
- **Errors in DataLoader worker processes / running out of memory:** lower `--workers`
  (try 0) or `--batch-size`.
- **`pycocotools` fails to install:** upgrade pip first. If there's still no wheel for your
  Python version, install the "Microsoft C++ Build Tools" and retry, or use a Python version
  that has a prebuilt wheel.
- `.pth` checkpoints, `datasets/` and `.venv/` are git-ignored on purpose, because they are
  too big for GitHub.

import argparse
import os
import time

import torch
import torchvision
from torchvision import tv_tensors
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import box_convert
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import functional as F
from torchvision.utils import draw_bounding_boxes

import utils
from engine import evaluate, train_one_epoch

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
ROOT = "datasets"


class Asteroid(torch.utils.data.Dataset):
    """
    YOLO-format object detection dataset (bounding boxes only).

    Expected layout:
        root/
            images/train/*.jpg (or .png, .jpeg, .bmp)
            labels/train/*.txt   (same file stem as the image)

    Each label line is:  class_id x_center y_center width height
    where all values are normalized to [0, 1] by image width/height.

    Targets follow the torchvision detection format:
        boxes    FloatTensor[N, 4] in XYXY absolute pixels
        labels   Int64Tensor[N]    class_id + 1 (0 is reserved for background)
        image_id int, area FloatTensor[N], iscrowd Int64Tensor[N]  (used by the COCO evaluator)
    """

    def __init__(self, root, split="train", transforms=None):
        self.root = root
        self.split = split
        self.transforms = transforms

        self.img_dir = os.path.join(root, "images", split)
        self.label_dir = os.path.join(root, "labels", split)

        self.imgs = sorted(
            f for f in os.listdir(self.img_dir) if f.lower().endswith(IMAGE_EXTS)
        )

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        label_name = os.path.splitext(img_name)[0] + ".txt"

        img = read_image(os.path.join(self.img_dir, img_name), mode=ImageReadMode.RGB)
        img = tv_tensors.Image(img)
        _, h, w = img.shape

        # Parse "class cx cy w h" lines; a missing file means no objects
        label_path = os.path.join(self.label_dir, label_name)
        rows = []
        if os.path.exists(label_path):
            with open(label_path) as f:
                rows = [[float(v) for v in line.split()] for line in f if line.strip()]
        data = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)

        labels = data[:, 0].long() + 1  # 0 is reserved for background

        # Normalized cx, cy, w, h -> pixels -> XYXY (what Faster R-CNN expects)
        scale = torch.tensor([w, h, w, h], dtype=torch.float32)
        boxes = box_convert(data[:, 1:] * scale, in_fmt="cxcywh", out_fmt="xyxy")

        target = {
            "boxes": tv_tensors.BoundingBoxes(
                boxes, format="XYXY", canvas_size=F.get_size(img)
            ),
            "labels": labels,
            "image_id": idx,
            "area": (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]),
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.imgs)


def get_model_detection(num_classes, min_size=800, max_size=1333):
    # load a Faster R-CNN (ResNet-50 FPN backbone) pre-trained on COCO
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT", min_size=min_size, max_size=max_size
    )
    # get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def get_model_mobilenet(num_classes, min_size=800, max_size=1333):
    # Alternative from the tutorial: an ImageNet-pretrained MobileNetV2 backbone
    # with a new Faster R-CNN head. Much faster on CPU, but the detection head
    # starts from scratch, so it needs more epochs.
    backbone = torchvision.models.mobilenet_v2(weights="DEFAULT").features
    # ``FasterRCNN`` needs to know the number of output channels in the backbone
    backbone.out_channels = 1280
    anchor_generator = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),), aspect_ratios=((0.5, 1.0, 2.0),)
    )
    roi_pooler = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=["0"], output_size=7, sampling_ratio=2
    )
    return FasterRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        min_size=min_size,
        max_size=max_size,
    )


def get_transform(train):
    transforms = []
    if train:
        transforms.append(T.RandomHorizontalFlip(0.5))
    transforms.append(T.ToDtype(torch.float, scale=True))
    transforms.append(T.ToPureTensor())
    return T.Compose(transforms)


def subset(dataset, n, seed=0):
    """Random fixed subset of n samples (n <= 0 means use everything)."""
    if n <= 0 or n >= len(dataset):
        return dataset
    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=g)[:n].tolist()
    return torch.utils.data.Subset(dataset, indices)


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune Faster R-CNN on the asteroid dataset")
    p.add_argument("--data-path", default=ROOT)
    p.add_argument("--model", choices=["resnet50", "mobilenet"], default="resnet50")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--train-subset", type=int, default=0, help="0 = full train split")
    p.add_argument("--val-subset", type=int, default=0, help="0 = full val split")
    p.add_argument("--min-size", type=int, default=800, help="resize shorter side to this (model default 800)")
    p.add_argument("--print-freq", type=int, default=10)
    p.add_argument("--output-dir", default="checkpoints")
    return p.parse_args()


def main():
    args = parse_args()

    # train on the accelerator or on the CPU, if an accelerator is not available
    device = (
        torch.accelerator.current_accelerator()
        if torch.accelerator.is_available()
        else torch.device("cpu")
    )
    print("Device:", device)

    # our dataset has two classes only - background and asteroid (Bennu)
    num_classes = 2

    dataset = Asteroid(args.data_path, "train", get_transform(train=True))
    dataset_val = Asteroid(args.data_path, "val", get_transform(train=False))
    dataset = subset(dataset, args.train_subset)
    dataset_val = subset(dataset_val, args.val_subset)
    print(f"Train images: {len(dataset)} | Val images: {len(dataset_val)}")

    # define training and validation data loaders
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=utils.collate_fn,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=utils.collate_fn,
    )

    # get the model using our helper function
    if args.model == "resnet50":
        model = get_model_detection(num_classes, min_size=args.min_size)
    else:
        model = get_model_mobilenet(num_classes, min_size=args.min_size)
    model.to(device)

    # construct an optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    # and a learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    os.makedirs(args.output_dir, exist_ok=True)
    for epoch in range(args.epochs):
        t0 = time.time()
        # train for one epoch, printing every print_freq iterations
        train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=args.print_freq)
        # update the learning rate
        lr_scheduler.step()
        ckpt = os.path.join(args.output_dir, f"{args.model}_epoch{epoch}.pth")
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "lr_scheduler": lr_scheduler.state_dict(), "epoch": epoch, "args": vars(args)},
            ckpt,
        )
        print(f"Saved {ckpt} (epoch took {time.time() - t0:.0f}s)")
        # evaluate on the validation set
        evaluate(model, data_loader_val, device=device)

    print("That's it!")

    # Visualize a prediction on one test image
    test_dir = os.path.join(args.data_path, "images", "test")
    test_name = sorted(os.listdir(test_dir))[0]
    image = read_image(os.path.join(test_dir, test_name), mode=ImageReadMode.RGB)
    eval_transform = get_transform(train=False)

    model.eval()
    with torch.no_grad():
        x = eval_transform(image).to(device)
        pred = model([x])[0]

    keep = pred["scores"] > 0.5
    pred_labels = [f"asteroid: {s:.3f}" for s in pred["scores"][keep]]
    pred_boxes = pred["boxes"][keep].long()
    output_image = draw_bounding_boxes(image, pred_boxes, pred_labels, colors="red", width=4)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = os.path.join(args.output_dir, "prediction.png")
    plt.figure(figsize=(12, 12))
    plt.imshow(output_image.permute(1, 2, 0))
    plt.axis("off")
    plt.savefig(out_path, bbox_inches="tight")
    print("Saved prediction visualization to", out_path)


if __name__ == "__main__":
    # The __main__ guard is required on Windows when DataLoader uses num_workers > 0
    main()

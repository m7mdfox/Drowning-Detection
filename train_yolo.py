"""
train_yolo.py
-------------
Fine-tunes YOLOv8s on the merged drowning detection dataset.

Run after prepare_dataset.py:
    python train_yolo.py

Outputs:
    runs/detect/drown_v1/weights/best.pt   ← use this in DrownDetect.py
    runs/detect/drown_v1/weights/last.pt
    runs/detect/drown_v1/results.csv       ← training metrics
"""

import os
import sys
from pathlib import Path

ROOT       = Path(__file__).parent
DATA_YAML  = ROOT / "datasets" / "merged" / "data.yaml"
OUTPUT_DIR = ROOT / "runs" / "detect"

# ── Training config ────────────────────────────────────────────────────────────
MODEL      = "yolov8s.pt"      # Starting checkpoint (pretrained on COCO)
EPOCHS     = 60
IMG_SIZE   = 640
BATCH      = 8                 # Lower for CPU; increase to 16 if GPU available
WORKERS    = 2
PROJECT    = str(OUTPUT_DIR)
NAME       = "drown_v1"
PATIENCE   = 15                # Early stopping patience


def check_dataset():
    if not DATA_YAML.exists():
        print("❌ datasets/merged/data.yaml not found.")
        print("   Run:  python prepare_dataset.py  first!")
        sys.exit(1)

    from pathlib import Path
    import yaml
    info = yaml.safe_load(DATA_YAML.read_text())
    merged = Path(info["path"])
    train_imgs = list((merged / "images" / "train").glob("*"))
    val_imgs   = list((merged / "images" / "val").glob("*"))

    if len(train_imgs) < 10:
        print(f"⚠️  Only {len(train_imgs)} training images found.")
        print("   Check that prepare_dataset.py ran correctly.")
        if len(train_imgs) == 0:
            sys.exit(1)

    print(f"✅ Dataset: {len(train_imgs)} train / {len(val_imgs)} val images")
    return info


def train():
    print("=" * 60)
    print("  YOLOv8 Fine-Tuning — Drowning Detection")
    print(f"  Model   : {MODEL}")
    print(f"  Epochs  : {EPOCHS}")
    print(f"  Img size: {IMG_SIZE}")
    print(f"  Output  : {OUTPUT_DIR / NAME}")
    print("=" * 60)

    dataset_info = check_dataset()

    from ultralytics import YOLO
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Train] Device: {device}")
    if device == "cpu":
        print("[Train] ⚠️  Training on CPU will be slow (~2-4 hrs).")
        print("[Train]    For GPU speed, use Python 3.12 + CUDA PyTorch.")

    model = YOLO(MODEL)

    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        workers=WORKERS,
        device=device,
        project=PROJECT,
        name=NAME,
        patience=PATIENCE,
        save=True,
        plots=True,
        verbose=True,
        # Augmentation for pool environments
        flipud=0.3,       # Vertical flip (underwater cam)
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        mosaic=1.0,
    )

    best = Path(PROJECT) / NAME / "weights" / "best.pt"
    print("\n" + "=" * 60)
    print("  Training complete!")
    print(f"  Best weights : {best}")
    print(f"  mAP@50       : {results.results_dict.get('metrics/mAP50(B)', 'see results.csv'):.3f}")
    print("\nNext step:")
    print("  python DrownDetect.py --overhead videos/drowning_1.mp4 --model", best)
    print("=" * 60)

    return best


if __name__ == "__main__":
    train()

"""
prepare_dataset.py
------------------
Downloads all 4 drowning datasets and merges them into a single
YOLOv8-compatible structure under datasets/merged/.

Folder output:
    datasets/merged/
        images/train/   images/val/
        labels/train/   labels/val/
        data.yaml

Run once before training:
    python prepare_dataset.py
"""

import os
import shutil
import random
import glob
import yaml
from pathlib import Path

ROOT       = Path(__file__).parent
DATASETS   = ROOT / "datasets"
MERGED     = DATASETS / "merged"
TRAIN_IMG  = MERGED / "images" / "train"
VAL_IMG    = MERGED / "images" / "val"
TRAIN_LBL  = MERGED / "labels" / "train"
VAL_LBL    = MERGED / "labels" / "val"

for d in [TRAIN_IMG, VAL_IMG, TRAIN_LBL, VAL_LBL]:
    d.mkdir(parents=True, exist_ok=True)

VAL_SPLIT  = 0.15   # 15% of images go to validation
SEED       = 42


# ── Dataset class names we accept ─────────────────────────────────────────────
# Different datasets use different class IDs. We normalise everything to:
#   0 = person_drowning
#   1 = person_swimming  (or just 'person' if dataset has no drowning class)
#
# Datasets with a single class (all persons labeled as drowning):
SINGLE_CLASS_AS_DROWNING = True   # treat single-class datasets as drowning=0


def _remap_label_file(src: Path, dst: Path, class_map: dict[int, int]):
    """Read a YOLO label file, remap class indices, write to dst."""
    lines = []
    for line in src.read_text().strip().splitlines():
        parts = line.split()
        if not parts:
            continue
        old_cls = int(parts[0])
        new_cls = class_map.get(old_cls, -1)
        if new_cls < 0:
            continue   # skip classes we don't want
        lines.append(f"{new_cls} {' '.join(parts[1:])}")
    dst.write_text("\n".join(lines))


def _merge_yolo_folder(src_images: Path, src_labels: Path,
                        class_map: dict[int, int], prefix: str):
    """Copy and remap images + labels from a source YOLOv8 split folder."""
    if not src_images.exists():
        return 0

    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    imgs = [f for f in src_images.iterdir() if f.suffix.lower() in image_exts]
    random.shuffle(imgs)
    n_val = max(1, int(len(imgs) * VAL_SPLIT))

    val_set = set(f.stem for f in imgs[:n_val])
    count   = {"train": 0, "val": 0}

    for img in imgs:
        lbl_src = src_labels / (img.stem + ".txt")
        if not lbl_src.exists():
            continue   # skip unannotated images

        split      = "val" if img.stem in val_set else "train"
        new_name   = f"{prefix}_{img.name}"
        img_dst    = (VAL_IMG if split == "val" else TRAIN_IMG) / new_name
        lbl_dst    = (VAL_LBL if split == "val" else TRAIN_LBL) / f"{prefix}_{img.stem}.txt"

        shutil.copy2(img, img_dst)
        _remap_label_file(lbl_src, lbl_dst, class_map)
        count[split] += 1

    return count["train"] + count["val"]


# ── 1. Kaggle: leenahma yolov11 drowning detection ────────────────────────────
def prep_kaggle():
    print("\n[1/4] Kaggle: leenahma/yolov11-drowning-detection-dataset")
    try:
        import kagglehub
        path = Path(kagglehub.dataset_download(
            "leenahma/yolov11-drowning-detection-dataset"))
        print(f"      Path: {path}")

        # Discover the dataset structure (it may vary)
        for split in ["train", "valid", "test"]:
            img_dir = path / split / "images"
            lbl_dir = path / split / "labels"
            if not img_dir.exists():
                # Try nested structure
                candidates = list(path.rglob(f"{split}/images"))
                if candidates:
                    img_dir = candidates[0]
                    lbl_dir = candidates[0].parent / "labels"

            if img_dir.exists() and lbl_dir.exists():
                n = _merge_yolo_folder(img_dir, lbl_dir,
                                        class_map={0: 0},  # drowning → 0
                                        prefix="kg1")
                print(f"        {split}: {n} images merged")
    except Exception as e:
        print(f"      ❌ Error: {e}")


# ── 2. Roboflow: beachpoolsafety / swimming-drowning-detection v8 ─────────────
def prep_rf_swimming():
    print("\n[2/4] Roboflow: beachpoolsafety/swimming-drowning-detection v8")
    dst_dir = DATASETS / "swimming_drowning_v8"
    if not dst_dir.exists():
        try:
            from roboflow import Roboflow
            rf = Roboflow(api_key="unauthorized")
            proj = rf.workspace("beachpoolsafety").project("swimming-drowning-detection")
            proj.version(8).download("yolov8", location=str(dst_dir))
        except Exception as e:
            print(f"      ❌ Download error: {e}")
            return

    # Class map: read from data.yaml
    data_yaml = dst_dir / "data.yaml"
    class_map = {0: 0, 1: 1}
    if data_yaml.exists():
        info = yaml.safe_load(data_yaml.read_text())
        names = info.get("names", [])
        for i, n in enumerate(names):
            if "drown" in n.lower():
                class_map[i] = 0
            else:
                class_map[i] = 1

    for split, folder in [("train", "train"), ("val", "valid")]:
        img_dir = dst_dir / folder / "images"
        lbl_dir = dst_dir / folder / "labels"
        if img_dir.exists():
            n = _merge_yolo_folder(img_dir, lbl_dir, class_map, prefix="rf2")
            print(f"        {split}: {n} images merged")


# ── 3. Roboflow: drowningdetection-2zzxz / tracking v2 ───────────────────────
def prep_rf_tracking():
    print("\n[3/4] Roboflow: drowningdetection-2zzxz/drowningdetectiontracking v2")
    dst_dir = DATASETS / "drowning_tracking_v2"
    if not dst_dir.exists():
        try:
            from roboflow import Roboflow
            rf = Roboflow(api_key="085E53miILvCveinKqTH")
            proj = rf.workspace("drowningdetection-2zzxz").project("drowningdetectiontracking")
            proj.version(2).download("yolov8", location=str(dst_dir))
        except Exception as e:
            print(f"      ❌ Download error: {e}")
            return

    for split, folder in [("train", "train"), ("val", "valid")]:
        img_dir = dst_dir / folder / "images"
        lbl_dir = dst_dir / folder / "labels"
        if img_dir.exists():
            n = _merge_yolo_folder(img_dir, lbl_dir, {0: 0}, prefix="rf3")
            print(f"        {split}: {n} images merged")


# ── 4. Roboflow: pool-safety / pool-drowning-detection v1 ─────────────────────
def prep_rf_pool():
    print("\n[4/4] Roboflow: pool-safety/pool-drowning-detection v1")
    dst_dir = DATASETS / "pool_safety_v1"
    if not dst_dir.exists():
        try:
            from roboflow import Roboflow
            rf = Roboflow(api_key="085E53miILvCveinKqTH")
            proj = rf.workspace("pool-safety").project("pool-drowning-detection")
            proj.version(1).download("yolov8", location=str(dst_dir))
        except Exception as e:
            print(f"      ❌ Download error: {e}")
            return

    for split, folder in [("train", "train"), ("val", "valid")]:
        img_dir = dst_dir / folder / "images"
        lbl_dir = dst_dir / folder / "labels"
        if img_dir.exists():
            n = _merge_yolo_folder(img_dir, lbl_dir, {0: 0}, prefix="rf4")
            print(f"        {split}: {n} images merged")


# ── Also scan existing local videos/test folder for frames ────────────────────
def prep_local_frames():
    """
    If the user has manually extracted frames from local videos and placed them
    in datasets/local/images/ with labels in datasets/local/labels/, merge them too.
    """
    local = DATASETS / "local"
    img_dir = local / "images"
    lbl_dir = local / "labels"
    if img_dir.exists():
        n = _merge_yolo_folder(img_dir, lbl_dir, {0: 0, 1: 1}, prefix="loc")
        print(f"\n[local] {n} local annotated frames merged")


# ── Write data.yaml ────────────────────────────────────────────────────────────
def write_data_yaml():
    n_train = len(list(TRAIN_IMG.glob("*")))
    n_val   = len(list(VAL_IMG.glob("*")))

    data = {
        "path":  str(MERGED),
        "train": "images/train",
        "val":   "images/val",
        "nc":    2,
        "names": ["person_drowning", "person_swimming"],
    }
    yaml_path = MERGED / "data.yaml"
    yaml_path.write_text(yaml.dump(data, sort_keys=False))
    print(f"\n✅ data.yaml written → {yaml_path}")
    print(f"   train: {n_train} images")
    print(f"   val:   {n_val} images")
    return yaml_path


def main():
    random.seed(SEED)
    print("=" * 60)
    print("  Drowning Detection — Dataset Preparation")
    print(f"  Output: {MERGED}")
    print("=" * 60)

    prep_kaggle()
    prep_rf_swimming()
    prep_rf_tracking()
    prep_rf_pool()
    prep_local_frames()

    yaml_path = write_data_yaml()

    print("\n" + "=" * 60)
    print("  Dataset preparation complete!")
    print(f"  Next step: python train_yolo.py")
    print("=" * 60)
    return yaml_path


if __name__ == "__main__":
    main()

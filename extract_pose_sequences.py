"""
extract_pose_sequences.py
--------------------------
Extracts 30-frame pose keypoint sequences from labeled video files
for LSTM training.

How it assigns labels:
  - Videos in videos/drowning*.mp4      → class 0 (drowning)
  - Videos in videos/notdrowning*.mp4  → class 1 (swimming / safe)
  - Videos in videos/test/             → skipped (unlabeled)

Output:
    datasets/sequences/
        X.npy   shape [N, 30, 6]   float32
        y.npy   shape [N]          int64
        classes.txt

Features per frame (6 total):
    [body_angle_norm, face_down, arm_spread, head_ratio, stillness, bbox_aspect]

Run:
    python extract_pose_sequences.py
"""

import os
import time
import numpy as np
import cv2
from pathlib import Path
from collections import deque

ROOT      = Path(__file__).parent
VIDEO_DIR = ROOT / "videos"
OUT_DIR   = ROOT / "datasets" / "sequences"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW    = 30     # frames per sequence
STRIDE    = 10     # step between windows (overlap = 20 frames)
CLASSES   = ["drowning", "swimming"]


def _bbox_centroid(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _stillness_delta(prev_bbox, curr_bbox):
    """Normalised centroid displacement between two bboxes."""
    if prev_bbox is None:
        return 0.0
    h = max(1, curr_bbox[3] - curr_bbox[1])
    cx0, cy0 = _bbox_centroid(prev_bbox)
    cx1, cy1 = _bbox_centroid(curr_bbox)
    return min(1.0, ((cx1 - cx0) ** 2 + (cy1 - cy0) ** 2) ** 0.5 / h)


def _bbox_aspect(bbox):
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    return min(1.0, w / h)           # wide person = horizontal = swimming


def extract_from_video(video_path: Path, label: int,
                       detector, pose_analyzer) -> list[np.ndarray]:
    """
    Runs detection + pose on each frame of a video.
    Returns list of 30-frame sequence arrays, each shape [30, 6].
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ⚠️  Cannot open {video_path.name}")
        return []

    frame_features = []    # list of feature vectors per frame
    prev_bbox      = None
    frame_idx      = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # Subsample for speed: process every 2nd frame on CPU
        if frame_idx % 2 != 0:
            continue

        detections = detector.detect(frame)
        if not detections:
            prev_bbox = None
            continue

        # Use the largest detection (main person)
        det = max(detections, key=lambda d: (d["bbox"][2] - d["bbox"][0]) *
                                             (d["bbox"][3] - d["bbox"][1]))
        bbox = det["bbox"]
        pose = pose_analyzer.analyze(frame, bbox)

        angle      = (pose.get("body_angle") or 45.0) / 90.0       # norm 0-1
        face_down  = float(pose.get("face_down", False))
        arm_spread = pose.get("arm_spread", 0.5)
        head_ratio = pose.get("head_ratio", 0.5)
        stillness  = 1.0 - _stillness_delta(prev_bbox, bbox)        # 1=still
        aspect     = _bbox_aspect(bbox)

        feat = np.array([angle, face_down, arm_spread, head_ratio,
                         stillness, aspect], dtype=np.float32)
        frame_features.append(feat)
        prev_bbox = bbox

    cap.release()

    if len(frame_features) < WINDOW:
        print(f"  ⚠️  Only {len(frame_features)} frames in {video_path.name} — skipped")
        return []

    # Slide the window
    sequences = []
    for start in range(0, len(frame_features) - WINDOW + 1, STRIDE):
        seq = np.stack(frame_features[start: start + WINDOW])  # [30, 6]
        sequences.append(seq)

    return sequences


def main():
    print("=" * 60)
    print("  Pose Sequence Extractor")
    print(f"  Window={WINDOW} frames  Stride={STRIDE}")
    print("=" * 60)

    # Load detector and pose analyzer
    print("\n[Init] Loading detector and pose analyzer …")
    from modules.detector import PersonDetector
    from modules.pose_analyzer import PoseAnalyzer

    detector = PersonDetector(confidence=0.35)
    pose     = PoseAnalyzer()

    all_X: list[np.ndarray] = []
    all_y: list[int]        = []

    # Discover labeled videos
    video_map = {}
    for v in sorted(VIDEO_DIR.glob("*.mp4")):
        name = v.stem.lower()
        if "notdrowning" in name or "not_drowning" in name or "swimming" in name:
            video_map[v] = 1   # swimming / safe
        elif "drowning" in name:
            video_map[v] = 0   # drowning
        # else skip (both2, test, etc.)

    if not video_map:
        print("❌ No labeled videos found in videos/ folder.")
        print("   Need:  videos/drowning*.mp4  and  videos/notdrowning*.mp4")
        return

    print(f"\nFound {len(video_map)} labeled videos:")
    for v, cls in video_map.items():
        print(f"  [{CLASSES[cls]:8s}]  {v.name}")

    for video_path, label in video_map.items():
        print(f"\n→ {video_path.name}  (class={CLASSES[label]})")
        seqs = extract_from_video(video_path, label, detector, pose)
        all_X.extend(seqs)
        all_y.extend([label] * len(seqs))
        print(f"  Extracted {len(seqs)} sequences")

    pose.close()

    if not all_X:
        print("\n❌ No sequences extracted. Check video files.")
        return

    X = np.stack(all_X).astype(np.float32)   # [N, 30, 6]
    y = np.array(all_y, dtype=np.int64)       # [N]

    np.save(OUT_DIR / "X.npy", X)
    np.save(OUT_DIR / "y.npy", y)
    (OUT_DIR / "classes.txt").write_text("\n".join(CLASSES))

    print("\n" + "=" * 60)
    print(f"  Saved {len(X)} sequences → datasets/sequences/")
    for i, cls in enumerate(CLASSES):
        count = (y == i).sum()
        print(f"    {cls}: {count} sequences")
    print("\nNext step:")
    print("  python train_lstm.py")
    print("=" * 60)


if __name__ == "__main__":
    main()

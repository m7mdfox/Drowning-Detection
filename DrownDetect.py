"""
DrownDetect.py — Drowning Detection System v2
=============================================
Multi-camera, pose-aware, temporally-grounded drowning detection.

Architecture:
  YOLOv8 (CUDA) → MediaPipe Pose → ByteTrack → Tiered Scorer → Alert Manager

Usage:
  # Single overhead camera (file):
  python DrownDetect.py --overhead videos/drowning.mp4

  # Single overhead camera (webcam index 0):
  python DrownDetect.py --overhead 0

  # Dual cameras (overhead + underwater):
  python DrownDetect.py --overhead 0 --underwater 1

  # Override model or confidence:
  python DrownDetect.py --overhead videos/test.mp4 --model yolov8n.pt --conf 0.4

Alert Tiers (research-backed thresholds):
  CRITICAL  — Sinking confirmed (0s) / Submerged motionless ≥10s
  HIGH_FD   — Face-down motionless ≥20s
  HIGH_IDR  — IDR posture ≥15s (vertical + arms-down + still)
  MEDIUM    — Unusual stillness ≥25s
  WATCH     — Score accumulating, monitoring only
"""

import argparse
import threading
import time
import cv2
import numpy as np

from modules.detector       import PersonDetector
from modules.pose_analyzer  import PoseAnalyzer
from modules.tracker        import PersonTracker
from modules.drowning_scorer import DrowningScorer, AlertTier
from modules.alert_manager  import AlertManager

# ── Color palette ─────────────────────────────────────────────────────────────
TIER_COLORS = {
    AlertTier.NONE:     (180, 180, 180),   # grey
    AlertTier.WATCH:    (200, 200, 0),     # yellow
    AlertTier.MEDIUM:   (0, 165, 255),     # orange
    AlertTier.HIGH_IDR: (0, 80, 255),      # red-orange
    AlertTier.HIGH_FD:  (0, 50, 220),      # red
    AlertTier.CRITICAL: (0, 0, 255),       # bright red
}

FONT        = cv2.FONT_HERSHEY_SIMPLEX
FPS_TARGET  = 30


# ── Overlay helpers ────────────────────────────────────────────────────────────
def draw_person_overlay(frame, person, pose_result, score_result):
    """Draw bounding box, ID, skeleton, and score on the frame."""
    bbox    = person["bbox"]
    tid     = person["tracker_id"]
    tier    = score_result["tier"]
    prob    = score_result["probability"]
    color   = TIER_COLORS.get(tier, (200, 200, 200))

    x1, y1, x2, y2 = bbox
    thickness = 3 if tier >= AlertTier.HIGH_IDR else 2

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Tier label above box
    tier_name = tier.name.replace("_", " ")
    label = f"ID:{tid}  {tier_name}  {prob:.0%}"
    label_bg_y = max(y1 - 30, 10)
    (lw, lh), _ = cv2.getTextSize(label, FONT, 0.5, 1)
    cv2.rectangle(frame,
                  (x1, label_bg_y - lh - 4), (x1 + lw + 4, label_bg_y + 2),
                  color, -1)
    cv2.putText(frame, label, (x1 + 2, label_bg_y - 2),
                FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # ALERT flash banner for high-severity tiers
    if tier >= AlertTier.HIGH_IDR:
        flash = int(time.time() * 2) % 2 == 0
        if flash:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 5)
            cv2.putText(frame, "!!! DROWNING ALERT !!!",
                        (x1, y1 + 30), FONT, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    # Skeleton from pose
    if pose_result and pose_result.get("valid") and pose_result.get("landmarks"):
        from modules.pose_analyzer import _SKELETON_CONNECTIONS
        landmarks = pose_result["landmarks"]
        for (a, b) in _SKELETON_CONNECTIONS:
            if a < len(landmarks) and b < len(landmarks):
                pa = (int(landmarks[a][0]), int(landmarks[a][1]))
                pb = (int(landmarks[b][0]), int(landmarks[b][1]))
                cv2.line(frame, pa, pb, (0, 255, 255), 2)
        for lm in landmarks:
            cv2.circle(frame, (int(lm[0]), int(lm[1])), 3, (255, 255, 0), -1)

    # Small pose stats bottom-right of box
    if pose_result and pose_result.get("valid"):
        angle = pose_result.get("body_angle")
        fd    = pose_result.get("face_down", False)
        if angle is not None:
            stats = f"angle:{angle:.0f}°  {'FACE-DN' if fd else ''}"
            cv2.putText(frame, stats, (x1, y2 + 15),
                        FONT, 0.4, color, 1, cv2.LINE_AA)

    return frame


def draw_camera_banner(frame, label: str, fps: float, person_count: int):
    """Draw a top info banner on the frame."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 36), (30, 30, 30), -1)
    ts = time.strftime("%H:%M:%S")
    banner = f"[{label}]  {ts}  |  FPS: {fps:.1f}  |  Persons: {person_count}"
    cv2.putText(frame, banner, (8, 24), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


# ── Per-camera processing ──────────────────────────────────────────────────────
class CameraStream:
    """
    Handles one camera stream end-to-end:
    detection → pose → tracking → scoring → alert.
    """

    def __init__(self, source, label: str,
                 detector: PersonDetector,
                 pose: PoseAnalyzer,
                 scorer: DrowningScorer,
                 alert: AlertManager,
                 is_underwater: bool = False,
                 fps: float = FPS_TARGET):
        self.label         = label
        self.is_underwater = is_underwater
        self.fps           = fps
        self.detector      = detector
        self.pose          = pose
        self.tracker       = PersonTracker(frame_rate=int(fps))
        self.scorer        = scorer
        self.alert         = alert

        # Open the capture
        if str(source).isdigit():
            self.cap = cv2.VideoCapture(int(source))
        else:
            self.cap = cv2.VideoCapture(str(source))

        if not self.cap.isOpened():
            raise RuntimeError(f"[{label}] Cannot open source: {source}")

        real_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if real_fps and real_fps > 0:
            self.fps = real_fps

        # Cross-camera state (shared with other streams via DrowningScorer)
        self.active_ids: set[int] = set()
        self.person_last_seen_underwater: dict[int, int] = {}
        self._frame_no = 0
        self._running = False
        self._thread = None
        self._display_frame: np.ndarray | None = None
        self._lock = threading.Lock()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        self.cap.release()

    def get_display_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._display_frame.copy() if self._display_frame is not None else None

    def _loop(self):
        fps_timer = time.time()
        fps_count = 0
        disp_fps  = 0.0

        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                # Loop video files
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                if not ok:
                    break

            self._frame_no += 1
            self.alert.push_frame(frame)

            # ── Detect ──────────────────────────────────────────────────────
            detections = self.detector.detect(frame)

            # ── Track ───────────────────────────────────────────────────────
            tracked = self.tracker.update(detections, frame)
            self.active_ids = {p["tracker_id"] for p in tracked}

            # Update underwater last-seen registry (wall-clock time)
            if self.is_underwater:
                for p in tracked:
                    self.person_last_seen_underwater[p["tracker_id"]] = time.time()

            # ── Pose + Score + Alert per person ─────────────────────────────
            for person in tracked:
                tid  = person["tracker_id"]
                bbox = person["bbox"]

                # Pose
                pose_result = self.pose.analyze(frame, bbox)

                # Build feature dict for history
                features = {
                    "bbox":       bbox,
                    "frame_no":   self._frame_no,
                    "timestamp":  time.time(),
                    "pose_valid": pose_result is not None and pose_result.get("valid", False),
                    "body_angle": pose_result.get("body_angle") if pose_result else None,
                    "face_down":  pose_result.get("face_down", False) if pose_result else False,
                    "arm_spread": pose_result.get("arm_spread", 1.0) if pose_result else 1.0,
                    "head_ratio": pose_result.get("head_ratio", 0.5) if pose_result else 0.5,
                }
                self.tracker.push_features(tid, features)

                # Score
                history = self.tracker.get_history(tid)
                score_result = self.scorer.score(
                    overhead_history=history,
                    fps=self.fps,
                )

                # Real-time debug output every 30 frames
                if self._frame_no % 30 == 0 and history:
                    span = history[-1].get("timestamp", 0) - history[0].get("timestamp", 0)
                    pose_ok = features["pose_valid"]
                    angle   = f"{features['body_angle']:.1f}°" if features["body_angle"] is not None else "N/A"
                    print(
                        f"[{self.label}] Person#{tid}  "
                        f"span={span:.1f}s  "
                        f"tier={score_result['tier'].name}  "
                        f"prob={score_result['probability']:.0%}  "
                        f"pose={'OK' if pose_ok else 'NO'}  "
                        f"angle={angle}  "
                        f"fd={features['face_down']}  "
                        f"| {score_result['reason']}"
                    )

                # Trigger alert if above WATCH threshold
                if score_result["tier"] >= AlertTier.HIGH_IDR:
                    self.alert.trigger(
                        person_id=tid,
                        tier=score_result["tier"],
                        reason=score_result["reason"],
                        camera_label=self.label,
                    )

                # Draw
                draw_person_overlay(frame, person, pose_result, score_result)

            # ── FPS calculation ──────────────────────────────────────────────
            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                disp_fps = fps_count / elapsed
                fps_count = 0
                fps_timer = time.time()

            draw_camera_banner(frame, self.label, disp_fps, len(tracked))

            with self._lock:
                self._display_frame = frame

            self.tracker.cleanup_lost_tracks()


# ── Dual-camera submersion fusion ──────────────────────────────────────────────
def run_submersion_fusion(overhead_stream: CameraStream,
                           underwater_stream: CameraStream,
                           scorer: DrowningScorer,
                           alert_mgr: AlertManager,
                           frame_no: int,
                           fps: float):
    """
    Cross-camera analysis: person visible overhead but gone from underwater = sinking.
    Called from the main loop every frame.
    """
    if underwater_stream is None:
        return

    fusion = scorer.score_submersion_fusion(
        overhead_ids=overhead_stream.active_ids,
        underwater_ids=underwater_stream.active_ids,
        person_last_seen_time=underwater_stream.person_last_seen_underwater,
        current_time=time.time(),
    )

    for pid, info in fusion.items():
        if info["absent"]:
            result = scorer.score(
                overhead_history=overhead_stream.tracker.get_history(pid),
                underwater_absent=True,
                person_submerged_seconds=info["submerged_seconds"],
                fps=fps,
            )
            if result["tier"] >= AlertTier.HIGH_IDR:
                alert_mgr.trigger(
                    person_id=pid,
                    tier=result["tier"],
                    reason=result["reason"],
                    camera_label="FUSION (overhead+underwater)",
                )


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Drowning Detection System v2 — Multi-camera with pose analysis"
    )
    parser.add_argument("--overhead",    required=False, default=None,
                        help="Overhead camera: file path or webcam index (e.g. 0)")
    parser.add_argument("--underwater",  required=False, default=None,
                        help="Underwater camera: file path or webcam index")
    parser.add_argument("--model",       default="yolov8s.pt",
                        help="YOLOv8 model weights (default: yolov8s.pt)")
    parser.add_argument("--conf",        type=float, default=0.4,
                        help="Detection confidence threshold (default: 0.4)")
    parser.add_argument("--fps",         type=float, default=30.0,
                        help="Expected FPS (default: 30)")
    # Legacy --source support
    parser.add_argument("--source",      required=False, default=None,
                        help="(Legacy) Video source — treated as --overhead")
    args = parser.parse_args()

    overhead_src   = args.overhead or args.source
    underwater_src = args.underwater

    if overhead_src is None and underwater_src is None:
        parser.error("Provide at least --overhead or --source")

    print("=" * 60)
    print("  Drowning Detection System v2")
    print("  Overhead  :", overhead_src or "—")
    print("  Underwater:", underwater_src or "—")
    print("  Model     :", args.model)
    print("  Confidence:", args.conf)
    print("=" * 60)

    # ── Shared components (shared across cameras) ────────────────────────────
    print("[Init] Loading YOLOv8 person detector …")
    detector = PersonDetector(model_path=args.model, confidence=args.conf)

    print("[Init] Loading MediaPipe Pose …")
    pose_analyzer = PoseAnalyzer()

    scorer    = DrowningScorer()
    alert_mgr = AlertManager(fps=args.fps)

    # ── Camera streams ───────────────────────────────────────────────────────
    streams: list[CameraStream] = []
    overhead_stream   = None
    underwater_stream = None

    if overhead_src is not None:
        overhead_stream = CameraStream(
            source=overhead_src, label="OVERHEAD",
            detector=detector, pose=pose_analyzer,
            scorer=scorer, alert=alert_mgr,
            is_underwater=False, fps=args.fps,
        )
        streams.append(overhead_stream)

    if underwater_src is not None:
        underwater_stream = CameraStream(
            source=underwater_src, label="UNDERWATER",
            detector=detector, pose=pose_analyzer,
            scorer=scorer, alert=alert_mgr,
            is_underwater=True, fps=args.fps,
        )
        streams.append(underwater_stream)

    # Start all streams in background threads
    for s in streams:
        s.start()

    print("[Running] Press 'Q' to quit\n")

    frame_no = 0
    try:
        while True:
            frame_no += 1

            # ── Collect display frames ───────────────────────────────────────
            panels = []
            for s in streams:
                f = s.get_display_frame()
                if f is not None:
                    panels.append(f)

            if panels:
                if len(panels) == 1:
                    display = panels[0]
                else:
                    # Side-by-side dual camera view
                    h = max(p.shape[0] for p in panels)
                    resized = []
                    for p in panels:
                        if p.shape[0] != h:
                            scale = h / p.shape[0]
                            p = cv2.resize(p, (int(p.shape[1] * scale), h))
                        resized.append(p)
                    display = np.hstack(resized)

                # Resize if too large for screen
                dh, dw = display.shape[:2]
                max_w, max_h = 1920, 1080
                if dw > max_w or dh > max_h:
                    scale = min(max_w / dw, max_h / dh)
                    display = cv2.resize(display,
                                         (int(dw * scale), int(dh * scale)))

                cv2.imshow("Drowning Detection System v2", display)

            # ── Cross-camera fusion ──────────────────────────────────────────
            if overhead_stream and underwater_stream:
                run_submersion_fusion(
                    overhead_stream, underwater_stream,
                    scorer, alert_mgr, frame_no, args.fps,
                )

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

    finally:
        for s in streams:
            s.stop()
        pose_analyzer.close()
        cv2.destroyAllWindows()
        print("[Shutdown] All streams closed.")


if __name__ == "__main__":
    main()

"""
modules/pose_analyzer.py
------------------------
MediaPipe Pose wrapper — compatible with mediapipe 0.10+ (Tasks API).
Downloads the PoseLandmarker model automatically on first run.

Takes a full frame + bounding box → returns keypoints + derived features.
"""

import os
import urllib.request
import numpy as np
import cv2

# ── Model download ─────────────────────────────────────────────────────────────
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/"
    "pose_landmarker_lite.task"
)
_MODEL_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_MODEL_PATH = os.path.join(_MODEL_DIR, "pose_landmarker_lite.task")


def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        os.makedirs(_MODEL_DIR, exist_ok=True)
        print("[PoseAnalyzer] Downloading pose landmarker model (~2 MB) …")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print(f"[PoseAnalyzer] Model saved to {_MODEL_PATH}")


# ── Landmark index constants ───────────────────────────────────────────────────
class LM:
    NOSE           = 0
    LEFT_SHOULDER  = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW     = 13
    RIGHT_ELBOW    = 14
    LEFT_WRIST     = 15
    RIGHT_WRIST    = 16
    LEFT_HIP       = 23
    RIGHT_HIP      = 24
    LEFT_KNEE      = 25
    RIGHT_KNEE     = 26
    LEFT_ANKLE     = 27
    RIGHT_ANKLE    = 28


_SKELETON_CONNECTIONS = [
    (LM.LEFT_SHOULDER,  LM.RIGHT_SHOULDER),
    (LM.LEFT_SHOULDER,  LM.LEFT_ELBOW),
    (LM.LEFT_ELBOW,     LM.LEFT_WRIST),
    (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW),
    (LM.RIGHT_ELBOW,    LM.RIGHT_WRIST),
    (LM.LEFT_SHOULDER,  LM.LEFT_HIP),
    (LM.RIGHT_SHOULDER, LM.RIGHT_HIP),
    (LM.LEFT_HIP,       LM.RIGHT_HIP),
    (LM.LEFT_HIP,       LM.LEFT_KNEE),
    (LM.LEFT_KNEE,      LM.LEFT_ANKLE),
    (LM.RIGHT_HIP,      LM.RIGHT_KNEE),
    (LM.RIGHT_KNEE,     LM.RIGHT_ANKLE),
    (LM.NOSE,           LM.LEFT_SHOULDER),
    (LM.NOSE,           LM.RIGHT_SHOULDER),
]


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


class PoseAnalyzer:
    """
    Wraps the MediaPipe 0.10+ Tasks PoseLandmarker.
    Analyzes pose for a single person crop within a full frame.
    """

    def __init__(self):
        _ensure_model()
        import mediapipe as mp
        BaseOptions      = mp.tasks.BaseOptions
        PoseLandmarker   = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        opts = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=VisionRunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = PoseLandmarker.create_from_options(opts)
        self._mp = mp

    def analyze(self, frame: np.ndarray, bbox: list[int]) -> dict:
        """
        Analyze pose of a single person given their bounding box.

        Args:
            frame: Full BGR frame
            bbox:  [x1, y1, x2, y2]

        Returns:
            {
              valid:       bool
              landmarks:   list of (px_x, px_y, z, visibility) in frame coords
              body_angle:  float degrees (0=horizontal, 90=vertical)
              face_down:   bool
              arm_spread:  float (normalized wrist distance)
              head_ratio:  float (0=top of bbox, 1=bottom)
            }
        """
        x1, y1, x2, y2 = bbox
        h_f, w_f = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_f, x2), min(h_f, y2)

        if x2 <= x1 or y2 <= y1:
            return {"valid": False, "landmarks": [], "body_angle": None,
                    "face_down": False, "arm_spread": 0.0, "head_ratio": 0.5}

        crop_bgr = frame[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            return {"valid": False, "landmarks": [], "body_angle": None,
                    "face_down": False, "arm_spread": 0.0, "head_ratio": 0.5}

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=crop_rgb,
        )

        result = self._landmarker.detect(mp_image)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return {"valid": False, "landmarks": [], "body_angle": None,
                    "face_down": False, "arm_spread": 0.0, "head_ratio": 0.5}

        raw_lms = result.pose_landmarks[0]
        ch, cw  = crop_bgr.shape[:2]

        # Convert normalised crop coords → pixel coords in full frame
        def px(idx):
            lm = raw_lms[idx]
            return (lm.x * cw + x1, lm.y * ch + y1, lm.z,
                    lm.visibility if hasattr(lm, "visibility") else 1.0)

        landmarks = [px(i) for i in range(len(raw_lms))]

        nose   = px(LM.NOSE)
        l_sh   = px(LM.LEFT_SHOULDER)
        r_sh   = px(LM.RIGHT_SHOULDER)
        l_hip  = px(LM.LEFT_HIP)
        r_hip  = px(LM.RIGHT_HIP)
        l_wr   = px(LM.LEFT_WRIST)
        r_wr   = px(LM.RIGHT_WRIST)
        l_ank  = px(LM.LEFT_ANKLE)
        r_ank  = px(LM.RIGHT_ANKLE)

        sh_mid  = _mid(l_sh, r_sh)
        ank_mid = _mid(l_ank, r_ank)

        # Body angle: shoulder→ankle vector vs horizontal (0=lying, 90=standing)
        dy = ank_mid[1] - sh_mid[1]
        dx = ank_mid[0] - sh_mid[0] + 1e-6
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        body_angle = min(angle, 180 - angle)   # fold into 0–90°

        # Face-down: nose below shoulder midpoint (y increases downward)
        face_down = nose[1] > sh_mid[1]

        # Arm spread: normalised by bbox width
        bbox_w    = (x2 - x1) + 1e-6
        arm_spread = abs(l_wr[0] - r_wr[0]) / bbox_w

        # Head ratio: how far down in the bbox the nose is
        bbox_h    = (y2 - y1) + 1e-6
        head_ratio = (nose[1] - y1) / bbox_h

        return {
            "valid":      True,
            "landmarks":  landmarks,
            "body_angle": body_angle,
            "face_down":  face_down,
            "arm_spread": arm_spread,
            "head_ratio": head_ratio,
        }

    def draw_skeleton(self, frame: np.ndarray, bbox: list[int],
                      landmarks: list) -> np.ndarray:
        """Draw skeleton lines on the frame."""
        if not landmarks:
            return frame
        for (a, b) in _SKELETON_CONNECTIONS:
            if a < len(landmarks) and b < len(landmarks):
                pa = (int(landmarks[a][0]), int(landmarks[a][1]))
                pb = (int(landmarks[b][0]), int(landmarks[b][1]))
                cv2.line(frame, pa, pb, (0, 255, 255), 2)
        for lm in landmarks:
            cv2.circle(frame, (int(lm[0]), int(lm[1])), 3, (255, 255, 0), -1)
        return frame

    def close(self):
        self._landmarker.close()

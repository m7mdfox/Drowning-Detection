"""
modules/tracker.py
------------------
Person tracker using supervision's ByteTrack.
Assigns a persistent integer tracker_id to each person across frames.
Maintains a per-person history buffer (deque) for temporal analysis.
"""

import numpy as np
import supervision as sv
from collections import defaultdict, deque

# Maximum frames to keep in history per tracked person
HISTORY_LEN = 90  # ~3 seconds at 30 FPS


class PersonTracker:
    """
    Wraps ByteTrack for multi-person tracking.
    Maintains a rolling feature history per person ID.
    """

    def __init__(self, history_len: int = HISTORY_LEN,
                 frame_rate: int = 30, lost_track_buffer: int = 90):
        self.tracker = sv.ByteTrack(
            frame_rate=frame_rate,
            lost_track_buffer=lost_track_buffer,
        )
        self.history_len = history_len
        # person_id -> deque of feature dicts
        self.histories: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=history_len)
        )
        self._active_ids: set[int] = set()

    def update(self, detections: list[dict], frame: np.ndarray
               ) -> list[dict]:
        """
        Update tracker with new detections.

        Args:
            detections: list of {'bbox': [x1,y1,x2,y2], 'conf': float}
            frame: current frame (used for frame shape)

        Returns:
            list of {'tracker_id': int, 'bbox': [x1,y1,x2,y2], 'conf': float}
        """
        if not detections:
            self.tracker.update_with_detections(
                sv.Detections.empty()
            )
            return []

        xyxy = np.array([d["bbox"] for d in detections], dtype=float)
        confidences = np.array([d["conf"] for d in detections], dtype=float)
        class_ids = np.zeros(len(detections), dtype=int)

        sv_dets = sv.Detections(
            xyxy=xyxy,
            confidence=confidences,
            class_id=class_ids,
        )

        tracked = self.tracker.update_with_detections(sv_dets)

        results = []
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            x1, y1, x2, y2 = map(int, tracked.xyxy[i])
            conf = float(tracked.confidence[i]) if tracked.confidence is not None else 1.0
            results.append({
                "tracker_id": tid,
                "bbox": [x1, y1, x2, y2],
                "conf": conf,
            })

        self._active_ids = {r["tracker_id"] for r in results}
        return results

    def push_features(self, tracker_id: int, features: dict):
        """
        Store a frame's worth of features for a given tracked person.
        Features dict should contain pose analysis results + timestamp.
        """
        self.histories[tracker_id].append(features)

    def get_history(self, tracker_id: int) -> list[dict]:
        """Return the feature history list for a person (oldest first)."""
        return list(self.histories[tracker_id])

    def cleanup_lost_tracks(self, max_missing_frames: int = 150):
        """Remove histories for IDs that haven't been seen recently."""
        missing = set(self.histories.keys()) - self._active_ids
        # Keep histories for a while (for incident clip context)
        if len(missing) > 50:
            for tid in list(missing)[:len(missing) - 50]:
                del self.histories[tid]

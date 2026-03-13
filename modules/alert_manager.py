"""
modules/alert_manager.py
------------------------
Manages drowning alerts:
  - Plays alarm sound in a non-blocking background thread
  - Enforces per-person 60-second cooldown (no repeated alarms)
  - Saves a 15-second incident video clip to incidents/ folder
  - Provides on-screen warning overlay data
"""

import os
import time
import threading
import cv2
import numpy as np
from collections import deque, defaultdict
from .drowning_scorer import AlertTier


# How long to block re-alerting for the same person (seconds)
ALERT_COOLDOWN_SECONDS = 60.0

# How many seconds of frames to buffer for clip saving (pre + post trigger)
CLIP_PRE_TRIGGER_SECONDS  = 5.0   # 5 seconds before alert
CLIP_POST_TRIGGER_SECONDS = 10.0  # 10 seconds after alert

ALARM_SOUND_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "sound", "alarm.mp3"
)

INCIDENTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "incidents"
)


def _play_sound_thread(sound_path: str):
    """Play alarm sound in a separate thread (non-blocking)."""
    try:
        from playsound import playsound
        playsound(sound_path)
    except Exception as e:
        # Fallback: try OS-level beep
        print(f"\n🚨 ALARM! (sound error: {e})")
        try:
            import winsound
            for _ in range(5):
                winsound.Beep(2000, 400)
                time.sleep(0.1)
        except Exception:
            pass


class AlertManager:
    """
    Central alert manager for the drowning detection system.
    Thread-safe, handles multiple persons simultaneously.
    """

    def __init__(self, fps: float = 30.0,
                 pre_trigger_seconds: float = CLIP_PRE_TRIGGER_SECONDS,
                 post_trigger_seconds: float = CLIP_POST_TRIGGER_SECONDS):
        os.makedirs(INCIDENTS_DIR, exist_ok=True)

        self.fps = fps
        self.pre_buf_len  = int(pre_trigger_seconds * fps)
        self.post_buf_len = int(post_trigger_seconds * fps)

        # person_id -> timestamp of last alert
        self._last_alert_time: dict[int, float] = {}

        # Rolling frame buffer for clip saving: deque of (timestamp, frame)
        self._frame_buffer: deque = deque(maxlen=int(
            (pre_trigger_seconds + post_trigger_seconds + 5) * fps
        ))

        # Active alerts: person_id -> {'tier', 'reason', 'start_time', 'post_frames_remaining'}
        self._active_alerts: dict[int, dict] = {}

        self._lock = threading.Lock()

    def push_frame(self, frame: np.ndarray):
        """
        Called every frame. Buffers the frame for potential clip saving.
        Also decrements post-trigger frame counters and finalises clips.
        """
        ts = time.time()
        self._frame_buffer.append((ts, frame.copy()))

        # Decrement post-trigger counters
        with self._lock:
            done_ids = []
            for pid, info in self._active_alerts.items():
                info["post_frames_remaining"] -= 1
                if info["post_frames_remaining"] <= 0:
                    done_ids.append(pid)

            for pid in done_ids:
                self._save_clip(pid, self._active_alerts.pop(pid))

    def trigger(self, person_id: int, tier: AlertTier, reason: str,
                camera_label: str = "overhead") -> bool:
        """
        Attempt to fire an alert for a person.

        Returns True if alert was fired (not in cooldown), False otherwise.
        """
        now = time.time()

        with self._lock:
            last = self._last_alert_time.get(person_id, 0)
            if now - last < ALERT_COOLDOWN_SECONDS:
                return False   # Still in cooldown

            self._last_alert_time[person_id] = now

            # Register active alert for post-trigger clip capture
            if person_id not in self._active_alerts:
                self._active_alerts[person_id] = {
                    "tier": tier,
                    "reason": reason,
                    "camera": camera_label,
                    "start_time": now,
                    "post_frames_remaining": self.post_buf_len,
                    "trigger_frame_idx": len(self._frame_buffer) - 1,
                }

        # Fire alarm (non-blocking)
        t = threading.Thread(
            target=_play_sound_thread,
            args=(ALARM_SOUND_PATH,),
            daemon=True,
        )
        t.start()

        tier_label = tier.name.replace("_", " ")
        print(
            f"\n{'=' * 60}\n"
            f"🚨 DROWNING ALERT — Person #{person_id} [{camera_label}]\n"
            f"   Tier     : {tier_label} (level {int(tier)})\n"
            f"   Reason   : {reason}\n"
            f"   Time     : {time.strftime('%H:%M:%S')}\n"
            f"{'=' * 60}\n"
        )
        return True

    def _save_clip(self, person_id: int, alert_info: dict):
        """Save a video clip from the frame buffer around the alert time."""
        frames = list(self._frame_buffer)
        if not frames:
            return

        # Use all buffered frames (pre + post trigger)
        clip_frames = [f for _, f in frames]

        if not clip_frames:
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        fname = os.path.join(
            INCIDENTS_DIR,
            f"incident_person{person_id}_{timestamp}_{alert_info['tier'].name}.avi"
        )

        h, w = clip_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(fname, fourcc, self.fps, (w, h))

        for frm in clip_frames:
            writer.write(frm)
        writer.release()

        print(f"[AlertManager] Incident clip saved: {fname}")

    def get_overlay_info(self, person_id: int) -> dict | None:
        """
        Return overlay data for a currently alerted person.
        Used by the main loop to draw warning overlays on screen.
        """
        with self._lock:
            return self._active_alerts.get(person_id)

    def is_in_cooldown(self, person_id: int) -> bool:
        now = time.time()
        with self._lock:
            last = self._last_alert_time.get(person_id, 0)
            return (now - last) < ALERT_COOLDOWN_SECONDS

    def get_cooldown_remaining(self, person_id: int) -> float:
        now = time.time()
        with self._lock:
            last = self._last_alert_time.get(person_id, 0)
            return max(0.0, ALERT_COOLDOWN_SECONDS - (now - last))

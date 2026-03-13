"""
modules/drowning_scorer.py
--------------------------
Tiered, research-backed drowning risk scorer.
Uses WALL-CLOCK TIMESTAMPS from history (not frame counts) so it works
correctly regardless of actual processing FPS.

Automatically blends with LSTM when models/lstm_drowning.pt is available.

Thresholds based on:
  - Poseidon System:    10s motionless submersion → alert
  - NIH (PubMed):      15s continuous IDR signals → alert
  - Dead man's float:  10-30s face-down is normal → use 20s cutoff
"""

import time
import numpy as _np
from enum import IntEnum
from pathlib import Path as _Path


class AlertTier(IntEnum):
    NONE     = 0
    WATCH    = 1
    MEDIUM   = 2
    HIGH_IDR = 3
    HIGH_FD  = 4
    CRITICAL = 5


# ── Time thresholds (seconds, wall-clock) ────────────────────────────────────
T_SUBMERGED_MOTIONLESS = 10.0
T_FACE_DOWN_MOTIONLESS = 20.0
T_IDR_POSTURE          = 15.0
T_UNUSUAL_STILLNESS    = 25.0

VERTICAL_ANGLE_THRESH  = 55.0
MIN_HISTORY_SECONDS    = 1.0
MIN_COVERAGE           = 0.70


def _samples_in_window(history, window_seconds):
    if not history:
        return []
    now    = history[-1].get("timestamp", time.time())
    cutoff = now - window_seconds
    return [s for s in history if s.get("timestamp", 0) >= cutoff]


def _window_coverage(samples, window_seconds):
    if not samples or window_seconds <= 0:
        return 0.0
    span = samples[-1].get("timestamp", 0) - samples[0].get("timestamp", 0)
    return min(1.0, span / window_seconds)


def _frac_valid(samples):
    if not samples:
        return 0.0
    return sum(1 for s in samples if s.get("pose_valid")) / len(samples)


def _frac_face_down(samples):
    valids = [s for s in samples if s.get("pose_valid")]
    if not valids:
        return 0.0
    return sum(1 for s in valids if s.get("face_down")) / len(valids)


def _frac_vertical(samples):
    valids = [s for s in samples if s.get("pose_valid")]
    if not valids:
        return 0.0
    return sum(
        1 for s in valids if (s.get("body_angle") or 0) >= VERTICAL_ANGLE_THRESH
    ) / len(valids)


def _frac_still(samples):
    if len(samples) < 2:
        return 0.0
    displacements = []
    for i in range(1, len(samples)):
        b0 = samples[i - 1].get("bbox")
        b1 = samples[i].get("bbox")
        if b0 is None or b1 is None:
            continue
        cx0 = (b0[0] + b0[2]) / 2; cy0 = (b0[1] + b0[3]) / 2
        cx1 = (b1[0] + b1[2]) / 2; cy1 = (b1[1] + b1[3]) / 2
        bh  = max(1, b0[3] - b0[1])
        disp = ((cx1 - cx0) ** 2 + (cy1 - cy0) ** 2) ** 0.5 / bh
        displacements.append(disp)
    if not displacements:
        return 0.0
    STILL_THRESH = 0.04
    return sum(1 for d in displacements if d < STILL_THRESH) / len(displacements)


class DrowningScorer:
    """
    Evaluates drowning probability using wall-clock timestamps.
    Blends with LSTM when models/lstm_drowning.pt is available.
    """

    def score(
        self,
        overhead_history,
        underwater_absent=False,
        person_submerged_seconds=0.0,
        fps=30.0,
    ):
        history = overhead_history

        # ── CRITICAL-0: Sinking (immediate) ─────────────────────────────────
        if underwater_absent and person_submerged_seconds < 1.0:
            return {
                "tier": AlertTier.CRITICAL,
                "probability": 1.0,
                "reason": "Sinking: visible overhead but absent from underwater cam (IMMEDIATE)",
            }

        # ── CRITICAL-1: Submerged motionless ≥ 10s ──────────────────────────
        if person_submerged_seconds >= T_SUBMERGED_MOTIONLESS:
            return {
                "tier": AlertTier.CRITICAL,
                "probability": 1.0,
                "reason": f"Submerged motionless {person_submerged_seconds:.1f}s",
            }

        if not history:
            return {"tier": AlertTier.WATCH, "probability": 0.0,
                    "reason": "No history yet"}
        span = history[-1].get("timestamp", 0) - history[0].get("timestamp", 0)
        if span < MIN_HISTORY_SECONDS:
            return {"tier": AlertTier.WATCH, "probability": 0.0,
                    "reason": f"History too short ({span:.1f}s)"}

        # ── HIGH-FD: Face-down motionless ≥ 20s ─────────────────────────────
        fd_samples = _samples_in_window(history, T_FACE_DOWN_MOTIONLESS)
        fd_cover   = _window_coverage(fd_samples, T_FACE_DOWN_MOTIONLESS)
        fd_frac    = _frac_face_down(fd_samples)
        fd_still   = _frac_still(fd_samples)
        fd_valid   = _frac_valid(fd_samples)

        if (fd_cover >= MIN_COVERAGE and fd_frac >= 0.75
                and fd_still >= 0.75 and fd_valid >= 0.4):
            prob = min(1.0, round(fd_frac * fd_still * 1.2, 2))
            return {
                "tier":        AlertTier.HIGH_FD,
                "probability": prob,
                "reason":      (f"Face-down+still ≥{T_FACE_DOWN_MOTIONLESS}s "
                                f"(cover={fd_cover:.0%} fd={fd_frac:.0%} "
                                f"still={fd_still:.0%})"),
            }

        # ── HIGH-IDR: Vertical + arms-down + still ≥ 15s ─────────────────────
        idr_samples = _samples_in_window(history, T_IDR_POSTURE)
        idr_cover   = _window_coverage(idr_samples, T_IDR_POSTURE)
        vert_frac   = _frac_vertical(idr_samples)
        idr_still   = _frac_still(idr_samples)
        idr_valid   = _frac_valid(idr_samples)

        arm_vals  = [s.get("arm_spread", 1.0) for s in idr_samples if s.get("pose_valid")]
        avg_arm   = sum(arm_vals) / len(arm_vals) if arm_vals else 1.0
        arms_down = avg_arm < 0.4

        if (idr_cover >= MIN_COVERAGE and vert_frac >= 0.65
                and idr_still >= 0.55 and arms_down and idr_valid >= 0.4):
            prob = min(1.0, round(vert_frac * idr_still * 1.1, 2))
            return {
                "tier":        AlertTier.HIGH_IDR,
                "probability": prob,
                "reason":      (f"IDR posture ≥{T_IDR_POSTURE}s "
                                f"(vert={vert_frac:.0%} still={idr_still:.0%} "
                                f"arms_down={arms_down})"),
            }

        # ── MEDIUM: Unusual stillness ≥ 25s ──────────────────────────────────
        m_samples = _samples_in_window(history, T_UNUSUAL_STILLNESS)
        m_cover   = _window_coverage(m_samples, T_UNUSUAL_STILLNESS)
        m_still   = _frac_still(m_samples)

        if m_cover >= MIN_COVERAGE and m_still >= 0.85:
            return {
                "tier":        AlertTier.MEDIUM,
                "probability": round(m_still * 0.6, 2),
                "reason":      f"Unusual stillness ≥{T_UNUSUAL_STILLNESS}s (still={m_still:.0%})",
            }

        # ── WATCH ─────────────────────────────────────────────────────────────
        w_still = _frac_still(_samples_in_window(history, 8.0))
        w_fd    = _frac_face_down(_samples_in_window(history, 8.0))
        w_prob  = round(max(w_still, w_fd) * 0.3, 2)
        return {
            "tier":        AlertTier.WATCH,
            "probability": w_prob,
            "reason":      f"Monitoring (span={span:.1f}s still={w_still:.0%} fd={w_fd:.0%})",
        }

    def score_submersion_fusion(
        self,
        overhead_ids,
        underwater_ids,
        person_last_seen_time,
        current_time,
    ):
        results = {}
        for pid in overhead_ids:
            last           = person_last_seen_time.get(pid, current_time)
            absent_seconds = current_time - last
            absent         = (pid not in underwater_ids) and (absent_seconds > 1.0)
            results[pid]   = {
                "absent":            absent,
                "submerged_seconds": absent_seconds if absent else 0.0,
            }
        return results


# ── LSTM auto-blending ────────────────────────────────────────────────────────
_MODEL_PATH = _Path(__file__).parent.parent / "models" / "lstm_drowning.pt"
_SEQ_LEN    = 30
_INPUT_SIZE = 6


def _build_feature_sequence(history):
    valid = [s for s in history if s.get("bbox") is not None]
    if len(valid) < _SEQ_LEN:
        return None
    frames = valid[-_SEQ_LEN:]
    rows   = []
    prev   = None
    for s in frames:
        bbox  = s["bbox"]
        angle = (s.get("body_angle") or 45.0) / 90.0
        fd    = float(s.get("face_down", False))
        arm   = s.get("arm_spread", 0.5)
        head  = s.get("head_ratio", 0.5)
        if prev is not None:
            bh  = max(1, bbox[3] - bbox[1])
            cx0 = (prev[0] + prev[2]) / 2; cy0 = (prev[1] + prev[3]) / 2
            cx1 = (bbox[0] + bbox[2]) / 2; cy1 = (bbox[1] + bbox[3]) / 2
            d   = ((cx1-cx0)**2 + (cy1-cy0)**2)**0.5 / bh
            still = max(0.0, 1.0 - min(1.0, d))
        else:
            still = 0.5
        prev   = bbox
        w      = max(1, bbox[2] - bbox[0])
        h      = max(1, bbox[3] - bbox[1])
        aspect = min(1.0, w / h)
        rows.append([angle, fd, arm, head, still, aspect])
    return _np.array(rows, dtype=_np.float32)


class LSTMScorer:
    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is not None:
            return cls._instance
        if not _MODEL_PATH.exists():
            return None
        try:
            obj = cls()
            obj._load()
            cls._instance = obj
            return obj
        except Exception as e:
            print(f"[LSTMScorer] Load failed: {e}")
            return None

    def _load(self):
        import torch
        import torch.nn as nn
        ckpt     = torch.load(_MODEL_PATH, map_location="cpu", weights_only=False)
        hidden   = ckpt.get("hidden",   128)
        n_layers = ckpt.get("n_layers", 2)
        n_cls    = ckpt.get("n_classes", 2)

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(_INPUT_SIZE, hidden, n_layers,
                                    batch_first=True, bidirectional=True,
                                    dropout=0.0)
                self.norm = nn.LayerNorm(hidden * 2)
                self.head = nn.Linear(hidden * 2, n_cls)
            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(self.norm(out[:, -1, :]))

        net = _Net()
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        self._model   = net
        self._classes = ckpt.get("classes", ["drowning", "swimming"])
        print(f"[LSTMScorer] Loaded ✅  val_acc={ckpt.get('val_acc', 0):.1%}")

    def predict(self, history):
        import torch
        seq = _build_feature_sequence(history)
        if seq is None:
            return None
        x = torch.tensor(seq[None])
        with torch.no_grad():
            probs = torch.softmax(self._model(x), dim=1).squeeze()
        idx = self._classes.index("drowning") if "drowning" in self._classes else 0
        return float(probs[idx])


# Monkey-patch DrowningScorer.score to blend LSTM when model exists
_orig_score = DrowningScorer.score


def _blended_score(self, overhead_history, underwater_absent=False,
                   person_submerged_seconds=0.0, fps=30.0):
    rule = _orig_score(self, overhead_history,
                       underwater_absent, person_submerged_seconds, fps)
    if rule["tier"] == AlertTier.CRITICAL:
        return rule

    lstm = LSTMScorer.get()
    if lstm is None:
        return rule

    lstm_prob = lstm.predict(overhead_history)
    if lstm_prob is None:
        return rule

    blended = round(0.6 * lstm_prob + 0.4 * rule["probability"], 3)
    if blended >= 0.80:
        tier = max(rule["tier"], AlertTier.HIGH_IDR)
    elif blended >= 0.60:
        tier = max(rule["tier"], AlertTier.MEDIUM)
    else:
        tier = rule["tier"]

    return {
        "tier":        tier,
        "probability": blended,
        "reason":      rule["reason"] + f"  [LSTM={lstm_prob:.0%}]",
    }


DrowningScorer.score = _blended_score

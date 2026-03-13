"""Quick import and functional test for all new modules."""

print("Testing imports...")

# 1. Scorer (no heavy deps)
from modules.drowning_scorer import DrowningScorer, AlertTier
print("  OK  drowning_scorer")

# 2. Alert manager
from modules.alert_manager import AlertManager
print("  OK  alert_manager")

# 3. Tracker
from modules.tracker import PersonTracker
print("  OK  tracker (ByteTrack)")

# 4. Detector (loads YOLOv8)
from modules.detector import PersonDetector
print("  OK  detector (YOLOv8)")

# 5. Pose analyzer (loads MediaPipe)
from modules.pose_analyzer import PoseAnalyzer
print("  OK  pose_analyzer (MediaPipe)")

# 6. Package init
from modules import PersonDetector, PoseAnalyzer, PersonTracker, DrowningScorer, AlertManager
print("  OK  modules package")

# Functional test: DrowningScorer
scorer = DrowningScorer()
history = [{"bbox": [100, 100, 200, 300], "pose_valid": False} for _ in range(10)]
result = scorer.score(history)
assert result["tier"] == AlertTier.WATCH, f"Unexpected tier: {result['tier']}"
print(f"  OK  DrowningScorer.score() -> tier={result['tier'].name}, prob={result['probability']}")

# Functional test: critical sinking
result2 = scorer.score(history, underwater_absent=True, person_submerged_frames=0)
assert result2["tier"] == AlertTier.CRITICAL
print(f"  OK  Sinking detection -> tier={result2['tier'].name}")

# Functional test: submerged > 10s at 30fps = 300 frames
result3 = scorer.score(history, underwater_absent=False, person_submerged_frames=300, fps=30.0)
assert result3["tier"] == AlertTier.CRITICAL
print(f"  OK  10s submersion detection -> tier={result3['tier'].name}")

print()
print("All tests PASSED successfully.")

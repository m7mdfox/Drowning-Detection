"""
modules/detector.py
-------------------
YOLOv8-based person detector with CUDA support.
Returns bounding boxes for all persons detected in a frame.
"""

import torch
import numpy as np
from ultralytics import YOLO


class PersonDetector:
    """
    Wraps YOLOv8 to detect persons only.
    Uses CUDA if available (RTX 4050), falls back to CPU.
    """

    PERSON_CLASS_ID = 0  # COCO class 0 = person

    def __init__(self, model_path: str = "yolov8s.pt", confidence: float = 0.4):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Detector] Using device: {self.device}")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run detection on a single frame.

        Returns:
            List of dicts: [{ 'bbox': [x1,y1,x2,y2], 'conf': float }]
        """
        results = self.model(
            frame,
            classes=[self.PERSON_CLASS_ID],
            conf=self.confidence,
            verbose=False,
            device=self.device,
        )

        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "conf": conf,
                })

        return detections

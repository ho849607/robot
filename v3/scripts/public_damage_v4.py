"""Box-only preview using a separately downloaded normal/damaged detector.

The model gives detection-class confidence, not a calibrated damage probability.
No result is approved for robot actuation or claimed as independently verified.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np


class PublicDamageInspector:
    def __init__(self, weights: str | Path, device: str):
        from ultralytics import YOLO

        self.detector = YOLO(str(weights))
        if self.detector.task != "detect" or {str(v).lower() for v in self.detector.names.values()} != {"normal", "damaged"}:
            raise ValueError(f"Expected a Normal/Damaged detection checkpoint: {self.detector.names}")
        self.body = self.detector
        self.device = device
        self.lock = threading.Lock()
        with self.lock:
            self.detector.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640,
                                  device=device, verbose=False)

    def inspect(self, frame: np.ndarray, conf: float = 0.30,
                condition_mode: str = "ai_clip") -> tuple[list[dict], float]:
        start = time.perf_counter()
        height, width = frame.shape[:2]
        # Keep uncertain detections visible for REVIEW instead of losing the box.
        with self.lock:
            pred = self.detector.predict(frame, imgsz=640, conf=0.20, iou=0.50,
                                         device=self.device, verbose=False)[0]
        found = []
        for b in pred.boxes:
            label = str(pred.names[int(b.cls.item())]).lower()
            if label not in {"normal", "damaged"}:
                continue
            x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
            x1, y1, x2, y2 = max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)
            if x2 - x1 < 12 or y2 - y1 < 12 or (x2 - x1) * (y2 - y1) < .004 * width * height:
                continue
            found.append(([x1, y1, x2, y2], float(b.conf.item()), label))
        found.sort(key=lambda x: x[1], reverse=True)
        kept = []
        for box, score, label in found:
            if any(_iou(box, old[0]) >= .55 for old in kept):
                continue
            kept.append((box, score, label))
        kept.sort(key=lambda x: ((x[0][0] + x[0][2]) / 2, (x[0][1] + x[0][3]) / 2))

        objects = []
        for i, (box, score, label) in enumerate(kept):
            x1, y1, x2, y2 = [round(v, 1) for v in box]
            cx, cy = round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)
            hold = condition_mode == "unverified_only" or score < .80
            status = "REVIEW" if hold else ("DEFECT" if label == "damaged" else "NORMAL")
            cls = "REVIEW" if hold else ("box_defect" if label == "damaged" else "box_normal")
            objects.append({
                "object_id": i, "class": "parcel", "detector_class": "box",
                "confidence": round(score, 4), "bbox": [x1, y1, x2, y2],
                "center_x": cx, "center_y": cy, "coordinate_system": "image_pixel",
                "camera_coordinates": {"coordinate_system": "image_pixel", "origin": "top_left", "units": "px",
                                       "bbox_xyxy": [x1, y1, x2, y2], "center_x": cx, "center_y": cy,
                                       "width_px": round(x2-x1, 1), "height_px": round(y2-y1, 1)},
                "robot_coordinates": {"coordinate_system": "robot_base_mm", "units": "mm",
                                      "calibrated": False, "x_mm": None, "y_mm": None, "z_mm": None},
                "condition": status, "condition_class": cls,
                "inspection_scope": "box_condition_only", "appearance_condition": status,
                "appearance_final_condition": status, "appearance_class": "box_defect" if label == "damaged" else "box_normal",
                "appearance_source": "public_package_damage_detector", "appearance_advisory": False,
                "condition_verified": False, "robot_ready": False,
                # Detection-class confidence is not a calibrated binary probability.
                "normal_prob": None, "defect_prob": None, "class_probs": {},
                "decision_reasons": ["보수 모드가 선택되어 자동 판정을 보류했습니다" if condition_mode == "unverified_only"
                                     else f"판별 모델 {label} 점수 {score*100:.1f}%: " +
                                          ("80% 기준 미달 — 보이는 모서리와 박스 면의 눌림·찢어짐을 확인하세요"
                                           if hold else "외관 파손 기준 판정")],
                "defect_reasons": ["box_defect"] if status == "DEFECT" else [],
                "damage_regions": [], "analyzed_regions": [], "label_regions": [],
            })
        return objects, (time.perf_counter() - start) * 1000


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., x2 - x1) * max(0., y2 - y1)
    aa = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
    bb = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
    return intersection / max(1., aa + bb - intersection)

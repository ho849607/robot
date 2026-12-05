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
    def __init__(self, weights: str | Path, device: str,
                 reference_path: str | Path | None = None,
                 clip_weights: str | Path | None = None):
        from ultralytics import YOLO

        self.detector = YOLO(str(weights))
        if self.detector.task != "detect" or {str(v).lower() for v in self.detector.names.values()} != {"normal", "damaged"}:
            raise ValueError(f"Expected a Normal/Damaged detection checkpoint: {self.detector.names}")
        self.body = self.detector
        self.device = device
        self.lock = threading.Lock()
        self.reference_bank = None
        self.reference_clip_weights = None
        self.reference_analyzer = None
        self.reference_lock = threading.Lock()
        if reference_path is not None:
            with np.load(reference_path, allow_pickle=False) as data:
                bank = data["embeddings"].astype(np.float32)
            if bank.ndim != 2 or bank.shape[1] != 512 or bank.shape[0] < 10 or not np.isfinite(bank).all():
                raise ValueError("Invalid normal-box reference bank")
            if clip_weights is None or not Path(clip_weights).is_file():
                raise FileNotFoundError("Normal-box reference encoder weights are missing")
            self.reference_bank = bank
            self.reference_clip_weights = Path(clip_weights)
        with self.lock:
            self.detector.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640,
                                  device=device, verbose=False)

    def _reference_evidence(self, frame: np.ndarray, box: list[float]) -> dict | None:
        if getattr(self, "reference_bank", None) is None:
            return None
        x1, y1, x2, y2 = map(int, box)
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        if min(crop.shape[:2]) < 32:
            return None
        with self.reference_lock:
            if self.reference_analyzer is None:
                from condition_analyzer import ParcelConditionAnalyzer
                self.reference_analyzer = ParcelConditionAnalyzer(
                    device=self.device, weights_path=self.reference_clip_weights)
                if not self.reference_analyzer.available:
                    raise RuntimeError(self.reference_analyzer.error)
            emb = self.reference_analyzer.encode_crops_batch([crop], [True])
            similarity = float((emb.cpu().numpy()[0] @ self.reference_bank.T).max())
            normal_score = self.reference_analyzer.score_v4_box_from_emb(emb)[0]["box_normal"]
        return {"reference_similarity": round(similarity, 4),
                "independent_normal_score": round(normal_score, 4),
                "reference_count": len(self.reference_bank)}

    def _crop_evidence(self, frame: np.ndarray, box: list[float], label: str) -> dict | None:
        """Recheck the detected parcel without the surrounding scene."""
        x1, y1, x2, y2 = map(int, box)
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        if min(crop.shape[:2]) < 64:
            return None
        with self.lock:
            pred = self.detector.predict(crop, imgsz=640, conf=0.20, iou=0.50,
                                         device=self.device, verbose=False)[0]
        candidates = []
        for b in pred.boxes:
            found_label = str(pred.names[int(b.cls.item())]).lower()
            if found_label not in {"normal", "damaged"}:
                continue
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            coverage = max(0., bx2-bx1) * max(0., by2-by1) / (crop.shape[0] * crop.shape[1])
            if coverage >= .60:
                candidates.append((found_label, float(b.conf.item())))
        if not candidates:
            return None
        best_label, best_score = max(candidates, key=lambda item: item[1])
        conflicting = any(other != label and confidence >= .30 for other, confidence in candidates)
        return {"class": best_label, "confidence": round(best_score, 4),
                "conflicting_class": conflicting}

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
            reference_evidence = None
            crop_evidence = None
            corroborated = False
            competing_damage = any(other_label == "damaged" and other_score >= .30
                                   and _iou(box, other_box) >= .40
                                   for other_box, other_score, other_label in found)
            competing_normal = any(other_label == "normal" and other_score >= .30
                                   and _iou(box, other_box) >= .40
                                   for other_box, other_score, other_label in found)
            if (.50 <= score < .80 and condition_mode != "unverified_only"):
                try:
                    crop_evidence = self._crop_evidence(frame, box, label)
                except Exception as exc:
                    crop_evidence = {"error": f"{exc.__class__.__name__}: {exc}"}
            if (.50 <= score < .80 and condition_mode != "unverified_only"
                    and not (competing_damage if label == "normal" else competing_normal)):
                try:
                    reference_evidence = self._reference_evidence(frame, box)
                except Exception as exc:
                    reference_evidence = {"error": f"{exc.__class__.__name__}: {exc}"}
                crop_agrees = bool(crop_evidence and crop_evidence.get("class") == label
                                   and crop_evidence.get("confidence", 0) >= .80
                                   and not crop_evidence.get("conflicting_class"))
                if label == "normal":
                    corroborated = bool(reference_evidence and
                                        ((score >= .70 and reference_evidence.get("reference_similarity", 0) >= .95
                                          and reference_evidence.get("independent_normal_score", 0) >= .90)
                                         or (crop_agrees and reference_evidence.get("independent_normal_score", 0) >= .65)))
                else:
                    corroborated = bool(reference_evidence and score >= .70 and
                                        reference_evidence.get("reference_similarity", 1) <= .90 and
                                        reference_evidence.get("independent_normal_score", 1) <= .10)
            if label == "normal" and competing_damage:
                corroborated = False
            if label == "damaged" and competing_normal:
                corroborated = False
            hold = condition_mode == "unverified_only" or (score < .80 and not corroborated)
            status = "REVIEW" if hold else ("DEFECT" if label == "damaged" else "NORMAL")
            cls = "REVIEW" if hold else ("box_defect" if label == "damaged" else "box_normal")
            if condition_mode == "unverified_only":
                reason = "박스 검출 전용 모드가 선택되어 외관 판정을 보류했습니다"
            elif corroborated:
                reason = (f"공개 모델 {label} 점수 {score*100:.1f}%, "
                          f"상자 영역 재분석 {crop_evidence['confidence']*100:.1f}% / " if crop_evidence and crop_evidence.get('class') == label else
                          f"공개 모델 {label} 점수 {score*100:.1f}%, ")
                reason += (f"정상 참고 유사도 {reference_evidence['reference_similarity']*100:.1f}%, "
                           f"별도 시각 모델 정상 지표 {reference_evidence['independent_normal_score']*100:.1f}%")
            elif hold:
                reason = (f"판별 모델 {label} 점수 {score*100:.1f}%: 추가 근거가 부족해 재검토 — "
                          "보이는 모서리와 박스 면의 눌림·찢어짐을 확인하세요")
                if reference_evidence and "reference_similarity" in reference_evidence:
                    reason += (f" (정상 참고 유사도 {reference_evidence['reference_similarity']*100:.1f}%, "
                               f"시각 모델 정상 지표 {reference_evidence['independent_normal_score']*100:.1f}%)")
            else:
                reason = f"판별 모델 {label} 점수 {score*100:.1f}%: 외관 파손 기준 판정"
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
                "reference_evidence": reference_evidence,
                "crop_evidence": crop_evidence,
                "decision_reasons": [reason],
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

"""V4 supervised inspection: independent label compliance (Model A) and box condition (Model B / fallback)."""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

DETECT_NAMES = {0: "box", 1: "label_top", 2: "label_side"}
BODY_NAMES = {"box_normal", "box_dent", "box_tear", "box_wet"}
BINARY_BODY_NAMES = {"box_normal", "box_defect"}


def combine(label_status: str, body_status: str) -> str:
    """Independent dual-judgment rule (Section 6):
    - COMPLIANT + NORMAL -> NORMAL
    - COMPLIANT + DEFECT -> DEFECT
    - NONCOMPLIANT + NORMAL -> DEFECT
    - NONCOMPLIANT + DEFECT -> DEFECT
    - Otherwise (any uncertain without confirmed defect) -> REVIEW
    """
    if label_status == "NONCOMPLIANT" or body_status == "DEFECT":
        return "DEFECT"
    if label_status == "COMPLIANT" and body_status == "NORMAL":
        return "NORMAL"
    return "REVIEW"


def overlap_fraction(inner: list[float], outer: list[float]) -> float:
    a, b, c, d = inner
    x, y, z, w = outer
    return max(0.0, min(c, z) - max(a, x)) * max(0.0, min(d, w) - max(b, y)) / max(1.0, (c - a) * (d - b))


def _box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def label_verdict(kinds) -> tuple[str, str]:
    kinds = set(kinds)
    if kinds == {"label_top"}:
        return "COMPLIANT", "top_label"
    if kinds == {"label_side"}:
        return "NONCOMPLIANT", "side_label"
    # Missing detections do not prove the label is missing; both detected is ambiguous -> REVIEW.
    return "REVIEW", "unknown"


class SupervisedInspector:
    def __init__(
        self,
        detector_path: str | Path,
        condition_path: str | Path | None,
        device: str,
        experimental_analyzer: Any = None,
        appearance_only: bool = False,
    ):
        from ultralytics import YOLO

        self.device = device
        self.lock = threading.Lock()
        self.detector_path = Path(detector_path)
        self.condition_path = Path(condition_path) if condition_path else None
        self.experimental_analyzer = experimental_analyzer
        # Legacy label evaluation remains available for historical reports only.
        self.appearance_only = appearance_only

        self.detector = YOLO(str(self.detector_path))
        if dict(self.detector.names) != DETECT_NAMES:
            raise ValueError(f"Unexpected V4 detector class map: {self.detector.names}")

        self.body = YOLO(str(self.condition_path)) if (self.condition_path and self.condition_path.is_file()) else None
        if self.body is not None:
            names = set(self.body.names.values())
            if not ((names <= BODY_NAMES and "box_normal" in names and len(names) >= 2) or (appearance_only and names == BINARY_BODY_NAMES)):
                raise ValueError(f"Unexpected V4 condition class map: {self.body.names}")

        # Warm up detector once on fixed 640x640 dummy image to avoid first-frame MPS/CUDA compile stall
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        with self.lock:
            self.detector.predict(dummy, imgsz=640, device=self.device, verbose=False)
            if self.body is not None:
                self.body.predict([ np.zeros((224, 224, 3), dtype=np.uint8) ], imgsz=224, device=self.device, verbose=False)

    def inspect(self, frame: np.ndarray, conf: float = 0.30, condition_mode: str = "ai_clip") -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        det_conf = max(0.25, float(conf))
        appearance_only = getattr(self, 'appearance_only', False)

        with self.lock:
            pred = self.detector.predict(frame, imgsz=640, conf=det_conf, iou=0.50, device=self.device, verbose=False, **({'classes': [0]} if appearance_only else {}))[0]
            raw_boxes: list[tuple[list[float], float, str]] = []
            labels: list[tuple[list[float], float, str]] = []
            for b in pred.boxes:
                cls = DETECT_NAMES[int(b.cls.item())]
                if appearance_only and cls != 'box':
                    continue
                x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
                bbox = [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)]
                bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if bw <= 12 or bh <= 12:
                    continue
                rec = (bbox, float(b.conf.item()), cls)
                if cls == "box":
                    # Reject tiny specks or extreme aspect slivers that cannot be a parcel box
                    aspect = max(bw, bh) / max(1.0, min(bw, bh))
                    if aspect > 4.5 or (bw * bh) < 0.004 * (w * h):
                        continue
                    raw_boxes.append(rec)
                else:
                    labels.append(rec)

            # Deduplicate overlapping box detections
            raw_boxes.sort(key=lambda r: r[1], reverse=True)
            boxes: list[tuple[list[float], float, str]] = []
            for rb in raw_boxes:
                if all(_box_iou(rb[0], kb[0]) < 0.55 for kb in boxes):
                    boxes.append(rb)

            # Match detected labels (label_top / label_side) to boxes
            assigned: list[list[tuple[list[float], float, str]]] = [[] for _ in boxes]
            for lb, score, kind in labels:
                if score < 0.45:
                    continue
                matches = [i for i, (bb, _, _) in enumerate(boxes) if overlap_fraction(lb, bb) >= 0.75]
                if len(matches) == 1:
                    assigned[matches[0]].append((lb, score, kind))

            # Non-parcel (person/face/chair/desk/bag) guard for low-confidence label-less box candidates
            if boxes and self.experimental_analyzer is not None and getattr(self.experimental_analyzer, "available", False):
                filtered_boxes = []
                filtered_assigned = []
                for (bb, b_conf, b_cls), asg in zip(boxes, assigned):
                    if b_conf < 0.82 and not asg:
                        crop_chk = frame[int(bb[1]):max(int(bb[1]) + 1, int(bb[3])), int(bb[0]):max(int(bb[0]) + 1, int(bb[2]))]
                        pres = self.experimental_analyzer.check_parcel_presence(crop_chk)
                        if pres < 0.60:
                            continue
                    filtered_boxes.append((bb, b_conf, b_cls))
                    filtered_assigned.append(asg)
                boxes, assigned = filtered_boxes, filtered_assigned

            # Sort left-to-right, top-to-bottom for stable indexing
            order = sorted(range(len(boxes)), key=lambda i: (round(((boxes[i][0][0] + boxes[i][0][2]) * 0.5) / 80.0), (boxes[i][0][1] + boxes[i][0][3]) * 0.5))
            boxes = [boxes[i] for i in order]
            assigned = [assigned[i] for i in order]

            crops = [
                frame[int(b[1]):max(int(b[1]) + 1, int(b[3])), int(b[0]):max(int(b[0]) + 1, int(b[2]))]
                for b, _, _ in boxes
            ]

            body_results = (
                self.body.predict(crops, imgsz=224, device=self.device, verbose=False)
                if (self.body is not None and crops and condition_mode != "unverified_only")
                else [None] * len(crops)
            )

            # Optional experimental fallback appearance scoring ONLY when Condition Mode == 'v4_hybrid'
            exp_scores = None
            if (
                self.body is None
                and crops
                and condition_mode == "v4_hybrid"
                and self.experimental_analyzer is not None
                and getattr(self.experimental_analyzer, "available", False)
            ):
                emb = self.experimental_analyzer.encode_crops_batch(crops, [False] * len(crops))
                exp_scores = self.experimental_analyzer.score_v4_box_from_emb(emb)

            objects: list[dict[str, Any]] = []
            for i, ((bb, confidence, _), br) in enumerate(zip(boxes, body_results)):
                x1, y1, x2, y2 = [round(v, 1) for v in bb]
                cx, cy = round((x1 + x2) / 2.0, 1), round((y1 + y2) / 2.0, 1)

                if condition_mode == "unverified_only":
                    objects.append({
                        "object_id": i,
                        "class": "parcel",
                        "detector_class": "box",
                        "confidence": round(confidence, 4),
                        "bbox": [x1, y1, x2, y2],
                        "center_x": cx,
                        "center_y": cy,
                        "coordinate_system": "image_pixel",
                        "camera_coordinates": {
                            "coordinate_system": "image_pixel",
                            "origin": "top_left",
                            "units": "px",
                            "bbox_xyxy": [x1, y1, x2, y2],
                            "center_x": cx,
                            "center_y": cy,
                            "width_px": round(x2 - x1, 1),
                            "height_px": round(y2 - y1, 1),
                        },
                        "robot_coordinates": {
                            "coordinate_system": "robot_base_mm",
                            "units": "mm",
                            "calibrated": False,
                            "x_mm": None,
                            "y_mm": None,
                            "z_mm": None,
                        },
                        "condition": "REVIEW" if appearance_only else "UNVERIFIED",
                        "condition_class": "REVIEW" if appearance_only else "parcel",
                        "inspection_scope": "box_condition_only" if appearance_only else "dual",
                        "appearance_condition": "REVIEW",
                        "appearance_final_condition": "REVIEW",
                        "appearance_class": "UNVERIFIED",
                        "normal_prob": None,
                        "defect_prob": None,
                        "condition_verified": False,
                        "robot_ready": False,
                        "label_regions": [] if appearance_only else [{"bbox": [round(v, 1) for v in b], "confidence": round(sc, 4), "label": k} for b, sc, k in assigned[i]],
                    })
                    continue

                label_status, orientation = label_verdict(l[2] for l in assigned[i])
                top_lbl_conf = max((l[1] for l in assigned[i]), default=0.0)
                probs: dict[str, float] = {}
                body_status = "REVIEW"
                body_class = "UNVERIFIED"
                appearance_source = "untrained_withheld"
                reasons: list[str] = []

                if br is not None:
                    appearance_source = "supervised_yolov8n_cls"
                    probs = {str(br.names[k]): round(float(v), 4) for k, v in enumerate(br.probs.data.cpu().tolist())}
                    body_class = max(probs, key=probs.get)
                    if probs[body_class] >= 0.80:
                        if body_class != "box_normal":
                            body_status = "DEFECT"
                        elif set(probs) == BODY_NAMES or (appearance_only and set(probs) == BINARY_BODY_NAMES):
                            body_status = "NORMAL"
                        else:
                            reasons.append("일부 파손 클래스(찢어짐 등) 미학습으로 정상 확정 보류")
                    else:
                        reasons.append(f"외관 분류 신뢰도 경계({body_class} {probs[body_class]*100:.1f}% < 80%)")
                elif exp_scores is not None:
                    appearance_source = "experimental_clip_fallback"
                    probs = exp_scores[i]
                    body_class = max(probs, key=probs.get)
                    def_sum = round(sum(v for k, v in probs.items() if k != "box_normal"), 4)
                    if body_class != "box_normal" and (probs[body_class] >= 0.42 or def_sum >= 0.50):
                        body_status = "DEFECT"
                        reasons.append(f"실험용 외관 보조 분석 파손 감지({body_class} {probs[body_class]*100:.1f}%)")
                    elif probs.get("box_normal", 0.0) >= 0.88 and def_sum <= 0.12:
                        body_status = "NORMAL"
                        body_class = "box_normal"
                        reasons.append(f"실험용 외관 보조 분석 정상 우세(box_normal {probs['box_normal']*100:.1f}%, 미검증)")
                    else:
                        body_status = "REVIEW"
                        reasons.append(f"외관 보조 점수 경계(정상 {probs.get('box_normal',0)*100:.1f}% / 불량합 {def_sum*100:.1f}%)")
                else:
                    reasons.append("지도학습 외관 분류 모델 미로드(실물 불량 정답 부족으로 학습 보류)")

                if not appearance_only:
                    if label_status == "COMPLIANT":
                        reasons.insert(0, f"운송장 적합: 윗면 부착 확인(label_top {top_lbl_conf*100:.1f}%)")
                    elif label_status == "NONCOMPLIANT":
                        reasons.insert(0, f"운송장 부적합: 옆면 부착 기준 위반(label_side {top_lbl_conf*100:.1f}%)")
                    else:
                        reasons.insert(0, "운송장 검토 필요: 운송장 미검출 또는 가림/모호함")

                # Experimental CLIP scores are advisory, never a final physical verdict.
                final_body_status = "REVIEW" if appearance_source == "experimental_clip_fallback" else body_status
                status = final_body_status if appearance_only else combine(label_status, final_body_status)
                if appearance_source == "experimental_clip_fallback":
                    reasons.append("CLIP 외관 추정은 참고용이며 최종 외관 확정에 사용하지 않음")

                # Simultaneous recording of BOTH label non-compliance AND box damage!
                defect_reasons: list[str] = []
                if final_body_status == "DEFECT":
                    defect_reasons.append(body_class)
                if not appearance_only and label_status == "NONCOMPLIANT":
                    defect_reasons.append("box_orientation")

                if len(defect_reasons) >= 2:
                    condition_class = "+".join(defect_reasons)
                elif final_body_status == "DEFECT":
                    condition_class = body_class
                elif not appearance_only and label_status == "NONCOMPLIANT":
                    condition_class = "box_orientation"
                elif status == "NORMAL":
                    condition_class = "box_normal"
                else:
                    condition_class = "REVIEW"

                n_prob = round(probs.get("box_normal", 0.0), 4) if probs else None
                d_prob = round(sum(v for k, v in probs.items() if k != "box_normal"), 4) if probs else None

                objects.append({
                    "object_id": i,
                    "class": "parcel",
                    "detector_class": "box",
                    "confidence": round(confidence, 4),
                    "inspection_scope": "box_condition_only" if appearance_only else "dual",
                    **({"label_confidence": round(top_lbl_conf, 4)} if not appearance_only else {}),
                    "bbox": [x1, y1, x2, y2],
                    "center_x": cx,
                    "center_y": cy,
                    "coordinate_system": "image_pixel",
                    "camera_coordinates": {
                        "coordinate_system": "image_pixel",
                        "origin": "top_left",
                        "units": "px",
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "center_x": cx,
                        "center_y": cy,
                        "width_px": round(x2 - x1, 1),
                        "height_px": round(y2 - y1, 1),
                    },
                    "robot_coordinates": {
                        "coordinate_system": "robot_base_mm",
                        "units": "mm",
                        "calibrated": False,
                        "x_mm": None,
                        "y_mm": None,
                        "z_mm": None,
                    },
                    "condition": status,
                    "condition_class": condition_class,
                    # Loading weights and covering classes is not independent validation.
                    "condition_verified": False,
                    "appearance_final_condition": final_body_status,
                    "appearance_advisory": appearance_source == "experimental_clip_fallback",
                    "appearance_source": appearance_source,
                    "robot_ready": False,
                    **({"label_status": label_status, "orientation": orientation} if not appearance_only else {}),
                    "appearance_condition": body_status,
                    "appearance_class": body_class,
                    "normal_prob": n_prob,
                    "defect_prob": d_prob,
                    "class_probs": probs,
                    "decision_reasons": reasons,
                    "defect_reasons": defect_reasons,
                    # Do NOT claim localized damage bounding boxes from a whole-box classifier (Section 7)
                    "damage_regions": [],
                    "analyzed_regions": [],
                    "label_regions": [
                        {"bbox": [round(v, 1) for v in b], "confidence": round(sc, 4), "label": k}
                        for b, sc, k in assigned[i]
                    ],
                })
        return objects, (time.perf_counter() - t0) * 1000.0

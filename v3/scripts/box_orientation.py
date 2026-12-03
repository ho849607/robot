"""Experimental top-label placement check for the cardboard box inspection setup.

The camera observes the box from above. A label on the top face is required;
a label on the vertical face, or no visible top label, is a placement defect.
This intentionally never reads or saves the label's private printed contents.
"""
from __future__ import annotations

import cv2
import numpy as np


def find_box_label(roi_bgr: np.ndarray, cfg: dict) -> tuple[int, int, int, int] | None:
    """Locate the largest white paper region inside a detected box (no OCR)."""
    h, w = roi_bgr.shape[:2]
    if h < int(cfg["min_roi_side_px"]) or w < int(cfg["min_roi_side_px"]):
        return None

    # White paper is nearly neutral (B ~= G ~= R). Ordinary cardboard has
    # noticeably less blue. Closing reconnects a label around its printed text.
    blue, green, red = (roi_bgr[:, :, i].astype(np.int16) for i in range(3))
    white = ((blue >= int(cfg["label_min_blue"]))
             & (red - blue < int(cfg["label_max_red_blue_delta"]))
             & (green - blue < int(cfg["label_max_red_blue_delta"]))).astype(np.uint8)
    k = max(3, int(round(min(h, w) * 0.018)) | 1)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    candidates = []
    for i in range(1, num):
        x, y, cw, ch, area = (int(v) for v in stats[i])
        if (area >= float(cfg["min_label_area_ratio"]) * h * w
                and cw / w <= float(cfg["max_label_width_ratio"])
                and cw >= int(cfg["min_label_side_px"])
                and ch >= int(cfg["min_label_side_px"])):
            candidates.append((area, (x, y, x + cw, y + ch)))
    return max(candidates)[1] if candidates else None


def assess_box_pose(roi_bgr: np.ndarray, pii_mask: np.ndarray, cfg: dict) -> tuple[str, str, dict]:
    """Return (UPRIGHT/DEFECT/REVIEW, pose, non-PII measurements)."""
    h, w = roi_bgr.shape[:2]
    if h < int(cfg["min_roi_side_px"]) or w < int(cfg["min_roi_side_px"]):
        return "REVIEW", "unknown", {"reason": "box_too_small"}
    label = find_box_label(roi_bgr, cfg)
    if label is None:
        # A privacy mask or indistinct label prevents any location claim.
        if pii_mask.size and np.count_nonzero(pii_mask) / (h * w) >= float(cfg["max_pii_ratio_for_missing_label"]):
            return "REVIEW", "unknown", {"reason": "label_obscured"}
        return "DEFECT", "top_label_not_visible", {"reason": "top_label_not_visible"}

    center_y = (label[1] + label[3]) / (2 * h)
    metrics = {"label_center_y_ratio": round(float(center_y), 3)}
    if center_y <= float(cfg["top_label_center_y_max"]):
        return "UPRIGHT", "top_label", metrics
    if center_y >= float(cfg["side_label_center_y_min"]):
        return "DEFECT", "side_label", metrics
    return "REVIEW", "unknown", {**metrics, "reason": "face_boundary_uncertain"}

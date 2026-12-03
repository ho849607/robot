"""ParcelVision V3.1 — 실시간 다중 객체 추적기·깜빡임 방지 스무딩·중복 검사 집계 방지 모듈 (tracker_v31.py).

핵심 기능:
  1. IoU + 중심점 정규화 거리 기반으로 프레임 간 동일 택배에 일관된 object_id(track_id)를 부여한다.
  2. 최근 프레임 슬라이딩 윈도우 스무딩으로 카메라 미세 흔들림에 의한 NORMAL/REVIEW 깜빡임을 방지하되,
     새로운 손상(DEFECT)이 발견되면 이전 NORMAL 기록을 즉시 해제하고 DEFECT로 전환한다.
  3. 카메라 시야에서 택배가 사라지면 즉시 화면의 이전 판정 결과를 제거한다.
  4. 동일한 택배를 카메라 앞에 계속 두거나 돌려 보더라도 검사 세션당 1회만 전체 검사 수를 집계한다.
"""
from __future__ import annotations

from collections import Counter, deque
import math
import threading
import time
from typing import Any


SEVERITY_RANK = {"NORMAL": 1, "REVIEW": 2, "DEFECT": 3, "ERROR": 4, "UNVERIFIED": 0}


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


class ParcelSessionTracker:
    """실시간 스트림 다중 택배 추적 + 결함 민감 스무딩 + 세션 기반 중복 집계 방지기."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        cfg = cfg or {}
        self.iou_thr = float(cfg.get("iou_match_threshold", 0.25))
        self.max_dist_ratio = float(cfg.get("max_center_dist_ratio", 0.45))
        self.max_missing_sec = float(cfg.get("max_missing_sec", 0.45))
        self.win_size = max(2, int(cfg.get("temporal_window_size", 5)))
        self.min_frames_to_count = max(1, int(cfg.get("min_frames_to_count_session", 2)))
        self.defect_immediate = bool(cfg.get("defect_immediate_override", True))

        self._lock = threading.Lock()
        self._next_id = 1
        self._tracks: dict[int, dict[str, Any]] = {}
        self._empty_cycles = 0
        self.stats = {
            "total_inspected": 0,
            "normal_count": 0,
            "defect_count": 0,
            "review_count": 0,
            "error_count": 0,
        }

    def reset_all(self) -> dict[str, int]:
        with self._lock:
            self._tracks.clear()
            self._next_id = 1
            self._empty_cycles = 0
            self.stats = {
                "total_inspected": 0,
                "normal_count": 0,
                "defect_count": 0,
                "review_count": 0,
                "error_count": 0,
            }
            return dict(self.stats)

    def reset_tracks_only(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._empty_cycles = 0

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self.stats)

    @staticmethod
    def _bucket_key(cond: str) -> str | None:
        return {
            "NORMAL": "normal_count",
            "DEFECT": "defect_count",
            "REVIEW": "review_count",
            "ERROR": "error_count",
        }.get(cond)

    def update(self, detections: list[dict[str, Any]], frame_w: int, frame_h: int,
               now_ts: float | None = None) -> list[dict[str, Any]]:
        now = now_ts if now_ts is not None else time.monotonic()
        diag = max(1.0, math.hypot(frame_w, frame_h))

        with self._lock:
            # 카메라에서 택배가 완전히 치워진 경우 즉시 이전 결과를 비움 (잔상 제거)
            if not detections:
                self._empty_cycles += 1
                expired = [
                    tid for tid, tr in self._tracks.items()
                    if (now - tr["last_seen"]) > self.max_missing_sec or self._empty_cycles >= 1
                ]
                for tid in expired:
                    self._tracks.pop(tid, None)
                return []

            self._empty_cycles = 0

            # 탐지 객체와 활성 트랙 간 그리디 매칭 (IoU + 중심 거리)
            pairs: list[tuple[float, int, int]] = []
            for d_i, det in enumerate(detections):
                dcx, dcy = det["center_x"], det["center_y"]
                for tid, tr in self._tracks.items():
                    iou_val = _iou(det["bbox"], tr["bbox"])
                    tcx, tcy = tr["center_x"], tr["center_y"]
                    box_diag = max(60.0, math.hypot(tr["bbox"][2] - tr["bbox"][0], tr["bbox"][3] - tr["bbox"][1]))
                    dist_norm = math.hypot(dcx - tcx, dcy - tcy) / max(box_diag, diag * 0.18)
                    if iou_val >= self.iou_thr or dist_norm <= self.max_dist_ratio:
                        sim = 0.65 * iou_val + 0.35 * max(0.0, 1.0 - dist_norm)
                        pairs.append((sim, tid, d_i))

            pairs.sort(key=lambda x: x[0], reverse=True)
            matched_tracks: set[int] = set()
            matched_dets: dict[int, int] = {}
            for _, tid, d_i in pairs:
                if tid in matched_tracks or d_i in matched_dets:
                    continue
                matched_tracks.add(tid)
                matched_dets[d_i] = tid

            # 매칭되지 않은 오래된 트랙 제거
            for tid in list(self._tracks.keys()):
                if tid not in matched_tracks and (now - self._tracks[tid]["last_seen"]) > self.max_missing_sec:
                    self._tracks.pop(tid, None)

            smoothed_outputs: list[dict[str, Any]] = []
            for d_i, det in enumerate(detections):
                tid = matched_dets.get(d_i)
                if tid is None:
                    tid = self._next_id
                    self._next_id += 1
                    tr = {
                        "track_id": tid,
                        "first_seen": now,
                        "last_seen": now,
                        "frames_seen": 0,
                        "bbox": det["bbox"],
                        "center_x": det["center_x"],
                        "center_y": det["center_y"],
                        "cond_hist": deque(maxlen=self.win_size),
                        "cls_hist": deque(maxlen=self.win_size),
                        "ema_g_norm": det.get("global_normal_score", 0.0),
                        "ema_g_def": det.get("global_defect_score", 0.0),
                        "ema_l_def": det.get("local_defect_score", 0.0),
                        "recent_defect_hold": 0,
                        "last_damage_regions": [],
                        "session_counted": False,
                        "session_recorded_cond": None,
                    }
                    self._tracks[tid] = tr
                else:
                    tr = self._tracks[tid]

                tr["last_seen"] = now
                tr["frames_seen"] += 1
                # 박스 좌표도 미세 떨림 완화를 위해 가벼운 지수 보간 적용
                if tr["frames_seen"] > 1:
                    tr["bbox"] = [round(0.30 * o + 0.70 * n, 1) for o, n in zip(tr["bbox"], det["bbox"])]
                else:
                    tr["bbox"] = list(det["bbox"])
                tr["center_x"] = round((tr["bbox"][0] + tr["bbox"][2]) / 2.0, 1)
                tr["center_y"] = round((tr["bbox"][1] + tr["bbox"][3]) / 2.0, 1)

                raw_cond = det.get("condition", "UNVERIFIED")
                raw_ccls = det.get("condition_class") or det.get("predicted_class") or det.get("class", "parcel")

                alpha = 0.80 if raw_cond in ("DEFECT", "ERROR") else 0.45
                if "global_normal_score" in det:
                    tr["ema_g_norm"] = round((1 - alpha) * tr["ema_g_norm"] + alpha * det["global_normal_score"], 4)
                    tr["ema_g_def"] = round((1 - alpha) * tr["ema_g_def"] + alpha * det["global_defect_score"], 4)
                    tr["ema_l_def"] = round((1 - alpha) * tr["ema_l_def"] + alpha * det["local_defect_score"], 4)

                # 새로운 손상 발견 시 이전 NORMAL 히스토리를 즉시 비워 결함 은폐를 원천 차단
                if raw_cond == "DEFECT" and self.defect_immediate:
                    tr["cond_hist"].clear()
                    tr["cond_hist"].append("DEFECT")
                    tr["cls_hist"].append(raw_ccls)
                    tr["recent_defect_hold"] = 2
                    tr["last_damage_regions"] = det.get("damage_regions", [])
                    sm_cond = "DEFECT"
                    sm_cls = raw_ccls
                elif raw_cond == "ERROR":
                    sm_cond = "ERROR"
                    sm_cls = raw_ccls
                elif raw_cond == "UNVERIFIED":
                    sm_cond = "UNVERIFIED"
                    sm_cls = raw_ccls
                else:
                    tr["cond_hist"].append(raw_cond)
                    tr["cls_hist"].append(raw_ccls)
                    if tr["recent_defect_hold"] > 0 and raw_cond != "NORMAL":
                        tr["recent_defect_hold"] -= 1
                        sm_cond = "DEFECT"
                        sm_cls = tr["cls_hist"][-1]
                    else:
                        tr["recent_defect_hold"] = max(0, tr["recent_defect_hold"] - 1)
                        cnt = Counter(tr["cond_hist"])
                        if cnt["DEFECT"] >= 2:
                            sm_cond = "DEFECT"
                        elif cnt["NORMAL"] > len(tr["cond_hist"]) // 2 and cnt["DEFECT"] == 0:
                            sm_cond = "NORMAL"
                        else:
                            sm_cond = "REVIEW"
                        sm_cls = Counter(tr["cls_hist"]).most_common(1)[0][0]

                # 세션 기반 검사 통계 업데이트 (동일 객체 중복 카운트 완전 차단!)
                bkey = self._bucket_key(sm_cond)
                req_frames = 1 if sm_cond == "ERROR" else self.min_frames_to_count
                if bkey is not None and tr["frames_seen"] >= req_frames:
                    if not tr["session_counted"]:
                        tr["session_counted"] = True
                        tr["session_recorded_cond"] = sm_cond
                        self.stats["total_inspected"] += 1
                        self.stats[bkey] += 1
                    else:
                        prev_cond = tr["session_recorded_cond"]
                        # 동일 택배를 회전해 더 심각한 상태(예: NORMAL -> DEFECT / REVIEW)가 발견되면 총 검사 수는 유지하고 판정 버킷만 승격
                        if SEVERITY_RANK.get(sm_cond, 0) > SEVERITY_RANK.get(prev_cond, 0):
                            prev_key = self._bucket_key(prev_cond)
                            if prev_key and self.stats[prev_key] > 0:
                                self.stats[prev_key] -= 1
                            self.stats[bkey] += 1
                            tr["session_recorded_cond"] = sm_cond

                out_obj = dict(det)
                out_obj["object_id"] = tid
                out_obj["bbox"] = list(tr["bbox"])
                out_obj["center_x"] = tr["center_x"]
                out_obj["center_y"] = tr["center_y"]
                if "camera_coordinates" in out_obj:
                    cc = dict(out_obj["camera_coordinates"])
                    cc["bbox_xyxy"] = list(tr["bbox"])
                    cc["center_x"] = tr["center_x"]
                    cc["center_y"] = tr["center_y"]
                    out_obj["camera_coordinates"] = cc
                out_obj["condition"] = sm_cond
                out_obj["condition_class"] = sm_cls
                out_obj["predicted_class"] = sm_cls
                if "global_normal_score" in out_obj:
                    out_obj["global_normal_score"] = tr["ema_g_norm"]
                    out_obj["global_defect_score"] = tr["ema_g_def"]
                    out_obj["local_defect_score"] = max(tr["ema_l_def"], det.get("local_defect_score", 0.0) if sm_cond == "DEFECT" else tr["ema_l_def"])
                    out_obj["normal_prob"] = out_obj["global_normal_score"]
                    out_obj["defect_prob"] = round(max(out_obj["global_defect_score"], out_obj["local_defect_score"]), 4)
                if sm_cond == "DEFECT" and not out_obj.get("damage_regions") and tr["last_damage_regions"]:
                    out_obj["damage_regions"] = tr["last_damage_regions"]
                out_obj["session_frames"] = tr["frames_seen"]
                smoothed_outputs.append(out_obj)

            smoothed_outputs.sort(key=lambda o: o["object_id"])
            return smoothed_outputs

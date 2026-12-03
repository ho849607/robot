"""ParcelVision V3.1 — Stage-3 국소 손상 분석 및 Global+Local 결함 민감 앙상블 모듈 (local_damage_analyzer.py).

핵심 역할:
  1. 탐지된 택배 Bounding Box 내부에서 배경(나무 책상/바닥)과 개인정보 마스킹(단색 회색 블록)을 분리하여
     실제 가시 택배 표면(visible_parcel_mask)을 추출한다.
  2. 필수 9개 국소 영역(4대 모서리, 상/하 중앙, 좌/우 접합부, 중앙) + 추가 슬라이딩 윈도우 영역을 생성하고,
     회전된 3D 상자의 실제 외곽 모서리·접합부로 크롭을 적응형 정렬한다.
  3. 배경만 포함된 크롭 및 마스킹 영역은 UNANALYZED로 분리하여 절대 정상(초록) 영역으로 표시하지 않는다.
  4. 단일 배치 CLIP 국소 패치 추론 + 가시 전경 내부 구조적 CV 단서(구멍/접합부 벌어짐/모서리 꺾임·주름 밀도,
     단 인쇄 문자·정상 테이프·자연 비닐 주름은 억제)를 결합해 국소 손상 점수를 산출한다.
  5. 중복 검출된 손상 후보 영역을 병합(NMS/Union)하고 `suspected_damage_region` (`verified: false`)으로 출력한다.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np
from box_orientation import assess_box_pose, find_box_label


CANONICAL_9_SPECS = [
    # (location_id, ko_name, rx_center, ry_center, rw_ratio, rh_ratio, role)
    ("top_left_corner", "좌상단 모서리", 0.18, 0.18, 0.36, 0.36, "corner"),
    ("top_center", "상단 중앙", 0.50, 0.18, 0.38, 0.34, "edge"),
    ("top_right_corner", "우상단 모서리", 0.82, 0.18, 0.36, 0.36, "corner"),
    ("left_seam", "좌측 접합부", 0.18, 0.50, 0.34, 0.38, "seam"),
    ("center", "중앙 영역", 0.50, 0.50, 0.40, 0.40, "surface"),
    ("right_seam", "우측 접합부", 0.82, 0.50, 0.34, 0.38, "seam"),
    ("bottom_left_corner", "좌하단 모서리", 0.18, 0.82, 0.36, 0.36, "corner"),
    ("bottom_center", "하단 중앙", 0.50, 0.82, 0.38, 0.36, "seam"),
    ("bottom_right_corner", "우하단 모서리", 0.82, 0.82, 0.36, 0.36, "corner"),
]

SLIDING_SPECS = [
    ("sliding_upper_left", "내부 좌상 슬라이딩", 0.35, 0.35, 0.36, 0.36, "interior"),
    ("sliding_upper_right", "내부 우상 슬라이딩", 0.65, 0.35, 0.36, 0.36, "interior"),
    ("sliding_lower_left", "내부 좌하 슬라이딩", 0.35, 0.65, 0.36, 0.36, "interior"),
    ("sliding_lower_right", "내부 우하 슬라이딩", 0.65, 0.65, 0.36, 0.36, "interior"),
]

LOCATION_KO = {loc: ko for loc, ko, *_ in (CANONICAL_9_SPECS + SLIDING_SPECS)}


def _box_iou_and_iomin(a: list[float], b: list[float]) -> tuple[float, float]:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0, 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter), inter / min(aa, ab)


def detect_solid_pii_mask(bgr_roi: np.ndarray, known_mask_rects_local: list[list[int]] | None = None) -> np.ndarray:
    """ROI 내부의 단색 개인정보 마스킹 블록(솔리드 회색 직사각형)을 자동 검출하여 uint8(0/1) 마스크 반환."""
    rh, rw = bgr_roi.shape[:2]
    mask = np.zeros((rh, rw), dtype=np.uint8)
    if known_mask_rects_local:
        for rx1, ry1, rx2, ry2 in known_mask_rects_local:
            cx1, cy1 = max(0, rx1), max(0, ry1)
            cx2, cy2 = min(rw, rx2), min(rh, ry2)
            if cx2 > cx1 and cy2 > cy1:
                mask[cy1:cy2, cx1:cx2] = 1

    # 이미지 자체에서도 무질감 단색 회색 블록(예: v2/masked 업로드본)을 자동 검출
    if rh >= 32 and rw >= 32:
        k = np.ones((5, 5), np.uint8)
        dil = cv2.dilate(bgr_roi, k)
        ero = cv2.erode(bgr_roi, k)
        span = np.max(dil.astype(np.int16) - ero.astype(np.int16), axis=2)
        ch_spread = np.max(bgr_roi, axis=2).astype(np.int16) - np.min(bgr_roi, axis=2).astype(np.int16)
        flat_gray = ((span <= 4) & (ch_spread <= 10) & (bgr_roi[:, :, 1] >= 95) & (bgr_roi[:, :, 1] <= 165)).astype(np.uint8)
        flat_gray = cv2.morphologyEx(flat_gray, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(flat_gray, connectivity=8)
        min_area = max(900, int(rh * rw * 0.02))
        for i in range(1, num_lbl):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw_i = int(stats[i, cv2.CC_STAT_WIDTH])
            bh_i = int(stats[i, cv2.CC_STAT_HEIGHT])
            rect_fill = area / max(1.0, float(bw_i * bh_i))
            if area >= min_area and rect_fill >= 0.72 and bw_i >= 24 and bh_i >= 24:
                mask[lbl == i] = 1
    return mask


def segment_parcel_in_bbox(
    frame_bgr: np.ndarray,
    bbox_xyxy: list[float],
    known_mask_rects: list[list[float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """전체 프레임과 bbox로부터 (roi_bgr, parcel_silhouette_mask[0/1], pii_mask[0/1]) 추출."""
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1, y1 = max(0, min(fw - 2, x1)), max(0, min(fh - 2, y1))
    x2, y2 = max(x1 + 2, min(fw, x2)), max(y1 + 2, min(fh, y2))
    roi = frame_bgr[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    local_rects = []
    if known_mask_rects:
        for mr in known_mask_rects:
            if len(mr) == 4:
                local_rects.append([int(round(mr[0])) - x1, int(round(mr[1])) - y1,
                                    int(round(mr[2])) - x1, int(round(mr[3])) - y1])
    pii_mask = detect_solid_pii_mask(roi, local_rects)

    # 작업대(나무 책상 등) 배경 색상 분포를 bbox 바깥 테두리 링에서 추정
    pad = max(12, int(min(rw, rh) * 0.12))
    ox1, oy1 = max(0, x1 - pad), max(0, y1 - pad)
    ox2, oy2 = min(fw, x2 + pad), min(fh, y2 + pad)
    outer_lab = cv2.cvtColor(cv2.GaussianBlur(frame_bgr[oy1:oy2, ox1:ox2], (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ring_mask = np.ones(outer_lab.shape[:2], dtype=bool)
    ring_mask[(y1 - oy1):(y2 - oy1), (x1 - ox1):(x2 - ox1)] = False
    bg_pixels = outer_lab[ring_mask]

    if bg_pixels.shape[0] < 80:
        # bbox가 프레임 전체를 채운 초근접 촬영인 경우: 전체 ROI를 택배 전경으로 간주
        silhouette = np.ones((rh, rw), dtype=np.uint8)
        return roi, silhouette, pii_mask

    # 배경 대표 색상(중앙값) 대비 색차( 특히 a, b 색차 강조로 황토색 나무 책상과 회갈색 골판지/회색 비닐 분리 )
    bg_med = np.median(bg_pixels, axis=0)
    roi_s = 240.0 / max(rh, rw, 1)
    if roi_s < 1.0:
        sm_w, sm_h = max(32, int(round(rw * roi_s))), max(32, int(round(rh * roi_s)))
        roi_sm = cv2.resize(roi, (sm_w, sm_h), interpolation=cv2.INTER_AREA)
    else:
        roi_sm = roi
        sm_h, sm_w = rh, rw

    lab_sm = cv2.cvtColor(cv2.GaussianBlur(roi_sm, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.abs(lab_sm - bg_med)
    score_map = 0.30 * diff[:, :, 0] + 1.55 * diff[:, :, 1] + 1.55 * diff[:, :, 2]

    # 배경 자체 분산 대비 임계값 산정
    bg_diff = np.abs(bg_pixels - bg_med)
    bg_scores = 0.30 * bg_diff[:, 0] + 1.55 * bg_diff[:, 1] + 1.55 * bg_diff[:, 2]
    thr = max(7.5, float(np.percentile(bg_scores, 86)) * 1.08)
    fg_sm = (score_map >= thr).astype(np.uint8)

    # PII 마스크 영역은 택배 위에 칠해진 것이므로 실루엣 내부로 포함
    pii_sm = cv2.resize(pii_mask, (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)
    fg_sm = np.maximum(fg_sm, pii_sm)
    fg_sm = cv2.morphologyEx(fg_sm, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    fg_sm = cv2.morphologyEx(fg_sm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    # 중심 코어(25%~75%)와 겹치는 주 연결 성분만 선택하고 외곽 홀 채움
    num_l, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_sm, connectivity=8)
    core = np.zeros_like(fg_sm)
    core[int(sm_h * 0.22):int(sm_h * 0.78), int(sm_w * 0.22):int(sm_w * 0.78)] = 1
    keep = np.zeros_like(fg_sm)
    for i in range(1, num_l):
        comp = (lbl == i).astype(np.uint8)
        if int(np.sum(comp & core)) > 0 and stats[i, cv2.CC_STAT_AREA] >= int(sm_h * sm_w * 0.05):
            keep = np.maximum(keep, comp)

    if int(keep.sum()) < int(sm_h * sm_w * 0.18):
        # 나무 책상과 골판지 색상이 매우 유사한 조명 조건 폴백: 중심 타원 + 에지 컨벡스헐
        gray_sm = cv2.cvtColor(roi_sm, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_sm, 35, 110)
        # 가장자리 4% 제외
        b_m = max(2, int(min(sm_h, sm_w) * 0.04))
        edges[:b_m, :] = 0
        edges[-b_m:, :] = 0
        edges[:, :b_m] = 0
        edges[:, -b_m:] = 0
        ys, xs = np.where(edges > 0)
        if len(xs) >= 25:
            pts = np.stack([xs, ys], axis=1).astype(np.int32)
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(keep, hull, 1)
        if int(keep.sum()) < int(sm_h * sm_w * 0.25):
            keep[:, :] = 1

    # 내부 구멍 채우기 (컨투어 fill)
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(keep)
    if cnts:
        cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
    else:
        filled = keep

    silhouette = cv2.resize(filled, (rw, rh), interpolation=cv2.INTER_NEAREST)
    return roi, silhouette, pii_mask


def build_local_regions(
    bbox_xyxy: list[float],
    silhouette_mask: np.ndarray,
    pii_mask: np.ndarray,
    cfg_local: dict[str, Any],
) -> list[dict[str, Any]]:
    """필수 9개 영역 + 슬라이딩 윈도우 생성 및 회전 상자 전경 적응형 정렬."""
    bx1, by1, bx2, by2 = bbox_xyxy
    rh, rw = silhouette_mask.shape[:2]
    vis_fg = (silhouette_mask > 0) & (pii_mask == 0)

    min_fg_ratio = float(cfg_local.get("min_parcel_foreground_ratio", 0.40))
    max_pii_ratio = float(cfg_local.get("max_region_pii_mask_ratio", 0.30))
    specs = list(CANONICAL_9_SPECS)
    if cfg_local.get("enable_sliding_windows", True) and min(rw, rh) >= 140:
        specs.extend(SLIDING_SPECS)

    fy, fx = np.where(silhouette_mask > 0)
    has_fg_pts = len(fx) >= 20

    regions: list[dict[str, Any]] = []
    for loc_id, ko_name, rxc, ryc, rwr, rhr, role in specs:
        cw = max(24, int(round(rw * rwr)))
        ch = max(24, int(round(rh * rhr)))
        cx = int(round(rw * rxc))
        cy = int(round(rh * ryc))

        lx1 = max(0, min(rw - cw, cx - cw // 2))
        ly1 = max(0, min(rh - ch, cy - ch // 2))
        lx2, ly2 = lx1 + cw, ly1 + ch

        sil_ratio = float(silhouette_mask[ly1:ly2, lx1:lx2].mean())
        # 회전된 상자(예: 45도 배치)로 인해 모서리 그리드가 빈 책상을 가리키면 실제 상자 실루엣 외곽 정점으로 스냅
        if sil_ratio < 0.52 and has_fg_pts and role in ("corner", "seam", "edge"):
            dx_w = (rxc - 0.5) * 2.0
            dy_w = (ryc - 0.5) * 2.0
            proj = (fx / max(1.0, float(rw))) * dx_w + (fy / max(1.0, float(rh))) * dy_w
            top_k = max(10, len(proj) // 18)
            idx_top = np.argpartition(proj, -top_k)[-top_k:]
            anchor_x = int(round(float(np.median(fx[idx_top]))))
            anchor_y = int(round(float(np.median(fy[idx_top]))))
            # 앵커에서 상자 중심 쪽으로 약간 안쪽 이동하여 배경 비중을 줄이고 실제 모서리 면을 포함
            inward_x = int(round(anchor_x * 0.82 + (rw * 0.5) * 0.18))
            inward_y = int(round(anchor_y * 0.82 + (rh * 0.5) * 0.18))
            lx1 = max(0, min(rw - cw, inward_x - cw // 2))
            ly1 = max(0, min(rh - ch, inward_y - ch // 2))
            lx2, ly2 = lx1 + cw, ly1 + ch

        pii_ratio = float(pii_mask[ly1:ly2, lx1:lx2].mean())
        fg_ratio = float(vis_fg[ly1:ly2, lx1:lx2].mean())

        abs_bbox = [
            round(bx1 + lx1, 1),
            round(by1 + ly1, 1),
            round(bx1 + lx2, 1),
            round(by1 + ly2, 1),
        ]
        if pii_ratio >= max_pii_ratio:
            status = "UNANALYZED"
            skip_reason = "PII_MASKED"
        elif fg_ratio < min_fg_ratio:
            status = "UNANALYZED"
            skip_reason = "BACKGROUND_EXCLUDED"
        else:
            status = "PENDING"
            skip_reason = None

        regions.append({
            "location": loc_id,
            "location_ko": ko_name,
            "role": role,
            "local_xyxy": [lx1, ly1, lx2, ly2],
            "bbox": abs_bbox,
            "foreground_ratio": round(fg_ratio, 3),
            "pii_mask_ratio": round(pii_ratio, 3),
            "status": status,
            "skip_reason": skip_reason,
        })
    return regions


def compute_structural_cv_cues(
    crop_bgr: np.ndarray,
    crop_vis_fg: np.ndarray,
    crop_pii: np.ndarray,
    parcel_kind: str,
    role: str,
) -> dict[str, float]:
    """택배 가시 표면 내부에서만 작동하는 구조적 손상 단서(구멍/접합부 틈/모서리 주름·함몰) 계산.

    오탐 방지 설계:
      - 나무 책상 틈새(배경)와 회색 PII 마스크 경계는 침식(erosion) 마스크로 완전 배제
      - 선명한 인쇄 로고 문자('at:room' 등 다수의 소형 고대비 획 성분)는 인쇄 패턴으로 인식해 감산
      - 비닐 소포(bag)의 완만한 광택·주름은 억제하고 실제 파열 암부 구멍만 반영
    """
    ch, cw = crop_bgr.shape[:2]
    if ch < 20 or cw < 20:
        return {"hole_tear_cue": 0.0, "seam_gap_cue": 0.0, "dent_crease_cue": 0.0, "print_like_ratio": 0.0}

    # 경계 계단 현상 제거를 위해 가시 전경을 안쪽으로 살짝 침식, PII 마스크는 바깥으로 팽창해 제외
    er_k = max(3, int(min(ch, cw) * 0.04)) | 1
    safe_fg = cv2.erode(crop_vis_fg.astype(np.uint8), np.ones((er_k, er_k), np.uint8))
    if crop_pii.any():
        pii_dil = cv2.dilate(crop_pii.astype(np.uint8), np.ones((9, 9), np.uint8))
        safe_fg = safe_fg & (1 - pii_dil)

    fg_cnt = int(safe_fg.sum())
    if fg_cnt < 120:
        return {"hole_tear_cue": 0.0, "seam_gap_cue": 0.0, "dent_crease_cue": 0.0, "print_like_ratio": 0.0}

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg_vals = gray[safe_fg > 0]
    med_lum = float(np.median(fg_vals))
    p10_lum = float(np.percentile(fg_vals, 10))
    iqr_lum = max(8.0, float(np.percentile(fg_vals, 75) - np.percentile(fg_vals, 25)))

    # 1) 어두운 틈새·구멍(Cavity / Seam Gap) 분석 vs 인쇄 문자(Printed Logo/Text) 구분
    dark_thr = min(med_lum * 0.56, med_lum - 1.9 * iqr_lum, 78.0)
    dark_mask = ((gray < dark_thr) & (safe_fg > 0)).astype(np.uint8)

    # 국소 배경 대비 급격한 암부(구멍·벌어진 틈새) 검출 (Black-hat 형태학 연산)
    bh_k = max(9, (int(min(ch, cw) * 0.11) | 1))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((bh_k, bh_k), np.uint8))
    deep_dark = ((blackhat > max(28.0, med_lum * 0.26)) & (gray < med_lum * 0.68) & (safe_fg > 0)).astype(np.uint8)
    comb_dark = np.maximum(dark_mask, deep_dark)

    num_d, lbl_d, stats_d, _ = cv2.connectedComponentsWithStats(comb_dark, connectivity=8)
    hole_score = 0.0
    seam_gap_score = 0.0
    small_glyph_count = 0
    crop_area = float(ch * cw)

    # 인쇄 로고('at:room' 등)는 비슷한 높이의 날카로운 소형 흑색 글자 여러 개가 나란히 존재함
    for i in range(1, num_d):
        area = int(stats_d[i, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        bw_i = int(stats_d[i, cv2.CC_STAT_WIDTH])
        bh_i = int(stats_d[i, cv2.CC_STAT_HEIGHT])
        aspect = max(bw_i, bh_i) / max(1.0, float(min(bw_i, bh_i)))
        fill = area / max(1.0, float(bw_i * bh_i))
        comp_vals = gray[lbl_d == i]
        comp_min = float(comp_vals.min())

        # 전형적인 인쇄 글자 획 특징: 면적이 작고(0.05%~1.6%), 종횡비가 과도하게 길지 않으며 균일하게 매우 진함
        if (0.0004 * crop_area <= area <= 0.018 * crop_area) and aspect < 4.2 and fill > 0.22:
            small_glyph_count += 1

    is_printed_text = small_glyph_count >= 3

    for i in range(1, num_d):
        area = int(stats_d[i, cv2.CC_STAT_AREA])
        if area < max(16, int(crop_area * 0.0007)):
            continue
        bw_i = int(stats_d[i, cv2.CC_STAT_WIDTH])
        bh_i = int(stats_d[i, cv2.CC_STAT_HEIGHT])
        aspect = max(bw_i, bh_i) / max(1.0, float(min(bw_i, bh_i)))
        span_ratio = max(bw_i / float(cw), bh_i / float(ch))

        if is_printed_text and area < int(crop_area * 0.025) and aspect < 4.8:
            continue

        # 가늘고 길게 벌어진 접합부 틈새(Seam Opening): 종횡비가 크고 크롭 길이를 상당 부분 가로지름
        if aspect >= 4.2 and span_ratio >= 0.26:
            seam_gap_score = max(seam_gap_score, min(1.0, (span_ratio - 0.18) * 1.45))
        # 불규칙한 파공/구멍(Tear/Puncture): 주변 거친 섬유질 에지를 동반한 암부 공동
        elif area >= max(28, int(crop_area * 0.0014)):
            comp_m = (lbl_d == i).astype(np.uint8)
            ring = cv2.dilate(comp_m, np.ones((9, 9), np.uint8)) - comp_m
            ring = ring & safe_fg
            if int(ring.sum()) >= 15:
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                ring_grad = float(np.mean(np.hypot(gx, gy)[ring > 0]))
                darkness = max(0.0, (med_lum - float(gray[comp_m > 0].mean())) / max(med_lum, 40.0))
                if darkness >= 0.35 and ring_grad >= 18.0:
                    hole_score = max(hole_score, min(1.0, darkness * 0.85 + min(0.4, (area / crop_area) * 18.0)))

    # 2) 모서리 눌림·함몰 주름(Dent / Corner Compression) 분석 (비닐 소포는 자연 주름이 있으므로 제외)
    dent_score = 0.0
    if parcel_kind == "box":
        # 넓은 조도 굴곡(함몰 음영) + 다방향 구겨짐 에지 엔트로피 측정 (직선 1방향 정상 접힘선/테이프와 구분!)
        blur_s = cv2.GaussianBlur(gray, (5, 5), 0)
        blur_l = cv2.GaussianBlur(gray, (31, 31), 0)
        shade_resid = np.abs(blur_s - blur_l)
        # 인쇄 글자 영역은 마스킹 후 음영 굴곡만 평가
        non_dark = (safe_fg > 0) & (gray >= max(dark_thr, p10_lum * 0.85))
        if int(non_dark.sum()) >= 100:
            gx = cv2.Sobel(blur_s, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(blur_s, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            strong_e = non_dark & (mag >= max(16.0, float(np.percentile(mag[non_dark], 82))))
            if int(strong_e.sum()) >= 30:
                ang = (np.rad2deg(np.arctan2(gy[strong_e], gx[strong_e])) + 180.0) % 180.0
                hist, _ = np.histogram(ang, bins=9, range=(0.0, 180.0))
                probs = hist / max(1.0, float(hist.sum()))
                # 정상 직선 모서리/테이프는 1~2개 방향에 집중(낮은 엔트로피), 구겨진 모서리는 다방향 분산(높은 엔트로피)
                entropy = -float(np.sum([p * np.log(p + 1e-9) for p in probs if p > 0])) / np.log(9.0)
                shade_p90 = float(np.percentile(shade_resid[non_dark], 92))
                if entropy >= 0.78 and shade_p90 >= 9.5 and not is_printed_text:
                    role_boost = 1.15 if role in ("corner", "seam") else 0.95
                    dent_score = min(1.0, ((entropy - 0.72) * 1.45 + (shade_p90 - 8.5) * 0.032) * role_boost)

    return {
        "hole_tear_cue": round(float(hole_score), 4),
        "seam_gap_cue": round(float(seam_gap_score), 4),
        "dent_crease_cue": round(float(dent_score), 4),
        "print_like_ratio": 1.0 if is_printed_text else 0.0,
    }


def merge_damage_candidates(
    candidates: list[dict[str, Any]],
    iou_thr: float = 0.30,
    iomin_thr: float = 0.55,
) -> list[dict[str, Any]]:
    """중복 검출된 인접/중첩 손상 후보 영역을 점수 가중 병합하여 깔끔한 후보 목록 생성."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: c["score"], reverse=True)
    merged: list[dict[str, Any]] = []
    for cand in ordered:
        absorbed = False
        for m in merged:
            iou, iomin = _box_iou_and_iomin(cand["bbox"], m["bbox"])
            if iou >= iou_thr or iomin >= iomin_thr:
                # 같은 손상 부위가 그리드와 슬라이딩 윈도우에서 중복 잡힌 경우: 더 높은 점수와 핵심 영역 유지 + 위치 병기
                w1, w2 = m["score"], cand["score"] * 0.65
                tot = w1 + w2
                m["bbox"] = [
                    round((m["bbox"][k] * w1 + cand["bbox"][k] * w2) / tot, 1)
                    for k in range(4)
                ]
                if cand["location"] not in m.get("merged_locations", [m["location"]]):
                    m.setdefault("merged_locations", [m["location"]]).append(cand["location"])
                if cand["score"] > m["score"]:
                    m["score"] = cand["score"]
                    m["type"] = cand["type"]
                    m["label"] = cand["label"]
                absorbed = True
                break
        if not absorbed:
            cp = dict(cand)
            cp["merged_locations"] = [cand["location"]]
            merged.append(cp)
    return merged


def evaluate_parcels_three_stage(
    frame_bgr: np.ndarray,
    raw_detections: list[dict[str, Any]],
    analyzer: Any,
    known_mask_rects_per_obj: list[list[list[float]]] | None = None,
    is_fallback_bbox: bool = False,
    fast_live: bool = False,
) -> list[dict[str, Any]]:
    """탐지된 모든 택배에 대해 Stage-2(전역) + Stage-3(국소) 배치 추론 및 판정 정책을 일괄 수행."""
    if not raw_detections:
        return []

    policy = analyzer.policy
    q_cfg = policy["image_quality_and_visibility"]
    g_cfg = policy["stage2_global"]
    l_cfg = dict(policy["stage3_local"])
    if fast_live:
        # Keep all nine canonical corners/edges/surface patches; omit redundant sliding windows.
        l_cfg["enable_sliding_windows"] = False

    fh, fw = frame_bgr.shape[:2]

    # 모델 미로드/오류 시 절대 NORMAL로 폴백하지 않고 즉시 ERROR 반환
    if not analyzer.available:
        err_objs = []
        for det in raw_detections:
            err_objs.append({
                **det,
                "condition": "ERROR",
                "condition_class": "MODEL_ERROR",
                "condition_verified": False,
                "global_normal_score": 0.0,
                "global_defect_score": 0.0,
                "local_defect_score": 0.0,
                "damage_regions": [],
                "analyzed_regions": [],
                "decision_reasons": [f"상태 판별 모델 로드 실패: {analyzer.error or 'UNKNOWN_ERROR'}"],
                "condition_error": analyzer.error or "STAGE2_MODEL_UNAVAILABLE",
            })
        return err_objs

    # 1) 모든 객체의 전역 크롭 + 가시 국소 크롭을 한 번에 수집하여 단일 GPU/MPS/CPU 배치 추론 수행
    batch_crops: list[np.ndarray] = []
    batch_preserve_full: list[bool] = []
    obj_plans: list[dict[str, Any]] = []

    for idx, det in enumerate(raw_detections):
        bbox = det["bbox"]
        known_m = known_mask_rects_per_obj[idx] if (known_mask_rects_per_obj and idx < len(known_mask_rects_per_obj)) else None
        roi, silhouette, pii_mask = segment_parcel_in_bbox(frame_bgr, bbox, known_m)
        rh, rw = roi.shape[:2]

        # 전역 크롭 (약간의 여유 패딩 포함)
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        px, py = int((x2 - x1) * 0.04), int((y2 - y1) * 0.04)
        g_crop = frame_bgr[max(0, y1 - py):min(fh, y2 + py), max(0, x1 - px):min(fw, x2 + px)]
        if g_crop.size == 0:
            g_crop = roi if roi.size > 0 else frame_bgr
        g_crop_idx = len(batch_crops)
        batch_crops.append(g_crop)
        batch_preserve_full.append(False)

        # 국소 영역 분할
        regions = build_local_regions(bbox, silhouette, pii_mask, l_cfg)
        local_crop_indices: dict[int, int] = {}
        for r_i, reg in enumerate(regions):
            if reg["status"] == "PENDING":
                lx1, ly1, lx2, ly2 = reg["local_xyxy"]
                l_crop = roi[ly1:ly2, lx1:lx2]
                if l_crop.size > 0:
                    local_crop_indices[r_i] = len(batch_crops)
                    batch_crops.append(l_crop)
                    batch_preserve_full.append(True)
                else:
                    reg["status"] = "UNANALYZED"
                    reg["skip_reason"] = "EMPTY_CROP"

        # 품질 지표 계산 (가시 전경 내부 기준)
        vis_fg = (silhouette > 0) & (pii_mask == 0)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.size > 0 else np.zeros((10, 10), dtype=np.uint8)
        blur_var = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
        mean_bright = float(gray_roi[vis_fg].mean()) if int(vis_fg.sum()) > 50 else float(gray_roi.mean())
        sil_area = max(1, int(silhouette.sum()))
        pii_box_ratio = float(pii_mask.sum()) / float(max(sil_area, rh * rw * 0.5))
        margin = int(q_cfg["edge_truncation_margin_px"])
        trunc_sides = int(x1 <= margin) + int(y1 <= margin) + int(x2 >= fw - margin) + int(y2 >= fh - margin)

        obj_plans.append({
            "det": det,
            "roi": roi,
            "silhouette": silhouette,
            "pii_mask": pii_mask,
            "vis_fg": vis_fg,
            "g_crop_idx": g_crop_idx,
            "regions": regions,
            "local_crop_indices": local_crop_indices,
            "quality": {
                "short_side_px": min(rw, rh),
                "blur_laplacian_var": round(blur_var, 1),
                "mean_brightness": round(mean_bright, 1),
                "pii_mask_ratio": round(min(1.0, pii_box_ratio), 3),
                "truncated_sides": trunc_sides,
            },
        })

    try:
        all_emb = analyzer.encode_crops_batch(batch_crops, batch_preserve_full)
    except Exception as e:
        return [{
            **p["det"],
            "condition": "ERROR",
            "condition_class": "INFERENCE_ERROR",
            "condition_verified": False,
            "global_normal_score": 0.0,
            "global_defect_score": 0.0,
            "local_defect_score": 0.0,
            "damage_regions": [],
            "analyzed_regions": [],
            "decision_reasons": [f"추론 중 예외 발생: {e.__class__.__name__}: {e}"],
            "condition_error": f"{e.__class__.__name__}: {e}",
        } for p in obj_plans]

    # 전역 임베딩 일괄 점수화
    g_indices = [p["g_crop_idx"] for p in obj_plans]
    g_scores = analyzer.score_global_from_emb(all_emb[g_indices])
    presence_scores = analyzer.score_presence_from_emb(all_emb[g_indices]) if fast_live else [None] * len(g_indices)

    # Stage-2 damage classes do not encode which face the shipping label is on.
    box_indices = [i for i, sc in enumerate(g_scores) if sc["parcel_kind"] == "box"]
    pose_results: dict[int, tuple[str, str, dict]] = {}
    for i in box_indices:
        try:
            plan = obj_plans[i]
            pose_results[i] = assess_box_pose(plan["roi"], plan["pii_mask"], policy["box_orientation"])
        except Exception as e:
            pose_results[i] = ("ERROR", "unknown", {"reason": e.__class__.__name__})

    clip_w = float(l_cfg["clip_local_weight"])
    cv_w = float(l_cfg["cv_structural_weight"])

    enriched_objects: list[dict[str, Any]] = []
    for obj_i, (p, g_sc) in enumerate(zip(obj_plans, g_scores)):
        det = p["det"]
        presence = presence_scores[obj_i]
        if fast_live and (presence is None or not np.isfinite(presence) or presence < 0.80):
            continue
        kind = g_sc["parcel_kind"]  # 'box' or 'bag'
        p5 = g_sc["class_probs"]
        g_norm = g_sc["global_normal_score"]
        g_def = g_sc["global_defect_score"]
        qual = p["quality"]
        roi = p["roi"]
        vis_fg = p["vis_fg"]
        pii_mask = p["pii_mask"]
        label_mask = np.zeros_like(pii_mask)
        if kind == "box":
            label_rect = find_box_label(roi, policy["box_orientation"])
            if label_rect:
                lx1, ly1, lx2, ly2 = label_rect
                label_mask[ly1:ly2, lx1:lx2] = 1
        regions = p["regions"]
        loc_map = p["local_crop_indices"]

        # 객체 종류(box vs bag)에 맞춰 국소 패치 CLIP 점수 산출
        ordered_r_idx = sorted(loc_map.keys())
        loc_embs = all_emb[[loc_map[ri] for ri in ordered_r_idx]] if ordered_r_idx else all_emb[:0]
        if kind == "box":
            clip_loc_list = analyzer.score_local_box_from_emb(loc_embs)
            norm_max_thr = float(l_cfg["box_local_normal_max_score"])
            unc_min_thr = float(l_cfg["box_local_uncertain_min_score"])
            dmg_min_thr = float(l_cfg["box_local_damage_min_score"])
            strong_loc_thr = float(l_cfg["box_local_strong_defect_score"])
        else:
            clip_loc_list = analyzer.score_local_bag_from_emb(loc_embs)
            norm_max_thr = float(l_cfg["bag_local_normal_max_score"])
            unc_min_thr = float(l_cfg["bag_local_uncertain_min_score"])
            dmg_min_thr = float(l_cfg["bag_local_damage_min_score"])
            strong_loc_thr = float(l_cfg["bag_local_strong_defect_score"])

        raw_damage_cands: list[dict[str, Any]] = []
        uncertain_regions: list[dict[str, Any]] = []
        analyzed_count = 0
        max_local_defect = 0.0

        for ri, cl_probs in zip(ordered_r_idx, clip_loc_list):
            reg = regions[ri]
            lx1, ly1, lx2, ly2 = reg["local_xyxy"]
            c_bgr = roi[ly1:ly2, lx1:lx2]
            # Barcode/text on white paper is not a tear or cavity.
            c_fg = vis_fg[ly1:ly2, lx1:lx2] & (label_mask[ly1:ly2, lx1:lx2] == 0)
            c_pii = pii_mask[ly1:ly2, lx1:lx2]
            cv_cues = compute_structural_cv_cues(c_bgr, c_fg, c_pii, kind, reg["role"])

            if kind == "box":
                p_corner = cl_probs.get("corner_damage", 0.0)
                p_dent = cl_probs.get("dent_damage", 0.0)
                p_seam = cl_probs.get("seam_damage", 0.0)
                p_tear = cl_probs.get("tear_damage", 0.0)
                p_print = cl_probs.get("normal_print_or_label", 0.0)
                p_tape = cl_probs.get("normal_tape_or_fold", 0.0)
                clip_def = p_corner + p_dent + p_seam + p_tear

                # 인쇄 문자('at:room' 등) 또는 깔끔한 테이프 영역이 우세하고 실제 구멍 단서가 없으면 오탐 감쇄
                if (p_print >= 0.34 or cv_cues["print_like_ratio"] > 0.5) and cv_cues["hole_tear_cue"] < 0.45:
                    clip_def *= 0.55
                if p_tape >= 0.42 and cv_cues["seam_gap_cue"] < 0.30 and cv_cues["hole_tear_cue"] < 0.30:
                    clip_def *= 0.72

                cv_max = max(cv_cues["hole_tear_cue"], cv_cues["seam_gap_cue"], cv_cues["dent_crease_cue"])
                # CLIP과 구조적 CV 단서의 결함 민감 앙상블 (단독 강한 파공/틈새도 놓치지 않도록 보정)
                loc_score = max(
                    clip_w * clip_def + cv_w * cv_max,
                    0.82 * clip_def if clip_def >= 0.58 else 0.0,
                    0.76 * cv_cues["hole_tear_cue"] + 0.24 * clip_def if cv_cues["hole_tear_cue"] >= 0.52 else 0.0,
                    0.72 * cv_cues["seam_gap_cue"] + 0.28 * clip_def if cv_cues["seam_gap_cue"] >= 0.52 else 0.0,
                )
                loc_score = round(min(0.99, float(loc_score)), 4)

                # A clean local CLIP patch plus moderate CV edges usually
                # describes tape, text or a box outline, not a torn surface.
                # Preserve a very strong structural cavity as a defect cue.
                if cl_probs.get("normal_clean_cardboard", 0.0) >= 0.80 and clip_def <= 0.12 and cv_max < 0.80:
                    loc_score = min(loc_score, 0.33)

                # 세부 손상 유형 및 표시 라벨 결정
                tear_strength = p_tear + 0.65 * cv_cues["hole_tear_cue"]
                seam_strength = p_seam + 0.65 * cv_cues["seam_gap_cue"]
                corner_strength = p_corner + (0.45 * cv_cues["dent_crease_cue"] if reg["role"] == "corner" else 0.0)
                dent_strength = p_dent + 0.45 * cv_cues["dent_crease_cue"]

                best_kind = max(
                    [("TEAR", "box_tear", tear_strength),
                     ("SEAM DAMAGE", "box_dent", seam_strength),
                     ("CORNER DAMAGE", "box_dent", corner_strength),
                     ("DENT", "box_dent", dent_strength)],
                    key=lambda x: x[2],
                )
                dmg_label, dmg_cls = best_kind[0], best_kind[1]
            else:
                p_btear = cl_probs.get("bag_tear_damage", 0.0)
                # 비닐 자연 주름 오탐 방지: 구멍(hole_tear_cue) 단서와 CLIP 파열 점수만 결합
                loc_score = max(
                    0.70 * p_btear + 0.30 * cv_cues["hole_tear_cue"],
                    0.85 * p_btear if p_btear >= 0.62 else 0.0,
                    0.78 * cv_cues["hole_tear_cue"] + 0.22 * p_btear if cv_cues["hole_tear_cue"] >= 0.58 else 0.0,
                )
                loc_score = round(min(0.99, float(loc_score)), 4)
                dmg_label, dmg_cls = "TEAR", "bag_tear"

            analyzed_count += 1
            max_local_defect = max(max_local_defect, loc_score)
            reg["score"] = loc_score
            reg["normal_score"] = round(1.0 - loc_score, 4)
            reg["cv_cues"] = cv_cues

            if loc_score >= dmg_min_thr:
                reg["status"] = "DAMAGE_CANDIDATE"
                reg["damage_type"] = dmg_cls
                reg["damage_label"] = dmg_label
                raw_damage_cands.append({
                    "type": dmg_cls,
                    "label": dmg_label,
                    "region_kind": "suspected_damage_region",
                    "location": reg["location"],
                    "location_ko": reg["location_ko"],
                    "bbox": list(reg["bbox"]),
                    "score": loc_score,
                    "verified": False,
                })
            elif loc_score >= unc_min_thr:
                reg["status"] = "UNCERTAIN"
                reg["damage_type"] = dmg_cls
                reg["damage_label"] = "SUSPECTED DAMAGE"
                uncertain_regions.append({
                    "type": dmg_cls,
                    "label": "SUSPECTED DAMAGE",
                    "region_kind": "uncertain_region",
                    "location": reg["location"],
                    "location_ko": reg["location_ko"],
                    "bbox": list(reg["bbox"]),
                    "score": loc_score,
                    "verified": False,
                })
            else:
                reg["status"] = "NORMAL_REGION"
                reg["damage_type"] = None
                reg["damage_label"] = "NORMAL"

        # 중복 손상 후보 병합
        damage_regions = merge_damage_candidates(
            raw_damage_cands,
            iou_thr=float(l_cfg["merge_iou_threshold"]),
            iomin_thr=float(l_cfg["merge_iomin_threshold"]),
        )

        # ---------------- Stage 2 + Stage 3 최종 판정 정책 (Section 4) ----------------
        reasons: list[str] = []
        quality_flags: list[str] = []
        if qual["short_side_px"] < int(q_cfg["min_box_short_side_px"]):
            quality_flags.append(f"해상도 부족(단변 {qual['short_side_px']}px < {q_cfg['min_box_short_side_px']}px)")
        if qual["blur_laplacian_var"] < float(q_cfg["min_blur_laplacian_var"]):
            quality_flags.append(f"흐림 감지(선명도 {qual['blur_laplacian_var']} < {q_cfg['min_blur_laplacian_var']})")
        if qual["mean_brightness"] < float(q_cfg["min_mean_brightness"]) or qual["mean_brightness"] > float(q_cfg["max_mean_brightness"]):
            quality_flags.append(f"조명 불량(평균 밝기 {qual['mean_brightness']})")
        if qual["pii_mask_ratio"] > float(q_cfg["max_pii_mask_ratio_for_normal"]):
            quality_flags.append(f"개인정보 마스킹 가림({qual['pii_mask_ratio']*100:.1f}% > {q_cfg['max_pii_mask_ratio_for_normal']*100:.0f}%)")
        if qual["truncated_sides"] > int(q_cfg["max_edge_truncation_sides_for_normal"]):
            quality_flags.append(f"화면 경계 잘림({qual['truncated_sides']}면)")
        min_req_reg = int(q_cfg["min_analyzed_regions_for_box_normal"] if kind == "box" else q_cfg["min_analyzed_regions_for_bag_normal"])
        if analyzed_count < min_req_reg:
            quality_flags.append(f"가시 국소 분석 영역 부족({analyzed_count}개 < {min_req_reg}개)")
        if is_fallback_bbox and not bool(policy["stage1_detector"]["allow_normal_on_fallback_bbox"]):
            quality_flags.append("1단계 YOLO 직접 탐지 대신 근접 전경 폴백 사용")

        if kind == "box":
            g_dent = p5["box_dent"]
            g_tear = p5["box_tear"]
            g_defect_cand = (
                g_dent >= float(g_cfg["box_dent_candidate_min"])
                or g_tear >= float(g_cfg["box_tear_candidate_min"])
                or (g_dent + g_tear) >= float(g_cfg["box_defect_sum_candidate_min"])
            )
            g_strong_def = (g_dent + g_tear) >= float(g_cfg["box_global_strong_defect_min"])
            l_strong_def = max_local_defect >= strong_loc_thr
            l_multi_def = len(damage_regions) >= int(l_cfg["box_min_damage_regions_for_multi_defect"])
            l_corrob = max_local_defect >= float(l_cfg["box_local_corroborate_global_min"]) and (len(damage_regions) >= 1 or len(uncertain_regions) >= 1)

            if g_strong_def or l_strong_def or l_multi_def or (g_defect_cand and l_corrob):
                condition = "DEFECT"
                # 대표 불량 클래스 산정 (찢어짐 후보 존재 또는 전역 tear 우세 시 box_tear, 그 외 box_dent)
                has_tear_reg = any(r["type"] == "box_tear" and r["score"] >= dmg_min_thr for r in damage_regions)
                cond_cls = "box_tear" if (has_tear_reg or g_tear > g_dent + 0.06) else "box_dent"
                if damage_regions:
                    locs_txt = ", ".join(f"{r['location_ko']}({r['label']} {r['score']:.2f})" for r in damage_regions[:3])
                    reasons.append(f"국소 손상 후보 감지: {locs_txt}")
                if g_defect_cand:
                    reasons.append(f"전역 외관 손상 점수 상승(dent {g_dent:.2f}, tear {g_tear:.2f}, 합계 {g_def:.2f})")
            elif (
                g_norm >= float(g_cfg["box_normal_min_score"])
                and g_def <= float(g_cfg["box_defect_sum_max_for_normal"])
                and max_local_defect <= norm_max_thr
                and len(damage_regions) == 0
                and len(uncertain_regions) == 0
                and len(quality_flags) == 0
            ):
                condition = "NORMAL"
                cond_cls = "box_normal"
                reasons.append(
                    f"전역 정상({g_norm:.2f} >= 0.90), 전역 불량합({g_def:.2f} <= 0.10), "
                    f"가시 {analyzed_count}개 국소 영역 모두 허용 기준 이하(최대 {max_local_defect:.2f})"
                )
            else:
                condition = "REVIEW"
                # 검토 필요 시 우세 경향 클래스 기록
                if damage_regions:
                    cond_cls = damage_regions[0]["type"]
                    reasons.append(
                        f"전역 외관은 정상 쪽({g_norm:.2f})이나 국소 손상 후보({damage_regions[0]['location_ko']} {damage_regions[0]['score']:.2f})와 충돌 — 육안 확인 필요"
                    )
                elif g_defect_cand and not l_corrob:
                    cond_cls = "box_dent" if g_dent >= g_tear else "box_tear"
                    reasons.append(
                        f"전역 손상 후보 점수({g_def:.2f})가 높으나 국소 손상 근거({max_local_defect:.2f})가 미약하여 자동 불량 확정 보류"
                    )
                else:
                    cond_cls = "box_normal"
                    if g_norm < float(g_cfg["box_normal_min_score"]) or g_def > float(g_cfg["box_defect_sum_max_for_normal"]):
                        reasons.append(f"전역 정상 기준 미달(box_normal {g_norm:.2f} < 0.90 또는 불량합 {g_def:.2f} > 0.10)")
                    if uncertain_regions:
                        u_txt = ", ".join(f"{u['location_ko']}({u['score']:.2f})" for u in uncertain_regions[:2])
                        reasons.append(f"불확실한 국소 변형 의심 영역 존재: {u_txt}")
                for qf in quality_flags:
                    reasons.append(f"품질/가시성 제한으로 정상 확정 보류: {qf}")

            appearance_condition, appearance_class = condition, cond_cls
            pose_state, pose, pose_metrics = pose_results[obj_i]
            if pose == "top_label_not_visible" and quality_flags:
                pose_state, pose = "REVIEW", "unknown"
                pose_metrics = {"reason": "insufficient_visibility"}
            if not policy["box_orientation"].get("enabled", True):
                pose_state, pose, pose_metrics = "NOT_APPLICABLE", "not_applicable", {}
            if pose_state == "ERROR":
                condition, cond_cls = "ERROR", "ORIENTATION_INFERENCE_ERROR"
                reasons.append("상자 방향 분석 실패: 정상 판정 차단")
            elif pose_state == "DEFECT":
                if condition != "DEFECT":
                    condition, cond_cls = "DEFECT", "box_orientation"
                reasons.append("상자 운송장 위치 불량: " + ("옆면 운송장" if pose == "side_label" else "윗면 운송장 미확인"))
            elif pose_state not in ("UPRIGHT", "NOT_APPLICABLE") and condition == "NORMAL":
                condition, cond_cls = "REVIEW", "box_orientation"
                reasons.append("상자 방향 확인 불가: 라벨이 보이더라도 정상 판정 보류")
        else:
            # 비닐 소포(Bag) 전용 판정 정책
            g_btear = p5["bag_tear"]
            g_defect_cand = g_btear >= float(g_cfg["bag_tear_candidate_min"])
            g_strong_def = g_btear >= float(g_cfg["bag_global_strong_defect_min"])
            l_strong_def = max_local_defect >= strong_loc_thr
            if g_strong_def or l_strong_def or (g_defect_cand and len(damage_regions) >= 1):
                condition = "DEFECT"
                cond_cls = "bag_tear"
                if damage_regions:
                    locs_txt = ", ".join(f"{r['location_ko']}({r['score']:.2f})" for r in damage_regions[:2])
                    reasons.append(f"비닐 파열 의심 영역 감지: {locs_txt}")
                if g_defect_cand:
                    reasons.append(f"전역 비닐 파열 점수 상승(bag_tear {g_btear:.2f})")
            elif (
                g_norm >= float(g_cfg["bag_normal_min_score"])
                and g_btear <= float(g_cfg["bag_tear_max_for_normal"])
                and max_local_defect <= norm_max_thr
                and len(damage_regions) == 0
                and len(quality_flags) == 0
            ):
                condition = "NORMAL"
                cond_cls = "bag_normal"
                reasons.append(f"전역 비닐 정상({g_norm:.2f}) 및 가시 {analyzed_count}개 국소 영역 파열 징후 없음(자연 주름 허용)")
            else:
                condition = "REVIEW"
                cond_cls = "bag_tear" if (damage_regions or g_defect_cand) else "bag_normal"
                if damage_regions or uncertain_regions:
                    reasons.append(f"비닐 국소 불확실 영역(최대 {max_local_defect:.2f}) 존재 — 육안 확인 필요")
                if g_norm < float(g_cfg["bag_normal_min_score"]):
                    reasons.append(f"전역 비닐 정상 점수 경계({g_norm:.2f})")
                for qf in quality_flags:
                    reasons.append(f"품질/가시성 제한: {qf}")

        if kind != "box":
            appearance_condition, appearance_class = condition, cond_cls
        defect_reasons = []
        if appearance_condition == "DEFECT":
            defect_reasons.append(appearance_class)
        if kind == "box" and pose_state == "DEFECT":
            defect_reasons.append("box_orientation")

        # 대시보드/시각화용 경량화된 영역 요약 리스트
        region_summaries = []
        for r in regions:
            region_summaries.append({
                "location": r["location"],
                "location_ko": r["location_ko"],
                "role": r["role"],
                "bbox": r["bbox"],
                "status": r["status"],
                "score": r.get("score"),
                "damage_type": r.get("damage_type"),
                "damage_label": r.get("damage_label"),
                "foreground_ratio": r["foreground_ratio"],
                "pii_mask_ratio": r["pii_mask_ratio"],
                "skip_reason": r["skip_reason"],
            })

        # 로봇팔 연동 스키마(Section 8) + 기존 호환 필드 모두 포함
        clean_damage_regions = [
            {
                "type": d["type"],
                "label": d["label"],
                "region_kind": "suspected_damage_region",
                "location": d["location"],
                "location_ko": d["location_ko"],
                "bbox": [round(v, 1) for v in d["bbox"]],
                "score": round(float(d["score"]), 4),
                "verified": False,
            }
            for d in damage_regions
        ]

        enriched_objects.append({
            **det,
            "class": "parcel",  # Section 8 로봇 JSON 기본 객체 클래스 유지
            "condition": condition,
            "condition_class": cond_cls,
            "predicted_class": cond_cls,
            "appearance_condition": appearance_condition,
            "appearance_class": appearance_class,
            "defect_reasons": defect_reasons,
            "orientation": pose if kind == "box" else "not_applicable",
            "orientation_state": pose_state if kind == "box" else "not_applicable",
            "orientation_metrics": pose_metrics if kind == "box" else {},
            "parcel_kind": kind,
            "condition_verified": False,
            "inspection_profile": "live_9_regions" if fast_live else "full_regions",
            "parcel_presence_score": float(presence) if presence is not None else None,
            "global_normal_score": round(g_norm, 4),
            "global_defect_score": round(g_def, 4),
            "local_defect_score": round(max_local_defect, 4),
            "normal_prob": round(g_norm, 4),
            "defect_prob": round(max(g_def, max_local_defect), 4),
            "condition_confidence": round(g_norm if condition == "NORMAL" else max(g_def, max_local_defect), 4),
            "class_probs": p5,
            "damage_regions": clean_damage_regions,
            "uncertain_regions": uncertain_regions,
            "analyzed_regions": region_summaries,
            "analyzed_region_count": analyzed_count,
            "quality_metrics": qual,
            "decision_reasons": reasons,
            "single_view_only": True,
            "single_view_notice": "단일 시점 영상 기준 판정 (비가시 뒷면·바닥면 상태 미포함)",
            "condition_source": "v3.1_global_local_hybrid_experimental",
            "condition_error": pose_metrics.get("reason") if kind == "box" and pose_state == "ERROR" else None,
            "robot_ready": False,
        })

    return enriched_objects

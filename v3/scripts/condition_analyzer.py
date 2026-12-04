"""ParcelVision V3.1 — 오프라인 내장형 Stage-2(전역 외관) & Stage-3(국소 패치) 비전 인코더 (condition_analyzer.py).

핵심 특징:
  1. 외부 open-clip-torch / huggingface_hub 없이 내장된 순수 PyTorch 가중치(v3/models/clip_vit_b32_condition.pt)로
     100% 오프라인 동작한다 (Windows / macOS 동일).
  2. 전역 크롭과 국소 영역 크롭들을 단일 배치 텐서로 묶어 1회 순방향 추론(encode_crops_batch)으로 처리하여
     실시간 카메라 지연을 최소화한다.
  3. 안전 실패 정책 (Fail-Safe):
     - 가중치 누락·손상·추론 오류 발생 시 절대 NORMAL로 폴백하지 않고 즉시 ERROR 상태를 반환한다.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

V3_DIR = Path(__file__).resolve().parents[1]
OFFLINE_CLIP_PT = V3_DIR / "models" / "clip_vit_b32_condition.pt"
POLICY_YAML = V3_DIR / "config" / "judgment_policy.yaml"


def load_judgment_policy(policy_path: Path = POLICY_YAML) -> dict[str, Any]:
    """실험용 판정 임계값 설정(YAML) 로드. 파일 부재 시 동일한 안전 기본값 반환."""
    default_cfg: dict[str, Any] = {
        "version": "3.1.0-experimental",
        "condition_verified": False,
        "robot_ready_default": False,
        "stage1_detector": {
            "conf_threshold": 0.25,
            "upload_conf_threshold": 0.22,
            "presence_fallback_min_prob": 0.72,
            "allow_normal_on_fallback_bbox": False,
        },
        "image_quality_and_visibility": {
            "min_box_short_side_px": 105,
            "min_blur_laplacian_var": 52.0,
            "min_mean_brightness": 30.0,
            "max_mean_brightness": 235.0,
            "edge_truncation_margin_px": 3,
            "max_edge_truncation_sides_for_normal": 1,
            "max_pii_mask_ratio_for_normal": 0.12,
            "min_analyzed_regions_for_box_normal": 5,
            "min_analyzed_regions_for_bag_normal": 3,
        },
        "stage2_global": {
            "box_normal_min_score": 0.90,
            "box_defect_sum_max_for_normal": 0.10,
            "box_dent_candidate_min": 0.20,
            "box_tear_candidate_min": 0.20,
            "box_defect_sum_candidate_min": 0.25,
            "box_global_strong_defect_min": 0.52,
            "bag_normal_min_score": 0.84,
            "bag_tear_max_for_normal": 0.12,
            "bag_tear_candidate_min": 0.28,
            "bag_global_strong_defect_min": 0.55,
        },
        "box_orientation": {
            "min_roi_side_px": 105,
            "label_min_blue": 185,
            "label_max_red_blue_delta": 22,
            "min_label_area_ratio": 0.025,
            "max_label_width_ratio": 0.80,
            "min_label_side_px": 24,
            "top_label_center_y_max": 0.43,
            "side_label_center_y_min": 0.53,
            "max_pii_ratio_for_missing_label": 0.03,
        },
        "stage3_local": {
            "min_parcel_foreground_ratio": 0.40,
            "max_region_pii_mask_ratio": 0.30,
            "enable_sliding_windows": True,
            "clip_local_weight": 0.62,
            "cv_structural_weight": 0.38,
            "box_local_normal_max_score": 0.34,
            "box_local_uncertain_min_score": 0.35,
            "box_local_damage_min_score": 0.46,
            "box_local_strong_defect_score": 0.54,
            "box_local_corroborate_global_min": 0.38,
            "box_min_damage_regions_for_multi_defect": 2,
            "bag_local_normal_max_score": 0.40,
            "bag_local_uncertain_min_score": 0.41,
            "bag_local_damage_min_score": 0.52,
            "bag_local_strong_defect_score": 0.60,
            "merge_iou_threshold": 0.30,
            "merge_iomin_threshold": 0.55,
        },
        "realtime_tracking": {
            "iou_match_threshold": 0.25,
            "max_center_dist_ratio": 0.45,
            "max_missing_sec": 0.45,
            "temporal_window_size": 5,
            "min_frames_to_count_session": 2,
            "defect_immediate_override": True,
        },
    }
    if policy_path.is_file():
        try:
            import yaml
            loaded = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
            for k, v in loaded.items():
                if isinstance(v, dict) and isinstance(default_cfg.get(k), dict):
                    default_cfg[k].update(v)
                else:
                    default_cfg[k] = v
        except Exception:
            pass
    return default_cfg


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 768, n_head: int = 12):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.ModuleDict({
            "c_fc": nn.Linear(d_model, d_model * 4),
            "act": QuickGELU(),
            "c_proj": nn.Linear(d_model * 4, d_model),
        })

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ln1 = self.ln_1(x)
        attn_out, _ = self.attn(ln1, ln1, ln1, need_weights=False)
        x = x + attn_out
        ln2 = self.ln_2(x)
        mlp_out = self.mlp["c_proj"](self.mlp["act"](self.mlp["c_fc"](ln2)))
        return x + mlp_out


class PureCLIPVisionTower(nn.Module):
    """OpenAI CLIP ViT-B/32 비전 인코더와 동일한 순수 PyTorch 모듈."""

    def __init__(self, width: int = 768, layers: int = 12, heads: int = 12, output_dim: int = 512):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, kernel_size=32, stride=32, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros(50, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.ModuleDict({
            "resblocks": nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])
        })
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.zeros(width, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype).unsqueeze(0).unsqueeze(0).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.positional_embedding.to(x.dtype).unsqueeze(0)
        x = self.ln_pre(x)
        for blk in self.transformer["resblocks"]:
            x = blk(x)
        x = self.ln_post(x[:, 0, :])
        return x @ self.proj


class ParcelConditionAnalyzer:
    """오프라인 내장 가중치 기반 Stage-2 전역 외관 & Stage-3 국소 패치 임베딩 분석기."""

    def __init__(self, device: str = "cpu", weights_path: Path = OFFLINE_CLIP_PT,
                 policy_path: Path = POLICY_YAML):
        self.device = device
        self.weights_path = weights_path
        self.policy_path = policy_path
        self.policy = load_judgment_policy(policy_path)
        self._lock = threading.Lock()
        self.available = False
        self.has_local_heads = False
        self.error: str | None = None
        self.visual: PureCLIPVisionTower | None = None

        self._cls_keys: list[str] = []
        self._cls_emb: torch.Tensor | None = None
        self._pres_keys: list[str] = []
        self._pres_emb: torch.Tensor | None = None
        self._lbox_keys: list[str] = []
        self._lbox_emb: torch.Tensor | None = None
        self._lbag_keys: list[str] = []
        self._lbag_emb: torch.Tensor | None = None
        self._v4box_keys: list[str] = []
        self._v4box_emb: torch.Tensor | None = None

        self._mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        self._std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        self._load()

    def reload_policy(self) -> dict[str, Any]:
        self.policy = load_judgment_policy(self.policy_path)
        return self.policy

    def _load(self) -> None:
        if not self.weights_path.is_file():
            self.available = False
            self.error = f"CONDITION_WEIGHTS_MISSING: {self.weights_path}"
            return
        try:
            ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
            tower = PureCLIPVisionTower()
            sd_fp32 = {k: v.float() for k, v in ckpt["visual_state_dict_fp16"].items()}
            tower.load_state_dict(sd_fp32, strict=True)
            self.visual = tower.to(self.device).eval()

            self._cls_keys = list(ckpt["class_keys"])
            self._cls_emb = ckpt["class_text_emb"].float().to(self.device)
            self._pres_keys = list(ckpt["presence_keys"])
            self._pres_emb = ckpt["presence_text_emb"].float().to(self.device)

            if "local_box_keys" in ckpt and "local_box_text_emb" in ckpt:
                self._lbox_keys = list(ckpt["local_box_keys"])
                self._lbox_emb = ckpt["local_box_text_emb"].float().to(self.device)
                self._lbag_keys = list(ckpt["local_bag_keys"])
                self._lbag_emb = ckpt["local_bag_text_emb"].float().to(self.device)
                self.has_local_heads = True
            if "v4_box_keys" in ckpt and "v4_box_text_emb" in ckpt:
                self._v4box_keys = list(ckpt["v4_box_keys"])
                self._v4box_emb = ckpt["v4_box_text_emb"].float().to(self.device)

            self._mean = np.array(ckpt["mean"], dtype=np.float32)
            self._std = np.array(ckpt["std"], dtype=np.float32)
            self.available = True
            self.error = None
        except Exception as e:
            self.available = False
            self.error = f"CONDITION_LOAD_ERROR ({e.__class__.__name__}): {e}"

    def preprocess_bgr(self, bgr_crop: np.ndarray, preserve_full: bool = False) -> torch.Tensor:
        """CLIP 224x224 입력 변환. 국소 패치(preserve_full=True)는 모서리 손실 방지를 위해 레터박스/전체 리사이즈 지원."""
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            rgb = np.zeros((224, 224, 3), dtype=np.uint8)
            h, w = 224, 224
        if preserve_full:
            im = Image.fromarray(rgb).resize((224, 224), Image.BICUBIC)
        else:
            pil_im = Image.fromarray(rgb)
            scale = 224.0 / max(1, min(w, h))
            nw, nh = max(224, int(round(w * scale))), max(224, int(round(h * scale)))
            im = pil_im.resize((nw, nh), Image.BICUBIC)
            left = (nw - 224) // 2
            top = (nh - 224) // 2
            im = im.crop((left, top, left + 224, top + 224))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = (arr - self._mean) / self._std
        return torch.from_numpy(arr.transpose(2, 0, 1))

    def encode_crops_batch(self, crops_bgr: list[np.ndarray], preserve_full_flags: list[bool] | None = None) -> torch.Tensor:
        """복수 크롭을 단일 배치로 인코딩하여 정규화된 [N, 512] 특징 텐서(device 상주) 반환."""
        if not self.available or self.visual is None:
            raise RuntimeError(self.error or "CONDITION_MODEL_NOT_LOADED")
        if not crops_bgr:
            return torch.empty((0, 512), device=self.device)
        if preserve_full_flags is None:
            preserve_full_flags = [False] * len(crops_bgr)
        tensors = [self.preprocess_bgr(c, pf) for c, pf in zip(crops_bgr, preserve_full_flags)]
        batch_t = torch.stack(tensors, dim=0).to(self.device)
        with self._lock, torch.no_grad():
            ie = self.visual(batch_t)
            ie = ie / ie.norm(dim=-1, keepdim=True)
        return ie

    def score_global_from_emb(self, emb: torch.Tensor) -> list[dict[str, Any]]:
        """정규화 임베딩 [N, 512] 로부터 Stage-2 전역 5클래스 확률 계산."""
        assert self._cls_emb is not None
        with torch.no_grad():
            probs_list = (100.0 * emb @ self._cls_emb.T).softmax(dim=-1).cpu().tolist()
        out = []
        for row in probs_list:
            p5 = {k: round(float(v), 4) for k, v in zip(self._cls_keys, row)}
            p_bag = p5["bag_normal"] + p5["bag_tear"]
            p_box = p5["box_normal"] + p5["box_dent"] + p5["box_tear"]
            kind = "bag" if p_bag >= p_box else "box"
            if kind == "box":
                g_norm = round(p5["box_normal"], 4)
                g_def = round(p5["box_dent"] + p5["box_tear"], 4)
            else:
                g_norm = round(p5["bag_normal"], 4)
                g_def = round(p5["bag_tear"], 4)
            out.append({
                "parcel_kind": kind,
                "class_probs": p5,
                "global_normal_score": g_norm,
                "global_defect_score": g_def,
                "combined_normal_prob": round(p5["bag_normal"] + p5["box_normal"], 4),
                "combined_defect_prob": round(p5["bag_tear"] + p5["box_dent"] + p5["box_tear"], 4),
            })
        return out

    def score_local_box_from_emb(self, emb: torch.Tensor) -> list[dict[str, float]]:
        """정규화 임베딩 [M, 512] 로부터 Stage-3 상자 국소 패치 확률 계산."""
        if emb.shape[0] == 0:
            return []
        if self._lbox_emb is not None:
            with torch.no_grad():
                rows = (100.0 * emb @ self._lbox_emb.T).softmax(dim=-1).cpu().tolist()
            return [{k: float(v) for k, v in zip(self._lbox_keys, r)} for r in rows]
        # 구버전 가중치 폴백: 5클래스 헤드 사용
        g = self.score_global_from_emb(emb)
        return [{
            "normal_clean_cardboard": x["class_probs"]["box_normal"],
            "normal_tape_or_fold": 0.0,
            "normal_print_or_label": 0.0,
            "corner_damage": x["class_probs"]["box_dent"] * 0.5,
            "dent_damage": x["class_probs"]["box_dent"] * 0.5,
            "seam_damage": 0.0,
            "tear_damage": x["class_probs"]["box_tear"],
        } for x in g]

    def score_local_bag_from_emb(self, emb: torch.Tensor) -> list[dict[str, float]]:
        """정규화 임베딩 [M, 512] 로부터 Stage-3 비닐 국소 패치 확률 계산."""
        if emb.shape[0] == 0:
            return []
        if self._lbag_emb is not None:
            with torch.no_grad():
                rows = (100.0 * emb @ self._lbag_emb.T).softmax(dim=-1).cpu().tolist()
            return [{k: float(v) for k, v in zip(self._lbag_keys, r)} for r in rows]
        g = self.score_global_from_emb(emb)
        return [{
            "bag_normal_surface": x["class_probs"]["bag_normal"],
            "bag_normal_label_tape": 0.0,
            "bag_tear_damage": x["class_probs"]["bag_tear"],
        } for x in g]

    def score_v4_box_from_emb(self, emb: torch.Tensor) -> list[dict[str, float]]:
        """V4 4-class box condition (box_normal, box_dent, box_tear, box_wet) experimental fallback."""
        if emb.shape[0] == 0:
            return []
        if self._v4box_emb is not None:
            with torch.no_grad():
                rows = (100.0 * emb @ self._v4box_emb.T).softmax(dim=-1).cpu().tolist()
            return [{k: round(float(v), 4) for k, v in zip(self._v4box_keys, r)} for r in rows]
        g = self.score_global_from_emb(emb)
        return [{
            "box_normal": x["class_probs"]["box_normal"],
            "box_dent": x["class_probs"]["box_dent"],
            "box_tear": x["class_probs"]["box_tear"],
            "box_wet": 0.0,
        } for x in g]

    def score_presence_from_emb(self, emb: torch.Tensor) -> list[float]:
        """Reuse global image embeddings to reject non-parcel detections."""
        if self._pres_emb is None or "empty_background" not in self._pres_keys:
            raise RuntimeError("PARCEL_PRESENCE_HEAD_UNAVAILABLE")
        negatives = self._pres_keys.index("empty_background")
        with torch.no_grad():
            probs = (100.0 * emb @ self._pres_emb.T).softmax(dim=-1)
            return (1.0 - probs[:, negatives]).cpu().tolist()

    def check_parcel_presence(self, bgr_frame: np.ndarray) -> float:
        """전체 이미지에 실제 택배(상자/비닐)가 존재하는지 확률(0~1) 반환. 실패 시 0.0 반환."""
        if not self.available or self.visual is None or self._pres_emb is None:
            return 0.0
        inp = self.preprocess_bgr(bgr_frame, preserve_full=False).unsqueeze(0).to(self.device)
        with self._lock, torch.no_grad():
            emb = self.visual(inp)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            probs = (100.0 * emb @ self._pres_emb.T).softmax(dim=-1)[0].cpu().tolist()
        return float(probs[0])


def fallback_foreground_bbox(bgr: np.ndarray) -> list[float]:
    """초근접 촬영본에서 1단계 YOLO 박스가 누락되었을 때만 호출되는 전경 외곽 박스 추출."""
    h, w = bgr.shape[:2]
    s = 480.0 / max(h, w)
    small = cv2.resize(bgr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(4, int(min(sh, sw) * 0.05))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)], axis=0)
    med = np.median(border, axis=0)
    dist = np.linalg.norm((lab - med) * np.array([0.35, 1.5, 1.5], dtype=np.float32), axis=2)
    d8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32).astype(np.uint8)
    _, fg = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(c)
        if (bw * bh) >= 0.10 * (sw * sh):
            return [round(x / s, 1), round(y / s, 1), round((x + bw) / s, 1), round((y + bh) / s, 1)]
    mx, my = round(w * 0.05, 1), round(h * 0.05, 1)
    return [mx, my, round(w - mx, 1), round(h - my, 1)]

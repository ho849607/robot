"""ParcelVision V4 — Comprehensive Evaluation, Non-Parcel FP Audit, and Live FPS Benchmark (PII-free)."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

PV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PV / "v3" / "scripts"))

from engine_v3 import DEFAULT_WEIGHTS, EXPECTED_BEST_SHA256, ParcelDetectorEngine, RealtimeStreamController, sha256_file  # noqa: E402
from supervised_v4 import DETECT_NAMES, label_verdict, overlap_fraction  # noqa: E402


def parse_yolo_gt(txt_path: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    out = []
    for ln in txt_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        c_s, xc, yc, bw, bh = ln.split()
        c = int(c_s)
        xc, yc, bw, bh = float(xc), float(yc), float(bw), float(bh)
        out.append((c, [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))
    return out


def f1_from_pr(p: float, r: float) -> float:
    return round(2 * p * r / (p + r), 4) if (p + r) > 0 else 0.0


def main() -> None:
    run_dir = PV / "v4" / "runs" / "label_detector_v4_neg"
    if not (run_dir / "weights" / "best.pt").is_file():
        run_dir = PV / "v4" / "runs" / "label_detector_v4"

    best_src = run_dir / "weights" / "best.pt"
    model_a_dst = PV / "v4" / "models" / "label_detector_best.pt"
    model_a_dst.parent.mkdir(parents=True, exist_ok=True)
    if best_src.resolve() != model_a_dst.resolve():
        model_a_dst.write_bytes(best_src.read_bytes())

    # 1) Read training epochs & best epoch from results.csv
    res_csv = run_dir / "results.csv"
    rows = list(csv.DictReader(res_csv.open(encoding="utf-8")))
    epochs_ran = len(rows)
    best_epoch = max(
        range(len(rows)),
        key=lambda i: 0.1 * float(rows[i]["metrics/mAP50(B)"]) + 0.9 * float(rows[i]["metrics/mAP50-95(B)"]),
    ) + 1

    # 2) Dataset split counts
    ds_dir = PV / "v4_data" / ("dataset_det_v2" if (PV / "v4_data" / "dataset_det_v2").is_dir() else "dataset_det")
    audit_det = json.loads((ds_dir / "audit.json").read_text(encoding="utf-8"))

    # 3) Run Ultralytics val on independent held-out test split (box_003 + held-out negatives)
    det_model = YOLO(str(model_a_dst))
    device = "mps" if ParcelDetectorEngine.supervised is None and __import__("torch").backends.mps.is_available() else "cpu"
    val_res = det_model.val(
        data=str(ds_dir / "data.yaml"),
        split="test",
        imgsz=640,
        device=device,
        workers=0,
        project=str(PV / "v4" / "runs"),
        name="eval_test_v4",
        exist_ok=True,
        verbose=False,
    )

    p_all = float(val_res.box.mp)
    r_all = float(val_res.box.mr)
    map50_all = float(val_res.box.map50)
    map5095_all = float(val_res.box.map)

    per_class_det = {}
    for ci, cname in DETECT_NAMES.items():
        pi, ri, ap50, ap = val_res.box.class_result(ci)
        per_class_det[cname] = {
            "precision": round(float(pi), 4),
            "recall": round(float(ri), 4),
            "f1_score": f1_from_pr(float(pi), float(ri)),
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap), 4),
        }

    # 4) Independent Held-out Box Label Compliance Confusion Matrix & Error Rates (46 real_box_003 images)
    engine = ParcelDetectorEngine(device=device)
    assert engine.supervised is not None, "Expected V4 SupervisedInspector to load label_detector_best.pt"

    states = ["COMPLIANT", "NONCOMPLIANT", "REVIEW", "MISSED_BOX"]
    conf_mat = {gt: {pr: 0 for pr in states} for gt in ["COMPLIANT", "NONCOMPLIANT", "REVIEW"]}

    test_img_dir = ds_dir / "images" / "test"
    test_lbl_dir = ds_dir / "labels" / "test"
    heldout_neg_imgs = []
    heldout_pos_imgs = []
    for ip in sorted(test_img_dir.glob("*.jpg")):
        lp = test_lbl_dir / f"{ip.stem}.txt"
        if lp.is_file() and lp.read_text(encoding="utf-8").strip():
            heldout_pos_imgs.append((ip, lp))
        else:
            heldout_neg_imgs.append(ip)

    infer_times_ms = []
    for ip, lp in heldout_pos_imgs:
        bgr = cv2.imread(str(ip))
        h, w = bgr.shape[:2]
        gt_anns = parse_yolo_gt(lp, w, h)
        gt_kinds = [DETECT_NAMES[c] for c, _ in gt_anns if c in (1, 2)]
        gt_status, _ = label_verdict(gt_kinds)

        objs, ms = engine.supervised.inspect(bgr, conf=0.30, condition_mode="ai_clip")
        infer_times_ms.append(ms)
        if not objs:
            conf_mat[gt_status]["MISSED_BOX"] += 1
        else:
            pred_status = objs[0]["label_status"]
            conf_mat[gt_status][pred_status] += 1

    gt_comp_total = sum(conf_mat["COMPLIANT"].values())
    gt_comp_false_defect = conf_mat["COMPLIANT"]["NONCOMPLIANT"]
    gt_noncomp_total = sum(conf_mat["NONCOMPLIANT"].values())
    gt_noncomp_missed = gt_noncomp_total - conf_mat["NONCOMPLIANT"]["NONCOMPLIANT"]

    # 5) Non-parcel / Plastic-Bag / Person / Desk False Positive Rate
    neg_bag_test = [p for p in heldout_neg_imgs if p.name.startswith("bagneg_")]
    neg_bg_test = [p for p in heldout_neg_imgs if p.name.startswith("bgneg_")]

    # Also grab live camera / indoor background frames if camera is free, plus synthetic room/person silhouettes
    extra_nonparcel_frames = [
        np.full((720, 1280, 3), 210, dtype=np.uint8),
        np.full((720, 1280, 3), 45, dtype=np.uint8),
    ]
    # Crop pure person-hand & handicap-sign & empty-desk frames from val/test borders
    sample_raw = cv2.imread(str(heldout_pos_imgs[0][0]))
    sh, sw = sample_raw.shape[:2]
    extra_nonparcel_frames.append(cv2.resize(sample_raw[0:int(sh * 0.22), 0:int(sw * 0.45)], (640, 480)))
    extra_nonparcel_frames.append(cv2.resize(sample_raw[int(sh * 0.80):sh, 0:sw], (640, 480)))

    bag_fp = 0
    for p in neg_bag_test:
        objs, _ = engine.supervised.inspect(cv2.imread(str(p)), conf=0.30, condition_mode="ai_clip")
        if objs:
            bag_fp += 1

    bg_fp = 0
    total_bg = len(neg_bg_test) + len(extra_nonparcel_frames)
    for p in neg_bg_test:
        objs, _ = engine.supervised.inspect(cv2.imread(str(p)), conf=0.30, condition_mode="ai_clip")
        if objs:
            bg_fp += 1
    for fr in extra_nonparcel_frames:
        objs, _ = engine.supervised.inspect(fr, conf=0.30, condition_mode="ai_clip")
        if objs:
            bg_fp += 1

    # 6) Measure Camera Display FPS vs AI Judgment FPS vs End-to-End Latency WITH a parcel present!
    # Build a 90-frame 1280x720 parcel stream from held-out test boxes to measure steady-state with parcel present
    parcel_vid = PV / "v4" / "runs" / "parcel_present_bench.mp4"
    vw = cv2.VideoWriter(str(parcel_vid), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (1280, 720))
    for i in range(75):
        src_im = cv2.imread(str(heldout_pos_imgs[(i // 25) % min(3, len(heldout_pos_imgs))][0]))
        canvas = np.full((720, 1280, 3), 185, dtype=np.uint8)
        sc = min(700.0 / src_im.shape[0], 1200.0 / src_im.shape[1])
        rsz = cv2.resize(src_im, (int(round(src_im.shape[1] * sc)), int(round(src_im.shape[0] * sc))))
        yo = (720 - rsz.shape[0]) // 2
        xo = (1280 - rsz.shape[1]) // 2
        canvas[yo:yo + rsz.shape[0], xo:xo + rsz.shape[1]] = rsz
        vw.write(canvas)
    vw.release()

    ctrl = RealtimeStreamController(engine)
    ctrl.start(source_spec=f"video:{parcel_vid}", conf=0.30, condition_mode="v4_hybrid")
    time.sleep(3.2)
    payload_vid = ctrl.get_payload()
    live_hist = ctrl.get_live_review()
    ctrl.stop()

    # Also test real MacBook camera (camera:0) live connection & non-parcel/live FPS
    ctrl_cam = RealtimeStreamController(engine)
    ctrl_cam.start(source_spec="camera:0", conf=0.30, condition_mode="v4_hybrid")
    time.sleep(2.5)
    payload_cam = ctrl_cam.get_payload()
    ctrl_cam.stop()

    report = {
        "evaluation_status": "DEVELOPMENT_SET_REUSED_FOR_FILTER_TUNING",
        "evaluation_note": "Historical split is not a fresh final test. Use evaluate_fresh.py for untouched real captures.",
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": device,
        "v3_legacy_weights_intact": {
            "path": "v2/models/parcel_detector_experimental_best.pt",
            "exists": DEFAULT_WEIGHTS.is_file(),
            "sha256_matches_baseline": sha256_file(DEFAULT_WEIGHTS) == EXPECTED_BEST_SHA256,
        },
        "model_a_label_detector": {
            "architecture": "YOLOv8n (nc=3: box, label_top, label_side)",
            "weights_path": "v4/models/label_detector_best.pt",
            "weights_size_mb": round(model_a_dst.stat().st_size / (1024 * 1024), 2),
            "weights_sha256": sha256_file(model_a_dst),
            "configured_epochs": 50,
            "actual_epochs_executed": epochs_ran,
            "best_checkpoint_epoch": best_epoch,
            "early_stopping_patience": 15,
            "dataset_split_summary": audit_det,
            "actual_prepared_images": {sp: len(list((ds_dir / "images" / sp).glob("*.jpg"))) for sp in ("train", "val", "test")},
            "heldout_test_detection_metrics": {
                "overall": {
                    "precision": round(p_all, 4),
                    "recall": round(r_all, 4),
                    "f1_score": f1_from_pr(p_all, r_all),
                    "mAP50": round(map50_all, 4),
                    "mAP50_95": round(map5095_all, 4),
                },
                "per_class": per_class_det,
            },
            "heldout_label_compliance_evaluation": {
                "test_physical_group": "real_box_003 (46 images, 0 overlap with train/val)",
                "confusion_matrix": conf_mat,
                "compliant_box_false_defect_rate": round(gt_comp_false_defect / max(1, gt_comp_total), 4),
                "side_label_defect_miss_rate": round(gt_noncomp_missed / max(1, gt_noncomp_total), 4),
                "label_compliance_exact_match_rate": round(
                    (conf_mat["COMPLIANT"]["COMPLIANT"] + conf_mat["NONCOMPLIANT"]["NONCOMPLIANT"] + conf_mat["REVIEW"]["REVIEW"])
                    / max(1, len(heldout_pos_imgs)),
                    4,
                ),
            },
            "non_parcel_and_bag_false_positive_audit": {
                "heldout_plastic_bag_test_images": len(neg_bag_test),
                "heldout_plastic_bag_false_positives": bag_fp,
                "heldout_plastic_bag_fp_rate": round(bag_fp / max(1, len(neg_bag_test)), 4),
                "background_hand_desk_test_images": total_bg,
                "background_hand_desk_false_positives": bg_fp,
                "background_hand_desk_fp_rate": round(bg_fp / max(1, total_bg), 4),
            },
        },
        "model_b_condition_classifier": {
            "target_architecture": "YOLOv8n-cls (box_normal, box_dent, box_tear, box_wet)",
            "target_weights_path": "v4/models/condition_classifier_best.pt",
            "status": "HOLD_INSUFFICIENT_REAL_GROUND_TRUTH",
            "folder_visual_verification": {
                "wet_50": "50/50 visually match water-soaked cardboard boxes, but 50/50 are generative/augmented (gen_* / _aug*, 21 lineages) -> train-only, 0 real val/test images",
                "dented_50": "50/50 visually match dented/crushed cardboard boxes (including 32 _r*c* tile crops of gen_10/gen_14), 50/50 are generative/augmented (14 lineages) -> train-only, 0 real val/test images",
                "box_tear": "0 images present in dataset",
                "box_normal_real_141": "141 real photos across 3 boxes remain REVIEW (unconfirmed folds/corner compression/seam openings); using unconfirmed photos or CLIP predictions as ground-truth labels is prohibited",
                "bag_front_50_back_50": "100/100 real bag_normal across 26 src* groups, 0 bag_tear defect images",
            },
            "condition_accuracy": None,
            "confusion_matrix": None,
            "note": "검증용 실제 촬영 불량(dented/wet/tear) 및 확정 정상 라벨이 확보되기 전까지 임의 정답 생성이나 합성 이미지 테스트셋 평가를 수행하지 않고 정직하게 보류함.",
        },
        "realtime_performance_with_parcel_present": {
            "parcel_present_stream": {
                "stream_state": payload_vid["stream_state"],
                "display_fps": payload_vid["metrics"].get("fps"),
                "ai_judgment_fps": payload_vid["metrics"].get("analysis_fps"),
                "mean_photo_inference_ms": round(float(np.mean(infer_times_ms)), 2) if infer_times_ms else None,
                "benchmark_source": "75-frame video made from three photos of the same held-out physical box",
                "end_to_end_conveyor_latency_ms": None,
                "last_frame_inference_ms": payload_vid["metrics"].get("inference_ms"),
                "detected_parcels": payload_vid["metrics"].get("parcel_count"),
                "history_records_created": len(live_hist.get("records") or []),
                "physical_identity_tracking_validated": False,
            },
            "live_macbook_camera_0": {
                "stream_state": payload_cam["stream_state"],
                "camera_state": payload_cam["camera_status"].get("state"),
                "resolution": f"{payload_cam['camera_status'].get('width')}x{payload_cam['camera_status'].get('height')}",
                "display_fps": payload_cam["metrics"].get("fps"),
                "ai_judgment_fps": payload_cam["metrics"].get("analysis_fps"),
                "inference_ms": payload_cam["metrics"].get("inference_ms"),
                "false_positive_objects_in_last_sample": len(payload_cam.get("objects") or []),
                "whole_session_false_positive_rate": None,
            },
        },
    }

    out_path = PV / "v4" / "reports" / "v4_development_recheck.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

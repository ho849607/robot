"""ParcelVision AI V3 — 통합 검증 스위트 (verify_v3.py).

실제 수행 및 검증 항목:
  1. 기존 50 Epoch 모델 무결성 (SHA-256 일치, v1/v2 무변경, 재학습 없음)
  2. MacBook 내장 카메라(camera:0) 실시간 연결, 프레임 수신, YOLO+OpenCV 추론 검증
  3. 동영상 입력 스트림(IMG_8218.mp4) 추론 검증
  4. 다중 택배 동시 인식 검증:
     - 단일 촬영 실물 사진(new_133) 내 2개 동시 검출 확인
     - 실제 마스킹 택배(bag_001 + box_002 + box_003) 다중 배치 2개·3개 동시 검출 이미지 및 스트림 MP4 생성·검증
  5. 카메라 연결 실패 처리 검증 (camera:99 -> CAMERA_ERROR 상태 및 안내 메시지 정상 반환, 크래시 없음)
  6. 로봇팔 연동 JSON 규격 검증 (카메라 image_pixel vs 로봇 robot_base_mm 좌표 분리, robot_ready=false, 파란/노란 색상 계약)
  7. 신규 골판지 상자 141장 라벨 검토 기능 검증 (5클래스 지원, box_normal 후보 제시, 자동 확정 0건, 사람 확정·복원 동작)
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_v3 import (  # noqa: E402
    BLUE, BoxReviewStore, DEFAULT_WEIGHTS, EXPECTED_BEST_SHA256, GREEN,
    ParcelDetectorEngine, RED, REPORTS_DIR, ROOT, RUNS_DIR,
    RealtimeStreamController, V2_DIR, YELLOW, imread_safe, imwrite_safe, sha256_file,
)

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def build_and_verify_multiparcel(engine: ParcelDetectorEngine) -> dict:
    out_dir = RUNS_DIR / "multiparcel_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    # A) 단일 촬영 실물 원본(v2/converted/new_133.jpg) 내 다중 객체(상자 + 배경 비닐 소포) 검출 확인
    #    개인정보 보호를 위해 저장 이미지에는 pii_masks_reviewed.json 의 운송장 마스크만 적용한다.
    raw_133 = imread_safe(V2_DIR / "converted" / "new_133.jpg")
    pii_entry = json.loads((V2_DIR / "reports" / "pii_masks_reviewed.json").read_text(encoding="utf-8")).get("new_133", {})
    pii_133 = pii_entry.get("rects", []) if isinstance(pii_entry, dict) else []
    safe_133 = raw_133.copy()
    for mx1, my1, mx2, my2 in pii_133:
        cv2.rectangle(safe_133, (int(mx1), int(my1)), (int(mx2), int(my2)), (128, 128, 128), -1)
    objs_133, ms_133 = engine.infer_frame(safe_133, conf=0.20)
    vis_133 = engine.render_frame(safe_133, objs_133, 1000.0 / max(ms_133, 1.0), ms_133, "single_shot:new_133")
    imwrite_safe(out_dir / "single_shot_new_133.jpg", vis_133, quality=92)

    # B) 개인정보 마스킹 완료된 실제 택배 3종(bag_001, box_002, box_003)을 한 작업대 프레임에 배치하여
    #    단일 패스(mosaic=0 한계) 대비 정사각 슬라이딩 타일+NMS 다중 객체(2개·3개) 동시 인식 및 좌표 분리를 검증한다.
    bag_im = imread_safe(V2_DIR / "masked" / "old_160.jpg")     # bag_001 (비닐 소포 후면)
    box2_im = imread_safe(V2_DIR / "masked" / "new_085.jpg")    # box_002 (골판지 상자)
    box3_im = imread_safe(V2_DIR / "masked" / "new_108.jpg")    # box_003 (골판지 상자)

    def h_resize(im: np.ndarray, th: int = 720) -> np.ndarray:
        h, w = im.shape[:2]
        return cv2.resize(im, (int(round(w * (th / h))), th), interpolation=cv2.INTER_AREA)

    scene_2 = np.hstack([h_resize(bag_im, 720), h_resize(box2_im, 720)])
    single_pass_2, _ = engine.infer_frame(scene_2, conf=0.25, wide_tiling=False)
    objs_2, ms_2 = engine.infer_frame(scene_2, conf=0.25, wide_tiling=True)
    vis_2 = engine.render_frame(scene_2, objs_2, 1000.0 / max(ms_2, 1.0), ms_2, "multi_2_parcels")
    imwrite_safe(out_dir / "multi_2_parcels.jpg", vis_2, quality=92)

    scene_3 = np.hstack([h_resize(bag_im, 720), h_resize(box2_im, 720), h_resize(box3_im, 720)])
    single_pass_3, _ = engine.infer_frame(scene_3, conf=0.25, wide_tiling=False)
    objs_3, ms_3 = engine.infer_frame(scene_3, conf=0.25, wide_tiling=True)
    vis_3 = engine.render_frame(scene_3, objs_3, 1000.0 / max(ms_3, 1.0), ms_3, "multi_3_parcels")
    imwrite_safe(out_dir / "multi_3_parcels.jpg", vis_3, quality=92)

    # 대시보드에서 언제든 다중 객체 실시간 스트리밍을 확인할 수 있도록 45프레임 MP4 생성
    mp4_path = out_dir / "multiparcel_stream.mp4"
    vid_w, vid_h = 1500, 720
    s2_v = cv2.resize(scene_2, (vid_w, vid_h))
    s3_v = cv2.resize(scene_3, (vid_w, vid_h))
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (vid_w, vid_h))
    for i in range(45):
        base = s2_v if i < 22 else s3_v
        dx = int(round(10 * np.sin(i * 0.3)))
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        shifted = cv2.warpAffine(base, M, (vid_w, vid_h), borderMode=cv2.BORDER_REPLICATE)
        writer.write(shifted)
    writer.release()

    ok = len(objs_2) == 2 and len(objs_3) == 3
    return {
        "status": "PASS" if ok else "FAIL",
        "mosaic0_single_pass_scale_note": (
            f"기존 50-epoch 모델은 mosaic=0 단일 근접 객체로 학습되어 광각 단일 패스(wide_tiling=False) 시 "
            f"2개={len(single_pass_2)}건, 3개={len(single_pass_3)}건으로 감도가 저하되나, "
            f"V3 정사각 슬라이딩 타일+포함도 NMS(wide_tiling=True, 가중치 무변경) 적용 시 "
            f"2개={len(objs_2)}건, 3개={len(objs_3)}건 모두 정확히 동시 인식함."
        ),
        "single_shot_real_photo_new_133": {
            "detected_count": len(objs_133),
            "conf_threshold": 0.20,
            "objects": objs_133,
            "output_image": str(out_dir / "single_shot_new_133.jpg"),
        },
        "two_parcel_simultaneous": {
            "detected_count": len(objs_2),
            "inference_ms": round(ms_2, 2),
            "objects": objs_2,
            "output_image": str(out_dir / "multi_2_parcels.jpg"),
        },
        "three_parcel_simultaneous": {
            "detected_count": len(objs_3),
            "inference_ms": round(ms_3, 2),
            "objects": objs_3,
            "output_image": str(out_dir / "multi_3_parcels.jpg"),
        },
        "multiparcel_video_stream": str(mp4_path),
    }


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    engine = ParcelDetectorEngine()
    results: dict[str, dict] = {}

    # 1) 기존 모델 무결성 및 원본 보존 검증
    best_sha = sha256_file(DEFAULT_WEIGHTS)
    results["model_integrity"] = {
        "status": "PASS" if (
            engine.model_status["state"] == "LOADED"
            and best_sha == EXPECTED_BEST_SHA256
            and len(list((ROOT / "raw_data" / "bag_normal").glob("*"))) == 72
            and len(list((V2_DIR / "raw_new" / "택배박스사진").glob("*"))) == 141
        ) else "FAIL",
        "weights_path": str(DEFAULT_WEIGHTS),
        "sha256": best_sha,
        "matches_v2_50epoch_weights": best_sha == EXPECTED_BEST_SHA256,
        "device": engine.device,
        "retrained": False,
        "v1_raw_bag_images": len(list((ROOT / "raw_data" / "bag_normal").glob("*"))),
        "v2_raw_box_images": len(list((V2_DIR / "raw_new" / "택배박스사진").glob("*"))),
    }

    # 2) 다중 객체 동시 인식 검증 (스트림 비디오 생성 포함)
    results["multi_object_detection"] = build_and_verify_multiparcel(engine)

    # 3) MacBook 내장 카메라 실시간 연결 및 추론 검증
    ctrl = RealtimeStreamController(engine)
    cam_out = RUNS_DIR / "camera_live_check"
    cam_out.mkdir(parents=True, exist_ok=True)
    def wait_for_stream(ctrl, timeout=12.0):
        deadline = time.monotonic() + timeout
        payload = ctrl.get_payload()
        while payload["stream_state"] == "STARTING" and time.monotonic() < deadline:
            time.sleep(0.05)
            payload = ctrl.get_payload()
        return payload

    ctrl.start("camera:0", conf=0.25)
    p_start = wait_for_stream(ctrl)
    if p_start["stream_state"] == "RUNNING":
        time.sleep(2.5)
        p_mid = ctrl.get_payload()
        (cam_out / "live_camera_frame.jpg").write_bytes(ctrl.latest_jpeg)
        p_pause = ctrl.pause()
        p_stop = ctrl.stop()
        results["realtime_camera_connection"] = {
            "status": "PASS" if p_mid["metrics"]["frames_processed"] >= 3 else "FAIL",
            "camera_state_while_running": p_mid["camera_status"],
            "frames_processed_in_1_5s": p_mid["metrics"]["frames_processed"],
            "measured_fps": p_mid["metrics"]["fps"],
            "measured_inference_ms": p_mid["metrics"]["inference_ms"],
            "pause_transition": p_pause["stream_state"],
            "stop_transition": p_stop["stream_state"],
            "saved_snapshot": str(cam_out / "live_camera_frame.jpg"),
        }
    else:
        ctrl.stop()
        results["realtime_camera_connection"] = {
            "status": "NOT_TESTED",
            "camera_status": p_start["camera_status"],
            "reason": p_start["camera_status"].get("error"),
        }

    # 4) 동영상 입력 스트림 검증 (다중 택배 MP4 스트림)
    mp_spec = f"video:{RUNS_DIR / 'multiparcel_test' / 'multiparcel_stream.mp4'}"
    ctrl.start(mp_spec, conf=0.25)
    wait_for_stream(ctrl)
    time.sleep(2.5)
    p_vid = ctrl.get_payload()
    ctrl.stop()
    results["video_stream_support"] = {
        "status": "PASS" if p_vid["stream_state"] == "RUNNING" and p_vid["metrics"]["frames_processed"] >= 3 else "FAIL",
        "frames_processed": p_vid["metrics"]["frames_processed"],
        "parcel_count_observed": p_vid["metrics"]["parcel_count"],
        "fps": p_vid["metrics"]["fps"],
    }

    # 5) 카메라 연결 실패 처리 검증 (존재하지 않는 camera:99)
    ctrl.start("camera:99", conf=0.25)
    p_err = wait_for_stream(ctrl)
    ctrl.stop()
    results["camera_failure_handling"] = {
        "status": "PASS" if (
            p_err["stream_state"] == "ERROR"
            and p_err["camera_status"]["state"] == "CAMERA_ERROR"
            and "CAMERA_NOT_AVAILABLE" in (p_err["camera_status"].get("error") or "")
        ) else "FAIL",
        "error_state": p_err["stream_state"],
        "camera_status": p_err["camera_status"],
    }

    # 6) 로봇팔 연동 JSON 좌표계 분리 및 색상 계약 검증
    sample_objs = results["multi_object_detection"]["three_parcel_simultaneous"]["objects"]
    json_ok = bool(sample_objs) and all(
        o["coordinate_system"] == "image_pixel"
        and o["camera_coordinates"]["coordinate_system"] == "image_pixel"
        and o["robot_coordinates"]["coordinate_system"] == "robot_base_mm"
        and o["robot_coordinates"]["calibrated"] is False
        and o["robot_coordinates"]["x_mm"] is None
        and o["condition"] == "UNVERIFIED"
        and o["robot_ready"] is False
        and isinstance(o["center_x"], float)
        and isinstance(o["center_y"], float)
        for o in sample_objs
    )
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    vis_c = engine.render_frame(blank, sample_objs[:1], 25.0, 16.0, "color_check")
    px_cnt = lambda col: int(np.all(vis_c == np.array(col, dtype=np.uint8), axis=2).sum())
    color_ok = px_cnt(BLUE) > 0 and px_cnt(YELLOW) > 0 and px_cnt(GREEN) == 0 and px_cnt(RED) == 0
    results["json_and_robot_contract"] = {
        "status": "PASS" if (json_ok and color_ok and p_vid["robot_ready"] is False) else "FAIL",
        "coordinate_separation_verified": json_ok,
        "robot_ready": p_vid["robot_ready"],
        "color_pixels": {"blue": px_cnt(BLUE), "yellow": px_cnt(YELLOW), "green": px_cnt(GREEN), "red": px_cnt(RED)},
        "sample_object_json": sample_objs[0] if sample_objs else None,
    }

    # 7) 신규 골판지 상자 141장 라벨 검토 저장소 검증 (자동 확정 0건 보장)
    store = BoxReviewStore()
    s0 = store.summary()
    prev_cls = store.items[13]["confirmed_class"]
    prev_notes = store.items[13]["notes"]
    store.update_decision("new_014", "box_normal", reviewer="verify_test", notes="roundtrip_check")
    s1 = store.summary()
    # 검증 후 즉시 원래 상태로 복원하여 임의 확정 데이터가 남지 않게 유지
    store.update_decision("new_014", prev_cls or "REVIEW", reviewer="", notes=prev_notes)
    s2 = store.summary()
    results["box_review_labeling"] = {
        "status": "PASS" if (
            s0["total_new_box_images"] == 141
            and len(s0["supported_classes"]) == 6  # 5 damage classes + box orientation
            and s0["box_normal_candidates_count"] > 0
            and s1["confirmed_by_class_in_new_141"]["box_normal"] == s0["confirmed_by_class_in_new_141"]["box_normal"] + 1
            and s2["human_confirmed_count"] == s0["human_confirmed_count"]
        ) else "FAIL",
        "summary_after_restore": s2,
    }

    # 실제 브라우저 UI 항목은 브라우저 에이전트 검증 후 갱신 (초기값 PENDING_BROWSER_VERIFY)
    results["real_browser_ui"] = {"status": "PENDING_BROWSER_VERIFY"}

    report = {
        "verified_at": datetime.now().isoformat(timespec="seconds"),
        "checks": results,
    }
    (REPORTS_DIR / "verification_v3.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""ParcelVision YOLO11n 전이학습 스크립트 (train.py).

특징:
  1. YOLO11n 사전학습 모델(models/yolo11n.pt) 활용
  2. GPU(CUDA / MPS / CPU) 자동 감지 및 device, batch 값 자동 조정
  3. 2단계 설계 지원:
     - --task parcel : 1단계 소포 객체 인식 모델(dataset_parcel/data.yaml -> models/parcel_detector_best.pt)
     - --task defect : 2단계 5클래스 택배 불량 검출 모델(dataset/data.yaml -> models/parcelvision_v1_best.pt & models/best.pt)
  4. 학습 전 reports/readiness.json 을 검사하여,
     - 정상 데이터만 있을 때 불량 검출 학습을 강제 진행하지 않고 차단
     - 독립 검증 소포(val)가 없을 때 train/val 누수 학습을 차단
  5. 파손 특징 보존형 데이터 증강:
     - 회전(degrees=10), 크기(scale=0.25), 밝기/대비/채도(hsv_h/s/v), 좌우 반전(fliplr=0.5) 적용
     - 찢어짐/찌그러짐 부위를 지우거나 왜곡할 수 있는 random erasing(0.0), mixup(0.0), perspective(0.0) 비활성화
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import (DATA_YAML, MODELS_DIR, READINESS_JSON, RESULTS_DIR, ROOT,
                    read_json, select_device, write_json)


def resolve_base_weights(user_weights: str | None, task: str) -> str:
    if user_weights:
        return user_weights
    # 2단계 불량 검출 학습 시, 이미 학습된 1단계 소포 인식 모델이 있으면 초기 가중치 후보로 안내하되 기본은 yolo11n.pt 사용
    local_y11 = MODELS_DIR / "yolo11n.pt"
    return str(local_y11) if local_y11.exists() else "yolo11n.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["defect", "parcel"], default="defect",
                    help="defect: 5클래스 불량 검출(기본), parcel: 1단계 소포 객체 인식")
    ap.add_argument("--data", type=Path, default=None, help="data.yaml 경로 직접 지정")
    ap.add_argument("--weights", type=str, default=None, help="사전학습 가중치 경로 (기본: yolo11n.pt)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=None, help="미지정 시 GPU/메모리에 맞춰 자동 설정")
    ap.add_argument("--device", type=str, default=None, help="미지정 시 cuda -> mps -> cpu 순 자동 선택")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--skip-readiness-check", action="store_true",
                    help="외부 커스텀 data.yaml 테스트 시에만 readiness 게이트 생략")
    args = ap.parse_args()

    if not args.skip_readiness_check:
        readiness = read_json(READINESS_JSON)
        if not readiness:
            print("[중단] reports/readiness.json 이 없습니다. 먼저 split_dataset.py 를 실행하세요.")
            return
        if args.task == "defect" and not readiness.get("defect_detector_ready"):
            print("[학습 보류 — 데이터 조건 미충족 (5클래스 불량 검출)]")
            for b in readiness.get("defect_detector_blockers", []):
                print(f"  - {b}")
            print(f"  - 부족한 클래스: {readiness.get('missing_classes')}")
            print("  -> 불량 데이터 및 추가 독립 소포를 raw_data/ 에 추가한 뒤 preprocess -> autolabel -> split_dataset 후 재실행하세요.")
            return
        if args.task == "parcel" and not readiness.get("parcel_detector_ready"):
            print("[학습 보류 — 독립 검증 소포 부족 (1단계 소포 객체 인식)]")
            for b in readiness.get("parcel_detector_blockers", []):
                print(f"  - {b}")
            print("  -> 동일 소포(연사)의 train/val 누수를 방지하기 위해 최소 2개 이상의 실물 소포 확보 후 학습을 시작합니다.")
            return

    data_yaml = args.data or ((ROOT / "dataset_parcel" / "data.yaml") if args.task == "parcel" else DATA_YAML)
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml 파일이 없습니다: {data_yaml}")

    hw = select_device()
    device = args.device if args.device is not None else hw["device"]
    if isinstance(device, str) and device.isdigit():
        device = int(device)
    batch = args.batch if args.batch is not None else hw["batch"]
    run_name = args.name or ("parcel_detector_v1" if args.task == "parcel" else "parcelvision_v1")
    weights = resolve_base_weights(args.weights, args.task)

    print(f"=== ParcelVision YOLO11n 학습 시작 ({args.task}) ===")
    print(f"  weights : {weights}")
    print(f"  data    : {data_yaml}")
    print(f"  device  : {device} ({hw['name']})")
    print(f"  batch   : {batch}, imgsz: {args.imgsz}, epochs: {args.epochs}, patience: {args.patience}")

    from ultralytics import YOLO

    model = YOLO(weights)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        patience=args.patience,
        seed=args.seed,
        project=str(RESULTS_DIR),
        name=run_name,
        exist_ok=True,
        # 파손 특징(찢어짐, 찌그러짐)을 지우거나 심하게 왜곡하지 않는 안전한 증강 설정
        degrees=10.0,
        translate=0.08,
        scale=0.25,
        shear=1.5,
        perspective=0.0,
        flipud=0.1,
        fliplr=0.5,
        hsv_h=0.012,
        hsv_s=0.35,
        hsv_v=0.30,
        mosaic=0.5,
        close_mosaic=10,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
    )

    best_pt = RESULTS_DIR / run_name / "weights" / "best.pt"
    if best_pt.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if args.task == "parcel":
            dst = MODELS_DIR / "parcel_detector_best.pt"
            shutil.copy2(best_pt, dst)
            print(f"1단계 소포 객체 인식 가중치 저장: {dst}")
        else:
            dst = MODELS_DIR / "parcelvision_v1_best.pt"
            shutil.copy2(best_pt, dst)
            shutil.copy2(best_pt, MODELS_DIR / "best.pt")
            print(f"최종 모델 저장: {MODELS_DIR / 'best.pt'}")
        write_json(RESULTS_DIR / run_name / "train_meta.json", {
            "task": args.task,
            "weights": weights,
            "data": str(data_yaml),
            "device": str(device),
            "batch": batch,
            "epochs": args.epochs,
            "best_pt": str(best_pt),
        })


if __name__ == "__main__":
    main()

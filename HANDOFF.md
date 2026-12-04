# ParcelVision AI — 작업 인수인계 문서 (HANDOFF.md — V4 지도학습 이중 판정 반영본)

- **최종 갱신 시각**: `2026-12-04 16:40 KST`
- **프로젝트 루트**: `/Users/choeseongho/.gemini/antigravity/scratch/ParcelVision`
- **작업 브랜치**: `feat/v4-supervised-inspection` (`main` 브랜치 및 기존 V2/V3 가중치 100% 보존)
- **로봇팔 안전 잠금**: `robot_ready: false`, `robot_actuator_enabled: false` 고정

---

## 1. V4 핵심 완료 내역

1. **데이터 검증 및 실물·계보 단위 분리 (`v4/train_supervised.py`)**
   - Google Drive 데이터(`택배박스사진` 141장 + `labels_box_top_side` 141개 + `봉지 택배 앞면` 50장 + `봉지 택배 뒷면` 50장 + `wet` 50장 + `dented` 50장 = 총 341장/141라벨) 전수 검증 완료.
   - 실물 상자 ID(`real_box_001~003`) 및 비닐 원본 그룹(`real_bag_src01~26`) 단위 분리로 **그룹 누출 0건** 검증.
   - `wet`(50장)·`dented`(50장)는 전량 생성형·증강(`gen_*`) 이미지임을 확인하여 `train` 전용으로 격리하고, `box_tear`(0장) 및 실물 불량 검증 사진 부재로 **모델 B(`condition_classifier_best.pt`) 정식 학습은 데이터 게이트에서 보류**함(임의 라벨 생성 금지 준수).

2. **모델 A (`v4/models/label_detector_best.pt`) 실제 학습 및 독립 테스트 검증**
   - `YOLOv8n` (`0: box`, `1: label_top`, `2: label_side`), Apple Silicon M3 `MPS`에서 `50/50 Epoch` 학습 완료(최적 Epoch 45).
   - 독립 테스트셋(`real_box_003` 46장 + 독립 비닐 17장 + 독립 배경 6장 = 69장) 성능:
     - **Precision `0.9488` / Recall `0.9476` / F1 `0.9482` / mAP50 `0.9912` / mAP50-95 `0.6305`**
     - 윗면 운송장 정상 상자의 불량 오판율 **`0.0%`**, 비닐 택배 오탐률 **`0.0%` (`0/17`)**, 배경·손 오탐률 **`0.0%` (`0/10`)**.

3. **독립 이중 판정 시스템 & 실시간 카메라·검사 이력 대시보드 (`v3/scripts/supervised_v4.py`, `engine_v3.py`, `dashboard_server.py`)**
   - 운송장 적합성(`COMPLIANT` / `NONCOMPLIANT` / `REVIEW`)과 박스 외관 상태(`NORMAL` / `DEFECT` / `REVIEW`)를 독립 판정하고 동시 불량 사유(`defect_reasons`) 기록 지원.
   - 외관 분류만으로 손상 위치 좌표를 추정했다고 주장하지 않도록 분류 기반 추론 시 `damage_regions: []` 유지.
   - 실시간 비동기 단일 슬롯 추론(오래된 프레임 대기열 제거), 좌우 반전 ON/OFF, 신규 상자 진입 시 이전 판정 초기화, 동일 상자 중복 이력 생성 방지 검증 완료.

---

## 2. 실행 명령어

```bash
cd /Users/choeseongho/.gemini/antigravity/scratch/ParcelVision

# 1) V4 실시간 카메라 및 검사 이력 웹 대시보드 실행 (http://127.0.0.1:8790)
#    v4/models/label_detector_best.pt 가 존재하면 자동으로 V4 모델 A가 로드됨
.venv/bin/python v3/scripts/dashboard_server.py --host 127.0.0.1 --port 8790 --autostart camera:0

# 2) 기존 V3 레거시 모드로 강제 실행할 때
PARCELVISION_V4_DETECTOR=none .venv/bin/python v3/scripts/dashboard_server.py --host 127.0.0.1 --port 8790 --autostart camera:0

# 3) V4 정량 평가 및 실시간 FPS 벤치마크 재실행
.venv/bin/python v4/evaluate_v4.py

# 4) 전체 회귀 단위 테스트(14개) 실행
.venv/bin/python -m unittest discover -s v3/scripts -p "test_*.py" -v
```

---

## 3. 다음 단계 (실물 불량 사진 확보 시 모델 B 학습)

1. 실제 촬영된 `box_normal`, `box_dent`, `box_tear`, `box_wet` 상자를 각 클래스별 최소 3개 이상의 독립 실물 상자로 촬영하여 `val`·`test`용 실사 데이터를 확보.
2. `manifest_v4.csv`에서 사람 육안 확정 행을 `confirmed=yes`, `source=real`로 갱신 후:
   ```bash
   .venv/bin/python v4/train_supervised.py prepare --root v4_data/drive_raw --manifest v4_data/manifest_v4.csv --out v4_data/dataset_cond --task condition
   .venv/bin/python v4/train_supervised.py train --data v4_data/dataset_cond --task condition --out v4/runs/condition_classifier_v4 --device mps --epochs 50
   cp v4/runs/condition_classifier_v4/weights/best.pt v4/models/condition_classifier_best.pt
   ```

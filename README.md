# ParcelVision AI v1 — YOLO11n 기반 택배 불량 검출 시스템

## V3 상자 운송장 위치 판정 (실험용)

V3의 `ai_clip` 판정에서는 외관 파손 판단과 별도로 상자 운송장이 **윗면에 있는지** 검사합니다.
운송장이 옆면에 있거나 윗면에서 보이지 않으면 `DEFECT / box_orientation`으로 표시합니다.
상자 크기가 작거나 운송장이 개인정보 마스크에 가려져 면을 판별할 수 없으면 `REVIEW`로 남깁니다.
운송장이 보인다는 사실만으로 `NORMAL`을 허용하지 않습니다. 정상 판정에는 윗면 운송장과 기존 외관·화질 조건이 모두 필요합니다.

현재 위치 판정은 상자를 위에서 보는 고정 카메라와 **운송장이 윗면에 있어야 하는 작업 규칙**을 전제로 합니다.
제공된 실물 사진 세 장에서 위치 규칙과 박스 경계 ±8% 변화만 확인했습니다. 모델 가중치가
Git 저장소에 포함되지 않으므로 YOLO·CLIP을 포함한 실제 장비 추론과 Windows 구동은 별도로 검증해야 합니다.
`v3/config/judgment_policy.yaml`의 `box_orientation` 임계값은 카메라와 택배가 바뀌면 재조정하세요.

```bash
python -m unittest v3/scripts/test_box_orientation.py -v
```

아이폰 등으로 실제 촬영한 택배 사진을 전처리·비식별화(운송장 마스킹)·라벨링하고, **Ultralytics YOLO11n** 전이학습을 통해 **택배 종류(비닐/상자) 및 외관 파손(찢어짐/찌그러짐)**을 검출하는 컴퓨터 비전 파이프라인입니다. 향후 로봇팔 자동 분류 공정과의 연동을 고려하여 **불량 → 정상 오분류 감사** 및 **불확실 판정 `REVIEW` 분기**를 기본 탑재했습니다.

---

## 1. 폴더 구조

```text
ParcelVision/
├── raw_data/                  # 원본 이미지/동영상 보존 (읽기 전용, 절대 수정/삭제 안 함)
│   ├── bag_normal/            # 0: 정상 비닐형 소포 (권장: bag_normal/<택배ID>/*.HEIC|jpg)
│   ├── bag_tear/              # 1: 찢어진 비닐형 소포
│   ├── box_normal/            # 2: 정상 골판지 상자
│   ├── box_dent/              # 3: 찌그러진 골판지 상자
│   ├── box_tear/              # 4: 찢어진 골판지 상자 (찌그러짐+찢어짐 복합 파손 포함)
│   ├── review/                # 파손 여부 불명확 이미지 보관 (임의 정상 분류 방지)
│   └── videos/                # 프레임 추출용 원본 동영상
├── processed/                 # EXIF 보정, HEIC->JPG 변환, 운송장 마스킹 이미지 및 메타데이터
│   ├── images/
│   ├── manifest.csv           # 중복/유사그룹/품질점수/택배ID 기록
│   ├── annotations.csv        # YOLO bbox, 클래스, 복합파손 여부, 검토 상태 기록
│   └── pii_masks.json         # 운송장 개인정보 마스킹 영역
├── dataset/                   # 2단계: 5클래스 불량 검출 YOLO 데이터셋 + data.yaml
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── data.yaml
├── dataset_parcel/            # 1단계: 단일 클래스(0: parcel) 소포 객체 인식 데이터셋
├── scripts/                   # 전처리·라벨링·분리·학습·평가·추론 스크립트
├── models/                    # 사전학습 yolo11n.pt 및 학습 완료 best.pt 저장
├── results/                   # 접촉 시트, 라벨 프리뷰, 학습 로그, 평가/추론 시각화
├── reports/                   # 환경/전처리/데이터분리/학습준비도/성능평가 보고서
├── notebooks/
│   └── ParcelVision_Training.ipynb  # Google Colab GPU 학습 노트북
└── requirements.txt
```

---

## 2. 클래스 및 라벨링 규칙

```yaml
names:
  0: bag_normal
  1: bag_tear
  2: box_normal
  3: box_dent
  4: box_tear
```

- **자연 주름 예외**: 비닐 포장의 자연스러운 구김·주름은 불량(`bag_tear`)으로 판단하지 않습니다.
- **복합 파손 규칙**: 골판지 상자에 **찌그러짐(`box_dent`)과 찢어짐(`box_tear`)이 동시에 존재**하면 초기 실험에서 `box_tear`(4)를 우선 적용하고, `annotations.csv`에 `composite_damage=1`, `damage_types="box_dent+box_tear"`로 별도 기록합니다 (`review_tool.py`에서 자동 처리).
- **불명확 사례 보류**: 파손 여부가 불명확하거나 파손 부위가 촬영되지 않은 사진은 정상으로 임의 분류하지 않고 `label_status=review`로 분리합니다.
- **동일 택배/연사 누수 차단**: `split_dataset.py`는 개별 파일이 아닌 **`split_group` (`parcel_id` + EXIF 촬영시각 연사 + pHash 유사 그룹)** 단위로 `train(70%) / val(15%) / test(15%)`를 분리합니다.

---

## 3. 실행 순서 및 명령어

프로젝트 루트(`/Users/choeseongho/.gemini/antigravity/scratch/ParcelVision`)에서 가상환경(`.venv/bin/python`)으로 실행합니다.

### ① 환경 점검 및 데이터 전처리
```bash
# 시스템/GPU(CUDA·MPS) 환경 확인
.venv/bin/python scripts/check_env.py

# (선택) 동영상에서 선명한 프레임 추출
.venv/bin/python scripts/extract_frames.py --every-sec 0.5 --max-frames 30

# HEIC 변환, EXIF 회전 보정, SHA-256 완전 중복 제거, pHash 유사 중복 제거, 흐림/노출 품질 검사
.venv/bin/python scripts/preprocess.py

# 운송장 개인정보(PII) 자동 마스킹 및 프리뷰 시트 생성
.venv/bin/python scripts/mask_pii.py --auto
.venv/bin/python scripts/mask_pii.py --preview
# 대화형 마스킹 수정이 필요할 때:
.venv/bin/python scripts/mask_pii.py --interactive
```

### ② YOLO Bounding Box 자동 라벨링 및 사용자 검토
```bash
# 배경 색도 모델 + GrabCut (+ 학습 모델 보유 시 모델 우선) 자동 라벨링
.venv/bin/python scripts/autolabel.py

# 라벨 현황 확인 및 검토 프리뷰 이미지 생성 (results/label_review/)
.venv/bin/python scripts/review_tool.py --summary --export-preview

# 웹 브라우저 대화형 라벨 수정/확정 도구 실행 (드래그 박스 수정, 복합파손 체크, verified 확정)
.venv/bin/python scripts/review_tool.py --web --port 8765
```

### ③ 택배 ID 단위 데이터셋 분리 (`70 / 15 / 15`)
```bash
# verified 확정 라벨만 사용하여 분리 (권장)
.venv/bin/python scripts/split_dataset.py --task both

# (테스트용) auto 라벨까지 포함해 분리 상태 확인
.venv/bin/python scripts/split_dataset.py --task both --include-auto
```

### ④ 2단계 학습 파이프라인 (로컬 MPS/GPU 또는 Google Colab GPU)
```bash
# [실험 모드] 단일 실물 소포만 있어 독립 검증(val) 세트가 비어 있을 때,
# 이미지 복제 없이 순수 train 세트만으로 Apple M3 MPS 전이학습 파이프라인 동작을 검증 (실험용 가중치 별도 저장)
.venv/bin/python scripts/train.py --task parcel --experimental --device mps --epochs 50 --imgsz 640 --batch 4

# [1단계 정식] 정상 소포 중심 1클래스(parcel) 소포 객체 인식 학습 (최소 2개 이상 독립 실물 소포 필요)
.venv/bin/python scripts/train.py --task parcel --epochs 50 --imgsz 640

# [2단계 정식] 불량 데이터 확보 후 5클래스 택배 불량 검출 본 학습
.venv/bin/python scripts/train.py --task defect --epochs 50 --imgsz 640

# Google Colab GPU 학습용 번들 생성 (원본 제외, 마스킹된 processed 이미지 사용)
.venv/bin/python scripts/export_colab_bundle.py
```

### ⑤ 모델 성능 평가 및 신규 이미지·실시간 카메라 추론
```bash
# Precision, Recall, F1, mAP50, mAP50-95, Confusion Matrix, 불량->정상 오분류 감사, 추론 속도 측정
.venv/bin/python scripts/evaluate.py

# 신규 택배 사진 정식 추론 (정상: 초록색, 불량: 빨간색, 불확실/미검출: 주황색 REVIEW 배너)
.venv/bin/python scripts/predict.py --source /path/to/new_images --review-conf 0.55

# [OpenCV 추론 도구] 초록색 Bounding Box + Confidence Score + 중심점 (X, Y) 픽셀 좌표 표시
# 1) 사진 파일 또는 폴더 입력 추론
.venv/bin/python scripts/opencv_infer.py --image raw_data/bag_normal/IMG_8076.jpeg
# 2) 파일 선택 대화상자로 사진 업로드 후 OpenCV 창 표시
.venv/bin/python scripts/opencv_infer.py --upload
# 3) 실시간 웹캠 카메라 추론 (u: 사진 업로드, s: 스냅샷 저장, SPACE: 일시정지, q: 종료)
.venv/bin/python scripts/opencv_infer.py --camera 0
# 4) 동영상 스트림 추론 및 결과 MP4 저장
.venv/bin/python scripts/opencv_infer.py --video raw_data/videos/bag_normal/IMG_8218.mp4 --save-video --no-gui
# 5) 브라우저 드래그&드롭 사진 업로드 추론 UI
.venv/bin/python scripts/opencv_infer.py --web --port 8780
```

---

## 4. 새 데이터 추가 가이드 (동일 소포 누수 방지)

새로운 실제 소포를 촬영해 넣을 때는 **실물 택배마다 하위 폴더(`parcel_002`, `parcel_003`, ...)**를 만들어 넣으면 가장 정확하게 그룹 분리됩니다.

```text
raw_data/
├── bag_normal/
│   ├── parcel_001/   # 기존 소포
│   ├── parcel_002/   # 새로 촬영한 다른 정상 비닐 소포
│   └── parcel_003/
├── bag_tear/
│   ├── parcel_101/   # 찢어진 비닐 소포
│   └── parcel_102/
├── box_normal/
│   └── parcel_201/
├── box_dent/
│   └── parcel_301/
└── box_tear/
    └── parcel_401/
```

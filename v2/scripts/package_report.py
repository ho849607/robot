import json,shutil,csv,hashlib,zipfile
from pathlib import Path
from collections import Counter
from PIL import Image,ImageDraw
V=Path(__file__).resolve().parents[1];P=V.parent
O=Path('/Users/choeseongho/Documents/Codex/2026-12-02/ax-academy-pwc-05-aurora-production/outputs');O.mkdir(exist_ok=True)
read=lambda n:json.loads((V/'reports'/n).read_text())
r=read('readiness.json');t=read('training.json');v=read('verification.json');rows=read('final_manifest.json');camera=read('camera_test.json');infer=read('inference_summary.json')
run=Path(t['run']);loss=list(csv.DictReader((run/'results.csv').open()));assert len(loss)==50
for src,name in [(V/'models/parcel_detector_experimental_best.pt','parcel_detector_experimental_best.pt'),(V/'models/parcel_detector_experimental_last.pt','parcel_detector_experimental_last.pt'),(run/'loss.png','training_loss.png'),(run/'results.csv','training_losses.csv'),(V/'reports/manifest.csv','image_manifest.csv'),(V/'reports/parcel_counts.csv','parcel_counts.csv'),(V/'reports/evaluation.json','evaluation_status.json'),(V/'reports/verification.json','verification.json'),(V/'inference_new/detections.jsonl','new_photo_detections.jsonl')]:shutil.copy2(src,O/name)
with (O/'class_counts.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['class_id','class_name','source_images','status']);
 for i,name in enumerate(['bag_normal','bag_tear','box_normal','box_dent','box_tear']):w.writerow([i,name,r['class_counts'][name],'user_supplied' if i==0 else 'no_confirmed_labels'])
 w.writerow(['','REVIEW',141,'new boxes; defect class not confirmed'])
for dirname,outname in [('review/final_labels','labeling_review_images.zip'),('inference_new','new_photo_inference.zip')]:
 with zipfile.ZipFile(O/outname,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted((V/dirname).rglob('*')):
   if p.is_file():z.write(p,p.relative_to(V/dirname))
# A compact reviewed preview; no source images or shipment text are exported.
ids=['new_014','new_024','new_059','new_108','old_164','old_185'];page=Image.new('RGB',(1200,900),'#f5f5f5');d=ImageDraw.Draw(page)
for j,uid in enumerate(ids):
 im=Image.open(V/'inference_new'/f'{uid}.jpg') if (V/'inference_new'/f'{uid}.jpg').exists() else Image.open(V/'review/final_labels'/f'{uid}.jpg')
 im.thumbnail((390,410));x=j%3*400;y=j//3*450;page.paste(im,(x+(400-im.width)//2,y));d.text((x+10,y+420),uid+(' inference' if uid.startswith('new') else 'label review'),fill='black')
page.save(O/'preview.jpg',quality=92)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
training_hash=sha(O/'parcel_detector_experimental_best.pt');base_hash=sha(P/'models/yolo11n.pt');assert training_hash!=base_hash
pt='\n'.join(f"| {p} | {r['parcel_counts'][p]} | {sum(x['parcel_id']==p and x['eligibility']!='HOLD' for x in rows)} | {next(x['split'] for x in rows if x['parcel_id']==p)} |" for p in ['bag_001','box_001','box_002','box_003'])
report=f'''# ParcelVision AI v2 — 실제 실행·검증 보고서

작성일: 2026-12-02 (Asia/Seoul). 프로젝트: `{P}`. v1 소스와 데이터는 유지하고 `v2/`에 구현했습니다.

## 실행 결과

**Apple M3 MPS에서 YOLO11n 1단계 택배 객체 인식을 50/50 epoch 실제 완료했습니다.** 이 모델은 **experimental**이며 운영 성능을 입증한 모델이 아닙니다. 학습 99장, validation 예약 51장, test 예약 46장입니다. 검증·테스트 이미지는 역전파, 최적 가중치 선택 또는 성능 지표 계산에 사용하지 않았습니다.

- 실제 입력: 신규 141장(JPEG 107, JPG 9, HEIC 24, PNG 1) + 기존 정상 비닐 소포 원본 72장 = 213장.
- 기존 전처리 8장은 원본 72장 중 대응 이미지와 매핑하여 보존·재활용했습니다. 같은 사진을 8장 추가한 것으로 세거나 독립 표본으로 재사용하지 않았습니다. `v1_processed_alias` 열에서 확인할 수 있습니다.
- ZIP 경로 검증·NFC 정규화·안전 해제, HEIC→JPEG·EXIF 방향 보정·최대 변 1600px 변환을 실제 실행했습니다. JPEG 파생본에 원본 EXIF를 복사하지 않습니다.
- SHA-256 완전 중복 0건. pHash Hamming ≤6 후보 495쌍(모두 동일 실물 내부). pHash로 삭제/제외한 이미지 0장.
- 흐림·밝기 클리핑 검사를 전 이미지에 실행. `new_086` 흐림 점수 38.59로 REVIEW. 과다·과소 노출 임계 초과 0장. 이 값은 품질 휴리스틱이며 사람의 품질 판정과 같지 않습니다.
- 로컬 Apple Vision OCR/바코드 영역 탐지 → 불투명 회색 운송장 마스킹 → 전체 접촉시트 시각 검토·수정 → OCR 재검사를 실행했습니다. OCR 문자열은 저장하지 않았고 외부 OCR·학습 서비스를 사용하지 않았습니다. 남은 중앙 OCR 검출은 상자 브랜드 인쇄 위치 7장으로 확인했습니다. AI 시각 검토이며 사람의 개인정보 검수 완료를 뜻하지 않습니다.
- CV 전경 분할로 YOLO 형식 bbox 후보를 생성하고 전 이미지의 후보를 시각 검토·보정했습니다. COCO 사전학습 모델이 택배 손상 라벨을 안다고 가정하지 않았습니다.
- 배경 소포는 파생 이미지에서 마스킹했습니다. 잔상 또는 마스킹 경계가 불확실한 16장은 HOLD, 흐림 1장은 HOLD입니다. 원본·변환·라벨 검토 파일은 모두 남아 있습니다.

## 실물별 분리 및 누수 검사

사용자가 신규 실물 3개임을 확인했습니다. 이미지의 순서·상자 형상·라벨 배치로 첫 43장 `box_001`, 다음 52장 `box_002`, 마지막 46장 `box_003`을 매핑했습니다. 기존 72장은 `bag_001`입니다.

| parcel_id | 원본 사진 | 현재 사용 가능 | 예약 split |
|---|---:|---:|---|
{pt}

요청 비율 70/15/15는 실물 4개에서 정확히 성립하지 않습니다. 원본은 115/52/46장(54.0%/24.4%/21.6%), HOLD 제외 후 99/51/46장(50.5%/26.0%/23.5%)입니다. 실물 기준 2/1/1개입니다. 이미지 무작위 분리는 사용하지 않았고 parcel_id 교집합과 SHA 중복을 확인했습니다. 실물 다양성과 비닐 독립 검증이 부족하여 정식 평가를 보류했습니다.

HOLD 17장: {', '.join(x['uid'] for x in r['hold_images'])}. 이 제외는 중복 제거가 아니라 배경·경계/품질 검토 보류입니다. 신규 데이터를 폐기하지 않았습니다.

## 5개 클래스와 2단계 모델

| ID | 클래스 | 확정/사용자 제공 사진 수 |
|---:|---|---:|
| 0 | bag_normal | 72 |
| 1 | bag_tear | 0 |
| 2 | box_normal | 0 |
| 3 | box_dent | 0 |
| 4 | box_tear | 0 |
| — | REVIEW | 141 |

비닐의 자연 주름은 불량으로 분류하지 않았습니다. 신규 상자는 접힘, 모서리 압축, 테이프 흔적, 덮개·봉합선 벌어짐이 보이지만 실제 파손 여부를 확정할 근거가 부족하여 REVIEW입니다. 정상 상자를 불량으로 강제 분류하거나 불량 이미지를 합성하지 않았습니다. `classes.yaml`에 원래 ID를 그대로 유지했습니다. 객체 검출 학습 라벨 `0: parcel`은 별도 1단계 네임스페이스입니다.

2단계 불량 학습은 차단했습니다. 불량 클래스별 독립 실물과 검토 완료 라벨을 확보해야 합니다. 현재 카메라/파일 추론은 정상·불량뿐 아니라 비닐/상자 종류도 **미판정**이며 `parcel`만 검출합니다.

## 실제 학습

- 기반 가중치: 기존 `models/yolo11n.pt` (새 모델을 사전학습한 것으로 주장하지 않음).
- Apple M3 / RAM 16GB / PyTorch {t['torch']} / Ultralytics 8.4.220 / MPS.
- 50 epoch, imgsz=640, batch={t['batch']}, workers=0, seed=42, patience=0, AMP=False.
- 회전·이동·스케일·색상 변화·좌우 반전만 사용. mosaic/mixup/copy-paste/erasing 비활성.
- 초기 시도는 첫 epoch 뒤 손실이 dict인 API 차이로 중단. 수정 후 run2를 처음부터 50 epoch 실행했습니다. 최초 실패 로그도 보존했습니다.
- 완료 실행: `{run}`.
- 학습 시간 CSV 누적: {float(loss[-1]['time']):.1f}초. 원시 로그의 시간과 정의가 다를 수 있습니다.
- 첫→마지막 학습 손실: box {float(loss[0]['train/box_loss']):.5f}→{float(loss[-1]['train/box_loss']):.5f}, cls {float(loss[0]['train/cls_loss']):.5f}→{float(loss[-1]['train/cls_loss']):.5f}, dfl {float(loss[0]['train/dfl_loss']):.5f}→{float(loss[-1]['train/dfl_loss']):.5f}.
- `best`는 **학습 손실 합이 최소인 checkpoint**입니다. 독립 validation 최적 모델이라는 의미가 아닙니다. `last`도 따로 제공합니다.
- 빈 validation loader와 검증 호출 차단 구현으로 train을 val에 복제하거나 train 지표를 검증 성능처럼 기록하지 않았습니다. loss CSV에는 학습 loss와 learning rate만 있습니다.
- 가중치 SHA-256: `{training_hash}`. 기반 가중치와 다름을 확인했습니다.

![학습 손실](training_loss.png)

## 실제 추론 및 카메라

- 신규 사진 {infer['images']}장 전체에 학습 모델로 실제 파일 추론을 실행했습니다. 입력은 운송장 마스킹된 전체 화면이며 학습용 배경 마스크를 적용하지 않은 버전입니다. 배경 소포도 검출될 수 있습니다.
- 파일별 검출 이미지를 저장하고 bbox, confidence, 중심 X/Y 픽셀 좌표를 JSONL로 출력했습니다. 이 실행은 정답 라벨과 비교한 정식 평가가 아닙니다. 사진별 분리 상태는 manifest에서 확인하십시오.
- 검출 객체가 있는 프레임 {infer['images_with_detections']}장, 검출 없음 {infer['images_without_detections']}장. 객체 검출 총 {infer['objects']}개. 이 수량은 Precision/Recall이 아닙니다.
- 실제 카메라 실행 상태: **{camera['status']}**. {camera['detail']}
- 현재 객체 인식은 노란색 + `UNDETERMINED` 표시. 향후 검증된 불량 모델이 연결되면 정상 초록/불량 빨강/낮은 신뢰도 노랑 분기를 사용할 수 있으나, 지금은 그 모델을 활성화하지 않았습니다.
- JSON `coordinate_frame=camera_image_pixels`, `robot_coordinates=null`, `robot_calibration_required=true`. 로봇팔 명령을 전송하지 않습니다. 카메라 내·외부 보정과 픽셀→작업대/로봇 좌표 변환이 별도로 필요합니다.

## 성능 평가 보류

Precision, Recall, F1, mAP, confusion matrix는 **NOT EVALUATED**입니다. 0 또는 임의 수치를 만들지 않았습니다. 비닐은 실물 1개뿐이고, 검증·테스트 상자도 각각 1개, 동일 촬영 환경이며 독립 라벨 판정이 없습니다. 마스킹에 따른 분포 변화와 배경 의존성도 검증되지 않았습니다. 모델을 운영용 정상/불량 판정기 또는 로봇팔 제어기로 사용 가능한 상태로 표시하지 않습니다.

## 검증 및 보존

원본 213장의 SHA-256이 처리 전후 동일합니다. 기존 snapshot 234개 중 데이터·코드·가중치 등을 포함한 233개 파일은 동일하고, `scripts/__pycache__/autolabel.cpython-311.pyc` 1개만 Python import 과정에서 재생성됐습니다. v1 소스 파일과 원본 및 기존 8개 전처리 이미지는 수정·삭제하지 않았습니다.

데이터셋 이미지/라벨 대응, bbox 범위, 실물 split 교집합, 8개 파생본의 원본 매핑, 정식·불량 학습 차단, 미학습 불량 모델의 정상 판정 금지, 색상 규칙, experimental 검증 미호출을 실제 검사했습니다. 결과는 `verification.json`입니다. 파이프라인·라벨 품질의 독립 인적 검수와 운영 환경 평가를 대체하지 않습니다.

## 정확한 터미널 실행 명령

```bash
cd /Users/choeseongho/.gemini/antigravity/scratch/ParcelVision

# 실제 학습된 모델: 마스킹된 신규 사진 141장 추론
.venv/bin/python v2/scripts/infer_v2.py --source v2/new_inference_inputs --device mps --output v2/inference_new_rerun

# 실시간 카메라 (q: 종료). macOS 카메라 권한 필요
.venv/bin/python v2/scripts/infer_v2.py --camera 0 --device mps --output v2/camera_live

# GUI 없는 30프레임 카메라 점검
.venv/bin/python v2/scripts/infer_v2.py --camera 0 --device mps --no-gui --max-frames 30 --output v2/camera_check

# 같은 설정으로 별도 experimental 재학습 (새 run 디렉터리 생성)
.venv/bin/python v2/scripts/train_v2.py --task parcel --experimental --device mps --epochs 50 --batch 4 --name parcel_v2_retrain

# MPS 메모리 문제가 생기는 환경에서는 batch 2로 새 실행
.venv/bin/python v2/scripts/train_v2.py --task parcel --experimental --device mps --epochs 50 --batch 2 --name parcel_v2_batch2

# 보존·누수·게이트 검증
.venv/bin/python v2/scripts/verify_v2.py

# 현재는 BLOCKED가 정상인 정식 평가
.venv/bin/python v2/scripts/evaluate_v2.py
```

1단계 기본 가중치 경로는 `v2/models/parcel_detector_experimental_best.pt`입니다. Colab 등 외부 학습 서비스에는 업로드하지 않았고, 로컬 MPS 학습이 완료되어 Colab GPU 전환은 실행하지 않았습니다. 전처리를 다시 실행해도 finalized dataset을 자동 덮어쓰지 않도록 막았습니다. 새 검토/데이터 반영은 새 데이터셋 버전으로 생성해야 합니다.

## 완료와 미완료

**완료:** 안전 해제, 213장 변환·검사, 24장 HEIC 변환, 완전/유사 중복 검사, 운송장 탐지·마스킹·AI 시각 검토, bbox 자동 후보+보정·검토 이미지, 실물 ID/클래스 수량, 실물 단위 분리, 50 epoch MPS experimental 학습, 가중치·loss 그래프, 신규 141장 추론·JSON, 코드/원본 보존 검증.

**보류/미완료:** 신규 141장 정상·불량 최종 판정, HOLD 17장 추가 검토, 인적 개인정보·라벨 검수, 충분한 독립 평가 표본, 정식 학습·성능 지표·confusion matrix, 2단계 불량 모델, 로봇 좌표 보정·실제 제어. 카메라 실기 검증 여부는 위 실제 실행 상태에 따릅니다.

구현 참고: [Ultralytics 학습 옵션](https://docs.ultralytics.com/modes/train/), [검증 모드](https://docs.ultralytics.com/modes/val/). 현재 설치된 trainer 소스도 확인하여 `val=False`만으로 끝의 validation이 완전히 차단되지 않는 부분을 experimental subclass에서 처리했습니다.
'''
(O/'training_report.md').write_text(report);(V/'REPORT.md').write_text(report);(V/'README.md').write_text(report)
manifest={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in O.iterdir() if p.is_file() and p.name!='deliverables.json'};(O/'deliverables.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print('Packaged',len(manifest),'deliverables into',O)

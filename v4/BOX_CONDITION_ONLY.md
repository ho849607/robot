# V4 박스 외관 파손 판정

운송장 위치와 상자 방향은 판정에 사용하지 않습니다. 박스가 보이고 외관상 찌그러짐·찢어짐 등 구조 손상이 보이면 `box_defect`, 외관 손상이 보이지 않으면 `box_normal`입니다. 화면에서 판단하기 어려우면 `REVIEW`입니다. 운송장은 사용자의 요청에 따라 사진에서 가리지 않습니다.

## 실제 확인한 자료

- 받은 Windows 패키지의 `label_detector_best.pt` SHA-256은 `5c666175a1ff3091cd262c88b3fd3868d5cc331d5832523f76e9b24bd29b9352`이며 제공된 `BUILD_MANIFEST.json`과 일치합니다. 이 모델은 `box`, `label_top`, `label_side` 검출기로, 파손 분류 가중치는 패키지에 없습니다.
- Drive에는 기존 박스 사진 141장과 대응 영역 라벨 141개, 추가 촬영 1장, 생성 `dented` 50장, `wet` 50장이 있습니다. 박스와 운송장 영역 라벨은 파손 정답이 아닙니다. `wet`은 자동 파손 학습에서 제외합니다. 기존 검출기로는 추가 촬영 1장과 생성 `dented`의 23장을 검출하지 못했습니다.
- `Gabriel8/cardboard-box-anomaly-detection`의 `bad` 사진을 직접 확인하니 다수가 조립 전 평평한 골판지였습니다. 파손 정답으로 사용하면 기준이 바뀌므로 기본 학습 경로에서 차단했습니다. 이 데이터의 원래 과제는 이상 탐지이며 비상업 라이선스입니다.
- 공개 [PackageDamage 모델](https://huggingface.co/cvtechniques/PackageDamage)은 `Normal`/`Damaged` 박스를 직접 검출합니다. MIT 모델 카드이며, 원천 학습 자료의 권리는 별도로 확인해야 합니다. 제공된 기존 사진 141장, 생성 찌그러짐 50장, 추가 사진 1장을 시험한 결과 80% 점수 기준 정상 131장, 불량 47장, 재검토 14장이었습니다. 생성 자료와 원본 3개 실물 상자 중심의 제한된 확인이며 실물 파손에 대한 독립 정확도가 아닙니다. 추가 사진은 박스를 찾았지만 69.6%로 `REVIEW`입니다.
- 별도 5 epoch 미세 학습 실험은 원본 정상 실물 상자 그룹 3개와 생성 파손 원본 그룹 14개를 분리해 진행했습니다. 보류된 정상 실물 상자 46장의 80% 이상 정상 판정이 공개 모델 44장 → 미세 학습 모델 42장으로 악화했고, 보류된 합성 파손 4장의 확정 불량은 둘 다 3장이었습니다. 추가 사진 역시 두 모델 모두 `REVIEW`이며 점수가 떨어졌습니다. 실물 파손 검증셋이 없으므로 새 모델을 배포에 채택하지 않았습니다. 비교 세부 사항은 `v4/reports/box_damage_trial_20261204.json`에 기록했습니다.

## 현재 실행 경로

```powershell
python -m pip install -r requirements.txt huggingface_hub
python v4/download_public_damage_model.py
$env:PARCELVISION_PACKAGE_DAMAGE = 'C:\path\to\robot\v4\models\package_damage_public_best.pt'
.\.venv\Scripts\python.exe v3\scripts\dashboard_server.py --port 8790 --autostart none
```

또는 `v4/build_box_condition_windows.py --out /path/to/ParcelVision_v4_box_condition_windows.zip`으로 생성한 별도 Windows 패키지에서 `setup_windows.bat`과 `start_windows.bat`을 실행합니다. `http://127.0.0.1:8790/`은 **실행한 컴퓨터**의 주소입니다. 사진을 업로드해 확인한 뒤 카메라를 시작하세요. 80% 미만은 `REVIEW`이며 로봇팔 자동 작동은 꺼져 있습니다. 이 공개 모델을 사용한 결과는 사용자 데이터를 추가 학습한 결과가 아닙니다.

## 추가 학습 조건

`v4/prepare_local_box_review.py`로 기존 141장과 추가 사진, 생성 `dented`의 검토용 후보를 만듭니다. 검출 실패 사진은 출력에서 빠지므로 원본과 누락 목록을 확인하세요. 같은 실물 박스와 같은 생성 원본을 동일 그룹으로 묶고, 실제로 보이는 파손 여부를 사진마다 확인하세요. 생성 사진은 학습 전용입니다. 정상과 파손 **각각 독립 실물 박스**로 검증·시험 사진을 확보해야 새 체크포인트의 신뢰성을 평가할 수 있습니다. 지금 제공된 자료에는 실물 파손 박스 검증·시험 그룹이 없으므로 새 분류 가중치의 최종 학습·성능 보증을 완료했다고 표시할 수 없습니다.

사람이 검토한 이진 분류 CSV 형식은 `image,class,group,source,split,confirmed,license`입니다. `v4/train_binary_condition.py`는 클래스마다 `train/val/test`에 독립 실물 그룹 2개 이상을 요구하고, 생성 자료를 `train`에만 허용합니다. 추가 실물 파손 사진이 확보되면 해당 경로로 새 모델을 학습하고 `v4/compare_binary_condition.py`로 동일한 미사용 실물 사진에 대해 기존 공개 모델 기반 결과와 비교하세요. 비공개 사진과 모델 가중치는 public GitHub에 커밋하지 않습니다.

# V4 후속 검증 및 개선 (2026-12-04)

기준: c9f4859. 기존 학습 결과/가중치는 변경하지 않는다.

## 변경 사항

- 기본 판정은 지도학습 보수 모드. 운송장 위치는 Model A로 평가하고, 외관 모델이 없으면 최종 외관 REVIEW. 외관 참고 모드에서는 CLIP의 추정 정상/불량을 보여주되 최종 외관을 확정하지 않는다. 운송장 옆면 위반은 DEFECT 유지. 미측정 외관 점수는 null. 모델 로드만으로 condition_verified=true를 주장하지 않는다.
- 사진 검토의 AI 자동 확정 버튼은 V4 라벨 판정이 있는 기록에서 차단. 실제 육안 확인 후 직접 클래스 선택. 기존 사람 확정 데이터는 덮어쓰지 않는다.
- 기존 평가의 69장 중 골판지 상자는 실물 1개(46장). 필터 수정에 사용된 기존 테스트 분할은 개발 평가로 재분류. 기존 수치는 역사적 기록이며 신규 독립 검증 결과가 아니다.
- 75프레임 영상은 동일 실물의 사진 3장을 재생한 것: 물리적 3개 상자 추적 시험이 아니다. 사진 추론 평균 시간은 컨베이어 전체 지연과 다르며, 웹캠 마지막 샘플 오탐 수는 전체 세션 오탐률이 아니다.
- 기존 JSON의 images 119/59/63은 원본 집계이며 배경 패치 16/6/6을 추가하면 135/65/69. 새 audit은 두 집계를 분리한다.

## 실제 외관 데이터 준비

기존 데이터 루트 아래 condition_real/<실물ID>/<사진> 폴더를 선택적으로 추가 가능. 동일 실물은 원래 그룹 ID를 그대로 재사용하고 다른 split에 중복 배치하지 않는다. 새 실물마다 고유 ID를 부여한다. 새 폴더 사진은 상자 전체가 충분히 보이는 단일 상자 크롭으로 준비한다. init으로 만든 CSV의 source/condition/confirmed/split은 직접 확인하여 기입한다. 각 학습 클래스마다 train, val, test에 독립 실물 그룹이 필요하며, 생성 이미지는 train 전용이다. 기존 resolved_manifest의 분할을 유지하고 추가 행만 병합한다. 기존 확정값을 덮어쓰지 않는다.

권장 초기 수집: 정상, 찌그러짐, 찢어짐, 젖음 각각 독립 실물 5개 × 20장 = 400장. 같은 상자를 파손 전후에 촬영했다면 같은 그룹이다. 실물 수를 더 확보하면 평가 신뢰성이 높아진다. 현재 Model B는 미학습 상태이며 비닐 택배도 골판지 탐지기의 제외 대상일 뿐, 비닐 검사 모델이 아니다.

## 새로운 동결 평가

v4/evaluate_fresh.py는 기존 전체 원본 manifest와 새로운 원본 CSV를 비교하여 그룹 및 정확한 SHA-256 중복을 차단한다. 재촬영/유사 이미지·그룹 진위는 사람이 별도 확인해야 한다. 새 CSV 헤더: image,label,group,source,confirmed. image 및 label은 새 root 상대 경로. YOLO 0=box, 1=label_top, 2=label_side. 비박스 사진은 사람이 확인한 빈 txt 라벨. 한 사진당 상자 하나 또는 비박스만 사용. 실물 3개 이상, 적합/부적합/검토/비박스 모두 포함. EXIF 보정 좌표 기준.

실행 예시 (경로 및 SHA는 실제 값으로 지정):
```bash
.venv/bin/python v4/evaluate_fresh.py \
 --root /path/to/new_real_test \
 --manifest /path/to/new_real_test/fresh.csv \
 --old-root v4_data/drive_raw \
 --old-manifest /path/to/previous_resolved_manifest.csv \
 --weights v4/models/label_detector_best.pt \
 --expected-sha256 5c666175a1ff3091cd262c88b3fd3868d5cc331d5832523f76e9b24bd29b9352 \
 --expected-guard-sha256 ACTUAL_CLIP_SHA256 \
 --report v4/reports/fresh_real_test.json
```
guard가 실제 비활성인 경우에만 none을 지정한다. 예: macOS에서 shasum -a 256 v3/models/clip_vit_b32_condition.pt 로 확인. 기존 모델 가중치와 guard를 고정하고 결과를 보고 수정하면 다음 최종 평가에는 또 다른 미사용 데이터를 사용한다. 신규 보고서와 가중치는 현재 미생성. 기존 평가 재실행은 v4_development_recheck.json으로 기록된다.

## 검증/배포

추가 회귀 테스트는 코드에 포함. 변경 브랜치에서 실제 Mac/Windows 모델 추론과 전체 테스트 실행이 필요하다. 원본/개인정보/가중치는 공개 Git에 업로드하지 않는다. 기존 Windows ZIP 재빌드 필요. robot_ready=false 유지.

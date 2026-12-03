# ParcelVision AI — 작업 인수인계 문서 (HANDOFF.md — V3 Windows 호환성 및 오프라인 상태 판별 반영본)

- **최종 갱신 시각**: `2026-12-03 19:05 KST`
- **프로젝트 루트**: `/Users/choeseongho/.gemini/antigravity/scratch/ParcelVision`
- **독립 가상환경**: `/Users/choeseongho/.gemini/antigravity/scratch/ParcelVision/.venv` (Python `3.11.13`, PyTorch `2.15.0`, Ultralytics `8.4.220`, OpenCV `5.1.0`)
- **Windows 배포 패키지**: `/Users/choeseongho/Desktop/ParcelVision_v3_Windows.zip` (`159.81 MB`, 총 `11`개 파일, 외부 네트워크/심볼릭 링크 무의존 오프라인 구성)
- **보존 원칙 준수**:
  - `raw_data/`(비닐 소포 72장 + 영상 1개), `v1` 산출물, `v2` 산출물(`v2/raw_new/` 골판지 상자 141장, `v2/masked/`, `v2/reports/`, 50 Epoch 가중치)을 **삭제·수정·재학습 없이 100% 보존**.
  - 1단계 객체 탐지 가중치 `v2/models/parcel_detector_experimental_best.pt` 무결성 유지 (`SHA-256: 4971236351611cecee116c152fe6fb70a04f50bacf35d6c0385102d7c7df0a6c`).

---

## 1. 단계별 누적 완료 현황 (V1 → V2 → V3 + Windows 호환 패치)

### V1 & V2 완료 산출물 (보존됨)
- **통합 매니페스트 (`v2/reports/manifest.csv`, 213장)**: `bag_001`(72장, `bag_normal`), `box_001`(43장, `REVIEW`), `box_002`(52장, `REVIEW`), `box_003`(46장, `REVIEW`).
- **운송장 개인정보 솔리드 마스킹 (`v2/masked/`, 213장)** 및 **신규 141장 그룹 분리 추론 분석 (`v2/inference_v2_full/report.md`)**.
- **50/50 Epoch 단일 클래스(`0: parcel`) 실험 가중치**: `v2/models/parcel_detector_experimental_best.pt` (`5.45 MB`).

### V3 실시간 대시보드 & Windows 오프라인 정상·불량 보조 판별 (`v3/`)
1. **2단계 순수 PyTorch 오프라인 상태 판별기 (`v3/scripts/condition_analyzer.py` + `v3/models/clip_vit_b32_condition.pt`)**
   - 기존 Windows 노트북에서 발생하던 `open_clip` / `huggingface_hub` 온라인 다운로드 차단 및 Windows 심볼릭 링크 권한 오류(`WinError 1314`)를 원천 해결하기 위해, OpenAI CLIP `ViT-B-32-quickgelu` 비전 인코더(`fp16`)와 사전 계산된 5클래스(`bag_normal`, `bag_tear`, `box_normal`, `box_dent`, `box_tear`) + 택배 유무(`parcel_present` vs `empty_background`) 텍스트 임베딩을 단일 가중치 파일(`v3/models/clip_vit_b32_condition.pt`, `167.62 MB`)로 추출·내장.
   - `PureCLIPVisionTower` 순수 `torch.nn` 구현으로 `open-clip-torch` / `huggingface_hub` 패키지 및 인터넷 연결 없이 100% 오프라인 동작.
   - **안전장치(Fail-Safe)**: 1단계 또는 2단계 가중치 누락·손상·추론 예외 발생 시 절대로 `NORMAL`로 처리하지 않고 즉시 `ERROR` 또는 `REVIEW`로 표기.
   - **빈 배경 오판 방지**: 1단계 YOLO 미검출 시 `check_parcel_presence() < 0.72`이면 전경 폴백 박스를 생성하지 않고 `NO_PARCEL_DETECTED` (`parcel_count: 0`, 상자 대시보드 업로드 시 `REVIEW`)로 반환.
   - **주의**: 본 2단계 판별기는 확정 라벨 학습 모델이 아닌 실험용 Zero-Shot 보조 판별기(`condition_source: "offline_clip_vit_b32_experimental"`)이며 확정 정확도로 발표하지 않음 (`robot_ready: false` 고정).
2. **크로스플랫폼 디바이스 자동 전환 및 한글 경로 대응 (`v3/scripts/engine_v3.py`)**
   - `Path(__file__).resolve().parents[2]` 기준 상대 경로만 사용하여 Mac 프로젝트 폴더 접근 없이 독립 실행.
   - `select_device()`: Windows(`sys.platform == "win32"`)에서 `mps`가 전달되더라도 무시하고 `torch.cuda.is_available()` 여부에 따라 CUDA(`"0"`) 또는 CPU(`"cpu"`)로 자동 전환.
   - Windows 한글 경로(`바탕 화면` 등) 깨짐 방지를 위한 `np.fromfile` / `cv2.imdecode` 기반 `imread_safe`·`imwrite_safe` 및 Windows 웹캠 `cv2.CAP_DSHOW` 우선 연결 적용.
   - **시각화 색상 규칙**: `NORMAL` **초록색 `BGR(0,200,0)`**, `DEFECT` **빨간색 `BGR(0,0,235)`**, `REVIEW` / `NO_PARCEL_DETECTED` **노란색 `BGR(0,255,255)`**, `ERROR` **주황빨강 `BGR(0,140,255)`**.
3. **통합 웹 대시보드 (`v3/scripts/dashboard_server.py`, `http://127.0.0.1:8790`)**
   - 실시간 카메라(`condition_mode="ai_clip"`), 단일 사진 업로드 판별(`/api/analyze_photo`), 상자 대시보드 다중 업로드·일괄 재판별(`/api/review/upload_box`, `/api/review/run_ai_all`) 모두에서 동일한 오프라인 2단계 판별 동작.
   - `--open-browser` 플래그로 HTTP 소켓 바인딩 완료 직후 기본 브라우저를 안전하게 오픈(Windows 초기 로딩 레이스 컨디션 제거).
4. **Windows 배포 패키지 (`v3/scripts/build_windows_package.py` → `/Users/choeseongho/Desktop/ParcelVision_v3_Windows.zip`)**
   - 순수 ASCII + CRLF 줄바꿈으로 작성된 `setup_windows.bat` 및 `start_windows.bat` 포함 (`cmd.exe` CP949 한글 인코딩 파싱 오류 원천 차단).
   - `.venv`, 개인정보, 원본 사진/영상, API Key, `.env`, 학습 로그, `open_clip_cache` 유출 `0건` 검증 완료.

---

## 2. 호환성 및 시나리오 검증 요약 (`v3/reports/windows_compat_full_report.json`)

| 검증 항목 | 상태 | 결과 요약 |
|---|---|---|
| 독립 폴더 압축 해제 실행 (CPU 오프라인) | **PASS** | 임시 클린룸 폴더에서 Mac 원본 경로 참조 없이 1·2단계 모델 로드 및 추론 성공 |
| Windows 디바이스 자동 전환 (`select_device`) | **PASS** | CUDA 가용 시 `"0"`, `mps` 오입력 시 `"0"`/`"cpu"` 전환, 미지원 시 `"cpu"` 확인 |
| 4종 시나리오 판별 (단일 업로드 & 상자 대시보드) | **PASS** | 정상 상자=`NORMAL`(`box_normal`, 92.6%), 찌그러진 상자=`DEFECT`(`box_dent`, 88.8%), 찢어진 상자=`DEFECT`(`box_tear`, 78.6%), 빈 배경=`NO_PARCEL_DETECTED` / `REVIEW` |
| 모델 로드/추론 실패 시 Fail-Safe | **PASS** | 1단계·2단계 가중치 누락 시 `NORMAL` 오판 없이 `ERROR` 반환 확인 |
| 로컬 141장 캐시 vs 실모델 추론 대조 | **PASS** | 캐시 초기화 후 순수 실시간 재추론(`3.46초`) 결과 기존 캐시와 `141/141` 일치 (`NORMAL 140, DEFECT 1`) |
| 실시간 카메라(`camera:0`) 상태 판별 연동 | **PASS** | `RUNNING`, `condition_mode="ai_clip"`, `11.7 FPS`, `40.28 ms` |
| `.bat` 스크립트 인코딩·문법 점검 | **PASS** | 순수 ASCII(`byte < 128`) + CRLF 및 `--open-browser` 연동 확인 |
| 실제 Windows 물리 PC 실기 실행 | **NOT_TESTED** | 현재 개발 환경이 macOS이므로 실제 Windows OS 상의 `cmd.exe` 및 `DirectShow` 웹캠 실기 구동은 `NOT_TESTED`로 명시 |

---

## 3. 실행 명령어 모음

### macOS 로컬 실행
```bash
/Users/choeseongho/.gemini/antigravity/scratch/ParcelVision/.venv/bin/python \
  /Users/choeseongho/.gemini/antigravity/scratch/ParcelVision/v3/scripts/dashboard_server.py \
  --host 127.0.0.1 --port 8790 --autostart camera:0
```

### Windows 배포 패키지 재빌드 및 통합 검증
```bash
# Windows 배포 ZIP 재생성 (/Users/choeseongho/Desktop/ParcelVision_v3_Windows.zip)
/Users/choeseongho/.gemini/antigravity/scratch/ParcelVision/.venv/bin/python \
  /Users/choeseongho/.gemini/antigravity/scratch/ParcelVision/v3/scripts/build_windows_package.py

# 독립 임시 폴더 압축 해제 기반 호환성 전체 검증
/Users/choeseongho/.gemini/antigravity/scratch/ParcelVision/.venv/bin/python \
  /Users/choeseongho/.gemini/antigravity/scratch/ParcelVision/v3/scripts/verify_windows_compat.py
```

### Windows 팀원 PC 실행 방법
1. `ParcelVision_v3_Windows.zip`을 바탕화면 등 원하는 폴더에 **모두 압축 풀기** (ZIP 내부에서 바로 실행 금지)
2. `setup_windows.bat` 더블클릭 (최초 1회 — `.venv` 생성 및 패키지 설치)
3. `start_windows.bat` 더블클릭 (`http://127.0.0.1:8790` 자동 실행)

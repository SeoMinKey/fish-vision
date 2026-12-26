# fish-vision

`ODROID-H3` (Intel Celeron N5105 / x86_64, Ubuntu 헤드리스) 기반 **어항 엣지 비전 AI 모니터링 시스템**입니다.

## 주요 기능

- **실시간 웹 관제 UI (`FastAPI` + `MJPEG`)**: 브라우저에서 다각형 어항 ROI, 사각형 여과기 출수구 ROI, 탐지 임계값을 조정하고 `roi_config.json`에 영구 저장
- **듀얼 탐지 엔진**:
  - `OpenVINO YOLO11n` (`FP16`) 기반 체리새우 객체 탐지
  - `OpenCV` (`HSV` + `CIE LAB a-채널` + `Top-Hat`) 기반 색상 필터 및 초안 데이터셋 라벨 생성
- **지표 API (`GET /api/status`)**: `shrimp_count`, `activity_score`, `filter_flow_score`, `filter_status` 제공
- **준자동 데이터셋 수집 (`POST /api/capture` / 단축키 `S`)**: 오버레이 없는 원본 이미지와 YOLO 라벨 저장

## 저장소 정책 (`.gitignore`)

로컬 데이터셋(`dataset/`), 학습 모델 가중치(`model/`, `*.pt`, `*.bin`, `*.xml`), 가상환경(`venv/`), 개인 환경 설정(`roi_config.json`, `.env`)은 저장소에 포함하지 않고 서버에서만 관리합니다.

## 로컬 실행

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn stream_server:app --host 0.0.0.0 --port 8000
```

- 웹 UI: `http://<SERVER_IP>:8000`
- 상태 API: `http://<SERVER_IP>:8000/api/status`
- MJPEG 스트림: `http://<SERVER_IP>:8000/video`

## CI/CD 자동 배포 (`ODROID-H3`)

`main` 브랜치에 푸시되면 GitHub Actions Self-Hosted Runner(`odroid-h3`)가 아래 단계를 자동 실행합니다.

1. `/home/smk/fish-vision`에서 `git fetch origin main && git reset --hard origin/main`
2. `py_compile` 문법 검사
3. `systemctl --user restart fish-vision.service` 재시작
4. `http://127.0.0.1:8000/api/status` 헬스체크

# 🩺 독성생물 응급 판별 (오프라인 독성생물·식물 위급도 진단 시스템)

물리거나 쏘이거나 독초에 닿았을 때, 원인과 위급한 정도를 알려 주는 앱입니다.
과학융합 트랙(AI + 과학·수학·공학) 출품용 프로토타입입니다.

> ⚠️ 교육·연구용 프로토타입입니다. 의료기기가 아니며 진단을 대체하지 않습니다.
> 위급하다고 느끼면 앱 결과와 관계없이 즉시 119에 신고하세요.

## 온라인 체험판
배포 후 받은 `https://….streamlit.app` 링크로 누구나 열 수 있습니다.
체험판은 클라우드에서 돌아가므로 CLIP 대신 OpenCV 분석으로 동작하고, 실제 119 문자 연결은 꺼져 있습니다.

## 기기에서 오프라인으로 실행 (대회 시연용)
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-ai.txt # 오프라인 AI까지 설치
python setup_offline_model.py      # 인터넷 되는 곳에서 최초 1회 (CLIP 다운로드 + INT8 양자화)
streamlit run app.py               # 이후 비행기 모드에서도 실행 가능
```

## 파일 구성
| 파일 | 역할 |
|---|---|
| `app.py` | 앱 본체 (생태계 사전확률 · 비전 분석 · 베이즈 추론 · 엔트로피 질문 · 위급도 수식) |
| `emergency_119.py` | 119 긴급 신고 모듈 (신고 전문 · 문자/전화 · 음성 대리 신고 · 상황실 시뮬레이터) |
| `setup_offline_model.py` | 오프라인 AI 모델 1회 설치 스크립트 |
| `requirements.txt` | 기본 패키지 (클라우드 체험판용) |
| `requirements-ai.txt` | 기본 + 오프라인 AI 패키지 (기기 실행용) |

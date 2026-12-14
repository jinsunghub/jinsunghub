# LAYA · 한국어 보행 조건 모델 학습과 평가

**Korean route preference extraction** · Python · PyTorch · Safetensors

“조명이 밝은 길로 가고 싶은데 계단은 조금 있어도 돼요.” 이 요청에서 계단을 무조건 제외하면 걸을 수 있는 길이 사라질 수 있습니다. LAYA는 길찾기 요청을 여덟 항목으로 나누고, 회피와 최소화처럼 경로 선택을 바꾸는 표현을 구분합니다.

[SafeAlley](../safealley/)의 외부 조건 판단 API를 사내에서 실행할 수 있는 모델로 대체할 수 있는지 검토한 **4차 학습 실험의 공개용 소스**입니다. 저는 학습 데이터 구성, 모델 학습·평가, 체크포인트 선정과 결과 정리를 맡았습니다.

## 30초 데모

Python 3.12에서 별도 설치 없이 실행할 수 있습니다.

```bash
python demo.py
```

원본 생성기가 복합 요청, 작성 중인 문장, 길찾기 요청이 아닌 문장을 합성합니다. 아래는 첫 예시의 **합성 정답**입니다. 모델을 실행한 예측값이 아닙니다.

| 거리 | 안전 | 가로등 | CCTV | 계단 | 건널목 | 육교 | 시간 |
|---|---|---|---|---|---|---|---|
| skip | skip | apply | skip | minimize | skip | skip | skip |

## 실험에서 확인한 것

- **평가 단위** · 한 문장의 여덟 조건이 모두 맞아야 정답으로 집계합니다. 요청 누락, 불필요한 조건 추가, 방향 오류를 따로 기록합니다.
- **모델 선택** · 고정 검증셋에서 학습 후반의 일치율 하락을 확인하고 이전 체크포인트를 선택했습니다. 조건 누락이 줄어도 과잉 적용은 늘 수 있어 두 지표를 함께 봤습니다.
- **학습 재개** · 옵티마이저 상태와 난수 상태를 복원한 결과가 중단 없이 학습한 결과와 같은지 작은 모델로 검증합니다.

| 살펴볼 코드 | 역할 |
|---|---|
| [synthetic4.py](synthetic4.py) · [questions.json](questions.json) | 문장 합성, 조건별 허용값과 정답 일관성 검증 |
| [train4.py](train4.py) · [cpu_offload.py](cpu_offload.py) | 학습 루프, CPU에서 AdamW 상태 관리 |
| [evaluate4.py](evaluate4.py) | 문장 전체 일치율과 조건별 오류 분석 |
| [checkpoints4.py](checkpoints4.py) · [tests](tests) | 저장 도중 실패, 무결성 검사, 재개 시 상태 검증 |

## CPU 테스트

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run_tests.py
```

## 공개 범위

원본 학습·평가 모듈을 유지하고 개인 경로, 자동 디스크 탐색, 로컬 실행 배치와 이력을 정리했습니다. 데모와 공개 파일 무결성 목록은 이 저장소용으로 추가했습니다. 원본 학습·평가 데이터, 기존 모델과 토크나이저, 사내 실행 환경은 포함하지 않습니다. 전체 GPU 학습은 호환되는 이전 단계 학습 키트와 체크포인트가 필요한 실험 기록입니다. CPU 테스트는 학습 코드의 동작을 검증하며 원본 모델의 성능을 재현하지 않습니다.

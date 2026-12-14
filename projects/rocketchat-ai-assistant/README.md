# Rocket.Chat AI Assistant · 업무 보고 비서

**Local LLM · FastAPI · PostgreSQL · Rocket.Chat · Docker**

자유 형식으로 쓴 업무 보고에서 항목, 상태, 진행률을 추출합니다. 모델이 틀리게 읽은 숫자가 팀의 공식 기록으로 남지 않도록, **작성자가 확인한 보고만** 공유합니다.

## 보고 한 건의 흐름

> 오늘 검색 화면 테스트 10개 중 7개를 끝냈고, 나머지는 내일 확인할게요.

아래는 동작을 설명하기 위한 가상 예시입니다.

| 단계 | 사용자에게 보이는 내용 |
|---|---|
| 개인방 입력 | 메신저에서 평소처럼 업무를 보고합니다. |
| 초안 미리보기 | 검색 화면 테스트 · 진행 중 · 70% |
| 수정 및 확인 | 작성자가 수치와 업무명을 검토합니다. 초안만 작성한 상태에서는 팀에 게시되지 않습니다. |
| 공유 및 조회 | 확정한 보고를 저장하고 팀 채널에 게시합니다. 이후 업무별 현황을 조회합니다. |

## 구현에서 살펴볼 부분

- [자연어 초안](backend/app/rocketchat/draft.py) · [로컬 모델](backend/app/llm/local.py) — 여러 업무가 섞인 문장에서 진행률이 다른 업무로 넘어가지 않도록 초안을 구성합니다.
- [검토 화면](backend/app/rocketchat/review_ui/) · [게시 처리](backend/app/rocketchat/chat_publication.py) — 작성자와 대상 초안을 확인하고, 수정 이후 게시되는 본문을 관리합니다.
- [게시 테스트](backend/tests/test_chat_direct_publish.py) — 다른 작성자, 오래된 초안, 수정이 필요한 미완성 보고 등에서 게시를 거부하는지 확인합니다.

## 로컬에서 확인하기

이 폴더에서 실행합니다. Python 3.12 기반의 테스트는 임시 SQLite DB와 모의 모델을 사용하므로 Rocket.Chat 서버나 모델 가중치 없이 실행할 수 있습니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
(cd backend && python -m pytest -o addopts='' -q)
```

### 웹 대시보드 데모

첫 번째 터미널에서 위 가상환경을 활성화합니다.

```bash
cd backend
LLM_PROVIDER=mock AUTH_MODE=demo python -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

두 번째 터미널에서 Node.js 24와 pnpm 11을 사용합니다.

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm exec vite --host 127.0.0.1
```

[대시보드](http://127.0.0.1:5173)와 [API 문서](http://127.0.0.1:8002/docs)를 확인합니다. 모의 모델은 화면과 저장 흐름을 확인하는 용도입니다. 실제 자연어 처리는 Ollama에서 `gemma3:4b`를 준비한 뒤 `LLM_PROVIDER=local`로 실행합니다.

### Rocket.Chat 연동

[채팅 전용 구성](rocketchat/compose.yml)은 웹 데모와 별개입니다. Docker와 Ollama가 있는 로컬 테스트 환경에서만 사용하세요. 운영 중인 채팅 서버나 실제 계정을 연결하지 마세요.

```bash
cd rocketchat
python setup.py init
docker compose --env-file .local/compose.env up -d reportdb mongodb rocketchat
# Rocket.Chat 초기화가 끝난 뒤 실행
python setup.py provision
python provision_team.py
docker compose --env-file .local/compose.env up -d --build review
# 검토 서비스의 DB 마이그레이션이 끝난 뒤 실행
docker compose --env-file .local/compose.env up -d --build worker
```

## 공개 범위

사내 시연용 원본에서 계정, 채팅 기록, 백업 볼륨, 사내 평가 데이터와 배포 이력을 제외하고 예제 이름과 조직 정보를 바꿨습니다. 로컬에서 생성하는 `.local/`은 계정 정보가 포함되므로 공유하지 마세요. 데모 인증은 개발용입니다. 공개 서버에서 사용하지 마세요.

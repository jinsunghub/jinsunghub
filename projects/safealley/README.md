# SafeAlley · 자연어로 찾는 보행 경로

**K-Geo Festa 2026 시연** · React · TypeScript · Cesium · FastAPI · PostGIS

> 역에서 도서관까지 조금 돌아가도 좋으니 계단을 피하고 가로등이 많은 길로 안내해 줘.

이 요청을 받으면 먼저 **어느 역과 어느 도서관인지** 확인합니다. 같은 이름을 가진 아파트나 시설이 여러 곳일 때 첫 검색 결과를 그대로 쓰면 목적지가 달라질 수 있습니다. 사용자가 지도에서 위치를 확정한 다음, 최단 경로와 선호를 반영한 경로를 나란히 비교합니다.

## 입력에서 추천까지

| 단계 | 처리 방식 | 코드 |
|---|---|---|
| 1. 요청 미리보기 | 입력 중인 문장에서 거리·안전시설·계단 등 여덟 가지 조건을 추적합니다. 미완성 문장과 철회한 조건을 구분합니다. | [미리보기](backend/app/services/laya_preview_service.py) |
| 2. 장소 확정 | 이름이 같은 후보를 구분하고 지도에서 선택한 출발·도착 지점을 사용합니다. | [장소 검색](backend/app/services/place_service.py) |
| 3. 경로 계산 | 구조화된 요청을 검증하고 보행 그래프에서 최단·맞춤 경로를 계산합니다. | [경로 비교](backend/app/services/route_ranking_service.py) · [탐색](backend/app/services/routing/astar.py) |
| 4. 추천 근거 | 거리와 건널목, 조명, CCTV 등 경로별 지표를 비교해 사용자가 선택의 근거를 확인하게 합니다. | [지표](backend/app/services/route_metrics.py) · [조건 카드](backend/app/services/condition_cards.py) |

**[LAYA](../laya-llm/)와의 관계** · LAYA는 입력 중 조건을 분류하는 모델입니다. 실제 경로 요청에서는 Gemma가 장소와 시간 등 요청을 구조화하고, 경로 탐색기가 지도를 따라 이동 경로를 계산합니다. 두 단계는 별도로 동작합니다.

저는 자연어 요청과 화면에 표시되는 경로가 일치하는지 검증했습니다. 동명 장소 오차를 발견한 뒤에는 출발지와 도착지를 각각 바꿔 선택 좌표가 경로에 반영되는지 확인했습니다.

## 원천 데이터 없이 검증하기

이 폴더에서 시작합니다. Python 3.12와 Node.js 24에서 확인했습니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
(cd backend && python -m pytest -q --ignore=tests/integration)
(cd frontend && npm ci && npm test && npm run test:cesium && npm run build)
```

## PostGIS 통합 테스트

실제 데이터가 없는 **새 테스트 DB**에서만 실행하세요. 테스트는 전용 그래프를 생성하고 정리합니다. 아래 명령은 로컬 Docker에 일회성 PostGIS를 띄웁니다. 기존 55946 포트를 점유한 서비스가 있다면 빈 포트를 선택하세요.

```bash
(
  set -eu
  export DB_HOST=127.0.0.1 DB_PORT=55946 POSTGRES_USER=safealley POSTGRES_DB=safealley
  export POSTGRES_PASSWORD="$(openssl rand -hex 24)"
  db=$(docker run --rm -d -e POSTGRES_USER -e POSTGRES_DB -e POSTGRES_PASSWORD \
    -p "127.0.0.1:$DB_PORT:5432" postgis/postgis:17-3.5)
  trap 'docker stop "$db" >/dev/null' EXIT
  python -m pip install -r data_pipeline/requirements.txt
  for i in $(seq 1 60); do
    docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$db" psql -h 127.0.0.1 -U safealley -d safealley -c 'SELECT postgis_version()' >/dev/null 2>&1 && break
    sleep 1
  done
  (cd backend && python -m alembic upgrade head && python -m pytest -q)
  (cd data_pipeline && python -m pytest -q)
)
```

## 서비스 실행 범위

- [Compose 구성](docker-compose.yml)을 사용할 때는 `.env.example`을 `.env`로 복사하고 새 DB 비밀번호를 설정합니다. `docker compose up -d --build database backend frontend`로 시작합니다. 기본 주소는 [지도](http://127.0.0.1:3000)와 [API 문서](http://127.0.0.1:8000/docs)입니다.
- 지도에서 경로를 찾으려면 [데이터 파이프라인](data_pipeline/cli.py)으로 해당 지역의 보행 그래프와 시설 데이터를 준비해야 합니다. 빈 DB만으로는 실제 경로가 나오지 않습니다. 자연어·음성 모델과 외부 서비스 키는 별도입니다.
- 사내 배포 설정, 모델 가중치, 운영 DB, 원본 평가셋, 로고와 개인 식별 정보는 제외했습니다. 공개 데이터의 출처와 재사용 조건은 [NOTICE](NOTICE.md)에 정리했습니다. 원본이 필요한 검사와 선택적 프록시 검사는 해당 환경이 없으면 건너뜁니다.

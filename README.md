<details name="jinsunghub-profile-language">
<summary><strong>한국어</strong></summary>

# 안녕하세요, 김진성입니다

**AI 엔지니어 · 인하대학교 컴퓨터공학과**

한국어 이해와 정보 검색, 컴퓨터 비전 분야의 AI 시스템을 개발하고 평가합니다. 기대와 다른 결과가 나오면 어느 단계에서 오류가 생겼는지 추적합니다. 예를 들어 길찾기 앱이 엉뚱한 길을 안내했다면, 모델이 “계단은 피하고 싶다”는 요청을 놓쳤는지, 지도에서 이름이 같은 다른 아파트를 골랐는지부터 확인합니다.

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/jinsunghub?tab=repositories)
[![대표 프로젝트](https://img.shields.io/badge/%EB%8C%80%ED%91%9C_%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8-215C90?style=flat-square)](#대표-프로젝트)
[![경력](https://img.shields.io/badge/%EA%B2%BD%EB%A0%A5-086B61?style=flat-square)](#경력)
[![수상](https://img.shields.io/badge/%EC%88%98%EC%83%81-8F5517?style=flat-square)](#수상)

---

## 요즘 하는 일

- **엘티메트릭 AI 개발 인턴**으로 로컬 언어 모델과 공간정보 서비스를 다루고 있습니다. (2026.09–2026.12)
- 불필요한 우회나 영상 경보 누락처럼 모델 오류가 사용자에게 미치는 영향을 어떻게 측정할지 연구하고 있습니다.
- 인하대학교에서 컴퓨터공학과 함께 **인공지능반도체공학**을 공부하고 있습니다.

---

## 대표 프로젝트

### [LAYA](https://github.com/jinsunghub/laya-llm) — 한국어 길찾기 요청에서 보행 조건 추출

*엘티메트릭 · SafeAlley · 2인 팀*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Safetensors](https://img.shields.io/badge/Safetensors-39465F?style=flat-square)

- SafeAlley의 외부 Jev API를 **사내에서 실행할 수 있는 언어 모델**로 대체할 수 있는지 알아보기 위해 LAYA를 학습하고 평가했습니다. 학습셋과 검증셋에 쓰이는 요청 표현과 장소명이 서로 겹치지 않도록 구성했습니다.
- **한 문장의 8개 조건을 모두 맞혀야 정답**으로 집계했습니다. 예를 들어 “계단은 피하고 밝은 길로 가고 싶어요”에서는 계단 회피와 가로등 선호를 인식하고 나머지 6개 조건은 적용하지 않아야 합니다.
- **합성 검증 문장 1,000개**에서 문장 전체 일치율은 Jev **84.0%**, LAYA <strong>96.6%</strong>였습니다. 두 모델 모두 API 후처리 전의 출력을 비교했습니다.
- 100회마다 검증한 결과, 마지막 모델의 일치율은 84.5%였습니다. 가장 높은 일치율을 기록한 [3,300회 체크포인트](https://github.com/jinsunghub/laya-llm/blob/main/docs/validation.png)를 선택했습니다. 이전 차수보다 조건 누락은 **43건에서 16건**으로 줄었지만, 요청하지 않은 조건을 적용한 경우는 **0건에서 20건**으로 늘었습니다. [평가 코드](https://github.com/jinsunghub/laya-llm/blob/main/evaluate4.py) · [CPU 테스트](https://github.com/jinsunghub/laya-llm/actions/workflows/ci.yml)

### [E.M.Pilot](https://github.com/jinsunghub/e.m.pilot) — 온디바이스 AI 메일 비서

*2025 퀄컴 × 마이크로소프트 Edge AI 개발자 해커톤* · **대상(1위)**

![Tauri](https://img.shields.io/badge/Tauri-FFC131?style=flat-square&logo=tauri&logoColor=black)
![React](https://img.shields.io/badge/React-202B36?style=flat-square&logo=react&logoColor=61DAFB)
![Qualcomm QNN](https://img.shields.io/badge/Qualcomm_QNN-3253DC?style=flat-square&logo=qualcomm&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-25252A?style=flat-square&logo=flask&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=flat-square&logo=mysql&logoColor=white)

- **5인 팀의 부팀장**으로 메일 요약과 답장의 응답 속도를 우선 개선하도록 팀 의견을 조율했습니다. 첨부파일의 문자 인식(OCR)과 객체 탐지 기능도 유지했습니다.
- 메일 분류 결과, 요약문, 답장 초안이 화면에 표시되도록 React에서 필요한 데이터와 Flask API의 응답 형식을 맞췄습니다.
- Snapdragon X Elite에서 NPU 오류가 발생했을 때 [3단계 요약 처리](https://github.com/jinsunghub/e.m.pilot#how-summaries-recover)가 동작하는지 검증했습니다. NPU에서 Qwen2.5-7B 실행에 실패하면 GPU나 CPU에서 다른 로컬 모델로 재시도하고, 이마저 실패하면 원문 일부를 보여줍니다.

### [FactLens](https://github.com/jinsunghub/AI-News-Fact-Verification-System) — 공식 통계로 뉴스 속 수치 검증

*멋쟁이사자처럼 AI/NLP 부트캠프 · 팀장(4인 프로젝트)*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![BGE-M3](https://img.shields.io/badge/BGE--M3-404C9A?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)

- 뉴스에 등장하는 수치 중 공식 통계로 검증할 수 있는 주장의 기준을 정했습니다. 전망치와 정책 목표는 실제 관측값과 구분했습니다.
- **국가통계포털(KOSIS) 통계표 107,138개**를 대상으로 2단계 검색을 설계했습니다. BGE-M3로 후보 표를 찾은 뒤 PostgreSQL에서 공식 메타데이터와 대조해 통계 항목, 분류, 기간을 확인합니다.
- 상위 5개 후보 안에 **통계표·항목·분류**가 모두 맞는 결과가 있는지 측정했습니다. 개발용 주장 600건의 매핑을 캐시에 저장하고 같은 데이터로 다시 평가했을 때 적중률은 90.2%였습니다.
- 이후 검색 설정을 고정하고 개발에 쓰지 않은 통계표 관련 주장 100건으로 블라인드 평가를 진행했습니다. **100건 중 54건**에서 정답을 찾아 목표치 70%에 미치지 못했습니다. 새로운 통계표에 대한 성능은 이 결과를 기준으로 보고했습니다. [평가 보고서](https://github.com/jinsunghub/AI-News-Fact-Verification-System/blob/main/docs/EVALUATION.md)

### [Coastal Drowning Detection](https://github.com/jinsunghub/coastal-drowning-detection) — 해안 CCTV의 수영자 탐지와 익수 의심 경보

*컴퓨터 비전 개념 검증(PoC) · [합성 데이터 데모](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/scripts/demo.py)*

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-125DB2?style=flat-square)
![Gemini](https://img.shields.io/badge/Gemini-5469D4?style=flat-square&logo=googlegemini&logoColor=white)

- **모델과 추론 방식 25개 조합**을 실험했습니다. 기존 구성과 두 가지 대안을 비교하기 위해 초당 8프레임씩 추출한 **영상 4편에서 경보 후보 118건**을 검토했습니다.
- 한 영상에서 두 구성이 모두 **정답 표시가 있는 89개 프레임 중 63개**에서 수영자를 탐지했습니다. 하지만 **1.5초의 경보 검토 구간**에서 한쪽은 수영자를 9회 포착했고 다른 쪽은 한 번도 포착하지 못했습니다. 이 차이로 두 번째 구성에서는 해당 수영자가 경보 후보에서 빠졌습니다.
- 익수 영상 2편에서 모두 해당 수영자의 경보를 유지한 기존 구성을 선택했습니다. 정상 영상 2편에서는 오경보가 1건 발생했습니다. 모델을 고를 때도 같은 영상 4편을 사용해 결과 해석은 이 사례들로 한정했습니다. [실험 기록](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/experiments.md) · [집계 결과](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/evaluation.csv)

### [SafeAlley](https://github.com/jinsunghub/safealley) — 추천 이유를 설명하는 보행 길찾기

*엘티메트릭 · 2026 K-Geo Festa 시연*

![Gemma](https://img.shields.io/badge/Gemma-4863BE?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)
![PostGIS](https://img.shields.io/badge/PostGIS-336791?style=flat-square&logo=postgresql&logoColor=white)
![Cesium](https://img.shields.io/badge/Cesium-005FAB?style=flat-square&logo=cesium&logoColor=white)

- 한국어 요청이 지도 위 경로로 이어지는 과정을 검증했습니다. 입력 중에는 LAYA가 선호 조건을 미리 보여주고, 요청을 제출하면 Gemma가 내용을 구조화합니다. 경로 탐색기는 보행 도로망에서 후보 경로를 비교합니다.
- 이름이 같은 아파트 중 첫 검색 결과를 자동으로 선택하면 다른 단지로 안내할 수 있다는 문제를 발견했습니다. 지도에서 출발지와 도착지를 각각 바꿔 가며 **사용자가 확정한 좌표**가 실제 경로에 반영되는지 확인했습니다.
- 추천 이유를 실제 경로 지표와 대조했습니다. [테스트 도로망](https://github.com/jinsunghub/safealley/blob/main/docs/routes.png)에서 안전 점수만 우선했을 때 맞춤 경로는 최단 경로보다 **131.96m** 길었습니다. 계단 회피를 요청하지 않았지만, 선택된 길은 계단 두 구간도 모두 우회했습니다. [통합 테스트](https://github.com/jinsunghub/safealley/blob/main/backend/tests/integration/test_agent_api.py)

### [Rocket.Chat AI Assistant](https://github.com/jinsunghub/rocketchat-ai-assistant) — 메신저에서 작성하는 업무 보고서

*엘티메트릭 · 사내 프로토타입 개발 및 시연*

![Rocket.Chat](https://img.shields.io/badge/Rocket.Chat-D32738?style=flat-square&logo=rocketdotchat&logoColor=white)
![Gemma](https://img.shields.io/badge/Gemma-4863BE?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-0969B9?style=flat-square&logo=docker&logoColor=white)

- 메신저에 자유롭게 쓴 보고를 업무별 상태와 진행률로 정리하고, 작성자가 개인방에서 초안을 검토하는 흐름을 설계해 사내에서 시연했습니다.
- 한 문장에 여러 업무가 섞여 있을 때 진행률이 해당 업무에만 표시되는지 확인했습니다. 모델 응답을 고정한 [업무 2건 예시](https://github.com/jinsunghub/rocketchat-ai-assistant/blob/main/docs/preview.png)에서 “테스트 10개 중 7개”만 <strong>70%</strong>로 계산하고, 다른 업무에는 수치 없이 완료 상태만 표시했습니다.
- 개인 초안은 PostgreSQL에 저장하고 **작성자가 확인한 버전**만 팀 채널에 게시하는지 검증했습니다. [게시 테스트](https://github.com/jinsunghub/rocketchat-ai-assistant/blob/main/backend/tests/test_chat_publication.py)에서는 수정 전 미리보기, 중복 클릭, 네트워크 오류 후 재시도를 다뤘습니다.

### [LANEIGE Ranking Insight Agent](https://github.com/terrapin888/amore_ai_agent) — 상품 검색과 순위 변화 분석

*2026 아모레퍼시픽 AI 이노베이션 챌린지 · 3인 팀*

![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-BB483F?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

- **도구 9개**를 활용하는 상품 분석 에이전트의 FastAPI·LangChain 백엔드 개발에 참여했습니다.
- ChromaDB의 의미 기반 검색과 SQLite의 순위 이력 조회를 연결해 사용자가 유사 상품을 찾고 시간에 따른 순위 변화를 비교할 수 있도록 했습니다.
- 팀에서 **자동화 테스트 49개**로 도구 정의(13개), 모의 데이터의 정답과 응답 비교(16개), 응답 구조와 오류 처리(20개)를 검증했습니다.

---

## 경력

### 엘티메트릭 · AI 개발 인턴
*2026.09–2026.12*

- 한국어 보행 요청을 해석하는 오픈소스 모델을 평가하고, 자연어 GIS 조회 도구와 사내 업무 보고 비서를 시연했습니다.
- 보행 시뮬레이션에 활용할 Unreal Engine, Unity, Godot, Source, NVIDIA Omniverse를 비교했습니다. 각 플랫폼에서 재현할 수 있는 보행 상황에 대한 팀 피드백을 반영해 비교표를 보완했습니다.

### 인하대학교 CAMe Lab · 학부연구생
*2025.08–2026.03*

- 매주 연구실 세미나에서 AI 가속기와 메모리 아키텍처 관련 논문을 리뷰하고 발표했습니다.
- 모델 연산을 어느 장치에 배치하는지에 따라 추론 지연 시간이 어떻게 달라지는지 실험했습니다.

---

## 학력

**인하대학교** · 인천광역시

- 컴퓨터공학과 학사과정 · 2027년 8월 졸업 예정
- 인공지능반도체공학 융합전공

---

## 기술 스택

### 프로그래밍 언어

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-28688D?style=flat-square)

### 인공지능 및 컴퓨터 비전

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

### 백엔드 및 데이터

![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-25252A?style=flat-square&logo=flask&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=flat-square&logo=mysql&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

### 시스템 및 개발 도구

![CUDA](https://img.shields.io/badge/CUDA-41770A?style=flat-square&logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-0969B9?style=flat-square&logo=docker&logoColor=white)
![Linux](https://img.shields.io/badge/Linux-FCC624?style=flat-square&logo=linux&logoColor=black)
![Git](https://img.shields.io/badge/Git-D63E25?style=flat-square&logo=git&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)

---

## 수상

- **대상(1위)** · 2025 퀄컴 × 마이크로소프트 Edge AI 개발자 해커톤 · [E.M.Pilot](https://github.com/jinsunghub/e.m.pilot) · [퀄컴 행사 소개](https://www.qualcomm.com/developer/blog/2026/02/on-device-ai-developers-korea)

</details>

<details name="jinsunghub-profile-language" open>
<summary><strong>English</strong></summary>

# Hi there, I'm Jinsung Kim · 김진성

**AI Engineer · Computer Science and Engineering at Inha University**

I build and evaluate AI systems for Korean language understanding, retrieval and computer vision. I like tracing errors back to their source. When a walking app suggests the wrong route, did the model miss “avoid stairs,” or did the map pick the wrong apartment complex?

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/jinsunghub?tab=repositories)
[![Projects](https://img.shields.io/badge/Featured_Projects-215C90?style=flat-square)](#featured-projects)
[![Experience](https://img.shields.io/badge/Experience-086B61?style=flat-square)](#experience)
[![Awards](https://img.shields.io/badge/Awards-8F5517?style=flat-square)](#awards--honors)

---

## Now

- Working on local language models and geospatial applications as an **AI Development Intern at LTmetric** (Sep–Dec 2026).
- Exploring how to measure the cost of a model error, from an unnecessary detour to a missed video alert.
- Studying **AI Semiconductor Engineering** alongside computer science at Inha University.

---

## Featured Projects

### [LAYA](https://github.com/jinsunghub/laya-llm) — Korean walking preferences

*LTmetric · SafeAlley · Two-person team*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Safetensors](https://img.shields.io/badge/Safetensors-39465F?style=flat-square)

- Trained and evaluated a **self-hosted language model** to see whether it could replace SafeAlley’s external Jev API. I separated training and validation requests by phrasing and place name.
- Required an **exact match across all eight fields**. For “계단은 피하고 밝은 길로 가고 싶어요,” the model must capture stair avoidance and good lighting while leaving six other preferences unset.
- On **1,000 synthetic validation requests**, LAYA matched all eight fields **96.6%** of the time, up from **84.0%** for Jev. I compared raw outputs before API postprocessing.
- Evaluated every 100 updates and selected the [checkpoint at 3,300](https://github.com/jinsunghub/laya-llm/blob/main/docs/validation.png). The final checkpoint scored 84.5%. Compared with the previous training round, the selected model missed fewer preferences (**43 → 16**) but added more unrequested ones (**0 → 20**). [Scoring code](https://github.com/jinsunghub/laya-llm/blob/main/evaluate4.py) · [CPU tests](https://github.com/jinsunghub/laya-llm/actions/workflows/ci.yml)

### [E.M.Pilot](https://github.com/jinsunghub/e.m.pilot) — On-device email assistant

*Qualcomm × Microsoft Edge AI Developer Hackathon 2025* · **Grand Prize (1st place)**

![Tauri](https://img.shields.io/badge/Tauri-FFC131?style=flat-square&logo=tauri&logoColor=black)
![React](https://img.shields.io/badge/React-202B36?style=flat-square&logo=react&logoColor=61DAFB)
![Qualcomm QNN](https://img.shields.io/badge/Qualcomm_QNN-3253DC?style=flat-square&logo=qualcomm&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-25252A?style=flat-square&logo=flask&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=flat-square&logo=mysql&logoColor=white)

- As **deputy lead of a five-person team**, I prioritized fast summaries and replies while keeping OCR and object detection available for attachments.
- Matched the Flask API responses to the data the React client needed for inbox classification, summaries and reply drafts.
- Tested how the app handled NPU failures on Snapdragon X Elite. The [three-stage summary path](https://github.com/jinsunghub/e.m.pilot#how-summaries-recover) tries Qwen2.5-7B on the NPU, retries with a local model on GPU or CPU, then falls back to an excerpt from the email.

### [FactLens](https://github.com/jinsunghub/AI-News-Fact-Verification-System) — Verifying news claims with official statistics

*LIKELION AI/NLP Bootcamp · Team lead, four members*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![BGE-M3](https://img.shields.io/badge/BGE--M3-404C9A?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)

- Defined which numerical claims the team could verify against official statistics. We kept forecasts and policy targets separate from observed values.
- Designed a **two-stage search across 107,138 KOSIS tables**. BGE-M3 retrieves candidate tables, then PostgreSQL checks the statistical item, category and period against official metadata.
- Measured how often the correct **table, item and category** appeared together in the top five. Reusing cached mappings on 600 development claims yielded 90.2%.
- Froze the system and evaluated 100 claims from unseen tables. **54 of 100** had a full match in the top five, below our 70% target. I use this blind result to describe performance on new tables. [Evaluation report](https://github.com/jinsunghub/AI-News-Fact-Verification-System/blob/main/docs/EVALUATION.md)

### [Coastal Drowning Detection](https://github.com/jinsunghub/coastal-drowning-detection) — From swimmer detection to alerts

*Computer vision proof of concept · [Synthetic demo](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/scripts/demo.py)*

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-125DB2?style=flat-square)
![Gemini](https://img.shields.io/badge/Gemini-5469D4?style=flat-square&logo=googlegemini&logoColor=white)

- Explored **25 model and inference configurations**. I compared the baseline and two alternatives at 8 fps, reviewing **118 alert candidates across four clips**.
- Two configurations detected the swimmer in **63 of 89 annotated frames** in one clip. When I narrowed the analysis to the **1.5-second review window**, one had nine matching observations and the other had none. Only the first flagged the swimmer.
- Kept the baseline because it retained both drowning alerts, with one false alarm across two normal clips. These four clips also informed model selection. [Experiment notes](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/experiments.md) · [Results](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/evaluation.csv)

### [SafeAlley](https://github.com/jinsunghub/safealley) — Explainable walking routes

*LTmetric · Demonstrated at K-Geo Festa 2026*

![Gemma](https://img.shields.io/badge/Gemma-4863BE?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)
![PostGIS](https://img.shields.io/badge/PostGIS-336791?style=flat-square&logo=postgresql&logoColor=white)
![Cesium](https://img.shields.io/badge/Cesium-005FAB?style=flat-square&logo=cesium&logoColor=white)

- Tested how a Korean request becomes a route. LAYA previews preferences as the user types. Gemma structures the submitted request, and the routing service compares paths on a pedestrian graph.
- Found that selecting the first search result for a shared apartment name could send a walker to another complex. I varied each endpoint on the map and checked that the route followed the **coordinates the user confirmed**.
- Compared route explanations against the underlying metrics. On a [test road network](https://github.com/jinsunghub/safealley/blob/main/docs/routes.png), optimizing only for the safety score added **131.96 m**. The route also avoided both stair segments, even though the request said nothing about stairs. [Integration test](https://github.com/jinsunghub/safealley/blob/main/backend/tests/integration/test_agent_api.py)

### [Rocket.Chat AI Assistant](https://github.com/jinsunghub/rocketchat-ai-assistant) — Work reports from chat

*LTmetric · Internal prototype and team demo*

![Rocket.Chat](https://img.shields.io/badge/Rocket.Chat-D32738?style=flat-square&logo=rocketdotchat&logoColor=white)
![Gemma](https://img.shields.io/badge/Gemma-4863BE?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-0969B9?style=flat-square&logo=docker&logoColor=white)

- Designed and demonstrated a workflow that turns a free-form chat message into a private draft with each task’s status and progress.
- Tested whether progress stayed with the right task. In a [two-task example](https://github.com/jinsunghub/rocketchat-ai-assistant/blob/main/docs/preview.png) with a mock model response, the service calculated **70%** for “7 of 10 tests” and showed the other task as complete without assigning it a percentage.
- Verified that PostgreSQL stores private drafts and that only the **author-confirmed version** reaches the team channel. [Publication tests](https://github.com/jinsunghub/rocketchat-ai-assistant/blob/main/backend/tests/test_chat_publication.py) cover stale previews, duplicate clicks and retries after a network failure.

### [LANEIGE Ranking Insight Agent](https://github.com/terrapin888/amore_ai_agent) — Product search and ranking analysis

*Amorepacific AI Innovation Challenge 2026 · Three-person team*

![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-BB483F?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

- Worked on the FastAPI and LangChain backend for a shopping analytics agent with **nine tools**.
- Paired ChromaDB semantic search with SQLite ranking history so users can find similar products and compare how their rankings changed over time.
- Our team used **49 automated tests** covering tool definitions (13), comparisons with known answers on mock data (16) and response structure and error handling (20).

---

## Experience

### AI Development Intern · LTmetric
*Sep 2026 – Dec 2026*

- Evaluated open-source models for Korean walking requests and demonstrated tools for natural language GIS queries and team reporting.
- Compared Unreal Engine, Unity, Godot, Source and NVIDIA Omniverse for pedestrian simulation. I revised the comparison after team feedback on which scenarios each platform could reproduce.

### Undergraduate Researcher · CAMe Lab, Inha University
*Aug 2025 – Mar 2026*

- Presented papers on AI accelerators and memory architectures in weekly lab seminars.
- Ran inference experiments to study how device placement affects latency.

---

## Education

**Inha University** · Incheon, South Korea

- B.S. in Computer Science and Engineering · Expected August 2027
- Additional field of study · AI Semiconductor Engineering

---

## Tech Stack

### Languages

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-28688D?style=flat-square)

### AI & Computer Vision

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

### Backend & Data

![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-25252A?style=flat-square&logo=flask&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=flat-square&logo=mysql&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

### Systems & Tools

![CUDA](https://img.shields.io/badge/CUDA-41770A?style=flat-square&logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-0969B9?style=flat-square&logo=docker&logoColor=white)
![Linux](https://img.shields.io/badge/Linux-FCC624?style=flat-square&logo=linux&logoColor=black)
![Git](https://img.shields.io/badge/Git-D63E25?style=flat-square&logo=git&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)

---

## Awards & Honors

- **Grand Prize (1st place)** · Qualcomm × Microsoft Edge AI Developer Hackathon 2025 · [E.M.Pilot](https://github.com/jinsunghub/e.m.pilot) · [Qualcomm event recap](https://www.qualcomm.com/developer/blog/2026/02/on-device-ai-developers-korea)

</details>

# Hi there, I'm Jinsung Kim

**AI Engineer · Computer Science and Engineering at Inha University**

I build and evaluate AI systems for Korean language understanding, retrieval and computer vision. I like tracing errors back to their source. When a walking app suggests the wrong route, did the model miss “avoid stairs,” or did the map pick the wrong apartment complex?

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/jinsunghub?tab=repositories)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square)](https://www.linkedin.com/in/jinsunghub/)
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
- Required an **exact match across all eight fields**. For a Korean request meaning “I want a well-lit route without stairs,” the model must capture stair avoidance and good lighting while leaving six other preferences unset.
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

*LTmetric · Three-person team · [v1.1.0 Release](https://github.com/jinsunghub/coastal-drowning-detection/releases/tag/v1.1.0) · [Synthetic demo](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/scripts/demo.py)*

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![RF-DETR](https://img.shields.io/badge/RF--DETR-0066AA?style=flat-square)
![YOLO](https://img.shields.io/badge/YOLO-125DB2?style=flat-square)
![Gemini](https://img.shields.io/badge/Gemini-5469D4?style=flat-square&logo=googlegemini&logoColor=white)

- Switched from YOLO26x + RF-DETR to C1 (RF-DETR Medium, FP32). Across four clips, processing time fell **58.7%** from 784.62s to 323.86s (1.88 FPS). C1 flagged **both rescue targets (2/2)** with no false alarms on the two control clips.
- Cut processing time **21.5%** on 1080p footage by pruning tiles outside the water. Asynchronous ROI media generation and deeper prefetching saved **20.2%** on a 30s NSRI clip, with the same 54 candidates. I kept FP32 as the default because it ran faster than FP16 on the GTX 1660 Ti. [C1 benchmarks](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/c1.md)
- Reviewed **68/68 candidates across 26 clips**. C1 raised alerts in **4/9 distress clips** and false alarms in **1/17 control, look-alike and wave clips**. [Regression results](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/regression.md)
- Tested offline retracking with SSPNet and added an ActionScorer adapter for 2Dseq-tiny. [All 180 tests passed in CI](https://github.com/jinsunghub/coastal-drowning-detection/actions/workflows/ci.yml).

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

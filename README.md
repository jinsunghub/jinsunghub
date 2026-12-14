# Hi, I'm Jinsung Kim · 김진성

**AI Engineer · Computer Science and Engineering at Inha University**

I build and evaluate AI systems for navigation, search, and video analysis. I’m interested in how mistakes travel through a system, from a route planner missing “avoid stairs” to a camera detecting a swimmer but failing to raise an alert.

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/jinsunghub?tab=repositories)
[![Projects](https://img.shields.io/badge/Projects-245D92?style=flat-square)](#featured-projects)
[![Experience](https://img.shields.io/badge/Experience-086B61?style=flat-square)](#experience)
[![Awards](https://img.shields.io/badge/Awards-8F5517?style=flat-square)](#awards--honors)

---

## Now

- **AI Development Intern at LTmetric** · Evaluating local language models and testing location-based AI tools.
- **Current focus** · Comparing model checkpoints, testing on-device inference fallbacks, and evaluating retrieval on unseen data.

---

## Featured Projects

### 01 · [LAYA](https://github.com/jinsunghub/jinsunghub/tree/main/projects/laya-llm) — Korean route preference extraction
*LTmetric · SafeAlley model evaluation · Two-person team*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)

- Trained and evaluated a **self-hosted language model** to see whether it could replace SafeAlley’s external API for interpreting walking preferences.
- Measured **exact match across eight fields**. For “계단은 피하고 밝은 길로 가고 싶어요,” the model has to recognize both stair avoidance and good lighting without adding other preferences.
- Used distinct phrasings and place names for training and validation. Selected an earlier checkpoint when validation scores fell and tracked **omitted and added constraints** separately.

### 02 · [E.M.Pilot](https://github.com/jinsunghub/e.m.pilot) — On-device email assistant
*Qualcomm × Microsoft Edge AI Developer Hackathon 2025* · **Grand Prize (1st place)**

![Tauri](https://img.shields.io/badge/Tauri-FFC131?style=flat-square&logo=tauri&logoColor=black)
![React](https://img.shields.io/badge/React-202B36?style=flat-square&logo=react&logoColor=61DAFB)
![Flask](https://img.shields.io/badge/Flask-25252A?style=flat-square&logo=flask&logoColor=white)
![Qualcomm QNN](https://img.shields.io/badge/Qualcomm_QNN-3253DC?style=flat-square&logo=qualcomm&logoColor=white)

- Served as **deputy lead of a five-person team**. Coordinated the Tauri and React client’s data needs with the Flask API for email classification, summaries, and replies.
- Tested how the app handled NPU failures and reviewed the **three-stage fallback** for summaries. The app retries with a second model on GPU or CPU, then extracts sentences from the email if both attempts fail.

### 03 · [FactLens](https://github.com/jinsunghub/AI-News-Fact-Verification-System) — News verification with official statistics
*LIKELION AI/NLP Bootcamp · Team lead, four members*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![BGE-M3](https://img.shields.io/badge/BGE--M3-404C9A?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)

- Designed a two-stage search across **107,138 KOSIS statistical tables**. BGE-M3 retrieves likely tables, then PostgreSQL checks the item, category, and period against official metadata.
- Evaluated retrieval on **100 claims involving unseen tables**. The correct table, item, and category appeared together in the top five results for **54 claims**. [Evaluation report](https://github.com/jinsunghub/AI-News-Fact-Verification-System/blob/main/docs/EVALUATION.md)
- Kept claims unresolved when the evidence did not establish a matching period or unit, reducing the risk of a false verdict.

### 04 · [Coastal Drowning Detection](https://github.com/jinsunghub/coastal-drowning-detection) — From tracking to alerts
*Computer vision proof of concept · [Synthetic demo script](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/scripts/demo.py)*

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-125DB2?style=flat-square)
![Gemini](https://img.shields.io/badge/Gemini-5469D4?style=flat-square&logo=googlegemini&logoColor=white)

- Explored **25 model and inference configurations**, then reviewed 118 alert candidates from three configurations across four videos.
- In one video, two configurations detected the swimmer in **63 of 89 annotated frames**. Only one flagged that swimmer for review. I checked the alert window and found that one tracker had no matching observations there.
- Retained the baseline after it flagged the swimmer in both drowning clips. It also raised one false alarm across the two normal clips. [Experiment notes](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/experiments.md)

### 05 · [SafeAlley](https://github.com/jinsunghub/jinsunghub/tree/main/projects/safealley) — Explainable walking routes
*LTmetric · Demonstrated at K-Geo Festa 2026*

![Gemma](https://img.shields.io/badge/Gemma-4863BE?style=flat-square)
![GIS](https://img.shields.io/badge/GIS-257456?style=flat-square)
![XAI](https://img.shields.io/badge/XAI-853E98?style=flat-square)

- Found that automatically selecting a place by name could route a walker to a different apartment complex. Tested whether the route used the exact start and end points the user selected on the map.
- Checked how the app explained its recommendation by comparing **crossings, streetlights, and CCTV cameras** along the suggested and shortest routes.

### 06 · [LANEIGE Ranking Insight Agent](https://github.com/terrapin888/amore_ai_agent) — Product ranking analysis
*Amorepacific AI Innovation Challenge 2026 · Three-person team*

![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-BB483F?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

- Worked on the FastAPI and LangChain backend for a shopping analytics agent with **nine tools** for answering questions about beauty products and their rankings.
- Combined **semantic product search** in ChromaDB with **historical rank queries** in SQLite so users could find comparable products and check how their rankings changed.

### 07 · [Rocket.Chat AI Assistant](https://github.com/jinsunghub/jinsunghub/tree/main/projects/rocketchat-ai-assistant) — Internal reporting
*LTmetric · Internal prototype and team demo*

![Rocket.Chat](https://img.shields.io/badge/Rocket.Chat-D32738?style=flat-square&logo=rocketdotchat&logoColor=white)
![Gemma](https://img.shields.io/badge/Gemma-4863BE?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-0969B9?style=flat-square&logo=docker&logoColor=white)

- Designed and tested a workflow that uses a local Gemma model to extract **tasks, status, and reported progress** from chat messages.
- Verified that only reports confirmed in a **private preview** were saved to PostgreSQL and shared with the team.

---

## Experience

### AI Development Intern · LTmetric
*Sep 2026 – Dec 2026*

- Evaluated open-source models for Korean language tasks and demonstrated tools for geospatial queries and team reporting.
- Compared four game engines and NVIDIA Omniverse for pedestrian simulation, documenting which scenarios each platform supported.

### Undergraduate Researcher · CAMe Lab, Inha University
*Aug 2025 – Mar 2026*

- Presented research papers on AI accelerators and memory systems in lab seminars.
- Ran inference experiments to study how device placement affects latency.

---

## Education

**Inha University** · Incheon, South Korea

- B.S. in Computer Science and Engineering · Expected Aug 2027
- Additional field of study · AI Semiconductor Engineering

---

## Tech Stack

**Languages**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-28688D?style=flat-square)

**AI & Computer Vision**

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

**Backend & Data**

![FastAPI](https://img.shields.io/badge/FastAPI-008579?style=flat-square&logo=fastapi&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-25252A?style=flat-square&logo=flask&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=flat-square&logo=mysql&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

**Systems & Tools**

![CUDA](https://img.shields.io/badge/CUDA-41770A?style=flat-square&logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-0969B9?style=flat-square&logo=docker&logoColor=white)
![Linux](https://img.shields.io/badge/Linux-FCC624?style=flat-square&logo=linux&logoColor=black)
![Git](https://img.shields.io/badge/Git-D63E25?style=flat-square&logo=git&logoColor=white)

---

## Awards & Honors

- **Grand Prize (1st place)** · Qualcomm × Microsoft Edge AI Developer Hackathon 2025 · [E.M.Pilot](https://github.com/jinsunghub/e.m.pilot)

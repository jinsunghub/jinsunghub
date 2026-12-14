# Jinsung Kim · 김진성

**AI Engineer** · Language models, retrieval, and computer vision

I build AI features for navigation, search, and video analysis. I design tests around what matters to the user. Did the route avoid the stairs? Did the alert identify the right swimmer?

## Selected projects

### 01 · LAYA — Understanding walking directions in Korean

“계단은 피하고 밝은 길로 가고 싶어요” asks for a well-lit route without stairs. I trained and evaluated a self-hosted model as a potential replacement for SafeAlley’s external API. A request passed only when **all eight conditions matched**. I tracked missed preferences and unwanted additions separately.

### 02 · [E.M.Pilot](https://github.com/jinsunghub/e.m.pilot) — On-device email assistant

**Grand Prize · Qualcomm × Microsoft Edge AI Developer Hackathon 2025**

As deputy lead of a five-person team, I aligned the desktop app’s data requirements with the Flask API and tested the summarizer’s fallback path. If NPU inference fails, a second model runs on GPU or CPU. If that fails too, the app extracts sentences from the email.

### 03 · [FactLens](https://github.com/jinsunghub/AI-News-Fact-Verification-System) — Checking news claims against official statistics

I led a four-person team and designed a two-stage search across **107,138 KOSIS tables**. BGE-M3 finds relevant tables, then PostgreSQL checks the exact statistical item, category, and period. I evaluated [retrieval on unseen tables](https://github.com/jinsunghub/AI-News-Fact-Verification-System/blob/main/docs/EVALUATION.md) separately from end-to-end article processing.

### 04 · [Coastal Drowning Detection](https://github.com/jinsunghub/coastal-drowning-detection) — From tracking to alerts

In one clip, two configurations detected the same swimmer in **63 of 89 annotated frames**. Only one flagged that swimmer for review. I traced where the other configuration lost the swimmer and compared [alert outcomes across four clips](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/experiments.md).

### 05 · SafeAlley — Explainable walking routes

I found that two apartment complexes with the same name could send a walker to the wrong destination. I tested map-based location selection and checked how the app compared lighting, crossings, and CCTV coverage along different routes. The team demonstrated SafeAlley at **K-Geo Festa 2026**.

### 06 · [LANEIGE Ranking Insight Agent](https://github.com/terrapin888/amore_ai_agent) — Product ranking analysis

For the Amorepacific AI Innovation Challenge, I worked on the team’s FastAPI and LangChain backend. The agent finds similar products in ChromaDB and checks ranking history in SQLite to explain how their positions changed over time.

### 07 · Rocket.Chat AI Assistant — Internal reporting

I designed and tested a review step for reports drafted by a local Gemma model. Authors can correct the task status and progress in a private chat before the assistant saves the report and posts it to the team channel.

## Background

- **LTmetric** · AI Development Intern · Language models and geospatial applications
- **CAMe Lab, Inha University** · Undergraduate Researcher · Inference and memory systems
- **Inha University** · Computer Science and Engineering

**Tools I use** · Python, PyTorch, Transformers, OpenCV, FastAPI, PostgreSQL, Docker

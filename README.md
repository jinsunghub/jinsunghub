![Jinsung Kim · 김진성 — Applied AI Engineer working on language models, retrieval and computer vision](assets/header.png)

I study computer science at **Inha University** and have worked on AI evaluation at **LTmetric**. I trace errors from model predictions to the decisions people see. If a route planner misses “avoid stairs,” where did the request get lost?

[Selected work](#selected-work) · [More projects](#more-projects) · [Experience](#experience) · [All repositories](https://github.com/jinsunghub?tab=repositories)

## Selected work

| Project | What I tested | Result |
|:--|:--|:--|
| **[LAYA](https://github.com/jinsunghub/laya-llm)** | Can a self-hosted model replace an external API for Korean walking requests? | **84.0% → 96.6%** exact match across eight fields on 1,000 synthetic validation requests. [Learning curve](https://github.com/jinsunghub/laya-llm/blob/main/docs/validation.png) |
| **[FactLens](https://github.com/jinsunghub/AI-News-Fact-Verification-System)** | Can a search system find the right statistic among 107,138 KOSIS tables? | **54 of 100** blind claims had the correct table, item and category together in the top five. [Evaluation](https://github.com/jinsunghub/AI-News-Fact-Verification-System/blob/main/docs/EVALUATION.md) |
| **[E.M.Pilot](https://github.com/jinsunghub/e.m.pilot)** | Can people still read a summary when on-device inference fails? | **Grand Prize** at the Qualcomm × Microsoft Edge AI Developer Hackathon. I coordinated client and API work as deputy lead. [Summary fallback](https://github.com/jinsunghub/e.m.pilot#how-summaries-recover) |
| **[Coastal AI](https://github.com/jinsunghub/coastal-drowning-detection)** | Why did two models detect the same swimmer in 63 of 89 frames but produce different alerts? | Only one captured the swimmer during the review window. I compared **118 candidates across four videos**. [Experiment notes](https://github.com/jinsunghub/coastal-drowning-detection/blob/main/docs/experiments.md) |

<details>
<summary><strong>Inside LAYA</strong> · Why I kept an earlier checkpoint</summary>

I trained and evaluated the preference model on a two-person SafeAlley team. The best checkpoint reached 96.6% after 3,300 updates. The last one fell to 84.5%. Compared with the previous training round, the selected model missed fewer requested conditions (43 → 16) but added more unrequested ones (0 → 20).

That matters for routing. Adding stair avoidance to a request for better lighting can send someone on an unnecessary detour. The next check is to measure those detours on real requests after API postprocessing.

[Scoring code](https://github.com/jinsunghub/laya-llm/blob/main/evaluate4.py) · [Checkpoint tests](https://github.com/jinsunghub/laya-llm/blob/main/tests/test_stage4.py)

</details>

## More projects

- **[SafeAlley](https://github.com/jinsunghub/safealley)** · I found that duplicate place names could route a walker to the wrong apartment complex. I checked that the path used both points selected on the map. Demonstrated at **K-Geo Festa 2026**.
- **[Rocket.Chat AI Assistant](https://github.com/jinsunghub/rocketchat-ai-assistant)** · I tested how a local Gemma model turns chat into private drafts. The system saves drafts in PostgreSQL and publishes only the version the author confirms.
- **[LANEIGE Ranking Insight Agent](https://github.com/terrapin888/amore_ai_agent)** · I worked on a nine-tool agent that combines semantic product search in ChromaDB with ranking history in SQLite.

## Experience

| Period | Role |
|:--|:--|
| Sep – Dec 2026 | **LTmetric** · AI Development Intern · Local language models, geospatial tools and workflow automation |
| Aug 2025 – Mar 2026 | **Inha University, CAMe Lab** · Undergraduate Researcher · AI accelerators, memory systems and inference latency |
| Expected Aug 2027 | **Inha University** · B.S. in Computer Science and Engineering · Additional field in AI Semiconductor Engineering |

**Tools**　Python · SQL · C++ · PyTorch · Transformers · OpenCV · FastAPI · PostgreSQL · Docker

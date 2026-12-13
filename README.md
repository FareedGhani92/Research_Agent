# 🔬 AI Research Team: Multi-Agent Report Generator (LangGraph)

Give it any topic and a team of AI agents **plans the research, searches the web in parallel, writes a cited report and reviews it**, revising until an editor agent approves. The output is a client-ready markdown report with an executive summary and references.

> **Business use cases:** market research, competitor analysis, due-diligence briefs, content research for blogs/newsletters, literature overviews, lead/company research.

## 🤖 The agents

| Agent | Role | Technique |
|---|---|---|
| **Planner** | Splits the topic into focused sub-questions | Structured output (Pydantic) |
| **Researchers** ×N | One per sub-question, **run in parallel**, search the web and write cited notes | LangGraph `Send` API (map-reduce) |
| **Writer** | Builds the report: executive summary, sections, key takeaways, numbered references | Source de-duplication + citation numbering |
| **Critic** | Checks accuracy, citations and coverage; approves or sends feedback | Structured output + conditional loop (max N revisions) |

## 🏗️ Graph

```
START ─► Planner ─┬─► Researcher (q1) ─┐
                  ├─► Researcher (q2) ─┼─► Writer ─► Critic ──approved──► END
                  └─► Researcher (q3) ─┘     ▲          │
                                             └─revise───┘
```

## 🆓 Free open-source models (no OpenAI key needed)
| Part | Default | Cost |
|---|---|---|
| LLM | **GPT-OSS 120B** (open-weight, Apache 2.0) hosted on **Groq** | Free tier, no credit card: https://console.groq.com/keys |
| Alternatives | `groq:qwen/qwen3.6-27b`, `groq:openai/gpt-oss-20b` (faster) | Free tier |
| 100% offline | Install [Ollama](https://ollama.com), `ollama pull qwen3`, then set `CHAT_MODEL=ollama:qwen3` and `pip install langchain-ollama` | Free, runs on your PC |

Change models in `.env` without touching the code.

## 🚀 Quick start

```bash
pip install -r requirements.txt
cp .env.example .env      # add your free GROQ_API_KEY (Tavily key optional; DuckDuckGo is used without it)

# CLI
python main.py "Adoption of AI agents in e-commerce customer support" --audience investors --out report.md

# Web UI with live progress and a download button
streamlit run streamlit_app.py

# Offline test (no keys needed)
pytest -q
```

## ☁️ Free live demo on Streamlit Community Cloud
1. Push this folder to its own GitHub repo (`.env` is git-ignored, so your key stays private).
2. Go to https://share.streamlit.io → **Create app** → choose the repo → main file `streamlit_app.py`.
3. **Advanced settings → Secrets:**
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
4. Click **Deploy**. You get a link like `https://your-app.streamlit.app` to put on Upwork, Freelancer and your CV.

## Why it's built this way
- **Parallel fan-out** makes a 4-question report take roughly as long as 1 question.
- **Reducer state** (`Annotated[list, operator.add]`) safely merges results from parallel researchers.
- **Bounded reflection loop**: the critic improves quality, and `MAX_REVISIONS` caps cost.
- **Fault tolerance**: one failed search doesn't stop the run.
- **Pluggable search**: Tavily, or DuckDuckGo with no key needed; easy to add SerpAPI, Exa or an internal document search.

## 🛣️ Extensions for clients
- Export to PDF/DOCX, or post to Notion / Google Docs
- Add a human review step before publishing (`interrupt`)
- Scheduled weekly competitor-monitoring reports
- Combine web search with private documents (RAG) for internal research

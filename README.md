# ResearchMind — Multi-Agent Research Assistant

A research workflow that searches public sources, extracts webpage content, drafts a structured report and iteratively refines it through automated critique and human review.

## Features

- Two LangChain tool-enabled agents: search (Tavily) and reader (Requests / BeautifulSoup).
- Writer and critic chains powered by GPT-4o-mini (configurable).
- LangGraph orchestration with shared state and conditional routing.
- Bounded critic-driven revisions and human-requested revisions.
- Human-in-the-loop via `interrupt`, `Command(resume=...)` and `MemorySaver`.
- Basic custom input, tool and output guardrails.
- Streamlit dashboard and terminal interface.

## Architecture

```mermaid
flowchart TD
    A[Research topic] --> B[Input validation]
    B -->|Valid| C[Search agent / Tavily]
    B -->|Blocked| Z[Stop]
    C --> D[Reader agent / BeautifulSoup]
    D --> E[Writer chain]
    E --> F[Critic chain]
    F --> G[Output validation]
    G -->|Blocked| Z
    G -->|Score below 8 and attempts remain| E
    G -->|Score at least 8 or retry limit| H[Human review / checkpoint]
    H -->|Revision and attempts remain| E
    H -->|Approve| I[Final report]
    H -->|Invalid feedback or limit| Z
```

## Setup

Use Python 3.10 or newer. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and copy the example using `Copy-Item .env.example .env`.

Set your own OpenAI and Tavily API keys in `.env`. API usage may incur charges. Never commit `.env`.

```bash
streamlit run app.py
```

Or run in the terminal:

```bash
python pipeline.py
```

## Files

| File | Purpose |
| --- | --- |
| `agents.py` | Search and reader agents, writer and critic chains |
| `tools.py` | Web search, scraping and basic URL validation |
| `guardrails.py` | Rule-based input/output checks |
| `pipeline.py` | Shared state, nodes, routing, checkpoints and human review |
| `app.py` | Streamlit interface with approval and revision controls |
| `tests/` | Basic guardrail tests |

## How it works

The graph gathers evidence once, then generates a report and critiques it. A score of at least 8/10 or three automated attempts triggers human review, provided the output passes validation. The human can approve or request a revision. A revision resets the automated attempt counter. After three human reviews without approval, the workflow terminates without approval. Each new research session uses a unique thread ID. The checkpointer preserves progress during interrupts within the running process.

## Limitations and verification

- The critic score is a subjective model-generated review, not a measured accuracy score or a formal LLM evaluation framework.
- Guardrails are basic heuristics, not a complete defense against prompt injection or credential leakage. URL checks and disabled redirects reduce SSRF risk but do not eliminate DNS rebinding. Do not expose this demo publicly without authentication, network egress controls, resource limits and stronger validation.
- Web scraping is limited to public HTML pages and excerpts; sources may be unavailable or incomplete. Verify factual claims independently.
- MemorySaver is in-memory checkpointing, not persistent storage or Mem0. Restarting the process loses checkpoints.
- The project was syntax-checked and basic guardrail tests were run. Live API calls, dependency integration and Streamlit execution have not been verified in the packaging environment.

Run the local guardrail tests:

```bash
python -m unittest discover -s tests
```
## 🦧 Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://researchmind-darshan.streamlit.app/)

**Try ResearchMind:** https://researchmind-darshan.streamlit.app/

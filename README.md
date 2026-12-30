# company-research-agent

A minimal **LangGraph** agent: give it a company name (startup or public) and it
(1) researches the company on the web and (2) identifies competitors and
produces a competitive analysis — or, in `opportunities` mode, identifies
business opportunities for the company. The result is saved to **SQLite** and
every run is traced with **Langfuse** when configured.

Built as the bare-minimum version of a bigger design — a working harness first.

```mermaid
flowchart LR
    A["company name"] --> R[research]
    R --> C["competitors or opportunities"]
    C --> S[synthesize]
    S --> V[save]
    V --> DB[(SQLite)]
    A -.tracing.-> LF[(Langfuse)]
    R -.-> LF
    C -.-> LF
    S -.-> LF
```

The second node is selected by `--mode`: `competitors` (default) runs the
competitive analyst, `opportunities` runs the business-opportunity analyst.

## What "harness" means here

Following the principles of [harness engineering](https://openai.com/index/harness-engineering/):

- **Prompts are versioned assets** — all prompt prose lives in
  `src/company_research_agent/prompts/*.txt`, never inside graph or agent code.
- **Deterministic seams** — the graph is a pure function of injected
  dependencies (models, tools, db), so tests run end-to-end with fakes and no
  network or API keys.
- **Structured outputs** — the synthesizer emits a `CompetitorsReport` or
  `OpportunityReport` pydantic schema (depending on mode); the markdown is
  rendered deterministically by code from that schema, never from free-form
  model prose.
- **Observability from day one** — Langfuse callbacks ride through LangGraph's
  run config, so LLM calls, tool calls, and node timing are traced per run.

## Quick start

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # set LLM_API_KEY (DeepSeek by default)
uv run company-agent analyze "OpenAI"
```

Output:

- markdown report printed to the terminal,
- saved to SQLite (`data/company_agent.db` by default),
- written to `reports/<company>_<mode>_YYYYMMDD.md` (e.g. `openai_competitors_20261229.md`),
- traced in Langfuse (if keys are set).

```bash
uv run company-agent list          # recent analyses in the DB
uv run company-agent dedupe        # remove duplicate rows, keep latest per company+mode
uv run company-agent analyze "SomeStartup" --json
uv run company-agent analyze "SomeStartup" --competitors-min 3 --competitors-max 10
uv run company-agent analyze "SomeStartup" --max-recursion-limit 12
uv run company-agent analyze "SomeStartup" --force   # re-analyze a cached company

# Business opportunities instead of competitors
uv run company-agent analyze "SomeStartup" --mode opportunities
```

Companies already in the database are served from cache without new research
unless `--force` is passed. Cache and rows are keyed by `(company, mode)`, so
`competitors` and `opportunities` analyses of the same company coexist.

## Evaluation (LLM-as-judge)

Saved analyses can be graded by an LLM judge against the original task, the
source documents the agents gathered, and a fixed rubric (task adherence,
grounding, completeness, source quality, coherence).

```bash
uv run company-agent eval --company "Notion" --mode competitors  # one company
uv run company-agent eval --limit 10                            # latest 10 analyses
```

- One eval report per company in `reports/eval/<company>_<mode>_eval_YYYYMMDD.md`
- The judge runs at temperature 0; set `JUDGE_MODEL` to use a different model
  than the agent's
- When Langfuse keys are configured, the judge automatically runs as a Langfuse
  **experiment** (item-level axis scores, run-level average score, LLM
  usage/cost per item) — otherwise it judges inline
- The research notes are persisted per analysis (`research_json`) so the judge
  can compare the report against what the agents actually read

## Configuration (`.env`)

| Variable | Default | Notes |
| --- | --- | --- |
| `LLM_API_KEY` | — | required; any OpenAI-compatible provider |
| `LLM_BASE_URL` | `https://api.deepseek.com` | provider endpoint |
| `LLM_MODEL` | `deepseek-chat` | model id |
| `JUDGE_MODEL` | — | optional separate model for the eval judge (empty = `LLM_MODEL`) |
| `COMPETITORS_MIN` | `5` | minimum competitors to identify |
| `COMPETITORS_MAX` | `8` | maximum competitors to identify |
| `MAX_RECURSION_LIMIT` | `24` | max agent loop steps per research/competitor agent (~11 tool rounds) |
| `DATABASE_PATH` | `data/company_agent.db` | SQLite file |
| `REPORTS_DIR` | `reports` | markdown output dir |
| `LANGFUSE_PUBLIC_KEY` | — | enable tracing by setting both keys |
| `LANGFUSE_SECRET_KEY` | — | |
| `LANGFUSE_HOST` | — | only for self-hosted Langfuse |

## Project layout

```
src/company_research_agent/
  graph.py     LangGraph definition (research -> competitors|opportunities -> synthesize -> save)
  state.py     TypedDict state shared by all nodes
  prompts/     All prompt prose (system prompts in *.txt, user templates in user.toml, judge rubric)
  tools.py     web_search + fetch_page (DuckDuckGo, keyless, fail soft)
  llm.py       Chat model + structured-output synthesizer (mode-aware)
  report.py    CompetitorsReport / OpportunityReport schemas + deterministic markdown
  db.py        SQLite store (rows keyed by company + mode, research notes for eval)
  tracing.py   Optional Langfuse callback wiring
  evals/       LLM-as-judge eval (separate from agent code): judge.py + runner.py
  cli.py       analyze / list / dedupe / eval commands
```

## Development

```bash
make test    # pytest — deterministic, no network or keys
make lint    # ruff check + format check
```

## Roadmap (deferred, in order)

- API server (FastAPI) around the graph
- Web UI + SSE progress
- More analysts (financials, valuation) and a deterministic score
- Eval layers beyond the LLM judge: contract assertions, golden facts,
  grounding pre-check, trajectory evals

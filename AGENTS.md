# AGENTS.md — project map (keep ≤ ~60 lines)

> Table of contents, not a manual. Add depth in README/`docs/`, keep this stable.

## What this project is

A minimal LangGraph agent: company name in -> web research + competitor analysis
-> structured report -> SQLite. Tracing via Langfuse (optional, auto-detected).

## Commands

```bash
make install              # uv sync --dev
make test                 # pytest (deterministic, no network/keys)
make lint                 # ruff check + format check
make analyze COMPANY="X"  # run the agent
```

## Map

| Module | Role |
| --- | --- |
| `graph.py` | The LangGraph: research -> competitors -> synthesize -> save |
| `state.py` | The single typed state flowing through the graph |
| `prompts/` | ALL prompt prose — system prompts in `*.txt`, user templates in `user.toml` — the only place prompts live |
| `tools.py` | Web tools (DuckDuckGo search, page fetch) as LangChain `@tool`s |
| `llm.py` | Model construction (chat model + structured-output synthesizer) |
| `report.py` | `CompetitorsReport`/`OpportunityReport` schemas + deterministic markdown rendering |
| `db.py` | SQLite persistence (no ORM) |
| `tracing.py` | Optional Langfuse callback wiring (no-op when unconfigured) |
| `cli.py` | Entry point: `analyze` and `list` commands |

## Invariants (enforced by review + lints)

1. Prompts live in `prompts/*.txt` only — no prompt prose in graph/agent code.
2. Tools fail soft: return an error *string*, never raise.
3. Library code never calls `print()` — only `cli.py` prints.
4. No bare `except:` — always name the exception type.
5. Graph nodes are pure functions of `AgentState`; I/O goes through injected
   dependencies (`db`, models, tools) so tests run with fakes.
6. The markdown report is rendered deterministically by `report.py` from the
   structured `FinalReport` — never from free-form model prose.

## Testing rules

- Unit tests must not touch the network or require API keys: inject fakes.
- Any new graph node needs a test that exercises it end-to-end.

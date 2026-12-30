"""Eval runner tests — deterministic, fake judge, no network."""

from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from company_research_agent.config import Settings
from company_research_agent.db import Database
from company_research_agent.evals.judge import JudgeVerdict
from company_research_agent.evals.runner import run_eval

VERDICT = JudgeVerdict(
    task_adherence={"score": 5, "rationale": "on task"},
    grounding={"score": 4, "rationale": "claims sourced"},
    completeness={"score": 4, "rationale": "all sections"},
    source_quality={"score": 4, "rationale": "real urls"},
    coherence={"score": 5, "rationale": "consistent"},
    overall_pass=True,
    notes="fine",
)


def _settings(tmp_path) -> Settings:
    return Settings(
        database_path=str(tmp_path / "db" / "test.db"),
        reports_dir=str(tmp_path / "reports"),
        llm_api_key="unused",
    )


async def test_eval_company_writes_one_report(tmp_path):
    settings = _settings(tmp_path)
    db = Database(settings.database_path)
    db.save(
        "Acme Corp",
        {"verdict": "ok"},
        "# Company Analysis: Acme Corp\n",
        mode="competitors",
        research={"company_research": "company notes", "analysis_research": "competitor notes"},
    )
    judge = RunnableLambda(lambda _messages: VERDICT.model_dump())

    code = await run_eval(settings, company="Acme Corp", judge=judge)

    assert code == 0
    files = list((tmp_path / "reports" / "eval").glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "**Overall: PASS**" in text
    assert "task_adherence" in text
    assert "Acme Corp" in text


async def test_eval_missing_company_returns_1(tmp_path):
    settings = _settings(tmp_path)
    Database(settings.database_path)

    code = await run_eval(settings, company="NoSuchCompany", judge=None)

    assert code == 1


async def test_eval_limit_selects_recent_rows(tmp_path):
    settings = _settings(tmp_path)
    db = Database(settings.database_path)
    for name in ("First Co", "Second Co", "Third Co"):
        db.save(name, {"verdict": "ok"}, f"# {name}\n", research={"company_research": "notes"})
    judge = RunnableLambda(lambda _messages: VERDICT.model_dump())

    code = await run_eval(settings, limit=2, judge=judge)

    assert code == 0
    files = list((tmp_path / "reports" / "eval").glob("*.md"))
    assert {f.name.split("_")[0] for f in files} == {"second-co", "third-co"}  # latest 2

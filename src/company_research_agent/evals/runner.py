"""Eval runner: pick analyses from the DB, judge them, write per-company reports.

Selected rows:
- ``--company X`` -> the latest analysis for company X in the given mode.
- otherwise      -> the latest ``limit`` analyses (any mode).

Each company gets its own eval report under ``reports/eval/``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import Settings
from ..db import Database
from .judge import AXES, JudgeVerdict, judge_prompt, make_judge

logger = logging.getLogger(__name__)

#: Short task descriptions fed to the judge per mode.
MODE_TASK = {
    "competitors": "identify the company's main competitors and analyze how they compare",
    "opportunities": "identify the most promising business opportunities for the company",
}


def _slug(company: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", company.lower()).strip("-") or "company"


def _judge_payload(row: dict[str, Any], mode: str) -> str:
    """Build the human message: task, source documents, report."""
    research = row.get("research") or {}
    company_notes = research.get("company_research", "")
    analysis_notes = research.get("analysis_research", "")
    if company_notes or analysis_notes:
        sources = f"## Company research\n{company_notes}\n\n## Analysis research\n{analysis_notes}"
    else:
        sources = "(not stored for this analysis)"
    return (
        f"Task: analyze {row['company']} in '{mode}' mode — {MODE_TASK.get(mode, mode)}.\n\n"
        f"Source documents:\n{sources}\n\n"
        f"Generated report:\n{row['markdown']}"
    )


def _render_eval_report(row: dict[str, Any], mode: str, verdict: JudgeVerdict) -> str:
    """Deterministic markdown for one company's eval report."""
    lines: list[str] = [
        f"# Eval Report: {row['company']} ({mode} mode)",
        "",
        f"> Generated: {datetime.now(UTC).strftime('%Y-%m-%d')}",
        f"> Analysis: id {row['id']}, created {row['created_at']}",
        "",
        f"**Overall: {'PASS' if verdict.overall_pass else 'FAIL'}**",
        "",
        "| Axis | Score (1-5) | Rationale |",
        "| --- | --- | --- |",
    ]
    for axis in AXES:
        item = getattr(verdict, axis)
        lines.append(f"| {axis} | {item.score} | {item.rationale} |")
    lines.extend(["", "## Judge notes", "", verdict.notes])
    return "\n".join(lines).strip() + "\n"


def _write_report(
    settings: Settings, row: dict[str, Any], mode: str, verdict: JudgeVerdict
) -> None:
    """Print the console line and write this company's eval report file."""
    scores = " ".join(f"{axis}={getattr(verdict, axis).score}" for axis in AXES)
    status = "PASS" if verdict.overall_pass else "FAIL"
    print(f"{row['company']} [{mode}]: {status} ({scores})")

    out_dir = Path(settings.reports_dir) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    dated = datetime.now(UTC).strftime("%Y%m%d")
    path = out_dir / f"{_slug(row['company'])}_{mode}_eval_{dated}.md"
    path.write_text(_render_eval_report(row, mode, verdict), encoding="utf-8")
    print(f"  -> {path}")


def _langfuse_enabled(settings: Settings) -> bool:
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


async def _judge_with_retry(
    judge: Any, payload: str, config: dict[str, Any] | None = None
) -> JudgeVerdict:
    """Judge one payload, retrying once when the model output fails validation.

    Providers occasionally return the nested schema flattened (e.g. an axis as
    a bare int instead of {score, rationale}); one retry is usually enough.
    """
    messages = [SystemMessage(content=judge_prompt()), HumanMessage(content=payload)]
    last_error: Exception | None = None
    for _ in range(2):
        result = await judge.ainvoke(messages, config=config)
        try:
            if isinstance(result, JudgeVerdict):
                return result
            return JudgeVerdict.model_validate(result)
        except Exception as exc:  # noqa: BLE001 — retry below, then re-raise
            last_error = exc
            logger.warning("judge output failed validation, retrying: %s", exc)
    raise last_error  # type: ignore[misc]


def _run_langfuse_experiment(
    settings: Settings, rows: list[dict[str, Any]]
) -> list[JudgeVerdict] | None:
    """Run the judge as a Langfuse experiment (local data, auto-traced).

    Returns the verdicts in ``rows`` order, or None when the experiment could
    not run (bad credentials, network) so the caller falls back to inline
    judging.
    """
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    if settings.langfuse_host:
        os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)

    try:
        from langfuse import Evaluation, get_client
        from langfuse.langchain import CallbackHandler

        client = get_client()
        judge = make_judge(settings)
    except Exception:  # noqa: BLE001 — fall back to inline judging below
        logger.warning("Langfuse experiment skipped (initialization failed)", exc_info=True)
        return None

    handlers: list[Any] = []

    async def task(*, item, **kwargs):
        """Judge one item. Async: run_experiment executes tasks in its own loop.

        The experiment runner sets a current trace for this item; we attach a
        Langfuse callback to that trace so the judge's LLM generation (with its
        token usage -> cost) is recorded inside the experiment.
        """
        trace_id = client.get_current_trace_id()
        config: dict[str, Any] = {}
        if trace_id:
            handler = CallbackHandler(
                trace_context={
                    "trace_id": trace_id,
                    "parent_span_id": client.get_current_observation_id(),
                }
            )
            handlers.append(handler)
            config = {"callbacks": [handler]}
        payload = item["input"]["payload"]
        return (await _judge_with_retry(judge, payload, config)).model_dump()

    def axis_evaluator(*, output, **kwargs):
        evaluations = [
            Evaluation(
                name=f"judge_{axis}",
                value=output[axis]["score"],
                comment=output[axis]["rationale"],
            )
            for axis in AXES
        ]
        evaluations.append(
            Evaluation(
                name="judge_overall_pass",
                value=bool(output["overall_pass"]),
                data_type="BOOLEAN",
            )
        )
        return evaluations

    def avg_score_evaluator(*, item_results, **kwargs):
        """Run-level evaluator: mean composite score across judged analyses.

        Each item's composite is the mean of its five axis scores; the run
        score is the mean of those composites over all items.
        """
        composites = [
            sum(item.output[axis]["score"] for axis in AXES) / len(AXES) for item in item_results
        ]
        total = len(composites)
        avg = sum(composites) / total if total else 0.0
        return Evaluation(
            name="avg_score",
            value=round(avg, 3),
            comment=f"mean composite over {total} analyses: "
            + ", ".join(f"{c:.2f}" for c in composites),
        )

    data = [
        {
            "input": {
                "company": row["company"],
                "mode": row.get("mode", "competitors"),
                "payload": _judge_payload(row, row.get("mode", "competitors")),
            },
            "metadata": {
                "company": row["company"],
                "mode": row.get("mode", "competitors"),
            },
        }
        for row in rows
    ]
    dated = datetime.now(UTC).strftime("%Y%m%d")
    modes = sorted({row.get("mode", "competitors") for row in rows})
    mode_label = modes[0] if len(modes) == 1 else "mixed"
    names = [_slug(row["company"]) for row in rows]
    company_label = names[0] if len(names) == 1 else f"{len(names)}analyses"
    try:
        result = client.run_experiment(
            name="Company Analysis Judge",
            run_name=f"{mode_label}-{company_label}-{dated}",
            description="LLM-as-judge over saved company analyses",
            data=data,
            task=task,
            evaluators=[axis_evaluator],
            run_evaluators=[avg_score_evaluator],
            max_concurrency=2,
            metadata={"judge_model": settings.judge_model or settings.llm_model},
        )
    except Exception:  # noqa: BLE001 — fall back to inline judging below
        logger.warning("Langfuse experiment failed; judging inline", exc_info=True)
        return None

    if result.experiment_url:
        print(f"Langfuse experiment: {result.experiment_url}")

    # Best-effort flush of the judge-generation spans attached to item traces.
    for handler in handlers:
        flush = getattr(getattr(handler, "_langfuse_client", None), "flush", None)
        if callable(flush):
            flush()

    return [JudgeVerdict.model_validate(item.output) for item in result.item_results]


async def run_eval(
    settings: Settings,
    *,
    company: str | None = None,
    mode: str = "competitors",
    limit: int = 5,
    judge: Any | None = None,
) -> int:
    """Judge selected analyses and write one eval report per company. Returns exit code."""
    db = Database(settings.database_path)

    if company:
        row = db.find_latest(company, mode)
        if row is None:
            print(f"no {mode} analysis found for {company!r}")
            return 1
        rows = [row]
    else:
        rows = [db.get(item["id"]) for item in db.list(limit=limit)]
        rows = [row for row in rows if row is not None]
        if not rows:
            print("no analyses in the database yet")
            return 1

    # Langfuse path: the judge runs as a traced experiment (when configured).
    if _langfuse_enabled(settings) and judge is None:
        verdicts = await asyncio.to_thread(_run_langfuse_experiment, settings, rows)
        if verdicts is not None:
            for row, verdict in zip(rows, verdicts, strict=False):
                _write_report(settings, row, row.get("mode", mode), verdict)
            return 0

    # Inline path (no Langfuse, or experiment unavailable, or a judge injected).
    judge = judge or make_judge(settings)
    for row in rows:
        row_mode = row.get("mode", mode)
        verdict = await _judge_with_retry(judge, _judge_payload(row, row_mode))
        _write_report(settings, row, row_mode, verdict)

    return 0

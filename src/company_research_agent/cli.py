"""Command-line interface.

``company-agent analyze "OpenAI"`` runs the graph, prints the report, writes a
dated markdown file to ``reports/`` and saves everything to SQLite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .db import Database
from .graph import build_graph
from .llm import make_chat_model, make_synthesizer
from .tools import TOOLS
from .tracing import make_tracing

logger = logging.getLogger(__name__)


def _slug(company: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", company.lower()).strip("-") or "company"


async def _analyze(
    company: str,
    settings: Settings,
    competitors_min: int,
    competitors_max: int,
    max_recursion_limit: int,
    force: bool,
    mode: str,
) -> tuple[int, dict[str, Any] | None]:
    db = Database(settings.database_path)

    # Cache hit: the company was analyzed before in this mode — output it.
    cached = db.find_latest(company, mode)
    if cached is not None and not force:
        print(
            f"Cached: existing {mode} analysis for {company} "
            f"(id {cached['id']}, {cached['created_at']}). "
            "Use --force to re-analyze."
        )
        print("\n" + "=" * 70 + "\n")
        print(cached["markdown"])
        return 0, cached["report"]

    if not settings.llm_api_key:
        print(
            "error: LLM_API_KEY is not set. Add it to .env (see .env.example) "
            "or export it in your shell.",
            file=sys.stderr,
        )
        return 2, None

    graph = build_graph(
        research_model=make_chat_model(settings),
        competitor_model=make_chat_model(settings),
        synthesizer=make_synthesizer(settings, mode),
        tools=TOOLS,
        db=db,
        mode=mode,
    )
    tracing = make_tracing(settings, company, mode)
    if tracing.handler is not None:
        print("Langfuse tracing: on")

    final: dict[str, Any] = {}
    print(
        f"Analyzing: {company} "
        f"(mode: {mode}, competitors: {competitors_min}-{competitors_max}, "
        f"max recursion: {max_recursion_limit})"
    )
    try:
        async for update in graph.astream(
            {
                "company": company,
                "mode": mode,
                "competitors_min": competitors_min,
                "competitors_max": competitors_max,
                "max_recursion_limit": max_recursion_limit,
            },
            config=tracing.config(),
            stream_mode="updates",
        ):
            for node_name, patch in update.items():
                print(f"  done: {node_name}")
                final.update(patch)
    except Exception as exc:  # noqa: BLE001 — report a clean error to the user
        logger.exception("analysis failed for %r", company)
        print(f"error: analysis failed: {exc}", file=sys.stderr)
        return 1, None
    finally:
        tracing.flush()

    markdown = final.get("markdown")
    report = final.get("report")
    if not markdown or not report:
        print("error: analysis produced no report.", file=sys.stderr)
        return 1, None

    report_dir = Path(settings.reports_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    dated = datetime.now(UTC).strftime("%Y%m%d")
    report_path = report_dir / f"{_slug(company)}_{mode}_{dated}.md"
    report_path.write_text(markdown, encoding="utf-8")

    print(f"Saved to database: {settings.database_path} (id {final.get('saved_id')})")
    print(f"Report file: {report_path}")
    saved_id = final.get("saved_id")
    if saved_id is not None and tracing.trace_id:
        db.update_trace_id(saved_id, tracing.trace_id)
        print(f"Trace: {tracing.trace_url}")
    print("\n" + "=" * 70 + "\n")
    print(markdown)
    return 0, report


def _list(settings: Settings) -> int:
    db = Database(settings.database_path)
    rows = db.list()
    if not rows:
        print("No analyses yet.")
        return 0
    print(f"{'id':>4}  {'created_at':<20}  company / verdict")
    for row in rows:
        print(f"{row['id']:>4}  {row['created_at']:<20}  {row['company']} — {row['verdict']}")
    return 0


def _dedupe(settings: Settings) -> int:
    db = Database(settings.database_path)
    removed = db.dedupe()
    print(f"Removed {removed} duplicate analysis row(s).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="company-agent", description="Company research agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="research a company and save the report")
    analyze.add_argument("company", help="company name (startup or public)")
    analyze.add_argument(
        "--competitors-min",
        type=int,
        default=None,
        help="minimum number of competitors to identify (default: settings)",
    )
    analyze.add_argument(
        "--competitors-max",
        type=int,
        default=None,
        help="maximum number of competitors to identify (default: settings)",
    )
    analyze.add_argument(
        "--max-recursion-limit",
        type=int,
        default=None,
        help="max agent loop steps for research and competitor agents (default: settings)",
    )
    analyze.add_argument(
        "--mode",
        choices=["competitors", "opportunities"],
        default="competitors",
        help="analysis mode: competitors (default) or opportunities",
    )
    analyze.add_argument(
        "--force",
        action="store_true",
        help="re-analyze even if the company is already in the database",
    )
    analyze.add_argument(
        "--json",
        action="store_true",
        help="also print the raw JSON report",
    )

    subparsers.add_parser("list", help="list recent analyses from the database")
    subparsers.add_parser(
        "dedupe",
        help="remove duplicate analyses from the database, keeping the latest per company",
    )
    eval_p = subparsers.add_parser("eval", help="evaluate saved analyses with an LLM judge")
    eval_p.add_argument(
        "--company",
        default=None,
        help="evaluate only this company's latest analysis",
    )
    eval_p.add_argument(
        "--mode",
        choices=["competitors", "opportunities"],
        default="competitors",
        help="mode to look up when --company is given",
    )
    eval_p.add_argument(
        "--limit",
        type=int,
        default=5,
        help="how many latest analyses to evaluate when --company is not given",
    )

    args = parser.parse_args(argv)
    settings = Settings()

    if args.command == "list":
        return _list(settings)
    if args.command == "dedupe":
        return _dedupe(settings)
    if args.command == "eval":
        if not settings.llm_api_key:
            print(
                "error: LLM_API_KEY is not set. Add it to .env (see .env.example) "
                "or export it in your shell.",
                file=sys.stderr,
            )
            return 2
        from .evals import run_eval  # lazy import: evals stays separate from agent code

        return asyncio.run(
            run_eval(settings, company=args.company, mode=args.mode, limit=args.limit)
        )

    competitors_min = (
        args.competitors_min if args.competitors_min is not None else settings.competitors_min
    )
    competitors_max = (
        args.competitors_max if args.competitors_max is not None else settings.competitors_max
    )
    if competitors_min < 1 or competitors_max < competitors_min:
        print(
            "error: invalid competitor range "
            f"({competitors_min}-{competitors_max}); need 1 <= min <= max.",
            file=sys.stderr,
        )
        return 2

    max_recursion_limit = (
        args.max_recursion_limit
        if args.max_recursion_limit is not None
        else settings.max_recursion_limit
    )
    if max_recursion_limit < 4:
        print(
            "error: --max-recursion-limit must be at least 4 "
            "(a tool round costs ~2 steps plus 1 for the final answer).",
            file=sys.stderr,
        )
        return 2

    code, report = asyncio.run(
        _analyze(
            args.company,
            settings,
            competitors_min,
            competitors_max,
            max_recursion_limit,
            args.force,
            args.mode,
        )
    )
    if args.json and code == 0 and report is not None:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return code

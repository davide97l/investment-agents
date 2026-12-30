"""SQLite persistence for analysis results (bare minimum, no ORM)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'competitors',
    created_at TEXT NOT NULL,
    report_json TEXT NOT NULL,
    markdown TEXT NOT NULL,
    research_json TEXT
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Database:
    """Thin wrapper around a SQLite file storing one row per analysis."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute(_SCHEMA)

    def save(
        self,
        company: str,
        report: dict[str, Any],
        markdown: str,
        mode: str = "competitors",
        research: dict[str, Any] | None = None,
    ) -> int:
        """Insert an analysis and return its row id."""
        with sqlite3.connect(self.path) as conn:
            cursor = conn.execute(
                "INSERT INTO analyses (company, mode, created_at, report_json, markdown,"
                " research_json) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    company,
                    mode,
                    _now(),
                    json.dumps(report, ensure_ascii=False),
                    markdown,
                    json.dumps(research, ensure_ascii=False) if research else None,
                ),
            )
            return int(cursor.lastrowid)

    def get(self, analysis_id: int) -> dict[str, Any] | None:
        """Fetch one analysis by id, with report/research parsed back into dicts."""
        with sqlite3.connect(self.path) as conn:
            row = conn.execute(
                "SELECT id, company, mode, created_at, report_json, markdown, research_json"
                " FROM analyses WHERE id = ?",
                (analysis_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "company": row[1],
            "mode": row[2],
            "created_at": row[3],
            "report": json.loads(row[4]),
            "markdown": row[5],
            "research": json.loads(row[6]) if row[6] else None,
        }

    def find_latest(self, company: str, mode: str = "competitors") -> dict[str, Any] | None:
        """Return the most recent analysis for a company + mode (case-insensitive)."""
        with sqlite3.connect(self.path) as conn:
            row = conn.execute(
                "SELECT id, company, mode, created_at, report_json, markdown, research_json"
                " FROM analyses WHERE company = ? COLLATE NOCASE AND mode = ?"
                " ORDER BY id DESC LIMIT 1",
                (company, mode),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "company": row[1],
            "mode": row[2],
            "created_at": row[3],
            "report": json.loads(row[4]),
            "markdown": row[5],
            "research": json.loads(row[6]) if row[6] else None,
        }

    def dedupe(self) -> int:
        """Delete duplicate analyses, keeping the latest row per company + mode.

        Matching is case-insensitive; the newest row (highest id) survives.
        Returns the number of deleted rows.
        """
        with sqlite3.connect(self.path) as conn:
            cursor = conn.execute(
                "DELETE FROM analyses WHERE id NOT IN ("
                " SELECT MAX(id) FROM analyses GROUP BY lower(company), mode)"
            )
            return int(cursor.rowcount)

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent analyses (most recent first), without the full text."""
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(
                "SELECT id, company, mode, created_at, report_json FROM analyses"
                " ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            report = json.loads(row[4])
            out.append(
                {
                    "id": row[0],
                    "company": row[1],
                    "mode": row[2],
                    "created_at": row[3],
                    "verdict": report.get("verdict", "")[:120],
                }
            )
        return out

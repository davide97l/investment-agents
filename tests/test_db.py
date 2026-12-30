"""Database round-trip tests (tmp_path, no network)."""

from __future__ import annotations

import sqlite3

from company_research_agent.db import Database

REPORT = {
    "company": "Acme Corp",
    "overview": "Makes widgets.",
    "competitors": [
        {
            "name": "Beta",
            "description": "Rival widget maker.",
            "positioning": "Weaker tech.",
            "threat_level": "High",
        }
    ],
    "competitive_analysis": "Moat.",
    "risks_opportunities": "Cash burn.",
    "verdict": "Strong.",
    "sources": ["https://example.com/acme"],
}

MARKDOWN = "# Company Analysis: Acme Corp\n"


def test_save_get_roundtrip(tmp_path):
    db = Database(tmp_path / "test.db")
    analysis_id = db.save("Acme Corp", REPORT, MARKDOWN)

    row = db.get(analysis_id)
    assert row is not None
    assert row["company"] == "Acme Corp"
    assert row["created_at"]  # non-empty
    assert row["report"] == REPORT
    assert row["markdown"] == MARKDOWN


def test_get_missing_returns_none(tmp_path):
    db = Database(tmp_path / "test.db")
    assert db.get(999) is None


def test_list_returns_recent_first(tmp_path):
    db = Database(tmp_path / "test.db")
    db.save("First Co", REPORT, MARKDOWN)
    db.save("Second Co", REPORT, MARKDOWN)

    rows = db.list()
    assert [row["company"] for row in rows] == ["Second Co", "First Co"]
    assert "verdict" in rows[0]


def test_update_trace_id_persists(tmp_path):
    db = Database(tmp_path / "test.db")
    analysis_id = db.save("Notion", REPORT, MARKDOWN)

    assert db.get(analysis_id)["trace_id"] is None
    db.update_trace_id(analysis_id, "trace-abc123")
    assert db.get(analysis_id)["trace_id"] == "trace-abc123"
    assert db.find_latest("notion")["trace_id"] == "trace-abc123"


def test_find_latest_is_case_insensitive(tmp_path):
    db = Database(tmp_path / "test.db")
    analysis_id = db.save("Notion", REPORT, MARKDOWN)

    row = db.find_latest("NOTION")
    assert row is not None
    assert row["id"] == analysis_id


def test_find_latest_missing_returns_none(tmp_path):
    db = Database(tmp_path / "test.db")
    db.save("Notion", REPORT, MARKDOWN)
    assert db.find_latest("Slack") is None


def test_dedupe_is_noop_without_duplicates(tmp_path):
    db = Database(tmp_path / "test.db")
    db.save("OpenAI", REPORT, MARKDOWN)
    db.save("Notion", REPORT, MARKDOWN)
    assert db.dedupe() == 0
    assert len(db.list()) == 2


def test_save_upserts_per_company_mode(tmp_path):
    """Re-saving the same (company, mode) overwrites the existing row."""
    db = Database(tmp_path / "test.db")
    first_id = db.save("Notion", REPORT, MARKDOWN)
    second_id = db.save("notion", REPORT, "# updated markdown\n")

    assert second_id == first_id  # same row, not a new one
    assert len(db.list()) == 1
    row = db.get(first_id)
    assert row["markdown"] == "# updated markdown\n"


def test_unique_index_prevents_raw_duplicates(tmp_path):
    """The unique index rejects duplicate (company, mode) even outside save()."""
    db = Database(tmp_path / "test.db")
    db.save("Notion", REPORT, MARKDOWN, mode="competitors")

    with sqlite3.connect(db.path) as conn:
        try:
            conn.execute(
                "INSERT INTO analyses (company, mode, created_at, report_json, markdown)"
                " VALUES ('notion', 'competitors', 'x', '{}', 'y')"
            )
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("duplicate insert should have been rejected")
    assert len(db.list()) == 1


def test_find_latest_scoped_by_mode(tmp_path):
    db = Database(tmp_path / "test.db")
    competitors_id = db.save("Notion", REPORT, MARKDOWN, mode="competitors")
    opportunities_id = db.save("Notion", REPORT, MARKDOWN, mode="opportunities")

    assert db.find_latest("notion", "competitors")["id"] == competitors_id
    assert db.find_latest("notion", "opportunities")["id"] == opportunities_id
    assert db.find_latest("notion")["id"] == competitors_id  # default mode

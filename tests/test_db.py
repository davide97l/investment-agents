"""Database round-trip tests (tmp_path, no network)."""

from __future__ import annotations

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


def test_find_latest_returns_most_recent_case_insensitive(tmp_path):
    db = Database(tmp_path / "test.db")
    first_id = db.save("Notion", REPORT, MARKDOWN)
    second_id = db.save("notion", REPORT, MARKDOWN)

    row = db.find_latest("NOTION")
    assert row is not None
    assert row["id"] == second_id  # latest wins
    assert first_id != second_id


def test_find_latest_missing_returns_none(tmp_path):
    db = Database(tmp_path / "test.db")
    db.save("Notion", REPORT, MARKDOWN)
    assert db.find_latest("Slack") is None


def test_dedupe_keeps_latest_per_company(tmp_path):
    db = Database(tmp_path / "test.db")
    keep_openai = db.save("OpenAI", REPORT, MARKDOWN)
    db.save("Notion", REPORT, MARKDOWN)
    db.save("notion", REPORT, MARKDOWN)
    keep_notion = db.save("NOTION", REPORT, MARKDOWN)  # latest survives

    removed = db.dedupe()
    assert removed == 2  # the two older Notion rows
    rows = db.list()
    ids = {row["id"] for row in rows}
    assert ids == {keep_openai, keep_notion}
    assert db.find_latest("notion")["id"] == keep_notion


def test_dedupe_is_noop_without_duplicates(tmp_path):
    db = Database(tmp_path / "test.db")
    db.save("OpenAI", REPORT, MARKDOWN)
    db.save("Notion", REPORT, MARKDOWN)
    assert db.dedupe() == 0
    assert len(db.list()) == 2


def test_find_latest_scoped_by_mode(tmp_path):
    db = Database(tmp_path / "test.db")
    competitors_id = db.save("Notion", REPORT, MARKDOWN, mode="competitors")
    opportunities_id = db.save("Notion", REPORT, MARKDOWN, mode="opportunities")

    assert db.find_latest("notion", "competitors")["id"] == competitors_id
    assert db.find_latest("notion", "opportunities")["id"] == opportunities_id
    assert db.find_latest("notion")["id"] == competitors_id  # default mode


def test_dedupe_keeps_latest_per_mode(tmp_path):
    db = Database(tmp_path / "test.db")
    db.save("Notion", REPORT, MARKDOWN, mode="competitors")
    keep_comp = db.save("Notion", REPORT, MARKDOWN, mode="competitors")
    db.save("Notion", REPORT, MARKDOWN, mode="opportunities")
    keep_opp = db.save("Notion", REPORT, MARKDOWN, mode="opportunities")

    assert db.dedupe() == 2
    assert db.find_latest("notion", "competitors")["id"] == keep_comp
    assert db.find_latest("notion", "opportunities")["id"] == keep_opp

"""Deterministic tests — no network, no API keys. Everything is injected."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from company_research_agent.db import Database
from company_research_agent.graph import build_graph
from company_research_agent.report import CompetitorsReport, OpportunityReport

FAKE_REPORT = CompetitorsReport(
    company="Acme Corp",
    overview="Acme makes widgets. Private startup, Series B. (https://example.com/acme)",
    competitors=[
        {
            "name": "Beta Inc",
            "description": "Makes similar widgets.",
            "positioning": "Beta has more funding but weaker technology.",
            "threat_level": "High",
        },
        {
            "name": "Gamma Ltd",
            "description": "Adjacent gizmo maker.",
            "positioning": "Different market segment.",
            "threat_level": "Low",
        },
    ],
    competitive_analysis="Acme has a moat in widget tech. (https://example.com/acme)",
    risks_opportunities="Risk: cash burn. Opportunity: new markets.",
    verdict="Competitive position is strong, execution risk remains.",
    sources=["https://example.com/acme", "https://example.com/beta"],
)

FAKE_OPPORTUNITY_REPORT = OpportunityReport(
    company="Acme Corp",
    overview="Acme makes widgets. Private startup. (https://example.com/acme)",
    opportunities=[
        {
            "name": "Enterprise widgets",
            "description": "Sell widgets to large enterprises.",
            "rationale": "Existing tech fits enterprise needs.",
        }
    ],
    opportunity_analysis="Enterprise is the most promising bet.",
    risks_opportunities="Risk: cash burn. Opportunity: enterprise sales.",
    verdict="Enterprise expansion is the clearest opportunity.",
    sources=["https://example.com/acme"],
)


@tool
def fake_web_search(query: str, max_results: int = 5) -> str:
    """Fake search returning canned results."""
    return f"Fake results for: {query}\n- https://example.com/{query.split()[0]}"


def _fake_agent_model(tool_query: str, final_text: str, capture: list | None = None) -> Any:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    class FakeAgentModel(FakeMessagesListChatModel):
        """Fake chat model that tolerates bind_tools (create_agent calls it)."""

        def bind_tools(self, tools, *args, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if capture is not None:
                capture.append(messages)
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    return FakeAgentModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "fake_web_search", "args": {"query": tool_query}, "id": "call_1"}
                ],
            ),
            AIMessage(content=final_text),
        ]
    )


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "test.db")


def build_fake_graph(db: Database, mode: str = "competitors"):
    return build_graph(
        research_model=_fake_agent_model(
            "Acme Corp",
            "Acme makes widgets, private startup. [https://example.com/acme]\n"
            "Sources:\n- https://example.com/acme",
        ),
        competitor_model=_fake_agent_model(
            "Acme Corp competitors",
            "Competitors: Beta Inc [https://example.com/beta], Gamma Ltd "
            "[https://example.com/gamma]\nSources:\n- https://example.com/beta\n"
            "- https://example.com/gamma",
        ),
        synthesizer=RunnableLambda(lambda _messages: FAKE_REPORT.model_dump()),
        tools=[fake_web_search],
        db=db,
        mode=mode,
    )


async def test_graph_end_to_end(db):
    """The full graph runs with fakes and saves the report to the database."""
    graph = build_fake_graph(db)

    state = await graph.ainvoke({"company": "Acme Corp"})

    assert state["saved_id"] == 1
    assert state["report"]["company"] == "Acme Corp"
    assert "# Company Analysis: Acme Corp" in state["markdown"]
    assert "Generated: " in state["markdown"]

    row = db.get(1)
    assert row is not None
    assert row["company"] == "Acme Corp"
    assert row["report"]["verdict"] == FAKE_REPORT.verdict


async def test_graph_research_notes_flow_into_report(db):
    """Research notes must be passed to the synthesizer (no lost context)."""
    captured: dict[str, Any] = {}

    def capture(messages):
        captured["messages"] = messages
        return FAKE_REPORT.model_dump()

    graph = build_graph(
        research_model=_fake_agent_model(
            "Acme Corp", "Company notes with keyword ZXQ-123. [https://example.com/a]"
        ),
        competitor_model=_fake_agent_model(
            "Acme Corp competitors",
            "Competitor notes with keyword VVR-456. [https://example.com/b]",
        ),
        synthesizer=RunnableLambda(capture),
        tools=[fake_web_search],
        db=db,
    )

    await graph.ainvoke({"company": "Acme Corp"})

    human = captured["messages"][-1]
    assert "ZXQ-123" in human.content
    assert "VVR-456" in human.content


async def test_competitor_range_flows_into_prompt(db):
    """The competitor node's user message carries the configured min-max range."""
    captured: list[Any] = []
    graph = build_graph(
        research_model=_fake_agent_model("Acme Corp", "Company notes."),
        competitor_model=_fake_agent_model(
            "Acme Corp competitors", "Competitor notes.", capture=captured
        ),
        synthesizer=RunnableLambda(lambda _messages: FAKE_REPORT.model_dump()),
        tools=[fake_web_search],
        db=db,
    )

    await graph.ainvoke({"company": "Acme Corp", "competitors_min": 2, "competitors_max": 4})

    user_messages = [
        str(message.content)
        for messages in captured
        for message in messages
        if getattr(message, "type", "") == "human"
    ]
    assert any("Identify 2-4 competitors" in text for text in user_messages)


def test_competitors_user_prompt_renders_range_brace_safe():
    from company_research_agent import prompts

    text = prompts.competitors_user("Acme", "notes {with} braces", 3, 7)
    assert "Identify 3-7 competitors" in text
    assert "notes {with} braces" in text  # braces in notes must survive rendering


async def test_opportunities_mode_end_to_end(db):
    """Opportunities mode: second node researches opportunities and saves separately."""
    captured: list[Any] = []
    graph = build_graph(
        research_model=_fake_agent_model(
            "Acme Corp", "Acme makes widgets. [https://example.com/acme]"
        ),
        competitor_model=_fake_agent_model(
            "Acme Corp opportunities",
            "Opportunities: enterprise sales. [https://example.com/opp]",
            capture=captured,
        ),
        synthesizer=RunnableLambda(lambda _messages: FAKE_OPPORTUNITY_REPORT.model_dump()),
        tools=[fake_web_search],
        db=db,
        mode="opportunities",
    )

    state = await graph.ainvoke({"company": "Acme Corp", "mode": "opportunities"})

    assert "## Business Opportunities" in state["markdown"]
    assert state["report"]["opportunities"][0]["name"] == "Enterprise widgets"
    assert db.find_latest("acme corp", "opportunities") is not None
    assert db.find_latest("acme corp", "competitors") is None  # modes cached separately

    user_messages = [
        str(message.content)
        for messages in captured
        for message in messages
        if getattr(message, "type", "") == "human"
    ]
    assert any("business opportunities" in text for text in user_messages)

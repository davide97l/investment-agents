"""The LangGraph definition: research -> competitors -> synthesize -> save.

Bare-minimum pipeline, built for testability: every dependency (models, tools,
database) is injected, so tests swap in fakes and run without network or keys.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph

from . import prompts
from .db import Database
from .report import CompetitorsReport, OpportunityReport, render_markdown
from .state import AgentState


def _final_ai_text(result: dict[str, Any]) -> str:
    """Extract the last assistant message text from a react-agent result."""
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage) and message.content:
            return str(message.content)
    return "No research notes were produced (data gap)."


def build_graph(
    *,
    research_model: Any,
    competitor_model: Any,
    synthesizer: Runnable[Any, Any],
    tools: Sequence[BaseTool],
    db: Database,
    mode: str = "competitors",
):
    """Build the compiled graph. All collaborators are injected for testability.

    ``mode`` selects which second-stage node runs: "competitors" (default) or
    "opportunities". Both agents are built explicitly so each one has its own
    name, system prompt, and node function.
    """
    research_agent = create_agent(
        research_model, tools, system_prompt=prompts.RESEARCHER_SYSTEM, name="company_researcher"
    )
    competitor_agent = create_agent(
        competitor_model,
        tools,
        system_prompt=prompts.COMPETITORS_SYSTEM,
        name="competitor_analyst",
    )
    opportunities_agent = create_agent(
        competitor_model,
        tools,
        system_prompt=prompts.OPPORTUNITIES_SYSTEM,
        name="opportunity_analyst",
    )

    async def research_company(state: AgentState) -> dict[str, Any]:
        """Node 1: web research about the company itself."""
        result = await research_agent.ainvoke(
            {"messages": [("user", prompts.researcher_user(state["company"]))]},
            config={"recursion_limit": state.get("max_recursion_limit", 24)},
        )
        return {"company_research": _final_ai_text(result)}

    async def competitor_analysis(state: AgentState) -> dict[str, Any]:
        """Node 2 (competitors mode): identify and analyze competitors."""
        result = await competitor_agent.ainvoke(
            {
                "messages": [
                    (
                        "user",
                        prompts.competitors_user(
                            state["company"],
                            state.get("company_research", ""),
                            state.get("competitors_min", 5),
                            state.get("competitors_max", 8),
                        ),
                    )
                ]
            },
            config={"recursion_limit": state.get("max_recursion_limit", 24)},
        )
        return {"competitor_research": _final_ai_text(result)}

    async def opportunity_analysis(state: AgentState) -> dict[str, Any]:
        """Node 2 (opportunities mode): identify business opportunities."""
        result = await opportunities_agent.ainvoke(
            {
                "messages": [
                    (
                        "user",
                        prompts.opportunities_user(
                            state["company"], state.get("company_research", "")
                        ),
                    )
                ]
            },
            config={"recursion_limit": state.get("max_recursion_limit", 24)},
        )
        return {"opportunity_research": _final_ai_text(result)}

    async def synthesize(state: AgentState) -> dict[str, Any]:
        """Node 3: merge notes into the structured report (no tools)."""
        mode = state.get("mode", "competitors")
        second = (
            state.get("opportunity_research", "")
            if mode == "opportunities"
            else state.get("competitor_research", "")
        )
        system_prompt = (
            prompts.SYNTHESIZER_OPPORTUNITIES_SYSTEM
            if mode == "opportunities"
            else prompts.SYNTHESIZER_SYSTEM
        )
        result = await synthesizer.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=prompts.synthesizer_user(
                        state["company"], state.get("company_research", ""), second, mode
                    )
                ),
            ]
        )
        if isinstance(result, (CompetitorsReport, OpportunityReport)):
            report = result.model_dump()
        elif isinstance(result, dict):
            report = result
        else:
            raise ValueError(f"Unexpected synthesizer output type: {type(result)!r}")
        return {"report": report, "markdown": render_markdown(report, _utc_date(), mode)}

    def save(state: AgentState) -> dict[str, Any]:
        """Node 4: persist the result to SQLite."""
        mode = state.get("mode", "competitors")
        research = {
            "company_research": state.get("company_research", ""),
            "analysis_research": state.get("competitor_research", "")
            or state.get("opportunity_research", ""),
        }
        saved_id = db.save(
            state["company"],
            state["report"],
            state["markdown"],
            mode=mode,
            research=research,
        )
        return {"saved_id": saved_id}

    graph = StateGraph(AgentState)
    graph.add_node("research", research_company)
    graph.add_node("synthesize", synthesize)
    graph.add_node("save", save)
    if mode == "opportunities":
        graph.add_node("opportunities", opportunity_analysis)
        graph.add_edge("research", "opportunities")
        graph.add_edge("opportunities", "synthesize")
    else:
        graph.add_node("competitors", competitor_analysis)
        graph.add_edge("research", "competitors")
        graph.add_edge("competitors", "synthesize")
    graph.add_edge(START, "research")
    graph.add_edge("synthesize", "save")
    graph.add_edge("save", END)
    return graph.compile()


def _utc_date() -> str:
    from datetime import datetime

    return datetime.now(UTC).strftime("%Y-%m-%d")

"""Shared graph state.

One typed dict flows through every LangGraph node. ``total=False`` keeps node
return values as partial updates.
"""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """State flowing through the analysis graph."""

    company: str
    mode: str
    company_research: str
    competitor_research: str
    opportunity_research: str
    competitors_min: int
    competitors_max: int
    max_recursion_limit: int
    report: dict[str, Any] | None
    markdown: str
    saved_id: int | None
    error: str

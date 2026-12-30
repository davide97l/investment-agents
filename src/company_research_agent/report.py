"""Report schema (structured output contract) and deterministic markdown rendering."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Competitor(BaseModel):
    """One competitor of the target company."""

    name: str
    description: str = Field(description="What the competitor does, 1-2 sentences")
    positioning: str = Field(
        description="How it compares to the target company (strengths/weaknesses)"
    )
    threat_level: str = Field(description="High, Medium, or Low")


class CompetitorsReport(BaseModel):
    """Structured output produced by the synthesizer node (competitors mode)."""

    company: str
    overview: str = Field(description="2-4 sentences: what the company does, stage, and key facts")
    competitors: list[Competitor] = Field(description="5-8 identified competitors")
    competitive_analysis: str = Field(
        description="Moat, differentiation, market position of the company vs competitors"
    )
    risks_opportunities: str = Field(description="Main risks and opportunities")
    verdict: str = Field(description="2-3 sentence analyst verdict")
    sources: list[str] = Field(description="URLs actually used in the research")


class Opportunity(BaseModel):
    """One business opportunity for the target company."""

    name: str
    description: str = Field(description="What the opportunity is, 1-2 sentences")
    rationale: str = Field(description="Why it fits this company and the supporting evidence")


class OpportunityReport(BaseModel):
    """Structured output produced by the synthesizer node (opportunities mode)."""

    company: str
    overview: str = Field(description="2-4 sentences: what the company does, stage, and key facts")
    opportunities: list[Opportunity] = Field(description="5-8 identified business opportunities")
    opportunity_analysis: str = Field(
        description="Which opportunities are most promising for the company and why"
    )
    risks_opportunities: str = Field(description="Main risks and opportunities")
    verdict: str = Field(description="2-3 sentence analyst verdict")
    sources: list[str] = Field(description="URLs actually used in the research")


def render_markdown(report: dict[str, Any], generated_at: str, mode: str = "competitors") -> str:
    """Deterministically render a report dict into markdown (never from model prose)."""
    if mode == "opportunities":
        return _render_opportunities(OpportunityReport.model_validate(report), generated_at)
    return _render_competitors(CompetitorsReport.model_validate(report), generated_at)


def _render_competitors(parsed: CompetitorsReport, generated_at: str) -> str:
    lines: list[str] = [
        f"# Company Analysis: {parsed.company}",
        "",
        f"> Generated: {generated_at}",
        "",
        "## Overview",
        "",
        parsed.overview,
        "",
        "## Competitors",
        "",
    ]
    if parsed.competitors:
        for index, comp in enumerate(parsed.competitors, start=1):
            lines.append(f"### {index}. {comp.name} — Threat: {comp.threat_level}")
            lines.extend(["", f"- **Description:** {comp.description}", ""])
            lines.append(f"- **Positioning vs {parsed.company}:** {comp.positioning}")
            lines.append("")
    else:
        lines.extend(["No competitors identified (data gap).", ""])

    lines.extend(
        [
            "## Competitive Analysis",
            "",
            parsed.competitive_analysis,
            "",
            "## Risks & Opportunities",
            "",
            parsed.risks_opportunities,
            "",
            "## Verdict",
            "",
            parsed.verdict,
            "",
            "## Sources",
            "",
        ]
    )
    if parsed.sources:
        lines.extend(f"- {source}" for source in parsed.sources)
    else:
        lines.append("- No sources captured (data gap).")
    return "\n".join(lines).strip() + "\n"


def _render_opportunities(parsed: OpportunityReport, generated_at: str) -> str:
    """Render an opportunities-mode report (mirrors the competitors layout)."""
    lines: list[str] = [
        f"# Company Analysis: {parsed.company}",
        "",
        f"> Generated: {generated_at}",
        "",
        "## Overview",
        "",
        parsed.overview,
        "",
        "## Business Opportunities",
        "",
    ]
    if parsed.opportunities:
        for index, opp in enumerate(parsed.opportunities, start=1):
            lines.append(f"### {index}. {opp.name}")
            lines.extend(["", f"- **Description:** {opp.description}", ""])
            lines.append(f"- **Rationale:** {opp.rationale}")
            lines.append("")
    else:
        lines.extend(["No opportunities identified (data gap).", ""])

    lines.extend(
        [
            "## Opportunity Analysis",
            "",
            parsed.opportunity_analysis,
            "",
            "## Risks & Opportunities",
            "",
            parsed.risks_opportunities,
            "",
            "## Verdict",
            "",
            parsed.verdict,
            "",
            "## Sources",
            "",
        ]
    )
    if parsed.sources:
        lines.extend(f"- {source}" for source in parsed.sources)
    else:
        lines.append("- No sources captured (data gap).")
    return "\n".join(lines).strip() + "\n"

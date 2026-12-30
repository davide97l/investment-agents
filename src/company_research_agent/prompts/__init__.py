"""Prompt assets.

System prompts live in plain-text files next to this module; the user-message
templates for the graph nodes live together in ``user.toml``. Everything is
versioned in git and loaded once at import time. No prompt prose belongs in
agent/graph code — graph nodes only call the render functions below.

Templates use ``{placeholder}`` tokens (company, company_research, ...).
Rendering uses plain ``str.replace`` instead of ``str.format`` because the
research notes being substituted can contain literal braces, which would break
``str.format``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

_DIR = Path(__file__).parent


def _load(filename: str) -> str:
    return (_DIR / filename).read_text(encoding="utf-8").strip()


def _render(template: str, **values: str) -> str:
    """Substitute ``{key}`` tokens in a template (brace-safe, unlike format)."""
    text = template
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text


RESEARCHER_SYSTEM = _load("researcher.txt")
COMPETITORS_SYSTEM = _load("competitors.txt")
OPPORTUNITIES_SYSTEM = _load("opportunities.txt")
SYNTHESIZER_SYSTEM = _load("synthesizer.txt")
SYNTHESIZER_OPPORTUNITIES_SYSTEM = _load("synthesizer_opportunities.txt")

with (_DIR / "user.toml").open("rb") as handle:
    _USER = tomllib.load(handle)


def researcher_user(company: str) -> str:
    """User message for the company-research node."""
    return _render(_USER["researcher"]["text"].strip(), company=company)


def competitors_user(
    company: str, company_research: str, competitors_min: int, competitors_max: int
) -> str:
    """User message for the competitor-analysis node (gets prior research)."""
    return _render(
        _USER["competitors"]["text"].strip(),
        company=company,
        company_research=company_research,
        competitors_min=str(competitors_min),
        competitors_max=str(competitors_max),
    )


def opportunities_user(company: str, company_research: str) -> str:
    """User message for the opportunity-analysis node (gets prior research)."""
    return _render(
        _USER["opportunities"]["text"].strip(),
        company=company,
        company_research=company_research,
    )


def synthesizer_user(
    company: str, company_research: str, second_research: str, mode: str = "competitors"
) -> str:
    """User message for the synthesizer node (company + second-section notes)."""
    if mode == "opportunities":
        return _render(
            _USER["synthesizer_opportunities"]["text"].strip(),
            company=company,
            company_research=company_research,
            opportunity_research=second_research,
        )
    return _render(
        _USER["synthesizer"]["text"].strip(),
        company=company,
        company_research=company_research,
        competitor_research=second_research,
    )

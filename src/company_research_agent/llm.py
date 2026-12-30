"""Model construction (kept separate from graph wiring)."""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI

from .config import Settings
from .report import CompetitorsReport, OpportunityReport


def make_chat_model(
    settings: Settings,
    model: str | None = None,
    temperature: float = 0.2,
) -> ChatOpenAI:
    """OpenAI-compatible chat model (DeepSeek by default).

    ``model`` overrides the configured model id (used by the eval judge);
    ``temperature`` defaults to 0.2 for analysis calls.
    """
    return ChatOpenAI(
        model=model or settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=temperature,
        timeout=90,
        max_retries=2,
    )


def make_synthesizer(settings: Settings, mode: str = "competitors") -> Any:
    """Chat model constrained to emit the schema matching the analysis mode."""
    schema = OpportunityReport if mode == "opportunities" else CompetitorsReport
    return make_chat_model(settings).with_structured_output(schema, method="function_calling")

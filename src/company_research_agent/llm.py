"""Model construction (kept separate from graph wiring)."""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI

from .config import Settings
from .report import CompetitorsReport, OpportunityReport


def make_chat_model(settings: Settings) -> ChatOpenAI:
    """OpenAI-compatible chat model (DeepSeek by default)."""
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0.2,
        timeout=90,
        max_retries=2,
    )


def make_synthesizer(settings: Settings, mode: str = "competitors") -> Any:
    """Chat model constrained to emit the schema matching the analysis mode."""
    schema = OpportunityReport if mode == "opportunities" else CompetitorsReport
    return make_chat_model(settings).with_structured_output(schema, method="function_calling")

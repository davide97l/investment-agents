"""LLM-as-judge: schema, prompt, and judge construction.

The judge compares the generated report against (1) the original task,
(2) the source documents gathered by the agents, and (3) evaluation criteria.
It is a separate model from the agent's, with temperature 0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_PROMPT = (Path(__file__).parent.parent / "prompts" / "judge.txt").read_text(encoding="utf-8")


class AxisScore(BaseModel):
    """One rubric axis: 1 (terrible) to 5 (excellent) plus evidence."""

    score: int = Field(ge=1, le=5)
    rationale: str = Field(description="Specific claim or section behind this score")


class JudgeVerdict(BaseModel):
    """Structured output produced by the eval judge."""

    task_adherence: AxisScore
    grounding: AxisScore
    completeness: AxisScore
    source_quality: AxisScore
    coherence: AxisScore
    overall_pass: bool
    notes: str


AXES = ("task_adherence", "grounding", "completeness", "source_quality", "coherence")


def judge_prompt() -> str:
    """System prompt for the judge (loaded from prompts/judge.txt)."""
    return _PROMPT


def make_judge(settings) -> Any:
    """Structured-output chat model for judging (temperature 0)."""
    from ..llm import make_chat_model

    model = make_chat_model(settings, model=settings.judge_model or None, temperature=0.0)
    return model.with_structured_output(JudgeVerdict, method="function_calling")

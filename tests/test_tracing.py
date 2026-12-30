"""Tracing wiring tests (no network — the handler is lazy until flush/auth)."""

from __future__ import annotations

from company_research_agent.config import Settings
from company_research_agent.tracing import Tracing, make_tracing


def test_disabled_when_keys_missing():
    settings = Settings(langfuse_public_key="", langfuse_secret_key="")
    tracing = make_tracing(settings, "Acme Corp")
    assert tracing.handler is None
    assert tracing.config() == {}


def test_enabled_carries_trace_metadata():
    settings = Settings(
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
        llm_model="deepseek-chat",
    )
    tracing = make_tracing(settings, "Acme Corp")
    assert tracing.handler is not None
    assert tracing.metadata == {
        "langfuse_trace_name": "Competitors Analysis",
        "company": "Acme Corp",
        "mode": "competitors",
        "model": "deepseek-chat",
    }
    config = tracing.config()
    assert config["metadata"] == tracing.metadata
    assert config["callbacks"] == [tracing.handler]


def test_opportunities_mode_gets_its_own_trace_name():
    settings = Settings(
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
        llm_model="deepseek-chat",
    )
    tracing = make_tracing(settings, "Acme Corp", mode="opportunities")
    assert tracing.metadata["langfuse_trace_name"] == "Opportunities Analysis"
    assert tracing.metadata["mode"] == "opportunities"


def test_config_without_handler_is_metadata_only():
    tracing = Tracing(metadata={"langfuse_trace_name": "x"})
    assert tracing.config() == {"metadata": {"langfuse_trace_name": "x"}}


def test_trace_id_exposes_handler_trace():
    class FakeHandler:
        last_trace_id = "trace-123"

    tracing = Tracing(handler=FakeHandler())
    assert tracing.trace_id == "trace-123"
    assert tracing.trace_url.endswith("/trace/trace-123")


def test_trace_id_none_without_handler():
    assert Tracing().trace_id is None
    assert Tracing().trace_url is None

"""Optional Langfuse tracing.

Tracing activates only when ``LANGFUSE_PUBLIC_KEY`` + ``LANGFUSE_SECRET_KEY``
are configured; otherwise every call is a no-op. The LangChain callback handler
is passed through LangGraph's run config, so the whole graph (LLM calls and
tool calls) is traced automatically.

Trace-level attributes are set through the run config's ``metadata`` dict. The
handler reads these keys specially:

- ``langfuse_trace_name``  -> trace name (shown in the traces table)
- ``langfuse_session_id``  -> session id
- ``langfuse_user_id``     -> user id
- ``langfuse_tags``        -> trace tags

Any other key is stored as plain trace metadata (filterable in the UI). Note:
the traces-table "Provided Model Name" column reflects the *observation* model,
which the callback integration sets per LLM generation — the trace-level copy of
the model is kept in ``metadata["model"]`` below.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

CLOUD_HOST = "https://cloud.langfuse.com"


@dataclass
class Tracing:
    """Hold the optional callback handler and expose graph config helpers."""

    handler: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def config(self) -> dict[str, Any]:
        """RunnableConfig fragment to pass to graph.ainvoke/astream."""
        config: dict[str, Any] = {}
        if self.metadata:
            config["metadata"] = self.metadata
        if self.handler is not None:
            config["callbacks"] = [self.handler]
        return config

    def flush(self) -> None:
        """Best-effort flush of buffered traces before the process exits."""
        if self.handler is None:
            return
        client = getattr(self.handler, "_langfuse_client", None)
        flush = getattr(client, "flush", None)
        if callable(flush):
            flush()

    @property
    def trace_id(self) -> str | None:
        """Langfuse trace id of the run (set once tracing is active)."""
        if self.handler is None:
            return None
        return getattr(self.handler, "last_trace_id", None)

    @property
    def trace_url(self) -> str | None:
        trace_id = self.trace_id
        if not trace_id:
            return None
        host = os.environ.get("LANGFUSE_HOST", CLOUD_HOST).rstrip("/")
        return f"{host}/trace/{trace_id}"


def make_tracing(settings, company: str, mode: str = "competitors") -> Tracing:
    """Build the Langfuse handler, or a no-op Tracing when not configured."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return Tracing()
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    if settings.langfuse_host:
        os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)
    try:
        from langfuse.langchain import CallbackHandler

        trace_name = "Opportunities Analysis" if mode == "opportunities" else "Competitors Analysis"
        metadata = {
            "langfuse_trace_name": trace_name,
            "company": company,
            "mode": mode,
            "model": settings.llm_model,
        }
        return Tracing(handler=CallbackHandler(), metadata=metadata)
    except Exception:  # noqa: BLE001 — tracing is optional, never block the run
        logger.warning("Langfuse tracing disabled (initialization failed)", exc_info=True)
        return Tracing()

"""Web tools for the research agents.

Tools are LangChain ``@tool`` functions so LangGraph's tool node can execute
them directly. Both fail soft: they return an error *string* (never raise), so
a failed search becomes a data gap in the research notes instead of a crash.
"""

from __future__ import annotations

import importlib
import re

import httpx
from bs4 import BeautifulSoup
from langchain_core.tools import tool

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def _ddg_results(query: str, max_results: int) -> list[dict[str, str]]:
    """Search DuckDuckGo: SDK first, lite-HTML endpoint as fallback. Never raises."""

    def via_sdk() -> list[dict[str, str]]:
        for module_name in ("ddgs", "duckduckgo_search"):
            module = importlib.import_module(module_name)
            cls = getattr(module, "DDGS", None)
            if cls is None:
                continue
            with cls() as client:  # noqa: SIM117 — context may raise
                return client.text(query, max_results=max_results)  # type: ignore[no-any-return]
        return []

    def via_html() -> list[dict[str, str]]:
        with httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=15,
            follow_redirects=True,
        ) as client:
            resp = client.post("https://lite.duckduckgo.com/lite/", data={"q": query})
        if resp.status_code >= 400:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        results: list[dict[str, str]] = []
        for table in soup.select("table"):
            link = table.select_one("a.result-link")
            if link is None:
                continue
            snippet = table.select_one(".result-snippet")
            href = link.get("href", "")
            if href.startswith("//"):
                href = "https:" + href
            results.append(
                {
                    "title": link.get_text(strip=True),
                    "href": href,
                    "body": snippet.get_text(strip=True) if snippet else "",
                }
            )
            if len(results) >= max_results:
                break
        return results

    try:
        results = via_sdk()
        return results if results else via_html()
    except Exception:  # noqa: BLE001 — tool contract: never raise
        return via_html()


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web. Returns the top results as "title / URL / snippet" lines."""
    results = _ddg_results(query, max_results)
    if not results:
        return "No search results found (data gap)."
    lines = [f"Search results for: {query}", ""]
    for index, result in enumerate(results, start=1):
        lines.append(f"{index}. {result.get('title', '')}")
        lines.append(f"   URL: {result.get('href', '')}")
        lines.append(f"   {result.get('body', '')}")
        lines.append("")
    return "\n".join(lines).strip()


@tool
async def fetch_page(url: str) -> str:
    """Fetch a web page and return its readable text (truncated)."""
    try:
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            timeout=15,
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
        if resp.status_code >= 400:
            return f"Fetch failed: HTTP {resp.status_code} (data gap)."
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
        return text[:6000]
    except Exception as exc:  # noqa: BLE001 — tool contract: never raise
        return f"Fetch failed: {type(exc).__name__} (data gap)."


TOOLS = [web_search, fetch_page]

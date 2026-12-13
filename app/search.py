"""Web search. Uses Tavily (built for LLM agents, free tier) when TAVILY_API_KEY is set,
otherwise falls back to DuckDuckGo (no key needed: pip install ddgs)."""
from __future__ import annotations

import os

from app import config


def web_search(query: str, k: int = config.RESULTS_PER_QUERY) -> list[dict]:
    """Return a list of {"title", "url", "content"} dicts."""
    if os.getenv("TAVILY_API_KEY"):
        from tavily import TavilyClient

        resp = TavilyClient().search(query, max_results=k, search_depth="advanced")
        return [{"title": r.get("title", ""), "url": r["url"], "content": r.get("content", "")}
                for r in resp.get("results", [])]
    try:
        from ddgs import DDGS
    except ImportError as e:
        raise RuntimeError("Set TAVILY_API_KEY or `pip install ddgs` for web search.") from e
    with DDGS() as ddgs:
        return [{"title": r.get("title", ""), "url": r.get("href", ""), "content": r.get("body", "")}
                for r in ddgs.text(query, max_results=k)]

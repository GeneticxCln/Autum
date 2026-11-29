"""Opt-in web grounding capability (`web_search`) for Autum (v1.3).

Security & privacy invariants (plan §5.1, §5.3, §5.5):
- Disabled by default (`Config.web_search = False`); zero network traffic unless
  the user explicitly opts in via Settings or `config.toml`.
- Supports a user-hosted SearXNG instance (`searxng_url`) or privacy-respecting
  DuckDuckGo Lite + Wikipedia summary lookup with no API keys or extra packages.
- All returned snippets are strictly marked `observed_output=True` (`Provenance.OBSERVED`)
  and passed through `redact_sensitive()`, so untrusted web content can NEVER
  authorize actions or escalate into USER-provenance system-prompt memories.
"""

from __future__ import annotations

from html.parser import HTMLParser
import re
from typing import Any, Callable
import urllib.parse

import httpx

from autum.config import Config
from autum.logging import redact_sensitive
from autum.tools import Capability, PermissionLevel, ToolRegistry

_USER_AGENT = "Autum/1.3 (Local Linux Voice Assistant; +https://github.com/GeneticxCln/Autum)"
_WS_RE = re.compile(r"\s+")


def _clean_text(text: str, max_len: int = 260) -> str:
    collapsed = _WS_RE.sub(" ", (text or "")).strip()
    redacted = redact_sensitive(collapsed)
    return redacted[:max_len]


class _DdgHtmlParser(HTMLParser):
    """Minimal parser extracting top result titles, URLs, and snippets from DuckDuckGo HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_href = ""
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        if tag == "a" and "result__a" in cls:
            self._flush_pending()
            self._in_title = True
            self._cur_href = _unwrap_ddg_url(attr_map.get("href", ""))
            self._cur_title = []
        elif tag in ("a", "div", "td", "span") and ("result__snippet" in cls or "result-snippet" in cls):
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        elif self._in_snippet and tag in ("a", "div", "td", "span"):
            self._in_snippet = False
            self._flush_pending()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)

    def _flush_pending(self) -> None:
        title = _clean_text("".join(self._cur_title), 140)
        snippet = _clean_text("".join(self._cur_snippet), 260)
        href = self._cur_href.strip()
        if title and (snippet or href) and len(self.results) < 6:
            self.results.append({"title": title, "url": href[:240], "snippet": snippet})
        self._cur_title = []
        self._cur_snippet = []
        self._cur_href = ""


def _unwrap_ddg_url(href: str) -> str:
    if not href:
        return ""
    if "uddg=" in href:
        parsed = urllib.parse.urlparse(href)
        qs = urllib.parse.parse_qs(parsed.query)
        if qs.get("uddg"):
            return urllib.parse.unquote(qs["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


async def search_searxng(
    client: httpx.AsyncClient,
    query: str,
    searxng_url: str,
    *,
    max_results: int = 5,
) -> list[dict[str, str]]:
    base = searxng_url.rstrip("/")
    r = await client.get(
        f"{base}/search",
        params={"q": query, "format": "json"},
        headers={"User-Agent": _USER_AGENT},
        timeout=7.0,
    )
    if r.status_code != 200:
        raise RuntimeError(f"SearXNG returned HTTP {r.status_code}")
    data = r.json()
    out: list[dict[str, str]] = []
    for item in (data.get("results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        title = _clean_text(str(item.get("title") or ""), 140)
        url = str(item.get("url") or "").strip()[:240]
        snippet = _clean_text(str(item.get("content") or ""), 260)
        if title:
            out.append({"title": title, "url": url, "snippet": snippet})
    return out


async def search_duckduckgo_and_wikipedia(
    client: httpx.AsyncClient,
    query: str,
    *,
    max_results: int = 5,
) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    try:
        r = await client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": _USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
            timeout=7.0,
            follow_redirects=True,
        )
        if r.status_code == 200 and r.text:
            parser = _DdgHtmlParser()
            parser.feed(r.text)
            parser._flush_pending()
            results.extend(parser.results[:max_results])
    except (httpx.HTTPError, ValueError):
        pass

    if len(results) < 2:
        try:
            wr = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 3,
                    "format": "json",
                },
                headers={"User-Agent": _USER_AGENT},
                timeout=5.0,
            )
            if wr.status_code == 200:
                hits = ((wr.json() or {}).get("query") or {}).get("search") or []
                for h in hits:
                    if not isinstance(h, dict):
                        continue
                    title = _clean_text(str(h.get("title") or ""), 120)
                    raw_snip = re.sub(r"<[^>]+>", "", str(h.get("snippet") or ""))
                    snippet = _clean_text(raw_snip, 260)
                    if title and len(results) < max_results:
                        slug = urllib.parse.quote(title.replace(" ", "_"))
                        results.append(
                            {
                                "title": f"{title} (Wikipedia)",
                                "url": f"https://en.wikipedia.org/wiki/{slug}",
                                "snippet": snippet,
                            }
                        )
        except (httpx.HTTPError, ValueError):
            pass

    return results[:max_results]


def register_web_search_capabilities(
    registry: ToolRegistry,
    *,
    client: httpx.AsyncClient,
    get_config: Callable[[], Config],
) -> None:
    """Register opt-in `web_search` capability (hidden from schema unless `cfg.web_search` is True)."""

    async def _exec_search(args: dict[str, Any]) -> dict[str, Any]:
        cfg = get_config()
        if not cfg.web_search:
            raise PermissionError("web_search is disabled in Settings (enable Web Search Grounding in Settings first)")
        query = str(args["query"]).strip()
        limit = max(1, min(6, int(args.get("max_results") or 5)))
        if cfg.searxng_url.strip():
            hits = await search_searxng(client, query, cfg.searxng_url.strip(), max_results=limit)
            engine = "searxng"
        else:
            hits = await search_duckduckgo_and_wikipedia(client, query, max_results=limit)
            engine = "duckduckgo"
        return {
            "query": query,
            "engine": engine,
            "count": len(hits),
            "results": hits,
        }

    async def _verify_search(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        return isinstance(result.get("results"), list)

    registry.register(
        Capability(
            name="web_search",
            description=(
                "Search the web for unfamiliar projects, recent software/Linux tools, current events, "
                "or factual questions you are not 100% certain about. Always prefer searching over guessing."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2, "maxLength": 200, "description": "Concise search query"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 6, "description": "Max results (default 5)"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            output_schema={"type": "object", "required": ["query", "results", "count"]},
            permission_level=PermissionLevel.READ_ONLY,
            timeout_s=10.0,
            observed_output=True,  # Strictly untrusted data (§5.1)
            enabled=lambda: bool(get_config().web_search),
            execute=_exec_search,
            verify=_verify_search,
            target_summary=lambda a: f"web search '{a['query']}'",
        )
    )

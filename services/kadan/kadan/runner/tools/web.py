"""Zero-config DuckDuckGo web search and readable HTTP(S) page reader."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from html.parser import HTMLParser
from typing import Any, Protocol
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, field_validator

from ...api.config import ServiceError
from .base import Arguments

logger = logging.getLogger(__name__)

DUCKDUCKGO_HTML_URL = "https://html.duckduckgo.com/html/"
DUCKDUCKGO_LITE_URL = "https://lite.duckduckgo.com/lite/"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
)
DEFAULT_WEB_HEADERS: dict[str, str] = {
    "User-Agent": DEFAULT_USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.5",
}

DEFAULT_MAX_RESULTS = 5
MAX_SEARCH_RESULTS = 10
MAX_QUERY_CHARS = 300
MAX_URL_CHARS = 2000
DEFAULT_WEB_TIMEOUT_SECONDS = 10.0
DEFAULT_SEARCH_MIN_INTERVAL_SECONDS = 1.5
DEFAULT_MAX_SEARCH_RESPONSE_BYTES = 1_024 * 1_024  # 1 MiB
DEFAULT_MAX_RESPONSE_BYTES = 512 * 1_024  # 512 KiB
DEFAULT_MAX_TEXT_CHARS = 12_000
MAX_ALLOWED_TEXT_CHARS = 24_000
DEFAULT_MAX_REDIRECTS = 5

_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_ALLOWED_TEXT_MEDIA_TYPES = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "application/json",
        "application/xml",
        "text/xml",
        "text/csv",
    }
)
_DUCKDUCKGO_HOSTS = frozenset(
    {
        "duckduckgo.com",
        "www.duckduckgo.com",
        "html.duckduckgo.com",
        "lite.duckduckgo.com",
    }
)


class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""


class WebSearchOutput(BaseModel):
    query: str
    results: list[WebSearchResult]


class WebFetchOutput(BaseModel):
    url: str
    final_url: str
    title: str | None = None
    content_type: str
    content: str
    truncated: bool = False


class AsyncRateLimiter:
    """Simple monotonic-clock async rate limiter for polite outbound requests."""

    def __init__(
        self,
        min_interval_seconds: float = DEFAULT_SEARCH_MIN_INTERVAL_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative")
        self.min_interval_seconds = min_interval_seconds
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._last_request_at: float | None = None

    async def acquire(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        async with self._lock:
            now = self._clock()
            if self._last_request_at is not None:
                elapsed = now - self._last_request_at
                remaining = self.min_interval_seconds - elapsed
                if remaining > 0:
                    await self._sleep(remaining)
                    now = self._clock()
            self._last_request_at = now


def validate_http_url(url: str) -> str:
    """Validate basic HTTP(S) URL syntax without blocking any host or IP."""
    cleaned = url.strip()
    if not cleaned or len(cleaned) > MAX_URL_CHARS:
        raise ServiceError(
            "That web address is missing or too long to open.",
            400,
            "invalid_url",
        )
    if any(ord(ch) < 32 or ch.isspace() for ch in cleaned):
        raise ServiceError(
            "That web address contains invalid characters.",
            400,
            "invalid_url",
        )
    try:
        parsed = urlsplit(cleaned)
    except ValueError as error:
        raise ServiceError(
            "That web address isn't valid.",
            400,
            "invalid_url",
        ) from error

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ServiceError(
            "Only http and https web addresses can be opened.",
            400,
            "invalid_url",
        )
    host = (parsed.hostname or "").strip()
    if not host:
        raise ServiceError(
            "That web address is missing a website hostname.",
            400,
            "invalid_url",
        )
    try:
        port = parsed.port
    except ValueError as error:
        raise ServiceError(
            "That web address has an invalid port.",
            400,
            "invalid_url",
        ) from error
    if port is not None and not (1 <= port <= 65535):
        raise ServiceError(
            "That web address has an invalid port.",
            400,
            "invalid_url",
        )
    return cleaned


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def unwrap_duckduckgo_url(href: str) -> str | None:
    """Unwrap DuckDuckGo `/l/?uddg=...` redirect URLs and skip ads or non-HTTP(S) links."""
    raw = href.strip()
    if not raw:
        return None
    if raw.startswith("//"):
        candidate = "https:" + raw
    elif raw.startswith("/"):
        candidate = "https://duckduckgo.com" + raw
    else:
        candidate = raw

    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None

    host = (parsed.hostname or "").lower()
    if host in _DUCKDUCKGO_HOSTS:
        if parsed.path.startswith("/y.js"):
            return None
        if parsed.path.startswith("/l/"):
            params = parse_qs(parsed.query)
            if "ad_domain" in params or "ad_provider" in params:
                return None
            uddg_values = params.get("uddg")
            if not uddg_values or not uddg_values[0].strip():
                return None
            candidate = uddg_values[0].strip()
            try:
                parsed = urlsplit(candidate)
            except ValueError:
                return None
        else:
            return None

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None
    return candidate


_IGNORED_HTML_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "iframe",
        "canvas",
        "object",
        "embed",
        "audio",
        "video",
        "map",
    }
)
_VOID_HTML_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
_HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "aside",
        "nav",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "table",
        "tr",
        "figure",
        "figcaption",
    }
)


class _DdgHtmlParser(HTMLParser):
    """Parser for `https://html.duckduckgo.com/html/` results."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[WebSearchResult] = []
        self._in_result_depth = 0
        self._in_ad_depth = 0
        self._in_title_a = False
        self._in_snippet = False
        self._snippet_depth = 0
        self._current_href: str | None = None
        self._current_title: list[str] = []
        self._current_snippet: list[str] = []

    def _flush_current(self) -> None:
        if self._current_href:
            url = unwrap_duckduckgo_url(self._current_href)
            title = _collapse_ws("".join(self._current_title))
            snippet = _collapse_ws("".join(self._current_snippet))
            if url and title:
                self.results.append(
                    WebSearchResult(title=title, url=url, snippet=snippet)
                )
        self._current_href = None
        self._current_title = []
        self._current_snippet = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        is_void = tag in _VOID_HTML_TAGS
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())

        if self._in_ad_depth > 0:
            if not is_void:
                self._in_ad_depth += 1
            return

        if tag == "div" and "result--ad" in classes:
            self._in_ad_depth = 1
            return

        if (
            tag == "div"
            and "result" in classes
            and "result--more" not in classes
            and "result__body" not in classes
        ):
            if self._in_result_depth > 0:
                self._flush_current()
            self._in_result_depth = 1
            return

        if self._in_result_depth > 0 and not is_void:
            self._in_result_depth += 1

        if tag == "a" and "result__a" in classes:
            if self._current_href is not None:
                self._flush_current()
            self._current_href = attr_map.get("href") or ""
            self._current_title = []
            self._current_snippet = []
            self._in_title_a = True
            return

        if "result__snippet" in classes:
            self._in_snippet = True
            self._snippet_depth = 1
        elif self._in_snippet and not is_void:
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _VOID_HTML_TAGS:
            return
        if self._in_ad_depth > 0:
            self._in_ad_depth -= 1
            return

        if tag == "a" and self._in_title_a:
            self._in_title_a = False

        if self._in_snippet:
            self._snippet_depth -= 1
            if self._snippet_depth <= 0:
                self._in_snippet = False
                self._snippet_depth = 0

        if self._in_result_depth > 0:
            self._in_result_depth -= 1
            if self._in_result_depth == 0:
                self._flush_current()

    def handle_data(self, data: str) -> None:
        if self._in_ad_depth > 0:
            return
        if self._in_title_a:
            self._current_title.append(data)
        elif self._in_snippet:
            self._current_snippet.append(data)

    def close(self) -> None:
        super().close()
        self._flush_current()


class _DdgLiteParser(HTMLParser):
    """Parser for `https://lite.duckduckgo.com/lite/` results."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[WebSearchResult] = []
        self._in_sponsored_depth = 0
        self._in_result_link = False
        self._in_snippet_td = False
        self._snippet_depth = 0
        self._pending_href: str | None = None
        self._pending_title: list[str] = []
        self._pending_snippet: list[str] = []

    def _flush_pending(self) -> None:
        if self._pending_href is not None:
            url = unwrap_duckduckgo_url(self._pending_href)
            title = _collapse_ws("".join(self._pending_title))
            snippet = _collapse_ws("".join(self._pending_snippet))
            if url and title:
                self.results.append(
                    WebSearchResult(title=title, url=url, snippet=snippet)
                )
        self._pending_href = None
        self._pending_title = []
        self._pending_snippet = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        is_void = tag in _VOID_HTML_TAGS
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())

        if self._in_sponsored_depth > 0:
            if not is_void:
                self._in_sponsored_depth += 1
            return

        if tag == "tr" and "result-sponsored" in classes:
            self._in_sponsored_depth = 1
            return

        if tag == "a" and "result-link" in classes:
            self._flush_pending()
            self._pending_href = attr_map.get("href") or ""
            self._pending_title = []
            self._pending_snippet = []
            self._in_result_link = True
            return

        if (
            tag == "td"
            and "result-snippet" in classes
            and self._pending_href is not None
        ):
            self._in_snippet_td = True
            self._snippet_depth = 1
        elif self._in_snippet_td and not is_void:
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _VOID_HTML_TAGS:
            return
        if self._in_sponsored_depth > 0:
            self._in_sponsored_depth -= 1
            return

        if tag == "a" and self._in_result_link:
            self._in_result_link = False

        if self._in_snippet_td:
            self._snippet_depth -= 1
            if self._snippet_depth <= 0:
                self._in_snippet_td = False
                self._snippet_depth = 0
                self._flush_pending()

    def handle_data(self, data: str) -> None:
        if self._in_sponsored_depth > 0:
            return
        if self._in_result_link:
            self._pending_title.append(data)
        elif self._in_snippet_td:
            self._pending_snippet.append(data)

    def close(self) -> None:
        super().close()
        self._flush_pending()


def parse_duckduckgo_results(
    html: str,
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> list[WebSearchResult]:
    """Parse DuckDuckGo HTML or Lite search markup into deduplicated structured results."""
    limit = max(1, min(max_results, MAX_SEARCH_RESULTS))
    html_parser = _DdgHtmlParser()
    html_parser.feed(html)
    html_parser.close()
    raw_results = html_parser.results

    if not raw_results:
        lite_parser = _DdgLiteParser()
        lite_parser.feed(html)
        lite_parser.close()
        raw_results = lite_parser.results

    deduped: list[WebSearchResult] = []
    seen_urls: set[str] = set()
    for item in raw_results:
        key = item.url.rstrip("/")
        if key in seen_urls:
            continue
        seen_urls.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


class _ReadableMarkdownParser(HTMLParser):
    """Lightweight stdlib HTML-to-Markdown extractor with no external dependencies."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._in_head = False
        self._in_title = False
        self._pre_depth = 0
        self._code_depth = 0
        self._blockquote_depth = 0
        self._title_parts: list[str] = []
        self._chunks: list[str] = []

    @property
    def title(self) -> str | None:
        cleaned = _collapse_ws("".join(self._title_parts))
        return cleaned or None

    def _append_newline(self, count: int = 1) -> None:
        self._chunks.append("\n" * count)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "head":
            self._in_head = True
            return
        if tag == "title" and not self._skip_stack:
            self._in_title = True
            return
        if tag in _IGNORED_HTML_TAGS:
            if tag not in _VOID_HTML_TAGS:
                self._skip_stack.append(tag)
            return
        if self._skip_stack or self._in_head:
            return

        if tag in _HEADING_LEVELS:
            level = _HEADING_LEVELS[tag]
            self._append_newline(2)
            self._chunks.append("#" * level + " ")
        elif tag == "br":
            self._append_newline(1)
        elif tag == "hr":
            self._chunks.append("\n\n---\n\n")
        elif tag == "li":
            self._append_newline(1)
            self._chunks.append("- ")
        elif tag == "blockquote":
            self._blockquote_depth += 1
            self._append_newline(2)
            self._chunks.append("> ")
        elif tag == "pre":
            self._pre_depth += 1
            self._chunks.append("\n\n```\n")
        elif tag == "code":
            self._code_depth += 1
            if self._pre_depth == 0:
                self._chunks.append("`")
        elif tag in {"td", "th"}:
            self._chunks.append(" | ")
        elif tag in _BLOCK_TAGS:
            self._append_newline(2)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "head":
            self._in_head = False
            return
        if tag == "title":
            self._in_title = False
            return
        if self._skip_stack:
            if tag in self._skip_stack:
                while self._skip_stack:
                    popped = self._skip_stack.pop()
                    if popped == tag:
                        break
            return
        if self._in_head:
            return

        if tag in _HEADING_LEVELS or tag in _BLOCK_TAGS:
            self._append_newline(2)
        elif tag == "li":
            self._append_newline(1)
        elif tag == "blockquote":
            self._blockquote_depth = max(0, self._blockquote_depth - 1)
            self._append_newline(2)
        elif tag == "pre":
            self._pre_depth = max(0, self._pre_depth - 1)
            self._chunks.append("\n```\n\n")
        elif tag == "code":
            self._code_depth = max(0, self._code_depth - 1)
            if self._pre_depth == 0:
                self._chunks.append("`")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._skip_stack or self._in_head:
            return
        if self._pre_depth > 0:
            self._chunks.append(data.replace("\r\n", "\n"))
            return
        normalized = re.sub(r"[ \t\r\f\v]+", " ", data)
        if not normalized.strip():
            if self._chunks and not self._chunks[-1].endswith((" ", "\n")):
                self._chunks.append(" ")
            return
        self._chunks.append(normalized)


def extract_readable_markdown(
    html: str,
    *,
    max_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> tuple[str | None, str, bool]:
    """Extract `(title, readable_markdown, truncated)` from HTML."""
    parser = _ReadableMarkdownParser()
    parser.feed(html)
    parser.close()
    raw_text = "".join(parser._chunks)
    lines = [line.strip() for line in raw_text.replace("\r\n", "\n").splitlines()]
    collapsed_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1 and collapsed_lines:
                collapsed_lines.append("")
        else:
            blank_run = 0
            collapsed_lines.append(line)
    text = "\n".join(collapsed_lines).strip()
    if len(text) > max_chars:
        return parser.title, text[:max_chars].rstrip(), True
    return parser.title, text, False


async def _read_bounded_bytes(
    response: httpx.Response, *, max_bytes: int
) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    total = 0
    truncated = False
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        remaining = max_bytes - total
        if remaining <= 0:
            truncated = True
            break
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            total += remaining
            truncated = True
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks), truncated


def _parse_media_type(content_type_header: str | None) -> str:
    if not content_type_header:
        return "text/plain"
    return content_type_header.split(";", 1)[0].strip().lower() or "text/plain"


def _is_allowed_media_type(media_type: str) -> bool:
    if media_type in _ALLOWED_TEXT_MEDIA_TYPES:
        return True
    return media_type.startswith("text/") or media_type.endswith("+xml")


class WebSearchService:
    """Model-agnostic DuckDuckGo search and HTTP(S) page reader."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        rate_limiter: AsyncRateLimiter | None = None,
        timeout_seconds: float = DEFAULT_WEB_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_search_response_bytes: int = DEFAULT_MAX_SEARCH_RESPONSE_BYTES,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
    ):
        self._http_client = http_client
        self.rate_limiter = rate_limiter or AsyncRateLimiter()
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.max_search_response_bytes = max_search_response_bytes
        self.max_text_chars = max_text_chars
        self.max_redirects = max_redirects

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            self.timeout_seconds,
            connect=min(5.0, self.timeout_seconds),
        )

    def _scoped_http_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None:
            return self._http_client, False
        # Never reuse local authenticated clients for outbound web requests.
        return (
            httpx.AsyncClient(
                follow_redirects=False,
                headers=DEFAULT_WEB_HEADERS,
                timeout=self._timeout(),
            ),
            True,
        )

    async def _fetch_duckduckgo_html(
        self,
        client: httpx.AsyncClient,
        *,
        endpoint: str,
        query: str,
    ) -> tuple[int, str]:
        try:
            async with client.stream(
                "POST",
                endpoint,
                data={"q": query, "kl": "wt-wt"},
                headers=DEFAULT_WEB_HEADERS,
                timeout=self._timeout(),
                follow_redirects=False,
            ) as response:
                raw_bytes, _truncated = await _read_bounded_bytes(
                    response, max_bytes=self.max_search_response_bytes
                )
                encoding = response.encoding or "utf-8"
                return response.status_code, raw_bytes.decode(
                    encoding, errors="replace"
                )
        except httpx.TimeoutException as error:
            raise ServiceError(
                "Web search timed out. Try again in a moment.",
                504,
                "web_search_timeout",
            ) from error
        except httpx.RequestError as error:
            raise ServiceError(
                "Web search couldn't reach DuckDuckGo. Check your internet connection.",
                503,
                "web_search_unavailable",
            ) from error

    async def web_search(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_MAX_RESULTS,
    ) -> WebSearchOutput:
        """Search DuckDuckGo and return parsed results."""
        cleaned_query = _collapse_ws(query)
        if not cleaned_query or len(cleaned_query) > MAX_QUERY_CHARS:
            raise ServiceError(
                "Search query must be between 1 and 300 characters.",
                400,
                "invalid_query",
            )

        clamped_max = max(1, min(int(max_results), MAX_SEARCH_RESULTS))

        await self.rate_limiter.acquire()
        client, owns_client = self._scoped_http_client()
        try:
            status_code, html_body = await self._fetch_duckduckgo_html(
                client, endpoint=DUCKDUCKGO_HTML_URL, query=cleaned_query
            )
            results = (
                parse_duckduckgo_results(html_body, max_results=clamped_max)
                if status_code == 200
                else []
            )
            if not results and status_code in {200, 202, 403, 429}:
                lite_status, lite_body = await self._fetch_duckduckgo_html(
                    client, endpoint=DUCKDUCKGO_LITE_URL, query=cleaned_query
                )
                if lite_status == 200:
                    results = parse_duckduckgo_results(
                        lite_body, max_results=clamped_max
                    )
                    status_code = lite_status
                elif status_code != 200:
                    status_code = lite_status

            if status_code != 200:
                raise ServiceError(
                    (
                        "Web search is temporarily rate-limited. Try again in a moment."
                        if status_code in {202, 429}
                        else "Web search is temporarily unavailable. Try again in a moment."
                    ),
                    503 if status_code in {202, 429} else 502,
                    "web_search_rate_limited"
                    if status_code in {202, 429}
                    else "web_search_error",
                )
        finally:
            if owns_client:
                await client.aclose()

        return WebSearchOutput(
            query=cleaned_query,
            results=results,
        )

    async def web_fetch(
        self,
        url: str,
        *,
        max_chars: int | None = None,
    ) -> WebFetchOutput:
        """Fetch and extract readable plain text/Markdown from an HTTP(S) page."""
        effective_max_chars = max(
            200,
            min(
                self.max_text_chars if max_chars is None else int(max_chars),
                MAX_ALLOWED_TEXT_CHARS,
            ),
        )
        validated_url = validate_http_url(url)

        client, owns_client = self._scoped_http_client()
        current_url = validated_url
        try:
            for hop in range(self.max_redirects + 1):
                try:
                    async with client.stream(
                        "GET",
                        current_url,
                        headers=DEFAULT_WEB_HEADERS,
                        timeout=self._timeout(),
                        follow_redirects=False,
                    ) as response:
                        if response.status_code in _REDIRECT_STATUS_CODES:
                            location = response.headers.get("location")
                            if not location:
                                raise ServiceError(
                                    "The web page returned an incomplete redirect.",
                                    502,
                                    "web_fetch_error",
                                )
                            if hop >= self.max_redirects:
                                raise ServiceError(
                                    "Stopped following too many redirects on that web page.",
                                    502,
                                    "too_many_redirects",
                                )
                            next_url = urljoin(current_url, location.strip())
                            current_url = validate_http_url(next_url)
                            continue

                        if not response.is_success:
                            raise ServiceError(
                                f"That web page returned HTTP {response.status_code}.",
                                502,
                                "web_fetch_error",
                            )

                        media_type = _parse_media_type(
                            response.headers.get("content-type")
                        )
                        if not _is_allowed_media_type(media_type):
                            raise ServiceError(
                                f"That page uses an unsupported format ({media_type}) and can't be read as text.",
                                415,
                                "unsupported_content_type",
                            )

                        raw_bytes, bytes_truncated = await _read_bounded_bytes(
                            response, max_bytes=self.max_response_bytes
                        )
                        encoding = response.encoding or "utf-8"
                        decoded = raw_bytes.decode(encoding, errors="replace")
                        if media_type in {"text/html", "application/xhtml+xml"}:
                            title, content, text_truncated = extract_readable_markdown(
                                decoded, max_chars=effective_max_chars
                            )
                        else:
                            title = None
                            normalized = decoded.replace("\r\n", "\n").strip()
                            text_truncated = len(normalized) > effective_max_chars
                            content = (
                                normalized[:effective_max_chars].rstrip()
                                if text_truncated
                                else normalized
                            )
                        truncated = bytes_truncated or text_truncated
                        return WebFetchOutput(
                            url=validated_url,
                            final_url=current_url,
                            title=title,
                            content_type=media_type,
                            content=content,
                            truncated=truncated,
                        )
                except httpx.TimeoutException as error:
                    raise ServiceError(
                        "Opening that web page timed out.",
                        504,
                        "web_fetch_timeout",
                    ) from error
                except httpx.RequestError as error:
                    raise ServiceError(
                        "Couldn't reach that web page. Check the address or try again later.",
                        503,
                        "web_fetch_unavailable",
                    ) from error
        finally:
            if owns_client:
                await client.aclose()

        raise ServiceError("Web page fetch did not complete.", 502, "web_fetch_error")

    async def search_as_tool_result(
        self,
        args: WebSearchArguments,
    ) -> dict[str, Any]:
        """Execute a search and return a compact JSON-serializable tool payload."""
        output = await self.web_search(
            args.query,
            max_results=args.max_results,
        )
        return {
            "query": output.query,
            "results": [item.model_dump() for item in output.results],
        }

    async def fetch_as_tool_result(
        self,
        args: WebFetchArguments,
    ) -> dict[str, Any]:
        """Fetch a web page and return a compact JSON-serializable tool payload."""
        output = await self.web_fetch(
            args.url,
            max_chars=args.max_chars,
        )
        return {
            "url": output.url,
            "final_url": output.final_url,
            "title": output.title,
            "content_type": output.content_type,
            "content": output.content,
            "truncated": output.truncated,
        }


WebResearchClient = WebSearchService


async def web_search(
    query: str,
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    http_client: httpx.AsyncClient | None = None,
    rate_limiter: AsyncRateLimiter | None = None,
) -> WebSearchOutput:
    """One-shot zero-config DuckDuckGo search."""
    service = WebSearchService(
        http_client=http_client,
        rate_limiter=rate_limiter or AsyncRateLimiter(0.0),
    )
    return await service.web_search(
        query,
        max_results=max_results,
    )


async def web_fetch(
    url: str,
    *,
    http_client: httpx.AsyncClient | None = None,
    max_chars: int = DEFAULT_MAX_TEXT_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
) -> WebFetchOutput:
    """One-shot HTTP(S) web page fetch."""
    service = WebSearchService(
        http_client=http_client,
        max_response_bytes=max_response_bytes,
        max_text_chars=max_chars,
        max_redirects=max_redirects,
    )
    return await service.web_fetch(
        url,
        max_chars=max_chars,
    )


class WebSearchArguments(Arguments):
    query: str = Field(
        min_length=1,
        max_length=MAX_QUERY_CHARS,
        pattern=r"\S",
        description="Search query to run on DuckDuckGo.",
    )
    max_results: int = Field(
        default=DEFAULT_MAX_RESULTS,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        strict=True,
        description="Maximum number of search results to return (1 to 10).",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        cleaned = _collapse_ws(value)
        if not cleaned:
            raise ValueError("Search query cannot be blank")
        return cleaned


class WebFetchArguments(Arguments):
    url: str = Field(
        min_length=1,
        max_length=MAX_URL_CHARS,
        pattern=r"\S",
        description="HTTP or HTTPS web page URL to read.",
    )
    max_chars: int = Field(
        default=DEFAULT_MAX_TEXT_CHARS,
        ge=500,
        le=MAX_ALLOWED_TEXT_CHARS,
        strict=True,
        description="Maximum readable characters to extract from the page.",
    )

    @field_validator("url")
    @classmethod
    def strip_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("URL cannot be blank")
        return cleaned


class WebConversation(Protocol):
    async def web_search(self, args: WebSearchArguments) -> dict: ...

    async def web_fetch(self, args: WebFetchArguments) -> dict: ...


def _build_web_search_tool() -> StructuredTool:
    async def _run(config: RunnableConfig, **arguments: Any) -> dict:
        args = WebSearchArguments(**arguments)
        conversation: WebConversation = config["configurable"]["conversation"]
        return await conversation.web_search(args)

    return StructuredTool.from_function(
        coroutine=_run,
        name="web_search",
        description="Search the web with DuckDuckGo for up-to-date information, documentation, or web pages.",
        args_schema=WebSearchArguments,
        metadata={"read_only": True},
    )


def _build_web_fetch_tool() -> StructuredTool:
    async def _run(config: RunnableConfig, **arguments: Any) -> dict:
        args = WebFetchArguments(**arguments)
        conversation: WebConversation = config["configurable"]["conversation"]
        return await conversation.web_fetch(args)

    return StructuredTool.from_function(
        coroutine=_run,
        name="web_fetch",
        description="Read an http or https web page as clean readable Markdown.",
        args_schema=WebFetchArguments,
        metadata={"read_only": True},
    )


WEB_TOOL_NAMES = frozenset({"web_search", "web_fetch"})


async def execute_daytime_web_search(
    service: WebSearchService,
    args: WebSearchArguments,
) -> dict[str, Any]:
    """Execute web_search and return a plain-language tool dict."""
    try:
        result = await service.search_as_tool_result(args)
    except ServiceError as error:
        return {
            "tool": "web_search",
            "error": str(error),
            "code": error.code,
        }
    return {"tool": "web_search", **result}


async def execute_daytime_web_fetch(
    service: WebSearchService,
    args: WebFetchArguments,
) -> dict[str, Any]:
    """Execute web_fetch and return a plain-language tool dict."""
    try:
        result = await service.fetch_as_tool_result(args)
    except ServiceError as error:
        return {
            "tool": "web_fetch",
            "error": str(error),
            "code": error.code,
        }
    return {"tool": "web_fetch", **result}


web_search_tool: StructuredTool = _build_web_search_tool()
web_fetch_tool: StructuredTool = _build_web_fetch_tool()
TOOLS: list[StructuredTool] = [web_search_tool, web_fetch_tool]

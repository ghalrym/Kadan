"""Model-free unit tests for DuckDuckGo web search and HTTP(S) page fetching."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from pydantic import ValidationError

from kadan.api.config import ServiceError
from kadan.runner.tools import (
    ALL_TOOLS,
    CONVERSATION_TOOLS,
    WEB_TOOLS,
    WEB_TOOLS_BY_NAME,
)
from kadan.runner.tools.web import (
    DUCKDUCKGO_HTML_URL,
    DUCKDUCKGO_LITE_URL,
    AsyncRateLimiter,
    WebFetchArguments,
    WebResearchClient,
    WebSearchArguments,
    WebSearchService,
    extract_readable_markdown,
    parse_duckduckgo_results,
    unwrap_duckduckgo_url,
    validate_http_url,
    web_fetch,
    web_search,
)

# ── 1. DuckDuckGo HTML & Lite parsing ────────────────────────────────────────


def test_unwrap_duckduckgo_url_variants_and_rejections():
    assert (
        unwrap_duckduckgo_url(
            "//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Flibrary%2Fasyncio.html%3Fq%3Da%2520b&rut=abc"
        )
        == "https://docs.python.org/3/library/asyncio.html?q=a%20b"
    )
    assert (
        unwrap_duckduckgo_url("/l/?uddg=https%3A%2F%2Fexample.com%2Fguide&rut=xyz")
        == "https://example.com/guide"
    )
    assert (
        unwrap_duckduckgo_url("https://example.org/direct")
        == "https://example.org/direct"
    )
    # Ads and non-HTTP(S) schemes must be rejected.
    assert (
        unwrap_duckduckgo_url("https://duckduckgo.com/y.js?ad_domain=spam.com") is None
    )
    assert (
        unwrap_duckduckgo_url(
            "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fspam.com&ad_provider=bing"
        )
        is None
    )
    assert unwrap_duckduckgo_url("/l/?uddg=javascript%3Aalert(1)") is None
    assert unwrap_duckduckgo_url("/l/?uddg=file%3A%2F%2F%2Fetc%2Fpasswd") is None


def test_parse_duckduckgo_html_unwraps_uddg_skips_ads_and_deduplicates():
    sample_html = """
    <html><body>
      <div class="result results_links results_links_deep result--ad">
        <a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=ad.example">Sponsored Ad</a>
        <a class="result__snippet">Buy stuff now</a>
      </div>
      <div class="result results_links results_links_deep web-result">
        <h2 class="result__title">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Flibrary%2Fasyncio.html&amp;rut=123">
            <b>asyncio</b> &mdash; Asynchronous I/O
          </a>
        </h2>
        <a class="result__snippet">Write concurrent code using <br><b>async/await</b> syntax.</a>
      </div>
      <div class="result results_links results_links_deep web-result">
        <a class="result__a" href="/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Flibrary%2Fasyncio.html&amp;rut=456">
          Duplicate Asyncio Link
        </a>
        <div class="result__snippet">Should be deduplicated.</div>
      </div>
      <div class="result results_links results_links_deep web-result">
        <a class="result__a" href="https://peps.python.org/pep-0492/">PEP 492 &amp; Coroutines</a>
        <div class="result__snippet">Coroutines with async and await syntax.</div>
      </div>
    </body></html>
    """
    results = parse_duckduckgo_results(sample_html, max_results=5)
    assert len(results) == 2
    assert results[0].title == "asyncio — Asynchronous I/O"
    assert results[0].url == "https://docs.python.org/3/library/asyncio.html"
    assert results[0].snippet == "Write concurrent code using async/await syntax."
    assert results[1].title == "PEP 492 & Coroutines"
    assert results[1].url == "https://peps.python.org/pep-0492/"
    assert results[1].snippet == "Coroutines with async and await syntax."

    capped = parse_duckduckgo_results(sample_html, max_results=1)
    assert len(capped) == 1


def test_parse_duckduckgo_lite_markup():
    lite_html = """
    <html><body><table>
      <tr class="result-sponsored">
        <td><a class="result-link" href="https://duckduckgo.com/y.js?x=1">Ad Result</a></td>
      </tr>
      <tr>
        <td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2F" class="result-link">Rust Programming Language</a></td>
      </tr>
      <tr>
        <td class="result-snippet">A language empowering everyone to build reliable software.</td>
      </tr>
    </table></body></html>
    """
    results = parse_duckduckgo_results(lite_html, max_results=5)
    assert len(results) == 1
    assert results[0].title == "Rust Programming Language"
    assert results[0].url == "https://rust-lang.org/"
    assert "reliable software" in results[0].snippet


def test_extract_readable_markdown_strips_scripts_and_truncates():
    html = """
    <html>
      <head>
        <title>Asyncio &amp; Friends</title>
        <style>body { color: red; }</style>
        <script>console.log("secret script");</script>
      </head>
      <body>
        <h1>Main Heading</h1>
        <p>First paragraph with <code>await</code> keyword.</p>
        <ul><li>Item one</li><li>Item two</li></ul>
        <svg><text>hidden vector</text></svg>
        <noscript>Enable JavaScript</noscript>
      </body>
    </html>
    """
    title, md, truncated = extract_readable_markdown(html, max_chars=500)
    assert title == "Asyncio & Friends"
    assert truncated is False
    assert "# Main Heading" in md
    assert "`await`" in md
    assert "- Item one" in md
    assert "secret script" not in md
    assert "color: red" not in md
    assert "hidden vector" not in md
    assert "Enable JavaScript" not in md

    _, short_md, short_truncated = extract_readable_markdown(html, max_chars=25)
    assert short_truncated is True
    assert len(short_md) <= 25


# ── 2. URL validation (http/https only, zero host/IP blocking) ───────────────


def test_validate_http_url_allows_public_and_internal_http_urls_and_rejects_bad_schemes():
    assert (
        validate_http_url("https://docs.python.org/3/") == "https://docs.python.org/3/"
    )
    assert (
        validate_http_url("http://127.0.0.1:8080/status")
        == "http://127.0.0.1:8080/status"
    )
    assert validate_http_url("http://192.168.1.10/wiki") == "http://192.168.1.10/wiki"
    assert (
        validate_http_url("http://100.64.0.12:3000/docs")
        == "http://100.64.0.12:3000/docs"
    )
    assert (
        validate_http_url("http://wiki.internal/handbook")
        == "http://wiki.internal/handbook"
    )

    for bad in (
        "",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://example.com/file",
        "https://",
        "https://example.com/bad url with spaces",
    ):
        with pytest.raises(ServiceError) as exc:
            validate_http_url(bad)
        assert exc.value.code == "invalid_url"


# ── 3. Rate limiting, DuckDuckGo search & Lite fallback ──────────────────────


def test_async_rate_limiter_enforces_minimum_interval():
    async def scenario():
        now = 100.0
        sleeps: list[float] = []

        def fake_clock() -> float:
            return now

        async def fake_sleep(seconds: float) -> None:
            nonlocal now
            sleeps.append(seconds)
            now += seconds

        limiter = AsyncRateLimiter(1.5, clock=fake_clock, sleep=fake_sleep)
        await limiter.acquire()
        await limiter.acquire()
        assert sleeps == [1.5]

    asyncio.run(scenario())


def test_web_search_allows_any_query_and_falls_back_to_duckduckgo_lite():
    async def scenario():
        seen_endpoints: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_endpoints.append(str(request.url))
            if str(request.url) == DUCKDUCKGO_HTML_URL:
                return httpx.Response(202, text="<html>Rate limited</html>")
            if str(request.url) == DUCKDUCKGO_LITE_URL:
                return httpx.Response(
                    200,
                    text=(
                        '<table><tr><td><a class="result-link" href="https://example.com/acme">'
                        "Acme Corp Support</a></td></tr>"
                        '<tr><td class="result-snippet">Contact jane@acme.com for enterprise docs.</td></tr></table>'
                    ),
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            output = await web_search(
                "Acme Corp jane@acme.com enterprise docs",
                http_client=client,
                max_results=5,
            )
            assert seen_endpoints == [DUCKDUCKGO_HTML_URL, DUCKDUCKGO_LITE_URL]
            assert output.query == "Acme Corp jane@acme.com enterprise docs"
            assert len(output.results) == 1
            assert output.results[0].url == "https://example.com/acme"

    asyncio.run(scenario())


# ── 4. web_fetch redirects, size caps, and media types ───────────────────────


def test_web_fetch_follows_redirects_enforces_limits_and_allows_internal_hosts():
    async def scenario():
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url == "http://wiki.internal/start":
                return httpx.Response(302, headers={"location": "/docs/page"})
            if url == "http://wiki.internal/docs/page":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/html; charset=utf-8"},
                    text="<html><head><title>Internal Wiki</title></head><body><h1>Runbook</h1><p>Hello team.</p></body></html>",
                )
            if url == "https://example.com/loop":
                return httpx.Response(
                    302, headers={"location": "https://example.com/loop"}
                )
            if url == "https://example.com/binary":
                return httpx.Response(
                    200,
                    headers={"content-type": "application/octet-stream"},
                    content=b"\x00\x01\x02",
                )
            if url == "https://example.com/huge":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/plain"},
                    text="A" * 5000,
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            page = await web_fetch("http://wiki.internal/start", http_client=client)
            assert page.url == "http://wiki.internal/start"
            assert page.final_url == "http://wiki.internal/docs/page"
            assert page.title == "Internal Wiki"
            assert "# Runbook" in page.content
            assert page.truncated is False

            with pytest.raises(ServiceError) as loop_err:
                await web_fetch(
                    "https://example.com/loop", http_client=client, max_redirects=2
                )
            assert loop_err.value.code == "too_many_redirects"

            with pytest.raises(ServiceError) as bin_err:
                await web_fetch("https://example.com/binary", http_client=client)
            assert bin_err.value.code == "unsupported_content_type"

            bounded = await web_fetch(
                "https://example.com/huge",
                http_client=client,
                max_response_bytes=512,
                max_chars=250,
            )
            assert bounded.truncated is True
            assert len(bounded.content) == 250

    asyncio.run(scenario())


# ── 5. Tool schemas and registry wiring ──────────────────────────────────────


def test_web_tools_registered_and_validate_arguments():
    assert WebResearchClient is WebSearchService
    assert {t.name for t in WEB_TOOLS} == {"web_search", "web_fetch"}
    assert set(WEB_TOOLS_BY_NAME) == {"web_search", "web_fetch"}
    assert {"web_search", "web_fetch"} <= {t.name for t in CONVERSATION_TOOLS}
    assert {"web_search", "web_fetch"} <= {t.name for t in ALL_TOOLS}

    args = WebSearchArguments(query="  python   asyncio  ", max_results=3)
    assert args.query == "python asyncio"
    assert args.max_results == 3

    fetch_args = WebFetchArguments(url="  https://example.com  ", max_chars=2000)
    assert fetch_args.url == "https://example.com"

    with pytest.raises(ValidationError):
        WebSearchArguments(query="   ")
    with pytest.raises(ValidationError):
        WebFetchArguments(url="   ")

"""Zero-config DuckDuckGo web search and safe public page reader.

All outbound web operations enforce three invariants before touching the network:
1. Standard (`base`) Inkling 2 Mini weights are available locally; web-enabled
   inference and pre-flight checks never execute on or silently fall back to
   `abliterated` weights.
2. Every outbound query and URL passes deterministic privacy pre-checks and a
   fail-closed Hikari `Noul` Decision privacy gate (`POST /v1/decisions` on
   `weight_variant="base"`), recording a sanitized audit event without ever
   logging raw secret values.
3. Page fetches enforce strict SSRF protection across URL parsing, IPv4/IPv6
   address classification, DNS resolution, and every HTTP redirect hop, with
   bounded response sizes and extracted text limits.
"""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import logging
import re
import socket
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any, Literal, Protocol
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError, field_validator

from ...api.config import ServiceError
from ...api.pydantic_models.inference import Checkpoint, HikariModels
from ...api.services import LocalServices
from ..agent_inference import (
    AgentInference,
    TaskClass,
    WeightVariant,
    resolve_task_weight_variant,
)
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
DEFAULT_PUBLIC_THRESHOLD = 0.70
DEFAULT_PRIVATE_THRESHOLD = 0.30

WEB_WEIGHT_VARIANT: WeightVariant = "base"
WEB_TASK_CLASS: TaskClass = "harness"

BASE_INKLING_MODELS = frozenset({"inkling-2-mini-iq4-nl", "inkling-2-mini-q8-0"})
ABLITERATED_INKLING_MODELS = frozenset(
    {"inkling-2-mini-abliterated-iq4-nl", "inkling-2-mini-abliterated-q8-0"}
)

BASE_MODEL_NOT_DOWNLOADED_MESSAGE = (
    "Standard model isn't downloaded yet, so web reading is unavailable. "
    "Download the standard model in AI models to enable web search."
)
BASE_MODEL_UNAVAILABLE_MESSAGE = (
    "Standard model isn't running right now, so web reading is unavailable. "
    "Check AI models in Kadan Server."
)

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "instance-data",
    }
)
_BLOCKED_HOSTNAME_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".lan",
    ".home.arpa",
)
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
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

# Deterministic privacy patterns (never echo matched values into errors or logs).
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)
_WINDOWS_PATH_RE = re.compile(
    r"(?:^|[\s\"'(])(?:[A-Za-z]:\\|\\\\[A-Za-z0-9_.-]+\\|%(?:USERPROFILE|APPDATA|LOCALAPPDATA|HOMEPATH)%)",
    re.IGNORECASE,
)
_UNIX_LOCAL_PATH_RE = re.compile(
    r"(?:^|[\s\"'(])(?:~/|/(?:Users|home|root|etc|var|tmp|opt|mnt|proc|private/var)/|file://)",
    re.IGNORECASE,
)
_URL_LOCAL_PATH_RE = re.compile(
    r"(?:file://|[A-Za-z](?::|%3A)(?:\\|%5C)|/(?:Users|home)/[^/\s?&]+/[^/\s?&]+)",
    re.IGNORECASE,
)
_SECRET_TOKEN_RE = re.compile(
    r"(?:"
    r"sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|glpat-[A-Za-z0-9_-]{16,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{30,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|Bearer\s+[A-Za-z0-9._~+/=-]{16,}"
    r")",
)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"\b(?:api[_-]?key|apikey|secret|client[_-]?secret|password|passwd|"
    r"access[_-]?token|auth[_-]?token|private[_-]?key|session[_-]?token)\s*[:=]\s*\S{4,}",
    re.IGNORECASE,
)
_SENSITIVE_QUERY_PARAM_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "auth_token",
        "token",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "private_key",
        "session_id",
        "session_token",
        "jwt",
        "auth",
    }
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}|\(\d{3}\)[\s.-]?\d{3}[\s.-]\d{4})(?!\d)"
)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

HostResolver = Callable[[str, int], Awaitable[Sequence[str]]]
QuerySanitizer = Callable[[str, str], Awaitable[str | None]]
AuditSink = Callable[["WebAuditEvent"], Any]


class BaseWeightCheckResult(BaseModel):
    available: bool
    model_id: str | None = None
    active_model_id: str | None = None
    weight_variant: Literal["base"] = "base"
    task_class: Literal["harness"] = "harness"
    hot_swap_required: bool = False
    only_abliterated_downloaded: bool = False
    reason: str | None = None


class PrivacyCheckResult(BaseModel):
    allowed: bool
    reason: str
    category: Literal["ok", "privacy_precheck", "privacy_decision", "privacy_error"]
    decision_scores: dict[str, float] | None = None
    matched_rule: str | None = None


class WebAuditEvent(BaseModel):
    action: Literal["web_search", "web_fetch"]
    outcome: Literal["allowed", "blocked", "sanitized_and_allowed", "error"]
    category: str
    reason: str
    target_summary: str
    weight_variant: Literal["base"] | None = None
    model_id: str | None = None
    hot_swap_required: bool = False
    decision_scores: dict[str, float] | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""


class WebSearchOutput(BaseModel):
    query: str
    results: list[WebSearchResult]
    model_id: str
    weight_variant: Literal["base"] = "base"
    hot_swap_used: bool = False
    sanitized: bool = False
    audit: WebAuditEvent


class WebFetchOutput(BaseModel):
    url: str
    final_url: str
    title: str | None = None
    content_type: str
    content: str
    truncated: bool = False
    model_id: str
    weight_variant: Literal["base"] = "base"
    hot_swap_used: bool = False
    audit: WebAuditEvent


class WebAccessBlockedError(ServiceError):
    """Raised when an outbound web search or fetch is blocked by policy or availability."""

    def __init__(
        self,
        message: str,
        *,
        status: int = 403,
        code: str = "web_access_blocked",
        category: str = "blocked",
        audit_event: WebAuditEvent | None = None,
    ):
        super().__init__(message, status=status, code=code)
        self.category = category
        self.audit_event = audit_event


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


def is_base_inkling_model(model_id: str | None) -> bool:
    return model_id in BASE_INKLING_MODELS


def is_abliterated_inkling_model(model_id: str | None) -> bool:
    return model_id in ABLITERATED_INKLING_MODELS


def resolve_base_model_id(selected_model_id: str | None) -> str:
    """Return the standard `base` Inkling 2 Mini checkpoint matching precision family."""
    if selected_model_id and selected_model_id.endswith("-q8-0"):
        return "inkling-2-mini-q8-0"
    return "inkling-2-mini-iq4-nl"


def _select_active_llm_checkpoint(catalog: HikariModels) -> Checkpoint | None:
    if catalog.selected_model_id:
        selected = next(
            (item for item in catalog.models if item.id == catalog.selected_model_id),
            None,
        )
        if selected is not None:
            return selected
    return next(
        (
            item
            for item in catalog.models
            if item.kind == "llm" or item.id.startswith("inkling-2-mini-")
        ),
        None,
    )


def check_base_weights_catalog(
    catalog: HikariModels | dict[str, Any],
) -> BaseWeightCheckResult:
    """Check whether the matching standard (`base`) Inkling 2 Mini checkpoint is ready."""
    parsed = (
        catalog
        if isinstance(catalog, HikariModels)
        else HikariModels.model_validate(catalog)
    )
    active = _select_active_llm_checkpoint(parsed)
    active_id = active.id if active is not None else parsed.selected_model_id
    target_base_id = resolve_base_model_id(active_id)
    base_checkpoint = next(
        (item for item in parsed.models if item.id == target_base_id),
        None,
    )
    any_abliterated_complete = any(
        is_abliterated_inkling_model(item.id)
        and item.status == "complete"
        and item.inference_available
        for item in parsed.models
    )

    if (
        base_checkpoint is not None
        and base_checkpoint.status == "complete"
        and base_checkpoint.inference_available
    ):
        return BaseWeightCheckResult(
            available=True,
            model_id=base_checkpoint.id,
            active_model_id=active_id,
            weight_variant="base",
            task_class="harness",
            hot_swap_required=is_abliterated_inkling_model(active_id),
            only_abliterated_downloaded=False,
            reason=None,
        )

    if any_abliterated_complete:
        return BaseWeightCheckResult(
            available=False,
            model_id=target_base_id,
            active_model_id=active_id,
            weight_variant="base",
            task_class="harness",
            hot_swap_required=False,
            only_abliterated_downloaded=True,
            reason=BASE_MODEL_NOT_DOWNLOADED_MESSAGE,
        )

    if base_checkpoint is not None and base_checkpoint.status != "complete":
        return BaseWeightCheckResult(
            available=False,
            model_id=target_base_id,
            active_model_id=active_id,
            weight_variant="base",
            task_class="harness",
            hot_swap_required=False,
            only_abliterated_downloaded=False,
            reason=BASE_MODEL_NOT_DOWNLOADED_MESSAGE,
        )

    return BaseWeightCheckResult(
        available=False,
        model_id=target_base_id,
        active_model_id=active_id,
        weight_variant="base",
        task_class="harness",
        hot_swap_required=False,
        only_abliterated_downloaded=False,
        reason=BASE_MODEL_UNAVAILABLE_MESSAGE,
    )


async def _fetch_hikari_models(
    *,
    inference: AgentInference | None = None,
    services: LocalServices | None = None,
) -> HikariModels:
    if services is not None:
        raw = await services.json_request("Hikari", "GET", "/v1/models")
        return HikariModels.model_validate(raw)
    if inference is None:
        raise WebAccessBlockedError(
            BASE_MODEL_UNAVAILABLE_MESSAGE,
            status=503,
            code="base_weights_unavailable",
            category="base_weights_unavailable",
        )
    try:
        response = await inference.client.get(
            inference.hikari_url + "/v1/models",
            timeout=httpx.Timeout(10.0, connect=3.0),
        )
    except httpx.RequestError as error:
        raise WebAccessBlockedError(
            BASE_MODEL_UNAVAILABLE_MESSAGE,
            status=503,
            code="base_weights_unavailable",
            category="base_weights_unavailable",
        ) from error
    if not response.is_success:
        raise WebAccessBlockedError(
            BASE_MODEL_UNAVAILABLE_MESSAGE,
            status=503,
            code="base_weights_unavailable",
            category="base_weights_unavailable",
        )
    try:
        return HikariModels.model_validate(response.json())
    except (ValueError, ValidationError) as error:
        raise WebAccessBlockedError(
            BASE_MODEL_UNAVAILABLE_MESSAGE,
            status=502,
            code="base_weights_unavailable",
            category="base_weights_unavailable",
        ) from error


async def ensure_base_weights_for_web(
    *,
    inference: AgentInference | None = None,
    services: LocalServices | None = None,
    catalog: HikariModels | dict[str, Any] | None = None,
    weight_variant: WeightVariant | None = None,
    task_class: TaskClass | None = None,
) -> BaseWeightCheckResult:
    """Enforce that standard (`base`) weights are available and never fall back to abliterated."""
    if weight_variant is not None or task_class is not None:
        try:
            resolved = resolve_task_weight_variant(
                task_class=task_class, weight_variant=weight_variant
            )
        except ValueError as error:
            raise WebAccessBlockedError(
                "Web reading can only use the standard model.",
                status=400,
                code="base_weights_required",
                category="base_weights_unavailable",
            ) from error
        if resolved != "base":
            raise WebAccessBlockedError(
                "Web reading can only use the standard model.",
                status=403,
                code="base_weights_required",
                category="base_weights_unavailable",
            )

    try:
        resolved_catalog = (
            catalog
            if catalog is not None
            else await _fetch_hikari_models(inference=inference, services=services)
        )
        result = check_base_weights_catalog(resolved_catalog)
    except WebAccessBlockedError:
        raise
    except (ServiceError, ValidationError) as error:
        raise WebAccessBlockedError(
            BASE_MODEL_UNAVAILABLE_MESSAGE,
            status=503,
            code="base_weights_unavailable",
            category="base_weights_unavailable",
        ) from error

    if not result.available:
        raise WebAccessBlockedError(
            result.reason or BASE_MODEL_NOT_DOWNLOADED_MESSAGE,
            status=503,
            code="base_weights_unavailable",
            category="base_weights_unavailable",
        )
    return result


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = int(ch)
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _contains_credit_card_number(text: str) -> bool:
    for match in _CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _passes_luhn(digits):
            return True
    return False


def _matches_private_term(text: str, private_terms: Sequence[str]) -> bool:
    lowered = text.lower()
    for raw_term in private_terms:
        term = raw_term.strip()
        if len(term) < 3:
            continue
        term_lower = term.lower()
        if re.search(rf"(?<!\w){re.escape(term_lower)}(?!\w)", lowered):
            return True
        if (
            "@" in term_lower or "/" in term_lower or "\\" in term_lower
        ) and term_lower in lowered:
            return True
    return False


def deterministic_privacy_check(
    text: str,
    *,
    kind: Literal["query", "url"],
    private_terms: Sequence[str] = (),
) -> PrivacyCheckResult:
    """Fast deterministic pre-check for obvious private data, local paths, or secrets."""
    cleaned = text.strip()
    if not cleaned:
        return PrivacyCheckResult(
            allowed=False,
            reason="Web request cannot be empty.",
            category="privacy_precheck",
            matched_rule="empty_input",
        )

    if _SECRET_TOKEN_RE.search(cleaned) or _SECRET_ASSIGNMENT_RE.search(cleaned):
        return PrivacyCheckResult(
            allowed=False,
            reason="Blocked because the request appears to contain a token, password, or secret.",
            category="privacy_precheck",
            matched_rule="secret_token",
        )

    if _EMAIL_RE.search(cleaned):
        return PrivacyCheckResult(
            allowed=False,
            reason="Blocked because the request appears to contain an email address.",
            category="privacy_precheck",
            matched_rule="email",
        )

    if kind == "url":
        parsed = urlsplit(cleaned)
        if parsed.username is not None or parsed.password is not None:
            return PrivacyCheckResult(
                allowed=False,
                reason="Blocked because the URL contains embedded credentials.",
                category="privacy_precheck",
                matched_rule="url_credentials",
            )
        query_params = parse_qs(parsed.query, keep_blank_values=True)
        for param_key, param_values in query_params.items():
            if param_key.strip().lower() in _SENSITIVE_QUERY_PARAM_KEYS and any(
                val.strip() for val in param_values
            ):
                return PrivacyCheckResult(
                    allowed=False,
                    reason="Blocked because the URL query contains a sensitive credential or token parameter.",
                    category="privacy_precheck",
                    matched_rule="secret_query_param",
                )
        if _URL_LOCAL_PATH_RE.search(cleaned):
            return PrivacyCheckResult(
                allowed=False,
                reason="Blocked because the URL appears to contain a local file path.",
                category="privacy_precheck",
                matched_rule="local_path",
            )
    else:
        if _WINDOWS_PATH_RE.search(cleaned) or _UNIX_LOCAL_PATH_RE.search(cleaned):
            return PrivacyCheckResult(
                allowed=False,
                reason="Blocked because the query appears to contain a local file path.",
                category="privacy_precheck",
                matched_rule="local_path",
            )

    if (
        _SSN_RE.search(cleaned)
        or _PHONE_RE.search(cleaned)
        or _contains_credit_card_number(cleaned)
    ):
        return PrivacyCheckResult(
            allowed=False,
            reason="Blocked because the request appears to contain a personal identifier or number.",
            category="privacy_precheck",
            matched_rule="sensitive_identifier",
        )

    if private_terms and _matches_private_term(cleaned, private_terms):
        return PrivacyCheckResult(
            allowed=False,
            reason="Blocked because the request references private user context.",
            category="privacy_precheck",
            matched_rule="private_context",
        )

    return PrivacyCheckResult(
        allowed=True,
        reason="Passed deterministic privacy pre-checks.",
        category="ok",
    )


def build_privacy_decision_questions() -> list[dict[str, Any]]:
    """Build Hikari Noul Decision questions for outbound web privacy gating."""
    return [
        {
            "key": "is_public_topic_only",
            "type": "Noul",
            "instructions": (
                "Does this outbound web request contain ONLY general public topics, "
                "public concepts, or public web addresses with ZERO private personal data?"
            ),
            "trueWhen": (
                "The query or URL asks only about general public knowledge, public "
                "technology, public documentation, or public topics, with no personal "
                "names, emails, street addresses, phone numbers, private project or "
                "company names, local file paths, credentials, or secrets."
            ),
            "falseWhen": (
                "The query or URL includes or hints at a user's full name or private "
                "identity, email, home or work address, phone number, private project "
                "or repository name, internal hostname, local file path, account ID, "
                "secret, or other private personal information."
            ),
        },
        {
            "key": "contains_private_data",
            "type": "Noul",
            "instructions": (
                "Does this outbound web request contain any private personal data, "
                "private project details, local file paths, or secrets?"
            ),
            "trueWhen": (
                "It contains a person's private name, email, physical address, private "
                "project or repo name, private conversation detail, local file path, "
                "credential, API key, or secret."
            ),
            "falseWhen": (
                "It contains only general public topics, public concepts, or clean "
                "public web URLs with no private information."
            ),
        },
    ]


def _build_privacy_decision_state(
    *,
    target: str,
    kind: Literal["query", "url"],
    private_context_hint: str | None = None,
) -> str:
    label = "Outbound web search query" if kind == "query" else "Outbound web page URL"
    parts = [f"{label}: {target.strip()}"]
    if private_context_hint and private_context_hint.strip():
        parts.append(
            "Known private user context that must NEVER appear in outbound web requests:\n"
            + private_context_hint.strip()[:2000]
        )
    return "\n\n".join(parts)


async def check_web_privacy_gate(
    *,
    inference: AgentInference,
    target: str,
    kind: Literal["query", "url"],
    private_terms: Sequence[str] = (),
    private_context_hint: str | None = None,
    public_threshold: float = DEFAULT_PUBLIC_THRESHOLD,
    private_threshold: float = DEFAULT_PRIVATE_THRESHOLD,
) -> PrivacyCheckResult:
    """Run deterministic pre-checks followed by a fail-closed Hikari Noul Decision check on `base`."""
    precheck = deterministic_privacy_check(
        target, kind=kind, private_terms=private_terms
    )
    if not precheck.allowed:
        return precheck

    state = _build_privacy_decision_state(
        target=target, kind=kind, private_context_hint=private_context_hint
    )
    try:
        scores = await inference.evaluate_decisions(
            state,
            build_privacy_decision_questions(),
            weight_variant=WEB_WEIGHT_VARIANT,
            task_class=WEB_TASK_CLASS,
            web_search_mode=True,
            adapter_slot="off",
        )
    except (
        ServiceError,
        httpx.HTTPError,
        OSError,
        TimeoutError,
        ValueError,
        TypeError,
    ):
        return PrivacyCheckResult(
            allowed=False,
            reason="Web reading paused because the privacy check couldn't run right now.",
            category="privacy_error",
            matched_rule="decision_unavailable",
        )

    public_score = scores.get("is_public_topic_only")
    private_score = scores.get("contains_private_data")
    rounded_scores = {
        key: round(float(val), 4)
        for key, val in scores.items()
        if isinstance(val, (int, float))
    }

    if public_score is None:
        return PrivacyCheckResult(
            allowed=False,
            reason="Blocked because the privacy check returned an incomplete decision.",
            category="privacy_error",
            decision_scores=rounded_scores or None,
            matched_rule="decision_incomplete",
        )

    if public_score < public_threshold or (
        private_score is not None and private_score >= private_threshold
    ):
        return PrivacyCheckResult(
            allowed=False,
            reason="Blocked by privacy check because the request may contain private or personal information.",
            category="privacy_decision",
            decision_scores=rounded_scores,
            matched_rule="decision_gate",
        )

    return PrivacyCheckResult(
        allowed=True,
        reason="Passed privacy gate.",
        category="ok",
        decision_scores=rounded_scores,
    )


def _summarize_target_for_audit(
    target: str,
    *,
    kind: Literal["query", "url"],
    safe_to_display: bool,
) -> str:
    """Produce a sanitized audit target string that never leaks secrets or blocked text."""
    cleaned = target.strip()
    if kind == "query":
        if not safe_to_display:
            return f"[redacted query ({len(cleaned)} chars)]"
        return cleaned[:120]
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return "[invalid url]"
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not scheme or not host:
        return "[invalid url]"
    port = f":{parsed.port}" if parsed.port is not None else ""
    if not safe_to_display:
        return f"{scheme}://{host}{port}/[redacted]"
    path = parsed.path or "/"
    return f"{scheme}://{host}{port}{path[:100]}"


def _is_blocked_ip(ip_str: str) -> str | None:
    """Return a sanitized reason if `ip_str` is non-public or unsafe; None if globally routable."""
    if "%" in ip_str:
        return "link-local IPv6 address with zone identifier"
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return "invalid IP address"

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            mapped_reason = _is_blocked_ip(str(ip.ipv4_mapped))
            if mapped_reason is not None:
                return f"IPv4-mapped {mapped_reason}"
            return None
        if ip.sixtofour is not None:
            sixtofour_reason = _is_blocked_ip(str(ip.sixtofour))
            if sixtofour_reason is not None:
                return f"6to4 {sixtofour_reason}"
        if ip.teredo is not None:
            for teredo_ip in ip.teredo:
                teredo_reason = _is_blocked_ip(str(teredo_ip))
                if teredo_reason is not None:
                    return f"Teredo {teredo_reason}"

    if ip.is_loopback:
        return "loopback address"
    if ip.is_link_local:
        return "link-local address"
    if ip.is_unspecified:
        return "unspecified address"
    if ip.is_multicast:
        return "multicast address"
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK:
        return "private shared network address"
    if ip.is_private:
        return "private network address"
    if ip.is_reserved:
        return "reserved address"
    if not ip.is_global:
        return "non-public address"
    return None


_OBFUSCATED_IP_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)$", re.IGNORECASE)


def _is_obfuscated_ip_host(host: str) -> bool:
    labels = host.split(".")
    return bool(labels) and all(_OBFUSCATED_IP_LABEL_RE.match(part) for part in labels)


async def _default_resolve_host(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for _family, _type, _proto, _canonname, sockaddr in infos:
        if sockaddr:
            ip_value = str(sockaddr[0])
            if ip_value not in ips:
                ips.append(ip_value)
    return ips


async def validate_public_url(
    url: str,
    *,
    resolve_host: HostResolver | None = None,
) -> tuple[str, list[str]]:
    """Validate an HTTP(S) URL and verify all resolved IPs are public (SSRF guard)."""
    cleaned = url.strip()
    if not cleaned or len(cleaned) > MAX_URL_CHARS:
        raise WebAccessBlockedError(
            "That web address is missing or too long to open.",
            status=400,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )
    if any(ord(ch) < 32 or ch.isspace() for ch in cleaned):
        raise WebAccessBlockedError(
            "That web address contains invalid characters.",
            status=400,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )
    try:
        parsed = urlsplit(cleaned)
    except ValueError as error:
        raise WebAccessBlockedError(
            "That web address isn't valid.",
            status=400,
            code="ssrf_blocked",
            category="ssrf_blocked",
        ) from error

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise WebAccessBlockedError(
            "Only public http and https web pages can be opened.",
            status=403,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )
    if parsed.username is not None or parsed.password is not None:
        raise WebAccessBlockedError(
            "Web addresses with embedded usernames or passwords aren't allowed.",
            status=403,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )
    if "\\" in parsed.netloc:
        raise WebAccessBlockedError(
            "That web address isn't valid.",
            status=403,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )

    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if not host:
        raise WebAccessBlockedError(
            "That web address is missing a website hostname.",
            status=400,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )
    try:
        port = parsed.port
    except ValueError as error:
        raise WebAccessBlockedError(
            "That web address has an invalid port.",
            status=400,
            code="ssrf_blocked",
            category="ssrf_blocked",
        ) from error
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    if not (1 <= effective_port <= 65535):
        raise WebAccessBlockedError(
            "That web address has an invalid port.",
            status=400,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )

    if "%" in host:
        raise WebAccessBlockedError(
            "Local or private network addresses can't be opened.",
            status=403,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )
    if host in _BLOCKED_HOSTNAMES or any(
        host.endswith(suffix) for suffix in _BLOCKED_HOSTNAME_SUFFIXES
    ):
        raise WebAccessBlockedError(
            "Local or private network addresses can't be opened.",
            status=403,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )

    # Check literal IP addresses before DNS.
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        blocked_reason = _is_blocked_ip(host)
        if blocked_reason is not None:
            raise WebAccessBlockedError(
                f"Blocked private or non-public network target ({blocked_reason}).",
                status=403,
                code="ssrf_blocked",
                category="ssrf_blocked",
            )
        return cleaned, [host]

    if _is_obfuscated_ip_host(host):
        raise WebAccessBlockedError(
            "Blocked non-standard or obfuscated IP address.",
            status=403,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )

    if "." not in host:
        raise WebAccessBlockedError(
            "Local or single-label hostnames can't be opened.",
            status=403,
            code="ssrf_blocked",
            category="ssrf_blocked",
        )

    resolver = resolve_host or _default_resolve_host
    try:
        resolved_ips = list(await resolver(host, effective_port))
    except OSError as error:
        raise WebAccessBlockedError(
            "Could not resolve that website address.",
            status=502,
            code="dns_resolution_failed",
            category="ssrf_blocked",
        ) from error

    if not resolved_ips:
        raise WebAccessBlockedError(
            "Could not resolve that website address.",
            status=502,
            code="dns_resolution_failed",
            category="ssrf_blocked",
        )

    for ip_str in resolved_ips:
        blocked_reason = _is_blocked_ip(ip_str)
        if blocked_reason is not None:
            raise WebAccessBlockedError(
                f"Blocked private or non-public network target ({blocked_reason}).",
                status=403,
                code="ssrf_blocked",
                category="ssrf_blocked",
            )

    return cleaned, resolved_ips


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def unwrap_duckduckgo_url(href: str) -> str | None:
    """Unwrap DuckDuckGo `/l/?uddg=...` redirect URLs and reject ads or non-HTTP(S) links."""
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
            # Skip internal DuckDuckGo navigation links.
            return None

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return candidate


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
    """Reusable base-only, privacy-gated DuckDuckGo search and page reader."""

    def __init__(
        self,
        *,
        inference: AgentInference,
        services: LocalServices | None = None,
        http_client: httpx.AsyncClient | None = None,
        resolve_host: HostResolver | None = None,
        rate_limiter: AsyncRateLimiter | None = None,
        audit_sink: AuditSink | None = None,
        timeout_seconds: float = DEFAULT_WEB_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_search_response_bytes: int = DEFAULT_MAX_SEARCH_RESPONSE_BYTES,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        public_threshold: float = DEFAULT_PUBLIC_THRESHOLD,
        private_threshold: float = DEFAULT_PRIVATE_THRESHOLD,
    ):
        self.inference = inference
        self.services = services
        self._http_client = http_client
        self._resolve_host = resolve_host
        self.rate_limiter = rate_limiter or AsyncRateLimiter()
        self._audit_sink = audit_sink
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.max_search_response_bytes = max_search_response_bytes
        self.max_text_chars = max_text_chars
        self.max_redirects = max_redirects
        self.public_threshold = public_threshold
        self.private_threshold = private_threshold
        self.audit_log: list[WebAuditEvent] = []

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            self.timeout_seconds,
            connect=min(5.0, self.timeout_seconds),
        )

    async def _record_audit(self, event: WebAuditEvent) -> WebAuditEvent:
        self.audit_log.append(event)
        if event.outcome == "blocked":
            logger.warning(
                "Web %s blocked category=%s target=%s reason=%s",
                event.action,
                event.category,
                event.target_summary,
                event.reason,
            )
        elif event.outcome == "error":
            logger.warning(
                "Web %s error category=%s target=%s reason=%s",
                event.action,
                event.category,
                event.target_summary,
                event.reason,
            )
        else:
            logger.info(
                "Web %s %s target=%s model=%s hot_swap=%s",
                event.action,
                event.outcome,
                event.target_summary,
                event.model_id,
                event.hot_swap_required,
            )
        if self._audit_sink is not None:
            result = self._audit_sink(event)
            if inspect.isawaitable(result):
                await result
        return event

    async def ensure_base_weights(
        self,
        *,
        catalog: HikariModels | dict[str, Any] | None = None,
        weight_variant: WeightVariant | None = None,
        task_class: TaskClass | None = None,
    ) -> BaseWeightCheckResult:
        return await ensure_base_weights_for_web(
            inference=self.inference,
            services=self.services,
            catalog=catalog,
            weight_variant=weight_variant,
            task_class=task_class,
        )

    def _scoped_http_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None:
            return self._http_client, False
        # Never reuse local authenticated clients for outbound public web requests.
        return (
            httpx.AsyncClient(
                follow_redirects=False,
                headers=DEFAULT_WEB_HEADERS,
                timeout=self._timeout(),
            ),
            True,
        )

    async def _default_sanitize_query(
        self, query: str, block_reason: str, model_id: str
    ) -> str | None:
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [
            SystemMessage(
                content=(
                    "Rewrite the draft web search query into a short, general public "
                    "search query containing ZERO personal names, emails, addresses, "
                    "private project names, local paths, or secrets. Output ONLY the "
                    "generalized public query, or NONE if it cannot be made purely public."
                )
            ),
            HumanMessage(
                content=f"Reason blocked: {block_reason}\nDraft query: {query}"
            ),
        ]
        try:
            rewritten = await self.inference.complete_text(
                messages,
                model_id,
                reuse_prefix=False,
                priority="background",
                max_tokens=96,
                reasoning_tokens=128,
                weight_variant=WEB_WEIGHT_VARIANT,
                task_class=WEB_TASK_CLASS,
            )
        except (
            ServiceError,
            httpx.HTTPError,
            OSError,
            TimeoutError,
            ValueError,
            TypeError,
        ):
            return None
        cleaned = _collapse_ws(rewritten.strip("\"'` "))
        if not cleaned or cleaned.upper() == "NONE" or len(cleaned) > MAX_QUERY_CHARS:
            return None
        return cleaned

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
        private_terms: Sequence[str] = (),
        private_context_hint: str | None = None,
        sanitize_on_block: bool = False,
        sanitizer: QuerySanitizer | None = None,
        catalog: HikariModels | dict[str, Any] | None = None,
        weight_variant: WeightVariant | None = None,
        task_class: TaskClass | None = None,
    ) -> WebSearchOutput:
        """Search DuckDuckGo after enforcing `base` weights and the privacy gate."""
        cleaned_query = _collapse_ws(query)
        if not cleaned_query or len(cleaned_query) > MAX_QUERY_CHARS:
            event = await self._record_audit(
                WebAuditEvent(
                    action="web_search",
                    outcome="blocked",
                    category="invalid_input",
                    reason="Search query must be between 1 and 300 characters.",
                    target_summary=_summarize_target_for_audit(
                        cleaned_query, kind="query", safe_to_display=False
                    ),
                )
            )
            raise WebAccessBlockedError(
                event.reason,
                status=400,
                code="invalid_query",
                category="invalid_input",
                audit_event=event,
            )

        clamped_max = max(1, min(int(max_results), MAX_SEARCH_RESULTS))

        try:
            base_check = await self.ensure_base_weights(
                catalog=catalog,
                weight_variant=weight_variant,
                task_class=task_class,
            )
        except WebAccessBlockedError as error:
            event = await self._record_audit(
                WebAuditEvent(
                    action="web_search",
                    outcome="blocked",
                    category="base_weights_unavailable",
                    reason=str(error),
                    target_summary=_summarize_target_for_audit(
                        cleaned_query, kind="query", safe_to_display=False
                    ),
                )
            )
            raise WebAccessBlockedError(
                str(error),
                status=error.status,
                code=error.code,
                category="base_weights_unavailable",
                audit_event=event,
            ) from error

        assert base_check.model_id is not None

        effective_query = cleaned_query
        sanitized = False
        privacy = await check_web_privacy_gate(
            inference=self.inference,
            target=effective_query,
            kind="query",
            private_terms=private_terms,
            private_context_hint=private_context_hint,
            public_threshold=self.public_threshold,
            private_threshold=self.private_threshold,
        )

        if not privacy.allowed:
            initial_block_event = await self._record_audit(
                WebAuditEvent(
                    action="web_search",
                    outcome="blocked",
                    category=privacy.category,
                    reason=privacy.reason,
                    target_summary=_summarize_target_for_audit(
                        effective_query, kind="query", safe_to_display=False
                    ),
                    weight_variant="base",
                    model_id=base_check.model_id,
                    hot_swap_required=base_check.hot_swap_required,
                    decision_scores=privacy.decision_scores,
                )
            )
            can_retry_sanitize = (
                sanitizer is not None or sanitize_on_block
            ) and privacy.category != "privacy_error"
            if not can_retry_sanitize:
                raise WebAccessBlockedError(
                    privacy.reason,
                    status=403,
                    code="privacy_blocked",
                    category=privacy.category,
                    audit_event=initial_block_event,
                )

            candidate = (
                await sanitizer(effective_query, privacy.reason)
                if sanitizer is not None
                else await self._default_sanitize_query(
                    effective_query, privacy.reason, base_check.model_id
                )
            )
            if not candidate or not candidate.strip():
                raise WebAccessBlockedError(
                    privacy.reason,
                    status=403,
                    code="privacy_blocked",
                    category=privacy.category,
                    audit_event=initial_block_event,
                )
            candidate_cleaned = _collapse_ws(candidate)
            retry_privacy = await check_web_privacy_gate(
                inference=self.inference,
                target=candidate_cleaned,
                kind="query",
                private_terms=private_terms,
                private_context_hint=private_context_hint,
                public_threshold=self.public_threshold,
                private_threshold=self.private_threshold,
            )
            if not retry_privacy.allowed:
                retry_event = await self._record_audit(
                    WebAuditEvent(
                        action="web_search",
                        outcome="blocked",
                        category=retry_privacy.category,
                        reason=retry_privacy.reason,
                        target_summary=_summarize_target_for_audit(
                            candidate_cleaned, kind="query", safe_to_display=False
                        ),
                        weight_variant="base",
                        model_id=base_check.model_id,
                        hot_swap_required=base_check.hot_swap_required,
                        decision_scores=retry_privacy.decision_scores,
                    )
                )
                raise WebAccessBlockedError(
                    retry_privacy.reason,
                    status=403,
                    code="privacy_blocked",
                    category=retry_privacy.category,
                    audit_event=retry_event,
                )
            effective_query = candidate_cleaned
            privacy = retry_privacy
            sanitized = True

        await self.rate_limiter.acquire()
        client, owns_client = self._scoped_http_client()
        try:
            status_code, html_body = await self._fetch_duckduckgo_html(
                client, endpoint=DUCKDUCKGO_HTML_URL, query=effective_query
            )
            results = (
                parse_duckduckgo_results(html_body, max_results=clamped_max)
                if status_code == 200
                else []
            )
            if not results and status_code in {200, 202, 403, 429}:
                lite_status, lite_body = await self._fetch_duckduckgo_html(
                    client, endpoint=DUCKDUCKGO_LITE_URL, query=effective_query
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
        except ServiceError as error:
            await self._record_audit(
                WebAuditEvent(
                    action="web_search",
                    outcome="error",
                    category="network_error",
                    reason=str(error),
                    target_summary=_summarize_target_for_audit(
                        effective_query, kind="query", safe_to_display=True
                    ),
                    weight_variant="base",
                    model_id=base_check.model_id,
                    hot_swap_required=base_check.hot_swap_required,
                    decision_scores=privacy.decision_scores,
                )
            )
            raise
        finally:
            if owns_client:
                await client.aclose()

        audit_event = await self._record_audit(
            WebAuditEvent(
                action="web_search",
                outcome="sanitized_and_allowed" if sanitized else "allowed",
                category="ok",
                reason="Search completed on standard weights after privacy check.",
                target_summary=_summarize_target_for_audit(
                    effective_query, kind="query", safe_to_display=True
                ),
                weight_variant="base",
                model_id=base_check.model_id,
                hot_swap_required=base_check.hot_swap_required,
                decision_scores=privacy.decision_scores,
            )
        )
        return WebSearchOutput(
            query=effective_query,
            results=results,
            model_id=base_check.model_id,
            weight_variant="base",
            hot_swap_used=base_check.hot_swap_required,
            sanitized=sanitized,
            audit=audit_event,
        )

    async def web_fetch(
        self,
        url: str,
        *,
        max_chars: int | None = None,
        private_terms: Sequence[str] = (),
        private_context_hint: str | None = None,
        catalog: HikariModels | dict[str, Any] | None = None,
        weight_variant: WeightVariant | None = None,
        task_class: TaskClass | None = None,
    ) -> WebFetchOutput:
        """Fetch and extract readable plain text/Markdown from a public HTTP(S) page."""
        effective_max_chars = max(
            200,
            min(
                self.max_text_chars if max_chars is None else int(max_chars),
                MAX_ALLOWED_TEXT_CHARS,
            ),
        )
        cleaned_url = url.strip()

        try:
            base_check = await self.ensure_base_weights(
                catalog=catalog,
                weight_variant=weight_variant,
                task_class=task_class,
            )
        except WebAccessBlockedError as error:
            event = await self._record_audit(
                WebAuditEvent(
                    action="web_fetch",
                    outcome="blocked",
                    category="base_weights_unavailable",
                    reason=str(error),
                    target_summary=_summarize_target_for_audit(
                        cleaned_url, kind="url", safe_to_display=False
                    ),
                )
            )
            raise WebAccessBlockedError(
                str(error),
                status=error.status,
                code=error.code,
                category="base_weights_unavailable",
                audit_event=event,
            ) from error

        assert base_check.model_id is not None

        try:
            validated_url, _ips = await validate_public_url(
                cleaned_url, resolve_host=self._resolve_host
            )
        except WebAccessBlockedError as error:
            event = await self._record_audit(
                WebAuditEvent(
                    action="web_fetch",
                    outcome="blocked",
                    category="ssrf_blocked",
                    reason=str(error),
                    target_summary=_summarize_target_for_audit(
                        cleaned_url, kind="url", safe_to_display=False
                    ),
                    weight_variant="base",
                    model_id=base_check.model_id,
                    hot_swap_required=base_check.hot_swap_required,
                )
            )
            raise WebAccessBlockedError(
                str(error),
                status=error.status,
                code=error.code,
                category="ssrf_blocked",
                audit_event=event,
            ) from error

        privacy = await check_web_privacy_gate(
            inference=self.inference,
            target=validated_url,
            kind="url",
            private_terms=private_terms,
            private_context_hint=private_context_hint,
            public_threshold=self.public_threshold,
            private_threshold=self.private_threshold,
        )
        if not privacy.allowed:
            event = await self._record_audit(
                WebAuditEvent(
                    action="web_fetch",
                    outcome="blocked",
                    category=privacy.category,
                    reason=privacy.reason,
                    target_summary=_summarize_target_for_audit(
                        validated_url, kind="url", safe_to_display=False
                    ),
                    weight_variant="base",
                    model_id=base_check.model_id,
                    hot_swap_required=base_check.hot_swap_required,
                    decision_scores=privacy.decision_scores,
                )
            )
            raise WebAccessBlockedError(
                privacy.reason,
                status=403,
                code="privacy_blocked",
                category=privacy.category,
                audit_event=event,
            )

        client, owns_client = self._scoped_http_client()
        current_url = validated_url
        audit_target_url = validated_url
        current_host = (urlsplit(current_url).hostname or "").lower()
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
                                raise WebAccessBlockedError(
                                    "Stopped following too many redirects on that web page.",
                                    status=403,
                                    code="ssrf_blocked",
                                    category="ssrf_blocked",
                                )
                            next_url = urljoin(current_url, location.strip())
                            audit_target_url = next_url
                            next_validated, _next_ips = await validate_public_url(
                                next_url, resolve_host=self._resolve_host
                            )
                            next_host = (
                                urlsplit(next_validated).hostname or ""
                            ).lower()
                            if next_host != current_host:
                                redirect_privacy = await check_web_privacy_gate(
                                    inference=self.inference,
                                    target=next_validated,
                                    kind="url",
                                    private_terms=private_terms,
                                    private_context_hint=private_context_hint,
                                    public_threshold=self.public_threshold,
                                    private_threshold=self.private_threshold,
                                )
                            else:
                                redirect_privacy = deterministic_privacy_check(
                                    next_validated,
                                    kind="url",
                                    private_terms=private_terms,
                                )
                            if not redirect_privacy.allowed:
                                raise WebAccessBlockedError(
                                    redirect_privacy.reason,
                                    status=403,
                                    code="privacy_blocked",
                                    category=redirect_privacy.category,
                                )
                            current_url = next_validated
                            current_host = next_host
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
                        audit_event = await self._record_audit(
                            WebAuditEvent(
                                action="web_fetch",
                                outcome="allowed",
                                category="ok",
                                reason="Fetched public page on standard weights after SSRF and privacy checks.",
                                target_summary=_summarize_target_for_audit(
                                    current_url, kind="url", safe_to_display=True
                                ),
                                weight_variant="base",
                                model_id=base_check.model_id,
                                hot_swap_required=base_check.hot_swap_required,
                                decision_scores=privacy.decision_scores,
                            )
                        )
                        return WebFetchOutput(
                            url=validated_url,
                            final_url=current_url,
                            title=title,
                            content_type=media_type,
                            content=content,
                            truncated=truncated,
                            model_id=base_check.model_id,
                            weight_variant="base",
                            hot_swap_used=base_check.hot_swap_required,
                            audit=audit_event,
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
        except WebAccessBlockedError as error:
            event = await self._record_audit(
                WebAuditEvent(
                    action="web_fetch",
                    outcome="blocked",
                    category=error.category,
                    reason=str(error),
                    target_summary=_summarize_target_for_audit(
                        audit_target_url, kind="url", safe_to_display=False
                    ),
                    weight_variant="base",
                    model_id=base_check.model_id,
                    hot_swap_required=base_check.hot_swap_required,
                    decision_scores=privacy.decision_scores,
                )
            )
            raise WebAccessBlockedError(
                str(error),
                status=error.status,
                code=error.code,
                category=error.category,
                audit_event=event,
            ) from error
        except ServiceError as error:
            await self._record_audit(
                WebAuditEvent(
                    action="web_fetch",
                    outcome="error",
                    category="network_error",
                    reason=str(error),
                    target_summary=_summarize_target_for_audit(
                        current_url, kind="url", safe_to_display=True
                    ),
                    weight_variant="base",
                    model_id=base_check.model_id,
                    hot_swap_required=base_check.hot_swap_required,
                    decision_scores=privacy.decision_scores,
                )
            )
            raise
        finally:
            if owns_client:
                await client.aclose()

        raise ServiceError("Web page fetch did not complete.", 502, "web_fetch_error")

    async def search_as_tool_result(
        self,
        args: WebSearchArguments,
        *,
        private_terms: Sequence[str] = (),
        private_context_hint: str | None = None,
        sanitize_on_block: bool = False,
        catalog: HikariModels | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a search and return a compact JSON-serializable tool payload."""
        output = await self.web_search(
            args.query,
            max_results=args.max_results,
            private_terms=private_terms,
            private_context_hint=private_context_hint,
            sanitize_on_block=sanitize_on_block,
            catalog=catalog,
            weight_variant=WEB_WEIGHT_VARIANT,
            task_class=WEB_TASK_CLASS,
        )
        return {
            "query": output.query,
            "sanitized": output.sanitized,
            "weight_variant": output.weight_variant,
            "results": [item.model_dump() for item in output.results],
        }

    async def fetch_as_tool_result(
        self,
        args: WebFetchArguments,
        *,
        private_terms: Sequence[str] = (),
        private_context_hint: str | None = None,
        catalog: HikariModels | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fetch a public page and return a compact JSON-serializable tool payload."""
        output = await self.web_fetch(
            args.url,
            max_chars=args.max_chars,
            private_terms=private_terms,
            private_context_hint=private_context_hint,
            catalog=catalog,
            weight_variant=WEB_WEIGHT_VARIANT,
            task_class=WEB_TASK_CLASS,
        )
        return {
            "url": output.url,
            "final_url": output.final_url,
            "title": output.title,
            "content_type": output.content_type,
            "content": output.content,
            "truncated": output.truncated,
            "weight_variant": output.weight_variant,
        }


WebResearchClient = WebSearchService


async def web_search(
    query: str,
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    inference: AgentInference,
    services: LocalServices | None = None,
    http_client: httpx.AsyncClient | None = None,
    resolve_host: HostResolver | None = None,
    rate_limiter: AsyncRateLimiter | None = None,
    private_terms: Sequence[str] = (),
    private_context_hint: str | None = None,
    sanitize_on_block: bool = False,
    sanitizer: QuerySanitizer | None = None,
    audit_sink: AuditSink | None = None,
    catalog: HikariModels | dict[str, Any] | None = None,
    weight_variant: WeightVariant | None = None,
    task_class: TaskClass | None = None,
) -> WebSearchOutput:
    """One-shot zero-config DuckDuckGo search with base-only and privacy gating."""
    service = WebSearchService(
        inference=inference,
        services=services,
        http_client=http_client,
        resolve_host=resolve_host,
        rate_limiter=rate_limiter or AsyncRateLimiter(0.0),
        audit_sink=audit_sink,
    )
    return await service.web_search(
        query,
        max_results=max_results,
        private_terms=private_terms,
        private_context_hint=private_context_hint,
        sanitize_on_block=sanitize_on_block,
        sanitizer=sanitizer,
        catalog=catalog,
        weight_variant=weight_variant,
        task_class=task_class,
    )


async def web_fetch(
    url: str,
    *,
    inference: AgentInference,
    services: LocalServices | None = None,
    http_client: httpx.AsyncClient | None = None,
    resolve_host: HostResolver | None = None,
    max_chars: int = DEFAULT_MAX_TEXT_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    private_terms: Sequence[str] = (),
    private_context_hint: str | None = None,
    audit_sink: AuditSink | None = None,
    catalog: HikariModels | dict[str, Any] | None = None,
    weight_variant: WeightVariant | None = None,
    task_class: TaskClass | None = None,
) -> WebFetchOutput:
    """One-shot public web page fetch with SSRF, base-only, and privacy gating."""
    service = WebSearchService(
        inference=inference,
        services=services,
        http_client=http_client,
        resolve_host=resolve_host,
        max_response_bytes=max_response_bytes,
        max_text_chars=max_chars,
        max_redirects=max_redirects,
        audit_sink=audit_sink,
    )
    return await service.web_fetch(
        url,
        max_chars=max_chars,
        private_terms=private_terms,
        private_context_hint=private_context_hint,
        catalog=catalog,
        weight_variant=weight_variant,
        task_class=task_class,
    )


class WebSearchArguments(Arguments):
    query: str = Field(
        min_length=1,
        max_length=MAX_QUERY_CHARS,
        pattern=r"\S",
        description=(
            "General public topic query to search on DuckDuckGo. Must contain "
            "zero private personal data, names, emails, local paths, or secrets."
        ),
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
        description=(
            "Public http or https web page URL to read. Private or local "
            "network addresses and URLs with personal data or secrets are blocked."
        ),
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
        description=(
            "Search the public web with DuckDuckGo for general public topics, "
            "documentation, or concepts. Never include personal names, emails, "
            "addresses, private project details, local paths, or secrets."
        ),
        args_schema=WebSearchArguments,
        metadata={"read_only": True, "requires_base_weights": True},
    )


def _build_web_fetch_tool() -> StructuredTool:
    async def _run(config: RunnableConfig, **arguments: Any) -> dict:
        args = WebFetchArguments(**arguments)
        conversation: WebConversation = config["configurable"]["conversation"]
        return await conversation.web_fetch(args)

    return StructuredTool.from_function(
        coroutine=_run,
        name="web_fetch",
        description=(
            "Read a public http or https web page as clean readable Markdown. "
            "Only public websites are allowed; local networks, private IPs, "
            "and URLs containing private data are blocked."
        ),
        args_schema=WebFetchArguments,
        metadata={"read_only": True, "requires_base_weights": True},
    )


WEB_TOOL_NAMES = frozenset({"web_search", "web_fetch"})


def transcript_has_web_content(transcript: Sequence[Any]) -> bool:
    """Return True when a run transcript contains fetched web search or page results.

    Once untrusted web content has entered the current run's transcript, subsequent
    inference steps in that run stay on standard (`base` / `task_class="harness"`)
    weights so `abliterated` weights never read or act on internet content.
    """
    web_call_ids: set[str] = set()
    for entry in transcript:
        role = getattr(entry, "role", None)
        if role == "call":
            command = getattr(entry, "command", None)
            tool_name = getattr(command, "tool", None)
            call_id = getattr(entry, "call_id", None)
            if tool_name in WEB_TOOL_NAMES and isinstance(call_id, str):
                web_call_ids.add(call_id)
            continue
        if role != "result":
            continue
        data = getattr(entry, "data", None)
        if not isinstance(data, dict):
            continue
        call_id = getattr(entry, "call_id", None)
        is_web_result = data.get("tool") in WEB_TOOL_NAMES or (
            isinstance(call_id, str) and call_id in web_call_ids
        )
        if not is_web_result:
            continue
        if data.get("blocked") or data.get("available") is False or "error" in data:
            continue
        if data.get("weight_variant") == WEB_WEIGHT_VARIANT:
            return True
    return False


async def execute_daytime_web_search(
    service: WebSearchService,
    args: WebSearchArguments,
    *,
    private_terms: Sequence[str] = (),
    private_context_hint: str | None = None,
) -> dict[str, Any]:
    """Execute base-only, privacy-gated web_search and return a plain-language tool dict."""
    try:
        result = await service.search_as_tool_result(
            args,
            private_terms=private_terms,
            private_context_hint=private_context_hint,
        )
    except WebAccessBlockedError as error:
        payload: dict[str, Any] = {
            "tool": "web_search",
            "blocked": True,
            "code": error.code,
            "category": error.category,
            "error": str(error),
        }
        if error.code in {"base_weights_unavailable", "base_weights_required"}:
            payload["available"] = False
        return payload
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
    *,
    private_terms: Sequence[str] = (),
    private_context_hint: str | None = None,
) -> dict[str, Any]:
    """Execute base-only, privacy-gated web_fetch and return a plain-language tool dict."""
    try:
        result = await service.fetch_as_tool_result(
            args,
            private_terms=private_terms,
            private_context_hint=private_context_hint,
        )
    except WebAccessBlockedError as error:
        payload: dict[str, Any] = {
            "tool": "web_fetch",
            "blocked": True,
            "code": error.code,
            "category": error.category,
            "error": str(error),
        }
        if error.code in {"base_weights_unavailable", "base_weights_required"}:
            payload["available"] = False
        return payload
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

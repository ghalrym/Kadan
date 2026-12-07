"""Provider-agnostic coding harness adapter contract for Kadan native Work.

This module defines the stable interface implemented by all bundled coding harnesses
(Codex, Claude Code, Google Antigravity, xAI Grok) and future harnesses such as
Inkling 2 Mini (#530).

To add a new harness:
1. Subclass `HarnessSession` to drive one live turn/session in a working directory.
2. Subclass `HarnessAdapter` to report availability, UI sign-in/auth, model discovery,
   and open/resume `HarnessSession` instances.
3. Register the adapter with `HarnessRegistry.register(...)`.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

if TYPE_CHECKING:
    from ..api.services import LocalServices


class HarnessError(Exception):
    """Plain-language failure raised by a coding harness adapter or session."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


AuthState = Literal[
    "ready",
    "sign_in_required",
    "starting",
    "waiting",
    "verifying",
    "not_connected",
    "unavailable",
    "error",
]
LoginMethod = Literal[
    "device_code", "oauth_code", "api_key", "browser", "local", "none"
]
EventKind = Literal[
    "session_started",
    "text_delta",
    "assistant_message",
    "reasoning_delta",
    "tool_call",
    "tool_result",
    "file_change",
    "pending_question",
    "pending_approval",
    "status",
    "error",
    "turn_completed",
]


@dataclass(frozen=True)
class HarnessModelInfo:
    """One selectable model offered by a harness."""

    id: str
    label: str
    description: str = ""
    options: dict[str, list[str]] = field(default_factory=dict)
    default_options: dict[str, str] = field(default_factory=dict)
    available: bool = True
    unavailable_reason: str | None = None


def fingerprint_secret(value: str | None) -> str:
    """Return a short non-reversible digest for cache keying without storing credentials."""
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


class ModelCatalogCache:
    """Per-adapter TTL cache with in-flight coalescing for live harness model discovery."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        error_ttl_seconds: float = 15.0,
    ):
        self._ttl_seconds = ttl_seconds
        self._error_ttl_seconds = error_ttl_seconds
        self._lock = asyncio.Lock()
        self._key: str | None = None
        self._expires_at: float = 0.0
        self._models: list[HarnessModelInfo] = []
        self._default_model: str | None = None

    def invalidate(self) -> None:
        self._key = None
        self._expires_at = 0.0
        self._models = []
        self._default_model = None

    async def get_or_load(
        self,
        key: str,
        loader: Callable[[], Awaitable[tuple[list[HarnessModelInfo], str | None]]],
    ) -> tuple[list[HarnessModelInfo], str | None]:
        now = time.monotonic()
        if self._key == key and now < self._expires_at:
            return list(self._models), self._default_model
        async with self._lock:
            now = time.monotonic()
            if self._key == key and now < self._expires_at:
                return list(self._models), self._default_model
            models, default_model = await loader()
            ttl = self._ttl_seconds if models else self._error_ttl_seconds
            self._key = key
            self._models = list(models)
            self._default_model = default_model
            self._expires_at = time.monotonic() + ttl
            return list(self._models), self._default_model


@dataclass
class HarnessAuthStatus:
    """Current sign-in and credential state surfaced to Kadan's Harnesses UI."""

    status: AuthState
    login_method: LoginMethod = "none"
    authorize_url: str | None = None
    user_code: str | None = None
    needs_code: bool = False
    account_label: str | None = None
    message: str = ""


@dataclass
class HarnessAvailability:
    """Discovery snapshot for one coding harness."""

    harness_id: str
    display_name: str
    description: str
    installed: bool
    binary_path: str | None
    auth: HarnessAuthStatus
    models: list[HarnessModelInfo] = field(default_factory=list)
    default_model: str | None = None
    supports_steer: bool = False
    supports_resume: bool = True
    supports_approvals: bool = True
    supports_questions: bool = True
    supports_images: bool = False
    auth_source: Literal["kadan", "local", "server", "none"] = "none"


@dataclass(frozen=True)
class SessionConfig:
    """Inputs used to open or resume a coding harness session."""

    thread_id: UUID
    working_dir: str
    model: str | None = None
    model_options: dict[str, Any] = field(default_factory=dict)
    harness_session_id: str | None = None
    permission_mode: Literal["ask", "auto_edit", "full_auto"] = "full_auto"
    priority: Literal["interactive", "background"] = "interactive"
    env_overrides: dict[str, str] = field(default_factory=dict)
    agent_key: str | None = None
    orchestrator_caller: Any = None
    mcp_url: str | None = None
    mcp_token: str | None = None
    mcp_server_name: str = "kadan_work"
    system_prompt: str | None = None
    disable_builtin_tools: bool = False
    prefer_kadan_subagents: bool = False
    subagent_depth: int = 0
    max_subagent_depth: int = 2


@dataclass(frozen=True)
class NormalizedEvent:
    """Uniform event emitted by every coding harness adapter."""

    kind: EventKind
    text: str = ""
    call_id: str | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    is_error: bool = False
    file_path: str | None = None
    change_type: str | None = None
    request_id: str | None = None
    title: str = ""
    options: list[dict[str, Any]] = field(default_factory=list)
    session_id: str | None = None
    terminal_status: (
        Literal["completed", "failed", "interrupted", "cancelled"] | None
    ) = None
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def split_image_data_url(data_url: str) -> tuple[str, str]:
    """Return the media type and base64 data of an attached picture."""
    header, _, data = data_url.partition(",")
    media_type = header.removeprefix("data:").split(";", 1)[0]
    if (
        not header.startswith("data:image/")
        or not header.endswith(";base64")
        or not data
    ):
        raise HarnessError("An attached picture could not be read.")
    return media_type, data


class HarnessSession(ABC):
    """A live coding session bound to a local project folder."""

    # When True, `start_turn` also accepts `images`: pictures as base64 data URLs.
    supports_images: bool = False

    @property
    @abstractmethod
    def session_id(self) -> str | None:
        """Durable harness session/thread identifier for later resume, if known."""

    @abstractmethod
    def start_turn(self, prompt: str) -> AsyncIterator[NormalizedEvent]:
        """Run one user prompt turn and yield normalized activity & terminal events."""

    async def steer(self, prompt: str) -> bool:
        """Send a mid-turn steering update if the harness supports live steering.

        Returns True when accepted inline, or False so the runtime queues a follow-up turn.
        """
        return False

    @abstractmethod
    async def interrupt(self) -> None:
        """Request immediate cancellation of the active turn."""

    @abstractmethod
    async def respond_pending(self, request_id: str, response: dict[str, Any]) -> None:
        """Deliver a user's answer or permission decision back to the harness."""

    @abstractmethod
    async def close(self) -> None:
        """Terminate child processes and clean up temporary resources."""


class HarnessAdapter(ABC):
    """Provider-agnostic interface for one coding harness."""

    harness_id: str
    display_name: str
    description: str

    @abstractmethod
    async def check_availability(self, services: LocalServices) -> HarnessAvailability:
        """Inspect binary installation, auth state, and selectable models."""

    @abstractmethod
    async def start_sign_in(
        self, services: LocalServices, payload: dict[str, Any] | None = None
    ) -> HarnessAuthStatus:
        """Begin a UI-driven sign-in or credential setup flow."""

    async def sign_in_status(self, services: LocalServices) -> HarnessAuthStatus:
        """Check in-progress sign-in status (defaults to current availability auth)."""
        return (await self.check_availability(services)).auth

    async def submit_sign_in(
        self, services: LocalServices, payload: dict[str, Any]
    ) -> HarnessAuthStatus:
        """Submit a verification code or credential during UI-driven sign-in."""
        raise HarnessError(
            f"{self.display_name} does not accept a sign-in code in this step."
        )

    @abstractmethod
    async def sign_out(self, services: LocalServices) -> HarnessAuthStatus:
        """Clear saved Kadan credentials for this harness."""

    @abstractmethod
    async def open_session(
        self, config: SessionConfig, services: LocalServices
    ) -> HarnessSession:
        """Start or resume a live coding session in `config.working_dir`."""

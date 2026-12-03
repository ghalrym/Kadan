"""Native local coding harness hyper-optimized for Inkling 2 Mini.

Connects directly to Hikari's resident C++ Strata MoE engine (`hikari-worker-llm`) via
`POST /v1/chat/completions` with zero `/v1/decisions` overhead:
- Uncapped generation: omits `max_tokens` and `reasoning_tokens` so Hikari grants the
  exact remaining context window (`capacity - prompt_tokens`) and Inkling's native
  `reasoning_effort` (`high` / `0.9` by default, matching Thinking Machines Lab)
  regulates thinking depth without mid-thought cutoffs or truncated tool calls.
- On-distribution sampling: `temperature=1.0, top_p=1.0, top_k=0, min_p=0.0` (no
  penalties), guarded by a real-time `StreamRepetitionWatchdog` instead of blunt caps.
- Live thinking + interleaved reasoning: streams `delta.reasoning_content` directly to
  Work UI (`reasoning_delta`) and preserves `reasoning_content` across tool steps for
  continuous working memory and exact `will_live_hit` GPU KV cache reuse.
- True `finish_reason == "length"` handling: never misreports a truncated step as
  `completed`; prunes/compacts and nudges continuation or raises a clear `HarnessError`.
- Byte-identical static system prompt + compact hand-crafted tool schemas (~650 tokens)
  with one-time Turn-1 workspace orientation in the first user message so
  `static_prefix_hit` stays warm while eliminating wasted `pwd`/`ls` discovery turns.
- Parallel execution for independent read-only tool batches and native `view_image`
  multimodal tool results via Inkling 2 Mini's built-in `mmproj` vision encoder.
- Zero-KV-thrash deterministic local command-safety and loop policies.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import platform
import shutil
import subprocess
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import httpx
from pydantic import ValidationError

from ..api.config import ServiceError
from ..api.pydantic_models.inference import Checkpoint, HikariModels
from ..runner.agent_inference import (
    INFERENCE_TIMEOUT,
    parse_call,
    resolve_task_weight_variant,
    stream_data,
    unique_fields,
)
from .contract import (
    HarnessAdapter,
    HarnessAuthStatus,
    HarnessAvailability,
    HarnessError,
    HarnessModelInfo,
    HarnessSession,
    NormalizedEvent,
    SessionConfig,
)
from .inkling_budget import (
    DEFAULT_CONTEXT_LIMIT,
    DEFAULT_OUTPUT_RESERVE_TOKENS,
    BudgetSnapshot,
    TokenAnchor,
    WorkingMemoryTracker,
    clamp_context_limit,
    compute_budget_snapshot,
    estimate_text_tokens,
    partition_messages_for_compaction,
    prune_history_for_headroom,
    rebuild_compacted_messages,
)
from .inkling_policy import (
    StepRecord,
    StreamRepetitionWatchdog,
    classify_command_approval,
    evaluate_loop_state,
)
from .inkling_tools import (
    IGNORED_DIRS,
    INKLING_TOOL_NAMES,
    INKLING_TOOL_SCHEMAS,
    READ_ONLY_TOOLS,
    AskUserArgs,
    InklingToolset,
    RunCommandArgs,
    ToolExecutionResult,
    canonical_tool_schemas_json,
    validate_tool_arguments,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

INKLING_HARNESS_ID = "inkling"
INKLING_BASE_MODELS: tuple[str, ...] = (
    "inkling-2-mini-iq4-nl",
    "inkling-2-mini-q8-0",
)
INKLING_ABLITERATED_MODELS: tuple[str, ...] = (
    "inkling-2-mini-abliterated-iq4-nl",
    "inkling-2-mini-abliterated-q8-0",
)
INKLING_DEFAULT_MODEL_ID = "inkling-2-mini-iq4-nl"

# Thinking Machines Lab's official Inkling 2 Mini effort & sampling defaults.
INKLING_EFFORT_LEVELS: list[str] = ["minimal", "low", "medium", "high", "xhigh"]
INKLING_VALID_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
INKLING_DEFAULT_EFFORT = "high"
INKLING_TEMPERATURE = 1.0
INKLING_TOP_P = 1.0
INKLING_TOP_K = 0
INKLING_MIN_P = 0.0

MAX_CONSECUTIVE_VALIDATION_ERRORS = 4
MAX_CONSECUTIVE_LENGTH_RECOVERIES = 2
MAX_CONSECUTIVE_REPETITION_RECOVERIES = 2

# Strictly static, byte-immutable system prompt shared across every step and thread.
# Never interpolate timestamps, working directories, git state, or dynamic file trees here;
# workspace orientation is prepended once to the first user message instead.
STATIC_SYSTEM_PROMPT = (
    "You are Inkling, a local coding assistant working from the user's project directory.\n"
    "Guidelines:\n"
    "- Work autonomously until the request is genuinely complete. Never stop after merely announcing a plan.\n"
    "- The first user message includes a workspace snapshot (path, top-level files, git state, available tools); do not waste turns re-running pwd or ls to rediscover it.\n"
    "- Batch independent read-only tool calls (read_file, find_files, search_text, git_inspect, view_image) in parallel when useful.\n"
    "- Use write_file for new files or full rewrites (with append=true if building a very large file in parts), and targeted edit_file for surgical changes to existing files.\n"
    "- Verify changes meaningfully when appropriate (tests, syntax/lint checks, or rendering a UI/game screenshot and inspecting it with view_image).\n"
    "- Call ask_user only when blocked on an actual product decision or missing requirement.\n"
    "- Never fabricate file contents, command outputs, or test results. Report concisely what you created or changed and what you verified."
)

_STATIC_TOOLS_JSON = canonical_tool_schemas_json()
_STATIC_TOOLS_TOKENS = estimate_text_tokens(_STATIC_TOOLS_JSON)

_DETECTED_TOOLS_PROBE: tuple[str, ...] = (
    "git",
    "node",
    "npm",
    "python3",
    "pytest",
    "ruff",
    "rg",
    "cargo",
    "go",
    "chromium",
    "google-chrome",
)


def compute_static_prefix_digest(
    system_prompt: str = STATIC_SYSTEM_PROMPT,
    tools_json: str = _STATIC_TOOLS_JSON,
) -> str:
    """Return the SHA-256 digest of the immutable system prompt + tool schema prefix."""
    hasher = hashlib.sha256()
    hasher.update(system_prompt.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(tools_json.encode("utf-8"))
    return hasher.hexdigest()


STATIC_PREFIX_DIGEST = compute_static_prefix_digest()


def build_workspace_context(working_dir: str | Path) -> str:
    """Build a compact Turn-1 workspace snapshot placed in the first user message.

    Keeping this in `messages[1]` preserves `STATIC_PREFIX_DIGEST` across every thread
    while eliminating redundant Turn-1 `pwd`/`ls`/`which` orientation commands.
    """
    root = Path(working_dir).resolve()
    entries: list[str] = []
    truncated = False
    try:
        for child in sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
            if child.name in IGNORED_DIRS:
                continue
            label = f"{child.name}/" if child.is_dir() else child.name
            entries.append(label)
            if len(entries) >= 40:
                truncated = True
                break
    except OSError:
        entries = []

    if not entries:
        listing = "(empty directory)"
    else:
        listing = ", ".join(entries) + (" ..." if truncated else "")

    git_summary = "not a git repository"
    if (root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "status", "--short", "--branch"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                branch = lines[0].removeprefix("## ").strip() if lines else "detached"
                dirty = max(0, len(lines) - 1)
                git_summary = (
                    f"{branch} ({dirty} changed)" if dirty else f"{branch} (clean)"
                )
        except (OSError, subprocess.SubprocessError):
            git_summary = "git repository"

    available_tools = [name for name in _DETECTED_TOOLS_PROBE if shutil.which(name)]
    tools_line = (
        ", ".join(available_tools) if available_tools else "standard POSIX shell"
    )

    return (
        "<workspace_context>\n"
        f"working_dir: {root}\n"
        f"os: {platform.system().lower()}\n"
        f"top_level: {listing}\n"
        f"git: {git_summary}\n"
        f"available_cli: {tools_line}\n"
        "</workspace_context>"
    )


def _companion_base_model_id(selected_model_id: str | None) -> str:
    """Map any Inkling 2 Mini checkpoint ID to its same-precision base checkpoint ID."""
    if selected_model_id in ("inkling-2-mini-q8-0", "inkling-2-mini-abliterated-q8-0"):
        return "inkling-2-mini-q8-0"
    return "inkling-2-mini-iq4-nl"


def _select_base_checkpoint(catalog: HikariModels) -> Checkpoint | None:
    preferred_id = _companion_base_model_id(catalog.selected_model_id)
    by_id = {item.id: item for item in catalog.models}
    if preferred_id in by_id:
        return by_id[preferred_id]
    for candidate_id in INKLING_BASE_MODELS:
        if candidate_id in by_id:
            return by_id[candidate_id]
    return None


def _select_inkling_checkpoint(catalog: HikariModels) -> Checkpoint | None:
    """Select the ready Inkling 2 Mini checkpoint on Kadan Server.

    Prefers a downloaded base checkpoint when present so coding runs use base weights,
    and otherwise falls back to Kadan Server's active Inkling 2 Mini LLM checkpoint so
    Inkling works out of the box against whatever variant the server is serving.
    """
    base_ckpt = _select_base_checkpoint(catalog)
    if (
        base_ckpt is not None
        and base_ckpt.inference_available
        and base_ckpt.status == "complete"
    ):
        return base_ckpt
    if catalog.selected_model_id:
        selected = next(
            (item for item in catalog.models if item.id == catalog.selected_model_id),
            None,
        )
        if selected is not None and (
            selected.kind == "llm" or selected.id.startswith("inkling-2-mini-")
        ):
            if selected.inference_available and selected.status == "complete":
                return selected
            if base_ckpt is None:
                return selected
    llm_ckpt = next(
        (
            item
            for item in catalog.models
            if item.kind == "llm" or item.id.startswith("inkling-2-mini-")
        ),
        None,
    )
    return base_ckpt or llm_ckpt


def _checkpoint_weight_variant(model_id: str | None) -> Literal["base", "abliterated"]:
    if model_id in INKLING_ABLITERATED_MODELS:
        return "abliterated"
    return resolve_task_weight_variant(task_class="harness") or "base"


def _model_label(model_id: str) -> str:
    if model_id in ("inkling-2-mini-q8-0", "inkling-2-mini-abliterated-q8-0"):
        return "Inkling 2 Mini (Q8)"
    return "Inkling 2 Mini"


def _friendly_hikari_error(status_code: int, detail: str) -> str:
    """Translate Hikari HTTP/worker failures into plain-language actionable guidance."""
    lower = detail.lower()
    if (
        "not downloaded" in lower
        or ("missing" in lower and "checkpoint" in lower)
        or ("weight_variant" in lower and "download" in lower)
    ):
        return (
            "The standard Inkling 2 Mini model is not downloaded yet. "
            "Open Kadan Server, go to AI models, and download Chat & thinking to continue."
        )
    if "context" in lower and (
        "limit" in lower or "exceed" in lower or "fit" in lower or "too long" in lower
    ):
        return (
            "This conversation is too large for Inkling 2 Mini's current memory window. "
            "Try a shorter message, fewer attached images, or start a new Work thread."
        )
    if (
        "vram" in lower
        or "memory" in lower
        or "admission" in lower
        or "out of memory" in lower
        or status_code == 507
    ):
        return (
            "Not enough GPU or system memory is available to run Inkling 2 Mini right now. "
            "Wait for other local AI tasks to finish, then try again."
        )
    if status_code in (502, 503, 504):
        return (
            "Kadan's local AI service is temporarily unavailable. "
            "Check that Kadan Server is running and try again."
        )
    cleaned = detail.strip()
    if cleaned:
        return f"Inkling could not complete this step: {cleaned}"
    return f"Kadan's local AI service returned an error (HTTP {status_code})."


def _build_user_message(
    prompt: str,
    images: Sequence[str] | None = None,
    *,
    workspace_context: str | None = None,
) -> dict[str, Any]:
    text = f"{workspace_context}\n\n{prompt}" if workspace_context else prompt
    if not images:
        return {"role": "user", "content": text}
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for data_url in images:
        parts.append({"type": "image_url", "image_url": {"url": data_url}})
    return {"role": "user", "content": parts}


def _build_tool_message(
    call_id: str,
    tool_name: str,
    result: ToolExecutionResult,
) -> dict[str, Any]:
    if result.image_data_url:
        return {
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool_name,
            "content": [
                {"type": "text", "text": result.output},
                {"type": "image_url", "image_url": {"url": result.image_data_url}},
            ],
        }
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": tool_name,
        "content": result.output,
    }


def _compat_effort(effort: str) -> str:
    """Map extended Inkling effort levels to legacy Hikari API (`low`/`medium`/`high`)."""
    if effort in ("none", "minimal"):
        return "low"
    if effort in ("xhigh", "max"):
        return "high"
    return effort


def _wire_messages(
    messages: Sequence[dict[str, Any]], *, allow_tool_images: bool
) -> list[dict[str, Any]]:
    if allow_tool_images:
        return list(messages)
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "tool" and isinstance(msg.get("content"), list):
            text_parts = [
                str(part.get("text", ""))
                for part in msg["content"]
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            note = (
                " ".join(p for p in text_parts if p).strip()
                or "Image read by view_image."
            )
            cleaned.append(
                {
                    **msg,
                    "content": (
                        f"{note}\n(Note: Kadan Server needs an update to pass tool images "
                        "directly into vision; inspect via text/command checks instead.)"
                    ),
                }
            )
        else:
            cleaned.append(msg)
    return cleaned


@dataclass
class InklingSessionState:
    """Durable-in-process conversation state preserving exact prefix byte identity."""

    messages: list[dict[str, Any]] = field(
        default_factory=lambda: [{"role": "system", "content": STATIC_SYSTEM_PROMPT}]
    )
    static_prefix_digest: str = STATIC_PREFIX_DIGEST
    working_memory: WorkingMemoryTracker = field(default_factory=WorkingMemoryTracker)
    token_anchor: TokenAnchor = field(default_factory=TokenAnchor)
    approved_for_session: bool = False
    recent_steps: list[StepRecord] = field(default_factory=list)
    hydrated: bool = False
    workspace_context_injected: bool = False
    server_supports_include_reasoning: bool = True
    server_supports_extended_effort: bool = True
    server_supports_tool_images: bool = True


class InklingHarnessSession(HarnessSession):
    """Live local coding session running Inkling 2 Mini directly on Hikari."""

    supports_images: bool = True

    def __init__(
        self,
        config: SessionConfig,
        services: LocalServices,
        *,
        state: InklingSessionState | None = None,
        context_limit: int | None = None,
        toolset: InklingToolset | None = None,
        max_steps: int | None = None,
    ):
        self.config = config
        self.services = services
        self._state = state if state is not None else InklingSessionState()
        self._context_limit_override = context_limit
        self._weight_variant: Literal["base", "abliterated"] = (
            _checkpoint_weight_variant(config.model)
        )
        self._toolset = toolset or InklingToolset(config.working_dir)
        self._max_steps = max_steps
        self._session_id = config.harness_session_id or f"inkling:{config.thread_id}"
        self._interrupted = asyncio.Event()
        self._steer_queue: list[str] = []
        self._pending_waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pending_responses: dict[str, dict[str, Any]] = {}

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def state(self) -> InklingSessionState:
        return self._state

    async def steer(self, prompt: str) -> bool:
        cleaned = prompt.strip()
        if not cleaned or self._interrupted.is_set():
            return False
        self._steer_queue.append(cleaned)
        return True

    async def interrupt(self) -> None:
        self._interrupted.set()
        for fut in list(self._pending_waiters.values()):
            if not fut.done():
                fut.cancel()
        await self._toolset.cancel_running()

    async def respond_pending(self, request_id: str, response: dict[str, Any]) -> None:
        payload = dict(response)
        fut = self._pending_waiters.get(request_id)
        if fut is not None and not fut.done():
            fut.set_result(payload)
        else:
            self._pending_responses[request_id] = payload

    async def close(self) -> None:
        await self._toolset.cancel_running()
        for fut in list(self._pending_waiters.values()):
            if not fut.done():
                fut.cancel()
        self._pending_waiters.clear()
        self._pending_responses.clear()

    async def _resolve_context_limit(self) -> int:
        try:
            raw = await self.services.json_request("Hikari", "GET", "/v1/models")
            catalog = HikariModels.model_validate(raw)
            ckpt = _select_inkling_checkpoint(catalog)
            if ckpt is not None:
                self._weight_variant = _checkpoint_weight_variant(ckpt.id)
                if self._context_limit_override is None:
                    return clamp_context_limit(
                        ckpt.context_limit or ckpt.architecture_context_limit
                    )
        except (ServiceError, ValidationError, httpx.HTTPError):
            logger.debug("Falling back to default Inkling context limit", exc_info=True)
        if self._context_limit_override is not None:
            return clamp_context_limit(self._context_limit_override)
        return DEFAULT_CONTEXT_LIMIT

    async def _hydrate_from_activity_if_needed(self) -> None:
        """Restore prior turns (including native tool history) from Tsuchi after a restart."""
        if self._state.hydrated or len(self._state.messages) > 1:
            self._state.hydrated = True
            return
        self._state.hydrated = True
        if not self.config.harness_session_id:
            return
        try:
            items = await self.services.work.list_activity(
                self.config.thread_id, limit=300
            )
        except (ServiceError, ValidationError, httpx.HTTPError):
            return

        native_tools = set(INKLING_TOOL_NAMES)
        reconstructed: list[dict[str, Any]] = []
        pending_assistant_text: list[str] = []
        pending_tool_calls: list[dict[str, Any]] = []
        pending_call_ids: set[str] = set()
        foreign_notes: list[str] = []

        def flush_assistant_if_needed() -> None:
            nonlocal pending_assistant_text, pending_tool_calls
            text = "".join(pending_assistant_text).strip()
            if foreign_notes:
                note_block = "\n".join(foreign_notes)
                text = f"{text}\n{note_block}".strip() if text else note_block
                foreign_notes.clear()
            if not text and not pending_tool_calls:
                return
            msg: dict[str, Any] = {"role": "assistant", "content": text}
            if pending_tool_calls:
                msg["tool_calls"] = list(pending_tool_calls)
            reconstructed.append(msg)
            pending_assistant_text = []
            pending_tool_calls = []

        # Drop trailing user_message logged by WorkRunner for the incoming run.
        trimmed_items = list(items)
        while trimmed_items and trimmed_items[-1].kind == "user_message":
            trimmed_items.pop()
            break

        for item in trimmed_items:
            if item.kind == "user_message" and item.text.strip():
                flush_assistant_if_needed()
                pending_call_ids.clear()
                if reconstructed and reconstructed[-1]["role"] == "user":
                    # Avoid adjacent user messages (e.g. after switching from a cancelled harness).
                    reconstructed[-1]["content"] = (
                        str(reconstructed[-1]["content"]) + "\n\n" + item.text
                    )
                else:
                    reconstructed.append({"role": "user", "content": item.text})
            elif item.kind == "assistant_message" and item.text.strip():
                if pending_tool_calls:
                    flush_assistant_if_needed()
                pending_assistant_text.append(item.text)
            elif item.kind == "tool_call":
                tool_name = str(item.data.get("tool_name") or "")
                call_id = str(item.data.get("call_id") or "")
                args = item.data.get("arguments")
                if tool_name in native_tools and call_id and isinstance(args, dict):
                    pending_tool_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": tool_name, "arguments": args},
                        }
                    )
                    pending_call_ids.add(call_id)
                elif tool_name:
                    foreign_notes.append(
                        f"[Earlier assistant ran `{tool_name}`: {json.dumps(args, ensure_ascii=False)[:200] if args else item.text[:200]}]"
                    )
            elif item.kind == "tool_result":
                call_id = str(item.data.get("call_id") or "")
                tool_name = str(item.data.get("tool_name") or "")
                if call_id and call_id in pending_call_ids:
                    flush_assistant_if_needed()
                    reconstructed.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": tool_name or "tool",
                            "content": item.text[:4000] or "(no output)",
                        }
                    )
                    pending_call_ids.discard(call_id)
                elif item.text.strip():
                    foreign_notes.append(f"[Earlier result: {item.text[:300]}]")
            elif item.kind == "file_change" and item.data.get("file_path"):
                self._state.working_memory.record_file_change(
                    str(item.data["file_path"]),
                    str(item.data.get("change_type", "modified")),
                )

        flush_assistant_if_needed()
        # Drop any trailing assistant message with unanswered tool_calls to keep wire history valid.
        if (
            reconstructed
            and reconstructed[-1].get("role") == "assistant"
            and reconstructed[-1].get("tool_calls")
        ):
            reconstructed[-1] = {
                "role": "assistant",
                "content": str(
                    reconstructed[-1].get("content") or "(interrupted step)"
                ),
            }

        if reconstructed:
            self._state.messages.extend(reconstructed)
            self._state.token_anchor.reset()
            first_user = next(
                (m["content"] for m in reconstructed if m["role"] == "user"), ""
            )
            if isinstance(first_user, str):
                self._state.working_memory.record_goal_if_empty(first_user)

    def _assert_prefix_invariant(self) -> None:
        if (
            not self._state.messages
            or self._state.messages[0].get("role") != "system"
            or compute_static_prefix_digest(
                str(self._state.messages[0].get("content", "")),
                _STATIC_TOOLS_JSON,
            )
            != self._state.static_prefix_digest
        ):
            raise HarnessError(
                "Internal error: Inkling static prefix invariant was violated."
            )

    def _reasoning_effort(self) -> str:
        raw = self.config.model_options.get(
            "reasoning_effort"
        ) or self.config.model_options.get("effort")
        if isinstance(raw, str) and raw.strip() in INKLING_VALID_EFFORTS:
            return raw.strip()
        return INKLING_DEFAULT_EFFORT

    async def _compact_history(self, context_limit: int) -> tuple[bool, dict[str, Any]]:
        """Explicitly compact older turns into structured working memory."""
        before_tokens = compute_budget_snapshot(
            self._state.messages,
            context_limit=context_limit,
            tools_tokens=_STATIC_TOOLS_TOKENS,
            anchor=self._state.token_anchor,
        ).prompt_tokens

        system_msg, to_compact, recent_tail = partition_messages_for_compaction(
            self._state.messages
        )
        if not to_compact:
            system_msg, to_compact, recent_tail = partition_messages_for_compaction(
                self._state.messages, keep_tail_groups=1
            )
        if not to_compact:
            return False, {
                "before_tokens": before_tokens,
                "after_tokens": before_tokens,
            }

        summary: str | None = None
        try:
            summary = await self._run_compaction_completion(to_compact)
        except (HarnessError, ServiceError, httpx.HTTPError, ValueError) as exc:
            logger.info(
                "Inkling LLM compaction fell back to deterministic summary: %s", exc
            )
        if not summary:
            summary = self._state.working_memory.format_deterministic_summary(
                to_compact
            )

        rebuilt = rebuild_compacted_messages(system_msg, summary, recent_tail)
        after_tokens = compute_budget_snapshot(
            rebuilt,
            context_limit=context_limit,
            tools_tokens=_STATIC_TOOLS_TOKENS,
        ).prompt_tokens
        if after_tokens >= before_tokens:
            return False, {
                "before_tokens": before_tokens,
                "after_tokens": before_tokens,
            }

        self._state.working_memory.last_summary = summary
        self._state.working_memory.compaction_count += 1
        self._state.messages = rebuilt
        self._state.token_anchor.reset()
        self._assert_prefix_invariant()

        return True, {
            "compaction_count": self._state.working_memory.compaction_count,
            "compacted_messages": len(to_compact),
            "before_tokens": before_tokens,
            "after_tokens": after_tokens,
            "static_prefix_preserved": True,
        }

    async def _run_compaction_completion(
        self, dropped_messages: Sequence[dict[str, Any]]
    ) -> str:
        weight_variant = self._weight_variant
        payload: dict[str, Any] = {
            "messages": self._state.working_memory.build_compaction_messages(
                dropped_messages
            ),
            "stream": False,
            "weight_variant": weight_variant,
            "reuse_prefix": False,
            "priority": self.config.priority,
            "reasoning_effort": "low",
            "temperature": INKLING_TEMPERATURE,
            "top_p": INKLING_TOP_P,
            "top_k": INKLING_TOP_K,
            "min_p": INKLING_MIN_P,
        }
        response = await self.services.client.post(
            self.services.settings.hikari_url.rstrip("/") + "/v1/chat/completions",
            json=payload,
            headers=self.services.auth_headers() or None,
            timeout=INFERENCE_TIMEOUT,
        )
        if not response.is_success:
            raise HarnessError(f"Compaction failed (HTTP {response.status_code}).")
        data = response.json()
        choices = data.get("choices") or []
        if choices:
            text = str(choices[0].get("message", {}).get("content", "")).strip()
            if text:
                return text
        return ""

    async def _stream_hikari_step(
        self,
        *,
        budget: BudgetSnapshot,
    ) -> AsyncIterator[NormalizedEvent | dict[str, Any]]:
        """Stream one uncapped Inkling 2 Mini step from Hikari `/v1/chat/completions`.

        Yields `NormalizedEvent(kind="reasoning_delta")` and `NormalizedEvent(kind="text_delta")`
        live as tokens arrive, and finishes by yielding `{"_step_result": ...}` with text,
        reasoning_content, tool_calls, finish_reason, repetition flag, and full telemetry.
        """
        weight_variant = self._weight_variant
        raw_effort = self._reasoning_effort()
        adapter_routing: dict[str, Any] = {}
        if self.config.agent_key:
            from ..runner.deep_dreaming import resolve_active_adapter_routing

            adapter_routing = await resolve_active_adapter_routing(
                self.services, self.config.agent_key, domain="harness"
            )

        def _build_payload() -> dict[str, Any]:
            eff = (
                raw_effort
                if self._state.server_supports_extended_effort
                else _compat_effort(raw_effort)
            )
            # Omit `max_tokens` and `reasoning_tokens` so Hikari grants the exact remaining
            # context (`capacity - prompt_tokens`) and Inkling self-regulates via effort.
            body: dict[str, Any] = {
                "messages": _wire_messages(
                    self._state.messages,
                    allow_tool_images=self._state.server_supports_tool_images,
                ),
                "tools": list(INKLING_TOOL_SCHEMAS),
                "stream": True,
                "weight_variant": weight_variant,
                "conversation_id": self._session_id,
                "reuse_prefix": True,
                "priority": self.config.priority,
                "reasoning_effort": eff,
                "temperature": INKLING_TEMPERATURE,
                "top_p": INKLING_TOP_P,
                "top_k": INKLING_TOP_K,
                "min_p": INKLING_MIN_P,
            }
            if adapter_routing:
                body["task_class"] = "harness"
                body.update(adapter_routing)
            if self._state.server_supports_include_reasoning:
                body["include_reasoning"] = True
            return body

        effort = (
            raw_effort
            if self._state.server_supports_extended_effort
            else _compat_effort(raw_effort)
        )
        started = time.monotonic()
        first_token_ms: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        raw_calls: list[dict[str, Any]] = []
        parsed_calls: list[dict[str, Any]] = []
        finish_reason: str | None = None
        cache_info: dict[str, Any] | None = None
        timing_info: dict[str, Any] = {}
        done = False
        repetition_reason: str | None = None
        reasoning_watchdog = StreamRepetitionWatchdog()
        text_watchdog = StreamRepetitionWatchdog()

        try:
            for _attempt in range(3):
                payload = _build_payload()
                effort = str(payload["reasoning_effort"])
                retry_compat = False
                async with self.services.client.stream(
                    "POST",
                    self.services.settings.hikari_url.rstrip("/")
                    + "/v1/chat/completions",
                    json=payload,
                    headers=self.services.auth_headers() or None,
                    timeout=INFERENCE_TIMEOUT,
                ) as response:
                    if not response.is_success:
                        body_text = (await response.aread()).decode(
                            "utf-8", errors="replace"
                        )
                        if response.status_code == 422:
                            lower_body = body_text.lower()
                            if (
                                self._state.server_supports_include_reasoning
                                and "include_reasoning" in lower_body
                            ):
                                self._state.server_supports_include_reasoning = False
                                retry_compat = True
                            if (
                                self._state.server_supports_extended_effort
                                and "reasoning_effort" in lower_body
                            ):
                                self._state.server_supports_extended_effort = False
                                retry_compat = True
                            if (
                                self._state.server_supports_tool_images
                                and "only supported on user messages" in lower_body
                            ):
                                self._state.server_supports_tool_images = False
                                retry_compat = True
                            if retry_compat:
                                continue
                        detail = body_text
                        with suppress(ValueError):
                            parsed_err = json.loads(body_text)
                            if isinstance(parsed_err, dict) and isinstance(
                                parsed_err.get("detail"), str
                            ):
                                detail = parsed_err["detail"]
                        raise HarnessError(
                            _friendly_hikari_error(response.status_code, detail)
                        )

                    content_type = response.headers.get("content-type", "")
                    if not content_type.startswith("text/event-stream"):
                        raise HarnessError(
                            "Kadan's local AI service did not return a valid chat stream."
                        )

                    async for data in stream_data(response.aiter_lines()):
                        if self._interrupted.is_set():
                            break
                        if data == "[DONE]":
                            done = True
                            break
                        try:
                            chunk = json.loads(data, object_pairs_hook=unique_fields)
                        except ValueError as exc:
                            raise HarnessError(
                                "Inkling returned malformed stream data."
                            ) from exc
                        if not isinstance(chunk, dict):
                            raise HarnessError(
                                "Inkling returned an invalid stream frame."
                            )
                        if "error" in chunk:
                            err_obj = chunk["error"]
                            msg = (
                                err_obj.get("message", str(err_obj))
                                if isinstance(err_obj, dict)
                                else str(err_obj)
                            )
                            code = (
                                int(err_obj.get("code", 502))
                                if isinstance(err_obj, dict)
                                and isinstance(err_obj.get("code"), int)
                                else 502
                            )
                            raise HarnessError(_friendly_hikari_error(code, msg))

                        if isinstance(chunk.get("cache"), dict):
                            cache_info = dict(chunk["cache"])
                        if isinstance(chunk.get("timing"), dict):
                            timing_info.update(chunk["timing"])

                        choices = chunk.get("choices")
                        if not isinstance(choices, list) or len(choices) != 1:
                            raise HarnessError(
                                "Inkling returned an unexpected stream choice."
                            )
                        choice = choices[0]
                        delta = choice.get("delta") or {}

                        reasoning_piece = delta.get("reasoning_content", "")
                        if reasoning_piece:
                            if first_token_ms is None:
                                first_token_ms = (time.monotonic() - started) * 1000.0
                            reasoning_parts.append(reasoning_piece)
                            yield NormalizedEvent(
                                kind="reasoning_delta", text=reasoning_piece
                            )
                            loop_hit = reasoning_watchdog.feed(reasoning_piece)
                            if loop_hit is not None:
                                repetition_reason = loop_hit
                                break

                        text = delta.get("content", "")
                        reason = choice.get("finish_reason")
                        if text:
                            if first_token_ms is None:
                                first_token_ms = (time.monotonic() - started) * 1000.0
                            content_parts.append(text)
                            if not raw_calls:
                                yield NormalizedEvent(kind="text_delta", text=text)
                            loop_hit = text_watchdog.feed(text)
                            if loop_hit is not None:
                                repetition_reason = loop_hit
                                break

                        if delta.get("tool_calls"):
                            if first_token_ms is None:
                                first_token_ms = (time.monotonic() - started) * 1000.0
                            for item in delta["tool_calls"]:
                                raw_calls.append(item)
                                try:
                                    parsed_calls.append(
                                        parse_call(item, len(parsed_calls))
                                    )
                                except ServiceError:
                                    fn = (
                                        item.get("function")
                                        if isinstance(item, dict)
                                        else {}
                                    )
                                    parsed_calls.append(
                                        {
                                            "id": str(
                                                item.get("id")
                                                or f"call_{len(parsed_calls)}"
                                            ),
                                            "name": str(fn.get("name", ""))
                                            if isinstance(fn, dict)
                                            else "",
                                            "args": fn.get("arguments", "")
                                            if isinstance(fn, dict)
                                            else "",
                                            "_parse_error": True,
                                        }
                                    )
                        if reason is not None:
                            finish_reason = str(reason)
                    break
        except httpx.RequestError as exc:
            raise HarnessError(
                "Lost connection to Kadan's local AI service. Check that Kadan Server is running.",
                retryable=True,
            ) from exc

        if (
            not self._interrupted.is_set()
            and repetition_reason is None
            and (not done or finish_reason is None)
        ):
            raise HarnessError(
                "Inkling stopped before finishing its response. You can retry the message.",
                retryable=True,
            )

        duration_ms = (time.monotonic() - started) * 1000.0
        telemetry: dict[str, Any] = {
            "weight_variant": weight_variant,
            "priority": self.config.priority,
            "reasoning_effort": effort,
            "finish_reason": "repetition_abort" if repetition_reason else finish_reason,
            "static_prefix_sha256": self._state.static_prefix_digest[:12],
            "duration_ms": round(duration_ms, 1),
            "prompt_tokens": budget.prompt_tokens,
            "context_limit": budget.context_limit,
        }
        if first_token_ms is not None:
            telemetry["ttft_ms"] = round(first_token_ms, 1)
        if cache_info is not None:
            telemetry["cache_hit"] = bool(cache_info.get("hit", False))
            if "reason" in cache_info:
                telemetry["cache_reason"] = cache_info["reason"]
            if "reused_tokens" in cache_info:
                telemetry["reused_tokens"] = cache_info["reused_tokens"]
            if "stored_tokens" in cache_info:
                telemetry["stored_tokens"] = cache_info["stored_tokens"]
        for key in (
            "weight_swap_ms",
            "prefill_ms",
            "cache_restore_ms",
            "image_encode_ms",
            "reasoning_ms",
            "thinking_tokens",
            "decode_tokens_per_second",
            "prefill_tokens",
            "output_tokens",
        ):
            if key in timing_info and timing_info[key] is not None:
                telemetry[key] = timing_info[key]

        yield {
            "_step_result": {
                "text": "".join(content_parts),
                "reasoning_content": "".join(reasoning_parts),
                "tool_calls": parsed_calls,
                "finish_reason": finish_reason,
                "repetition_reason": repetition_reason,
                "telemetry": telemetry,
            }
        }

    async def _wait_for_pending(self, request_id: str) -> dict[str, Any] | None:
        if request_id in self._pending_responses:
            return self._pending_responses.pop(request_id)
        if self._interrupted.is_set():
            return None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_waiters[request_id] = fut
        try:
            return await fut
        except asyncio.CancelledError:
            return None
        finally:
            self._pending_waiters.pop(request_id, None)

    def _update_token_anchor(self, telemetry: dict[str, Any]) -> None:
        stored = telemetry.get("stored_tokens")
        if isinstance(stored, int) and stored > 0:
            self._state.token_anchor.update(
                known_tokens=stored, message_count=len(self._state.messages)
            )
            return
        reused = telemetry.get("reused_tokens")
        prefill = telemetry.get("prefill_tokens")
        output = telemetry.get("output_tokens")
        if isinstance(prefill, int) and isinstance(output, int):
            total = (reused if isinstance(reused, int) else 0) + prefill + output
            if total > 0:
                self._state.token_anchor.update(
                    known_tokens=total, message_count=len(self._state.messages)
                )

    async def _ensure_context_headroom(
        self, context_limit: int, *, force: bool = False
    ) -> tuple[BudgetSnapshot, list[NormalizedEvent]]:
        """Run Tier-1 zero-LLM pruning and, if needed, Tier-2 structured compaction."""
        events: list[NormalizedEvent] = []
        budget = compute_budget_snapshot(
            self._state.messages,
            context_limit=context_limit,
            tools_tokens=_STATIC_TOOLS_TOKENS,
            reserved_output_tokens=DEFAULT_OUTPUT_RESERVE_TOKENS,
            anchor=self._state.token_anchor,
        )
        if force or budget.needs_prune:
            pruned, prune_meta = prune_history_for_headroom(
                self._state.messages,
                context_limit=context_limit,
                tools_tokens=_STATIC_TOOLS_TOKENS,
                force=force,
            )
            if prune_meta.get("changed"):
                self._state.messages = pruned
                self._state.token_anchor.reset()
                self._assert_prefix_invariant()
                budget = compute_budget_snapshot(
                    self._state.messages,
                    context_limit=context_limit,
                    tools_tokens=_STATIC_TOOLS_TOKENS,
                    reserved_output_tokens=DEFAULT_OUTPUT_RESERVE_TOKENS,
                )
                events.append(
                    NormalizedEvent(
                        kind="status",
                        text="",
                        raw={"compaction": {"tier": "prune", **prune_meta}},
                    )
                )
        if force or budget.needs_compaction:
            compacted, comp_meta = await self._compact_history(context_limit)
            if compacted:
                budget = compute_budget_snapshot(
                    self._state.messages,
                    context_limit=context_limit,
                    tools_tokens=_STATIC_TOOLS_TOKENS,
                    reserved_output_tokens=DEFAULT_OUTPUT_RESERVE_TOKENS,
                )
                events.append(
                    NormalizedEvent(
                        kind="status",
                        text="Summarized earlier work to free up memory.",
                        raw={"compaction": {"tier": "summary", **comp_meta}},
                    )
                )
        return budget, events

    async def start_turn(
        self,
        prompt: str,
        *,
        images: Sequence[str] | None = None,
    ) -> AsyncIterator[NormalizedEvent]:
        yield NormalizedEvent(kind="session_started", session_id=self._session_id)

        await self._hydrate_from_activity_if_needed()
        context_limit = await self._resolve_context_limit()

        self._state.working_memory.record_goal_if_empty(prompt)
        workspace_ctx: str | None = None
        if not self._state.workspace_context_injected:
            workspace_ctx = await asyncio.to_thread(
                build_workspace_context, self.config.working_dir
            )
            self._state.workspace_context_injected = True
        self._state.messages.append(
            _build_user_message(prompt, images, workspace_context=workspace_ctx)
        )

        consecutive_validation_errors = 0
        consecutive_length_recoveries = 0
        consecutive_repetition_recoveries = 0
        nudges_since_progress = 0
        final_text = ""
        step = 0

        while self._max_steps is None or step < self._max_steps:
            step += 1
            if self._interrupted.is_set():
                yield NormalizedEvent(
                    kind="turn_completed",
                    text=final_text,
                    terminal_status="interrupted",
                )
                return

            # Drain any live steering updates strictly at the tail of history.
            if self._steer_queue:
                updates = list(self._steer_queue)
                self._steer_queue.clear()
                for update in updates:
                    self._state.messages.append(
                        {"role": "user", "content": f"[User update]: {update}"}
                    )

            self._assert_prefix_invariant()

            budget, budget_events = await self._ensure_context_headroom(context_limit)
            for ev in budget_events:
                yield ev

            if budget.exceeds_limit:
                raise HarnessError(
                    f"This request (~{budget.prompt_tokens:,} tokens) exceeds Inkling 2 Mini's "
                    f"active {budget.context_limit:,}-token memory limit even after compaction. "
                    "Shorten the message, remove large images, or start a new Work thread."
                )

            step_result: dict[str, Any] | None = None
            async for item in self._stream_hikari_step(budget=budget):
                if isinstance(item, NormalizedEvent):
                    yield item
                else:
                    step_result = item["_step_result"]

            if self._interrupted.is_set():
                yield NormalizedEvent(
                    kind="turn_completed",
                    text=final_text,
                    terminal_status="interrupted",
                )
                return

            assert step_result is not None
            step_text: str = step_result["text"]
            step_reasoning: str = step_result["reasoning_content"]
            tool_calls: list[dict[str, Any]] = step_result["tool_calls"]
            finish_reason: str | None = step_result["finish_reason"]
            repetition_reason: str | None = step_result["repetition_reason"]
            telemetry: dict[str, Any] = step_result["telemetry"]

            yield NormalizedEvent(
                kind="status",
                text="",
                raw={"telemetry": telemetry},
            )

            # 1. Real-time degenerate stream repetition recovery.
            if repetition_reason is not None:
                consecutive_repetition_recoveries += 1
                if (
                    consecutive_repetition_recoveries
                    > MAX_CONSECUTIVE_REPETITION_RECOVERIES
                ):
                    raise HarnessError(
                        "Inkling entered a repetitive generation loop and stopped cleanly. "
                        "Send a follow-up message or try a different reasoning level."
                    )
                self._state.messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[System recovery]: Your previous generation was interrupted because it "
                            f"entered a repetition loop ({repetition_reason}). Stop repeating yourself "
                            "and immediately take the next concrete action (e.g. write_file, edit_file, "
                            "or give a concise final answer)."
                        ),
                    }
                )
                self._state.token_anchor.reset()
                yield NormalizedEvent(
                    kind="status",
                    text="Adjusted approach after repeating output.",
                    raw={"guardrail": {"kind": "repetition_recovery"}},
                )
                continue

            consecutive_repetition_recoveries = 0

            # 2. Never silently treat a context/length cutoff as a completed turn!
            if finish_reason == "length" and not tool_calls:
                consecutive_length_recoveries += 1
                if consecutive_length_recoveries > MAX_CONSECUTIVE_LENGTH_RECOVERIES:
                    raise HarnessError(
                        "Inkling hit the active context limit before completing this step, "
                        "so its unfinished response could not be applied. "
                        "Increase the context limit in Kadan Server or ask Inkling to work in smaller chunks."
                    )
                if step_text.strip():
                    self._state.messages.append(
                        {"role": "assistant", "content": step_text}
                    )
                if budget.utilization >= 0.50:
                    _, recovery_events = await self._ensure_context_headroom(
                        context_limit, force=True
                    )
                    for ev in recovery_events:
                        yield ev
                self._state.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[System recovery]: Your previous response reached the active context limit "
                            "before finishing, so any incomplete tool call was discarded and NO file was "
                            "written in that step. Continue immediately: write the file now (or split a "
                            "very large file across write_file followed by write_file with append=true)."
                        ),
                    }
                )
                self._state.token_anchor.reset()
                yield NormalizedEvent(
                    kind="status",
                    text="Response ran long — continuing in smaller steps.",
                    raw={"guardrail": {"kind": "length_recovery"}},
                )
                continue

            consecutive_length_recoveries = 0

            # 3. Clean completion (no tool calls, finish_reason != "length").
            if not tool_calls:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": step_text,
                }
                if step_reasoning:
                    assistant_msg["reasoning_content"] = step_reasoning
                self._state.messages.append(assistant_msg)
                self._update_token_anchor(telemetry)
                final_text = step_text
                yield NormalizedEvent(
                    kind="turn_completed",
                    text=final_text,
                    terminal_status="completed",
                    raw={"telemetry": telemetry},
                )
                return

            # 4. Append the assistant tool-call turn WITH interleaved reasoning_content
            # so Inkling retains its design plan AND Hikari hits `will_live_hit` KV reuse.
            wire_calls = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": (
                            call["args"]
                            if isinstance(call["args"], dict)
                            else {"_raw": str(call["args"])}
                        ),
                    },
                }
                for call in tool_calls
            ]
            assistant_turn: dict[str, Any] = {
                "role": "assistant",
                "content": step_text,
                "tool_calls": wire_calls,
            }
            if step_reasoning:
                assistant_turn["reasoning_content"] = step_reasoning
            self._state.messages.append(assistant_turn)
            self._update_token_anchor(telemetry)

            # Pre-validate all tool calls in the batch and emit tool_call events.
            validated_batch: list[
                tuple[dict[str, Any], Any, dict[str, Any] | None]
            ] = []
            for call in tool_calls:
                call_id = str(call["id"])
                tool_name = str(call["name"])
                raw_args = call["args"]
                yield NormalizedEvent(
                    kind="tool_call",
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=raw_args
                    if isinstance(raw_args, dict)
                    else {"raw": str(raw_args)},
                    text=json.dumps(raw_args, ensure_ascii=False)[:1500]
                    if isinstance(raw_args, dict)
                    else str(raw_args)[:1500],
                )
                validated, err_payload = validate_tool_arguments(tool_name, raw_args)
                validated_batch.append((call, validated, err_payload))

            # Fast path: execute pure read-only batches concurrently while preserving order.
            all_parallel_readonly = len(validated_batch) > 1 and all(
                err is None and val is not None and str(call["name"]) in READ_ONLY_TOOLS
                for call, val, err in validated_batch
            )
            if all_parallel_readonly:
                consecutive_validation_errors = 0
                results = await asyncio.gather(
                    *(
                        self._toolset.execute(str(call["name"]), val)
                        for call, val, _ in validated_batch
                    )
                )
                for (call, val, _), result in zip(validated_batch, results):
                    call_id = str(call["id"])
                    tool_name = str(call["name"])
                    self._state.messages.append(
                        _build_tool_message(call_id, tool_name, result)
                    )
                    if result.is_error:
                        self._state.working_memory.record_blocker(
                            f"{tool_name}: {result.output[:180]}"
                        )
                    else:
                        self._state.working_memory.clear_blockers()
                        nudges_since_progress = 0
                    sig_args = json.dumps(
                        val.model_dump(mode="json"),
                        sort_keys=True,
                        ensure_ascii=False,
                    )[:120]
                    self._state.recent_steps.append(
                        StepRecord(
                            tool_name=tool_name,
                            signature=f"{tool_name}:{sig_args}:{result.is_error}",
                            is_error=result.is_error,
                            summary=f"{sig_args} -> {result.output[:120]}",
                        )
                    )
                    self._state.recent_steps = self._state.recent_steps[-16:]
                    yield NormalizedEvent(
                        kind="tool_result",
                        call_id=call_id,
                        tool_name=tool_name,
                        text=result.output,
                        is_error=result.is_error,
                    )
            else:
                # Execute mixed/mutating tool calls sequentially in strict tool_call_id order.
                for call, validated, err_payload in validated_batch:
                    call_id = str(call["id"])
                    tool_name = str(call["name"])

                    if err_payload is not None or validated is None:
                        consecutive_validation_errors += 1
                        err_text = json.dumps(err_payload, ensure_ascii=False)
                        self._state.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "name": tool_name or "invalid_tool",
                                "content": err_text,
                            }
                        )
                        self._state.recent_steps.append(
                            StepRecord(
                                tool_name=tool_name,
                                signature=f"invalid:{tool_name}:{json.dumps(err_payload, sort_keys=True)[:120]}",
                                is_error=True,
                                summary=f"invalid arguments: {err_text[:180]}",
                            )
                        )
                        yield NormalizedEvent(
                            kind="tool_result",
                            call_id=call_id,
                            tool_name=tool_name,
                            text=err_text,
                            is_error=True,
                        )
                        if (
                            consecutive_validation_errors
                            >= MAX_CONSECUTIVE_VALIDATION_ERRORS
                        ):
                            raise HarnessError(
                                "Inkling repeatedly produced invalid tool arguments and stopped to avoid looping."
                            )
                        continue

                    consecutive_validation_errors = 0

                    # Collaborative ask_user tool pauses the thread with a pending_question card.
                    if tool_name == "ask_user":
                        assert isinstance(validated, AskUserArgs)
                        req_id = f"inkling-q-{step}-{call_id}"
                        options_payload = [
                            {"label": opt, "value": opt} for opt in validated.options
                        ]
                        yield NormalizedEvent(
                            kind="pending_question",
                            request_id=req_id,
                            title=validated.title,
                            text=validated.question,
                            tool_name="ask_user",
                            options=options_payload,
                        )
                        answer = await self._wait_for_pending(req_id)
                        if answer is None or self._interrupted.is_set():
                            yield NormalizedEvent(
                                kind="turn_completed",
                                text=final_text,
                                terminal_status="interrupted",
                            )
                            return
                        answer_text = str(
                            answer.get("answer")
                            or answer.get("text")
                            or json.dumps(answer, ensure_ascii=False)
                        )
                        self._state.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "name": "ask_user",
                                "content": f"User answered: {answer_text}",
                            }
                        )
                        self._state.recent_steps.append(
                            StepRecord(
                                tool_name="ask_user",
                                signature=f"ask_user:{validated.question[:60]}",
                                is_error=False,
                                summary=f"user answered: {answer_text[:120]}",
                            )
                        )
                        nudges_since_progress = 0
                        yield NormalizedEvent(
                            kind="tool_result",
                            call_id=call_id,
                            tool_name="ask_user",
                            text=f"User answered: {answer_text}",
                            is_error=False,
                        )
                        continue

                    # Instant local command safety policy (zero /v1/decisions overhead).
                    if tool_name == "run_command":
                        assert isinstance(validated, RunCommandArgs)
                        approval = classify_command_approval(
                            validated.command,
                            working_dir=self.config.working_dir,
                            permission_mode=self.config.permission_mode,
                            session_approved=self._state.approved_for_session,
                        )
                        if approval.requires_approval:
                            req_id = f"inkling-cmd-{step}-{call_id}"
                            yield NormalizedEvent(
                                kind="pending_approval",
                                request_id=req_id,
                                title="Allow command?",
                                text=(
                                    f"Run command `{validated.command}`?\n{approval.reason}"
                                ),
                                tool_name="run_command",
                                arguments={
                                    "command": validated.command,
                                    "cwd": validated.cwd or ".",
                                },
                                raw={
                                    "guardrail": {
                                        "kind": "command_approval",
                                        "source": approval.source,
                                    }
                                },
                            )
                            decision_resp = await self._wait_for_pending(req_id)
                            if decision_resp is None or self._interrupted.is_set():
                                yield NormalizedEvent(
                                    kind="turn_completed",
                                    text=final_text,
                                    terminal_status="interrupted",
                                )
                                return
                            decision = str(
                                decision_resp.get("decision", "deny")
                            ).lower()
                            if decision == "approve_session":
                                self._state.approved_for_session = True
                            if decision not in ("approve", "approve_session"):
                                declined_msg = (
                                    "Command was declined by the user. Do not run it again; "
                                    "choose a safer alternative or ask the user how to proceed."
                                )
                                self._state.messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": call_id,
                                        "name": "run_command",
                                        "content": declined_msg,
                                    }
                                )
                                self._state.recent_steps.append(
                                    StepRecord(
                                        tool_name="run_command",
                                        signature=f"declined:{validated.command[:80]}",
                                        is_error=True,
                                        summary=f"user declined `{validated.command[:80]}`",
                                    )
                                )
                                yield NormalizedEvent(
                                    kind="tool_result",
                                    call_id=call_id,
                                    tool_name="run_command",
                                    text=declined_msg,
                                    is_error=True,
                                )
                                continue

                    result = await self._toolset.execute(tool_name, validated)
                    self._state.messages.append(
                        _build_tool_message(call_id, tool_name, result)
                    )
                    if result.file_change is not None:
                        rel_path, change_type = result.file_change
                        self._state.working_memory.record_file_change(
                            rel_path, change_type
                        )
                        nudges_since_progress = 0
                        yield NormalizedEvent(
                            kind="file_change",
                            file_path=rel_path,
                            change_type=change_type,
                        )
                    if tool_name == "run_command":
                        assert isinstance(validated, RunCommandArgs)
                        self._state.working_memory.record_check(
                            validated.command, result.exit_code
                        )
                    if result.is_error:
                        self._state.working_memory.record_blocker(
                            f"{tool_name}: {result.output[:180]}"
                        )
                    else:
                        self._state.working_memory.clear_blockers()

                    sig_args = json.dumps(
                        validated.model_dump(mode="json"),
                        sort_keys=True,
                        ensure_ascii=False,
                    )[:120]
                    self._state.recent_steps.append(
                        StepRecord(
                            tool_name=tool_name,
                            signature=f"{tool_name}:{sig_args}:{result.is_error}",
                            is_error=result.is_error,
                            summary=f"{sig_args} -> {result.output[:120]}",
                        )
                    )
                    self._state.recent_steps = self._state.recent_steps[-16:]

                    yield NormalizedEvent(
                        kind="tool_result",
                        call_id=call_id,
                        tool_name=tool_name,
                        text=result.output,
                        is_error=result.is_error,
                    )

            # Instant local loop / stuck check (zero /v1/decisions overhead).
            loop_decision = evaluate_loop_state(
                self._state.recent_steps,
                nudges_since_progress=nudges_since_progress,
            )
            if loop_decision.action == "nudge":
                nudges_since_progress += 1
                self._state.messages.append(
                    {"role": "user", "content": loop_decision.message}
                )
                yield NormalizedEvent(
                    kind="status",
                    text="Adjusting approach after repeated errors.",
                    raw={
                        "guardrail": {
                            "kind": "loop_nudge",
                            "trigger": loop_decision.trigger,
                        }
                    },
                )
            elif loop_decision.action == "ask_user":
                req_id = f"inkling-stuck-{step}"
                yield NormalizedEvent(
                    kind="pending_question",
                    request_id=req_id,
                    title="Need your guidance",
                    text=loop_decision.message,
                    options=[
                        {
                            "label": "Try a different approach",
                            "value": "Try a different approach",
                        },
                        {
                            "label": "Stop and summarize findings",
                            "value": "Stop and summarize findings",
                        },
                    ],
                    raw={
                        "guardrail": {
                            "kind": "loop_escalate",
                            "trigger": loop_decision.trigger,
                        }
                    },
                )
                answer = await self._wait_for_pending(req_id)
                if answer is None or self._interrupted.is_set():
                    yield NormalizedEvent(
                        kind="turn_completed",
                        text=final_text,
                        terminal_status="interrupted",
                    )
                    return
                answer_text = str(
                    answer.get("answer")
                    or answer.get("text")
                    or json.dumps(answer, ensure_ascii=False)
                )
                self._state.recent_steps.clear()
                nudges_since_progress = 0
                self._state.messages.append(
                    {"role": "user", "content": f"User guidance: {answer_text}"}
                )

        raise HarnessError(
            f"Inkling reached the configured limit of {self._max_steps} steps for one turn. "
            "Send a follow-up message to continue from where it left off."
        )


class InklingHarnessAdapter(HarnessAdapter):
    """First-party Inkling 2 Mini coding harness backed by Kadan Server's Hikari engine."""

    harness_id = INKLING_HARNESS_ID
    display_name = "Inkling"
    description = "Kadan Server model."

    def __init__(self, *, max_steps: int | None = None):
        self._max_steps = max_steps
        self._thread_states: dict[UUID, InklingSessionState] = {}

    def get_session_state(self, thread_id: UUID) -> InklingSessionState:
        state = self._thread_states.get(thread_id)
        if state is None:
            state = InklingSessionState()
            self._thread_states[thread_id] = state
        return state

    def drop_session_state(self, thread_id: UUID) -> None:
        self._thread_states.pop(thread_id, None)

    async def check_availability(self, services: LocalServices) -> HarnessAvailability:
        default_models = [
            HarnessModelInfo(
                id=INKLING_DEFAULT_MODEL_ID,
                label="Inkling 2 Mini",
                description="Kadan Server coding model.",
                options={"reasoning_effort": list(INKLING_EFFORT_LEVELS)},
                default_options={"reasoning_effort": INKLING_DEFAULT_EFFORT},
            )
        ]
        if services.settings.offline_mode:
            return HarnessAvailability(
                harness_id=self.harness_id,
                display_name=self.display_name,
                description=self.description,
                installed=False,
                binary_path=None,
                auth=HarnessAuthStatus(
                    status="not_connected",
                    login_method="local",
                    message="Not connected to Kadan Server.",
                ),
                models=default_models,
                default_model=INKLING_DEFAULT_MODEL_ID,
                supports_steer=True,
                supports_resume=True,
                supports_approvals=True,
                supports_questions=True,
                supports_images=True,
            )
        try:
            raw = await services.json_request("Hikari", "GET", "/v1/models")
            catalog = HikariModels.model_validate(raw)
        except (ServiceError, ValidationError):
            return HarnessAvailability(
                harness_id=self.harness_id,
                display_name=self.display_name,
                description=self.description,
                installed=False,
                binary_path=None,
                auth=HarnessAuthStatus(
                    status="not_connected",
                    login_method="local",
                    message="Not connected to Kadan Server.",
                ),
                models=default_models,
                default_model=INKLING_DEFAULT_MODEL_ID,
                supports_steer=True,
                supports_resume=True,
                supports_approvals=True,
                supports_questions=True,
                supports_images=True,
            )

        ckpt = _select_inkling_checkpoint(catalog)
        model_id = (
            ckpt.id
            if ckpt is not None
            else (catalog.selected_model_id or INKLING_DEFAULT_MODEL_ID)
        )
        models = [
            HarnessModelInfo(
                id=model_id,
                label=_model_label(model_id),
                description="Kadan Server coding model.",
                options={"reasoning_effort": list(INKLING_EFFORT_LEVELS)},
                default_options={"reasoning_effort": INKLING_DEFAULT_EFFORT},
            )
        ]

        if (
            ckpt is not None
            and ckpt.status == "complete"
            and not ckpt.inference_available
        ):
            auth = HarnessAuthStatus(
                status="not_connected",
                login_method="local",
                message="AI models are stopped on Kadan Server.",
            )
        elif ckpt is None or not ckpt.inference_available:
            auth = HarnessAuthStatus(
                status="unavailable",
                login_method="local",
                message="Download Chat & thinking in Kadan Server → AI models.",
            )
        elif ckpt.status == "complete":
            auth = HarnessAuthStatus(
                status="ready",
                login_method="local",
                account_label="Kadan Server",
                message="Ready on Kadan Server.",
            )
        elif ckpt.status == "downloading":
            auth = HarnessAuthStatus(
                status="waiting",
                login_method="local",
                message="Downloading on Kadan Server…",
            )
        else:
            auth = HarnessAuthStatus(
                status="unavailable",
                login_method="local",
                message="Download Chat & thinking in Kadan Server → AI models.",
            )

        return HarnessAvailability(
            harness_id=self.harness_id,
            display_name=self.display_name,
            description=self.description,
            installed=True,
            binary_path="hikari-worker-llm",
            auth=auth,
            models=models,
            default_model=model_id,
            supports_steer=True,
            supports_resume=True,
            supports_approvals=True,
            supports_questions=True,
            supports_images=True,
        )

    async def start_sign_in(
        self, services: LocalServices, payload: dict[str, Any] | None = None
    ) -> HarnessAuthStatus:
        return (await self.check_availability(services)).auth

    async def sign_out(self, services: LocalServices) -> HarnessAuthStatus:
        return (await self.check_availability(services)).auth

    async def open_session(
        self, config: SessionConfig, services: LocalServices
    ) -> InklingHarnessSession:
        state = self.get_session_state(config.thread_id)
        return InklingHarnessSession(
            config,
            services,
            state=state,
            max_steps=self._max_steps,
        )

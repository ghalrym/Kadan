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
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import httpx
from pydantic import ValidationError

from ..api.config import ServiceError
from ..api.model_pool import _base_inkling_id
from ..api.owner_auth import LOCAL_AUTH_TOKEN_HEADER
from ..api.pydantic_models.inference import Checkpoint, HikariModels
from ..api.pydantic_models.network_agents import (
    NetworkModelPoolSnapshot,
    PooledModelSummary,
)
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
    ALL_KADAN_TOOL_NAMES,
    COORDINATOR_TOOL_SCHEMAS,
    IGNORED_DIRS,
    INKLING_TOOL_SCHEMAS,
    READ_ONLY_TOOLS,
    SUBAGENT_LEAD_TOOL_SCHEMAS,
    SUBAGENT_LEAF_TOOL_SCHEMAS,
    AnswerSubagentsArgs,
    AskParentArgs,
    AskUserArgs,
    CancelSubagentArgs,
    InklingToolset,
    MessageSubagentArgs,
    RunCommandArgs,
    RunSubagentsArgs,
    ToolExecutionResult,
    canonical_tool_schemas_json,
    validate_tool_arguments,
)
from .kadan_subagents import (
    DEFAULT_MAX_ACTIVE_SUBAGENTS,
    DEFAULT_MAX_PARALLEL_SUBAGENTS,
    DEFAULT_MAX_SUBAGENT_DEPTH,
    SubagentExecutionPool,
    SubagentManager,
    ValidatedSubagentTask,
    resolve_subagent_effort,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)

KADAN_HARNESS_ID = "kadan"
INKLING_HARNESS_ID = "inkling"
LOCAL_HARNESS_IDS: frozenset[str] = frozenset({KADAN_HARNESS_ID, INKLING_HARNESS_ID})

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
QWEN4_EFFORT_LEVELS: list[str] = ["none", "low", "high", "xhigh"]
INKLING_VALID_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
INKLING_DEFAULT_EFFORT = "high"
INKLING_TEMPERATURE = 1.0
INKLING_TOP_P = 1.0
INKLING_TOP_K = 0
INKLING_MIN_P = 0.0

# Tuned Qwen 4 35B coding-harness sampling defaults (no Inkling-only weight_variant/adapters).
QWEN4_TEMPERATURE = 0.6
QWEN4_TOP_P = 0.95
QWEN4_TOP_K = 20
QWEN4_MIN_P = 0.0

MAX_CONSECUTIVE_VALIDATION_ERRORS = 4
MAX_CONSECUTIVE_LENGTH_RECOVERIES = 2
MAX_CONSECUTIVE_REPETITION_RECOVERIES = 2

# Strictly static, byte-immutable system prompts shared across every step and thread.
# Never interpolate timestamps, working directories, git state, or dynamic file trees here;
# workspace orientation is prepended once to the first user message instead.
STATIC_SYSTEM_PROMPT = (
    "You are Kadan, a local coding assistant working from the user's project directory.\n"
    "Guidelines:\n"
    "- Work autonomously until the request is genuinely complete. Never stop after merely announcing a plan.\n"
    "- The first user message includes a workspace snapshot (path, top-level files, git state, available tools); do not waste turns re-running pwd or ls to rediscover it.\n"
    "- Batch independent read-only tool calls (read_file, find_files, search_text, git_inspect, view_image) in parallel when useful.\n"
    "- Use write_file for new files or full rewrites (with append=true if building a very large file in parts), and targeted edit_file for surgical changes to existing files.\n"
    "- For long scripts or large file contents, write the file with write_file/edit_file and then run it, rather than inlining the content in a run_command.\n"
    "- Verify changes meaningfully when appropriate (tests, syntax/lint checks, or rendering a UI/game screenshot and inspecting it with view_image).\n"
    "- Call ask_user only when blocked on an actual product decision or missing requirement.\n"
    "- Never fabricate file contents, command outputs, or test results. Report concisely what you created or changed and what you verified."
)

COORDINATOR_SYSTEM_PROMPT = (
    STATIC_SYSTEM_PROMPT + "\n"
    "Subagent coordination:\n"
    "- For multi-part tasks, break the project into focused slices and delegate with run_subagents so each subagent works in a fresh, clean context.\n"
    "- Use depends_on to enforce strict ordering between dependent changes (e.g. schema/types wave -> parallel backend + frontend wave -> verification wave).\n"
    "- Assign strictly disjoint owned_paths to concurrent writers (use role='researcher' or 'reviewer' with empty owned_paths for read-only work).\n"
    "- When a subagent pauses with ask_parent, answer it with answer_subagents (or call ask_user first if only the user can decide). Use message_subagent for targeted follow-ups so its context stays warm."
)

SUBAGENT_LEAF_SYSTEM_PROMPT = (
    "You are a focused Kadan subagent working inside the project directory for your parent coordinator.\n"
    "Guidelines:\n"
    "- Complete your assigned slice thoroughly without expanding scope beyond your assignment.\n"
    "- You may read any file in the project, but only edit or write files inside your assigned owned_paths.\n"
    "- Batch independent read-only tool calls in parallel when useful, and verify your changes when appropriate.\n"
    "- If blocked by a missing contract, ambiguity, or a needed edit outside your owned_paths, call ask_parent concisely instead of guessing.\n"
    "- Return a concise, factual summary listing changed files, key symbols, checks run, and any open issues."
)

SUBAGENT_LEAD_SYSTEM_PROMPT = (
    SUBAGENT_LEAF_SYSTEM_PROMPT + "\n"
    "- As a lead subagent, you may further split work within your own owned_paths using run_subagents, depends_on, and answer_subagents."
)

_STATIC_TOOLS_JSON = canonical_tool_schemas_json(INKLING_TOOL_SCHEMAS)
_STATIC_TOOLS_TOKENS = estimate_text_tokens(_STATIC_TOOLS_JSON)

_COORDINATOR_TOOLS_JSON = canonical_tool_schemas_json(COORDINATOR_TOOL_SCHEMAS)
_COORDINATOR_TOOLS_TOKENS = estimate_text_tokens(_COORDINATOR_TOOLS_JSON)

_SUBAGENT_LEAF_TOOLS_JSON = canonical_tool_schemas_json(SUBAGENT_LEAF_TOOL_SCHEMAS)
_SUBAGENT_LEAF_TOOLS_TOKENS = estimate_text_tokens(_SUBAGENT_LEAF_TOOLS_JSON)

_SUBAGENT_LEAD_TOOLS_JSON = canonical_tool_schemas_json(SUBAGENT_LEAD_TOOL_SCHEMAS)
_SUBAGENT_LEAD_TOOLS_TOKENS = estimate_text_tokens(_SUBAGENT_LEAD_TOOLS_JSON)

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
COORDINATOR_PREFIX_DIGEST = compute_static_prefix_digest(
    COORDINATOR_SYSTEM_PROMPT, _COORDINATOR_TOOLS_JSON
)
SUBAGENT_LEAF_PREFIX_DIGEST = compute_static_prefix_digest(
    SUBAGENT_LEAF_SYSTEM_PROMPT, _SUBAGENT_LEAF_TOOLS_JSON
)
SUBAGENT_LEAD_PREFIX_DIGEST = compute_static_prefix_digest(
    SUBAGENT_LEAD_SYSTEM_PROMPT, _SUBAGENT_LEAD_TOOLS_JSON
)


def is_qwen4_model_id(model_id: str | None) -> bool:
    return isinstance(model_id, str) and model_id.startswith("qwen4-")


def _effort_levels_for_model(model_id: str | None) -> list[str]:
    if is_qwen4_model_id(model_id):
        return list(QWEN4_EFFORT_LEVELS)
    return list(INKLING_EFFORT_LEVELS)


def _normalize_effort_for_model(effort: str, model_id: str | None) -> str:
    if is_qwen4_model_id(model_id):
        if effort == "minimal":
            return "low"
        if effort == "medium":
            return "high"
        if effort == "max":
            return "xhigh"
    return effort


def build_workspace_context(
    working_dir: str | Path,
    *,
    subagent_note: str | None = None,
) -> str:
    """Build a compact Turn-1 workspace snapshot placed in the first user message.

    Keeping this in `messages[1]` preserves the static prefix digest across every thread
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

    lines = [
        "<workspace_context>",
        f"working_dir: {root}",
        f"os: {platform.system().lower()}",
        f"top_level: {listing}",
        f"git: {git_summary}",
        f"available_cli: {tools_line}",
    ]
    if subagent_note:
        lines.append(f"subagents: {subagent_note}")
    lines.append("</workspace_context>")
    return "\n".join(lines)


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


def _select_local_checkpoint(catalog: HikariModels) -> Checkpoint | None:
    """Select the active local LLM checkpoint on Kadan Server (Qwen 4 35B or Inkling 2 Mini).

    When Qwen 4 35B is selected on Kadan Server, returns that exact Qwen 4 checkpoint.
    When Inkling 2 Mini is selected, prefers the same-precision standard (base) Inkling
    checkpoint when downloaded and ready, falling back to the selected checkpoint.
    """
    selected_id = catalog.selected_model_id
    selected = (
        next((item for item in catalog.models if item.id == selected_id), None)
        if selected_id
        else None
    )
    if selected is not None and is_qwen4_model_id(selected.id):
        return selected

    base_ckpt = _select_base_checkpoint(catalog)
    if (
        base_ckpt is not None
        and base_ckpt.inference_available
        and base_ckpt.status == "complete"
    ):
        return base_ckpt
    if selected is not None and (
        selected.kind == "llm"
        or selected.id.startswith("inkling-2-mini-")
        or is_qwen4_model_id(selected.id)
    ):
        if selected.inference_available and selected.status == "complete":
            return selected
        if base_ckpt is None:
            return selected
    llm_ckpt = next(
        (
            item
            for item in catalog.models
            if item.kind == "llm"
            or item.id.startswith("inkling-2-mini-")
            or is_qwen4_model_id(item.id)
        ),
        None,
    )
    return base_ckpt or llm_ckpt


_select_inkling_checkpoint = _select_local_checkpoint


def _checkpoint_weight_variant(
    model_id: str | None,
) -> Literal["base", "abliterated"] | None:
    if is_qwen4_model_id(model_id):
        return None
    if model_id in INKLING_ABLITERATED_MODELS:
        return "abliterated"
    return resolve_task_weight_variant(task_class="harness") or "base"


def _model_label(model_id: str) -> str:
    if is_qwen4_model_id(model_id):
        if "-q2-" in model_id:
            return "Qwen 4 35B (Compact)"
        if "-q8-" in model_id:
            return "Qwen 4 35B (Higher quality)"
        return "Qwen 4 35B"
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
            "The active Kadan AI model is not downloaded yet. "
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
class KadanSessionState:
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


InklingSessionState = KadanSessionState


def _int_option(options: dict[str, Any], key: str, default: int) -> int:
    raw = options.get(key)
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw.strip())
        except ValueError:
            return default
    return default


def _single_chunk_iter(data: bytes) -> AsyncIterator[bytes]:
    async def _gen() -> AsyncIterator[bytes]:
        if data:
            yield data

    return _gen()


class _RelayedStreamResponse:
    """Adapter presenting a NetworkAgentBroker stream relay like an httpx.Response."""

    def __init__(
        self,
        status_code: int,
        headers: dict[str, str],
        chunks: AsyncIterator[bytes],
    ):
        self.status_code = status_code
        self.headers = httpx.Headers(headers)
        self._chunks = chunks

    @property
    def is_success(self) -> bool:
        return 200 <= self.status_code < 300

    async def aread(self) -> bytes:
        buf = bytearray()
        async for chunk in self._chunks:
            buf.extend(chunk)
        return bytes(buf)

    async def aiter_lines(self) -> AsyncIterator[str]:
        decoder = ""
        async for chunk in self._chunks:
            decoder += chunk.decode("utf-8", errors="replace")
            while "\n" in decoder:
                line, decoder = decoder.split("\n", 1)
                yield line.rstrip("\r")
        if decoder:
            yield decoder.rstrip("\r")


def _local_fallback_hikari_endpoint(
    services: LocalServices,
) -> tuple[str, dict[str, str] | None]:
    """Return (hikari_base_url, headers) for direct local fallback inference."""
    settings = services.settings
    local_api = getattr(settings, "local_api_url", None)
    server_url = getattr(settings, "kadan_server_url", None)
    offline = bool(getattr(settings, "offline_mode", False))
    if local_api and (server_url or offline):
        base = f"{local_api.rstrip('/')}/hikari"
        local_token = getattr(settings, "local_host_auth_token", None)
        headers = {LOCAL_AUTH_TOKEN_HEADER: local_token} if local_token else None
        return base, headers
    return settings.hikari_url.rstrip("/"), (services.auth_headers() or None)


_CACHED_POOL_MODELS: list[PooledModelSummary] = []
_CACHED_LOCAL_MODELS: dict[str, HarnessModelInfo] = {}


def _pool_cache_path(services: LocalServices) -> Path | None:
    raw_dir = getattr(services.settings, "local_work_dir", None)
    if not raw_dir:
        return None
    return Path(raw_dir) / "kadan-pool-cache.json"


def _local_model_cache_path(services: LocalServices) -> Path | None:
    raw_dir = getattr(services.settings, "local_work_dir", None)
    if not raw_dir:
        return None
    return Path(raw_dir) / "kadan-local-model.json"


def _local_model_cache_key(services: LocalServices) -> str:
    settings = services.settings
    raw_dir = str(getattr(settings, "local_work_dir", "") or "")
    local_api = str(getattr(settings, "local_api_url", "") or "")
    hikari = str(getattr(settings, "hikari_url", "") or "")
    return f"{raw_dir}|{local_api}|{hikari}"


def _remember_local_model(services: LocalServices, info: HarnessModelInfo) -> None:
    stored = HarnessModelInfo(
        id=info.id,
        label=info.label,
        description=info.description,
        options=dict(info.options),
        default_options=dict(info.default_options),
        available=True,
        unavailable_reason=None,
    )
    _CACHED_LOCAL_MODELS[_local_model_cache_key(services)] = stored
    path = _local_model_cache_path(services)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "id": stored.id,
                    "label": stored.label,
                    "description": stored.description,
                    "options": stored.options,
                    "default_options": stored.default_options,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass


def _load_cached_local_model(services: LocalServices) -> HarnessModelInfo | None:
    path = _local_model_cache_path(services)
    if path is not None and path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("id"), str) and raw["id"]:
                model_id = raw["id"]
                return HarnessModelInfo(
                    id=model_id,
                    label=str(raw.get("label") or _model_label(model_id)),
                    description=str(
                        raw.get("description") or "Kadan Server coding model."
                    ),
                    options=(
                        dict(raw["options"])
                        if isinstance(raw.get("options"), dict)
                        else {"reasoning_effort": _effort_levels_for_model(model_id)}
                    ),
                    default_options=(
                        dict(raw["default_options"])
                        if isinstance(raw.get("default_options"), dict)
                        else {"reasoning_effort": INKLING_DEFAULT_EFFORT}
                    ),
                )
        except (OSError, ValueError, TypeError):
            pass
    return _CACHED_LOCAL_MODELS.get(_local_model_cache_key(services))


def _remember_pool_models(
    services: LocalServices, models: Sequence[PooledModelSummary]
) -> None:
    if not models:
        return
    global _CACHED_POOL_MODELS
    _CACHED_POOL_MODELS = list(models)
    path = _pool_cache_path(services)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([m.model_dump(mode="json") for m in models], ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


def _load_cached_pool_models(services: LocalServices) -> list[PooledModelSummary]:
    path = _pool_cache_path(services)
    if path is not None:
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    return [PooledModelSummary.model_validate(item) for item in raw]
            except (OSError, ValueError, ValidationError):
                pass
        return []
    if _CACHED_POOL_MODELS:
        return list(_CACHED_POOL_MODELS)
    return []


def _offline_fallback_models(services: LocalServices) -> list[HarnessModelInfo]:
    """Build unavailable fallback model rows without blindly assuming Inkling 2 Mini."""
    models: list[HarnessModelInfo] = []
    seen: set[str] = set()
    remembered_local = _load_cached_local_model(services)
    if remembered_local is not None:
        models.append(
            HarnessModelInfo(
                id=remembered_local.id,
                label=remembered_local.label,
                description=remembered_local.description,
                options=dict(remembered_local.options),
                default_options=dict(remembered_local.default_options),
                available=False,
                unavailable_reason="Offline",
            )
        )
        seen.add(remembered_local.id)
    for cached in _load_cached_pool_models(services):
        if cached.id in seen:
            continue
        models.append(
            HarnessModelInfo(
                id=cached.id,
                label=cached.label or _model_label(cached.id),
                description="Kadan Server coding model.",
                options=(
                    dict(cached.options)
                    if cached.options
                    else {"reasoning_effort": _effort_levels_for_model(cached.id)}
                ),
                default_options=(
                    dict(cached.default_options)
                    if cached.default_options
                    else {"reasoning_effort": INKLING_DEFAULT_EFFORT}
                ),
                available=False,
                unavailable_reason="Offline",
            )
        )
        seen.add(cached.id)
    if models:
        return models
    return [
        HarnessModelInfo(
            id=INKLING_DEFAULT_MODEL_ID,
            label="Inkling 2 Mini",
            description="Kadan Server coding model.",
            options={"reasoning_effort": list(INKLING_EFFORT_LEVELS)},
            default_options={"reasoning_effort": INKLING_DEFAULT_EFFORT},
            available=False,
            unavailable_reason="Offline",
        )
    ]


async def _fetch_network_model_pool(
    services: LocalServices,
) -> NetworkModelPoolSnapshot | None:
    """Query the Kadan Server's unified multi-worker model pool if reachable."""
    settings = services.settings
    if getattr(settings, "offline_mode", False):
        return None
    if getattr(settings, "kadan_server_url", None):
        try:
            raw = await services.json_request(
                "Kadan", "GET", "/api/network/models", timeout=5.0
            )
            snap = NetworkModelPoolSnapshot.model_validate(raw)
            if snap.models:
                _remember_pool_models(services, snap.models)
            return snap
        except (ServiceError, ValidationError, httpx.HTTPError):
            return None
    model_pool = getattr(services, "model_pool", None)
    broker = getattr(services, "network_agent_broker", None)
    if model_pool is not None and (
        model_pool.has_remote_members(broker=broker)
        or model_pool.has_known_remote_models()
    ):
        try:
            snap = await model_pool.snapshot(
                services, broker=broker, force_host_refresh=True
            )
            if snap.models:
                _remember_pool_models(services, snap.models)
            return snap
        except (ServiceError, ValidationError, httpx.HTTPError):
            return None
    return None


async def _fetch_local_hikari_models(
    services: LocalServices, *, local_only: bool = False
) -> HikariModels | None:
    """Probe the local Hikari model store (preferring local loopback fallback when set)."""
    settings = services.settings
    local_api = getattr(settings, "local_api_url", None)
    server_url = getattr(settings, "kadan_server_url", None)
    offline = bool(getattr(settings, "offline_mode", False))
    if local_api and (server_url or offline or local_only):
        base, headers = _local_fallback_hikari_endpoint(services)
        try:
            if offline:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(5.0, connect=2.0), trust_env=False
                ) as local_client:
                    resp = await local_client.get(f"{base}/v1/models", headers=headers)
            else:
                resp = await services.client.request(
                    "GET",
                    f"{base}/v1/models",
                    headers=headers,
                    timeout=httpx.Timeout(5.0, connect=2.0),
                )
            if resp.is_success:
                return HikariModels.model_validate(resp.json())
        except (httpx.HTTPError, ValidationError, ValueError):
            pass
    if offline or local_only:
        return None
    try:
        raw = await services.json_request("Hikari", "GET", "/v1/models")
        return HikariModels.model_validate(raw)
    except (ServiceError, ValidationError, httpx.HTTPError):
        return None


def _match_pool_model(
    models: Sequence[PooledModelSummary], requested: str | None
) -> PooledModelSummary | None:
    available = [item for item in models if item.available]
    candidates = available or list(models)
    if not candidates:
        return None
    if requested:
        for item in candidates:
            if item.id == requested:
                return item
        if not is_qwen4_model_id(requested):
            base = _base_inkling_id(requested)
            for item in candidates:
                if _base_inkling_id(item.id) == base:
                    return item
    return candidates[0]


class KadanHarnessSession(HarnessSession):
    """Live local coding session running Qwen 4 35B or Inkling 2 Mini on Hikari."""

    supports_images: bool = True

    def __init__(
        self,
        config: SessionConfig,
        services: LocalServices,
        *,
        state: KadanSessionState | None = None,
        context_limit: int | None = None,
        toolset: InklingToolset | None = None,
        max_steps: int | None = None,
        depth: int = 0,
        role: str = "coordinator",
        subagent_id: str | None = None,
        parent_id: str | None = None,
        owned_paths: tuple[str, ...] | None = None,
        pool: SubagentExecutionPool | None = None,
        enable_subagents: bool | None = None,
        active_model_id: str | None = None,
        pool_models: Sequence[PooledModelSummary] | None = None,
    ):
        self.config = config
        self.services = services
        self._depth = max(0, int(depth))
        self._role = role
        self._subagent_id = subagent_id
        self._parent_id = parent_id
        self._owned_paths = owned_paths

        opts = config.model_options if isinstance(config.model_options, dict) else {}
        self._explicit_parallel_override = "max_parallel_subagents" in opts
        if pool is not None:
            self._pool = pool
        else:
            self._pool = SubagentExecutionPool(
                max_parallel=_int_option(
                    opts, "max_parallel_subagents", DEFAULT_MAX_PARALLEL_SUBAGENTS
                ),
                max_depth=_int_option(
                    opts, "max_subagent_depth", DEFAULT_MAX_SUBAGENT_DEPTH
                ),
                max_active_subagents=_int_option(
                    opts, "max_active_subagents", DEFAULT_MAX_ACTIVE_SUBAGENTS
                ),
            )

        if enable_subagents is None:
            raw_enabled = opts.get("enable_subagents")
            root_enabled = True if raw_enabled is None else bool(raw_enabled)
            self._can_spawn_subagents = (
                (root_enabled and self._pool.max_depth >= 1)
                if self._depth == 0
                else (self._role == "lead" and self._depth < self._pool.max_depth)
            )
        else:
            self._can_spawn_subagents = bool(enable_subagents) and (
                self._depth < self._pool.max_depth
            )

        if self._depth == 0:
            if self._can_spawn_subagents:
                self._system_prompt = COORDINATOR_SYSTEM_PROMPT
                self._tool_schemas = COORDINATOR_TOOL_SCHEMAS
                self._tools_json = _COORDINATOR_TOOLS_JSON
                self._tools_tokens = _COORDINATOR_TOOLS_TOKENS
                self._expected_prefix_digest = COORDINATOR_PREFIX_DIGEST
            else:
                self._system_prompt = STATIC_SYSTEM_PROMPT
                self._tool_schemas = INKLING_TOOL_SCHEMAS
                self._tools_json = _STATIC_TOOLS_JSON
                self._tools_tokens = _STATIC_TOOLS_TOKENS
                self._expected_prefix_digest = STATIC_PREFIX_DIGEST
        else:
            if self._can_spawn_subagents:
                self._system_prompt = SUBAGENT_LEAD_SYSTEM_PROMPT
                self._tool_schemas = SUBAGENT_LEAD_TOOL_SCHEMAS
                self._tools_json = _SUBAGENT_LEAD_TOOLS_JSON
                self._tools_tokens = _SUBAGENT_LEAD_TOOLS_TOKENS
                self._expected_prefix_digest = SUBAGENT_LEAD_PREFIX_DIGEST
            else:
                self._system_prompt = SUBAGENT_LEAF_SYSTEM_PROMPT
                self._tool_schemas = SUBAGENT_LEAF_TOOL_SCHEMAS
                self._tools_json = _SUBAGENT_LEAF_TOOLS_JSON
                self._tools_tokens = _SUBAGENT_LEAF_TOOLS_TOKENS
                self._expected_prefix_digest = SUBAGENT_LEAF_PREFIX_DIGEST

        self._allowed_tool_names: tuple[str, ...] = tuple(
            item["function"]["name"] for item in self._tool_schemas
        )

        if state is None:
            self._state = KadanSessionState(
                messages=[{"role": "system", "content": self._system_prompt}],
                static_prefix_digest=self._expected_prefix_digest,
            )
        else:
            self._state = state
            # Align a freshly initialized default state to this session's profile.
            if (
                len(self._state.messages) == 1
                and self._state.messages[0].get("role") == "system"
                and self._state.static_prefix_digest != self._expected_prefix_digest
            ):
                self._state.messages[0] = {
                    "role": "system",
                    "content": self._system_prompt,
                }
                self._state.static_prefix_digest = self._expected_prefix_digest
            elif (
                len(self._state.messages) > 1
                and self._state.static_prefix_digest == STATIC_PREFIX_DIGEST
                and self._expected_prefix_digest != STATIC_PREFIX_DIGEST
            ):
                # Preserve single-agent profile for a pre-populated single-agent state.
                self._system_prompt = STATIC_SYSTEM_PROMPT
                self._tool_schemas = INKLING_TOOL_SCHEMAS
                self._tools_json = _STATIC_TOOLS_JSON
                self._tools_tokens = _STATIC_TOOLS_TOKENS
                self._expected_prefix_digest = STATIC_PREFIX_DIGEST
                self._allowed_tool_names = tuple(
                    item["function"]["name"] for item in self._tool_schemas
                )

        self._context_limit_override = context_limit
        self._resolved_context_limit: int | None = context_limit
        self._active_model_id: str | None = active_model_id or config.model
        self._pool_models: list[PooledModelSummary] = list(pool_models or [])
        self._weight_variant: Literal["base", "abliterated"] | None = (
            _checkpoint_weight_variant(self._active_model_id)
        )
        self._toolset = toolset or InklingToolset(
            config.working_dir,
            owned_paths=owned_paths,
            command_lock=self._pool.command_lock if self._depth > 0 else None,
        )
        self._max_steps = max_steps
        self._session_id = config.harness_session_id or f"kadan:{config.thread_id}"
        self._interrupted = asyncio.Event()
        self._steer_queue: list[str] = []
        self._pending_waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pending_responses: dict[str, dict[str, Any]] = {}
        self._live_subagent_events: asyncio.Queue[NormalizedEvent] = asyncio.Queue()
        self._subagents: SubagentManager | None = (
            SubagentManager(
                working_dir=Path(config.working_dir).resolve(),
                parent_id=self._subagent_id,
                parent_depth=self._depth,
                parent_owned_paths=self._owned_paths,
                pool=self._pool,
                session_factory=self._spawn_child_session,
                emit_event=self._live_subagent_events.put_nowait,
            )
            if self._can_spawn_subagents
            else None
        )

    def _spawn_child_session(
        self, spec: ValidatedSubagentTask, sub_id: str
    ) -> KadanHarnessSession:
        resolved_effort = resolve_subagent_effort(
            spec.reasoning_effort,
            spec.role,
            parent_effort=self._reasoning_effort(),
        )
        child_model = spec.model or self._active_model_id or self.config.model
        child_ctx = self._resolved_context_limit
        if spec.model and self._pool_models:
            matched = _match_pool_model(self._pool_models, spec.model)
            if matched is not None:
                child_model = matched.id
                child_ctx = clamp_context_limit(
                    matched.context_limit or matched.architecture_context_limit
                )
        child_opts = dict(self.config.model_options)
        child_opts["reasoning_effort"] = resolved_effort
        child_config = SessionConfig(
            thread_id=self.config.thread_id,
            working_dir=self.config.working_dir,
            model=child_model,
            model_options=child_opts,
            harness_session_id=f"{self._session_id}:sub:{sub_id}",
            permission_mode=self.config.permission_mode,
            priority="background",
            agent_key=self.config.agent_key,
        )
        return KadanHarnessSession(
            child_config,
            self.services,
            context_limit=child_ctx,
            max_steps=self._max_steps,
            depth=self._depth + 1,
            role=spec.role,
            subagent_id=sub_id,
            parent_id=self._subagent_id,
            owned_paths=spec.owned_paths,
            pool=self._pool,
            active_model_id=child_model,
            pool_models=self._pool_models,
        )

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def state(self) -> KadanSessionState:
        return self._state

    async def steer(self, prompt: str) -> bool:
        cleaned = prompt.strip()
        if not cleaned or self._interrupted.is_set():
            return False
        self._steer_queue.append(cleaned)
        return True

    async def interrupt(self) -> None:
        self._interrupted.set()
        if self._subagents is not None:
            await self._subagents.cancel_all()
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
        if self._subagents is not None:
            await self._subagents.close_all()
        await self._toolset.cancel_running()
        for fut in list(self._pending_waiters.values()):
            if not fut.done():
                fut.cancel()
        self._pending_waiters.clear()
        self._pending_responses.clear()

    async def _resolve_context_limit(self) -> int:
        # Subagents inherit the already-resolved model & context from their parent.
        if self._depth > 0 and self._resolved_context_limit is not None:
            return clamp_context_limit(self._resolved_context_limit)
        # 1. Server-first: fetch unified multi-worker model pool when connected.
        pool = await _fetch_network_model_pool(self.services)
        if pool is not None and pool.models:
            self._pool_models = list(pool.models)
            if (
                not self._explicit_parallel_override
                and pool.total_recommended_parallel_slots >= 1
            ):
                await self._pool.set_max_parallel(pool.total_recommended_parallel_slots)
            matched = _match_pool_model(
                pool.models, self._active_model_id or self.config.model
            )
            if matched is not None:
                self._active_model_id = matched.id
                self._weight_variant = _checkpoint_weight_variant(matched.id)
                if self._context_limit_override is None:
                    limit = clamp_context_limit(
                        matched.context_limit or matched.architecture_context_limit
                    )
                    self._resolved_context_limit = limit
                    return limit
        # 2. Fallback to local Hikari model store only.
        catalog = await _fetch_local_hikari_models(self.services)
        if catalog is not None:
            if (
                not self._explicit_parallel_override
                and catalog.recommended_parallel_slots is not None
            ):
                await self._pool.set_max_parallel(catalog.recommended_parallel_slots)
            ckpt = _select_local_checkpoint(catalog)
            if ckpt is not None:
                self._active_model_id = ckpt.id
                self._weight_variant = _checkpoint_weight_variant(ckpt.id)
                if self._context_limit_override is None:
                    limit = clamp_context_limit(
                        ckpt.context_limit or ckpt.architecture_context_limit
                    )
                    self._resolved_context_limit = limit
                    return limit
        limit = (
            clamp_context_limit(self._context_limit_override)
            if self._context_limit_override is not None
            else DEFAULT_CONTEXT_LIMIT
        )
        self._resolved_context_limit = limit
        return limit

    async def _hydrate_from_activity_if_needed(self) -> None:
        """Restore prior turns (including native tool history) from Tsuchi after a restart."""
        if self._depth > 0 or self._state.hydrated or len(self._state.messages) > 1:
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

        native_tools = set(ALL_KADAN_TOOL_NAMES)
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
                self._tools_json,
            )
            != self._state.static_prefix_digest
        ):
            raise HarnessError(
                "Internal error: Kadan static prefix invariant was violated."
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
            tools_tokens=self._tools_tokens,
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
                "Kadan LLM compaction fell back to deterministic summary: %s", exc
            )
        if not summary:
            summary = self._state.working_memory.format_deterministic_summary(
                to_compact
            )

        rebuilt = rebuild_compacted_messages(system_msg, summary, recent_tail)
        after_tokens = compute_budget_snapshot(
            rebuilt,
            context_limit=context_limit,
            tools_tokens=self._tools_tokens,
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
        is_qwen4 = is_qwen4_model_id(self._active_model_id)
        payload: dict[str, Any] = {
            "messages": self._state.working_memory.build_compaction_messages(
                dropped_messages
            ),
            "stream": False,
            "reuse_prefix": False,
            "priority": self.config.priority,
            "reasoning_effort": "low",
            "temperature": QWEN4_TEMPERATURE if is_qwen4 else INKLING_TEMPERATURE,
            "top_p": QWEN4_TOP_P if is_qwen4 else INKLING_TOP_P,
            "top_k": QWEN4_TOP_K if is_qwen4 else INKLING_TOP_K,
            "min_p": QWEN4_MIN_P if is_qwen4 else INKLING_MIN_P,
        }
        if not is_qwen4 and self._weight_variant is not None:
            payload["weight_variant"] = self._weight_variant
        async with self._pool.inference_slot():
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

    @asynccontextmanager
    async def _open_inference_stream(
        self, payload: dict[str, Any]
    ) -> AsyncIterator[Any]:
        """Route inference via Kadan Server when available, falling back to local Hikari."""
        settings = self.services.settings
        affinity_headers = {"X-Kadan-Session-Affinity": self._session_id}

        # Path 1: Connected client computer -> send to Kadan Server router first.
        if settings.kadan_server_url and not settings.offline_mode:
            router_url = (
                f"{settings.kadan_server_url.rstrip('/')}"
                "/api/network/inference/chat/completions"
            )
            server_headers = self.services.auth_headers(affinity_headers) or None
            try:
                async with self.services.client.stream(
                    "POST",
                    router_url,
                    json=payload,
                    headers=server_headers,
                    timeout=INFERENCE_TIMEOUT,
                ) as resp:
                    # Fall back to local Hikari if server lacks the federated route (404)
                    # or cannot route the request right now (503) and local fallback exists.
                    if resp.status_code not in (404, 503):
                        yield resp
                        return
                    err_bytes = await resp.aread()
                    fallback_allowed = bool(settings.local_api_url) or (
                        resp.status_code == 404
                    )
                    if not fallback_allowed:
                        yield _RelayedStreamResponse(
                            resp.status_code,
                            dict(resp.headers),
                            _single_chunk_iter(err_bytes),
                        )
                        return
            except httpx.HTTPError:
                logger.info(
                    "Kadan Server inference router unreachable; falling back to local Hikari"
                )
            base, headers = _local_fallback_hikari_endpoint(self.services)
            async with self.services.client.stream(
                "POST",
                f"{base}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=INFERENCE_TIMEOUT,
            ) as local_resp:
                yield local_resp
                return

        # Path 2: Running directly inside Kadan Server with remote connected workers.
        model_pool = getattr(self.services, "model_pool", None)
        broker = getattr(self.services, "network_agent_broker", None)
        if (
            not settings.kadan_server_url
            and not settings.offline_mode
            and model_pool is not None
            and broker is not None
            and model_pool.has_remote_members(broker=broker)
        ):
            selected = await model_pool.select_worker(
                self.services,
                payload.get("model") if isinstance(payload.get("model"), str) else None,
                affinity_key=self._session_id,
                broker=broker,
            )
            if selected is not None:
                member, matched_entry = selected
                forward_payload = (
                    {**payload, "model": matched_entry.id}
                    if payload.get("model") != matched_entry.id
                    else payload
                )
                async with model_pool.lease(member, affinity_key=self._session_id):
                    if member.role == "remote":
                        try:
                            (
                                _req_id,
                                head,
                                chunk_iter,
                            ) = await broker.open_stream_relay(
                                member.machine_id,
                                "POST",
                                "/hikari/v1/chat/completions",
                                headers={
                                    "content-type": "application/json",
                                    "accept": "text/event-stream, application/json",
                                },
                                body=json.dumps(forward_payload).encode("utf-8"),
                            )
                            yield _RelayedStreamResponse(
                                head.status, head.headers, chunk_iter
                            )
                            return
                        except ServiceError:
                            logger.warning(
                                "Remote worker %s failed before stream start; falling back to local Hikari",
                                member.computer_name,
                            )
                    else:
                        async with self.services.client.stream(
                            "POST",
                            settings.hikari_url.rstrip("/") + "/v1/chat/completions",
                            json=forward_payload,
                            headers=self.services.auth_headers() or None,
                            timeout=INFERENCE_TIMEOUT,
                        ) as host_resp:
                            yield host_resp
                            return

        # Path 3: Standalone local Hikari only.
        base, headers = _local_fallback_hikari_endpoint(self.services)
        if getattr(settings, "offline_mode", False) and getattr(
            settings, "local_api_url", None
        ):
            async with (
                httpx.AsyncClient(
                    timeout=INFERENCE_TIMEOUT, follow_redirects=False, trust_env=False
                ) as local_client,
                local_client.stream(
                    "POST",
                    f"{base}/v1/chat/completions",
                    json=payload,
                    headers=headers,
                ) as response,
            ):
                yield response
            return
        async with self.services.client.stream(
            "POST",
            f"{base}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=INFERENCE_TIMEOUT,
        ) as response:
            yield response

    async def _stream_hikari_step(
        self,
        *,
        budget: BudgetSnapshot,
    ) -> AsyncIterator[NormalizedEvent | dict[str, Any]]:
        """Stream one uncapped step from Hikari `/v1/chat/completions` (Qwen 4 or Inkling).

        Yields `NormalizedEvent(kind="reasoning_delta")` and `NormalizedEvent(kind="text_delta")`
        live as tokens arrive, and finishes by yielding `{"_step_result": ...}` with text,
        reasoning_content, tool_calls, finish_reason, repetition flag, and full telemetry.
        """
        is_qwen4 = is_qwen4_model_id(self._active_model_id)
        weight_variant = None if is_qwen4 else self._weight_variant
        raw_effort = _normalize_effort_for_model(
            self._reasoning_effort(), self._active_model_id
        )
        adapter_routing: dict[str, Any] = {}
        if not is_qwen4 and self.config.agent_key:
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
            # context (`capacity - prompt_tokens`) and the model self-regulates via effort.
            body: dict[str, Any] = {
                "messages": _wire_messages(
                    self._state.messages,
                    allow_tool_images=self._state.server_supports_tool_images,
                ),
                "tools": list(self._tool_schemas),
                "stream": True,
                "conversation_id": self._session_id,
                "reuse_prefix": True,
                "priority": self.config.priority,
                "reasoning_effort": eff,
                "temperature": QWEN4_TEMPERATURE if is_qwen4 else INKLING_TEMPERATURE,
                "top_p": QWEN4_TOP_P if is_qwen4 else INKLING_TOP_P,
                "top_k": QWEN4_TOP_K if is_qwen4 else INKLING_TOP_K,
                "min_p": QWEN4_MIN_P if is_qwen4 else INKLING_MIN_P,
            }
            if self._active_model_id:
                body["model"] = self._active_model_id
            if weight_variant is not None:
                body["weight_variant"] = weight_variant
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
                async with (
                    self._pool.inference_slot(),
                    self._open_inference_stream(payload) as response,
                ):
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
            tools_tokens=self._tools_tokens,
            reserved_output_tokens=DEFAULT_OUTPUT_RESERVE_TOKENS,
            anchor=self._state.token_anchor,
        )
        if force or budget.needs_prune:
            pruned, prune_meta = prune_history_for_headroom(
                self._state.messages,
                context_limit=context_limit,
                tools_tokens=self._tools_tokens,
                force=force,
            )
            if prune_meta.get("changed"):
                self._state.messages = pruned
                self._state.token_anchor.reset()
                self._assert_prefix_invariant()
                budget = compute_budget_snapshot(
                    self._state.messages,
                    context_limit=context_limit,
                    tools_tokens=self._tools_tokens,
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
                    tools_tokens=self._tools_tokens,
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

    async def _run_subagent_op(
        self, op_coro: Any
    ) -> AsyncIterator[NormalizedEvent | dict[str, Any]]:
        """Await a SubagentManager operation while streaming live child events immediately."""
        task: asyncio.Task[Any] = asyncio.create_task(op_coro)
        try:
            while not task.done():
                event_wait = asyncio.create_task(self._live_subagent_events.get())
                done_set, _pending = await asyncio.wait(
                    {task, event_wait}, return_when=asyncio.FIRST_COMPLETED
                )
                if event_wait in done_set:
                    yield event_wait.result()
                else:
                    event_wait.cancel()
                    with suppress(asyncio.CancelledError):
                        await event_wait
            while not self._live_subagent_events.empty():
                yield self._live_subagent_events.get_nowait()
            yield {"_subagent_op_result": task.result()}
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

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
            subagent_note: str | None = None
            if self._can_spawn_subagents:
                remaining_depth = max(0, self._pool.max_depth - self._depth)
                subagent_note = (
                    f"up to {self._pool.max_parallel} parallel, "
                    f"max_active={self._pool.max_active_subagents}, "
                    f"remaining_depth={remaining_depth}"
                )
                if self._pool_models:
                    model_bits = ", ".join(
                        f"{m.id} ({m.label}, {m.recommended_parallel_slots} slot{'s' if m.recommended_parallel_slots != 1 else ''})"
                        for m in self._pool_models
                    )
                    subagent_note += (
                        f"; available_models=[{model_bits}]"
                        " (pass optional `model` on any run_subagents task to run different models in parallel across workers)"
                    )
            workspace_ctx = await asyncio.to_thread(
                build_workspace_context,
                self.config.working_dir,
                subagent_note=subagent_note,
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
                validated, err_payload = validate_tool_arguments(
                    tool_name, raw_args, allowed_tools=self._allowed_tool_names
                )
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

                    # Upward coordination: subagent pauses and asks its parent coordinator.
                    if tool_name == "ask_parent":
                        assert isinstance(validated, AskParentArgs)
                        req_id = f"kadan-parent-q-{step}-{call_id}"
                        options_payload = [
                            {"label": opt, "value": opt} for opt in validated.options
                        ]
                        yield NormalizedEvent(
                            kind="pending_question",
                            request_id=req_id,
                            title=validated.title,
                            text=validated.question,
                            tool_name="ask_parent",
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
                                "name": "ask_parent",
                                "content": f"Parent answered: {answer_text}",
                            }
                        )
                        self._state.recent_steps.append(
                            StepRecord(
                                tool_name="ask_parent",
                                signature=f"ask_parent:{validated.question[:60]}",
                                is_error=False,
                                summary=f"parent answered: {answer_text[:120]}",
                            )
                        )
                        nudges_since_progress = 0
                        yield NormalizedEvent(
                            kind="tool_result",
                            call_id=call_id,
                            tool_name="ask_parent",
                            text=f"Parent answered: {answer_text}",
                            is_error=False,
                        )
                        continue

                    # Downward parallel DAG subagent orchestration.
                    if tool_name in (
                        "run_subagents",
                        "answer_subagents",
                        "message_subagent",
                        "cancel_subagent",
                    ):
                        assert self._subagents is not None
                        op_result: Any = None
                        if tool_name == "run_subagents":
                            assert isinstance(validated, RunSubagentsArgs)
                            coro = self._subagents.run_batch(
                                validated.tasks, interrupt_event=self._interrupted
                            )
                        elif tool_name == "answer_subagents":
                            assert isinstance(validated, AnswerSubagentsArgs)
                            coro = self._subagents.answer_batch(
                                [(item.id, item.answer) for item in validated.answers],
                                interrupt_event=self._interrupted,
                            )
                        elif tool_name == "message_subagent":
                            assert isinstance(validated, MessageSubagentArgs)
                            coro = self._subagents.message_one(
                                validated.id,
                                validated.message,
                                interrupt_event=self._interrupted,
                            )
                        else:
                            assert isinstance(validated, CancelSubagentArgs)
                            coro = self._subagents.cancel_one(
                                validated.id, reason=validated.reason
                            )

                        async for item in self._run_subagent_op(coro):
                            if isinstance(item, NormalizedEvent):
                                yield item
                            else:
                                op_result = item["_subagent_op_result"]

                        if self._interrupted.is_set():
                            yield NormalizedEvent(
                                kind="turn_completed",
                                text=final_text,
                                terminal_status="interrupted",
                            )
                            return

                        if isinstance(op_result, tuple):
                            payload_dict, sub_changes = op_result
                        else:
                            payload_dict, sub_changes = op_result, []

                        for rel_path, change_type in sub_changes:
                            self._state.working_memory.record_file_change(
                                rel_path, change_type
                            )
                        is_err = not bool(payload_dict.get("ok", True))
                        out_text = json.dumps(payload_dict, ensure_ascii=False)
                        self._state.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "name": tool_name,
                                "content": out_text,
                            }
                        )
                        if not is_err:
                            nudges_since_progress = 0
                            self._state.working_memory.clear_blockers()
                        else:
                            self._state.working_memory.record_blocker(
                                f"{tool_name}: {out_text[:180]}"
                            )
                        self._state.recent_steps.append(
                            StepRecord(
                                tool_name=tool_name,
                                signature=f"{tool_name}:{out_text[:120]}",
                                is_error=is_err,
                                summary=out_text[:160],
                            )
                        )
                        self._state.recent_steps = self._state.recent_steps[-16:]
                        yield NormalizedEvent(
                            kind="tool_result",
                            call_id=call_id,
                            tool_name=tool_name,
                            text=out_text,
                            is_error=is_err,
                            raw={"subagent_batch": payload_dict},
                        )
                        continue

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


InklingHarnessSession = KadanHarnessSession


class KadanHarnessAdapter(HarnessAdapter):
    """First-party Kadan coding harness backed by Hikari (Qwen 4 35B or Inkling 2 Mini)."""

    harness_id = KADAN_HARNESS_ID
    display_name = "Kadan"
    description = "Kadan Server model."

    def __init__(self, *, max_steps: int | None = None):
        self._max_steps = max_steps
        self._thread_states: dict[UUID, KadanSessionState] = {}

    def get_session_state(self, thread_id: UUID) -> KadanSessionState:
        state = self._thread_states.get(thread_id)
        if state is None:
            state = KadanSessionState()
            self._thread_states[thread_id] = state
        return state

    def drop_session_state(self, thread_id: UUID) -> None:
        self._thread_states.pop(thread_id, None)

    async def check_availability(self, services: LocalServices) -> HarnessAvailability:
        if getattr(services.settings, "offline_mode", False) and not getattr(
            services.settings, "local_api_url", None
        ):
            fallback_models = _offline_fallback_models(services)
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
                models=fallback_models,
                default_model=fallback_models[0].id,
                supports_steer=True,
                supports_resume=True,
                supports_approvals=True,
                supports_questions=True,
                supports_images=True,
            )
        # 1. Server-first: ask Kadan Server for the unified multi-worker model pool.
        pool = await _fetch_network_model_pool(services)
        if pool is not None and any(m.available for m in pool.models):
            pool_models = [
                HarnessModelInfo(
                    id=m.id,
                    label=m.label or _model_label(m.id),
                    description="Kadan Server coding model.",
                    options=(
                        dict(m.options)
                        if m.options
                        else {"reasoning_effort": _effort_levels_for_model(m.id)}
                    ),
                    default_options=(
                        dict(m.default_options)
                        if m.default_options
                        else {"reasoning_effort": INKLING_DEFAULT_EFFORT}
                    ),
                    available=m.available,
                    unavailable_reason=m.unavailable_reason,
                )
                for m in pool.models
            ]
            # If this client computer also runs a local Hikari model (e.g. Qwen 4 35B),
            # remember it and merge it into the pool view even before the server's next
            # heartbeat registration completes (for instance right after a server restart).
            if getattr(services.settings, "local_api_url", None):
                local_catalog = await _fetch_local_hikari_models(
                    services, local_only=True
                )
                local_ckpt = (
                    _select_local_checkpoint(local_catalog)
                    if local_catalog is not None
                    else None
                )
                if local_ckpt is not None:
                    local_info = HarnessModelInfo(
                        id=local_ckpt.id,
                        label=_model_label(local_ckpt.id),
                        description="Kadan Server coding model.",
                        options={
                            "reasoning_effort": _effort_levels_for_model(local_ckpt.id)
                        },
                        default_options={"reasoning_effort": INKLING_DEFAULT_EFFORT},
                        available=True,
                    )
                    _remember_local_model(services, local_info)
                    if (
                        local_ckpt.status == "complete"
                        and local_ckpt.inference_available
                    ):
                        existing_idx = next(
                            (
                                idx
                                for idx, item in enumerate(pool_models)
                                if item.id == local_ckpt.id
                            ),
                            None,
                        )
                        if existing_idx is None:
                            pool_models.append(local_info)
                        elif not pool_models[existing_idx].available:
                            pool_models[existing_idx] = local_info
                        pool_models.sort(key=lambda item: not item.available)
                        merged_summaries = list(pool.models)
                        if not any(m.id == local_ckpt.id for m in merged_summaries):
                            merged_summaries.append(
                                PooledModelSummary(
                                    id=local_ckpt.id,
                                    label=local_info.label,
                                    context_limit=local_ckpt.context_limit or 32768,
                                    architecture_context_limit=(
                                        local_ckpt.architecture_context_limit or 65536
                                    ),
                                    options=dict(local_info.options),
                                    default_options=dict(local_info.default_options),
                                    worker_count=1,
                                    recommended_parallel_slots=1,
                                    worker_names=[],
                                    available=True,
                                )
                            )
                            _remember_pool_models(services, merged_summaries)
            first_ready = next(
                (m.id for m in pool_models if m.available), pool_models[0].id
            )
            return HarnessAvailability(
                harness_id=self.harness_id,
                display_name=self.display_name,
                description=self.description,
                installed=True,
                binary_path=None,
                auth=HarnessAuthStatus(
                    status="ready",
                    login_method="local",
                    account_label="Kadan Server",
                    message="Ready on Kadan Server.",
                ),
                models=pool_models,
                default_model=pool.default_model_id or first_ready,
                supports_steer=True,
                supports_resume=True,
                supports_approvals=True,
                supports_questions=True,
                supports_images=True,
            )

        # 2. Fallback to local Hikari model store only.
        catalog = await _fetch_local_hikari_models(services)
        if catalog is None:
            fallback_models = _offline_fallback_models(services)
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
                models=fallback_models,
                default_model=fallback_models[0].id,
                supports_steer=True,
                supports_resume=True,
                supports_approvals=True,
                supports_questions=True,
                supports_images=True,
            )

        ckpt = _select_local_checkpoint(catalog)
        model_id = (
            ckpt.id
            if ckpt is not None
            else (catalog.selected_model_id or INKLING_DEFAULT_MODEL_ID)
        )
        local_ready = bool(
            ckpt is not None
            and ckpt.status == "complete"
            and ckpt.inference_available
        )
        local_model_info = HarnessModelInfo(
            id=model_id,
            label=_model_label(model_id),
            description="Kadan Server coding model.",
            options={"reasoning_effort": _effort_levels_for_model(model_id)},
            default_options={"reasoning_effort": INKLING_DEFAULT_EFFORT},
            available=local_ready,
            unavailable_reason=None if local_ready else "Offline",
        )
        if ckpt is not None or catalog.selected_model_id:
            _remember_local_model(services, local_model_info)
        models = [local_model_info]
        # When falling back to local-only while server is offline/unreachable,
        # keep previously known server models visible as greyed-out (unavailable).
        if getattr(services.settings, "offline_mode", False) or getattr(
            services.settings, "kadan_server_url", None
        ):
            for cached in _load_cached_pool_models(services):
                if cached.id == model_id:
                    continue
                models.append(
                    HarnessModelInfo(
                        id=cached.id,
                        label=cached.label or _model_label(cached.id),
                        description="Kadan Server coding model.",
                        options=(
                            dict(cached.options)
                            if cached.options
                            else {
                                "reasoning_effort": _effort_levels_for_model(cached.id)
                            }
                        ),
                        default_options=(
                            dict(cached.default_options)
                            if cached.default_options
                            else {"reasoning_effort": INKLING_DEFAULT_EFFORT}
                        ),
                        available=False,
                        unavailable_reason="Offline",
                    )
                )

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
    ) -> KadanHarnessSession:
        state = self.get_session_state(config.thread_id)
        return KadanHarnessSession(
            config,
            services,
            state=state,
            max_steps=self._max_steps,
        )


InklingHarnessAdapter = KadanHarnessAdapter

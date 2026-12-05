"""Lean, low-friction coding tool surface tailored for Inkling 2 Mini.

Every tool schema is hand-crafted, minimal, and canonical (~650 tokens vs ~1,774
tokens for verbose auto-generated schemas) so Hikari's static system+tool prefix
stays strictly byte-identical and lightweight across turns and threads.

Capabilities:
- 9 crisp coding tools: read_file, find_files, search_text, edit_file, write_file
  (with optional append), run_command, git_inspect, view_image (native mmproj
  multimodal tool result), and ask_user.
- Null-tolerant argument normalization so explicit `null` for optional fields never
  causes needless validation failures.
- Trailing-whitespace-tolerant unique edit fallback plus nearby-line mismatch hints.
- Proper recursive `**/` glob matching in find_files.
- Head/tail bounded output capture (24k chars) and clean process-group teardown.
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import fnmatch
import json
import os
import re
import shutil
import signal
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..runner.agent_inference import unique_fields

MAX_TOOL_RESULT_CHARS = 24_000
MAX_CHATTY_TOOL_RESULT_CHARS = 14_000
DEFAULT_READ_LINES = 300
MAX_READ_LINES = 600
MAX_FIND_RESULTS = 150
MAX_SEARCH_MATCHES = 80
DEFAULT_COMMAND_TIMEOUT_SECONDS = 120
MAX_COMMAND_TIMEOUT_SECONDS = 600
MAX_VIEW_IMAGE_BYTES = 20 * 1024 * 1024
MAX_VIEW_IMAGE_PIXELS = 16_777_216

IGNORED_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".next",
        ".turbo",
    }
)

READ_ONLY_TOOLS = frozenset(
    {"read_file", "find_files", "search_text", "git_inspect", "view_image"}
)


class _InklingToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_defaults(cls, data: Any) -> Any:
        """Allow explicit null for optional fields that have a non-None default."""
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        for name, field_info in cls.model_fields.items():
            if (
                name in cleaned
                and cleaned[name] is None
                and not field_info.is_required()
                and (
                    field_info.default is not None
                    or field_info.default_factory is not None
                )
            ):
                cleaned.pop(name)
        return cleaned


class ReadFileArgs(_InklingToolArgs):
    path: str = Field(min_length=1, max_length=1024)
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class FindFilesArgs(_InklingToolArgs):
    pattern: str = Field(default="**/*", min_length=1, max_length=256)
    path: str = Field(default=".", min_length=1, max_length=1024)
    max_results: int = Field(default=100, ge=1, le=MAX_FIND_RESULTS)


class SearchTextArgs(_InklingToolArgs):
    query: str = Field(min_length=1, max_length=512)
    path: str = Field(default=".", min_length=1, max_length=1024)
    glob: str | None = Field(default=None, max_length=128)
    is_regex: bool = Field(default=False)
    case_sensitive: bool = Field(default=False)
    max_matches: int = Field(default=50, ge=1, le=MAX_SEARCH_MATCHES)


class EditFileArgs(_InklingToolArgs):
    path: str = Field(min_length=1, max_length=1024)
    old_text: str = Field(min_length=1, max_length=200_000)
    new_text: str = Field(max_length=200_000)
    replace_all: bool = Field(default=False)


class WriteFileArgs(_InklingToolArgs):
    path: str = Field(min_length=1, max_length=1024)
    content: str = Field(max_length=500_000)
    append: bool = Field(default=False)


class RunCommandArgs(_InklingToolArgs):
    command: str = Field(min_length=1, max_length=8000)
    cwd: str | None = Field(default=None, max_length=1024)
    timeout_seconds: int = Field(
        default=DEFAULT_COMMAND_TIMEOUT_SECONDS,
        ge=1,
        le=MAX_COMMAND_TIMEOUT_SECONDS,
    )


class GitInspectArgs(_InklingToolArgs):
    mode: Literal["status", "diff", "log"] = Field(default="status")
    path: str | None = Field(default=None, max_length=1024)
    staged: bool = Field(default=False)
    max_commits: int = Field(default=10, ge=1, le=30)


class ViewImageArgs(_InklingToolArgs):
    path: str = Field(min_length=1, max_length=1024)
    note: str | None = Field(default=None, max_length=500)


class AskUserArgs(_InklingToolArgs):
    question: str = Field(min_length=1, max_length=4000)
    title: str = Field(default="Question", min_length=1, max_length=120)
    options: list[str] = Field(default_factory=list, max_length=8)


class AskParentArgs(_InklingToolArgs):
    question: str = Field(min_length=1, max_length=4000)
    title: str = Field(default="Subagent question", min_length=1, max_length=120)
    options: list[str] = Field(default_factory=list, max_length=8)


SubagentRole = Literal["researcher", "coder", "reviewer", "lead"]
SubagentEffort = Literal["auto", "none", "minimal", "low", "medium", "high", "xhigh"]


class SubagentTaskSpec(_InklingToolArgs):
    id: str | None = Field(default=None, min_length=1, max_length=64)
    role: SubagentRole = Field(default="coder")
    task: str = Field(min_length=1, max_length=16_000)
    depends_on: list[str] = Field(default_factory=list, max_length=16)
    owned_paths: list[str] = Field(default_factory=list, max_length=32)
    reasoning_effort: SubagentEffort = Field(default="auto")
    model: str | None = Field(default=None, min_length=1, max_length=200)


class RunSubagentsArgs(_InklingToolArgs):
    tasks: list[SubagentTaskSpec] = Field(min_length=1, max_length=12)


class SubagentAnswerItem(_InklingToolArgs):
    id: str = Field(min_length=1, max_length=64)
    answer: str = Field(min_length=1, max_length=8000)


class AnswerSubagentsArgs(_InklingToolArgs):
    answers: list[SubagentAnswerItem] = Field(min_length=1, max_length=12)


class MessageSubagentArgs(_InklingToolArgs):
    id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=16_000)


class CancelSubagentArgs(_InklingToolArgs):
    id: str = Field(min_length=1, max_length=64)
    reason: str | None = Field(default=None, max_length=500)


TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "read_file": ReadFileArgs,
    "find_files": FindFilesArgs,
    "search_text": SearchTextArgs,
    "edit_file": EditFileArgs,
    "write_file": WriteFileArgs,
    "run_command": RunCommandArgs,
    "git_inspect": GitInspectArgs,
    "view_image": ViewImageArgs,
    "ask_user": AskUserArgs,
    "ask_parent": AskParentArgs,
    "run_subagents": RunSubagentsArgs,
    "answer_subagents": AnswerSubagentsArgs,
    "message_subagent": MessageSubagentArgs,
    "cancel_subagent": CancelSubagentArgs,
}


def _fn_schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "object",
        "properties": {k: properties[k] for k in sorted(properties)},
        "additionalProperties": False,
    }
    if required:
        params["required"] = sorted(required)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params,
        },
    }


# Hand-crafted minimal, immutable schemas (~650 tokens total vs ~1,774 from Pydantic).
INKLING_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    _fn_schema(
        "read_file",
        "Read 1-based line ranges from a file (up to 600 lines per call).",
        {
            "path": {
                "type": "string",
                "description": "File path (relative to working_dir or absolute).",
            },
            "start_line": {
                "type": "integer",
                "description": "1-based start line (default 1).",
            },
            "end_line": {
                "type": "integer",
                "description": "1-based inclusive end line.",
            },
        },
        required=["path"],
    ),
    _fn_schema(
        "find_files",
        "List files matching a glob pattern (skips .git and build dirs).",
        {
            "pattern": {
                "type": "string",
                "description": "Glob pattern (default '**/*').",
            },
            "path": {"type": "string", "description": "Directory path (default '.')."},
            "max_results": {
                "type": "integer",
                "description": "Max files (default 100).",
            },
        },
    ),
    _fn_schema(
        "search_text",
        "Search text or regex across files, returning path:line matches.",
        {
            "query": {"type": "string", "description": "Search text or regex."},
            "path": {
                "type": "string",
                "description": "Directory or file path (default '.').",
            },
            "glob": {
                "type": "string",
                "description": "Optional filename glob (e.g. '*.py').",
            },
            "is_regex": {"type": "boolean", "description": "Treat query as regex."},
            "case_sensitive": {
                "type": "boolean",
                "description": "Match case strictly.",
            },
            "max_matches": {"type": "integer", "description": "Max hits (default 50)."},
        },
        required=["query"],
    ),
    _fn_schema(
        "edit_file",
        "Replace an exact snippet in an existing file. Returns nearby lines on mismatch.",
        {
            "path": {
                "type": "string",
                "description": "Existing file path (relative or absolute).",
            },
            "old_text": {"type": "string", "description": "Existing text to replace."},
            "new_text": {"type": "string", "description": "Replacement text."},
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence.",
            },
        },
        required=["path", "old_text", "new_text"],
    ),
    _fn_schema(
        "write_file",
        "Create, overwrite, or append to a file.",
        {
            "path": {
                "type": "string",
                "description": "File path to write (relative or absolute).",
            },
            "content": {
                "type": "string",
                "description": "File content to write or append.",
            },
            "append": {
                "type": "boolean",
                "description": "Append to existing file instead of overwriting.",
            },
        },
        required=["path", "content"],
    ),
    _fn_schema(
        "run_command",
        "Run a shell command with timeout and bounded output.",
        {
            "command": {"type": "string", "description": "Shell command to run."},
            "cwd": {
                "type": "string",
                "description": "Optional working directory (relative or absolute).",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Timeout in seconds (default 120, max 600).",
            },
        },
        required=["command"],
    ),
    _fn_schema(
        "git_inspect",
        "Read-only Git status, diff, or commit log.",
        {
            "mode": {"type": "string", "enum": ["status", "diff", "log"]},
            "path": {"type": "string", "description": "Optional path filter."},
            "staged": {
                "type": "boolean",
                "description": "Show staged diff (--cached).",
            },
            "max_commits": {
                "type": "integer",
                "description": "Max commits for log (default 10).",
            },
        },
    ),
    _fn_schema(
        "view_image",
        "Inspect a PNG or JPEG image file (e.g. rendered UI or game screenshot) using vision.",
        {
            "path": {
                "type": "string",
                "description": "Path to a PNG or JPEG file (relative or absolute).",
            },
            "note": {
                "type": "string",
                "description": "Optional note about what to inspect.",
            },
        },
        required=["path"],
    ),
    _fn_schema(
        "ask_user",
        "Pause and ask the user a clarifying question when blocked on a decision.",
        {
            "question": {"type": "string", "description": "Plain-language question."},
            "title": {"type": "string", "description": "Short heading."},
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional clickable choices.",
            },
        },
        required=["question"],
    ),
)

INKLING_TOOL_NAMES: tuple[str, ...] = tuple(
    item["function"]["name"] for item in INKLING_TOOL_SCHEMAS
)

ASK_PARENT_TOOL_SCHEMA: dict[str, Any] = _fn_schema(
    "ask_parent",
    "Pause and ask your parent coordinator a clarifying question or request a scope change.",
    {
        "question": {
            "type": "string",
            "description": "Concise question for the parent.",
        },
        "title": {"type": "string", "description": "Short heading."},
        "options": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Optional suggested answers.",
        },
    },
    required=["question"],
)

SUBAGENT_PARENT_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    _fn_schema(
        "run_subagents",
        (
            "Launch one or more subagents in parallel or in ordered dependency waves. "
            "Assign disjoint owned_paths to concurrent writers, or use depends_on for sequential ordering."
        ),
        {
            "tasks": {
                "type": "array",
                "description": "Subagent tasks to run as a dependency DAG.",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["task"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "Short task ID used by depends_on and follow-ups.",
                        },
                        "role": {
                            "type": "string",
                            "enum": ["researcher", "coder", "reviewer", "lead"],
                            "description": "researcher/reviewer are read-only; coder edits owned_paths; lead can also spawn subagents.",
                        },
                        "task": {
                            "type": "string",
                            "description": "Self-contained instructions and acceptance criteria.",
                        },
                        "depends_on": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Task IDs that must finish before this task starts.",
                        },
                        "owned_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Files or folders this task may edit (empty = read-only).",
                        },
                        "reasoning_effort": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "none",
                                "minimal",
                                "low",
                                "medium",
                                "high",
                                "xhigh",
                            ],
                            "description": "Thinking effort ('auto' picks low for researcher, high for coder/lead/reviewer).",
                        },
                        "model": {
                            "type": "string",
                            "description": "Optional model ID from available pool models (defaults to parent model).",
                        },
                    },
                },
            },
        },
        required=["tasks"],
    ),
    _fn_schema(
        "answer_subagents",
        "Answer paused subagents' ask_parent questions and wait for the next batch update.",
        {
            "answers": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "answer"],
                    "properties": {
                        "id": {"type": "string", "description": "Subagent ID."},
                        "answer": {
                            "type": "string",
                            "description": "Your answer or guidance.",
                        },
                    },
                },
                "description": "Answers keyed by paused subagent ID.",
            },
        },
        required=["answers"],
    ),
    _fn_schema(
        "message_subagent",
        "Send a follow-up instruction or revision request to an existing subagent, reusing its context.",
        {
            "id": {"type": "string", "description": "Existing subagent ID."},
            "message": {"type": "string", "description": "Follow-up task or feedback."},
        },
        required=["id", "message"],
    ),
    _fn_schema(
        "cancel_subagent",
        "Cancel a running, paused, or queued subagent and any dependent tasks.",
        {
            "id": {"type": "string", "description": "Subagent ID to cancel."},
            "reason": {"type": "string", "description": "Optional brief reason."},
        },
        required=["id"],
    ),
)

_CORE_WORK_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = tuple(
    item for item in INKLING_TOOL_SCHEMAS if item["function"]["name"] != "ask_user"
)

COORDINATOR_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    INKLING_TOOL_SCHEMAS + SUBAGENT_PARENT_TOOL_SCHEMAS
)
SUBAGENT_LEAF_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = _CORE_WORK_TOOL_SCHEMAS + (
    ASK_PARENT_TOOL_SCHEMA,
)
SUBAGENT_LEAD_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    SUBAGENT_LEAF_TOOL_SCHEMAS + SUBAGENT_PARENT_TOOL_SCHEMAS
)

ALL_KADAN_TOOL_NAMES: tuple[str, ...] = tuple(TOOL_ARG_MODELS.keys())


def canonical_tool_schemas_json(
    schemas: tuple[dict[str, Any], ...] = INKLING_TOOL_SCHEMAS,
) -> str:
    """Stable canonical JSON of static tool schemas for prefix digest verification."""
    return json.dumps(
        list(schemas),
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
    )


def cap_tool_output(
    text: str, *, max_chars: int = MAX_TOOL_RESULT_CHARS
) -> tuple[str, bool]:
    """Bound tool output using head+tail preservation before entering prompt history."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    total = len(text)
    notice_budget = 140
    usable = max(64, max_chars - notice_budget)
    head_len = int(usable * 0.6)
    tail_len = max(16, usable - head_len)
    omitted = max(0, total - head_len - tail_len)
    notice = (
        f"\n... [output truncated: omitted {omitted} of {total} chars; "
        "narrow your command, path, or line range] ...\n"
    )
    bounded = text[:head_len].rstrip("\n") + notice + text[-tail_len:].lstrip("\n")
    return bounded, True


def validate_tool_arguments(
    tool_name: str,
    raw_arguments: Any,
    *,
    allowed_tools: tuple[str, ...] | frozenset[str] | set[str] | None = None,
) -> tuple[BaseModel | None, dict[str, Any] | None]:
    """Validate model tool arguments and return guided recovery diagnostics on error."""
    valid_names = (
        tuple(allowed_tools) if allowed_tools is not None else INKLING_TOOL_NAMES
    )
    model_cls = (
        TOOL_ARG_MODELS.get(tool_name)
        if (allowed_tools is None or tool_name in allowed_tools)
        else None
    )
    if model_cls is None:
        return None, {
            "ok": False,
            "error_type": "unknown_tool",
            "tool": tool_name,
            "valid_tools": list(valid_names),
            "hint": "Call one of the declared tools in valid_tools.",
        }
    parsed: Any = raw_arguments
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed, object_pairs_hook=unique_fields)
        except ValueError as exc:
            return None, {
                "ok": False,
                "error_type": "invalid_json",
                "tool": tool_name,
                "problems": [
                    {"field": "arguments", "code": "json_invalid", "message": str(exc)}
                ],
                "hint": "Arguments must be a valid JSON object matching the tool schema.",
            }
    if not isinstance(parsed, dict):
        return None, {
            "ok": False,
            "error_type": "invalid_arguments",
            "tool": tool_name,
            "problems": [
                {
                    "field": "arguments",
                    "code": "dict_type",
                    "message": "Tool arguments must be a JSON object.",
                }
            ],
            "hint": "Pass a JSON object with the required fields for this tool.",
        }
    try:
        return model_cls.model_validate(parsed), None
    except ValidationError as exc:
        problems = [
            {
                "field": ".".join(str(p) for p in err["loc"][:4]) or "arguments",
                "code": err["type"],
                "message": err["msg"],
            }
            for err in exc.errors(
                include_url=False, include_input=False, include_context=False
            )[:6]
        ]
        hint = (
            "No tool was executed. Correct the arguments using the bound tool schema; "
            "do not repeat the unchanged call."
        )
        if tool_name == "run_command" and any(
            p["field"] == "command"
            and (
                p["code"] == "string_too_long"
                or "at most" in p["message"].lower()
                or "exceed" in p["message"].lower()
                or "too long" in p["message"].lower()
            )
            for p in problems
        ):
            hint = (
                "The command exceeds the length limit. Write long scripts or file "
                "contents with write_file (or edit_file) first, then execute them with "
                "run_command."
            )
        return None, {
            "ok": False,
            "error_type": "invalid_arguments",
            "tool": tool_name,
            "problems": problems,
            "hint": hint,
        }


def resolve_workspace_path(working_dir: Path, path_str: str) -> Path:
    """Resolve `path_str` relative to `working_dir` (expanding `~` and allowing absolute paths)."""
    cleaned = path_str.strip()
    if not cleaned:
        raise ValueError("Path must not be empty.")
    raw = Path(cleaned).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    return (working_dir.resolve() / raw).resolve()


def _relative_display(root: Path, target: Path) -> str:
    try:
        return str(target.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(target)


def glob_matches(rel_posix: str, pattern: str) -> bool:
    """Match a POSIX relative path against a glob pattern with proper `**/` semantics."""
    pat = pattern.strip().lstrip("./")
    if not pat or pat in ("*", "**", "**/*"):
        return True
    path_parts = tuple(p for p in rel_posix.split("/") if p)
    pat_parts = tuple(p for p in pat.split("/") if p)

    # Simple filename-only pattern (no `/`) matches either basename or full path.
    if len(pat_parts) == 1 and pat_parts[0] != "**":
        return fnmatch.fnmatch(path_parts[-1], pat_parts[0]) or fnmatch.fnmatch(
            rel_posix, pat_parts[0]
        )

    def _match(pi: int, qi: int) -> bool:
        while qi < len(pat_parts):
            seg = pat_parts[qi]
            if seg == "**":
                # Zero or more path segments.
                if qi + 1 == len(pat_parts):
                    return True
                for next_pi in range(pi, len(path_parts) + 1):
                    if _match(next_pi, qi + 1):
                        return True
                return False
            if pi >= len(path_parts) or not fnmatch.fnmatch(path_parts[pi], seg):
                return False
            pi += 1
            qi += 1
        return pi == len(path_parts)

    return _match(0, 0)


def find_nearby_lines(
    content: str, needle: str, *, max_candidates: int = 2, context_lines: int = 2
) -> list[dict[str, Any]]:
    """Find the closest matching line windows in `content` when `edit_file` misses."""
    file_lines = content.splitlines()
    if not file_lines:
        return []
    needle_lines = needle.splitlines() or [needle]
    window = max(1, min(len(needle_lines), len(file_lines)))
    needle_norm = "\n".join(line.strip() for line in needle_lines)
    scored: list[tuple[float, int, int]] = []
    step = 1 if len(file_lines) <= 2000 else max(1, len(file_lines) // 2000)
    for idx in range(0, len(file_lines) - window + 1, step):
        chunk = "\n".join(line.strip() for line in file_lines[idx : idx + window])
        ratio = difflib.SequenceMatcher(None, needle_norm, chunk).ratio()
        if ratio >= 0.35:
            scored.append((ratio, idx, idx + window))
    scored.sort(key=lambda item: item[0], reverse=True)

    results: list[dict[str, Any]] = []
    used_ranges: list[tuple[int, int]] = []
    for ratio, start_idx, end_idx in scored:
        if any(not (end_idx <= s or start_idx >= e) for s, e in used_ranges):
            continue
        used_ranges.append((start_idx, end_idx))
        ctx_start = max(0, start_idx - context_lines)
        ctx_end = min(len(file_lines), end_idx + context_lines)
        numbered = "\n".join(
            f"{ln}: {file_lines[ln - 1]}" for ln in range(ctx_start + 1, ctx_end + 1)
        )
        results.append(
            {
                "start_line": ctx_start + 1,
                "end_line": ctx_end,
                "similarity": round(ratio, 3),
                "snippet": numbered,
            }
        )
        if len(results) >= max_candidates:
            break
    return results


def _find_trailing_ws_unique_span(content: str, needle: str) -> tuple[int, int] | None:
    """If `needle` misses only due to trailing whitespace per line, find its unique byte span."""
    needle_lines = needle.splitlines()
    if not needle_lines:
        return None
    norm_needle = [line.rstrip(" \t") for line in needle_lines]
    file_lines_ke = content.splitlines(keepends=True)
    if len(file_lines_ke) < len(norm_needle):
        return None
    norm_file = [line.rstrip("\r\n").rstrip(" \t") for line in file_lines_ke]
    window = len(norm_needle)

    matches: list[int] = []
    for idx in range(len(norm_file) - window + 1):
        if norm_file[idx : idx + window] == norm_needle:
            matches.append(idx)
            if len(matches) > 1:
                return None
    if len(matches) != 1:
        return None

    start_line = matches[0]
    start_char = sum(len(file_lines_ke[i]) for i in range(start_line))
    end_char = sum(len(file_lines_ke[i]) for i in range(start_line + window))
    # Preserve the trailing newline behavior of `needle`.
    if not needle.endswith(("\n", "\r")):
        last_line = file_lines_ke[start_line + window - 1]
        if last_line.endswith("\r\n"):
            end_char -= 2
        elif last_line.endswith(("\n", "\r")):
            end_char -= 1
    return start_char, end_char


@dataclass
class ToolExecutionResult:
    ok: bool
    output: str
    is_error: bool = False
    truncated: bool = False
    file_change: tuple[str, Literal["created", "modified"]] | None = None
    exit_code: int | None = None
    image_data_url: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


def normalize_owned_path(working_dir: Path, raw_path: str) -> str:
    """Normalize an owned path relative to `working_dir` as a clean POSIX path ('.' for root)."""
    resolved = resolve_workspace_path(working_dir, raw_path)
    root = working_dir.resolve()
    try:
        rel = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"Owned path '{raw_path}' must stay inside the project directory."
        ) from exc
    return rel or "."


def paths_overlap(path_a: str, path_b: str) -> bool:
    """Return True when two normalized POSIX relative paths are equal or nested."""
    a = path_a.strip().rstrip("/") or "."
    b = path_b.strip().rstrip("/") or "."
    if a == "." or b == "." or a == b:
        return True
    return a.startswith(b + "/") or b.startswith(a + "/")


def is_path_within(path: str, allowed_roots: tuple[str, ...]) -> bool:
    """Return True iff normalized relative `path` is equal to or inside one of `allowed_roots`."""
    norm = path.strip().rstrip("/") or "."
    for root in allowed_roots:
        r = root.strip().rstrip("/") or "."
        if r == "." or norm == r or norm.startswith(r + "/"):
            return True
    return False


class InklingToolset:
    """Executes Kadan coding tools inside a single bound workspace directory."""

    def __init__(
        self,
        working_dir: str | Path,
        *,
        max_output_chars: int = MAX_TOOL_RESULT_CHARS,
        max_chatty_output_chars: int = MAX_CHATTY_TOOL_RESULT_CHARS,
        owned_paths: tuple[str, ...] | list[str] | None = None,
        command_lock: asyncio.Lock | None = None,
    ):
        self.working_dir = Path(working_dir).resolve()
        self.max_output_chars = max_output_chars
        self.max_chatty_output_chars = min(max_output_chars, max_chatty_output_chars)
        self.owned_paths: tuple[str, ...] | None = (
            tuple(normalize_owned_path(self.working_dir, p) for p in owned_paths)
            if owned_paths is not None
            else None
        )
        self._command_lock = command_lock
        self._active_procs: set[asyncio.subprocess.Process] = set()

    def _check_write_ownership(self, target: Path) -> ToolExecutionResult | None:
        if self.owned_paths is None:
            return None
        rel = _relative_display(self.working_dir, target)
        try:
            norm = target.resolve().relative_to(self.working_dir).as_posix() or "."
        except ValueError:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=(
                    f"Write blocked: '{rel}' is outside the workspace directory. "
                    "Call ask_parent if you need guidance."
                ),
            )
        if not self.owned_paths:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=(
                    f"Write blocked: this subagent is read-only (owned_paths is empty) "
                    f"and cannot modify '{norm}'. Report findings or call ask_parent."
                ),
            )
        if not is_path_within(norm, self.owned_paths):
            allowed = ", ".join(self.owned_paths)
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=(
                    f"Write blocked: '{norm}' is outside your owned_paths ([{allowed}]). "
                    "Call ask_parent if another subagent needs to make this edit or your scope should expand."
                ),
            )
        return None

    async def cancel_running(self) -> None:
        """Terminate any active subprocess groups started by this toolset."""
        for proc in list(self._active_procs):
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        proc.kill()

    async def execute(self, tool_name: str, args: BaseModel) -> ToolExecutionResult:
        if tool_name == "read_file":
            assert isinstance(args, ReadFileArgs)
            return await asyncio.to_thread(self._read_file, args)
        if tool_name == "find_files":
            assert isinstance(args, FindFilesArgs)
            return await asyncio.to_thread(self._find_files, args)
        if tool_name == "search_text":
            assert isinstance(args, SearchTextArgs)
            return await self._search_text(args)
        if tool_name == "edit_file":
            assert isinstance(args, EditFileArgs)
            return await asyncio.to_thread(self._edit_file, args)
        if tool_name == "write_file":
            assert isinstance(args, WriteFileArgs)
            return await asyncio.to_thread(self._write_file, args)
        if tool_name == "run_command":
            assert isinstance(args, RunCommandArgs)
            return await self._run_command(args)
        if tool_name == "git_inspect":
            assert isinstance(args, GitInspectArgs)
            return await self._git_inspect(args)
        if tool_name == "view_image":
            assert isinstance(args, ViewImageArgs)
            return await asyncio.to_thread(self._view_image, args)
        return ToolExecutionResult(
            ok=False,
            is_error=True,
            output=json.dumps(
                {"ok": False, "error": f"Unsupported tool '{tool_name}'."}
            ),
        )

    def _read_file(self, args: ReadFileArgs) -> ToolExecutionResult:
        try:
            target = resolve_workspace_path(self.working_dir, args.path)
        except ValueError as exc:
            return ToolExecutionResult(ok=False, is_error=True, output=str(exc))
        if not target.exists():
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"File not found: {args.path}",
            )
        if target.is_dir():
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"'{args.path}' is a directory. Use find_files to list its contents.",
            )
        try:
            raw = target.read_bytes()
        except OSError as exc:
            return ToolExecutionResult(
                ok=False, is_error=True, output=f"Could not read '{args.path}': {exc}"
            )
        if b"\x00" in raw[:4096]:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=(
                    f"'{args.path}' appears to be a binary file ({len(raw)} bytes). "
                    "Use view_image if it is a PNG or JPEG image."
                ),
            )
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)
        start = args.start_line
        requested_end = (
            args.end_line
            if args.end_line is not None
            else start + DEFAULT_READ_LINES - 1
        )
        if requested_end < start:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"end_line ({requested_end}) must be >= start_line ({start}).",
            )
        clamped_end = min(total_lines, start + MAX_READ_LINES - 1, requested_end)
        rel = _relative_display(self.working_dir, target)
        if total_lines == 0:
            return ToolExecutionResult(ok=True, output=f"{rel} (empty file)")
        if start > total_lines:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"{rel} only has {total_lines} lines (requested start_line={start}).",
            )
        body_lines = [f"{ln}: {lines[ln - 1]}" for ln in range(start, clamped_end + 1)]
        header = f"{rel} (lines {start}-{clamped_end} of {total_lines})"
        footer = ""
        if clamped_end < total_lines:
            footer = f"\n... [{total_lines - clamped_end} more lines; call read_file with start_line={clamped_end + 1}]"
        output, truncated = cap_tool_output(
            header + "\n" + "\n".join(body_lines) + footer,
            max_chars=self.max_output_chars,
        )
        return ToolExecutionResult(
            ok=True,
            output=output,
            truncated=truncated or clamped_end < total_lines,
        )

    def _find_files(self, args: FindFilesArgs) -> ToolExecutionResult:
        try:
            base = resolve_workspace_path(self.working_dir, args.path)
        except ValueError as exc:
            return ToolExecutionResult(ok=False, is_error=True, output=str(exc))
        if not base.exists() or not base.is_dir():
            return ToolExecutionResult(
                ok=False, is_error=True, output=f"Directory not found: {args.path}"
            )
        matches: list[str] = []
        truncated = False
        pattern = args.pattern.strip()
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            current = Path(dirpath)
            for fname in sorted(filenames):
                full = current / fname
                rel_to_base = full.relative_to(base).as_posix()
                if glob_matches(rel_to_base, pattern):
                    matches.append(_relative_display(self.working_dir, full))
                    if len(matches) >= args.max_results:
                        truncated = True
                        break
            if truncated:
                break
        if not matches:
            return ToolExecutionResult(
                ok=True,
                output=f"No files matched '{args.pattern}' under '{args.path}'.",
            )
        lines = matches
        if truncated:
            lines.append(
                f"... [capped at {args.max_results} files; refine pattern or path]"
            )
        output, capped = cap_tool_output(
            "\n".join(lines), max_chars=self.max_chatty_output_chars
        )
        return ToolExecutionResult(
            ok=True, output=output, truncated=truncated or capped
        )

    async def _search_text(self, args: SearchTextArgs) -> ToolExecutionResult:
        try:
            base = resolve_workspace_path(self.working_dir, args.path)
        except ValueError as exc:
            return ToolExecutionResult(ok=False, is_error=True, output=str(exc))
        if not base.exists():
            return ToolExecutionResult(
                ok=False, is_error=True, output=f"Path not found: {args.path}"
            )
        if args.is_regex:
            try:
                re.compile(args.query)
            except re.error as exc:
                return ToolExecutionResult(
                    ok=False,
                    is_error=True,
                    output=f"Invalid regular expression '{args.query}': {exc}",
                )
        rg_bin = shutil.which("rg")
        if rg_bin:
            return await self._search_text_rg(rg_bin, base, args)
        return await asyncio.to_thread(self._search_text_python, base, args)

    async def _search_text_rg(
        self, rg_bin: str, base: Path, args: SearchTextArgs
    ) -> ToolExecutionResult:
        cmd = [
            rg_bin,
            "--line-number",
            "--no-heading",
            "--color=never",
            "--max-count",
            str(args.max_matches),
        ]
        if not args.is_regex:
            cmd.append("--fixed-strings")
        if not args.case_sensitive:
            cmd.append("--ignore-case")
        if args.glob:
            cmd.extend(["--glob", args.glob])
        for ignored in sorted(IGNORED_DIRS):
            cmd.extend(["--glob", f"!{ignored}/**"])
        cmd.extend(["--", args.query, str(base)])
        stdout, stderr, code = await self._run_subprocess(
            cmd, cwd=self.working_dir, timeout_seconds=20, shell=False
        )
        if code == 1 and not stdout.strip():
            return ToolExecutionResult(
                ok=True, output=f"No matches for '{args.query}'."
            )
        if code not in (0, 1):
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=stderr.strip() or f"Search failed with exit code {code}.",
            )
        raw_lines = stdout.splitlines()
        rel_root = str(self.working_dir) + os.sep
        cleaned = [
            line.removeprefix(rel_root) for line in raw_lines[: args.max_matches]
        ]
        truncated = len(raw_lines) > args.max_matches
        if truncated:
            cleaned.append(
                f"... [capped at {args.max_matches} matches; narrow path or query]"
            )
        output, capped = cap_tool_output(
            "\n".join(cleaned), max_chars=self.max_chatty_output_chars
        )
        return ToolExecutionResult(
            ok=True, output=output, truncated=truncated or capped
        )

    def _search_text_python(
        self, base: Path, args: SearchTextArgs
    ) -> ToolExecutionResult:
        flags = 0 if args.case_sensitive else re.IGNORECASE
        pattern = re.compile(
            args.query if args.is_regex else re.escape(args.query), flags
        )
        files: list[Path] = []
        if base.is_file():
            files = [base]
        else:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
                for fname in sorted(filenames):
                    if args.glob and not fnmatch.fnmatch(fname, args.glob):
                        continue
                    files.append(Path(dirpath) / fname)
        hits: list[str] = []
        truncated = False
        for path in files:
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:2048]:
                continue
            rel = _relative_display(self.working_dir, path)
            for idx, line in enumerate(
                raw.decode("utf-8", errors="replace").splitlines(), start=1
            ):
                if pattern.search(line):
                    hits.append(f"{rel}:{idx}:{line[:240]}")
                    if len(hits) >= args.max_matches:
                        truncated = True
                        break
            if truncated:
                break
        if not hits:
            return ToolExecutionResult(
                ok=True, output=f"No matches for '{args.query}'."
            )
        if truncated:
            hits.append(
                f"... [capped at {args.max_matches} matches; narrow path or query]"
            )
        output, capped = cap_tool_output(
            "\n".join(hits), max_chars=self.max_chatty_output_chars
        )
        return ToolExecutionResult(
            ok=True, output=output, truncated=truncated or capped
        )

    def _edit_file(self, args: EditFileArgs) -> ToolExecutionResult:
        try:
            target = resolve_workspace_path(self.working_dir, args.path)
        except ValueError as exc:
            return ToolExecutionResult(ok=False, is_error=True, output=str(exc))
        denied = self._check_write_ownership(target)
        if denied is not None:
            return denied
        if not target.is_file():
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"File not found: {args.path}. Use write_file to create a new file.",
            )
        content = target.read_text(encoding="utf-8", errors="replace")
        rel = _relative_display(self.working_dir, target)
        count = content.count(args.old_text)
        if count == 0:
            # Safe trailing-whitespace fallback when the span matches uniquely.
            if not args.replace_all:
                span = _find_trailing_ws_unique_span(content, args.old_text)
                if span is not None:
                    start, end = span
                    updated = content[:start] + args.new_text + content[end:]
                    target.write_text(updated, encoding="utf-8")
                    return ToolExecutionResult(
                        ok=True,
                        output=f"Edited {rel} (1 replacement, matched ignoring trailing whitespace).",
                        file_change=(rel, "modified"),
                    )
            nearby = find_nearby_lines(content, args.old_text)
            diagnostic = {
                "ok": False,
                "error_type": "edit_mismatch",
                "path": rel,
                "message": "old_text was not found verbatim in the file.",
                "nearby_lines": nearby,
                "hint": (
                    "Inspect nearby_lines (or call read_file) and retry edit_file "
                    "with an exact, verbatim old_text match including indentation."
                ),
            }
            output, capped = cap_tool_output(
                json.dumps(diagnostic, indent=2, ensure_ascii=False),
                max_chars=self.max_output_chars,
            )
            return ToolExecutionResult(
                ok=False, is_error=True, output=output, truncated=capped
            )
        if count > 1 and not args.replace_all:
            match_lines: list[int] = []
            offset = 0
            while True:
                pos = content.find(args.old_text, offset)
                if pos == -1:
                    break
                match_lines.append(content.count("\n", 0, pos) + 1)
                offset = pos + len(args.old_text)
            diagnostic = {
                "ok": False,
                "error_type": "ambiguous_edit",
                "path": rel,
                "match_count": count,
                "match_lines": match_lines[:20],
                "hint": (
                    "Include more surrounding context in old_text so it matches once, "
                    "or set replace_all=true to update every occurrence."
                ),
            }
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=json.dumps(diagnostic, indent=2, ensure_ascii=False),
            )

        updated = (
            content.replace(args.old_text, args.new_text)
            if args.replace_all
            else content.replace(args.old_text, args.new_text, 1)
        )
        target.write_text(updated, encoding="utf-8")
        replaced = count if args.replace_all else 1
        return ToolExecutionResult(
            ok=True,
            output=f"Edited {rel} ({replaced} replacement{'s' if replaced != 1 else ''}).",
            file_change=(rel, "modified"),
        )

    def _write_file(self, args: WriteFileArgs) -> ToolExecutionResult:
        try:
            target = resolve_workspace_path(self.working_dir, args.path)
        except ValueError as exc:
            return ToolExecutionResult(ok=False, is_error=True, output=str(exc))
        denied = self._check_write_ownership(target)
        if denied is not None:
            return denied
        existed = target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.append and existed:
            with target.open("a", encoding="utf-8") as handle:
                handle.write(args.content)
            total_text = target.read_text(encoding="utf-8", errors="replace")
            rel = _relative_display(self.working_dir, target)
            return ToolExecutionResult(
                ok=True,
                output=(
                    f"Appended {len(args.content)} chars to {rel} "
                    f"(now {len(total_text.splitlines())} lines, {len(total_text)} chars)."
                ),
                file_change=(rel, "modified"),
            )
        target.write_text(args.content, encoding="utf-8")
        rel = _relative_display(self.working_dir, target)
        change_type: Literal["created", "modified"] = (
            "modified" if existed else "created"
        )
        line_count = len(args.content.splitlines())
        return ToolExecutionResult(
            ok=True,
            output=f"{'Updated' if existed else 'Created'} {rel} ({line_count} lines, {len(args.content)} chars).",
            file_change=(rel, change_type),
        )

    def _view_image(self, args: ViewImageArgs) -> ToolExecutionResult:
        try:
            target = resolve_workspace_path(self.working_dir, args.path)
        except ValueError as exc:
            return ToolExecutionResult(ok=False, is_error=True, output=str(exc))
        if not target.is_file():
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"Image file not found: {args.path}",
            )
        try:
            raw = target.read_bytes()
        except OSError as exc:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"Could not read '{args.path}': {exc}",
            )
        if not raw or len(raw) > MAX_VIEW_IMAGE_BYTES:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"Image '{args.path}' is empty or exceeds the 20 MiB limit.",
            )
        try:
            with Image.open(BytesIO(raw)) as img:
                fmt = (img.format or "").upper()
                if fmt not in ("PNG", "JPEG"):
                    return ToolExecutionResult(
                        ok=False,
                        is_error=True,
                        output=f"Unsupported image format '{fmt or 'unknown'}'. Only PNG and JPEG are supported.",
                    )
                width, height = img.size
                if width <= 0 or height <= 0 or width * height > MAX_VIEW_IMAGE_PIXELS:
                    return ToolExecutionResult(
                        ok=False,
                        is_error=True,
                        output=f"Image '{args.path}' dimensions ({width}x{height}) exceed the 16 megapixel limit.",
                    )
                img.load()
                if fmt == "PNG":
                    png_bytes = raw
                else:
                    buf = BytesIO()
                    img.convert("RGB").save(buf, format="PNG")
                    png_bytes = buf.getvalue()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"Could not decode image '{args.path}': {exc}",
            )

        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode(
            "ascii"
        )
        rel = _relative_display(self.working_dir, target)
        note_suffix = (
            f" ({args.note.strip()})" if args.note and args.note.strip() else ""
        )
        return ToolExecutionResult(
            ok=True,
            output=f"Loaded image {rel} ({width}x{height} {fmt}){note_suffix}.",
            image_data_url=data_url,
            data={"path": rel, "width": width, "height": height, "format": fmt},
        )

    async def _run_command(self, args: RunCommandArgs) -> ToolExecutionResult:
        try:
            cwd = (
                resolve_workspace_path(self.working_dir, args.cwd)
                if args.cwd
                else self.working_dir
            )
        except ValueError as exc:
            return ToolExecutionResult(ok=False, is_error=True, output=str(exc))
        if not cwd.is_dir():
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                output=f"Working directory does not exist: {args.cwd}",
            )
        try:
            if self._command_lock is not None:
                async with self._command_lock:
                    stdout, stderr, code = await self._run_subprocess(
                        args.command,
                        cwd=cwd,
                        timeout_seconds=args.timeout_seconds,
                        shell=True,
                    )
            else:
                stdout, stderr, code = await self._run_subprocess(
                    args.command,
                    cwd=cwd,
                    timeout_seconds=args.timeout_seconds,
                    shell=True,
                )
        except TimeoutError:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                exit_code=-1,
                output=(
                    f"Command timed out after {args.timeout_seconds}s: {args.command}\n"
                    "Try a narrower command or a longer timeout_seconds."
                ),
            )
        parts: list[str] = [f"exit_code: {code}"]
        if stdout.strip():
            parts.append("stdout:\n" + stdout.rstrip("\n"))
        if stderr.strip():
            parts.append("stderr:\n" + stderr.rstrip("\n"))
        if len(parts) == 1:
            parts.append("(no output)")
        output, truncated = cap_tool_output(
            "\n".join(parts), max_chars=self.max_chatty_output_chars
        )
        return ToolExecutionResult(
            ok=code == 0,
            is_error=code != 0,
            output=output,
            truncated=truncated,
            exit_code=code,
            data={"command": args.command, "exit_code": code},
        )

    async def _git_inspect(self, args: GitInspectArgs) -> ToolExecutionResult:
        rel_path: str | None = None
        if args.path:
            try:
                resolved = resolve_workspace_path(self.working_dir, args.path)
            except ValueError as exc:
                return ToolExecutionResult(ok=False, is_error=True, output=str(exc))
            rel_path = _relative_display(self.working_dir, resolved)
        if args.mode == "status":
            cmd = ["git", "status", "--short", "--branch"]
            if rel_path:
                cmd.extend(["--", rel_path])
        elif args.mode == "diff":
            cmd = ["git", "diff"]
            if args.staged:
                cmd.append("--cached")
            if rel_path:
                cmd.extend(["--", rel_path])
        else:
            cmd = [
                "git",
                "log",
                f"-n{args.max_commits}",
                "--oneline",
                "--decorate",
            ]
            if rel_path:
                cmd.extend(["--", rel_path])
        stdout, stderr, code = await self._run_subprocess(
            cmd, cwd=self.working_dir, timeout_seconds=15, shell=False
        )
        if code != 0:
            return ToolExecutionResult(
                ok=False,
                is_error=True,
                exit_code=code,
                output=stderr.strip() or f"git {args.mode} failed (exit {code}).",
            )
        text = stdout.strip() or f"(clean: no output for git {args.mode})"
        output, truncated = cap_tool_output(text, max_chars=self.max_output_chars)
        return ToolExecutionResult(
            ok=True, output=output, truncated=truncated, exit_code=0
        )

    async def _run_subprocess(
        self,
        cmd: str | list[str],
        *,
        cwd: Path,
        timeout_seconds: int,
        shell: bool,
    ) -> tuple[str, str, int]:
        if shell:
            assert isinstance(cmd, str)
            proc = await asyncio.create_subprocess_shell(
                cmd,
                cwd=str(cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        else:
            assert isinstance(cmd, list)
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        self._active_procs.add(proc)
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_seconds
            )
            return (
                stdout_b.decode("utf-8", errors="replace"),
                stderr_b.decode("utf-8", errors="replace"),
                proc.returncode if proc.returncode is not None else -1,
            )
        except (TimeoutError, asyncio.CancelledError):
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        proc.kill()
            raise
        finally:
            self._active_procs.discard(proc)

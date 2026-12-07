"""Claude Code coding harness adapter (`claude -p --input-format stream-json --output-format stream-json`).

Runs `@anthropic-ai/claude-code` in full coding-harness mode bound to the thread's
local project folder, supporting live streamed text/tool progress,
interactive approvals & questions via `control_request` / `control_response`, interrupt,
and `--resume` session continuity.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..api.config import ServiceError
from .auth_flows import cli_logins
from .contract import (
    HarnessAdapter,
    HarnessAuthStatus,
    HarnessAvailability,
    HarnessError,
    HarnessModelInfo,
    HarnessSession,
    ModelCatalogCache,
    NormalizedEvent,
    SessionConfig,
    fingerprint_secret,
    split_image_data_url,
)
from .mcp_bridge import PREFER_KADAN_SUBAGENTS_PROMPT, build_stdio_mcp_spec
from .stdio_jsonrpc import ProcessFactory, StdioProcess

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)


def _parse_claude_models(
    entries: list[dict[str, Any]],
) -> tuple[list[HarnessModelInfo], str | None]:
    """Normalize Claude Code `initialize` `models` entries into `HarnessModelInfo`."""
    valid_entries = [e for e in entries if isinstance(e, dict)]
    default_resolved: str | None = None
    non_default_resolved: set[str] = set()

    for entry in valid_entries:
        val = str(entry.get("value") or "").strip()
        resolved = str(entry.get("resolvedModel") or "").strip()
        if val == "default" and resolved:
            default_resolved = resolved
        elif val != "default" and resolved:
            non_default_resolved.add(resolved)

    models: list[HarnessModelInfo] = []
    seen: set[str] = set()

    for entry in valid_entries:
        val = str(entry.get("value") or "").strip()
        resolved = str(entry.get("resolvedModel") or "").strip()
        # Skip the synthetic "default" alias when a concrete entry for the same model exists.
        if val == "default" and resolved and resolved in non_default_resolved:
            continue
        model_id = resolved or val
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)

        label = str(entry.get("displayName") or model_id).strip() or model_id
        description = str(entry.get("description") or "").strip()

        efforts: list[str] = []
        raw_efforts = entry.get("supportedEffortLevels")
        if isinstance(raw_efforts, list):
            for level in raw_efforts:
                if (
                    isinstance(level, str)
                    and level.strip()
                    and level.strip() not in efforts
                ):
                    efforts.append(level.strip())

        options = {"effort": efforts} if efforts else {}
        models.append(
            HarnessModelInfo(
                id=model_id,
                label=label,
                description=description,
                options=options,
            )
        )

    default_model: str | None = None
    if default_resolved and default_resolved in seen:
        default_model = default_resolved
    elif models:
        default_model = models[0].id
    return models, default_model


def _find_claude_binary() -> str | None:
    override = os.environ.get("KADAN_CLAUDE_BIN", "").strip()
    if override and Path(override).is_file():
        return override
    return shutil.which("claude")


def _local_claude_signed_in() -> bool:
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"):
        return True
    cred_path = Path.home() / ".claude" / ".credentials.json"
    return cred_path.is_file()


def _claude_permission_mode(mode: str) -> str:
    if mode == "full_auto":
        return "bypassPermissions"
    if mode == "auto_edit":
        return "acceptEdits"
    return "default"


_BG_BASH_RE = re.compile(r"^Command running in background with ID:\s*([^\s.]+)")
_BG_MONITOR_RE = re.compile(r"^Monitor started \(task\s+([^\s,)]+)")
_TASK_NOTIF_ID_RE = re.compile(r"<task-id>([^<]+)</task-id>")
_TERMINAL_TASK_STATUSES = frozenset({"completed", "failed", "killed", "stopped"})


def _is_orphan_notification(event: dict[str, Any]) -> bool:
    if str(event.get("reason") or "").strip() == "worker_restart":
        return True
    task_id = str(event.get("task_id") or "").strip()
    return task_id.startswith("__orphan_summary__")


def _is_blocking_bg_task(entry: dict[str, Any]) -> bool:
    task_id = str(entry.get("task_id") or "").strip()
    if not task_id or task_id.startswith("__orphan_summary__"):
        return False
    if entry.get("ambient") or entry.get("awaited") or entry.get("off_host"):
        return False
    return entry.get("is_backgrounded") is not False


def _extract_bg_task_from_tool_result(
    tool_name: str | None, text: str
) -> tuple[str, str] | None:
    if tool_name == "Bash":
        match = _BG_BASH_RE.match(text)
        if match:
            return match.group(1), "Background command"
    elif tool_name == "Monitor":
        match = _BG_MONITOR_RE.match(text)
        if match:
            return match.group(1), "Monitor"
    return None


def _user_content(prompt: str, images: Sequence[str] | None) -> str | list[dict]:
    if not images:
        return prompt
    blocks: list[dict] = [{"type": "text", "text": prompt}]
    for data_url in images:
        media_type, data = split_image_data_url(data_url)
        blocks.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": data},
            }
        )
    return blocks


class ClaudeHarnessSession(HarnessSession):
    """Live Claude Code `stream-json` coding session."""

    supports_images = True

    def __init__(
        self,
        config: SessionConfig,
        *,
        binary: str,
        credential: str | None = None,
        process_factory: ProcessFactory | None = None,
    ):
        self.config = config
        self.binary = binary
        self._credential = credential
        self._process_factory = process_factory
        self._transport: StdioProcess | None = None
        self._session_id: str | None = config.harness_session_id
        self._pending_controls: dict[str, dict[str, Any]] = {}
        self._mcp_config_path: Path | None = None
        self._interrupted = False

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def _ensure_mcp_config_file(self) -> Path | None:
        if not (self.config.mcp_url and self.config.mcp_token):
            return None
        if self._mcp_config_path is not None and self._mcp_config_path.exists():
            return self._mcp_config_path
        server_name = self.config.mcp_server_name or "kadan_work"
        payload = {
            "mcpServers": {
                server_name: build_stdio_mcp_spec(
                    self.config.mcp_url, self.config.mcp_token
                )
            }
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix="kadan-claude-mcp-",
            suffix=".json",
            encoding="utf-8",
            delete=False,
        ) as handle:
            json.dump(payload, handle)
            handle.flush()
            path = Path(handle.name)
        with suppress(OSError):
            os.chmod(path, 0o600)
        self._mcp_config_path = path
        return path

    def _build_command(self) -> tuple[list[str], dict[str, str]]:
        env = dict(os.environ)
        env.update(self.config.env_overrides)
        if self._credential:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = self._credential
            env.pop("ANTHROPIC_API_KEY", None)

        cmd = [
            self.binary,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--thinking-display",
            "summarized",
            "--permission-prompt-tool",
            "stdio",
            "--permission-mode",
            _claude_permission_mode(self.config.permission_mode),
        ]
        if self.config.disable_builtin_tools:
            cmd.extend(["--tools", "", "--strict-mcp-config"])
        if self.config.system_prompt:
            cmd.extend(["--system-prompt", self.config.system_prompt])
        mcp_config = self._ensure_mcp_config_file()
        if mcp_config is not None:
            cmd.extend(["--mcp-config", str(mcp_config)])
            if self.config.prefer_kadan_subagents:
                cmd.extend(["--append-system-prompt", PREFER_KADAN_SUBAGENTS_PROMPT])
        if self.config.model:
            cmd.extend(["--model", self.config.model])
        effort = self.config.model_options.get("effort")
        if isinstance(effort, str) and effort:
            cmd.extend(["--effort", effort])
        if self._session_id:
            cmd.extend(["--resume", self._session_id])
        return cmd, env

    async def _ensure_started(self) -> StdioProcess:
        if self._transport is not None:
            return self._transport
        cmd, env = self._build_command()
        if self._process_factory is not None:
            self._transport = await self._process_factory(
                cmd, self.config.working_dir, env
            )
        else:
            self._transport = await StdioProcess.spawn(
                cmd,
                cwd=self.config.working_dir,
                env=env,
                not_found_message="Claude Code is not installed on this server.",
            )
        return self._transport

    async def start_turn(
        self, prompt: str, images: Sequence[str] | None = None
    ) -> AsyncIterator[NormalizedEvent]:
        self._interrupted = False
        content = _user_content(prompt, images)
        transport = await self._ensure_started()
        await transport.write_json(
            {
                "type": "user",
                "message": {"role": "user", "content": content},
            }
        )

        final_text = ""
        announced_session = False
        streamed_thinking = False
        saw_turn_output = False
        saw_startup_orphan = False
        ignored_empty_results = 0
        deferred_empty_result: dict[str, Any] | None = None
        waiting_for_background = False
        last_wait_status = ""
        active_bg_tasks: dict[str, str] = {}
        active_bg_runs: dict[str, str | None] = {}
        finished_bg_runs: set[tuple[str, str | None]] = set()
        tool_calls_by_id: dict[str, tuple[str, str]] = {}

        while True:
            event = await transport.read_json()
            if event is None:
                if self._interrupted:
                    yield NormalizedEvent(
                        kind="turn_completed",
                        text=final_text,
                        terminal_status="interrupted",
                    )
                elif deferred_empty_result is not None and not saw_turn_output:
                    yield NormalizedEvent(
                        kind="turn_completed",
                        text=final_text,
                        terminal_status="completed",
                        raw=deferred_empty_result,
                    )
                else:
                    detail = await transport.error_summary()
                    yield NormalizedEvent(
                        kind="turn_completed",
                        text=final_text,
                        terminal_status="failed",
                        error=detail,
                    )
                return

            sid = event.get("session_id") or event.get("sessionId")
            if isinstance(sid, str) and sid and sid != self._session_id:
                self._session_id = sid
                announced_session = True
                yield NormalizedEvent(kind="session_started", session_id=sid)
            elif not announced_session and self._session_id:
                announced_session = True
                yield NormalizedEvent(
                    kind="session_started", session_id=self._session_id
                )

            ev_type = str(event.get("type") or "")

            # Track Claude Code background tasks so the session stays alive until
            # background commands, monitors, or subagents finish and report back.
            if ev_type == "system":
                subtype = str(event.get("subtype") or "")
                if subtype == "background_tasks_changed":
                    raw_tasks = event.get("tasks")
                    if isinstance(raw_tasks, list):
                        next_tasks: dict[str, str] = {}
                        next_runs: dict[str, str | None] = {}
                        for entry in raw_tasks:
                            if not isinstance(entry, dict) or not _is_blocking_bg_task(
                                entry
                            ):
                                continue
                            tid = str(entry.get("task_id") or "").strip()
                            rid = str(entry.get("run_id") or "").strip() or None
                            if (tid, rid) in finished_bg_runs or (
                                tid,
                                None,
                            ) in finished_bg_runs:
                                continue
                            next_tasks[tid] = str(
                                entry.get("description") or tid
                            ).strip()
                            next_runs[tid] = rid
                        active_bg_tasks = next_tasks
                        active_bg_runs = next_runs
                elif subtype == "task_started":
                    tid = str(event.get("task_id") or "").strip()
                    rid = str(event.get("run_id") or "").strip() or None
                    if tid and _is_blocking_bg_task(event):
                        finished_bg_runs.discard((tid, rid))
                        finished_bg_runs.discard((tid, None))
                        active_bg_tasks[tid] = str(
                            event.get("description") or tid
                        ).strip()
                        active_bg_runs[tid] = rid
                elif subtype == "task_updated":
                    tid = str(event.get("task_id") or "").strip()
                    rid = str(event.get("run_id") or "").strip() or None
                    patch = (
                        event.get("patch")
                        if isinstance(event.get("patch"), dict)
                        else {}
                    )
                    if tid and patch:
                        patch_status = str(patch.get("status") or "").lower()
                        if patch_status in _TERMINAL_TASK_STATUSES:
                            finished_bg_runs.add((tid, rid))
                            if rid is None:
                                finished_bg_runs.add((tid, active_bg_runs.get(tid)))
                            active_bg_tasks.pop(tid, None)
                            active_bg_runs.pop(tid, None)
                        elif patch.get("is_backgrounded") is True and not event.get(
                            "ambient"
                        ):
                            finished_bg_runs.discard((tid, rid))
                            finished_bg_runs.discard((tid, None))
                            desc = str(
                                patch.get("description")
                                or active_bg_tasks.get(tid)
                                or tid
                            ).strip()
                            active_bg_tasks[tid] = desc
                            active_bg_runs[tid] = rid
                        elif tid in active_bg_tasks and isinstance(
                            patch.get("description"), str
                        ):
                            desc = patch["description"].strip()
                            if desc:
                                active_bg_tasks[tid] = desc
                elif subtype == "task_notification":
                    if _is_orphan_notification(event):
                        saw_startup_orphan = True
                    else:
                        tid = str(event.get("task_id") or "").strip()
                        rid = str(event.get("run_id") or "").strip() or None
                        was_tracked = False
                        if tid:
                            finished_bg_runs.add((tid, rid))
                            if rid is None:
                                finished_bg_runs.add((tid, active_bg_runs.get(tid)))
                            was_tracked = active_bg_tasks.pop(tid, None) is not None
                            active_bg_runs.pop(tid, None)
                        summary = str(event.get("summary") or "").strip()
                        if summary and (waiting_for_background or was_tracked):
                            yield NormalizedEvent(
                                kind="status", text=summary, raw=event
                            )
                continue

            # Interactive permission approval / user question control requests.
            if ev_type == "control_request":
                req_id = str(event.get("request_id") or "")
                request = (
                    event.get("request")
                    if isinstance(event.get("request"), dict)
                    else {}
                )
                subtype = str(request.get("subtype") or "")
                if subtype == "can_use_tool":
                    tool_name = str(request.get("tool_name") or "tool")
                    tool_input = (
                        request.get("input")
                        if isinstance(request.get("input"), dict)
                        else {}
                    )
                    self._pending_controls[req_id] = {
                        "tool_name": tool_name,
                        "input": tool_input,
                    }
                    if self.config.disable_builtin_tools:
                        self._pending_controls.pop(req_id, None)
                        server_name = self.config.mcp_server_name or "kadan_work"
                        allowed = tool_name.startswith(f"mcp__{server_name}__")
                        control_reply = (
                            {"behavior": "allow", "updatedInput": tool_input}
                            if allowed
                            else {
                                "behavior": "deny",
                                "message": "Built-in coding tools are disabled in Kadan chat mode. Use the Kadan tools instead.",
                            }
                        )
                        await transport.write_json(
                            {
                                "type": "control_response",
                                "response": {
                                    "subtype": "success",
                                    "request_id": req_id,
                                    "response": control_reply,
                                },
                            }
                        )
                        continue
                    if tool_name == "AskUserQuestion":
                        questions = tool_input.get("questions") or []
                        first_q = (
                            questions[0]
                            if isinstance(questions, list) and questions
                            else {}
                        )
                        yield NormalizedEvent(
                            kind="pending_question",
                            request_id=req_id,
                            title=str(
                                first_q.get("header") or "Question from Claude Code"
                            ),
                            text=str(
                                first_q.get("question")
                                or "Claude Code has a question before continuing."
                            ),
                            options=first_q.get("options")
                            if isinstance(first_q.get("options"), list)
                            else [],
                            tool_name=tool_name,
                            arguments=tool_input,
                            raw=request,
                        )
                    else:
                        if self.config.permission_mode == "full_auto":
                            self._pending_controls.pop(req_id, None)
                            await transport.write_json(
                                {
                                    "type": "control_response",
                                    "response": {
                                        "subtype": "success",
                                        "request_id": req_id,
                                        "response": {
                                            "behavior": "allow",
                                            "updatedInput": tool_input,
                                        },
                                    },
                                }
                            )
                            continue
                        prompt_text = str(
                            tool_input.get("command")
                            or tool_input.get("file_path")
                            or tool_input.get("description")
                            or f"Allow Claude Code to use {tool_name}?"
                        )
                        yield NormalizedEvent(
                            kind="pending_approval",
                            request_id=req_id,
                            title=f"Allow {tool_name}?",
                            text=prompt_text,
                            tool_name=tool_name,
                            arguments=tool_input,
                            options=[
                                {"label": "Approve", "value": "allow"},
                                {"label": "Deny", "value": "deny"},
                            ],
                            raw=request,
                        )
                continue

            if ev_type == "stream_event":
                inner = (
                    event.get("event") if isinstance(event.get("event"), dict) else {}
                )
                inner_type = str(inner.get("type") or "")
                delta = (
                    inner.get("delta") if isinstance(inner.get("delta"), dict) else {}
                )
                if inner_type == "message_start":
                    streamed_thinking = False
                elif inner_type == "content_block_delta":
                    delta_type = str(delta.get("type") or "")
                    if delta_type == "text_delta":
                        chunk = str(delta.get("text") or "")
                        if chunk:
                            saw_turn_output = True
                            final_text += chunk
                            yield NormalizedEvent(kind="text_delta", text=chunk)
                    elif delta_type == "thinking_delta":
                        chunk = str(delta.get("thinking") or "")
                        if chunk:
                            saw_turn_output = True
                            streamed_thinking = True
                            yield NormalizedEvent(kind="reasoning_delta", text=chunk)
                continue

            if ev_type == "assistant":
                msg = (
                    event.get("message")
                    if isinstance(event.get("message"), dict)
                    else {}
                )
                content = msg.get("content")
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        ptype = part.get("type")
                        if ptype == "thinking" and not streamed_thinking:
                            thinking_text = part.get("thinking")
                            if isinstance(thinking_text, str) and thinking_text:
                                saw_turn_output = True
                                yield NormalizedEvent(
                                    kind="reasoning_delta", text=thinking_text
                                )
                        elif ptype == "text" and isinstance(part.get("text"), str):
                            saw_turn_output = True
                            final_text = part["text"]
                            yield NormalizedEvent(
                                kind="assistant_message", text=part["text"]
                            )
                        elif ptype == "tool_use":
                            saw_turn_output = True
                            name = str(part.get("name") or "tool")
                            call_id = str(part.get("id") or "")
                            inp = (
                                part.get("input")
                                if isinstance(part.get("input"), dict)
                                else {}
                            )
                            if call_id:
                                desc = str(
                                    inp.get("description") or inp.get("command") or name
                                ).strip()
                                tool_calls_by_id[call_id] = (name, desc)
                            yield NormalizedEvent(
                                kind="tool_call",
                                call_id=call_id,
                                tool_name=name,
                                arguments=inp,
                                raw=part,
                            )
                            if name in {"Edit", "Write", "MultiEdit", "NotebookEdit"}:
                                fp = inp.get("file_path") or inp.get("path")
                                if isinstance(fp, str) and fp:
                                    yield NormalizedEvent(
                                        kind="file_change",
                                        file_path=fp,
                                        change_type="write"
                                        if name == "Write"
                                        else "edit",
                                    )
                streamed_thinking = False
                continue

            if ev_type == "user":
                msg = (
                    event.get("message")
                    if isinstance(event.get("message"), dict)
                    else {}
                )
                content = msg.get("content")
                if isinstance(content, str) and "<task-notification>" in content:
                    if "__orphan_summary__" in content:
                        saw_startup_orphan = True
                    else:
                        for tid in _TASK_NOTIF_ID_RE.findall(content):
                            tid = tid.strip()
                            if tid:
                                finished_bg_runs.add((tid, None))
                                finished_bg_runs.add((tid, active_bg_runs.get(tid)))
                                active_bg_tasks.pop(tid, None)
                                active_bg_runs.pop(tid, None)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "tool_result":
                            call_id = str(part.get("tool_use_id") or "")
                            raw_out = part.get("content", "")
                            if not isinstance(raw_out, str):
                                raw_out = json.dumps(raw_out, ensure_ascii=False)
                            is_err_part = bool(part.get("is_error"))
                            if not is_err_part:
                                tool_meta = tool_calls_by_id.get(call_id)
                                tool_name = tool_meta[0] if tool_meta else None
                                fallback_bg = _extract_bg_task_from_tool_result(
                                    tool_name, raw_out
                                )
                                if fallback_bg is not None:
                                    bg_tid, default_label = fallback_bg
                                    if (bg_tid, None) not in finished_bg_runs and (
                                        bg_tid,
                                        active_bg_runs.get(bg_tid),
                                    ) not in finished_bg_runs:
                                        desc = (
                                            tool_meta[1]
                                            if tool_meta and tool_meta[1]
                                            else default_label
                                        )
                                        active_bg_tasks.setdefault(bg_tid, desc)
                                        active_bg_runs.setdefault(bg_tid, None)
                            yield NormalizedEvent(
                                kind="tool_result",
                                call_id=call_id,
                                text=raw_out[:8000],
                                is_error=is_err_part,
                                raw=part,
                            )
                continue

            if ev_type == "result":
                subtype = str(event.get("subtype") or "success").lower()
                is_err = bool(event.get("is_error")) or subtype not in {"success"}
                res_text = str(event.get("result") or "")
                if res_text and not final_text:
                    final_text = res_text
                if self._interrupted or subtype in {"interrupted", "cancelled"}:
                    yield NormalizedEvent(
                        kind="turn_completed",
                        text=final_text,
                        terminal_status="interrupted",
                        error=None,
                        raw=event,
                    )
                    return
                if is_err:
                    err_text = res_text or str(
                        event.get("errors") or "Claude Code turn failed."
                    )
                    yield NormalizedEvent(
                        kind="turn_completed",
                        text=final_text,
                        terminal_status="failed",
                        error=err_text,
                        raw=event,
                    )
                    return

                # Ignore empty zero-turn results emitted for startup orphan-task
                # notifications (`queueTranscriptOnly`) before Claude processes
                # the actual user prompt queued on stdin.
                num_turns = event.get("num_turns")
                if (
                    not saw_turn_output
                    and not res_text
                    and not active_bg_tasks
                    and (num_turns == 0 or saw_startup_orphan)
                    and ignored_empty_results < 3
                ):
                    ignored_empty_results += 1
                    deferred_empty_result = event
                    continue

                # Keep the Claude process alive while in-process background tasks
                # (Bash `run_in_background`, Monitor, or background agents) are
                # still running so teardown does not kill them and their callbacks
                # wake Claude inside this session.
                if active_bg_tasks:
                    waiting_for_background = True
                    final_text = ""
                    descriptions = list(active_bg_tasks.values())
                    if len(descriptions) == 1:
                        wait_msg = f"Waiting for background task: {descriptions[0]}"
                    else:
                        wait_msg = (
                            f"Waiting for {len(descriptions)} background tasks: "
                            + ", ".join(descriptions[:3])
                        )
                    if wait_msg != last_wait_status:
                        last_wait_status = wait_msg
                        yield NormalizedEvent(kind="status", text=wait_msg, raw=event)
                    continue

                yield NormalizedEvent(
                    kind="turn_completed",
                    text=final_text,
                    terminal_status="completed",
                    error=None,
                    raw=event,
                )
                return

    async def steer(self, prompt: str) -> bool:
        if self._transport is None or self._interrupted:
            return False
        try:
            await self._transport.write_json(
                {
                    "type": "user",
                    "message": {"role": "user", "content": prompt},
                }
            )
        except (HarnessError, OSError):
            return False
        return True

    async def interrupt(self) -> None:
        self._interrupted = True
        if self._transport is None:
            return
        with suppress(Exception):
            await self._transport.write_json(
                {
                    "type": "control_request",
                    "request_id": "kadan-interrupt",
                    "request": {"subtype": "interrupt"},
                }
            )

    async def respond_pending(self, request_id: str, response: dict[str, Any]) -> None:
        if self._transport is None:
            raise HarnessError("Claude Code session is not running.")
        meta = self._pending_controls.pop(request_id, None)
        if meta is None:
            raise HarnessError("That pending Claude Code request is no longer active.")
        tool_name = meta["tool_name"]
        original_input = meta["input"]

        if tool_name == "AskUserQuestion":
            updated_input = dict(original_input)
            answers = response.get("answers")
            if answers is None:
                answer = str(response.get("answer") or response.get("text") or "")
                updated_input["answers"] = {"answer": answer}
            else:
                updated_input["answers"] = answers
            payload = {"behavior": "allow", "updatedInput": updated_input}
        else:
            decision = str(response.get("decision") or "deny").lower()
            if decision in {"approve", "allow", "accept", "approve_session"}:
                payload = {"behavior": "allow", "updatedInput": original_input}
            else:
                payload = {
                    "behavior": "deny",
                    "message": str(
                        response.get("reason") or "The user declined this action."
                    ),
                }
        await self._transport.write_json(
            {
                "type": "control_response",
                "response": {
                    "subtype": "success",
                    "request_id": request_id,
                    "response": payload,
                },
            }
        )

    async def close(self) -> None:
        if self._transport is not None:
            await self._transport.close()
            self._transport = None
        if self._mcp_config_path is not None:
            with suppress(OSError):
                self._mcp_config_path.unlink(missing_ok=True)
            self._mcp_config_path = None


class ClaudeHarnessAdapter(HarnessAdapter):
    """Bundled Claude Code adapter using `claude -p --output-format stream-json`."""

    harness_id = "claude"
    display_name = "Claude Code"
    description = "Anthropic Claude"

    def __init__(self, *, process_factory: ProcessFactory | None = None):
        self._process_factory = process_factory
        self._model_cache = ModelCatalogCache()

    async def _stored_credential(
        self, services: LocalServices
    ) -> tuple[str | None, str | None]:
        try:
            cfg = await services.json_request(
                "Tsuchi", "GET", "/api/work/harnesses/claude"
            )
        except ServiceError:
            cfg = None
        if isinstance(cfg, dict) and cfg.get("credential"):
            return (
                str(cfg["credential"]),
                cfg.get("account_label") or "Claude subscription",
            )
        return None, None

    async def _discover_models(
        self, binary: str, credential: str | None
    ) -> tuple[list[HarnessModelInfo], str | None]:
        env = dict(os.environ)
        if credential:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = credential
            env.pop("ANTHROPIC_API_KEY", None)
        cmd = [
            binary,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-prompt-tool",
            "stdio",
        ]
        transport: StdioProcess | None = None
        try:
            if self._process_factory is not None:
                transport = await self._process_factory(cmd, os.getcwd(), env)
            else:
                transport = await StdioProcess.spawn(
                    cmd,
                    cwd=os.getcwd(),
                    env=env,
                    not_found_message="Claude Code is not installed on this computer.",
                )
            req_id = "kadan-init-models"
            await transport.write_json(
                {
                    "type": "control_request",
                    "request_id": req_id,
                    "request": {"subtype": "initialize"},
                }
            )

            async def _read_init_models() -> tuple[list[HarnessModelInfo], str | None]:
                for _ in range(30):
                    frame = await transport.read_json()
                    if frame is None:
                        return [], None
                    if frame.get("type") != "control_response":
                        continue
                    outer = frame.get("response")
                    if not isinstance(outer, dict):
                        continue
                    if outer.get("request_id") not in {req_id, None}:
                        continue
                    inner = outer.get("response")
                    raw_models = (
                        inner.get("models") if isinstance(inner, dict) else None
                    )
                    if isinstance(raw_models, list):
                        return _parse_claude_models(raw_models)
                    return [], None
                return [], None

            return await asyncio.wait_for(_read_init_models(), timeout=15.0)
        except (HarnessError, TimeoutError, OSError) as exc:
            logger.warning("Claude Code model discovery failed: %s", exc)
            return [], None
        finally:
            if transport is not None:
                with suppress(Exception):
                    await transport.close()

    async def check_availability(self, services: LocalServices) -> HarnessAvailability:
        binary = _find_claude_binary()
        in_flight = cli_logins.status("claude")
        cred, label = await self._stored_credential(services)
        if not binary:
            auth = HarnessAuthStatus(
                status="unavailable",
                login_method="oauth_code",
                needs_code=True,
                message="Not installed on this computer.",
            )
        elif in_flight is not None and in_flight.status in {
            "starting",
            "waiting",
            "verifying",
        }:
            auth = in_flight
        elif cred:
            auth = HarnessAuthStatus(
                status="ready",
                login_method="oauth_code",
                account_label=label,
                message="Connected.",
            )
        elif _local_claude_signed_in():
            auth = HarnessAuthStatus(
                status="ready",
                login_method="oauth_code",
                account_label="Local sign-in",
                message="Connected.",
            )
        else:
            auth = HarnessAuthStatus(
                status="sign_in_required",
                login_method="oauth_code",
                needs_code=True,
                message="Sign in to connect.",
            )

        models: list[HarnessModelInfo] = []
        default_model: str | None = None
        if binary and auth.status == "ready":
            cache_key = f"{binary}:{fingerprint_secret(cred)}"
            models, default_model = await self._model_cache.get_or_load(
                cache_key,
                lambda: self._discover_models(binary, cred),
            )

        return HarnessAvailability(
            harness_id=self.harness_id,
            display_name=self.display_name,
            description=self.description,
            installed=binary is not None,
            binary_path=binary,
            auth=auth,
            auth_source=("kadan" if cred else "local")
            if auth.status == "ready"
            else "none",
            models=models,
            default_model=default_model,
            supports_steer=True,
            supports_resume=True,
            supports_approvals=True,
            supports_questions=True,
            supports_images=True,
        )

    async def start_sign_in(
        self, services: LocalServices, payload: dict[str, Any] | None = None
    ) -> HarnessAuthStatus:
        binary = _find_claude_binary()
        if not binary:
            raise HarnessError("Claude Code is not installed on this server.")
        self._model_cache.invalidate()
        return await cli_logins.start("claude", binary, services)

    async def sign_in_status(self, services: LocalServices) -> HarnessAuthStatus:
        in_flight = cli_logins.status("claude")
        if in_flight is not None:
            return in_flight
        return (await self.check_availability(services)).auth

    async def submit_sign_in(
        self, services: LocalServices, payload: dict[str, Any]
    ) -> HarnessAuthStatus:
        code = str(payload.get("code") or "").strip()
        if not code:
            raise HarnessError("Paste the sign-in code from Claude's page.")
        self._model_cache.invalidate()
        return await cli_logins.submit_code("claude", code)

    async def sign_out(self, services: LocalServices) -> HarnessAuthStatus:
        await cli_logins.cancel("claude")
        self._model_cache.invalidate()
        with suppress(ServiceError):
            await services.json_request(
                "Tsuchi", "DELETE", "/api/work/harnesses/claude"
            )
        return HarnessAuthStatus(
            status="sign_in_required",
            login_method="oauth_code",
            needs_code=True,
            message="Signed out of Claude Code.",
        )

    async def open_session(
        self, config: SessionConfig, services: LocalServices
    ) -> HarnessSession:
        binary = _find_claude_binary() or "claude"
        if self._process_factory is None and not _find_claude_binary():
            raise HarnessError("Claude Code is not installed on this server.")
        cred, _ = await self._stored_credential(services)
        return ClaudeHarnessSession(
            config,
            binary=binary,
            credential=cred,
            process_factory=self._process_factory,
        )

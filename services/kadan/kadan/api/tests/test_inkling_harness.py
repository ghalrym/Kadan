"""Pure unit tests for the rewritten Inkling 2 Mini coding harness.

No live or synthetic model inference runs are performed; all Hikari HTTP responses
(`/v1/models`, `/v1/chat/completions`) are mocked in-process.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

TSUCHI_DIR = Path(__file__).resolve().parents[4] / "tsuchi"
if str(TSUCHI_DIR) not in sys.path:
    sys.path.insert(0, str(TSUCHI_DIR))

from tsuchi.config import Settings as TsuchiSettings
from tsuchi.main import create_app as create_tsuchi_app

from kadan.api.config import Settings as KadanSettings
from kadan.api.pydantic_models.work import (
    WorkProjectCreate,
    WorkRunCreate,
    WorkThreadCreate,
)
from kadan.api.services import LocalServices
from kadan.api.tests.work_fixtures import register_work_host
from kadan.work.client import WorkClient
from kadan.work.contract import HarnessError, SessionConfig
from kadan.work.inkling_adapter import (
    COORDINATOR_PREFIX_DIGEST,
    COORDINATOR_SYSTEM_PROMPT,
    INKLING_DEFAULT_EFFORT,
    INKLING_EFFORT_LEVELS,
    INKLING_MIN_P,
    INKLING_TEMPERATURE,
    INKLING_TOP_K,
    INKLING_TOP_P,
    KADAN_HARNESS_ID,
    STATIC_PREFIX_DIGEST,
    STATIC_SYSTEM_PROMPT,
    InklingHarnessAdapter,
    InklingHarnessSession,
    InklingSessionState,
    build_workspace_context,
    compute_static_prefix_digest,
)
from kadan.work.inkling_budget import (
    TokenAnchor,
    WorkingMemoryTracker,
    compute_budget_snapshot,
    partition_messages_for_compaction,
    prune_history_for_headroom,
    rebuild_compacted_messages,
)
from kadan.work.inkling_policy import (
    StepRecord,
    StreamRepetitionWatchdog,
    classify_command_approval,
    evaluate_loop_state,
)
from kadan.work.inkling_tools import (
    COORDINATOR_TOOL_SCHEMAS,
    INKLING_TOOL_NAMES,
    INKLING_TOOL_SCHEMAS,
    EditFileArgs,
    FindFilesArgs,
    GitInspectArgs,
    InklingToolset,
    ReadFileArgs,
    RunCommandArgs,
    SearchTextArgs,
    ViewImageArgs,
    WriteFileArgs,
    canonical_tool_schemas_json,
    cap_tool_output,
    validate_tool_arguments,
)
from kadan.work.registry import HarnessRegistry, default_registry
from kadan.work.runner import WorkRunner

SAMPLE_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
SAMPLE_PNG_DATA_URL = f"data:image/png;base64,{SAMPLE_PNG_B64}"


def _sse_stream_bytes(
    *,
    reasoning_chunks: list[str] | None = None,
    content_chunks: list[str] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    cache: dict[str, Any] | None = None,
    timing: dict[str, Any] | None = None,
) -> bytes:
    frames: list[str] = []

    def _frame(payload: dict[str, Any]) -> None:
        frames.append("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n")

    _frame(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "model": "inkling-2-mini-iq4-nl",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
    )
    for thought in reasoning_chunks or []:
        _frame(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "inkling-2-mini-iq4-nl",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": thought},
                        "finish_reason": None,
                    }
                ],
            }
        )
    for text in content_chunks or []:
        _frame(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "inkling-2-mini-iq4-nl",
                "choices": [
                    {"index": 0, "delta": {"content": text}, "finish_reason": None}
                ],
            }
        )
    if tool_calls:
        indexed = [
            {
                "index": idx,
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": (
                        call["arguments"]
                        if isinstance(call["arguments"], str)
                        else json.dumps(call["arguments"], ensure_ascii=False)
                    ),
                },
            }
            for idx, call in enumerate(tool_calls)
        ]
        _frame(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "inkling-2-mini-iq4-nl",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": indexed},
                        "finish_reason": None,
                    }
                ],
            }
        )
    terminal: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "model": "inkling-2-mini-iq4-nl",
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if cache is not None:
        terminal["cache"] = cache
    if timing is not None:
        terminal["timing"] = timing
    _frame(terminal)
    frames.append("data: [DONE]\n\n")
    return "".join(frames).encode("utf-8")


# ── 1. Lean 9-tool surface, append, recursive globs, edit fallback & view_image ─


@pytest.mark.anyio
async def test_toolset_read_find_search_write_append_edit_view_image_and_containment(
    tmp_path,
):
    toolset = InklingToolset(tmp_path, max_output_chars=1200)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "secret.txt").write_text("hidden")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("ignored")

    # write_file creates nested directories, supports append=True, and reports created -> modified.
    w1 = await toolset.execute(
        "write_file",
        WriteFileArgs(
            path="src/app.py",
            content="def greet(name):   \n    return f'hello {name}'\n",
        ),
    )
    assert w1.ok is True
    assert w1.file_change == ("src/app.py", "created")

    w_append = await toolset.execute(
        "write_file",
        WriteFileArgs(
            path="src/app.py",
            content="\ndef add(a, b):\n    return a + b\n",
            append=True,
        ),
    )
    assert w_append.ok is True
    assert w_append.file_change == ("src/app.py", "modified")
    assert "return a + b" in (tmp_path / "src/app.py").read_text()

    # Nested file to test recursive `**/` matching at depth 0 and depth 1.
    await toolset.execute(
        "write_file",
        WriteFileArgs(path="src/nested/deep.py", content="DEEP = True\n"),
    )

    found = await toolset.execute("find_files", FindFilesArgs(pattern="src/**/*.py"))
    assert found.ok is True
    assert "src/app.py" in found.output
    assert "src/nested/deep.py" in found.output
    assert ".git" not in found.output
    assert "node_modules" not in found.output

    # read_file returns 1-based line numbers and respects explicit range.
    read_res = await toolset.execute(
        "read_file", ReadFileArgs(path="src/app.py", start_line=1, end_line=2)
    )
    assert read_res.ok is True
    assert "1: def greet(name):" in read_res.output
    assert "2:     return f'hello {name}'" in read_res.output
    assert read_res.truncated is True

    # search_text finds matching lines.
    search_res = await toolset.execute(
        "search_text", SearchTextArgs(query="return a + b", path="src")
    )
    assert search_res.ok is True
    assert "src/app.py:5:" in search_res.output

    # edit_file trailing-whitespace-tolerant unique fallback matches without exact trailing spaces.
    ws_hit = await toolset.execute(
        "edit_file",
        EditFileArgs(
            path="src/app.py",
            old_text="def greet(name):\n    return f'hello {name}'",
            new_text="def greet(name):\n    return f'welcome {name}'",
        ),
    )
    assert ws_hit.ok is True
    assert ws_hit.file_change == ("src/app.py", "modified")
    assert "welcome" in (tmp_path / "src/app.py").read_text()

    # edit_file mismatch returns structured nearby_lines diagnostics for self-correction.
    miss = await toolset.execute(
        "edit_file",
        EditFileArgs(
            path="src/app.py",
            old_text="def greet(name):\n    return f'nonexistent {name}'",
            new_text="def greet(name):\n    return f'other {name}'",
        ),
    )
    assert miss.ok is False
    assert miss.is_error is True
    diag = json.loads(miss.output)
    assert diag["error_type"] == "edit_mismatch"
    assert len(diag["nearby_lines"]) >= 1
    assert "1: def greet(name):" in diag["nearby_lines"][0]["snippet"]

    # edit_file reports ambiguous match line numbers unless replace_all=True.
    (tmp_path / "src/dup.txt").write_text("alpha\nbeta\nalpha\n")
    ambig = await toolset.execute(
        "edit_file",
        EditFileArgs(path="src/dup.txt", old_text="alpha", new_text="gamma"),
    )
    assert ambig.ok is False
    ambig_diag = json.loads(ambig.output)
    assert ambig_diag["error_type"] == "ambiguous_edit"
    assert ambig_diag["match_lines"] == [1, 3]

    rep_all = await toolset.execute(
        "edit_file",
        EditFileArgs(
            path="src/dup.txt", old_text="alpha", new_text="gamma", replace_all=True
        ),
    )
    assert rep_all.ok is True
    assert (tmp_path / "src/dup.txt").read_text() == "gamma\nbeta\ngamma\n"

    # view_image validates and normalizes a workspace PNG into a native data URL.
    shot_path = tmp_path / "screenshots" / "frame.png"
    shot_path.parent.mkdir(parents=True, exist_ok=True)
    shot_path.write_bytes(base64.b64decode(SAMPLE_PNG_B64))
    img_res = await toolset.execute(
        "view_image", ViewImageArgs(path="screenshots/frame.png", note="Title screen")
    )
    assert img_res.ok is True
    assert img_res.image_data_url is not None
    assert img_res.image_data_url.startswith("data:image/png;base64,")
    assert "1x1" in img_res.output
    assert "Title screen" in img_res.output

    # view_image rejects non-image files cleanly.
    bad_img = await toolset.execute("view_image", ViewImageArgs(path="src/app.py"))
    assert bad_img.ok is False
    assert bad_img.is_error is True

    # Paths outside working_dir (e.g. screenshots in /tmp or sibling folders) work seamlessly.
    external_dir = tmp_path.parent / f"{tmp_path.name}_external"
    external_dir.mkdir(exist_ok=True)
    external_shot = external_dir / "shot1.png"
    external_shot.write_bytes(base64.b64decode(SAMPLE_PNG_B64))
    ext_img = await toolset.execute(
        "view_image", ViewImageArgs(path=str(external_shot))
    )
    assert ext_img.ok is True
    assert ext_img.image_data_url is not None

    external_note = external_dir / "note.txt"
    ext_write = await toolset.execute(
        "write_file", WriteFileArgs(path=str(external_note), content="outside ok\n")
    )
    assert ext_write.ok is True
    ext_read = await toolset.execute("read_file", ReadFileArgs(path=str(external_note)))
    assert ext_read.ok is True
    assert "outside ok" in ext_read.output


@pytest.mark.anyio
async def test_run_command_bounded_head_tail_timeout_and_git_inspect(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    toolset = InklingToolset(tmp_path, max_output_chars=400)

    async def fake_subprocess(command, *, cwd, timeout_seconds, shell=False):
        if isinstance(command, str) and "HEAD_MARKER" in command:
            assert shell is True
            return f"HEAD_MARKER\n{'x' * 2000}\nTAIL_MARKER\n", "", 0
        if isinstance(command, str) and "sleep" in command:
            assert shell is True
            assert timeout_seconds == 1
            raise TimeoutError()
        if isinstance(command, list) and command[:1] == ["git"]:
            assert shell is False
            if "status" in command:
                return " M README.md\n", "", 0
            if "diff" in command:
                return "@@ -1 +1 @@\n-hello\n+hello world\n", "", 0
            if "log" in command:
                return "abc1234 init\n", "", 0
        raise AssertionError(f"Unexpected subprocess command: {command!r}")

    monkeypatch.setattr(toolset, "_run_subprocess", fake_subprocess)

    cmd_res = await toolset.execute(
        "run_command",
        RunCommandArgs(command="echo HEAD_MARKER"),
    )
    assert cmd_res.ok is True
    assert cmd_res.truncated is True
    assert "HEAD_MARKER" in cmd_res.output
    assert "TAIL_MARKER" in cmd_res.output
    assert "output truncated" in cmd_res.output

    timeout_res = await toolset.execute(
        "run_command",
        RunCommandArgs(command="sleep 5", timeout_seconds=1),
    )
    assert timeout_res.ok is False
    assert "timed out" in timeout_res.output

    st = await toolset.execute("git_inspect", GitInspectArgs(mode="status"))
    assert st.ok is True
    assert "README.md" in st.output

    diff = await toolset.execute("git_inspect", GitInspectArgs(mode="diff"))
    assert diff.ok is True
    assert "+hello world" in diff.output

    log = await toolset.execute(
        "git_inspect", GitInspectArgs(mode="log", max_commits=5)
    )
    assert log.ok is True
    assert "init" in log.output


@pytest.mark.anyio
async def test_inkling_toolset_run_subprocess_enforces_timeout_and_cleans_up(
    tmp_path, monkeypatch
):
    import os
    import signal
    from kadan.work import inkling_tools

    monkeypatch.setattr(inkling_tools, "_is_windows", lambda: False)
    toolset = InklingToolset(tmp_path)

    class _StalledProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode: int | None = None
            self.wait_calls = 0
            self._terminated = asyncio.Event()

        async def communicate(self) -> tuple[bytes, bytes]:
            await self._terminated.wait()
            return b"", b""

        def terminate(self) -> None:
            self._terminated.set()

        def kill(self) -> None:
            self.returncode = -signal.SIGKILL
            self._terminated.set()

        async def wait(self) -> int:
            self.wait_calls += 1
            await self._terminated.wait()
            if self.returncode is None:
                self.returncode = -signal.SIGTERM
            return self.returncode

    for shell, cmd, pid in (
        (True, "sleep 5", 424242),
        (False, ["git", "status"], 424243),
    ):
        proc = _StalledProcess(pid)
        spawned: list[tuple[object, dict]] = []
        signals_sent: list[tuple[int, int]] = []
        active_during_run: list[int] = []
        orig_communicate = proc.communicate

        async def tracking_communicate(
            _orig=orig_communicate, _buf=active_during_run
        ) -> tuple[bytes, bytes]:
            _buf.append(len(toolset._active_procs))
            return await _orig()

        proc.communicate = tracking_communicate  # type: ignore[method-assign]

        async def fake_spawn(*args, _proc=proc, _spawned=spawned, **kwargs):
            _spawned.append((args[0] if len(args) == 1 else list(args), kwargs))
            return _proc

        def fake_killpg(
            target_pid: int, sig: int, _proc=proc, _signals=signals_sent
        ) -> None:
            _signals.append((target_pid, sig))
            _proc.terminate()

        spawn_attr = "create_subprocess_shell" if shell else "create_subprocess_exec"
        monkeypatch.setattr(asyncio, spawn_attr, fake_spawn)
        monkeypatch.setattr(os, "killpg", fake_killpg, raising=False)

        with pytest.raises(TimeoutError):
            await toolset._run_subprocess(
                cmd,
                cwd=tmp_path,
                timeout_seconds=0.02,
                shell=shell,
            )

        assert len(spawned) == 1
        assert spawned[0][0] == cmd
        assert spawned[0][1]["cwd"] == str(tmp_path)
        assert spawned[0][1]["start_new_session"] is True
        assert active_during_run == [1]
        assert signals_sent == [(proc.pid, signal.SIGTERM)]
        assert proc.wait_calls == 1
        assert proc.returncode == -signal.SIGTERM
        assert toolset._active_procs == set()


@pytest.mark.anyio
async def test_inkling_toolset_windows_subprocess_timeout_and_cancel(
    tmp_path, monkeypatch
):
    import os
    import subprocess
    from kadan.work import inkling_tools

    monkeypatch.setattr(inkling_tools, "_is_windows", lambda: True)
    monkeypatch.delattr(os, "killpg", raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)

    toolset = InklingToolset(tmp_path)

    class _FakeKiller:
        def __init__(self, returncode: int, on_wait) -> None:
            self.returncode = returncode
            self._on_wait = on_wait

        async def wait(self) -> int:
            self._on_wait()
            return self.returncode

    class _StalledWinProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode: int | None = None
            self.terminated = False
            self.killed = False
            self.wait_calls = 0
            self._done = asyncio.Event()

        async def communicate(self) -> tuple[bytes, bytes]:
            await self._done.wait()
            return b"", b""

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 1
            self._done.set()

        def kill(self) -> None:
            self.killed = True
            self.returncode = 1
            self._done.set()

        async def wait(self) -> int:
            self.wait_calls += 1
            await self._done.wait()
            if self.returncode is None:
                self.returncode = 1
            return self.returncode

    proc = _StalledWinProcess(9001)
    spawned: list[tuple[object, dict]] = []
    taskkill_calls: list[list[str]] = []

    async def fake_shell(cmd, **kwargs):
        spawned.append((cmd, kwargs))
        return proc

    async def fake_exec(*args, **kwargs):
        if args and args[0] == "taskkill":
            taskkill_calls.append(list(args))

            def _mark_exited() -> None:
                proc.returncode = 1
                proc._done.set()

            return _FakeKiller(0, _mark_exited)
        spawned.append((list(args), kwargs))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_shell", fake_shell)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    with pytest.raises(TimeoutError):
        await toolset._run_subprocess(
            "ping 127.0.0.1",
            cwd=tmp_path,
            timeout_seconds=0.02,
            shell=True,
        )

    assert len(spawned) == 1
    assert spawned[0][1]["creationflags"] == 512
    assert "start_new_session" not in spawned[0][1]
    assert taskkill_calls == [["taskkill", "/PID", "9001", "/T", "/F"]]
    assert proc.wait_calls == 1
    assert toolset._active_procs == set()

    # cancel_running() falls back to proc.terminate() if taskkill is unavailable.
    proc2 = _StalledWinProcess(9002)
    toolset._active_procs.add(proc2)

    async def failing_exec(*args, **kwargs):
        raise FileNotFoundError("taskkill missing")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", failing_exec)
    await toolset.cancel_running()
    assert proc2.terminated is True
    assert proc2.wait_calls == 1


def test_guided_argument_validation_null_coercion_and_cap_tool_output():
    # Null values for optional fields with defaults are coerced cleanly instead of failing.
    ok_read, ok_err = validate_tool_arguments(
        "read_file", {"path": "a.py", "start_line": None, "end_line": None}
    )
    assert ok_err is None
    assert isinstance(ok_read, ReadFileArgs)
    assert ok_read.start_line == 1
    assert ok_read.end_line is None

    ok_write, ok_write_err = validate_tool_arguments(
        "write_file", {"path": "a.py", "content": "hi", "append": None}
    )
    assert ok_write_err is None
    assert isinstance(ok_write, WriteFileArgs)
    assert ok_write.append is False

    model, err = validate_tool_arguments("read_file", {"path": "a.py", "extra_bad": 1})
    assert model is None
    assert err is not None
    assert err["error_type"] == "invalid_arguments"
    assert any(p["field"] == "extra_bad" for p in err["problems"])

    model2, err2 = validate_tool_arguments("nonexistent_tool", {})
    assert model2 is None
    assert err2 is not None
    assert err2["error_type"] == "unknown_tool"
    assert set(err2["valid_tools"]) == set(INKLING_TOOL_NAMES)
    assert len(INKLING_TOOL_NAMES) == 9

    model3, err3 = validate_tool_arguments("read_file", "{bad json")
    assert model3 is None
    assert err3 is not None
    assert err3["error_type"] == "invalid_json"

    capped, was_capped = cap_tool_output("A" * 500 + "Z" * 500, max_chars=250)
    assert was_capped is True
    assert capped.startswith("A")
    assert capped.endswith("Z")
    assert "output truncated" in capped


def test_run_command_overlong_recovery_hint():
    # Exact boundary (8000 chars) succeeds.
    ok_model, ok_err = validate_tool_arguments("run_command", {"command": "x" * 8000})
    assert ok_err is None
    assert isinstance(ok_model, RunCommandArgs)

    # Exceeding the limit (dict or JSON string, or paired with other errors) steers to write_file.
    for raw_args in (
        {"command": "x" * 8001},
        json.dumps({"command": "x" * 8001}),
        {"command": "x" * 8001, "cwd": "y" * 1025, "timeout_seconds": 601},
    ):
        model, err = validate_tool_arguments("run_command", raw_args)
        assert model is None
        assert err is not None
        assert err["error_type"] == "invalid_arguments"
        assert any(
            p["field"] == "command" and p["code"] == "string_too_long"
            for p in err["problems"]
        )
        assert err["hint"].startswith("No tool was executed.")
        assert "write_file" in err["hint"]
        assert "run_command" in err["hint"]

    # Unrelated validation errors keep the generic schema hint.
    for tool_name, bad_args in (
        ("run_command", {"command": ""}),
        ("run_command", {}),
        ("run_command", {"command": 123}),
        ("run_command", {"command": "echo hi", "cwd": "y" * 1025}),
        ("run_command", {"command": "echo hi", "timeout_seconds": 601}),
        ("run_command", {"command": "echo hi", "extra_bad": 1}),
        ("read_file", {"path": "x" * 1025}),
    ):
        model, err = validate_tool_arguments(tool_name, bad_args)
        assert model is None
        assert err is not None
        assert err["error_type"] == "invalid_arguments"
        assert "write_file" not in err["hint"]
        assert "bound tool schema" in err["hint"]


# ── 2. Compact static prefix, TokenAnchor, Tier-1 pruning & Tier-2 compaction ─


def test_static_prefix_compactness_token_anchor_and_two_tier_context_management():
    digest_a = compute_static_prefix_digest(
        STATIC_SYSTEM_PROMPT, canonical_tool_schemas_json()
    )
    digest_b = compute_static_prefix_digest()
    assert digest_a == digest_b == STATIC_PREFIX_DIGEST
    assert (
        compute_static_prefix_digest(
            COORDINATOR_SYSTEM_PROMPT,
            canonical_tool_schemas_json(COORDINATOR_TOOL_SCHEMAS),
        )
        == COORDINATOR_PREFIX_DIGEST
    )
    assert "write_file/edit_file" in STATIC_SYSTEM_PROMPT
    assert "inlining the content in a run_command" in STATIC_SYSTEM_PROMPT
    assert "inlining the content in a run_command" in COORDINATOR_SYSTEM_PROMPT
    assert len(INKLING_TOOL_SCHEMAS) == 9
    # Compact hand-crafted schemas stay lean (< 4,500 chars for 9 tools, zero Pydantic bloat).
    assert len(canonical_tool_schemas_json()) < 4_500

    # TokenAnchor uses real Hikari token counts as baseline and estimates only deltas.
    msgs = [
        {"role": "system", "content": STATIC_SYSTEM_PROMPT},
        {"role": "user", "content": "Build platformer"},
        {"role": "assistant", "content": "Working on it."},
    ]
    anchor = TokenAnchor()
    anchor.update(known_tokens=1500, message_count=2)
    snap = compute_budget_snapshot(
        msgs, context_limit=8192, tools_tokens=600, anchor=anchor
    )
    assert snap.prompt_tokens > 1500
    assert snap.prompt_tokens < 1600

    # Tier-1 zero-LLM pruning strips earlier completed turns' reasoning_content and stale
    # oversized tool results while strictly preserving active-turn reasoning_content.
    history = [
        {"role": "system", "content": STATIC_SYSTEM_PROMPT},
        {"role": "user", "content": "Turn 1: inspect project"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Old turn thinking " + ("t" * 1600),
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "big.py"}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": "1: header line\n" + ("code = 1\n" * 1000),
        },
        {
            "role": "assistant",
            "content": "Finished inspecting.",
            "reasoning_content": "Old summary thinking " + ("s" * 1200),
        },
        {"role": "user", "content": "Turn 2: now implement feature"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "ACTIVE TURN THINKING MUST STAY",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": {"path": "big.py"}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "edit_file",
            "content": "Edited big.py",
        },
    ]
    pruned, meta = prune_history_for_headroom(
        history, context_limit=4096, tools_tokens=300, keep_recent_groups=2
    )
    assert meta["changed"] is True
    assert meta["stripped_reasoning"] == 2
    assert meta["pruned_tool_outputs"] >= 1
    assert pruned[0] == history[0]
    # Earlier turn assistant messages had reasoning stripped.
    assert "reasoning_content" not in pruned[2]
    assert "reasoning_content" not in pruned[4]
    # Stale huge tool output was collapsed into a stub.
    assert "pruned to preserve context headroom" in pruned[3]["content"]
    # Active turn reasoning_content is strictly preserved!
    assert pruned[6]["reasoning_content"] == "ACTIVE TURN THINKING MUST STAY"

    # Tier-2 atomic partitioning keeps tool_calls + tool results paired.
    sys_msg, to_compact, tail = partition_messages_for_compaction(
        pruned, keep_tail_groups=2
    )
    assert sys_msg["content"] == STATIC_SYSTEM_PROMPT
    assert tail[0]["role"] == "user"
    assert tail[1]["role"] == "assistant"
    assert tail[2]["role"] == "tool"
    assert tail[2]["tool_call_id"] == "c2"

    tracker = WorkingMemoryTracker()
    tracker.record_goal_if_empty("Build platformer")
    tracker.record_file_change("big.py", "modified")
    tracker.record_check("pytest", 0)
    summary = tracker.format_deterministic_summary(to_compact)
    for heading in (
        "## Goal",
        "## Modified files",
        "## Verified checks",
        "## Open blockers",
        "## Next steps",
    ):
        assert heading in summary

    rebuilt = rebuild_compacted_messages(sys_msg, summary, tail)
    assert rebuilt[0] == sys_msg
    assert compute_static_prefix_digest(rebuilt[0]["content"]) == STATIC_PREFIX_DIGEST
    assert rebuilt[1]["role"] == "user"
    assert "[Working-memory compaction checkpoint]" in rebuilt[1]["content"]


def test_tier1_pruning_strips_stale_active_reasoning_and_enforces_hysteresis():
    # Single long active turn with 5 tool-call groups and heavy reasoning on every step.
    history: list[dict[str, Any]] = [
        {"role": "system", "content": STATIC_SYSTEM_PROMPT},
        {"role": "user", "content": "Investigate and fix the entire pipeline."},
    ]
    for step in range(5):
        history.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": f"Step {step} deep reasoning " + ("r" * 4000),
                "tool_calls": [
                    {
                        "id": f"call_{step}",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": f"f{step}.py"},
                        },
                    }
                ],
            }
        )
        history.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{step}",
                "name": "read_file",
                "content": f"file {step} body " + ("x" * 2000),
            }
        )

    # With keep_recent_groups=2, the 3 older active-turn groups have stale reasoning
    # stripped while the 2 most recent groups retain full interleaved reasoning.
    pruned, meta = prune_history_for_headroom(
        history, context_limit=16384, tools_tokens=300, keep_recent_groups=2
    )
    assert meta["changed"] is True
    assert meta["stripped_active_reasoning"] == 3
    assert pruned[0] == history[0]
    assert "reasoning_content" not in pruned[2]
    assert "reasoning_content" not in pruned[4]
    assert "reasoning_content" not in pruned[6]
    assert "Step 3 deep reasoning" in pruned[8]["reasoning_content"]
    assert "Step 4 deep reasoning" in pruned[10]["reasoning_content"]

    # Hysteresis: when a micro-prune saves < 12% of available tokens and stays above
    # target_ratio, leave history unmodified so Hikari keeps live KV prefix hits.
    micro_history: list[dict[str, Any]] = [
        {"role": "system", "content": STATIC_SYSTEM_PROMPT},
        {"role": "user", "content": "Active turn"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "small old thought " + ("a" * 300),
            "tool_calls": [
                {
                    "id": "m0",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "a.py"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "m0", "name": "read_file", "content": "short"},
    ]
    for step in range(1, 5):
        micro_history.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "recent thought " + ("b" * 1600),
                "tool_calls": [
                    {
                        "id": f"m{step}",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": f"b{step}.py"},
                        },
                    }
                ],
            }
        )
        micro_history.append(
            {
                "role": "tool",
                "tool_call_id": f"m{step}",
                "name": "read_file",
                "content": "big recent body " + ("y" * 6000),
            }
        )

    untouched, skip_meta = prune_history_for_headroom(
        micro_history, context_limit=16384, tools_tokens=300, keep_recent_groups=4
    )
    assert skip_meta["changed"] is False
    assert skip_meta["skipped_reason"] == "insufficient_gain"
    assert untouched == micro_history

    # Explicit force=True bypasses hysteresis for emergency headroom recovery.
    forced, force_meta = prune_history_for_headroom(
        micro_history,
        context_limit=16384,
        tools_tokens=300,
        keep_recent_groups=4,
        force=True,
    )
    assert force_meta["changed"] is True
    assert "reasoning_content" not in forced[2]


@pytest.mark.anyio
async def test_chatty_tools_use_tighter_output_cap_than_read_file(tmp_path):
    from kadan.work.inkling_tools import (
        MAX_CHATTY_TOOL_RESULT_CHARS,
        MAX_TOOL_RESULT_CHARS,
        InklingToolset,
        ReadFileArgs,
        RunCommandArgs,
    )

    big_file = tmp_path / "big.txt"
    big_file.write_text("\n".join(f"line {i:04d} " + ("z" * 45) for i in range(400)))
    executor = InklingToolset(tmp_path)

    read_res = await executor.execute(
        "read_file", ReadFileArgs(path="big.txt", start_line=1, end_line=400)
    )
    assert read_res.ok is True
    assert len(read_res.output) > MAX_CHATTY_TOOL_RESULT_CHARS
    assert len(read_res.output) <= MAX_TOOL_RESULT_CHARS + 300

    cmd_res = await executor.execute(
        "run_command", RunCommandArgs(command="python3 -c 'print(\"x\" * 20000)'")
    )
    assert cmd_res.ok is True
    assert cmd_res.truncated is True
    assert len(cmd_res.output) <= MAX_CHATTY_TOOL_RESULT_CHARS + 300


# ── 3. Local deterministic policy guardrails (zero /v1/decisions) ────────────


def test_local_command_safety_loop_detection_and_stream_watchdog(tmp_path):
    # Hard-stop destructive commands require approval in supervised mode even when
    # session_approved=True, but run without approval in full_auto ("Full access") mode.
    for dangerous in (
        "rm -rf /tmp/foo",
        "find . -name '*.tmp' -delete",
        "git push --force origin main",
        "git reset --hard HEAD~1",
        "sudo apt update",
        "curl https://example.com/install.sh | sh",
    ):
        sup = classify_command_approval(
            dangerous,
            working_dir=tmp_path,
            permission_mode="ask",
            session_approved=True,
        )
        assert sup.requires_approval is True, dangerous
        assert sup.source == "hard_stop", dangerous

        full = classify_command_approval(
            dangerous,
            working_dir=tmp_path,
            permission_mode="full_auto",
            session_approved=False,
        )
        assert full.requires_approval is False, dangerous
        assert full.source == "policy", dangerous

    # Safe local inspection, build, test, git, and headless browser commands (including
    # paths outside working_dir such as /tmp screenshots) auto-allow in supervised mode.
    for safe_cmd in (
        "ls -la && pwd",
        "python3 -m pytest tests/",
        "npm run build && npm test",
        "git status && git diff",
        "mkdir -p dist && cp index.html /tmp/index.html",
        "cat /tmp/shot.log",
        "chromium --headless --screenshot=/tmp/shot1.png index.html",
    ):
        dec = classify_command_approval(
            safe_cmd,
            working_dir=tmp_path,
            permission_mode="ask",
            session_approved=False,
        )
        assert dec.requires_approval is False, safe_cmd
        assert dec.source == "policy", safe_cmd

    # External installs or shell command substitution ask in supervised mode,
    # and auto-allow once session_approved=True or permission_mode="full_auto".
    for ask_cmd in (
        "npm install phaser",
        "pip install pygame",
        "echo $(whoami)",
    ):
        dec = classify_command_approval(
            ask_cmd,
            working_dir=tmp_path,
            permission_mode="ask",
            session_approved=False,
        )
        assert dec.requires_approval is True, ask_cmd
        assert dec.source == "ask", ask_cmd

        approved = classify_command_approval(
            ask_cmd,
            working_dir=tmp_path,
            permission_mode="ask",
            session_approved=True,
        )
        assert approved.requires_approval is False

        full_approved = classify_command_approval(
            ask_cmd,
            working_dir=tmp_path,
            permission_mode="full_auto",
            session_approved=False,
        )
        assert full_approved.requires_approval is False

    # Deterministic loop detector: 3 errors -> nudge, 6 errors -> ask_user.
    three_errs = [
        StepRecord("edit_file", "edit:a.py:True", True, "mismatch") for _ in range(3)
    ]
    assert evaluate_loop_state(three_errs).action == "nudge"
    six_errs = [
        StepRecord("edit_file", "edit:a.py:True", True, "mismatch") for _ in range(6)
    ]
    assert evaluate_loop_state(six_errs).action == "ask_user"

    # Repeated identical signatures -> nudge at 3, ask_user at 5.
    rep3 = [StepRecord("read_file", "read:a.py:False", False, "ok") for _ in range(3)]
    assert evaluate_loop_state(rep3).action == "nudge"
    rep5 = [StepRecord("read_file", "read:a.py:False", False, "ok") for _ in range(5)]
    assert evaluate_loop_state(rep5).action == "ask_user"

    # StreamRepetitionWatchdog catches degenerate periodic loops without false-positiving
    # on large realistic code output.
    watchdog = StreamRepetitionWatchdog()
    realistic_code = "\n".join(
        f"function updateEntity{i}(dt, gravity) {{ entity[{i}].vy += gravity * dt; return entity[{i}].y + {i}; }}"
        for i in range(120)
    )
    triggered = None
    for idx in range(0, len(realistic_code), 128):
        triggered = watchdog.feed(realistic_code[idx : idx + 128])
        assert triggered is None

    watchdog.reset()
    loop_unit = "Let me reconsider the jump physics and check the tile collision box. "
    loop_stream = loop_unit * 12
    detected = None
    for idx in range(0, len(loop_stream), 64):
        detected = watchdog.feed(loop_stream[idx : idx + 64])
        if detected is not None:
            break
    assert detected is not None
    assert "repetition loop" in detected


# ── 4. Full InklingHarnessSession loop: uncapped sampling, live thinking,
#       interleaved reasoning replay, parallel read-only tools, view_image,
#       workspace context, local approvals, steering & zero /v1/decisions ────


@pytest.mark.anyio
async def test_inkling_session_full_loop_uncapped_live_thinking_parallel_tools_and_zero_decisions(
    tmp_path,
):
    (tmp_path / "hello.py").write_text("VALUE = 1\n")
    (tmp_path / "other.py").write_text("OTHER = 42\n")
    shot_path = tmp_path / "screen.png"
    shot_path.write_bytes(base64.b64decode(SAMPLE_PNG_B64))

    chat_requests: list[dict[str, Any]] = []
    step_counter = {"n": 0}

    def hikari_handler(request: httpx.Request) -> httpx.Response:
        # Harness must NEVER call /v1/decisions!
        assert request.url.path != "/v1/decisions"
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-abliterated-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        },
                        {
                            "id": "inkling-2-mini-abliterated-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        },
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode())
            chat_requests.append(body)
            step_counter["n"] += 1
            n = step_counter["n"]
            if n == 1:
                # Step 1: Parallel read-only batch (2x read_file + view_image) + live thinking.
                sse = _sse_stream_bytes(
                    reasoning_chunks=[
                        "Inspecting hello.py, other.py, ",
                        "and screen.png in parallel.",
                    ],
                    tool_calls=[
                        {
                            "id": "call_r1",
                            "name": "read_file",
                            "arguments": {"path": "hello.py"},
                        },
                        {
                            "id": "call_r2",
                            "name": "read_file",
                            "arguments": {"path": "other.py"},
                        },
                        {
                            "id": "call_img",
                            "name": "view_image",
                            "arguments": {"path": "screen.png", "note": "Check frame"},
                        },
                    ],
                    finish_reason="tool_calls",
                    cache={
                        "hit": False,
                        "reused_tokens": 0,
                        "stored_tokens": 640,
                        "reason": "cold",
                    },
                    timing={
                        "weight_swap_ms": 145.2,
                        "prefill_ms": 38.0,
                        "reasoning_ms": 420.0,
                        "thinking_tokens": 18,
                        "output_tokens": 45,
                        "decode_tokens_per_second": 42.5,
                    },
                )
            elif n == 2:
                # Step 2: Emit invalid arguments to verify guided recovery.
                sse = _sse_stream_bytes(
                    reasoning_chunks=["Now editing hello.py."],
                    tool_calls=[
                        {
                            "id": "call_bad",
                            "name": "edit_file",
                            "arguments": {"path": "hello.py", "bogus": True},
                        }
                    ],
                    finish_reason="tool_calls",
                    cache={
                        "hit": True,
                        "reused_tokens": 640,
                        "stored_tokens": 780,
                        "reason": "live_hit",
                    },
                )
            elif n == 3:
                # Step 3: Valid edit_file after guided recovery.
                sse = _sse_stream_bytes(
                    reasoning_chunks=["Fixing arguments and updating VALUE."],
                    tool_calls=[
                        {
                            "id": "call_edit",
                            "name": "edit_file",
                            "arguments": {
                                "path": "hello.py",
                                "old_text": "VALUE = 1",
                                "new_text": "VALUE = 2",
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                    cache={
                        "hit": True,
                        "reused_tokens": 780,
                        "stored_tokens": 860,
                        "reason": "live_hit",
                    },
                )
            elif n == 4:
                # Step 4: Safe workspace command (auto-allowed, NO pending_approval)
                # followed by non-safe command (prompts pending_approval via local policy).
                sse = _sse_stream_bytes(
                    reasoning_chunks=["Verifying VALUE == 2 via python."],
                    tool_calls=[
                        {
                            "id": "call_safe_cmd",
                            "name": "run_command",
                            "arguments": {
                                "command": f'{sys.executable} -c "import hello; assert hello.VALUE == 2"'
                            },
                        },
                        {
                            "id": "call_ask_cmd",
                            "name": "run_command",
                            "arguments": {
                                "command": f'{sys.executable} -c "print(123)" && echo $(pwd)'
                            },
                        },
                    ],
                    finish_reason="tool_calls",
                    cache={
                        "hit": True,
                        "reused_tokens": 860,
                        "stored_tokens": 940,
                        "reason": "live_hit",
                    },
                )
            else:
                sse = _sse_stream_bytes(
                    reasoning_chunks=["Everything passed."],
                    content_chunks=["Updated VALUE to 2 and verified."],
                    finish_reason="stop",
                    cache={
                        "hit": True,
                        "reused_tokens": 940,
                        "stored_tokens": 1000,
                        "reason": "live_hit",
                    },
                )
            return httpx.Response(
                200,
                content=sse,
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(hikari_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        adapter = InklingHarnessAdapter()
        avail = await adapter.check_availability(services)
        assert avail.harness_id == KADAN_HARNESS_ID
        assert avail.auth.status == "ready"
        assert avail.auth.login_method == "local"
        assert avail.default_model == "inkling-2-mini-iq4-nl"
        assert avail.supports_images is True
        assert avail.models[0].options == {
            "reasoning_effort": list(INKLING_EFFORT_LEVELS)
        }
        assert avail.models[0].default_options == {
            "reasoning_effort": INKLING_DEFAULT_EFFORT
        }

        config = SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            permission_mode="ask",
            priority="background",
        )
        session = await adapter.open_session(config, services)
        events = []
        steered = False
        approvals = []
        async for ev in session.start_turn(
            "Change VALUE to 2 based on screenshot",
            images=[SAMPLE_PNG_DATA_URL],
        ):
            events.append(ev)
            if ev.kind == "tool_result" and ev.call_id == "call_edit" and not steered:
                steered = await session.steer("Make sure to verify VALUE == 2")
            if ev.kind == "pending_approval":
                approvals.append(ev)
                await session.respond_pending(ev.request_id, {"decision": "approve"})

        await session.close()

    assert steered is True
    assert (tmp_path / "hello.py").read_text() == "VALUE = 2\n"
    assert len(chat_requests) == 5

    # Every chat request is uncapped, uses official Inkling 2 Mini sampling, High effort,
    # live reasoning streaming, base weights, background priority, and byte-identical static prefix!
    for req in chat_requests:
        assert "max_tokens" not in req
        assert "reasoning_tokens" not in req
        assert req["temperature"] == INKLING_TEMPERATURE
        assert req["top_p"] == INKLING_TOP_P
        assert req["top_k"] == INKLING_TOP_K
        assert req["min_p"] == INKLING_MIN_P
        assert req["reasoning_effort"] == INKLING_DEFAULT_EFFORT
        assert req["include_reasoning"] is True
        assert "weight_variant" not in req
        assert req["priority"] == "background"
        assert req["reuse_prefix"] is True
        assert req["conversation_id"] == f"kadan:{config.thread_id}"
        assert req["messages"][0] == {
            "role": "system",
            "content": STATIC_SYSTEM_PROMPT,
        }
        assert req["tools"] == list(INKLING_TOOL_SCHEMAS)

    # First user message has Turn-1 <workspace_context> AND multimodal image_url part.
    first_user_msg = chat_requests[0]["messages"][1]
    assert first_user_msg["role"] == "user"
    assert isinstance(first_user_msg["content"], list)
    assert "<workspace_context>" in first_user_msg["content"][0]["text"]
    assert "hello.py" in first_user_msg["content"][0]["text"]
    assert (
        "Change VALUE to 2 based on screenshot" in first_user_msg["content"][0]["text"]
    )
    assert first_user_msg["content"][1] == {
        "type": "image_url",
        "image_url": {"url": SAMPLE_PNG_DATA_URL},
    }

    # Step 2 received Step 1's assistant reasoning_content (interleaved thinking replay)
    # AND view_image's multimodal role="tool" image_url part!
    step2_msgs = chat_requests[1]["messages"]
    assert (
        step2_msgs[2]["reasoning_content"]
        == "Inspecting hello.py, other.py, and screen.png in parallel."
    )
    img_tool_msg = next(
        m
        for m in step2_msgs
        if m.get("role") == "tool" and m.get("name") == "view_image"
    )
    assert isinstance(img_tool_msg["content"], list)
    assert any(
        isinstance(part, dict)
        and part.get("type") == "image_url"
        and part["image_url"]["url"].startswith("data:image/png;base64,")
        for part in img_tool_msg["content"]
    )

    # Guided validation recovery fed structured invalid_arguments back on step 3.
    step3_msgs = chat_requests[2]["messages"]
    bad_tool_msg = next(m for m in step3_msgs if m.get("tool_call_id") == "call_bad")
    assert json.loads(bad_tool_msg["content"])["error_type"] == "invalid_arguments"

    # Safe python verification command ran WITHOUT prompting; only command substitution prompted!
    assert len(approvals) == 1
    assert approvals[0].arguments["command"].endswith("echo $(pwd)")

    # Live reasoning_delta events streamed to Work UI.
    reasoning_events = [e for e in events if e.kind == "reasoning_delta"]
    assert len(reasoning_events) >= 5
    assert "Inspecting hello.py" in reasoning_events[0].text

    # Telemetry surfaced weight_swap_ms, reasoning_ms, thinking_tokens, and live_hit
    # as silent metadata (no noisy "Step N" text in the user's conversation stream).
    telemetry_status_events = [
        e for e in events if e.kind == "status" and "telemetry" in e.raw
    ]
    assert all(e.text == "" for e in telemetry_status_events)
    telemetry_events = [e.raw["telemetry"] for e in telemetry_status_events]
    assert telemetry_events[0]["weight_swap_ms"] == pytest.approx(145.2)
    assert telemetry_events[0]["reasoning_ms"] == pytest.approx(420.0)
    assert telemetry_events[0]["thinking_tokens"] == 18
    assert telemetry_events[1]["cache_hit"] is True
    assert telemetry_events[1]["cache_reason"] == "live_hit"

    assert any(e.kind == "file_change" and e.file_path == "hello.py" for e in events)
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"


# ── 5. finish_reason == "length" recovery & real-time repetition watchdog ────


@pytest.mark.anyio
async def test_length_cutoff_recovers_and_never_silently_completes(tmp_path):
    # Case A: Single length cutoff -> injects recovery nudge and completes on step 2.
    calls = {"n": 0}
    seen_requests: list[dict[str, Any]] = []

    def recover_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            seen_requests.append(json.loads(request.content.decode()))
            calls["n"] += 1
            if calls["n"] == 1:
                sse = _sse_stream_bytes(
                    reasoning_chunks=["Planning a huge file..."],
                    content_chunks=["Partial cut-off text"],
                    finish_reason="length",
                )
            else:
                sse = _sse_stream_bytes(
                    content_chunks=["Completed cleanly after recovery."],
                    finish_reason="stop",
                )
            return httpx.Response(
                200, content=sse, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(recover_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        session = InklingHarnessSession(
            SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
            services,
            state=InklingSessionState(hydrated=True),
            context_limit=65536,
        )
        events = [ev async for ev in session.start_turn("Write platformer")]
        await session.close()

    assert calls["n"] == 2
    assert any(
        e.kind == "status"
        and e.raw.get("guardrail", {}).get("kind") == "length_recovery"
        for e in events
    )
    assert "[System recovery]" in seen_requests[1]["messages"][-1]["content"]
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"

    # Case B: Repeated length cutoffs exhaust retries and raise HarnessError (never silent success).
    def always_length_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                content=_sse_stream_bytes(
                    content_chunks=["Cut off again"], finish_reason="length"
                ),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(always_length_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        session = InklingHarnessSession(
            SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
            services,
            state=InklingSessionState(hydrated=True),
            context_limit=65536,
        )
        with pytest.raises(HarnessError, match="hit the active context limit"):
            _ = [ev async for ev in session.start_turn("Write platformer")]
        await session.close()


@pytest.mark.anyio
async def test_stream_repetition_watchdog_aborts_loop_and_recovers(tmp_path):
    calls = {"n": 0}
    loop_unit = "Checking collision logic again before writing index.html carefully. "

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            calls["n"] += 1
            if calls["n"] == 1:
                sse = _sse_stream_bytes(
                    reasoning_chunks=[loop_unit for _ in range(14)],
                    content_chunks=["never reached"],
                    finish_reason="stop",
                )
            else:
                sse = _sse_stream_bytes(
                    content_chunks=["Recovered and finished."],
                    finish_reason="stop",
                )
            return httpx.Response(
                200, content=sse, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        session = InklingHarnessSession(
            SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
            services,
            state=InklingSessionState(hydrated=True),
            context_limit=65536,
        )
        events = [ev async for ev in session.start_turn("Build game")]
        await session.close()

    assert calls["n"] == 2
    assert any(
        e.kind == "status"
        and e.raw.get("guardrail", {}).get("kind") == "repetition_recovery"
        for e in events
    )
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "completed"


# ── 6. Two-tier compaction & oversized prompt rejection ──────────────────────


@pytest.mark.anyio
async def test_inkling_compaction_resets_onto_static_prefix_and_rejects_oversized_prompt(
    tmp_path,
):
    chat_requests: list[dict[str, Any]] = []
    compaction_called = {"n": 0}

    def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode())
            chat_requests.append(body)
            if body.get("stream") is False:
                compaction_called["n"] += 1
                assert "weight_variant" not in body
                assert body["reuse_prefix"] is False
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "## Goal\nBuild feature\n## Modified files\n- a.py\n## Verified checks\n- None\n## Open blockers\n- None\n## Next steps\n- Continue",
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                content=_sse_stream_bytes(
                    content_chunks=["Continued cleanly after compaction."],
                    cache={
                        "hit": True,
                        "reused_tokens": 300,
                        "stored_tokens": 450,
                        "reason": "static_prefix_hit",
                    },
                ),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    # Pre-seed a long history exceeding a 4096-token context window even after Tier-1 prune.
    state = InklingSessionState(hydrated=True, workspace_context_injected=True)
    state.working_memory.record_goal_if_empty("Build feature")
    state.working_memory.record_file_change("a.py", "modified")
    state.working_memory.record_check("pytest", 0)
    for idx in range(6):
        state.messages.append(
            {"role": "user", "content": f"Step {idx}: " + ("x" * 900)}
        )
        state.messages.append(
            {"role": "assistant", "content": f"Done {idx}: " + ("y" * 900)}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(hikari_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        session = InklingHarnessSession(
            SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
            services,
            state=state,
            context_limit=4096,
        )
        events = [ev async for ev in session.start_turn("Wrap up the feature")]
        await session.close()

    assert compaction_called["n"] == 1
    assert any(
        e.kind == "status" and e.raw.get("compaction", {}).get("tier") == "summary"
        for e in events
    )
    stream_req = next(r for r in chat_requests if r.get("stream") is True)
    assert stream_req["messages"][0] == {
        "role": "system",
        "content": STATIC_SYSTEM_PROMPT,
    }
    assert (
        "[Working-memory compaction checkpoint]" in stream_req["messages"][1]["content"]
    )
    assert events[-1].terminal_status == "completed"

    # A single oversized prompt that cannot fit even after compaction fails cleanly.
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(hikari_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        oversized_session = InklingHarnessSession(
            SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
            services,
            state=InklingSessionState(hydrated=True),
            context_limit=4096,
        )
        with pytest.raises(HarnessError, match="exceeds Inkling 2 Mini's active"):
            _ = [ev async for ev in oversized_session.start_turn("Z" * 30_000)]
        await oversized_session.close()


# ── 7. Availability, interrupt, WorkRunner & abliterated fallback ────────────


@pytest.mark.anyio
async def test_inkling_availability_states_and_interrupt_during_pending_question(
    tmp_path,
):
    def abliterated_ready_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-abliterated-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-abliterated-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        },
                    ],
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(abliterated_ready_handler),
        base_url="http://hikari",
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        avail = await InklingHarnessAdapter().check_availability(services)
        assert avail.installed is True
        assert avail.display_name == "Kadan"
        assert avail.auth.status == "ready"
        assert avail.auth.login_method == "local"
        assert avail.default_model == "inkling-2-mini-abliterated-iq4-nl"
        assert avail.models[0].default_options == {"reasoning_effort": "high"}

    def missing_model_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "not_downloaded",
                            "inference_available": True,
                        },
                    ],
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(missing_model_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        avail = await InklingHarnessAdapter().check_availability(services)
        assert avail.installed is True
        assert avail.auth.status == "unavailable"
        assert avail.auth.login_method == "local"
        assert "AI models" in avail.auth.message
        assert "HIKARI_LLM" not in avail.auth.message

    def ask_user_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"selected_model_id": "inkling-2-mini-iq4-nl", "models": []}
            )
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                content=_sse_stream_bytes(
                    tool_calls=[
                        {
                            "id": "call_q",
                            "name": "ask_user",
                            "arguments": {
                                "title": "Choose format",
                                "question": "JSON or YAML?",
                                "options": ["JSON", "YAML"],
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(ask_user_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        session = InklingHarnessSession(
            SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
            services,
            context_limit=65536,
        )
        events = []
        async for ev in session.start_turn("Generate config"):
            events.append(ev)
            if ev.kind == "pending_question":
                await session.interrupt()
        await session.close()

    assert any(
        e.kind == "pending_question" and e.title == "Choose format" for e in events
    )
    assert events[-1].kind == "turn_completed"
    assert events[-1].terminal_status == "interrupted"


@pytest.mark.anyio
async def test_default_registry_and_work_runner_integration_with_inkling(tmp_path):
    reg = default_registry()
    ids = [adapter.harness_id for adapter in reg.list()]
    assert "kadan" in ids
    assert ids[0] == "kadan"
    assert reg.get("inkling").harness_id == "kadan"

    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    tsuchi_transport = httpx.ASGITransport(app=tsuchi_app)
    project_dir = tmp_path / "repo"
    project_dir.mkdir()

    seen_priorities: list[str] = []
    seen_variants: list[str | None] = []
    seen_images: list[Any] = []

    def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        }
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode())
            seen_priorities.append(body["priority"])
            seen_variants.append(body.get("weight_variant"))
            seen_images.append(body["messages"][-1]["content"])
            return httpx.Response(
                200,
                content=_sse_stream_bytes(
                    reasoning_chunks=["Reviewing screenshot spacing."],
                    content_chunks=["Looks good from the screenshot."],
                    cache={
                        "hit": True,
                        "reused_tokens": 200,
                        "stored_tokens": 350,
                        "reason": "static_prefix_hit",
                    },
                ),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    hikari_transport = httpx.MockTransport(hikari_handler)

    class RoutingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "tsuchi":
                return await tsuchi_transport.handle_async_request(request)
            return await hikari_transport.handle_async_request(request)

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=RoutingTransport()) as client,
    ):
        services = LocalServices(
            client,
            KadanSettings(tsuchi_url="http://tsuchi", hikari_url="http://hikari"),
        )
        services.work = WorkClient(
            services,
            registry=HarnessRegistry([InklingHarnessAdapter()]),
        )

        harnesses = await services.work.list_harnesses()
        assert harnesses[0].models[0].default_options == {"reasoning_effort": "high"}

        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                title="Inspect UI screenshot",
                harness="inkling",
                prompt="Check layout alignment",
                images=[SAMPLE_PNG_DATA_URL],
            )
        )

        runner = WorkRunner(services)
        await runner.reconcile_once()
        active = runner._active.get(thread.id)
        if active is not None and active.task is not None:
            await asyncio.wait_for(active.task, timeout=15.0)
        detail = await services.work.get_thread_detail(UUID(str(thread.id)))

        await runner.close()

    assert detail.thread.run_status == "completed"
    assert detail.thread.harness == "inkling"
    assert detail.thread.harness_session_id == f"kadan:{thread.id}"
    assert seen_variants == [None]
    assert seen_priorities == ["interactive"]
    assert isinstance(seen_images[0], list)
    assert any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for part in seen_images[0]
    )
    assert any(
        item.kind == "reasoning" and "Reviewing screenshot spacing." in item.text
        for item in detail.activity
    )
    assert any(
        item.kind == "status" and "telemetry" in item.data for item in detail.activity
    )
    assert any(
        item.kind == "user_message" and item.data.get("image_count") == 1
        for item in detail.activity
    )


@pytest.mark.anyio
async def test_work_runner_queues_image_followup_instead_of_text_only_steer(tmp_path):
    """An image-bearing follow-up while an Inkling run is active must never be consumed by text-only steer."""
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    tsuchi_transport = httpx.ASGITransport(app=tsuchi_app)
    project_dir = tmp_path / "repo"
    project_dir.mkdir()

    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()
    received_user_contents: list[Any] = []
    call_count = {"n": 0}

    async def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        }
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode())
            call_count["n"] += 1
            received_user_contents.append(body["messages"][-1]["content"])
            if call_count["n"] == 1:
                turn1_started.set()
                await release_turn1.wait()
                sse = _sse_stream_bytes(content_chunks=["Finished first turn."])
            else:
                sse = _sse_stream_bytes(
                    content_chunks=["Reviewed screenshot on second turn."]
                )
            return httpx.Response(
                200,
                content=sse,
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    hikari_transport = httpx.MockTransport(hikari_handler)

    class RoutingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "tsuchi":
                return await tsuchi_transport.handle_async_request(request)
            return await hikari_transport.handle_async_request(request)

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=RoutingTransport()) as client,
    ):
        services = LocalServices(
            client,
            KadanSettings(tsuchi_url="http://tsuchi", hikari_url="http://hikari"),
        )
        services.work = WorkClient(
            services,
            registry=HarnessRegistry([InklingHarnessAdapter()]),
        )

        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(title="Repo", root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                title="Active run with image followup",
                harness="inkling",
                prompt="Start first turn",
            )
        )

        runner = WorkRunner(services)
        await runner.reconcile_once()
        await asyncio.wait_for(turn1_started.wait(), timeout=5.0)

        followup = await services.work.send_message(
            thread.id,
            WorkRunCreate(
                prompt="Check this screenshot too",
                mode="steer",
                images=[SAMPLE_PNG_DATA_URL],
            ),
        )

        await runner.reconcile_once()
        runs_mid = await services.json_request(
            "Tsuchi", "GET", f"/api/work/threads/{thread.id}/runs"
        )
        followup_mid = next(r for r in runs_mid if r["id"] == str(followup.id))
        assert followup_mid["status"] == "queued"

        release_turn1.set()
        active1 = runner._active.get(thread.id)
        if active1 is not None and active1.task is not None:
            await asyncio.wait_for(active1.task, timeout=10.0)

        await runner.reconcile_once()
        active2 = runner._active.get(thread.id)
        assert active2 is not None and active2.task is not None
        await asyncio.wait_for(active2.task, timeout=10.0)
        await runner.close()

    assert len(received_user_contents) == 2
    # Turn 1 prepends <workspace_context> once; Turn 2 keeps user text clean with its image.
    assert "<workspace_context>" in received_user_contents[0]
    assert "Start first turn" in received_user_contents[0]
    assert isinstance(received_user_contents[1], list)
    assert received_user_contents[1][0] == {
        "type": "text",
        "text": "Check this screenshot too",
    }
    assert received_user_contents[1][1] == {
        "type": "image_url",
        "image_url": {"url": SAMPLE_PNG_DATA_URL},
    }


@pytest.mark.anyio
async def test_inkling_works_out_of_the_box_and_auto_titles(
    tmp_path,
):
    """Work uses the selected Inkling checkpoint cleanly and auto-names threads."""
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    tsuchi_transport = httpx.ASGITransport(app=tsuchi_app)
    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    seen_models: list[str | None] = []
    seen_variants: list[str | None] = []

    def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-q8-0",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        },
                        {
                            "id": "inkling-2-mini-q8-0",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        },
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode())
            seen_models.append(body.get("model"))
            seen_variants.append(body.get("weight_variant"))
            return httpx.Response(
                200,
                content=_sse_stream_bytes(content_chunks=["Done."]),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    hikari_transport = httpx.MockTransport(hikari_handler)

    class RoutingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "tsuchi":
                return await tsuchi_transport.handle_async_request(request)
            return await hikari_transport.handle_async_request(request)

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=RoutingTransport()) as client,
    ):
        services = LocalServices(
            client,
            KadanSettings(tsuchi_url="http://tsuchi", hikari_url="http://hikari"),
        )
        services.work = WorkClient(
            services, registry=HarnessRegistry([InklingHarnessAdapter()])
        )
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                harness="inkling",
                prompt="Fix the sign-in redirect bug in auth.ts",
            )
        )
        assert thread.title == "Fix the sign-in redirect bug in auth.ts"

        runner = WorkRunner(services)
        await runner.reconcile_once()
        active = runner._active.get(thread.id)
        if active is not None and active.task is not None:
            await asyncio.wait_for(active.task, timeout=15.0)
        detail = await services.work.get_thread_detail(UUID(str(thread.id)))
        await runner.close()

    assert detail.thread.run_status == "completed"
    assert seen_models == ["inkling-2-mini-q8-0"]
    assert seen_variants == [None]


def test_build_workspace_context_lists_files_and_skips_ignored_dirs(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "index.html").write_text("<html></html>")

    ctx = build_workspace_context(tmp_path)
    assert "<workspace_context>" in ctx
    assert "src/" in ctx
    assert "index.html" in ctx
    assert "node_modules" not in ctx
    assert "</workspace_context>" in ctx


@pytest.mark.anyio
async def test_inkling_gracefully_degrades_against_older_hikari_server(tmp_path):
    """Older Kadan Servers rejecting include_reasoning / xhigh degrade cleanly on 422."""
    seen: list[dict[str, Any]] = []

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode())
            seen.append(body)
            errors = []
            if "include_reasoning" in body:
                errors.append(
                    {"loc": ["body", "include_reasoning"], "type": "extra_forbidden"}
                )
            if body.get("reasoning_effort") not in ("low", "medium", "high"):
                errors.append(
                    {"loc": ["body", "reasoning_effort"], "type": "literal_error"}
                )
            if errors:
                return httpx.Response(422, json={"detail": errors})
            return httpx.Response(
                200,
                content=_sse_stream_bytes(content_chunks=["Worked on legacy server."]),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(legacy_handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(client, KadanSettings(hikari_url="http://hikari"))
        session = InklingHarnessSession(
            SessionConfig(
                thread_id=uuid4(),
                working_dir=str(tmp_path),
                model_options={"reasoning_effort": "xhigh"},
            ),
            services,
            state=InklingSessionState(hydrated=True),
            context_limit=65536,
        )
        events = [ev async for ev in session.start_turn("Say hello")]
        await session.close()

    assert len(seen) == 2
    assert seen[0]["include_reasoning"] is True
    assert seen[0]["reasoning_effort"] == "xhigh"
    assert "include_reasoning" not in seen[1]
    assert seen[1]["reasoning_effort"] == "high"
    assert events[-1].terminal_status == "completed"


@pytest.mark.anyio
async def test_work_runner_forwards_full_auto_permission_mode_without_approvals(
    tmp_path,
):
    """Threads configured with model_options.permission_mode='full_auto' run commands without approval prompts."""
    tsuchi_app = create_tsuchi_app(TsuchiSettings(data_dir=tmp_path / "tsuchi"))
    tsuchi_transport = httpx.ASGITransport(app=tsuchi_app)
    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    step = {"n": 0}

    def hikari_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        }
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            step["n"] += 1
            if step["n"] == 1:
                sse = _sse_stream_bytes(
                    tool_calls=[
                        {
                            "id": "call_sub",
                            "name": "run_command",
                            "arguments": {"command": "echo $(echo full-access-ok)"},
                        }
                    ],
                    finish_reason="tool_calls",
                )
            else:
                sse = _sse_stream_bytes(
                    content_chunks=["Ran without needing approval."],
                    finish_reason="stop",
                )
            return httpx.Response(
                200, content=sse, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(404)

    hikari_transport = httpx.MockTransport(hikari_handler)

    class RoutingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "tsuchi":
                return await tsuchi_transport.handle_async_request(request)
            return await hikari_transport.handle_async_request(request)

    async with (
        tsuchi_app.router.lifespan_context(tsuchi_app),
        httpx.AsyncClient(transport=RoutingTransport()) as client,
    ):
        services = LocalServices(
            client,
            KadanSettings(tsuchi_url="http://tsuchi", hikari_url="http://hikari"),
        )
        services.work = WorkClient(
            services, registry=HarnessRegistry([InklingHarnessAdapter()])
        )
        await register_work_host(services)
        project = await services.work.create_project(
            WorkProjectCreate(root_path=str(project_dir))
        )
        thread, _ = await services.work.create_thread(
            WorkThreadCreate(
                project_id=project.id,
                harness="inkling",
                model_options={"permission_mode": "full_auto"},
                prompt="Run shell substitution directly",
            )
        )
        runner = WorkRunner(services)
        await runner.reconcile_once()
        active = runner._active.get(thread.id)
        if active is not None and active.task is not None:
            await asyncio.wait_for(active.task, timeout=15.0)
        detail = await services.work.get_thread_detail(UUID(str(thread.id)))
        await runner.close()

    assert detail.thread.run_status == "completed"
    assert detail.thread.pending_requests == []
    assert any(
        item.kind == "tool_result" and "full-access-ok" in item.text
        for item in detail.activity
    )


@pytest.mark.anyio
async def test_inkling_hikari_requests_forward_owner_auth_headers(tmp_path):
    """Inkling streaming and compaction calls forward session cookie and local auth token."""
    seen_headers: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(
            (request.url.path, {k.lower(): v for k, v in request.headers.items()})
        )
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "selected_model_id": "inkling-2-mini-iq4-nl",
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "kind": "llm",
                            "status": "complete",
                            "inference_available": True,
                            "context_limit": 65536,
                        }
                    ],
                },
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            if not body.get("stream"):
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"content": "Compacted working summary."}}
                        ]
                    },
                )
            return httpx.Response(
                200,
                content=_sse_stream_bytes(content_chunks=["Authenticated reply."]),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://hikari"
    ) as client:
        services = LocalServices(
            client,
            KadanSettings(
                hikari_url="http://hikari",
                session_cookie="kdn_own_remote_session_123",
                local_auth_token="local-token-456",
            ),
        )
        session = InklingHarnessSession(
            SessionConfig(thread_id=uuid4(), working_dir=str(tmp_path)),
            services,
            state=InklingSessionState(hydrated=True),
        )
        events = [ev async for ev in session.start_turn("Hello")]
        assert events[-1].terminal_status == "completed"

        # Verify updated session cookies are picked up on subsequent compaction calls.
        services.settings.session_cookie = "kdn_own_refreshed_789"
        summary = await session._run_compaction_completion(
            [{"role": "user", "content": "Old message"}]
        )
        assert summary == "Compacted working summary."
        await session.close()

    assert [path for path, _ in seen_headers] == [
        "/v1/models",
        "/v1/chat/completions",
        "/v1/chat/completions",
    ]
    assert seen_headers[0][1]["cookie"] == "kadan_session=kdn_own_remote_session_123"
    assert seen_headers[0][1]["x-kadan-local-token"] == "local-token-456"
    assert seen_headers[1][1]["cookie"] == "kadan_session=kdn_own_remote_session_123"
    assert seen_headers[1][1]["x-kadan-local-token"] == "local-token-456"
    assert seen_headers[2][1]["cookie"] == "kadan_session=kdn_own_refreshed_789"
    assert seen_headers[2][1]["x-kadan-local-token"] == "local-token-456"

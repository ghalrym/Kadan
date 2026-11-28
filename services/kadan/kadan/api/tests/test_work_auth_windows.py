"""Cross-platform and Windows ConPTY tests for Kadan Work CLI sign-in."""

import asyncio
import os
import sys
from unittest.mock import AsyncMock

import pytest

from kadan.work import auth_flows
from kadan.work.pty_process import (
    build_windows_environment_block,
    login_env,
    resolve_windows_command,
)


def test_windows_command_and_env_helpers(tmp_path):
    comspec = r"C:\Windows\System32\cmd.exe"
    app, cmdline = resolve_windows_command(
        ["claude", "setup-token"],
        environ={"ComSpec": comspec},
        which=lambda name: (
            r"C:\Program Files\npm\claude.cmd" if name == "claude" else None
        ),
        is_file=lambda _path: False,
    )
    assert app == comspec
    assert (
        cmdline
        == f'"{comspec}" /d /s /c ""C:\\Program Files\\npm\\claude.cmd" setup-token"'
    )

    env = login_env(
        tmp_path,
        base={"UserProfile": "C:/Users/real", "PATH": "C:/Windows/System32"},
        is_windows=True,
    )
    assert env["HOME"] == str(tmp_path)
    assert env["USERPROFILE"] == str(tmp_path)
    assert "UserProfile" not in env

    block = build_windows_environment_block({"b": "2", "A": "1", "a": "override"})
    assert block == "a=override\0b=2\0\0"


def test_claude_work_sign_in_completes_through_pty(tmp_path):
    script = tmp_path / "fake_claude.py"
    script.write_text(
        "import sys\n"
        "assert sys.argv[1:] == ['setup-token'], sys.argv\n"
        "print('https://claude.com/cai/oauth/authorize?code=true&state=workpty', flush=True)\n"
        "code = sys.stdin.readline().strip()\n"
        "print(f'sk-ant-oat01-{code}', flush=True)\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        binary = tmp_path / "claude.cmd"
        binary.write_text(
            f'@echo off\r\n"{sys.executable}" -u "{script}" %*\r\n',
            encoding="utf-8",
        )
    else:
        binary = tmp_path / "claude"
        binary.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" -u "{script}" "$@"\n',
            encoding="utf-8",
        )
        binary.chmod(0o755)

    services = AsyncMock()
    run = auth_flows.CliLoginRun("claude", str(binary), services)

    async def exercise():
        state = await run.start()
        assert state.status == "waiting"
        assert (
            state.authorize_url
            == "https://claude.com/cai/oauth/authorize?code=true&state=workpty"
        )
        await run.submit_code("work_42")
        await asyncio.wait_for(asyncio.gather(*run.tasks), timeout=15)

    asyncio.run(exercise())

    services.json_request.assert_awaited_once_with(
        "Tsuchi",
        "PUT",
        "/api/work/harnesses/claude",
        json={
            "credential": "sk-ant-oat01-work_42",
            "auth_mode": "oauth_token",
            "account_label": "Claude subscription",
            "metadata": {},
        },
    )
    assert run.state.status == "ready"
    assert not run.home.exists()


def test_claude_work_sign_in_cancel_stops_process_and_cleans_up(tmp_path):
    script = tmp_path / "slow_claude.py"
    script.write_text(
        "import time\n"
        "print('https://claude.com/cai/oauth/authorize?code=true&state=cancelme', flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        binary = tmp_path / "claude.cmd"
        binary.write_text(
            f'@echo off\r\n"{sys.executable}" -u "{script}" %*\r\n',
            encoding="utf-8",
        )
    else:
        binary = tmp_path / "claude"
        binary.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" -u "{script}" "$@"\n',
            encoding="utf-8",
        )
        binary.chmod(0o755)

    run = auth_flows.CliLoginRun("claude", str(binary), AsyncMock())

    async def exercise():
        state = await run.start()
        assert state.status == "waiting"
        await run.close()

    asyncio.run(exercise())

    assert run.state.status == "error"
    assert "cancelled" in run.state.message.lower()
    assert not run.home.exists()


def test_missing_claude_binary_reports_error_and_cleans_up(tmp_path):
    missing = tmp_path / "does-not-exist-claude"
    run = auth_flows.CliLoginRun("claude", str(missing), AsyncMock())

    state = asyncio.run(run.start())

    assert state.status == "error"
    assert "not installed" in state.message
    assert not run.home.exists()


def test_resolve_windows_command_missing_raises():
    with pytest.raises(FileNotFoundError):
        resolve_windows_command(
            ["missing-claude", "setup-token"],
            which=lambda _name: None,
            is_file=lambda _path: False,
        )

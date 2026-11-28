import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from api.services import pty_process, subscription_login
from api.services.pty_process import (
    PtyProcess,
    build_windows_environment_block,
    login_env,
    resolve_subprocess_args,
    resolve_windows_command,
)
from api.services.subscription_login import (
    CLAUDE_URL,
    CODEX_CODE,
    CODEX_URL,
    LoginFailure,
    LoginRun,
    SubscriptionLogins,
    clean,
)

CODEX_OUTPUT = (
    b"Follow these steps to sign in with ChatGPT using device code authorization:\n\n"
    b"1. Open this link in your browser and sign in to your account\n"
    b"   \x1b[94mhttps://auth.openai.com/codex/device\x1b[0m\n\n"
    b"2. Enter this one-time code \x1b[90m(expires in 15 minutes)\x1b[0m\n"
    b"   \x1b[94mTZPF-DBS7F\x1b[0m\n"
)
CLAUDE_OUTPUT = (
    b"\x1b[2GPaste\x1b[8Gcode\r\r\n"
    b"\x1b]8;id=x;https://claude.com/cai/oauth/authorize?code=true&state=abc\x07"
    b"https://claude.com/cai/oauth/authorize?code=true&state=abc\x1b]8;;\x07\r\r\n"
)


class FakeProcess:
    def __init__(self, returncode=0):
        self.returncode = None
        self.exit_code = returncode

    async def wait(self):
        self.returncode = self.exit_code
        return self.returncode

    def kill(self):
        pass


class ParsingTests(unittest.TestCase):
    def test_codex_link_and_code_survive_terminal_colors(self):
        text = clean(CODEX_OUTPUT)
        self.assertEqual(
            CODEX_URL.search(text).group(0), "https://auth.openai.com/codex/device"
        )
        self.assertEqual(CODEX_CODE.search(text).group(1), "TZPF-DBS7F")

    def test_claude_link_is_read_from_the_terminal_ui(self):
        self.assertEqual(
            CLAUDE_URL.search(clean(CLAUDE_OUTPUT)).group(0),
            "https://claude.com/cai/oauth/authorize?code=true&state=abc",
        )

    def test_claude_rejected_code_fails_instead_of_waiting(self):
        with self.assertRaises(LoginFailure):
            LoginRun._claude_token("OAuth error: Request failed  Press Enter to retry.")
        self.assertEqual(
            LoginRun._claude_token("Your token:\r\n sk-ant-oat01-Ab_c-9\r\n").group(0),
            "sk-ant-oat01-Ab_c-9",
        )


class WindowsCommandHelpersTests(unittest.TestCase):
    def test_login_env_sets_userprofile_and_deduplicates_case_on_windows(self):
        home = Path("C:/tmp/hikari-home")
        env = login_env(
            home,
            extra={"COLUMNS": "2000"},
            base={
                "UserProfile": "C:/Users/real",
                "Home": "C:/Users/real",
                "columns": "80",
                "PATH": "C:/Windows/System32",
            },
            is_windows=True,
        )
        self.assertEqual(env["HOME"], str(home))
        self.assertEqual(env["USERPROFILE"], str(home))
        self.assertEqual(env["COLUMNS"], "2000")
        self.assertNotIn("UserProfile", env)
        self.assertNotIn("Home", env)
        self.assertNotIn("columns", env)
        self.assertEqual(env["PATH"], "C:/Windows/System32")

    def test_resolve_windows_command_wraps_cmd_shims_and_preserves_exe(self):
        comspec = r"C:\Windows\System32\cmd.exe"
        app, cmdline = resolve_windows_command(
            ["claude", "setup-token"],
            environ={"ComSpec": comspec},
            which=lambda name: (
                r"C:\Program Files\npm\claude.cmd" if name == "claude" else None
            ),
            is_file=lambda _path: False,
        )
        self.assertEqual(app, comspec)
        self.assertEqual(
            cmdline,
            f'"{comspec}" /d /s /c ""C:\\Program Files\\npm\\claude.cmd" setup-token"',
        )

        exe_app, exe_cmd = resolve_windows_command(
            ["claude", "setup-token"],
            environ={"ComSpec": comspec},
            which=lambda name: r"C:\Tools\claude.exe" if name == "claude" else None,
            is_file=lambda _path: False,
        )
        self.assertEqual(exe_app, r"C:\Tools\claude.exe")
        self.assertEqual(exe_cmd, r"C:\Tools\claude.exe setup-token")

        with self.assertRaises(FileNotFoundError):
            resolve_windows_command(
                ["missing-claude", "setup-token"],
                which=lambda _name: None,
                is_file=lambda _path: False,
            )

    def test_resolve_subprocess_args_wraps_cmd_on_windows_only(self):
        comspec = r"C:\Windows\System32\cmd.exe"
        self.assertEqual(
            resolve_subprocess_args(
                ["codex", "login", "--device-auth"],
                environ={"ComSpec": comspec},
                which=lambda _name: r"C:\npm\codex.cmd",
                is_windows=True,
            ),
            [comspec, "/d", "/c", r"C:\npm\codex.cmd", "login", "--device-auth"],
        )
        self.assertEqual(
            resolve_subprocess_args(
                ["codex", "login", "--device-auth"],
                which=lambda _name: r"C:\npm\codex.cmd",
                is_windows=False,
            ),
            ["codex", "login", "--device-auth"],
        )

    def test_windows_environment_block_is_sorted_and_case_deduplicated(self):
        block = build_windows_environment_block(
            {"zeta": "1", "Alpha": "old", "ALPHA": "new", "Beta": "2"}
        )
        self.assertEqual(block, "ALPHA=new\0Beta=2\0zeta=1\0\0")
        self.assertEqual(build_windows_environment_block({}), "\0\0")


class FinishTests(unittest.IsolatedAsyncioTestCase):
    async def test_pty_process_runs_interactive_session_and_wide_columns(self):
        script = (
            "import os, sys\n"
            "cols = os.get_terminal_size().columns\n"
            "tty = sys.stdout.isatty()\n"
            "long_q = 'x' * 220\n"
            "print(f'TTY={tty} COLS={cols}', flush=True)\n"
            "print(f'https://claude.com/cai/oauth/authorize?code=true&state={long_q}', flush=True)\n"
            "code = sys.stdin.readline().strip()\n"
            "print(f'sk-ant-oat01-{code}', flush=True)\n"
        )
        chunks: list[bytes] = []
        changed = asyncio.Event()
        closed = False

        def on_output(data: bytes) -> None:
            nonlocal closed
            if data:
                chunks.append(data)
            else:
                closed = True
            changed.set()

        with tempfile.TemporaryDirectory(prefix="hikari-pty-test-") as tmp:
            pty = await PtyProcess.spawn(
                [sys.executable, "-u", "-c", script],
                env=login_env(Path(tmp), extra={"COLUMNS": "2000", "LINES": "50"}),
                cwd=Path(tmp),
                on_output=on_output,
                cols=2000,
                rows=50,
            )
            try:
                async with asyncio.timeout(15):
                    while not CLAUDE_URL.search(clean(b"".join(chunks))):
                        if closed:
                            self.fail(
                                f"PTY closed before URL: {clean(b''.join(chunks))!r}"
                            )
                        changed.clear()
                        await changed.wait()
                text_so_far = clean(b"".join(chunks))
                self.assertIn("TTY=True", text_so_far)
                url = CLAUDE_URL.search(text_so_far).group(0)
                self.assertIn("x" * 220, url)

                await pty.write(b"Code_42\r")

                async with asyncio.timeout(15):
                    while not LoginRun._claude_token(clean(b"".join(chunks))):
                        if closed:
                            self.fail(
                                f"PTY closed before token: {clean(b''.join(chunks))!r}"
                            )
                        changed.clear()
                        await changed.wait()
                self.assertEqual(
                    LoginRun._claude_token(clean(b"".join(chunks))).group(0),
                    "sk-ant-oat01-Code_42",
                )
            finally:
                await pty.close()

    async def test_pty_process_delivers_eof_on_early_exit(self):
        chunks: list[bytes] = []
        eof = asyncio.Event()

        def on_output(data: bytes) -> None:
            if data:
                chunks.append(data)
            else:
                eof.set()

        with tempfile.TemporaryDirectory(prefix="hikari-pty-eof-") as tmp:
            pty = await PtyProcess.spawn(
                [
                    sys.executable,
                    "-c",
                    "import sys; print('early failure boom', flush=True); sys.exit(1)",
                ],
                env=login_env(Path(tmp)),
                cwd=Path(tmp),
                on_output=on_output,
            )
            try:
                async with asyncio.timeout(10):
                    await eof.wait()
                self.assertIn("early failure boom", clean(b"".join(chunks)))
            finally:
                await pty.close()

    async def test_claude_login_run_completes_through_pty(self):
        fake_script = (
            "import sys\n"
            "assert sys.argv[1:] == ['setup-token'], sys.argv\n"
            "print('https://claude.com/cai/oauth/authorize?code=true&state=winpty', flush=True)\n"
            "code = sys.stdin.readline().strip()\n"
            "print(f'sk-ant-oat01-{code}', flush=True)\n"
        )
        with tempfile.TemporaryDirectory(prefix="hikari-fake-claude-") as bin_dir:
            script_path = Path(bin_dir) / "fake_claude.py"
            script_path.write_text(fake_script, encoding="utf-8")
            if os.name == "nt":
                shim = Path(bin_dir) / "claude.cmd"
                shim.write_text(
                    f'@echo off\r\n"{sys.executable}" -u "{script_path}" %*\r\n',
                    encoding="utf-8",
                )
            else:
                shim = Path(bin_dir) / "claude"
                shim.write_text(
                    f'#!/bin/sh\nexec "{sys.executable}" -u "{script_path}" "$@"\n',
                    encoding="utf-8",
                )
                shim.chmod(0o755)

            run = LoginRun("claude")
            original_path = os.environ.get("PATH", "")
            with (
                patch.dict(
                    os.environ, {"PATH": f"{bin_dir}{os.pathsep}{original_path}"}
                ),
                patch.object(subscription_login.subscriptions, "store") as store,
            ):
                state = await run.start()
                self.assertEqual(state.status, "waiting")
                self.assertEqual(
                    state.url,
                    "https://claude.com/cai/oauth/authorize?code=true&state=winpty",
                )
                await run.submit_code("win_ok_99")
                await asyncio.wait_for(asyncio.gather(*run.tasks), timeout=15)

            store.assert_called_once_with("claude", "sk-ant-oat01-win_ok_99")
            self.assertEqual(run.state.status, "complete")
            self.assertFalse(run.home.exists())

    async def test_missing_claude_cli_reports_plain_failure(self):
        run = LoginRun("claude")
        with patch.object(
            pty_process.PtyProcess, "spawn", side_effect=FileNotFoundError
        ):
            state = await run.start()
        self.assertEqual(state.status, "failed")
        self.assertNotIn("CLI", state.error)
        self.assertFalse(run.home.exists())

    async def test_claude_token_is_saved_as_the_subscription(self):
        run = LoginRun("claude")
        run.state.status = "verifying"
        run.raw = b"Long-lived token created:\r\n\x1b[2Gsk-ant-oat01-token\r\n"
        with patch.object(subscription_login.subscriptions, "store") as store:
            await run._finish()
        store.assert_called_once_with("claude", "sk-ant-oat01-token")
        self.assertEqual(run.state.status, "complete")
        self.assertFalse(run.home.exists())

    async def test_codex_auth_file_is_saved_when_the_login_exits(self):
        run = LoginRun("codex")
        auth = json.dumps({"tokens": {"access_token": "a"}})
        (run.home / "auth.json").write_text(auth)
        run.process = FakeProcess()
        with patch.object(subscription_login.subscriptions, "store") as store:
            await run._finish()
        store.assert_called_once_with("codex", auth)
        self.assertEqual(run.state.status, "complete")

    async def test_codex_exit_without_sign_in_fails(self):
        run = LoginRun("codex")
        run.process = FakeProcess(returncode=1)
        run.raw = b"Error logging in: device code expired\n"
        with patch.object(subscription_login.subscriptions, "store") as store:
            await run._finish()
        store.assert_not_called()
        self.assertEqual(run.state.status, "failed")
        self.assertIn("device code expired", run.state.error)

    async def test_code_is_only_accepted_by_a_waiting_claude_sign_in(self):
        logins = SubscriptionLogins()
        with self.assertRaises(LoginFailure):
            await logins.submit_code("claude", "abc")
        run = logins.runs["codex"] = LoginRun("codex")
        run.state.status = "waiting"
        with self.assertRaises(LoginFailure):
            await logins.submit_code("codex", "abc")
        await logins.close()
        self.assertEqual(run.state.status, "failed")
        self.assertFalse(run.home.exists())

    async def test_missing_cli_reports_a_plain_failure(self):
        with patch(
            "api.services.subscription_login.asyncio.create_subprocess_exec",
            side_effect=FileNotFoundError,
        ):
            state = await LoginRun("codex").start()
        self.assertEqual(state.status, "failed")
        self.assertNotIn("CLI", state.error)

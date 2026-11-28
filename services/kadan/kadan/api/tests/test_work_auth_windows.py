"""Windows sign-in failure stays inside the UI and does not start a CLI."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import Mock

from kadan.work import auth_flows


def test_windows_claude_sign_in_reports_unavailable_and_cleans_up(monkeypatch):
    run = auth_flows.CliLoginRun("claude", "claude", Mock())
    monkeypatch.setattr(
        auth_flows, "os", SimpleNamespace(name="nt", environ=os.environ)
    )
    spawn = Mock()
    monkeypatch.setattr(auth_flows.asyncio, "create_subprocess_exec", spawn)

    state = asyncio.run(run.start())

    assert state.status == "error"
    assert "not available on Windows" in state.message
    spawn.assert_not_called()
    assert not run.home.exists()

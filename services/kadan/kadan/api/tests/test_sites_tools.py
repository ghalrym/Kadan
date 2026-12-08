"""Unit tests for Kadan runner Sites tools, directory publishing guards, and authoring guidance."""

from __future__ import annotations

import asyncio
import base64
import errno
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from kadan.api.config import ServiceError, Settings
from kadan.api.pydantic_models.agent_runs import AgentRun
from kadan.api.pydantic_models.sites import (
    Site,
    SiteFileEntry,
    SiteStateEntry,
    SiteStateItem,
    SiteStateKeyDeleteResult,
    SiteStateSnapshot,
    SiteVersion,
    SiteVersionDetail,
)
from kadan.runner.agent_runs import AgentRuns
from kadan.runner.pet_expressions import tool_expression
from kadan.runner.routine_runs import EXCLUDED_ROUTINE_TOOL_NAMES, RoutineRuns
from kadan.runner.tools import (
    ALL_TOOLS,
    CONVERSATION_TOOLS,
    SITES_TOOLS,
    SITES_TOOLS_BY_NAME,
    TOOLS_BY_NAME,
)
from kadan.runner.tools import sites as sites_tools
from kadan.runner.tools.sites import (
    collect_site_directory_files,
    prepare_inline_site_files,
    validate_site_relative_path,
)

EXPECTED_SITE_TOOL_NAMES = {
    "list_sites",
    "create_site",
    "update_site",
    "publish_site_directory",
    "get_site",
    "rollback_site",
    "delete_site",
    "read_site_state",
    "write_site_state",
}


def _now() -> datetime:
    return datetime(2026, 12, 7, 18, 0, 0, tzinfo=UTC)


def _make_version(
    site_id: UUID,
    *,
    version_id: UUID | None = None,
    version_number: int = 1,
    summary: str = "Initial release",
    entry_file: str = "index.html",
    file_count: int = 2,
    total_bytes: int = 512,
    source: str = "agent",
    files: list[SiteFileEntry] | None = None,
) -> SiteVersion | SiteVersionDetail:
    vid = version_id or uuid4()
    base = {
        "id": vid,
        "site_id": site_id,
        "version_number": version_number,
        "summary": summary,
        "entry_file": entry_file,
        "file_count": file_count,
        "total_bytes": total_bytes,
        "source": source,
        "created_at": _now(),
    }
    if files is not None:
        return SiteVersionDetail(**base, files=files)
    return SiteVersion(**base)


def _make_site(
    *,
    site_id: UUID | None = None,
    agent_key: str = "lumi",
    slug: str = "grocery-list",
    title: str = "Grocery List",
    description: str = "Synced family groceries",
    version_number: int = 1,
    source: str = "agent",
    state_revision: int = 0,
    with_version: bool = True,
) -> Site:
    sid = site_id or uuid4()
    version = (
        _make_version(sid, version_number=version_number, source=source)
        if with_version
        else None
    )
    return Site(
        id=sid,
        agent_key=agent_key,
        slug=slug,
        title=title,
        description=description,
        current_version_id=version.id if version else None,
        current_version=version,
        state_revision=state_revision,
        created_at=_now(),
        updated_at=_now(),
    )


def _make_conversation(
    sites_client: object | None,
    *,
    agent_key: str = "lumi",
    replayed: bool = False,
    owned_side_effect: Exception | None = None,
):
    owned = AsyncMock()
    if owned_side_effect is not None:
        owned.side_effect = owned_side_effect
    services = SimpleNamespace(sites=sites_client)
    runs = SimpleNamespace(services=services, owned=owned)
    run = SimpleNamespace(agent_key=agent_key, id=uuid4())
    return SimpleNamespace(
        runs=runs,
        run=run,
        action_id=uuid4(),
        replayed=replayed,
    )


def _invoke(tool_name: str, arguments: dict, conversation) -> dict:
    return asyncio.run(
        TOOLS_BY_NAME[tool_name].ainvoke(
            arguments,
            config={"configurable": {"conversation": conversation}},
        )
    )


# ── Registration, exposure, pet expressions, and prompt guidance ─────────────


def test_sites_tools_are_registered_across_chat_and_routines():
    assert set(SITES_TOOLS_BY_NAME) == EXPECTED_SITE_TOOL_NAMES
    assert len(SITES_TOOLS) == len(EXPECTED_SITE_TOOL_NAMES)
    assert EXPECTED_SITE_TOOL_NAMES <= {t.name for t in CONVERSATION_TOOLS}
    assert EXPECTED_SITE_TOOL_NAMES <= {t.name for t in ALL_TOOLS}
    assert EXPECTED_SITE_TOOL_NAMES <= set(TOOLS_BY_NAME)
    assert not (EXPECTED_SITE_TOOL_NAMES & EXCLUDED_ROUTINE_TOOL_NAMES)

    dummy_services = SimpleNamespace(
        client=None,
        settings=Settings(_env_file=None),
    )
    agent_runs = AgentRuns(dummy_services)
    routine_runs = RoutineRuns(dummy_services)
    now = _now()
    chat_run = AgentRun(
        id=uuid4(),
        agent_key="lumi",
        conversation_id=uuid4(),
        transcript=[],
        version=1,
        created_at=now,
        updated_at=now,
    )
    assert EXPECTED_SITE_TOOL_NAMES <= {
        t.name for t in agent_runs.bound_tools(chat_run)
    }
    assert EXPECTED_SITE_TOOL_NAMES <= {t.name for t in routine_runs.bound_tools()}


def test_pet_expressions_map_sites_read_and_write_tools():
    for name in ("list_sites", "get_site", "read_site_state"):
        assert tool_expression(name) == "reading"
    for name in (
        "create_site",
        "update_site",
        "publish_site_directory",
        "rollback_site",
        "delete_site",
        "write_site_state",
    ):
        assert tool_expression(name) == "writing"


def test_agent_md_and_tool_descriptions_include_sites_authoring_guidance():
    agent_md = Path(Settings(_env_file=None).agent_instruction_file).read_text(
        encoding="utf-8"
    )
    assert "## Sites" in agent_md
    assert "/sites/<slug>/" in agent_md
    assert "./style.css" in agent_md
    assert "mobile-first" in agent_md.lower()
    assert "Tailscale" in agent_md
    assert "window.kadanSite" in agent_md
    for method in ("get", "getAll", "set", "patch", "delete", "subscribe"):
        assert method in agent_md
    assert "localStorage" in agent_md
    for tool_name in EXPECTED_SITE_TOOL_NAMES:
        assert tool_name in agent_md
    # Keep AGENT.md compliant with the dash-free style rule.
    assert "\u2013" not in agent_md
    assert "\u2014" not in agent_md

    create_desc = TOOLS_BY_NAME["create_site"].description or ""
    assert "./..." in create_desc
    assert "window.kadanSite" in create_desc
    assert "localStorage" in create_desc
    assert "Tailscale" in create_desc

    update_desc = TOOLS_BY_NAME["update_site"].description or ""
    assert "window.kadanSite" in update_desc
    assert "localStorage" in update_desc


# ── Tool argument schema validation ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        (
            "create_site",
            {"slug": "Bad_Slug", "title": "Bad", "files": {"index.html": "<p>x</p>"}},
        ),
        (
            "create_site",
            {"slug": "-bad", "title": "Bad", "files": {"index.html": "<p>x</p>"}},
        ),
        (
            "create_site",
            {"slug": "ok", "title": "   ", "files": {"index.html": "<p>x</p>"}},
        ),
        ("create_site", {"slug": "ok", "title": "Empty", "files": {}}),
        ("create_site", {"slug": "ok", "title": "No Files"}),
        (
            "create_site",
            {
                "slug": "ok",
                "title": "Scope",
                "files": {"index.html": "x"},
                "agent_key": "other",
            },
        ),
        ("update_site", {"title": "Missing target"}),
        ("update_site", {"slug": "ok"}),
        ("update_site", {"slug": "ok", "files": {}}),
        ("update_site", {"slug": "ok", "title": "   "}),
        ("publish_site_directory", {"directory": "/tmp/dist"}),
        ("publish_site_directory", {"slug": "ok", "directory": "   "}),
        (
            "publish_site_directory",
            {"slug": "ok", "directory": "/tmp/dist", "source": "manual"},
        ),
        ("get_site", {}),
        ("get_site", {"slug": "ok", "version_id": str(uuid4()), "version_number": 1}),
        ("rollback_site", {"slug": "ok"}),
        (
            "rollback_site",
            {"slug": "ok", "version_id": str(uuid4()), "version_number": 1},
        ),
        ("rollback_site", {"slug": "ok", "version_number": 0}),
        ("rollback_site", {"slug": "ok", "version_number": True}),
        ("delete_site", {}),
        ("read_site_state", {}),
        ("read_site_state", {"slug": "ok", "key": ""}),
        ("write_site_state", {"slug": "ok", "action": "set"}),
        (
            "write_site_state",
            {"slug": "ok", "action": "set", "key": "k", "values": {"a": 1}},
        ),
        ("write_site_state", {"slug": "ok", "action": "patch"}),
        (
            "write_site_state",
            {"slug": "ok", "action": "patch", "values": {}, "delete_keys": []},
        ),
        (
            "write_site_state",
            {"slug": "ok", "action": "patch", "key": "a", "values": {"a": 1}},
        ),
        ("write_site_state", {"slug": "ok", "action": "delete"}),
        (
            "write_site_state",
            {"slug": "ok", "action": "delete", "key": "a", "delete_keys": ["b"]},
        ),
        ("write_site_state", {"slug": "ok", "action": "replace"}),
        ("write_site_state", {"slug": "ok", "action": "clear", "key": "a"}),
        ("write_site_state", {"slug": "ok", "action": "patch", "values": {"": 1}}),
        (
            "write_site_state",
            {
                "slug": "ok",
                "action": "patch",
                "values": {"a": 1},
                "expected_revision": -1,
            },
        ),
    ],
)
def test_invalid_site_tool_arguments_are_rejected(tool_name, arguments):
    with pytest.raises(ValidationError):
        TOOLS_BY_NAME[tool_name].args_schema.model_validate(arguments)


# ── list_sites ───────────────────────────────────────────────────────────────


def test_list_sites_returns_formatted_sites_and_paths():
    site_a = _make_site(
        slug="grocery-list", title="Grocery List", version_number=3, state_revision=7
    )
    site_b = _make_site(slug="notes", title="Notes", with_version=False)
    client = SimpleNamespace(list_sites=AsyncMock(return_value=[site_a, site_b]))
    conv = _make_conversation(client, agent_key="nova")

    result = _invoke("list_sites", {"query": "  grocer  "}, conv)

    client.list_sites.assert_awaited_once_with("nova", q="grocer")
    assert result["tool"] == "list_sites"
    assert result["count"] == 2
    first, second = result["sites"]
    assert first["slug"] == "grocery-list"
    assert first["title"] == "Grocery List"
    assert first["active_version"] == 3
    assert first["path"] == "/sites/grocery-list/"
    assert first["state_revision"] == 7
    assert first["updated_at"] == site_a.updated_at.isoformat()
    assert second["active_version"] is None
    assert second["path"] == "/sites/notes/"


# ── create_site & inline validation ──────────────────────────────────────────


def test_create_site_inline_text_and_binary_files():
    created = _make_site(slug="habit-tracker", title="Habit Tracker", version_number=1)
    client = SimpleNamespace(create_site=AsyncMock(return_value=created))
    conv = _make_conversation(client, agent_key="lumi")
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")

    result = _invoke(
        "create_site",
        {
            "slug": "habit-tracker",
            "title": "  Habit Tracker  ",
            "description": "Daily habits",
            "summary": "Initial tracker",
            "files": {
                "index.html": "<!doctype html><link rel='stylesheet' href='./style.css'>",
                "style.css": "body { margin: 0; }",
            },
            "binary_files": {
                "assets/icon.png": png_b64,
            },
        },
        conv,
    )

    conv.runs.owned.assert_awaited_once_with(conv.run)
    client.create_site.assert_awaited_once()
    called_agent, payload = client.create_site.await_args.args
    assert called_agent == "lumi"
    assert payload.slug == "habit-tracker"
    assert payload.title == "Habit Tracker"
    assert payload.source == "agent"
    assert payload.summary == "Initial tracker"
    assert payload.entry_file == "index.html"
    assert [f.path for f in payload.files] == [
        "assets/icon.png",
        "index.html",
        "style.css",
    ]
    assert payload.files[0].content_base64 == png_b64
    assert payload.files[1].content.startswith("<!doctype html>")
    assert result["created"] is True
    assert result["path"] == "/sites/habit-tracker/"
    assert result["file_count"] == 3


@pytest.mark.parametrize(
    ("bad_path", "expected_fragment"),
    [
        ("../escape.html", ".."),
        ("sub/../../escape.html", ".."),
        ("./index.html", "."),
        ("/index.html", "relative"),
        ("assets/app.js/", "relative"),
        ("assets\\app.js", "forward slashes"),
        ("assets//app.js", "empty path segments"),
        ("a\x00b.html", "NUL"),
        ("bad\nname.html", "control"),
        ("CON.html", "windows reserved device name"),
        ("assets/nul", "windows reserved device name"),
        ("com1.txt", "windows reserved device name"),
        ("LPT3.js", "windows reserved device name"),
        ("COM\u00b2.html", "windows reserved device name"),
        ("bad:name.html", "forbidden"),
        ("query?.js", "forbidden"),
        ("index.html.", "space or dot"),
        ("index.html ", "space or dot"),
        ("/".join(["d"] * 33) + "/a.html", "maximum depth"),
        ("a" * 256 + ".html", "255 bytes"),
        ("a" * 513, "512-character"),
    ],
)
def test_validate_site_relative_path_rejects_unsafe_paths(bad_path, expected_fragment):
    with pytest.raises(ValueError) as exc_info:
        validate_site_relative_path(bad_path)
    assert expected_fragment.lower() in str(exc_info.value).lower()


def test_create_site_rejects_invalid_bundle_before_upload():
    client = SimpleNamespace(create_site=AsyncMock())
    conv = _make_conversation(client)

    # Missing entry file
    res_missing = _invoke(
        "create_site",
        {"slug": "demo", "title": "Demo", "files": {"app.js": "console.log(1);"}},
        conv,
    )
    assert "Entry file 'index.html'" in res_missing["error"]

    # Case-insensitive collision
    res_case = _invoke(
        "create_site",
        {
            "slug": "demo",
            "title": "Demo",
            "files": {"index.html": "hi", "App.js": "1", "app.js": "2"},
        },
        conv,
    )
    assert "colliding paths" in res_case["error"]

    # File vs directory prefix collision
    res_dir = _invoke(
        "create_site",
        {
            "slug": "demo",
            "title": "Demo",
            "files": {"index.html": "hi", "assets": "x", "assets/logo.svg": "<svg/>"},
        },
        conv,
    )
    assert "conflicts with a directory" in res_dir["error"]

    # Invalid base64
    res_b64 = _invoke(
        "create_site",
        {
            "slug": "demo",
            "title": "Demo",
            "files": {"index.html": "hi"},
            "binary_files": {"img.png": "not-valid-base64!!!"},
        },
        conv,
    )
    assert "invalid base64" in res_b64["error"]

    # Windows reserved name
    res_win = _invoke(
        "create_site",
        {
            "slug": "demo",
            "title": "Demo",
            "files": {"index.html": "hi", "sub/CON.txt": "bad"},
        },
        conv,
    )
    assert "reserved" in res_win["error"].lower()

    client.create_site.assert_not_awaited()


def test_prepare_inline_site_files_enforces_size_and_count_limits():
    with pytest.raises(ValueError, match="per-file limit"):
        prepare_inline_site_files(
            {"index.html": "x" * 20},
            max_file_bytes=10,
        )
    with pytest.raises(ValueError, match="total size limit"):
        prepare_inline_site_files(
            {"index.html": "123456", "a.js": "123456"},
            max_file_bytes=10,
            max_total_bytes=10,
        )
    with pytest.raises(ValueError, match="maximum of 2 files"):
        prepare_inline_site_files(
            {"index.html": "a", "b.js": "b", "c.css": "c"},
            max_file_count=2,
        )


def test_create_site_replay_guard_avoids_duplicate_creation():
    client = SimpleNamespace(create_site=AsyncMock())
    conv = _make_conversation(client, replayed=True)

    result = _invoke(
        "create_site",
        {"slug": "demo", "title": "Demo", "files": {"index.html": "<p>Hi</p>"}},
        conv,
    )
    assert result["created"] is False
    assert result["replayed"] is True
    assert "list_sites" in result["error"]
    client.create_site.assert_not_awaited()


# ── update_site ──────────────────────────────────────────────────────────────


def test_update_site_metadata_and_inline_version():
    existing = _make_site(slug="grocery-list", title="Groceries", version_number=1)
    renamed = _make_site(
        site_id=existing.id,
        slug="shopping-list",
        title="Weekly Shopping",
        version_number=1,
    )
    refreshed = _make_site(
        site_id=existing.id,
        slug="shopping-list",
        title="Weekly Shopping",
        version_number=2,
    )
    published = _make_version(
        existing.id,
        version_number=2,
        summary="Added categories",
        files=[
            SiteFileEntry(
                path="index.html",
                size_bytes=18,
                sha256="abc",
                media_type="text/html",
            )
        ],
    )
    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(return_value=existing),
        update_site=AsyncMock(return_value=renamed),
        publish_version=AsyncMock(return_value=published),
        get_site=AsyncMock(return_value=refreshed),
    )
    conv = _make_conversation(client)

    result = _invoke(
        "update_site",
        {
            "slug": "grocery-list",
            "new_slug": "shopping-list",
            "title": "Weekly Shopping",
            "summary": "Added categories",
            "files": {"index.html": "<h1>Shopping</h1>"},
        },
        conv,
    )

    assert result["updated"] is True
    assert result["path"] == "/sites/shopping-list/"
    assert result["site"]["active_version"] == 2
    assert result["version"]["version_number"] == 2
    assert result["version"]["summary"] == "Added categories"
    _, version_payload = client.publish_version.await_args.args
    assert version_payload.source == "agent"
    assert version_payload.activate is True


def test_update_site_validates_files_before_updating_metadata():
    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(),
        update_site=AsyncMock(),
        publish_version=AsyncMock(),
    )
    conv = _make_conversation(client)

    result = _invoke(
        "update_site",
        {
            "slug": "grocery-list",
            "title": "New Title",
            "files": {"../bad.html": "nope"},
        },
        conv,
    )
    assert ".." in result["error"]
    client.get_site_by_slug.assert_not_awaited()
    client.update_site.assert_not_awaited()
    client.publish_version.assert_not_awaited()


def test_update_site_replay_guard_blocks_file_publish():
    client = SimpleNamespace(publish_version=AsyncMock())
    conv = _make_conversation(client, replayed=True)

    result = _invoke(
        "update_site",
        {"slug": "demo", "files": {"index.html": "<p>v2</p>"}},
        conv,
    )
    assert result["updated"] is False
    assert result["replayed"] is True
    client.publish_version.assert_not_awaited()


# ── publish_site_directory & cross-platform Linux + Windows guards ───────────


def test_publish_site_directory_updates_existing_site_with_text_and_binary(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        "<!doctype html><script src='./assets/app.js'></script>", encoding="utf-8"
    )
    (dist / "assets" / "app.js").write_text("console.log('hi');", encoding="utf-8")
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    (dist / "assets" / "icon.png").write_bytes(png_bytes)

    existing = _make_site(slug="dashboard", title="Dashboard", version_number=1)
    updated_site = _make_site(
        site_id=existing.id,
        slug="dashboard",
        title="Dashboard",
        version_number=2,
        source="work",
    )
    published = _make_version(
        existing.id,
        version_number=2,
        summary="Built from Work",
        source="work",
        file_count=3,
        files=[],
    )
    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(return_value=existing),
        publish_version=AsyncMock(return_value=published),
        get_site=AsyncMock(return_value=updated_site),
    )
    conv = _make_conversation(client)

    result = _invoke(
        "publish_site_directory",
        {
            "directory": str(dist),
            "slug": "dashboard",
            "summary": "Built from Work",
        },
        conv,
    )

    assert result["published"] is True
    assert result["created"] is False
    assert result["source"] == "work"
    assert result["file_count"] == 3
    assert result["path"] == "/sites/dashboard/"
    _, version_payload = client.publish_version.await_args.args
    assert version_payload.source == "work"
    by_path = {item.path: item for item in version_payload.files}
    assert set(by_path) == {"assets/app.js", "assets/icon.png", "index.html"}
    assert by_path["index.html"].content is not None
    assert by_path["assets/app.js"].content == "console.log('hi');"
    assert by_path["assets/icon.png"].content is None
    assert base64.b64decode(by_path["assets/icon.png"].content_base64) == png_bytes


def test_publish_site_directory_creates_new_site_when_slug_missing_and_title_given(
    tmp_path,
):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<h1>Hello</h1>", encoding="utf-8")

    created = _make_site(
        slug="brand-new", title="Brand New", version_number=1, source="agent"
    )
    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(
            side_effect=ServiceError("Not found", 404, "not_found")
        ),
        create_site=AsyncMock(return_value=created),
    )
    conv = _make_conversation(client)

    result = _invoke(
        "publish_site_directory",
        {
            "directory": str(dist),
            "slug": "brand-new",
            "title": "Brand New",
            "summary": "First build",
            "source": "agent",
        },
        conv,
    )

    assert result["published"] is True
    assert result["created"] is True
    assert result["source"] == "agent"
    assert result["path"] == "/sites/brand-new/"
    _, payload = client.create_site.await_args.args
    assert payload.source == "agent"
    assert payload.title == "Brand New"


def test_publish_site_directory_requires_title_for_nonexistent_slug(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<h1>Hello</h1>", encoding="utf-8")

    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(
            side_effect=ServiceError("Not found", 404, "not_found")
        ),
        create_site=AsyncMock(),
    )
    conv = _make_conversation(client)

    result = _invoke(
        "publish_site_directory",
        {"directory": str(dist), "slug": "brand-new"},
        conv,
    )
    assert "Provide a 'title'" in result["error"]
    client.create_site.assert_not_awaited()


def _try_symlink(
    link: Path, target: Path, *, target_is_directory: bool = False
) -> bool:
    """Create a real symlink where supported; return False only on unprivileged Windows hosts."""
    if os.name != "nt" or os.environ.get("KADAN_REQUIRE_SYMLINKS") == "1":
        link.symlink_to(target, target_is_directory=target_is_directory)
        return True
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
        return True
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            return False
        raise


def _mock_symlink_entry(
    monkeypatch,
    target_path: Path,
    *,
    is_dir: bool = False,
) -> None:
    """Simulate symlink metadata at the lstat/scandir boundary when Windows cannot create symlinks."""
    real_lstat = os.lstat
    real_scandir = os.scandir

    def fake_lstat(path, *args, **kwargs):
        res = real_lstat(path, *args, **kwargs)
        if Path(path) == target_path:
            return SimpleNamespace(
                st_mode=(stat.S_IFLNK | 0o777),
                st_size=res.st_size,
            )
        return res

    class _ProxyEntry:
        def __init__(self, inner):
            self._inner = inner
            self.name = inner.name
            self.path = inner.path

        def is_symlink(self) -> bool:
            return Path(self.path) == target_path or self._inner.is_symlink()

    class _ProxyScandir:
        def __init__(self, ctx):
            self._ctx = ctx

        def __enter__(self):
            return (_ProxyEntry(e) for e in self._ctx.__enter__())

        def __exit__(self, *args):
            return self._ctx.__exit__(*args)

    monkeypatch.setattr(sites_tools.os, "lstat", fake_lstat)
    if not is_dir or target_path.parent.exists():
        monkeypatch.setattr(
            sites_tools.os,
            "scandir",
            lambda p: (
                _ProxyScandir(real_scandir(p))
                if Path(p) == target_path.parent
                else real_scandir(p)
            ),
        )


def test_publish_site_directory_rejects_symlinks_traversal_and_special_files(
    tmp_path, monkeypatch
):
    # 1. Parent traversal in directory argument (POSIX and Windows separators)
    for bad_dir in (f"{tmp_path}/dist/../other", r"C:\work\..\secret"):
        with pytest.raises(ValueError, match=r"\.\."):
            collect_site_directory_files(bad_dir)

    # 2. Missing directory and non-directory file
    with pytest.raises(ValueError, match="does not exist"):
        collect_site_directory_files(str(tmp_path / "nope"))
    plain_file = tmp_path / "index.html"
    plain_file.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        collect_site_directory_files(str(plain_file))

    # 3. Root directory is a symlink
    real_dist = tmp_path / "real-dist"
    real_dist.mkdir()
    (real_dist / "index.html").write_text("hi", encoding="utf-8")
    link_dist = tmp_path / "link-dist"
    if _try_symlink(link_dist, real_dist, target_is_directory=True):
        with pytest.raises(ValueError, match="[Ss]ymlink"):
            collect_site_directory_files(str(link_dist))
    else:
        link_dist.mkdir()
        (link_dist / "index.html").write_text("hi", encoding="utf-8")
        _mock_symlink_entry(monkeypatch, link_dist, is_dir=True)
        with pytest.raises(ValueError, match="[Ss]ymlink"):
            collect_site_directory_files(str(link_dist))
        monkeypatch.undo()

    # 4. File symlink inside directory
    dist_file_link = tmp_path / "dist-file-link"
    dist_file_link.mkdir()
    (dist_file_link / "index.html").write_text("hi", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    leak_link = dist_file_link / "leak.txt"
    if _try_symlink(leak_link, secret):
        with pytest.raises(ValueError, match="[Ss]ymlink"):
            collect_site_directory_files(str(dist_file_link))
    else:
        leak_link.write_text("placeholder", encoding="utf-8")
        _mock_symlink_entry(monkeypatch, leak_link)
        with pytest.raises(ValueError, match="[Ss]ymlink"):
            collect_site_directory_files(str(dist_file_link))
        monkeypatch.undo()

    # 5. Directory symlink inside directory
    dist_dir_link = tmp_path / "dist-dir-link"
    dist_dir_link.mkdir()
    (dist_dir_link / "index.html").write_text("hi", encoding="utf-8")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "a.txt").write_text("nope", encoding="utf-8")
    assets_link = dist_dir_link / "assets"
    if _try_symlink(assets_link, outside_dir, target_is_directory=True):
        with pytest.raises(ValueError, match="[Ss]ymlink"):
            collect_site_directory_files(str(dist_dir_link))
    else:
        assets_link.mkdir()
        _mock_symlink_entry(monkeypatch, assets_link, is_dir=True)
        with pytest.raises(ValueError, match="[Ss]ymlink"):
            collect_site_directory_files(str(dist_dir_link))
        monkeypatch.undo()

    # 6. Non-regular file (FIFO on POSIX)
    if hasattr(os, "mkfifo"):
        dist_fifo = tmp_path / "dist-fifo"
        dist_fifo.mkdir()
        (dist_fifo / "index.html").write_text("hi", encoding="utf-8")
        os.mkfifo(dist_fifo / "pipe")
        with pytest.raises(ValueError, match="non-regular"):
            collect_site_directory_files(str(dist_fifo))


def test_publish_site_directory_rejects_windows_reparse_points_and_eloop(
    tmp_path, monkeypatch
):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<h1>ok</h1>", encoding="utf-8")
    sub = dist / "junction"
    sub.mkdir()

    # Simulate a Windows NTFS junction (FILE_ATTRIBUTE_REPARSE_POINT) on child dir
    real_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        res = real_lstat(path, *args, **kwargs)
        if Path(path) == sub:
            return SimpleNamespace(
                st_mode=res.st_mode,
                st_size=res.st_size,
                st_file_attributes=sites_tools._WINDOWS_REPARSE_POINT_ATTR,
            )
        return res

    monkeypatch.setattr(sites_tools.os, "lstat", fake_lstat)
    with pytest.raises(ValueError, match="junction"):
        collect_site_directory_files(str(dist))

    # Simulate O_NOFOLLOW ELOOP race when opening a file
    monkeypatch.undo()
    sub.rmdir()

    def fake_open(path, flags, *args, **kwargs):
        raise OSError(errno.ELOOP, "Too many levels of symbolic links")

    monkeypatch.setattr(sites_tools.os, "open", fake_open)
    with pytest.raises(ValueError, match="[Ss]ymlink"):
        collect_site_directory_files(str(dist))


def test_publish_site_directory_rejects_windows_names_collisions_and_limits(
    tmp_path, monkeypatch
):
    if os.name != "nt":
        # Windows reserved name in file (created on POSIX FS)
        dist_reserved = tmp_path / "dist-reserved"
        dist_reserved.mkdir()
        (dist_reserved / "index.html").write_text("hi", encoding="utf-8")
        (dist_reserved / "CON.txt").write_text("bad", encoding="utf-8")
        with pytest.raises(ValueError, match="Windows reserved device name"):
            collect_site_directory_files(str(dist_reserved))

        # Windows reserved name in subdirectory (created on POSIX FS)
        dist_reserved_dir = tmp_path / "dist-reserved-dir"
        (dist_reserved_dir / "AUX").mkdir(parents=True)
        (dist_reserved_dir / "index.html").write_text("hi", encoding="utf-8")
        with pytest.raises(ValueError, match="Windows reserved device name"):
            collect_site_directory_files(str(dist_reserved_dir))

        # Trailing dot/space (created on POSIX FS)
        dist_dot = tmp_path / "dist-dot"
        dist_dot.mkdir()
        (dist_dot / "index.html").write_text("hi", encoding="utf-8")
        (dist_dot / "bad.").write_text("bad", encoding="utf-8")
        with pytest.raises(ValueError, match="space or dot"):
            collect_site_directory_files(str(dist_dot))

    # Cross-platform synthetic scandir check (also exercises Windows hosts)
    dist_synth = tmp_path / "dist-synth"
    dist_synth.mkdir()
    (dist_synth / "index.html").write_text("hi", encoding="utf-8")
    real_scandir = os.scandir
    real_lstat = os.lstat

    class _FakeDirEntry:
        def __init__(self, name: str, path: str):
            self.name = name
            self.path = path

        def is_symlink(self) -> bool:
            return False

    class _FakeScandirCtx:
        def __init__(self, entries):
            self._entries = entries

        def __enter__(self):
            return iter(self._entries)

        def __exit__(self, *args):
            return False

    fake_con = str(dist_synth / "CON.html")
    monkeypatch.setattr(
        sites_tools.os,
        "scandir",
        lambda p: (
            _FakeScandirCtx([_FakeDirEntry("CON.html", fake_con)])
            if Path(p) == dist_synth
            else real_scandir(p)
        ),
    )
    monkeypatch.setattr(
        sites_tools.os,
        "lstat",
        lambda p, *a, **kw: (
            SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=4)
            if str(p) == fake_con
            else real_lstat(p, *a, **kw)
        ),
    )
    with pytest.raises(ValueError, match="Windows reserved device name"):
        collect_site_directory_files(str(dist_synth))
    monkeypatch.undo()

    # Case-insensitive collision on case-sensitive POSIX FS
    dist_case = tmp_path / "dist-case"
    dist_case.mkdir()
    (dist_case / "index.html").write_text("hi", encoding="utf-8")
    (dist_case / "App.js").write_text("1", encoding="utf-8")
    (dist_case / "app.js").write_text("2", encoding="utf-8")
    if len(list(dist_case.iterdir())) == 3:
        with pytest.raises(ValueError, match="case-colliding"):
            collect_site_directory_files(str(dist_case))

    # Empty directory & missing entry file
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="contains no files"):
        collect_site_directory_files(str(empty))

    no_entry = tmp_path / "no-entry"
    no_entry.mkdir()
    (no_entry / "app.js").write_text("1", encoding="utf-8")
    with pytest.raises(ValueError, match="Entry file 'index.html'"):
        collect_site_directory_files(str(no_entry))

    # Size & file-count caps
    capped = tmp_path / "capped"
    capped.mkdir()
    (capped / "index.html").write_text("0123456789ab", encoding="utf-8")
    with pytest.raises(ValueError, match="per-file limit"):
        collect_site_directory_files(str(capped), max_file_bytes=8)

    (capped / "index.html").write_text("123456", encoding="utf-8")
    (capped / "a.js").write_text("123456", encoding="utf-8")
    with pytest.raises(ValueError, match="total size limit"):
        collect_site_directory_files(str(capped), max_file_bytes=10, max_total_bytes=10)

    (capped / "b.css").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="maximum of 2 files"):
        collect_site_directory_files(str(capped), max_file_count=2)


def test_publish_site_directory_tool_returns_validation_error_without_uploading(
    tmp_path, monkeypatch
):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("hi", encoding="utf-8")
    link_file = dist / "link.txt"
    if not _try_symlink(link_file, dist / "index.html"):
        link_file.write_text("placeholder", encoding="utf-8")
        _mock_symlink_entry(monkeypatch, link_file)

    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(),
        create_site=AsyncMock(),
        publish_version=AsyncMock(),
    )
    conv = _make_conversation(client)

    result = _invoke(
        "publish_site_directory",
        {"directory": str(dist), "slug": "demo", "title": "Demo"},
        conv,
    )
    assert "error" in result
    assert "symlink" in result["error"].lower()
    client.get_site_by_slug.assert_not_awaited()
    client.create_site.assert_not_awaited()
    client.publish_version.assert_not_awaited()


# ── get_site, rollback_site, delete_site ─────────────────────────────────────


def test_get_site_inspects_metadata_files_versions_and_reads_file():
    site = _make_site(slug="recipes", title="Recipes", version_number=2)
    v1 = _make_version(site.id, version_number=1, summary="v1")
    v2 = _make_version(
        site.id, version_id=site.current_version_id, version_number=2, summary="v2"
    )
    entries = [
        SiteFileEntry(
            path="index.html",
            size_bytes=500,
            sha256="aaa",
            media_type="text/html",
        ),
        SiteFileEntry(
            path="logo.png",
            size_bytes=120,
            sha256="bbb",
            media_type="image/png",
        ),
    ]
    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(return_value=site),
        list_versions=AsyncMock(return_value=[v2, v1]),
        list_version_files=AsyncMock(return_value=entries),
        list_current_files=AsyncMock(return_value=entries),
        read_file=AsyncMock(return_value=(b"x" * 600, "text/html")),
    )
    conv = _make_conversation(client)

    result = _invoke(
        "get_site",
        {
            "slug": "recipes",
            "version_number": 1,
            "read_file": "index.html",
            "max_file_chars": 300,
        },
        conv,
    )

    assert result["site"]["slug"] == "recipes"
    assert result["path"] == "/sites/recipes/"
    assert len(result["versions"]) == 2
    assert [f["path"] for f in result["files"]] == ["index.html", "logo.png"]
    assert result["file"]["is_binary"] is False
    assert result["file"]["truncated"] is True
    assert len(result["file"]["content"]) == 300
    client.list_version_files.assert_awaited_once_with(site.id, v1.id, agent_key="lumi")
    client.read_file.assert_awaited_once_with(
        site.id, "index.html", version_id=v1.id, agent_key="lumi"
    )

    # Binary file read
    client.read_file = AsyncMock(return_value=(b"\x89PNG\x00\x01", "image/png"))
    bin_res = _invoke("get_site", {"slug": "recipes", "read_file": "logo.png"}, conv)
    assert bin_res["file"]["is_binary"] is True
    assert bin_res["file"]["content"] is None

    # Invalid read_file path rejected before API call
    client.get_site_by_slug.reset_mock()
    bad_res = _invoke(
        "get_site", {"slug": "recipes", "read_file": "../etc/passwd"}, conv
    )
    assert ".." in bad_res["error"]
    client.get_site_by_slug.assert_not_awaited()


def test_rollback_site_and_delete_site():
    site = _make_site(slug="planner", title="Planner", version_number=3)
    reverted = _make_site(
        site_id=site.id, slug="planner", title="Planner", version_number=1
    )
    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(return_value=site),
        rollback_site=AsyncMock(return_value=reverted),
        delete_site=AsyncMock(return_value=None),
    )
    conv = _make_conversation(client)

    rb = _invoke("rollback_site", {"slug": "planner", "version_number": 1}, conv)
    assert rb["rolled_back"] is True
    assert rb["site"]["active_version"] == 1
    assert rb["path"] == "/sites/planner/"

    deleted = _invoke("delete_site", {"slug": "planner"}, conv)
    assert deleted["deleted"] is True
    assert deleted["slug"] == "planner"
    client.delete_site.assert_awaited_once_with(site.id, agent_key="lumi")

    # Replay 404 on delete is idempotent
    client_404 = SimpleNamespace(
        get_site_by_slug=AsyncMock(
            side_effect=ServiceError("Site not found", 404, "not_found")
        ),
        delete_site=AsyncMock(),
    )
    replayed_conv = _make_conversation(client_404, replayed=True)
    replay_del = _invoke("delete_site", {"slug": "planner"}, replayed_conv)
    assert replay_del["deleted"] is True


# ── read_site_state & write_site_state ───────────────────────────────────────


def test_read_site_state_full_key_and_missing_key():
    site = _make_site(slug="grocery-list", state_revision=4)
    snapshot = SiteStateSnapshot(
        site_id=site.id,
        revision=4,
        updated_at=_now(),
        values={"items": [{"name": "Milk", "done": True}]},
        entries=[
            SiteStateItem(
                key="items",
                value=[{"name": "Milk", "done": True}],
                size_bytes=32,
                updated_at=_now(),
            )
        ],
        key_count=1,
        total_bytes=32,
    )
    entry = SiteStateEntry(
        site_id=site.id,
        revision=4,
        key="items",
        value=[{"name": "Milk", "done": True}],
        size_bytes=32,
        updated_at=_now(),
    )
    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(return_value=site),
        get_state=AsyncMock(return_value=snapshot),
        get_state_key=AsyncMock(return_value=entry),
    )
    conv = _make_conversation(client)

    all_res = _invoke("read_site_state", {"slug": "grocery-list"}, conv)
    assert all_res["revision"] == 4
    assert all_res["values"] == {"items": [{"name": "Milk", "done": True}]}

    key_res = _invoke("read_site_state", {"slug": "grocery-list", "key": "items"}, conv)
    assert key_res["found"] is True
    assert key_res["value"] == [{"name": "Milk", "done": True}]

    client.get_state_key = AsyncMock(
        side_effect=ServiceError("Key not found", 404, "not_found")
    )
    missing_res = _invoke(
        "read_site_state", {"slug": "grocery-list", "key": "unknown"}, conv
    )
    assert missing_res["found"] is False
    assert missing_res["value"] is None
    assert missing_res["revision"] == 4


def test_write_site_state_supports_set_patch_delete_replace_and_clear():
    site = _make_site(slug="grocery-list", state_revision=4)
    snap_after = SiteStateSnapshot(
        site_id=site.id,
        revision=5,
        updated_at=_now(),
        values={"items": ["Milk", "Eggs"]},
        entries=[],
        key_count=1,
        total_bytes=24,
    )
    key_entry = SiteStateEntry(
        site_id=site.id,
        revision=5,
        key="note",
        value=None,
        size_bytes=4,
        updated_at=_now(),
    )
    del_entry = SiteStateKeyDeleteResult(
        site_id=site.id,
        key="old",
        deleted=True,
        revision=6,
        updated_at=_now(),
    )
    client = SimpleNamespace(
        get_site_by_slug=AsyncMock(return_value=site),
        put_state_key=AsyncMock(return_value=key_entry),
        patch_state=AsyncMock(return_value=snap_after),
        delete_state_key=AsyncMock(return_value=del_entry),
        put_state=AsyncMock(return_value=snap_after),
        clear_state=AsyncMock(
            return_value=SiteStateSnapshot(
                site_id=site.id, revision=7, updated_at=_now()
            )
        ),
    )
    conv = _make_conversation(client)

    # set (including JSON null value)
    set_res = _invoke(
        "write_site_state",
        {
            "slug": "grocery-list",
            "action": "set",
            "key": "note",
            "value": None,
            "expected_revision": 4,
        },
        conv,
    )
    assert set_res["action"] == "set"
    assert set_res["key"] == "note"
    assert set_res["value"] is None
    assert set_res["revision"] == 5

    # patch (values + delete_keys)
    patch_res = _invoke(
        "write_site_state",
        {
            "slug": "grocery-list",
            "action": "patch",
            "values": {"items": ["Milk", "Eggs"]},
            "delete_keys": ["temp"],
        },
        conv,
    )
    assert patch_res["action"] == "patch"
    assert patch_res["values"] == {"items": ["Milk", "Eggs"]}

    # delete single key
    del_one = _invoke(
        "write_site_state",
        {"slug": "grocery-list", "action": "delete", "key": "old"},
        conv,
    )
    assert del_one["action"] == "delete"
    assert del_one["deleted"] is True

    # delete multiple keys
    del_many = _invoke(
        "write_site_state",
        {"slug": "grocery-list", "action": "delete", "delete_keys": ["a", "b"]},
        conv,
    )
    assert del_many["action"] == "delete"
    assert del_many["deleted_keys"] == ["a", "b"]

    # replace
    rep_res = _invoke(
        "write_site_state",
        {"slug": "grocery-list", "action": "replace", "values": {"items": []}},
        conv,
    )
    assert rep_res["action"] == "replace"

    # clear
    clr_res = _invoke(
        "write_site_state",
        {"slug": "grocery-list", "action": "clear"},
        conv,
    )
    assert clr_res["action"] == "clear"
    assert clr_res["revision"] == 7


# ── Error formatting & lease_lost fencing ────────────────────────────────────


def test_sites_tools_format_service_errors_handle_unavailable_and_reraise_lease_lost():
    # Unavailable client
    conv_none = _make_conversation(None)
    assert _invoke("list_sites", {}, conv_none)["error"] == "Sites are unavailable."
    assert (
        _invoke("read_site_state", {"slug": "demo"}, conv_none)["error"]
        == "Sites are unavailable."
    )

    # ServiceError is formatted cleanly
    err_client = SimpleNamespace(
        list_sites=AsyncMock(side_effect=ServiceError("Tsuchi offline", 503, "down")),
        get_site_by_slug=AsyncMock(
            side_effect=ServiceError("Revision conflict", 409, "conflict")
        ),
    )
    conv_err = _make_conversation(err_client)
    assert _invoke("list_sites", {}, conv_err) == {
        "tool": "list_sites",
        "error": "Tsuchi offline",
    }
    assert _invoke(
        "write_site_state",
        {"slug": "demo", "action": "set", "key": "k", "value": 1},
        conv_err,
    ) == {
        "tool": "write_site_state",
        "error": "Revision conflict",
    }

    # lease_lost must always propagate to abort the fenced run
    lease_err = ServiceError("Lease lost", 409, "lease_lost")
    conv_lease = _make_conversation(
        SimpleNamespace(list_sites=AsyncMock(side_effect=lease_err)),
        owned_side_effect=lease_err,
    )
    with pytest.raises(ServiceError) as exc_info:
        _invoke("list_sites", {}, conv_lease)
    assert exc_info.value.code == "lease_lost"

    with pytest.raises(ServiceError) as exc_info2:
        _invoke(
            "write_site_state",
            {"slug": "demo", "action": "set", "key": "k", "value": 1},
            conv_lease,
        )
    assert exc_info2.value.code == "lease_lost"

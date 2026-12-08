"""Unit tests for Sites storage, version history, static bundles, site_state, and backup/restore."""

from __future__ import annotations

import base64
import json
import os
import shutil
import sqlite3
import stat
import zipfile
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from tsuchi.config import Settings, StorageError
from tsuchi.main import create_app
from tsuchi.models import (
    SITE_STATE_MAX_KEYS,
    SITE_STATE_MAX_TOTAL_BYTES,
    SITE_STATE_MAX_VALUE_BYTES,
    AgentInput,
    ExportManifest,
    SiteCreate,
    SiteFileInput,
    SiteRollback,
    SiteStateKeyPut,
    SiteStatePatch,
    SiteStatePut,
    SiteVersionCreate,
)
from tsuchi.repository import Repository
from tsuchi.services import FileStorage
from tsuchi.site_storage import (
    SiteBundleStorage,
    prepare_site_bundle,
    validate_site_file_path,
)


@pytest.fixture
def client(tmp_path: Path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as test_client:
        yield test_client, tmp_path


def _create_agent(test_client: TestClient, key: str = "alpha", name: str = "Alpha"):
    res = test_client.post("/api/agents", json={"key": key, "name": name})
    assert res.status_code == 201
    return res.json()


# ── Cross-Platform Path Safety (Linux + Windows) ─────────────────────────────


@pytest.mark.parametrize(
    "valid_path",
    [
        "index.html",
        "assets/app.js",
        "assets/styles/main.min.css",
        "nested/deep/page/index.html",
        "data/items-2026_v1.json",
        ".well-known/manifest.json",
        "icons/console.svg",
        "com10/file.txt",
        "lpt10.html",
        "my-con-file.txt",
    ],
)
def test_validate_site_file_path_accepts_safe_posix_relative_paths(valid_path: str):
    assert validate_site_file_path(valid_path) == valid_path


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "/",
        "/index.html",
        "index.html/",
        "assets//app.js",
        ".",
        "..",
        "../secret.txt",
        "assets/../../secret.txt",
        "./index.html",
        "assets/./app.js",
        "assets\\app.js",
        "\\index.html",
        "C:\\Windows\\win.ini",
        "C:/Windows/win.ini",
        "C:relative.txt",
        "\\\\server\\share\\file.txt",
        "//server/share/file.txt",
        "index.html\x00.png",
        "assets/app\n.js",
        "assets/app\r.js",
        "assets/app\t.js",
        "assets/app\x7f.js",
        "file:stream.txt",
        "bad<name>.html",
        "bad>name.html",
        'bad"name.html',
        "bad|name.html",
        "bad?name.html",
        "bad*name.html",
        "dir /index.html",
        "CON .html",
        "assets/trailing-space ",
        "trailing-dot.",
        "assets/dir./index.html",
        # Windows reserved device names (with and without extensions, any case, nested)
        "CON",
        "con",
        "CON.html",
        "assets/prn.txt",
        "AUX.js",
        "NUL",
        "nul.css",
        "COM1",
        "com9.html",
        "COM0.txt",
        "LPT1",
        "lpt9.svg",
        "LPT0.json",
        "CONIN$",
        "CONOUT$.txt",
        "assets/COM\u00b2.html",
        "assets/LPT\u00b3.js",
        # Overlong path and depth
        "a" * 513,
        "/".join(["d"] * 33),
        "a" * 256,
    ],
)
def test_validate_site_file_path_rejects_unsafe_linux_and_windows_paths(bad_path: str):
    with pytest.raises(StorageError) as exc_info:
        validate_site_file_path(bad_path)
    assert exc_info.value.status_code == 422


def test_bundle_validation_rejects_case_insensitive_and_dir_file_collisions():
    with pytest.raises(StorageError, match="colliding") as exc_info:
        prepare_site_bundle(
            [
                SiteFileInput(path="index.html", content="<h1>One</h1>"),
                SiteFileInput(path="Index.HTML", content="<h1>Two</h1>"),
            ]
        )
    assert exc_info.value.status_code == 422

    with pytest.raises(StorageError, match="conflicts with a directory") as exc_info:
        prepare_site_bundle(
            [
                SiteFileInput(path="index.html", content="<h1>Home</h1>"),
                SiteFileInput(path="assets", content="not a dir"),
                SiteFileInput(path="assets/app.js", content="console.log(1)"),
            ]
        )
    assert exc_info.value.status_code == 422

    # Case-insensitive file vs directory collision (Windows parity)
    with pytest.raises(StorageError, match="conflicts with a directory"):
        prepare_site_bundle(
            [
                SiteFileInput(path="index.html", content="<h1>Home</h1>"),
                SiteFileInput(path="Assets", content="not a dir"),
                SiteFileInput(path="assets/app.js", content="console.log(1)"),
            ]
        )


def test_bundle_validation_enforces_entry_file_and_size_and_count_caps():
    with pytest.raises(StorageError, match="Entry file") as exc_info:
        prepare_site_bundle([SiteFileInput(path="other.html", content="<p>hi</p>")])
    assert exc_info.value.status_code == 422

    with pytest.raises(StorageError, match="per-file limit") as exc_info:
        prepare_site_bundle(
            [SiteFileInput(path="index.html", content="x" * 11)],
            max_file_bytes=10,
        )
    assert exc_info.value.status_code == 413

    with pytest.raises(StorageError, match="total size limit") as exc_info:
        prepare_site_bundle(
            [
                SiteFileInput(path="index.html", content="a" * 8),
                SiteFileInput(path="app.js", content="b" * 8),
            ],
            max_file_bytes=10,
            max_total_bytes=12,
        )
    assert exc_info.value.status_code == 413

    with pytest.raises(StorageError, match="maximum of 2 files") as exc_info:
        prepare_site_bundle(
            [
                SiteFileInput(path="index.html", content="a"),
                SiteFileInput(path="a.js", content="b"),
                SiteFileInput(path="b.css", content="c"),
            ],
            max_file_count=2,
        )
    assert exc_info.value.status_code == 413


def test_bundle_storage_rejects_symlinks_on_read_and_write(tmp_path: Path):
    storage = SiteBundleStorage(tmp_path)
    storage.initialize()
    site_id = uuid4()
    version_id = uuid4()
    _, prepared, _ = storage.prepare_bundle(
        [
            SiteFileInput(path="index.html", content="<h1>OK</h1>"),
            SiteFileInput(path="assets/app.js", content="console.log('ok')"),
        ]
    )
    vdir = storage.write_version_bundle(site_id, version_id, prepared)
    assert (
        storage.read_version_file(site_id, version_id, "index.html")[0]
        == b"<h1>OK</h1>"
    )

    # Inject a symlink outside the bundle and verify reading it is strictly blocked.
    secret_file = tmp_path / "outside-secret.txt"
    secret_file.write_text("top-secret", encoding="utf-8")
    link_path = vdir / "leak.txt"
    try:
        os.symlink(secret_file, link_path)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable in this environment")

    with pytest.raises(StorageError, match="Symlinks") as exc_info:
        storage.read_version_file(site_id, version_id, "leak.txt")
    assert exc_info.value.status_code == 400

    # Directory symlink inside bundle is also rejected.
    secret_dir = tmp_path / "secret-dir"
    secret_dir.mkdir()
    (secret_dir / "data.json").write_text("{}", encoding="utf-8")
    os.symlink(secret_dir, vdir / "linked-dir")
    with pytest.raises(StorageError, match="Symlinks") as exc_info:
        storage.read_version_file(site_id, version_id, "linked-dir/data.json")
    assert exc_info.value.status_code == 400


# ── Site CRUD, Versions, Rollback, Retention, and Deletion ───────────────────


def test_site_crud_versions_binary_files_and_routes(client):
    test_client, data_dir = client
    _create_agent(test_client, "alpha", "Alpha")
    _create_agent(test_client, "beta", "Beta")

    png_stub = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    created = test_client.post(
        "/api/agents/alpha/sites",
        json={
            "slug": "grocery-list",
            "title": "Grocery List",
            "description": "Shared weekly groceries",
            "summary": "Initial release",
            "source": "agent",
            "files": [
                {"path": "index.html", "content": "<!doctype html><h1>Groceries</h1>"},
                {"path": "assets/app.js", "content": "export const ok = true;"},
                {
                    "path": "assets/icon.png",
                    "content_base64": base64.b64encode(png_stub).decode("ascii"),
                },
            ],
        },
    )
    assert created.status_code == 201
    site = created.json()
    site_id = site["id"]
    v1_id = site["current_version_id"]
    assert site["agent_key"] == "alpha"
    assert site["slug"] == "grocery-list"
    assert site["title"] == "Grocery List"
    assert site["state_revision"] == 0
    assert site["current_version"]["version_number"] == 1
    assert site["current_version"]["entry_file"] == "index.html"
    assert site["current_version"]["file_count"] == 3
    assert site["current_version"]["source"] == "agent"

    # Duplicate slug in same agent is rejected (409), but allowed in a different agent.
    dup = test_client.post(
        "/api/agents/alpha/sites",
        json={"slug": "grocery-list", "title": "Duplicate"},
    )
    assert dup.status_code == 409

    beta_same_slug = test_client.post(
        "/api/agents/beta/sites",
        json={"slug": "grocery-list", "title": "Beta Groceries"},
    )
    assert beta_same_slug.status_code == 201

    # Unscoped global lookup by ambiguous slug returns 409; scoped lookup succeeds.
    assert test_client.get("/api/sites/by-slug/grocery-list").status_code == 409
    assert (
        test_client.get("/api/sites/by-slug/grocery-list?agent_key=alpha").json()["id"]
        == site_id
    )
    assert (
        test_client.get("/api/agents/alpha/sites/by-slug/grocery-list").json()["id"]
        == site_id
    )

    # Read current files and binary asset through both agent-scoped and direct routes.
    html_res = test_client.get(f"/api/agents/alpha/sites/{site_id}/files/index.html")
    assert html_res.status_code == 200
    assert html_res.text == "<!doctype html><h1>Groceries</h1>"
    assert "text/html" in html_res.headers["content-type"]
    assert html_res.headers["x-content-type-options"] == "nosniff"
    assert html_res.headers["cache-control"] == "private, no-store"

    js_res = test_client.get(f"/api/sites/{site_id}/files/assets/app.js")
    assert js_res.status_code == 200
    assert "javascript" in js_res.headers["content-type"]

    bin_res = test_client.get(
        f"/api/agents/alpha/sites/{site_id}/versions/{v1_id}/files/assets/icon.png"
    )
    assert bin_res.status_code == 200
    assert bin_res.content == png_stub
    assert bin_res.headers["content-type"] == "image/png"

    # Percent-encoded path traversal and Windows reserved names are rejected via HTTP.
    assert (
        test_client.get(f"/api/sites/{site_id}/files/%2e%2e/tsuchi.sqlite3").status_code
        == 422
    )
    assert (
        test_client.get(f"/api/sites/{site_id}/files/assets%5capp.js").status_code
        == 422
    )
    assert test_client.get(f"/api/sites/{site_id}/files/CON.html").status_code == 422

    # Update site metadata (rename slug & title).
    updated = test_client.patch(
        f"/api/agents/alpha/sites/{site_id}",
        json={"slug": "weekly-groceries", "title": "Weekly Groceries"},
    )
    assert updated.status_code == 200
    assert updated.json()["slug"] == "weekly-groceries"
    assert updated.json()["title"] == "Weekly Groceries"
    # Now unique slug resolves unambiguously without agent_key.
    assert (
        test_client.get("/api/sites/by-slug/weekly-groceries").json()["id"] == site_id
    )

    # Search filter works.
    listed = test_client.get("/api/agents/alpha/sites?q=weekly")
    assert listed.status_code == 200
    assert [s["id"] for s in listed.json()] == [site_id]
    assert test_client.get("/api/agents/alpha/sites?q=nonexistent").json() == []

    # Delete site cleans both DB rows and disk directory completely.
    site_disk_dir = data_dir / "sites" / site_id
    assert site_disk_dir.is_dir()
    deleted = test_client.delete(f"/api/agents/alpha/sites/{site_id}")
    assert deleted.status_code == 204
    assert not site_disk_dir.exists()
    assert test_client.get(f"/api/agents/alpha/sites/{site_id}").status_code == 404
    assert test_client.get(f"/api/sites/{site_id}/state").status_code == 404


def test_version_rollback_preserves_history_and_retention_never_prunes_active(
    tmp_path: Path,
):
    app = create_app(Settings(data_dir=tmp_path, site_max_retained_versions=3))
    with TestClient(app) as test_client:
        _create_agent(test_client, "alpha", "Alpha")
        site = test_client.post(
            "/api/agents/alpha/sites",
            json={
                "slug": "tracker",
                "title": "Habit Tracker",
                "summary": "v1",
                "source": "agent",
                "files": [{"path": "index.html", "content": "<h1>v1</h1>"}],
            },
        ).json()
        site_id = site["id"]
        v1_id = site["current_version_id"]

        v2 = test_client.post(
            f"/api/agents/alpha/sites/{site_id}/versions",
            json={
                "summary": "v2 from work",
                "source": "work",
                "entry_file": "app/main.html",
                "files": [{"path": "app/main.html", "content": "<h1>v2</h1>"}],
            },
        ).json()
        v3 = test_client.post(
            f"/api/agents/alpha/sites/{site_id}/versions",
            json={
                "summary": "v3 manual tweak",
                "source": "manual",
                "files": [{"path": "index.html", "content": "<h1>v3</h1>"}],
            },
        ).json()

        versions = test_client.get(f"/api/agents/alpha/sites/{site_id}/versions").json()
        assert [v["version_number"] for v in versions] == [3, 2, 1]

        # Roll back to v1 by version_number without deleting v2 or v3!
        rolled = test_client.post(
            f"/api/agents/alpha/sites/{site_id}/rollback",
            json={"version_number": 1},
        )
        assert rolled.status_code == 200
        assert rolled.json()["current_version_id"] == v1_id
        assert (
            test_client.get(f"/api/sites/{site_id}/files/index.html").text
            == "<h1>v1</h1>"
        )
        versions_after_rb = test_client.get(
            f"/api/agents/alpha/sites/{site_id}/versions"
        ).json()
        assert [v["version_number"] for v in versions_after_rb] == [3, 2, 1]

        # Publish v4 with activate=False while v1 is active and retention=3:
        # Active v1 MUST be preserved; oldest non-active (v2) is pruned!
        v4 = test_client.post(
            f"/api/agents/alpha/sites/{site_id}/versions",
            json={
                "summary": "v4 staged import",
                "source": "import",
                "activate": False,
                "files": [{"path": "index.html", "content": "<h1>v4</h1>"}],
            },
        )
        assert v4.status_code == 201
        v4_id = v4.json()["id"]
        assert v4.json()["version_number"] == 4

        retained = test_client.get(f"/api/agents/alpha/sites/{site_id}/versions").json()
        assert [v["version_number"] for v in retained] == [4, 3, 1]
        assert (
            test_client.get(f"/api/sites/{site_id}").json()["current_version_id"]
            == v1_id
        )
        # Pruned v2 directory is removed from disk; v1, v3, v4 remain on disk.
        assert not (tmp_path / "sites" / site_id / "versions" / v2["id"]).exists()
        assert (tmp_path / "sites" / site_id / "versions" / v1_id).is_dir()
        assert (tmp_path / "sites" / site_id / "versions" / v3["id"]).is_dir()
        assert (tmp_path / "sites" / site_id / "versions" / v4_id).is_dir()

        # Roll forward to v4 by version_id, then publish v5 (active=True):
        # Now v1 is no longer active and gets pruned, keeping [5, 4, 3].
        rb4 = test_client.post(
            f"/api/sites/{site_id}/rollback", json={"version_id": v4_id}
        )
        assert rb4.status_code == 200
        assert rb4.json()["current_version_id"] == v4_id

        v5 = test_client.post(
            f"/api/sites/{site_id}/versions",
            json={
                "summary": "v5 live",
                "source": "agent",
                "files": [{"path": "index.html", "content": "<h1>v5</h1>"}],
            },
        ).json()
        assert v5["version_number"] == 5
        retained2 = test_client.get(f"/api/sites/{site_id}/versions").json()
        assert [v["version_number"] for v in retained2] == [5, 4, 3]
        assert not (tmp_path / "sites" / site_id / "versions" / v1_id).exists()


def test_failed_create_or_publish_leaves_no_orphan_files_on_disk(tmp_path: Path):
    repo = Repository(tmp_path)
    repo.initialize()
    storage = FileStorage(repo, max_upload_bytes=1024 * 1024)
    storage.initialize()
    repo.create_agent(AgentInput(key="alpha", name="Alpha"))

    first = storage.create_site(
        "alpha",
        SiteCreate(
            slug="dup-slug",
            title="First",
            files=[SiteFileInput(path="index.html", content="<h1>1</h1>")],
        ),
    )
    existing_dirs = {p.name for p in storage.sites.sites_dir.iterdir()}
    assert existing_dirs == {str(first.id)}

    # Creating a second site with duplicate slug must fail with 409 and leave zero orphan dirs.
    with pytest.raises(StorageError) as exc_info:
        storage.create_site(
            "alpha",
            SiteCreate(
                slug="dup-slug",
                title="Second",
                files=[SiteFileInput(path="index.html", content="<h1>2</h1>")],
            ),
        )
    assert exc_info.value.status_code == 409
    assert {p.name for p in storage.sites.sites_dir.iterdir()} == {str(first.id)}


# ── Scoped Per-Site State Store (site_state) ─────────────────────────────────


def test_site_state_crud_scoping_monotonic_revision_and_optimistic_locking(client):
    test_client, _ = client
    _create_agent(test_client, "alpha", "Alpha")
    site_a = test_client.post(
        "/api/agents/alpha/sites",
        json={"slug": "site-a", "title": "Site A"},
    ).json()
    site_b = test_client.post(
        "/api/agents/alpha/sites",
        json={"slug": "site-b", "title": "Site B"},
    ).json()
    id_a, id_b = site_a["id"], site_b["id"]

    # Initial empty state has revision 0.
    snap = test_client.get(f"/api/sites/{id_a}/state").json()
    assert snap["revision"] == 0
    assert snap["values"] == {}
    assert snap["key_count"] == 0
    assert snap["total_bytes"] == 0

    # PUT single key -> revision 1.
    put1 = test_client.put(
        f"/api/sites/{id_a}/state/todos",
        json={"value": [{"text": "Buy milk", "done": False}], "expected_revision": 0},
    )
    assert put1.status_code == 200
    assert put1.json()["revision"] == 1
    assert put1.json()["value"] == [{"text": "Buy milk", "done": False}]

    # Strictly scoped to site_id: site_b is completely untouched.
    assert test_client.get(f"/api/sites/{id_b}/state").json()["values"] == {}
    assert test_client.get(f"/api/sites/{id_b}/state/todos").status_code == 404

    # Optimistic concurrency conflict (stale expected_revision) returns 409.
    stale = test_client.put(
        f"/api/sites/{id_a}/state/todos",
        json={"value": [], "expected_revision": 0},
    )
    assert stale.status_code == 409

    # PATCH merges keys, allows JSON null values, and deletes keys atomically -> revision 2.
    patched = test_client.patch(
        f"/api/agents/alpha/sites/{id_a}/state",
        json={
            "values": {"theme": "warm", "selected": None, "count": 42},
            "expected_revision": 1,
        },
    )
    assert patched.status_code == 200
    assert patched.json()["revision"] == 2
    assert patched.json()["values"] == {
        "todos": [{"text": "Buy milk", "done": False}],
        "theme": "warm",
        "selected": None,
        "count": 42,
    }
    assert patched.json()["key_count"] == 4

    # PATCH with delete_keys removes key atomically -> revision 3.
    patched2 = test_client.patch(
        f"/api/sites/{id_a}/state",
        json={"values": {"count": 43}, "delete_keys": ["selected"]},
    )
    assert patched2.status_code == 200
    assert patched2.json()["revision"] == 3
    assert "selected" not in patched2.json()["values"]
    assert patched2.json()["values"]["count"] == 43

    # DELETE single key -> revision 4; deleting missing key is idempotent without bumping revision.
    del_ok = test_client.delete(f"/api/sites/{id_a}/state/theme")
    assert del_ok.status_code == 200
    assert del_ok.json()["deleted"] is True
    assert del_ok.json()["revision"] == 4

    del_missing = test_client.delete(f"/api/sites/{id_a}/state/nonexistent")
    assert del_missing.status_code == 200
    assert del_missing.json()["deleted"] is False
    assert del_missing.json()["revision"] == 4

    # PUT full replacement -> revision 5.
    replaced = test_client.put(
        f"/api/sites/{id_a}/state",
        json={"values": {"fresh": True}, "expected_revision": 4},
    )
    assert replaced.status_code == 200
    assert replaced.json()["revision"] == 5
    assert replaced.json()["values"] == {"fresh": True}

    # DELETE clear all state -> revision 6.
    cleared = test_client.delete(f"/api/sites/{id_a}/state?expected_revision=5")
    assert cleared.status_code == 200
    assert cleared.json()["revision"] == 6
    assert cleared.json()["values"] == {}
    assert cleared.json()["key_count"] == 0

    # Site record itself reflects the latest monotonic state_revision.
    assert test_client.get(f"/api/sites/{id_a}").json()["state_revision"] == 6


def test_site_state_enforces_per_key_key_count_and_total_byte_limits(tmp_path: Path):
    repo = Repository(tmp_path)
    repo.initialize()
    repo.create_agent(AgentInput(key="alpha", name="Alpha"))
    site = repo.create_site("alpha", slug="limits-site", title="Limits")

    # Invalid keys rejected (empty, whitespace, NUL, control chars, > 128 chars).
    for bad_key in ["", "   ", "bad\x00key", "bad\nkey", "k" * 129]:
        with pytest.raises(StorageError) as exc_info:
            repo.put_site_state_key(site.id, bad_key, SiteStateKeyPut(value=1))
        assert exc_info.value.status_code == 422

    # Per-key 64 KB limit (exact 64 KB passes, 64 KB + 1 fails atomically).
    exact_str = "a" * (SITE_STATE_MAX_VALUE_BYTES - 2)  # +2 for JSON quotes
    entry = repo.put_site_state_key(
        site.id, "exact64k", SiteStateKeyPut(value=exact_str)
    )
    assert entry.size_bytes == SITE_STATE_MAX_VALUE_BYTES

    too_big_str = "a" * (SITE_STATE_MAX_VALUE_BYTES - 1)
    with pytest.raises(StorageError, match="65536-byte") as exc_info:
        repo.put_site_state_key(site.id, "too_big", SiteStateKeyPut(value=too_big_str))
    assert exc_info.value.status_code == 413
    assert repo.get_site_state(site.id).revision == 1  # Atomic: no bump on failure

    # Total per-site 1 MB limit: 16 * 64 KB = 1 MB fits; adding 1 more byte fails atomically!
    repo.clear_site_state(site.id)
    sixteen_chunks = {f"k{i}": exact_str for i in range(16)}
    snap = repo.put_site_state(site.id, SiteStatePut(values=sixteen_chunks))
    assert snap.total_bytes == SITE_STATE_MAX_TOTAL_BYTES
    rev_before = snap.revision

    with pytest.raises(StorageError, match="1048576-byte") as exc_info:
        repo.put_site_state_key(site.id, "overflow", SiteStateKeyPut(value="x"))
    assert exc_info.value.status_code == 413
    assert repo.get_site_state(site.id).revision == rev_before

    # Key count 256 limit: 256 keys fit, 257th fails atomically (both PUT and PATCH).
    repo.clear_site_state(site.id)
    max_keys_map = {f"key-{i}": i for i in range(SITE_STATE_MAX_KEYS)}
    snap256 = repo.put_site_state(site.id, SiteStatePut(values=max_keys_map))
    assert snap256.key_count == SITE_STATE_MAX_KEYS

    with pytest.raises(StorageError, match="256 keys") as exc_info:
        repo.put_site_state_key(site.id, "key-256", SiteStateKeyPut(value=1))
    assert exc_info.value.status_code == 413

    with pytest.raises(StorageError, match="256 keys") as exc_info:
        repo.patch_site_state(
            site.id, SiteStatePatch(values={"key-0": "updated", "key-256": 1})
        )
    assert exc_info.value.status_code == 413
    # Atomicity verified: key-0 was NOT partially updated!
    assert repo.get_site_state_key(site.id, "key-0").value == 0


# ── Backup & Restore Round-Trip, Agent Deletion, and Legacy DB Upgrade ───────


def test_backup_export_and_restore_round_trip_preserves_sites_versions_and_state(
    client, tmp_path: Path
):
    test_client, data_dir = client
    _create_agent(test_client, "alpha", "Alpha")
    _create_agent(test_client, "beta", "Beta")

    # Create site with 2 versions, rolled back to v1, plus non-trivial site_state.
    site = test_client.post(
        "/api/agents/alpha/sites",
        json={
            "slug": "study-notes",
            "title": "Study Notes",
            "description": "Flashcards and progress",
            "summary": "Initial cards",
            "source": "agent",
            "files": [
                {"path": "index.html", "content": "<h1>v1 cards</h1>"},
                {"path": "assets/data.json", "content": '{"cards":[1,2]}'},
            ],
        },
    ).json()
    site_id = site["id"]
    v1_id = site["current_version_id"]

    v2 = test_client.post(
        f"/api/agents/alpha/sites/{site_id}/versions",
        json={
            "summary": "Added quiz mode",
            "source": "work",
            "files": [
                {"path": "index.html", "content": "<h1>v2 quiz</h1>"},
                {"path": "assets/quiz.js", "content": "console.log('quiz');"},
            ],
        },
    ).json()
    v2_id = v2["id"]

    # Roll back to v1 so active != latest version (important restore edge case!).
    test_client.post(f"/api/sites/{site_id}/rollback", json={"version_id": v1_id})
    test_client.patch(
        f"/api/sites/{site_id}/state",
        json={"values": {"streak": 7, "completed": ["ch1", "ch2"]}},
    )
    test_client.put(f"/api/sites/{site_id}/state/last_card", json={"value": {"id": 42}})

    # Beta site must NOT appear in alpha's export.
    test_client.post(
        "/api/agents/beta/sites",
        json={
            "slug": "beta-only",
            "title": "Beta Site",
            "files": [{"path": "index.html", "content": "<h1>beta</h1>"}],
        },
    )

    # 1) Export ZIP includes alpha's site metadata, all retained versions, files, and state.
    exported = test_client.get("/api/agents/alpha/export")
    assert exported.status_code == 200
    zip_path = tmp_path / "alpha-backup.zip"
    zip_path.write_bytes(exported.content)

    with zipfile.ZipFile(zip_path) as archive:
        manifest = ExportManifest.model_validate_json(archive.read("manifest.json"))
        assert len(manifest.sites) == 1
        exported_site = manifest.sites[0]
        assert str(exported_site.site.id) == site_id
        assert str(exported_site.site.current_version_id) == v1_id
        assert [v.version_number for v in exported_site.versions] == [1, 2]
        assert exported_site.state_revision == 2
        assert {item.key: item.value for item in exported_site.state} == {
            "streak": 7,
            "completed": ["ch1", "ch2"],
            "last_card": {"id": 42},
        }
        assert (
            archive.read(f"sites/{site_id}/versions/{v1_id}/index.html")
            == b"<h1>v1 cards</h1>"
        )
        assert (
            archive.read(f"sites/{site_id}/versions/{v2_id}/assets/quiz.js")
            == b"console.log('quiz');"
        )

    # 2) Restore from backup ZIP archive into a brand-new Tsuchi store!
    zip_restored_dir = tmp_path / "zip-restored"
    zip_repo = Repository(zip_restored_dir)
    zip_repo.initialize()
    zip_files = FileStorage(zip_repo, max_upload_bytes=10 * 1024 * 1024)
    zip_files.initialize()
    zip_repo.create_agent(AgentInput(key="alpha", name="Alpha"))

    restored_list = zip_files.restore_sites_from_archive("alpha", zip_path)
    assert len(restored_list) == 1
    restored_site = restored_list[0]
    assert str(restored_site.id) == site_id
    assert str(restored_site.current_version_id) == v1_id
    assert restored_site.state_revision == 2
    assert (
        zip_files.read_site_file(restored_site.id, "index.html")[0]
        == b"<h1>v1 cards</h1>"
    )
    assert (
        zip_files.read_site_file(
            restored_site.id, "assets/quiz.js", version_id=UUID(v2_id)
        )[0]
        == b"console.log('quiz');"
    )
    restored_state = zip_repo.get_site_state(restored_site.id)
    assert restored_state.revision == 2
    assert restored_state.values == {
        "streak": 7,
        "completed": ["ch1", "ch2"],
        "last_card": {"id": 42},
    }

    # 3) Full-volume Backup & Restore (SQLite backup + sites/ directory copy) into a fresh dir!
    vol_restored_dir = tmp_path / "volume-restored"
    vol_restored_dir.mkdir()
    with (
        sqlite3.connect(data_dir / "tsuchi.sqlite3") as src,
        sqlite3.connect(vol_restored_dir / "tsuchi.sqlite3") as dst,
    ):
        src.backup(dst)
    shutil.copytree(data_dir / "sites", vol_restored_dir / "sites")

    vol_repo = Repository(vol_restored_dir)
    vol_repo.initialize()
    vol_files = FileStorage(vol_repo, max_upload_bytes=10 * 1024 * 1024)
    vol_files.initialize()
    assert vol_repo.get_site_by_slug("study-notes", agent_key="alpha").id == UUID(
        site_id
    )
    assert (
        vol_files.read_site_file(UUID(site_id), "assets/data.json")[0]
        == b'{"cards":[1,2]}'
    )
    assert vol_repo.get_site_state(UUID(site_id)).values["streak"] == 7


def test_restore_from_archive_rejects_symlinks_and_tampered_hashes(tmp_path: Path):
    src_dir = tmp_path / "src"
    src_repo = Repository(src_dir)
    src_repo.initialize()
    src_files = FileStorage(src_repo, max_upload_bytes=1024 * 1024)
    src_files.initialize()
    src_repo.create_agent(AgentInput(key="alpha", name="Alpha"))
    site = src_files.create_site(
        "alpha",
        SiteCreate(
            slug="safe-site",
            title="Safe Site",
            files=[SiteFileInput(path="index.html", content="<h1>Safe</h1>")],
        ),
    )
    export_zip = src_files.export("alpha")
    version_id = site.current_version_id
    assert version_id is not None

    # Tamper with file content inside ZIP (SHA-256 mismatch).
    tampered_zip = tmp_path / "tampered.zip"
    with (
        zipfile.ZipFile(export_zip, "r") as zin,
        zipfile.ZipFile(tampered_zip, "w") as zout,
    ):
        for info in zin.infolist():
            if info.filename.endswith("/index.html"):
                zout.writestr(info.filename, b"<h1>Tampered!</h1>")
            else:
                zout.writestr(info, zin.read(info.filename))

    # Build a ZIP with a symlink entry for index.html.
    symlink_zip = tmp_path / "symlink.zip"
    with (
        zipfile.ZipFile(export_zip, "r") as zin,
        zipfile.ZipFile(symlink_zip, "w") as zout,
    ):
        for info in zin.infolist():
            if info.filename.endswith("/index.html"):
                sym_info = zipfile.ZipInfo(info.filename)
                sym_info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zout.writestr(sym_info, b"/etc/passwd")
            else:
                zout.writestr(info, zin.read(info.filename))

    export_zip.unlink()

    dst_dir = tmp_path / "dst"
    dst_repo = Repository(dst_dir)
    dst_repo.initialize()
    dst_files = FileStorage(dst_repo, max_upload_bytes=1024 * 1024)
    dst_files.initialize()
    dst_repo.create_agent(AgentInput(key="alpha", name="Alpha"))

    with pytest.raises(StorageError, match="integrity") as err1:
        dst_files.restore_sites_from_archive("alpha", tampered_zip)
    assert err1.value.status_code == 422

    with pytest.raises(StorageError, match="symlink") as err2:
        dst_files.restore_sites_from_archive("alpha", symlink_zip)
    assert err2.value.status_code == 422

    # Nothing leaked into DB or disk after rejected restores.
    assert dst_repo.list_sites("alpha") == []
    assert list(dst_files.sites.sites_dir.iterdir()) == []


def test_agent_deletion_removes_sites_versions_state_and_disk_bundles(client):
    test_client, data_dir = client
    _create_agent(test_client, "alpha", "Alpha")
    _create_agent(test_client, "beta", "Beta")

    alpha_site = test_client.post(
        "/api/agents/alpha/sites",
        json={
            "slug": "alpha-app",
            "title": "Alpha App",
            "files": [{"path": "index.html", "content": "<h1>Alpha</h1>"}],
        },
    ).json()
    test_client.put(
        f"/api/sites/{alpha_site['id']}/state/k", json={"value": "alpha-val"}
    )
    beta_site = test_client.post(
        "/api/agents/beta/sites",
        json={
            "slug": "beta-app",
            "title": "Beta App",
            "files": [{"path": "index.html", "content": "<h1>Beta</h1>"}],
        },
    ).json()
    test_client.put(f"/api/sites/{beta_site['id']}/state/k", json={"value": "beta-val"})

    assert (data_dir / "sites" / alpha_site["id"]).is_dir()
    assert (data_dir / "sites" / beta_site["id"]).is_dir()

    res = test_client.delete("/api/agents/alpha")
    assert res.status_code == 204

    assert not (data_dir / "sites" / alpha_site["id"]).exists()
    assert (data_dir / "sites" / beta_site["id"]).is_dir()
    assert test_client.get(f"/api/sites/{alpha_site['id']}").status_code == 404
    assert (
        test_client.get(f"/api/sites/{beta_site['id']}/state/k").json()["value"]
        == "beta-val"
    )

    with sqlite3.connect(data_dir / "tsuchi.sqlite3") as db:
        assert (
            db.execute(
                "SELECT count(*) FROM site_versions WHERE site_id = ?",
                (alpha_site["id"],),
            ).fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "SELECT count(*) FROM site_state WHERE site_id = ?",
                (alpha_site["id"],),
            ).fetchone()[0]
            == 0
        )


def test_legacy_database_upgrades_cleanly_for_sites(tmp_path: Path):
    db_path = tmp_path / "tsuchi.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE agents (
                key TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL
            );
            INSERT INTO agents VALUES ('legacy', 'Legacy Agent', '2026-01-01T00:00:00+00:00');
            """
        )

    repo = Repository(tmp_path)
    repo.initialize()
    storage = FileStorage(repo, max_upload_bytes=1024 * 1024)
    storage.initialize()

    site = storage.create_site(
        "legacy",
        SiteCreate(
            slug="migrated-site",
            title="Migrated Site",
            files=[SiteFileInput(path="index.html", content="<h1>Upgraded</h1>")],
        ),
    )
    assert repo.get_site_by_slug("migrated-site", agent_key="legacy").id == site.id
    repo.put_site_state_key(site.id, "ready", SiteStateKeyPut(value=True))
    assert repo.get_site_state(site.id).values == {"ready": True}
    assert repo.rollback_site(site.id, SiteRollback(version_number=1)).id == site.id
    v2 = storage.publish_site_version(
        site.id,
        SiteVersionCreate(
            summary="v2",
            files=[SiteFileInput(path="index.html", content="<h1>v2</h1>")],
        ),
    )
    assert v2.version_number == 2
    assert json.loads(site.model_dump_json())["slug"] == "migrated-site"


def test_cross_agent_and_cross_site_isolation_and_validation_edge_cases(client):
    test_client, data_dir = client
    _create_agent(test_client, "alpha", "Alpha")
    _create_agent(test_client, "beta", "Beta")

    # Empty files list, missing/both payloads, invalid base64, and bad rollback payload all 422.
    assert (
        test_client.post(
            "/api/agents/alpha/sites",
            json={"slug": "empty", "title": "Empty", "files": []},
        ).status_code
        == 422
    )
    assert (
        test_client.post(
            "/api/agents/alpha/sites",
            json={
                "slug": "bad-payload",
                "title": "Bad",
                "files": [
                    {"path": "index.html", "content": "a", "content_base64": "YQ=="}
                ],
            },
        ).status_code
        == 422
    )
    assert (
        test_client.post(
            "/api/agents/alpha/sites",
            json={
                "slug": "bad-b64",
                "title": "Bad B64",
                "files": [{"path": "index.html", "content_base64": "!!!not-base64!!!"}],
            },
        ).status_code
        == 422
    )

    # Metadata-only site has no active version until first publish.
    meta_only = test_client.post(
        "/api/agents/alpha/sites",
        json={"slug": "draft-site", "title": "Draft Site"},
    ).json()
    assert meta_only["current_version_id"] is None
    assert test_client.get(f"/api/sites/{meta_only['id']}/files").status_code == 404
    assert (
        test_client.get(f"/api/sites/{meta_only['id']}/files/index.html").status_code
        == 404
    )

    v1 = test_client.post(
        f"/api/sites/{meta_only['id']}/versions",
        json={"files": [{"path": "index.html", "content": "<h1>Live</h1>"}]},
    ).json()
    assert (
        test_client.get(f"/api/sites/{meta_only['id']}/files/index.html").text
        == "<h1>Live</h1>"
    )

    # Cross-agent isolation: beta cannot read, update, rollback, or touch alpha's site or state.
    assert (
        test_client.get(f"/api/agents/beta/sites/{meta_only['id']}").status_code == 404
    )
    assert (
        test_client.get(f"/api/agents/beta/sites/{meta_only['id']}/state").status_code
        == 404
    )
    assert (
        test_client.delete(f"/api/agents/beta/sites/{meta_only['id']}").status_code
        == 404
    )

    # Cross-site rollback isolation: beta's site cannot roll back to alpha's version_id.
    beta_site = test_client.post(
        "/api/agents/beta/sites",
        json={
            "slug": "beta-site",
            "title": "Beta Site",
            "files": [{"path": "index.html", "content": "<h1>Beta</h1>"}],
        },
    ).json()
    assert (
        test_client.post(
            f"/api/sites/{beta_site['id']}/rollback",
            json={"version_id": v1["id"]},
        ).status_code
        == 404
    )
    assert (
        test_client.post(
            f"/api/sites/{beta_site['id']}/rollback",
            json={},
        ).status_code
        == 422
    )

    # Missing site file on disk fails export loudly with 500 and cleans temporary zip.
    missing_file = (
        data_dir / "sites" / meta_only["id"] / "versions" / v1["id"] / "index.html"
    )
    missing_file.unlink()
    export_res = test_client.get("/api/agents/alpha/export")
    assert export_res.status_code == 500
    assert list((data_dir / "temporary").glob("export-*.zip")) == []


def test_restore_conflict_preserves_preexisting_site_files(tmp_path: Path):
    src_repo = Repository(tmp_path / "src")
    src_repo.initialize()
    src_files = FileStorage(src_repo, max_upload_bytes=1024 * 1024)
    src_files.initialize()
    src_repo.create_agent(AgentInput(key="alpha", name="Alpha"))
    site = src_files.create_site(
        "alpha",
        SiteCreate(
            slug="existing-site",
            title="Existing Site",
            files=[SiteFileInput(path="index.html", content="<h1>Original</h1>")],
        ),
    )
    archive = src_files.export("alpha")
    try:
        # Attempting to restore into the same store must fail with 409 and NOT touch existing files!
        with pytest.raises(StorageError) as exc_info:
            src_files.restore_sites_from_archive("alpha", archive)
        assert exc_info.value.status_code == 409
        assert (
            src_files.read_site_file(site.id, "index.html")[0] == b"<h1>Original</h1>"
        )
    finally:
        archive.unlink(missing_ok=True)

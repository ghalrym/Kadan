from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from tsuchi.config import Settings, StorageError
from tsuchi.main import create_app
from tsuchi.models import (
    WorkActivityInput,
    WorkMachineRegister,
    WorkProjectInput,
    WorkRunClaimInput,
    WorkRunInput,
    WorkSettings,
    WorkSettingsUpdate,
    WorkSyncActivityInput,
    WorkSyncImportRequest,
    WorkSyncProjectInput,
    WorkSyncRequest,
    WorkSyncRunInput,
    WorkSyncThreadInput,
    WorkThreadInput,
)
from tsuchi.repository import Repository


@pytest.fixture
def repository(tmp_path):
    repo = Repository(tmp_path)
    repo.initialize()
    return repo


def _register(repo: Repository, hostname: str = "laptop", role: str = "remote"):
    return repo.register_work_machine(
        WorkMachineRegister(
            id=uuid4(),
            role=role,
            hostname=hostname,
            os="linux",
        )
    )


def test_snapshot_exports_only_requested_machine_and_activity_flag(repository):
    laptop = _register(repository, "laptop", "remote")
    desktop = _register(repository, "desktop", "host")

    p1 = repository.create_work_project(
        WorkProjectInput(title="App", root_path="/work/app", machine_id=laptop.id)
    )
    p2 = repository.create_work_project(
        WorkProjectInput(title="Other", root_path="/work/other", machine_id=desktop.id)
    )
    t1 = repository.create_work_thread(
        WorkThreadInput(project_id=p1.id, title="Fix bug", harness="claude")
    )
    t2 = repository.create_work_thread(
        WorkThreadInput(project_id=p2.id, title="Host task", harness="codex")
    )
    r1 = repository.create_work_run(t1.id, WorkRunInput(prompt="Please fix"))
    repository.create_work_run(t2.id, WorkRunInput(prompt="Host prompt"))
    repository.append_work_activity(
        t1.id,
        [
            WorkActivityInput(
                id="act-1", run_id=r1.id, kind="user_message", text="Please fix"
            )
        ],
    )
    repository.update_work_settings(WorkSettingsUpdate(default_permission_mode="ask"))

    snap = repository.get_work_sync_snapshot(laptop.id)
    assert snap.machine is not None
    assert snap.machine.id == laptop.id
    assert [p.id for p in snap.projects] == [p1.id]
    assert [t.id for t in snap.threads] == [t1.id]
    assert [r.id for r in snap.runs] == [r1.id]
    assert [a.id for a in snap.activity] == ["act-1"]
    assert snap.settings.default_permission_mode == "ask"

    no_act = repository.get_work_sync_snapshot(laptop.id, include_activity=False)
    assert no_act.activity == []
    assert [t.id for t in no_act.threads] == [t1.id]

    unknown = repository.get_work_sync_snapshot(uuid4())
    assert unknown.machine is None
    assert unknown.projects == []
    assert unknown.threads == []


def test_sync_creates_offline_work_and_is_idempotent(repository):
    laptop = _register(repository)
    t0 = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=5)
    proj_id = uuid4()
    thread_id = uuid4()
    run_id = uuid4()

    req = WorkSyncRequest(
        machine_id=laptop.id,
        projects=[
            WorkSyncProjectInput(
                id=proj_id,
                title="Kadan",
                root_path="/home/user/Kadan",
                created_at=t0,
                updated_at=t0,
            )
        ],
        threads=[
            WorkSyncThreadInput(
                id=thread_id,
                client_request_id="offline-thread-1",
                project_id=proj_id,
                title="Offline refactor",
                harness="claude",
                model="claude-sonnet",
                run_status="completed",
                bucket="default",
                harness_session_id="sess-abc",
                created_at=t0,
                updated_at=t1,
            )
        ],
        runs=[
            WorkSyncRunInput(
                id=run_id,
                thread_id=thread_id,
                ordinal=1,
                client_request_id="offline-run-1",
                prompt="Refactor helper",
                status="completed",
                final_message="Done",
                created_at=t0,
                updated_at=t1,
            )
        ],
        activity=[
            WorkSyncActivityInput(
                id="act-u1",
                thread_id=thread_id,
                run_id=run_id,
                position=0,
                kind="user_message",
                text="Refactor helper",
                created_at=t0,
            ),
            WorkSyncActivityInput(
                id="act-a1",
                thread_id=thread_id,
                run_id=run_id,
                position=1,
                kind="assistant_message",
                text="Done",
                created_at=t1,
            ),
        ],
        settings=WorkSettings(default_permission_mode="ask", updated_at=t1),
    )

    first = repository.sync_work_machine(req)
    assert first.project_id_map == {proj_id: proj_id}
    assert first.thread_id_map == {thread_id: thread_id}
    assert first.synced_project_ids == [proj_id]
    assert first.synced_thread_ids == [thread_id]
    assert first.synced_run_ids == [run_id]
    assert first.synced_activity_count == 2

    # Replay the exact same sync payload: must not duplicate rows or activity.
    second = repository.sync_work_machine(req)
    assert second.synced_project_ids == [proj_id]
    assert second.synced_thread_ids == [thread_id]
    assert second.synced_run_ids == [run_id]
    assert second.synced_activity_count == 0
    assert len(repository.list_work_projects(laptop.id)) == 1
    assert len(repository.list_work_threads(machine_id=laptop.id)) == 1
    assert len(repository.list_work_runs(thread_id=thread_id)) == 1
    assert len(repository.list_work_activity(thread_id)) == 2
    assert repository.get_work_settings().default_permission_mode == "ask"


def test_sync_remaps_project_id_on_same_machine_path_collision(repository):
    laptop = _register(repository)
    server_proj = repository.create_work_project(
        WorkProjectInput(
            title="Existing Repo",
            root_path="/home/user/repo",
            machine_id=laptop.id,
        )
    )

    offline_proj_id = uuid4()
    offline_thread_id = uuid4()
    later = server_proj.updated_at + timedelta(hours=1)

    resp = repository.sync_work_machine(
        WorkSyncRequest(
            machine_id=laptop.id,
            projects=[
                WorkSyncProjectInput(
                    id=offline_proj_id,
                    title="Renamed Offline",
                    root_path="/home/user/repo",
                    created_at=later,
                    updated_at=later,
                )
            ],
            threads=[
                WorkSyncThreadInput(
                    id=offline_thread_id,
                    project_id=offline_proj_id,
                    title="Offline work on existing folder",
                    harness="codex",
                    created_at=later,
                    updated_at=later,
                )
            ],
        )
    )

    assert resp.project_id_map[offline_proj_id] == server_proj.id
    thread = repository.get_work_thread(offline_thread_id)
    assert thread.project_id == server_proj.id
    projects = repository.list_work_projects(laptop.id)
    assert len(projects) == 1
    assert projects[0].id == server_proj.id
    assert projects[0].title == "Renamed Offline"


def test_sync_merges_offline_continuation_of_existing_thread_and_finalizes_streaming(
    repository,
):
    laptop = _register(repository)
    project = repository.create_work_project(
        WorkProjectInput(title="App", root_path="/work/app", machine_id=laptop.id)
    )
    thread = repository.create_work_thread(
        WorkThreadInput(project_id=project.id, title="Initial", harness="claude")
    )
    run1 = repository.create_work_run(thread.id, WorkRunInput(prompt="First turn"))
    repository.claim_work_run(
        WorkRunClaimInput(
            machine_id=laptop.id,
            owner_id=uuid4(),
            lease_expires_at=datetime.now(UTC) + timedelta(minutes=2),
        )
    )
    repository.append_work_activity(
        thread.id,
        [
            WorkActivityInput(
                id="act-stream",
                run_id=run1.id,
                kind="assistant_message",
                text="Partial...",
                data={"streaming": True},
            )
        ],
    )

    later = datetime.now(UTC) + timedelta(minutes=5)
    run2_id = uuid4()
    resp = repository.sync_work_machine(
        WorkSyncRequest(
            machine_id=laptop.id,
            threads=[
                WorkSyncThreadInput(
                    id=thread.id,
                    project_id=project.id,
                    title="Continued offline",
                    harness="claude",
                    run_status="completed",
                    bucket="settled",
                    harness_session_id="claude-sess-42",
                    created_at=thread.created_at,
                    updated_at=later,
                )
            ],
            runs=[
                WorkSyncRunInput(
                    id=run1.id,
                    thread_id=thread.id,
                    ordinal=1,
                    prompt="First turn",
                    status="completed",
                    final_message="Complete answer",
                    created_at=run1.created_at,
                    updated_at=later,
                ),
                WorkSyncRunInput(
                    id=run2_id,
                    thread_id=thread.id,
                    ordinal=2,
                    prompt="Second offline turn",
                    status="completed",
                    final_message="Follow-up done",
                    created_at=later,
                    updated_at=later,
                ),
            ],
            activity=[
                WorkSyncActivityInput(
                    id="act-stream",
                    thread_id=thread.id,
                    run_id=run1.id,
                    position=0,
                    kind="assistant_message",
                    text="Complete answer",
                    data={},
                    created_at=later,
                ),
                WorkSyncActivityInput(
                    id="act-turn2",
                    thread_id=thread.id,
                    run_id=run2_id,
                    position=1,
                    kind="assistant_message",
                    text="Follow-up done",
                    data={},
                    created_at=later,
                ),
            ],
        )
    )

    assert resp.synced_activity_count == 2
    merged_thread = repository.get_work_thread(thread.id)
    assert merged_thread.title == "Continued offline"
    assert merged_thread.bucket == "settled"
    assert merged_thread.harness_session_id == "claude-sess-42"
    assert merged_thread.run_status == "completed"

    runs = repository.list_work_runs(thread_id=thread.id)
    assert [r.ordinal for r in runs] == [1, 2]
    assert runs[0].status == "completed"
    assert runs[0].owner_id is None
    assert runs[1].id == run2_id

    activity = repository.list_work_activity(thread.id)
    assert [(a.id, a.text) for a in activity] == [
        ("act-stream", "Complete answer"),
        ("act-turn2", "Follow-up done"),
    ]


def test_sync_deletions_and_cross_machine_isolation(repository):
    laptop = _register(repository, "laptop", "remote")
    desktop = _register(repository, "desktop", "host")

    p_laptop = repository.create_work_project(
        WorkProjectInput(title="Lap", root_path="/lap", machine_id=laptop.id)
    )
    t_laptop = repository.create_work_thread(
        WorkThreadInput(project_id=p_laptop.id, title="Delete me", harness="grok")
    )
    p_desktop = repository.create_work_project(
        WorkProjectInput(title="Desk", root_path="/desk", machine_id=desktop.id)
    )
    t_desktop = repository.create_work_thread(
        WorkThreadInput(project_id=p_desktop.id, title="Keep me", harness="codex")
    )

    # Attempting to delete another computer's thread must fail with 409.
    with pytest.raises(StorageError) as exc:
        repository.sync_work_machine(
            WorkSyncRequest(machine_id=laptop.id, deleted_thread_ids=[t_desktop.id])
        )
    assert exc.value.status_code == 409

    # Deleting own thread and project succeeds and is idempotent on repeat.
    resp = repository.sync_work_machine(
        WorkSyncRequest(
            machine_id=laptop.id,
            deleted_thread_ids=[t_laptop.id],
            deleted_project_ids=[p_laptop.id],
        )
    )
    assert resp.deleted_thread_ids == [t_laptop.id]
    assert resp.deleted_project_ids == [p_laptop.id]
    assert repository.list_work_projects(laptop.id) == []

    repeat = repository.sync_work_machine(
        WorkSyncRequest(
            machine_id=laptop.id,
            deleted_thread_ids=[t_laptop.id],
            deleted_project_ids=[p_laptop.id],
        )
    )
    assert repeat.deleted_thread_ids == []
    assert repeat.deleted_project_ids == []
    # Desktop work stays untouched.
    assert repository.get_work_thread(t_desktop.id).id == t_desktop.id


def test_import_snapshot_hydrates_local_mirror_and_preserves_dirty_records(tmp_path):
    server_repo = Repository(tmp_path / "server")
    server_repo.initialize()
    local_repo = Repository(tmp_path / "local")
    local_repo.initialize()

    laptop = _register(server_repo, "laptop", "remote")
    p_server = server_repo.create_work_project(
        WorkProjectInput(
            title="ServerProj", root_path="/work/srv", machine_id=laptop.id
        )
    )
    t_server = server_repo.create_work_thread(
        WorkThreadInput(project_id=p_server.id, title="Server thread", harness="claude")
    )
    r_server = server_repo.create_work_run(t_server.id, WorkRunInput(prompt="Hi"))
    server_repo.append_work_activity(
        t_server.id,
        [
            WorkActivityInput(
                id="s-act-1", run_id=r_server.id, kind="user_message", text="Hi"
            )
        ],
    )

    snap1 = server_repo.get_work_sync_snapshot(laptop.id)
    imported = local_repo.import_work_sync_snapshot(
        WorkSyncImportRequest(snapshot=snap1)
    )
    assert [p.id for p in imported.projects] == [p_server.id]
    assert [t.id for t in imported.threads] == [t_server.id]
    assert [a.id for a in imported.activity] == ["s-act-1"]

    # Create a locally dirty project + thread while offline, and simulate a
    # local stale project ID for the same path as another server project.
    dirty_proj = local_repo.create_work_project(
        WorkProjectInput(
            title="OfflineProj", root_path="/work/offline", machine_id=laptop.id
        )
    )
    dirty_thread = local_repo.create_work_thread(
        WorkThreadInput(
            project_id=dirty_proj.id, title="Offline draft", harness="codex"
        )
    )

    # Server deletes t_server; importing new snapshot prunes t_server while
    # preserving dirty_proj and dirty_thread.
    server_repo.delete_work_thread(t_server.id)
    snap2 = server_repo.get_work_sync_snapshot(laptop.id)
    refreshed = local_repo.import_work_sync_snapshot(
        WorkSyncImportRequest(
            snapshot=snap2,
            preserve_project_ids=[dirty_proj.id],
            preserve_thread_ids=[dirty_thread.id],
        )
    )
    assert {p.id for p in refreshed.projects} == {p_server.id, dirty_proj.id}
    assert [t.id for t in refreshed.threads] == [dirty_thread.id]


def test_http_routes_snapshot_sync_and_import(tmp_path):
    app = create_app(Settings(data_dir=tmp_path / "api"))
    with TestClient(app) as client:
        machine_id = str(uuid4())
        reg = client.post(
            "/api/work/machines",
            json={
                "id": machine_id,
                "role": "remote",
                "os": "windows",
                "hostname": "win-dev",
            },
        )
        assert reg.status_code == 200

        proj_id = str(uuid4())
        thread_id = str(uuid4())
        now = datetime(2026, 12, 3, 18, 0, tzinfo=UTC).isoformat()
        sync_resp = client.post(
            "/api/work/sync",
            json={
                "machine_id": machine_id,
                "projects": [
                    {
                        "id": proj_id,
                        "title": "WinRepo",
                        "root_path": "C:/Users/dev/WinRepo",
                        "created_at": now,
                        "updated_at": now,
                    }
                ],
                "threads": [
                    {
                        "id": thread_id,
                        "project_id": proj_id,
                        "title": "Windows offline task",
                        "harness": "claude",
                        "created_at": now,
                        "updated_at": now,
                    }
                ],
            },
        )
        assert sync_resp.status_code == 200, sync_resp.text
        body = sync_resp.json()
        assert body["synced_project_ids"] == [proj_id]
        assert body["synced_thread_ids"] == [thread_id]

        snap_resp = client.get(f"/api/work/sync/snapshot?machine_id={machine_id}")
        assert snap_resp.status_code == 200
        snap = snap_resp.json()
        assert snap["machine"]["id"] == machine_id
        assert [p["id"] for p in snap["projects"]] == [proj_id]
        assert [t["id"] for t in snap["threads"]] == [thread_id]

        import_resp = client.post(
            "/api/work/sync/import",
            json={"snapshot": snap},
        )
        assert import_resp.status_code == 200
        assert [t["id"] for t in import_resp.json()["threads"]] == [thread_id]

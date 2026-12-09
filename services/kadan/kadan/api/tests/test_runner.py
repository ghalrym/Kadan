"""Runner scheduling uses durable assignments without executing idle agents."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from kadan.api.config import ServiceError
from kadan.api.pydantic_models.agent_runs import AgentRun
from kadan.api.pydantic_models.runners import Runner
from kadan.api.routes.agents.conversations.runs import RunInput
from kadan.api.run_client import RunClient
from kadan.runner.config import RunnerSettings
from kadan.runner.service import AgentRunner


def make_run(key="agent", **changes):
    now = datetime.now(UTC)
    return AgentRun(
        id=uuid4(),
        agent_key=key,
        conversation_id=uuid4(),
        version=1,
        created_at=now,
        updated_at=now,
        **changes,
    )


class Boundary:
    def __init__(self, keys=(), runs=()):
        self.owner = uuid4()
        self.keys = list(keys)
        self.values = list(runs)
        self.started = []
        self.cancelled = []
        self.release = asyncio.Event()
        self.error = None
        self.calls = []
        self.runs = SimpleNamespace(owner=self.owner, process=self.process)

    async def process(self, run):
        self.started.append(run.id)
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.append(run.id)
            raise

    async def json_request(self, service, method, path, **kwargs):
        self.calls.append((service, method, path, kwargs))
        if self.error:
            raise self.error
        if path == "/api/agent-runs":
            return [run.model_dump(mode="json") for run in self.values]
        return Runner(
            runner_id="runner-1",
            worker_id=self.owner,
            capacity=5,
            lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
            agent_keys=self.keys,
        ).model_dump(mode="json")


def test_capacity_default_and_environment_override(monkeypatch):
    monkeypatch.delenv("KADAN_RUNNER_CAPACITY", raising=False)
    assert RunnerSettings(_env_file=None).capacity == 5
    monkeypatch.setenv("KADAN_RUNNER_CAPACITY", "8")
    assert RunnerSettings(_env_file=None).capacity == 8


@pytest.mark.parametrize(
    "capacity", [True, False, 1.5, 0, -1, "1.5", "true", "0", "-1"]
)
def test_capacity_rejects_invalid_values(capacity):
    with pytest.raises(ValidationError):
        RunnerSettings(capacity=capacity, _env_file=None)


def test_idle_assignments_consume_slots_without_execution():
    async def scenario():
        boundary = Boundary([f"agent-{index}" for index in range(5)])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        await runner.reconcile()
        assert runner.work == {}
        assert boundary.started == []
        assert boundary.calls[0][3]["json"]["capacity"] == 5

    asyncio.run(scenario())


def test_assigned_keys_run_concurrently_with_one_task_each():
    async def scenario():
        first, second, other, excess = (
            make_run("a"),
            make_run("a"),
            make_run("b"),
            make_run("excess"),
        )
        boundary = Boundary(["a", "b"], [first, second, other, excess])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        try:
            await runner.reconcile()
            await asyncio.sleep(0)
            assert set(boundary.started) == {first.id, other.id}
            await runner.reconcile()
            await asyncio.sleep(0)
            assert len(boundary.started) == 2
        finally:
            await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["cancelled", "reassigned", "foreign_owner"])
def test_lost_or_cancelled_assignment_stops_execution(reason):
    async def scenario():
        run = make_run()
        boundary = Boundary(["agent"], [run])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        await runner.reconcile()
        await asyncio.sleep(0)
        if reason == "reassigned":
            boundary.keys = []
        elif reason == "foreign_owner":
            boundary.values = [
                run.model_copy(
                    update={
                        "status": "running",
                        "owner_id": uuid4(),
                        "lease_expires_at": datetime.now(UTC) + timedelta(seconds=60),
                    }
                )
            ]
        else:
            boundary.values = [run.model_copy(update={"status": "cancelled"})]
        await runner.reconcile()
        assert boundary.cancelled == [run.id]
        assert runner.work == {}

    asyncio.run(scenario())


def test_completed_task_releases_key_for_next_durable_run():
    async def scenario():
        first, next_run = make_run(), make_run()
        boundary = Boundary(["agent"], [first, next_run])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        await runner.reconcile()
        await asyncio.sleep(0)
        boundary.values = [first.model_copy(update={"status": "completed"}), next_run]
        boundary.release.set()
        await asyncio.sleep(0)
        await runner.reconcile()
        await asyncio.sleep(0)
        assert boundary.started == [first.id, next_run.id]
        await runner.close()

    asyncio.run(scenario())


def test_restored_queued_conversation_waits_for_current_work_without_duplication():
    async def scenario():
        older, current = make_run(), make_run()
        boundary = Boundary(["agent"], [current])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        try:
            # Storage excludes the older run while its conversation is in trash.
            await runner.reconcile()
            await asyncio.sleep(0)
            assert boundary.started == [current.id]
            boundary.values = [older, current]
            await runner.reconcile()
            await asyncio.sleep(0)
            assert boundary.started == [current.id]
            boundary.release.set()
            await asyncio.sleep(0)
            boundary.values = [older]
            await runner.reconcile()
            await asyncio.sleep(0)
            assert boundary.started == [current.id, older.id]
        finally:
            await runner.close()

    asyncio.run(scenario())


def test_unavailable_running_conversation_stops_local_task_before_current_work():
    async def scenario():
        older, current = make_run(), make_run()
        boundary = Boundary(["agent"], [older, current])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        try:
            await runner.reconcile()
            await asyncio.sleep(0)
            assert boundary.started == [older.id]
            boundary.values = [current]
            await runner.reconcile()
            assert boundary.cancelled == [older.id]
            await asyncio.sleep(0)
            assert boundary.started == [older.id, current.id]
            assert not any(path.endswith("/cancel") for _, _, path, _ in boundary.calls)
            restored = older.model_copy(
                update={
                    "status": "running",
                    "owner_id": boundary.owner,
                    "lease_expires_at": datetime.now(UTC) + timedelta(seconds=60),
                }
            )
            boundary.release.set()
            await asyncio.sleep(0)
            boundary.values = [restored]
            await runner.reconcile()
            assert runner.work == {}
            assert boundary.started == [older.id, current.id]
            boundary.values = [
                restored.model_copy(
                    update={
                        "lease_expires_at": datetime.now(UTC) - timedelta(seconds=1)
                    }
                )
            ]
            await runner.reconcile()
            await asyncio.sleep(0)
            assert boundary.started == [older.id, current.id, older.id]
        finally:
            await runner.close()

    asyncio.run(scenario())


def test_duplicate_runner_ownership_exits_and_cancels_work():
    async def scenario():
        run = make_run()
        boundary = Boundary(["agent"], [run])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        await runner.reconcile()
        await asyncio.sleep(0)
        boundary.error = ServiceError("Ownership lost", 409)
        with pytest.raises(ServiceError):
            await runner.run(asyncio.Event())
        assert boundary.cancelled == [run.id]
        assert runner.work == {}

    asyncio.run(scenario())


def test_transport_failure_cancels_work_before_retry(monkeypatch):
    async def scenario():
        run = make_run()
        boundary = Boundary(["agent"], [run])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        await runner.reconcile()
        await asyncio.sleep(0)
        boundary.error = ServiceError("Unavailable", 503)
        stop = asyncio.Event()
        original_request = boundary.json_request
        retries = []

        async def request_after_failure(service, method, path, **kwargs):
            if boundary.error:
                error, boundary.error = boundary.error, None
                raise error
            if method == "PUT":
                assert boundary.cancelled == [run.id]
                assert runner.work == {}
                retries.append(path)
                stop.set()
            return await original_request(service, method, path, **kwargs)

        monkeypatch.setattr(boundary, "json_request", request_after_failure)
        monkeypatch.setattr("kadan.runner.service.POLL_SECONDS", 0.001)
        await runner.run(stop)
        assert retries == ["/api/runners/runner-1"]
        assert boundary.cancelled == [run.id]
        assert runner.work == {}

    asyncio.run(scenario())


def test_api_run_client_only_persists_enqueue_and_cancellation():
    async def scenario():
        run = make_run()
        calls = []

        async def request(*args, **kwargs):
            calls.append((args, kwargs))
            return run.model_dump(mode="json")

        client = RunClient(SimpleNamespace(json_request=request))
        value = RunInput(
            message_id=run.id,
            content="Hello",
            expected_version=1,
        )
        assert await client.enqueue("agent", run.conversation_id, value) == run
        assert await client.cancel("agent", run.id) == run
        assert [call[0][1] for call in calls] == ["POST", "POST"]
        assert calls[0][1]["json"]["message"]["content"] == "Hello"
        assert calls[1][0][2].endswith(f"/{run.id}/cancel")
        assert not hasattr(client, "wakeup")
        assert not hasattr(client, "process")

    asyncio.run(scenario())


def test_recovery_starts_only_expired_runs():
    async def scenario():
        expired = make_run(
            "expired",
            status="running",
            owner_id=uuid4(),
            lease_expires_at=datetime.now(UTC) - timedelta(seconds=1),
        )
        live = make_run(
            "live",
            status="running",
            owner_id=uuid4(),
            lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
        )
        boundary = Boundary(["expired", "live"], [expired, live])
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        try:
            await runner.reconcile()
            await asyncio.sleep(0)
            assert boundary.started == [expired.id]
        finally:
            await runner.close()

    asyncio.run(scenario())


def test_startup_takes_over_stale_runner_lease_then_fences_later_conflicts():
    async def scenario():
        stale_owner = uuid4()
        current_owner = stale_owner
        calls: list[tuple[str, str, dict | None]] = []

        class _TakeoverBoundary(Boundary):
            async def json_request(self, service, method, path, **kwargs):
                nonlocal current_owner
                calls.append((method, path, kwargs.get("json")))
                if method == "GET" and path == "/api/runners":
                    return [
                        Runner(
                            runner_id="runner-1",
                            worker_id=current_owner,
                            capacity=5,
                            lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
                            agent_keys=[],
                        ).model_dump(mode="json")
                    ]
                if method == "PUT" and path == "/api/runners/runner-1":
                    body = kwargs["json"]
                    expected = body.get("expected_worker_id")
                    if body["worker_id"] != str(current_owner) and expected != str(
                        current_owner
                    ):
                        raise ServiceError(
                            "Runner replacement requires its current worker ID", 409
                        )
                    current_owner = self.owner
                    return Runner(
                        runner_id="runner-1",
                        worker_id=current_owner,
                        capacity=5,
                        lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
                        agent_keys=[],
                    ).model_dump(mode="json")
                if method == "POST" and path == "/api/runners/runner-1/assign":
                    return Runner(
                        runner_id="runner-1",
                        worker_id=current_owner,
                        capacity=5,
                        lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
                        agent_keys=[],
                    ).model_dump(mode="json")
                if path == "/api/agent-runs":
                    return []
                raise AssertionError(f"Unexpected call {method} {path}")

        boundary = _TakeoverBoundary()
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        # Startup takeover succeeds immediately via expected_worker_id.
        await runner.reconcile()
        assert current_owner == boundary.owner
        put_calls = [c for c in calls if c[0] == "PUT"]
        assert len(put_calls) == 2
        assert put_calls[1][2]["expected_worker_id"] == str(stale_owner)

        # Once claimed, a later 409 (another runner fenced us) MUST still raise!
        current_owner = uuid4()
        with pytest.raises(ServiceError) as exc_info:
            await runner.reconcile()
        assert exc_info.value.status == 409

    asyncio.run(scenario())


def test_network_bridge_close_skips_offline_on_crash():
    import httpx

    from kadan.api.config import Settings
    from kadan.api.services import LocalServices
    from kadan.runner.network_bridge import NetworkAgentBridge

    async def scenario():
        seen_paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.path)
            return httpx.Response(200, json={"ok": True})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        remote_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        settings = Settings(
            tsuchi_url="http://127.0.0.1:9000/tsuchi",
            hikari_url="http://127.0.0.1:9000/hikari",
            kadan_server_url="http://server:8000",
            machine_id=str(uuid4()),
            machine_role="remote",
        )
        services = LocalServices(client, settings)
        bridge = NetworkAgentBridge(services, remote_client=remote_client)

        await bridge.close(notify_offline=False)
        assert not any(p.endswith("/link/offline") for p in seen_paths)

        await bridge.close(notify_offline=True)
        assert any(p.endswith("/link/offline") for p in seen_paths)

        await remote_client.aclose()
        await client.aclose()

    asyncio.run(scenario())


def test_reconcile_reuses_cached_assignments_between_fast_polls():
    async def scenario():
        boundary = Boundary(["agent"], [])
        orig_json_request = boundary.json_request
        methods_and_paths: list[tuple[str, str]] = []

        async def recording_request(service, method, path, **kwargs):
            methods_and_paths.append((method, path))
            return await orig_json_request(service, method, path, **kwargs)

        boundary.json_request = recording_request
        runner = AgentRunner(boundary, RunnerSettings(_env_file=None))
        try:
            # First tick populates runner assignment cache.
            await runner.reconcile(refresh_assignments=False)
            assert methods_and_paths == [
                ("PUT", "/api/runners/runner-1"),
                ("POST", "/api/runners/runner-1/assign"),
                ("GET", "/api/agent-runs"),
            ]

            # Immediate fast-poll tick only reads /api/agent-runs (no SQLite writes).
            methods_and_paths.clear()
            await runner.reconcile(refresh_assignments=False)
            assert methods_and_paths == [("GET", "/api/agent-runs")]

            # A queued run for a newly created agent immediately triggers assignment refresh.
            new_run = make_run(key="brand-new")
            boundary.keys = ["agent", "brand-new"]
            boundary.values = [new_run]
            methods_and_paths.clear()
            await runner.reconcile(refresh_assignments=False)
            await asyncio.sleep(0)
            assert ("PUT", "/api/runners/runner-1") in methods_and_paths
            assert ("POST", "/api/runners/runner-1/assign") in methods_and_paths
            assert boundary.started == [new_run.id]
        finally:
            await runner.close()

    asyncio.run(scenario())


def test_agent_runs_fetches_uncompacted_conversation_tail_with_fallback(tmp_path):
    from kadan.api.pydantic_models.resources import (
        Agent,
        Message,
        Resource,
        ResourceKind,
    )
    from kadan.runner.agent_runs import AgentRuns

    instructions = tmp_path / "AGENT.md"
    instructions.write_text("Base instructions.")
    now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    old_msg = Message(
        id=uuid4(), role="user", content="Older compacted turn", created_at=now
    )
    anchor_msg = Message(
        id=uuid4(),
        role="assistant",
        content="Compacted anchor",
        created_at=now + timedelta(minutes=1),
    )
    recent_msg = Message(
        id=uuid4(),
        role="user",
        content="Latest message",
        created_at=now + timedelta(minutes=2),
    )
    conv_id = uuid4()
    full_conv = Resource(
        id=conv_id,
        agent_key="alpha",
        kind=ResourceKind.CONVERSATION,
        title="Chat",
        messages=[old_msg, anchor_msg, recent_msg],
        compacted_summary="Summary of earlier chat",
        compacted_through_message_id=anchor_msg.id,
        version=2,
        created_at=now,
        updated_at=now,
    )
    tail_conv = full_conv.model_copy(update={"messages": [anchor_msg, recent_msg]})
    agent = Agent(key="alpha", name="Alpha", created_at=now)
    resource_calls: list[bool] = []

    class _TailStub:
        client = object()
        settings = SimpleNamespace(
            hikari_url="http://127.0.0.1:8000/hikari",
            agent_instruction_file=str(instructions),
        )

        async def agent(self, key):
            return agent

        async def agent_persona(self, key):
            return None

        async def resource(self, key, rid, *, uncompacted_only=False):
            resource_calls.append(uncompacted_only)
            return tail_conv if uncompacted_only else full_conv

        async def json_request(self, service, method, path, **kwargs):
            return []

    runs = AgentRuns(_TailStub())

    async def scenario():
        # 1. Trigger in uncompacted tail -> single uncompacted_only=True read.
        recent_run = AgentRun(
            id=uuid4(),
            agent_key="alpha",
            conversation_id=conv_id,
            trigger_message_id=recent_msg.id,
            status="queued",
            version=1,
            created_at=now + timedelta(minutes=2),
            updated_at=now + timedelta(minutes=2),
        )
        entries = await runs.context(recent_run, limit=20000)
        assert resource_calls == [True]
        assert entries[-1].content == "Latest message"

        # 2. Trigger predates compaction anchor -> automatically falls back to full read.
        resource_calls.clear()
        old_run = AgentRun(
            id=uuid4(),
            agent_key="alpha",
            conversation_id=conv_id,
            trigger_message_id=old_msg.id,
            status="queued",
            version=1,
            created_at=now,
            updated_at=now,
        )
        old_entries = await runs.context(old_run, limit=20000)
        assert resource_calls == [True, False]
        assert old_entries[-1].content == "Older compacted turn"

    asyncio.run(scenario())


def test_local_services_resource_passes_uncompacted_only_query_param():
    import httpx

    from kadan.api.config import Settings
    from kadan.api.pydantic_models.resources import ResourceKind
    from kadan.api.services import LocalServices

    seen_urls: list[str] = []
    cid = uuid4()
    now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "id": str(cid),
                "agent_key": "alpha",
                "kind": ResourceKind.CONVERSATION.value,
                "title": "Chat",
                "messages": [],
                "version": 1,
                "created_at": now.isoformat(),
                "updated_at": now.isoformat(),
            },
        )

    async def scenario():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        services = LocalServices(
            client,
            Settings(
                tsuchi_url="http://127.0.0.1:9000/tsuchi",
                hikari_url="http://127.0.0.1:9000/hikari",
            ),
        )
        await services.resource("alpha", cid)
        await services.resource("alpha", cid, uncompacted_only=True)
        await client.aclose()
        assert "uncompacted_only" not in seen_urls[0]
        assert seen_urls[1].endswith("?uncompacted_only=true")

    asyncio.run(scenario())

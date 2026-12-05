"""Pure unit tests for the federated multi-computer Kadan model pool,
worker-first inference routing, streaming outbound relay, local fallback,
and per-subagent model selection.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx

from kadan.api.config import Settings
from kadan.api.model_pool import FederatedModelPool, extract_ready_llm_models
from kadan.api.network_agent_broker import NetworkAgentBroker
from kadan.api.pydantic_models.network_agents import (
    FederatedModelEntry,
    NetworkAgentUpsert,
    NetworkModelPoolSnapshot,
)
from kadan.api.server import create_app
from kadan.api.services import LocalServices
from kadan.runner.network_bridge import NetworkAgentBridge
from kadan.work.contract import SessionConfig
from kadan.work.inkling_adapter import KadanHarnessAdapter, KadanHarnessSession


def _hikari_models_payload(
    *,
    selected: str,
    models: list[dict],
    recommended_parallel_slots: int = 1,
    max_concurrent_llm_slots: int = 2,
) -> dict:
    return {
        "selected_model_id": selected,
        "recommended_parallel_slots": recommended_parallel_slots,
        "max_concurrent_llm_slots": max_concurrent_llm_slots,
        "models": models,
    }


def _model_row(
    model_id: str,
    *,
    status: str = "complete",
    inference_available: bool = True,
    context_limit: int = 65536,
) -> dict:
    return {
        "id": model_id,
        "kind": "llm",
        "status": status,
        "inference_available": inference_available,
        "context_limit": context_limit,
        "architecture_context_limit": 131072,
    }


def _sse_reply(content: str, *, tool_calls: list[dict] | None = None) -> bytes:
    delta: dict = {"content": content}
    if tool_calls:
        delta["tool_calls"] = tool_calls
    frame = {
        "id": "chatcmpl-test",
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
    }
    return f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n".encode()


def _make_services(
    handler,
    *,
    kadan_server_url: str | None = None,
    local_api_url: str | None = None,
    local_host_auth_token: str | None = None,
    local_work_dir: str | None = None,
    offline_mode: bool = False,
    machine_id: str | None = None,
    machine_role: str = "host",
) -> LocalServices:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = Settings(
        tsuchi_url="http://tsuchi",
        hikari_url="http://hikari",
        kadan_server_url=kadan_server_url,
        local_api_url=local_api_url,
        local_host_auth_token=local_host_auth_token,
        local_work_dir=local_work_dir,
        offline_mode=offline_mode,
        machine_id=machine_id,
        machine_role=machine_role,  # type: ignore[arg-type]
    )
    return LocalServices(client, settings)


def test_pool_aggregates_host_and_remote_models_and_removes_on_offline() -> None:
    async def _run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json=_hikari_models_payload(
                        selected="inkling-2-mini-iq4-nl",
                        models=[
                            _model_row("inkling-2-mini-iq4-nl", context_limit=32768)
                        ],
                        recommended_parallel_slots=2,
                        max_concurrent_llm_slots=3,
                    ),
                )
            return httpx.Response(404)

        services = _make_services(handler)
        broker = services.network_agent_broker
        pool = FederatedModelPool()
        omarchy_id = uuid4()
        broker.register_listener(omarchy_id, ttl=60.0)

        qwen_entries, sel, rec, max_s = extract_ready_llm_models(
            _hikari_models_payload(
                selected="qwen4-35b-q4-engram-q8",
                models=[_model_row("qwen4-35b-q4-engram-q8", context_limit=65536)],
                recommended_parallel_slots=1,
                max_concurrent_llm_slots=2,
            )
        )
        assert sel == "qwen4-35b-q4-engram-q8"
        assert rec == 1
        assert max_s == 2

        pool.upsert_remote(
            omarchy_id,
            NetworkAgentUpsert(
                computer_name="omarchy",
                role="remote",
                agent_enabled=True,
                online=True,
                model_readiness="ready",
                llm_models=qwen_entries,
                selected_model_id=sel,
                recommended_parallel_slots=rec,
                max_concurrent_llm_slots=max_s,
            ),
        )

        snap = await pool.snapshot(services, broker=broker)
        assert snap.total_workers == 2
        assert snap.total_recommended_parallel_slots == 3
        assert snap.default_model_id == "inkling-2-mini-iq4-nl"
        assert [m.id for m in snap.models] == [
            "inkling-2-mini-iq4-nl",
            "qwen4-35b-q4-engram-q8",
        ]
        assert snap.models[0].label == "Inkling 2 Mini"
        assert snap.models[1].label == "Qwen 4 35B"
        assert snap.models[1].options["reasoning_effort"] == [
            "none",
            "low",
            "high",
            "xhigh",
        ]

        # Removing the remote computer marks Qwen offline/unavailable while keeping Inkling online.
        pool.remove_remote(omarchy_id)
        snap2 = await pool.snapshot(services, broker=broker)
        assert snap2.total_workers == 1
        assert snap2.default_model_id == "inkling-2-mini-iq4-nl"
        by_id2 = {m.id: m for m in snap2.models}
        assert by_id2["inkling-2-mini-iq4-nl"].available is True
        assert by_id2["qwen4-35b-q4-engram-q8"].available is False
        assert by_id2["qwen4-35b-q4-engram-q8"].unavailable_reason == "Offline"
        await services.client.aclose()

    asyncio.run(_run())


def test_worker_first_routing_splits_across_idle_workers_then_by_subagent_load_and_affinity() -> (
    None
):
    async def _run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json=_hikari_models_payload(
                        selected="inkling-2-mini-iq4-nl",
                        models=[_model_row("inkling-2-mini-iq4-nl")],
                        recommended_parallel_slots=2,
                        max_concurrent_llm_slots=3,
                    ),
                )
            return httpx.Response(404)

        services = _make_services(handler)
        broker = services.network_agent_broker
        pool = FederatedModelPool()
        remote_id = uuid4()
        broker.register_listener(remote_id, ttl=60.0)
        pool.upsert_remote(
            remote_id,
            NetworkAgentUpsert(
                computer_name="gpu-box-2",
                role="remote",
                agent_enabled=True,
                online=True,
                model_readiness="ready",
                llm_models=[
                    FederatedModelEntry(
                        id="inkling-2-mini-iq4-nl",
                        label="Inkling 2 Mini",
                        recommended_parallel_slots=2,
                        max_concurrent_llm_slots=3,
                    )
                ],
                selected_model_id="inkling-2-mini-iq4-nl",
                recommended_parallel_slots=2,
                max_concurrent_llm_slots=3,
            ),
        )

        # First idle pick chooses host (zero relay hop tie-break).
        first = await pool.select_worker(
            services, "inkling-2-mini-iq4-nl", affinity_key="sess-a", broker=broker
        )
        assert first is not None
        w1, _ = first
        assert w1.role == "host"

        # While w1 is leased (in-flight=1), a second concurrent request MUST split
        # to the idle remote worker first rather than piling onto w1.
        async with pool.lease(w1, affinity_key="sess-a"):
            second = await pool.select_worker(
                services, "inkling-2-mini-iq4-nl", affinity_key="sess-a", broker=broker
            )
            assert second is not None
            w2, _ = second
            assert w2.machine_id == remote_id

            # When both are busy (1/2 load each), affinity_key breaks ties cleanly.
            async with pool.lease(w2, affinity_key="sess-b"):
                third = await pool.select_worker(
                    services,
                    "inkling-2-mini-iq4-nl",
                    affinity_key="sess-b",
                    broker=broker,
                )
                assert third is not None
                assert third[0].machine_id == remote_id

        # Once both are idle again, affinity_key='sess-b' sticks to warm remote_id.
        warm = await pool.select_worker(
            services, "inkling-2-mini-iq4-nl", affinity_key="sess-b", broker=broker
        )
        assert warm is not None
        assert warm[0].machine_id == remote_id
        await services.client.aclose()

    asyncio.run(_run())


def test_heterogeneous_workers_route_each_model_to_matching_computer() -> None:
    async def _run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json=_hikari_models_payload(
                        selected="inkling-2-mini-iq4-nl",
                        models=[_model_row("inkling-2-mini-iq4-nl")],
                    ),
                )
            return httpx.Response(404)

        services = _make_services(handler)
        broker = services.network_agent_broker
        pool = FederatedModelPool()
        omarchy_id = uuid4()
        broker.register_listener(omarchy_id, ttl=60.0)
        pool.upsert_remote(
            omarchy_id,
            NetworkAgentUpsert(
                computer_name="omarchy",
                role="remote",
                agent_enabled=True,
                online=True,
                model_readiness="ready",
                llm_models=[
                    FederatedModelEntry(
                        id="qwen4-35b-q4-engram-q8",
                        label="Qwen 4 35B",
                        recommended_parallel_slots=1,
                        max_concurrent_llm_slots=2,
                    )
                ],
                selected_model_id="qwen4-35b-q4-engram-q8",
                recommended_parallel_slots=1,
                max_concurrent_llm_slots=2,
            ),
        )

        picked_qwen = await pool.select_worker(
            services, "qwen4-35b-q4-engram-q8", broker=broker
        )
        picked_inkling = await pool.select_worker(
            services, "inkling-2-mini-iq4-nl", broker=broker
        )
        assert picked_qwen is not None and picked_qwen[0].machine_id == omarchy_id
        assert picked_inkling is not None and picked_inkling[0].role == "host"
        await services.client.aclose()

    asyncio.run(_run())


def test_stream_relay_end_to_end_via_broker_and_bridge() -> None:
    async def _run() -> None:
        """Verify server -> broker stream relay -> remote NetworkAgentBridge -> local Hikari SSE."""
        remote_id = uuid4()
        server_app = create_app(
            Settings(
                tsuchi_url="http://tsuchi",
                hikari_url="http://host-hikari",
                machine_id=str(uuid4()),
                machine_role="host",
            )
        )

        received_local_bodies: list[dict] = []

        def local_hikari_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/hikari/v1/chat/completions":
                received_local_bodies.append(json.loads(request.content))
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_reply("Hello from omarchy Qwen 4!"),
                )
            return httpx.Response(404)

        async with server_app.router.lifespan_context(server_app):
            # Stub host Hikari (Inkling) on server_app.state.services.
            def host_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/models":
                    return httpx.Response(
                        200,
                        json=_hikari_models_payload(
                            selected="inkling-2-mini-iq4-nl",
                            models=[_model_row("inkling-2-mini-iq4-nl")],
                        ),
                    )
                return httpx.Response(404)

            await server_app.state.services.client.aclose()
            server_app.state.services.client = httpx.AsyncClient(
                transport=httpx.MockTransport(host_handler)
            )

            # Register omarchy (Qwen 4 35B) in server's model pool + listener.
            server_app.state.services.network_agent_broker.register_listener(
                remote_id, ttl=60.0
            )
            server_app.state.services.model_pool.upsert_remote(
                remote_id,
                NetworkAgentUpsert(
                    computer_name="omarchy",
                    role="remote",
                    agent_enabled=True,
                    online=True,
                    model_readiness="ready",
                    llm_models=[
                        FederatedModelEntry(
                            id="qwen4-35b-q4-engram-q8",
                            label="Qwen 4 35B",
                            recommended_parallel_slots=1,
                            max_concurrent_llm_slots=2,
                        )
                    ],
                    selected_model_id="qwen4-35b-q4-engram-q8",
                    recommended_parallel_slots=1,
                    max_concurrent_llm_slots=2,
                ),
            )

            # Build a client talking to server_app ASGI directly (loopback).
            asgi_transport = httpx.ASGITransport(
                app=server_app, client=("127.0.0.1", 12345)
            )
            async with (
                httpx.AsyncClient(
                    transport=asgi_transport, base_url="http://127.0.0.1"
                ) as server_client,
                httpx.AsyncClient(
                    transport=httpx.MockTransport(local_hikari_handler),
                    base_url="http://127.0.0.1:9000",
                ) as local_relay_client,
            ):
                # Confirm GET /api/network/models exposes both models.
                models_resp = await server_client.get("/api/network/models")
                assert models_resp.status_code == 200
                snap = NetworkModelPoolSnapshot.model_validate(models_resp.json())
                assert {m.id for m in snap.models} == {
                    "inkling-2-mini-iq4-nl",
                    "qwen4-35b-q4-engram-q8",
                }

                # Bridge on remote machine handles the streamed relay request.
                remote_services = _make_services(
                    lambda _req: httpx.Response(200, json={}),
                    kadan_server_url="http://127.0.0.1",
                    local_api_url="http://127.0.0.1:9000",
                    machine_id=str(remote_id),
                    machine_role="remote",
                )
                # Server router URL prefix is /api/... directly when mounted without /kadan.
                bridge = NetworkAgentBridge(
                    remote_services,
                    remote_client=server_client,
                    local_relay_client=local_relay_client,
                )
                bridge._remote_base_url = lambda: "http://127.0.0.1"  # type: ignore[method-assign]

                async def _pump_remote() -> None:
                    broker: NetworkAgentBroker = (
                        server_app.state.services.network_agent_broker
                    )
                    for _ in range(40):
                        relays = broker.drain_pending_relays(remote_id)
                        if relays:
                            await bridge._handle_stream_relay_request(relays[0])
                            return
                        await asyncio.sleep(0.01)

                pump_task = asyncio.create_task(_pump_remote())
                resp = await server_client.post(
                    "/api/network/inference/chat/completions",
                    json={
                        "model": "qwen4-35b-q4-engram-q8",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    },
                    headers={"X-Kadan-Session-Affinity": "thread-1"},
                )
                await pump_task

                assert resp.status_code == 200
                assert resp.headers.get("x-kadan-worker-name") == "omarchy"
                assert resp.headers.get("x-kadan-worker-role") == "remote"
                assert "Hello from omarchy Qwen 4!" in resp.text
                assert len(received_local_bodies) == 1
                assert received_local_bodies[0]["model"] == "qwen4-35b-q4-engram-q8"
                assert (
                    server_app.state.services.model_pool.in_flight_count(remote_id) == 0
                )
                await remote_services.client.aclose()

    asyncio.run(_run())


def test_kadan_harness_availability_prefers_server_pool_and_falls_back_to_local() -> (
    None
):
    async def _run() -> None:
        server_up = True

        def handler(request: httpx.Request) -> httpx.Response:
            if (
                request.url.host == "server"
                and request.url.path == "/kadan/api/network/models"
            ):
                if not server_up:
                    raise httpx.ConnectError("server offline")
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "id": "inkling-2-mini-iq4-nl",
                                "label": "Inkling 2 Mini",
                                "context_limit": 32768,
                                "architecture_context_limit": 65536,
                                "options": {
                                    "reasoning_effort": [
                                        "minimal",
                                        "low",
                                        "medium",
                                        "high",
                                        "xhigh",
                                    ]
                                },
                                "default_options": {"reasoning_effort": "high"},
                                "worker_count": 1,
                                "recommended_parallel_slots": 2,
                                "worker_names": ["Ai's Computer"],
                            },
                            {
                                "id": "qwen4-35b-q4-engram-q8",
                                "label": "Qwen 4 35B",
                                "context_limit": 65536,
                                "architecture_context_limit": 131072,
                                "options": {
                                    "reasoning_effort": ["none", "low", "high", "xhigh"]
                                },
                                "default_options": {"reasoning_effort": "high"},
                                "worker_count": 1,
                                "recommended_parallel_slots": 1,
                                "worker_names": ["omarchy"],
                            },
                        ],
                        "default_model_id": "inkling-2-mini-iq4-nl",
                        "total_recommended_parallel_slots": 3,
                        "total_workers": 2,
                    },
                )
            if (
                request.url.host == "127.0.0.1"
                and request.url.path == "/hikari/v1/models"
            ):
                return httpx.Response(
                    200,
                    json=_hikari_models_payload(
                        selected="qwen4-35b-q4-engram-q8",
                        models=[_model_row("qwen4-35b-q4-engram-q8")],
                    ),
                )
            return httpx.Response(404)

        services = _make_services(
            handler,
            kadan_server_url="http://server/kadan",
            local_api_url="http://127.0.0.1:9000",
            local_host_auth_token="local-secret",
        )
        adapter = KadanHarnessAdapter()

        # Server online: returns ONE Kadan harness with BOTH models.
        avail = await adapter.check_availability(services)
        assert avail.harness_id == "kadan"
        assert avail.display_name == "Kadan"
        assert avail.auth.status == "ready"
        assert [m.id for m in avail.models] == [
            "inkling-2-mini-iq4-nl",
            "qwen4-35b-q4-engram-q8",
        ]

        # Server offline: falls back to local loopback Hikari model (Qwen 4 35B) as selectable,
        # while keeping previously seen server-only Inkling 2 Mini greyed out (available=False).
        server_up = False
        fallback_avail = await adapter.check_availability(services)
        assert fallback_avail.harness_id == "kadan"
        assert fallback_avail.auth.status == "ready"
        assert fallback_avail.default_model == "qwen4-35b-q4-engram-q8"
        assert [m.id for m in fallback_avail.models] == [
            "qwen4-35b-q4-engram-q8",
            "inkling-2-mini-iq4-nl",
        ]
        assert fallback_avail.models[0].available is True
        assert fallback_avail.models[1].available is False
        assert fallback_avail.models[1].unavailable_reason == "Offline"
        await services.client.aclose()

    asyncio.run(_run())


def test_kadan_harness_session_routes_to_server_and_falls_back_to_local_on_outage(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        calls: list[str] = []
        server_up = True

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(f"{request.url.host}{request.url.path}")
            if (
                request.url.host == "server"
                and request.url.path == "/kadan/api/network/models"
            ):
                if not server_up:
                    raise httpx.ConnectError("down")
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "id": "qwen4-35b-q4-engram-q8",
                                "label": "Qwen 4 35B",
                                "context_limit": 65536,
                                "architecture_context_limit": 131072,
                                "options": {
                                    "reasoning_effort": ["none", "low", "high", "xhigh"]
                                },
                                "default_options": {"reasoning_effort": "high"},
                                "worker_count": 1,
                                "recommended_parallel_slots": 2,
                                "worker_names": ["omarchy"],
                            }
                        ],
                        "default_model_id": "qwen4-35b-q4-engram-q8",
                        "total_recommended_parallel_slots": 2,
                        "total_workers": 1,
                    },
                )
            if (
                request.url.host == "server"
                and request.url.path == "/kadan/api/network/inference/chat/completions"
            ):
                if not server_up:
                    raise httpx.ConnectError("down")
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_reply("Routed via Kadan Server"),
                )
            if (
                request.url.host == "127.0.0.1"
                and request.url.path == "/hikari/v1/models"
            ):
                return httpx.Response(
                    200,
                    json=_hikari_models_payload(
                        selected="qwen4-35b-q4-engram-q8",
                        models=[_model_row("qwen4-35b-q4-engram-q8")],
                    ),
                )
            if (
                request.url.host == "127.0.0.1"
                and request.url.path == "/hikari/v1/chat/completions"
            ):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_reply("Fallback local Hikari"),
                )
            return httpx.Response(404)

        services = _make_services(
            handler,
            kadan_server_url="http://server/kadan",
            local_api_url="http://127.0.0.1:9000",
        )
        cfg = SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            model="qwen4-35b-q4-engram-q8",
            model_options={"reasoning_effort": "high"},
        )
        session = KadanHarnessSession(cfg, services, enable_subagents=False)

        events1 = [ev async for ev in session.start_turn("hello")]
        assert any(
            ev.kind == "turn_completed" and "Routed via Kadan Server" in ev.text
            for ev in events1
        )
        assert "server/kadan/api/network/inference/chat/completions" in calls

        # Now take server down mid-session: next turn seamlessly falls back to local Hikari.
        server_up = False
        events2 = [ev async for ev in session.start_turn("still there?")]
        assert any(
            ev.kind == "turn_completed" and "Fallback local Hikari" in ev.text
            for ev in events2
        )
        assert "127.0.0.1/hikari/v1/chat/completions" in calls
        await session.close()
        await services.client.aclose()

    asyncio.run(_run())


def test_run_subagents_supports_per_subagent_model_selection_across_pool(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        seen_requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/kadan/api/network/models":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "id": "qwen4-35b-q4-engram-q8",
                                "label": "Qwen 4 35B",
                                "context_limit": 65536,
                                "architecture_context_limit": 131072,
                                "options": {
                                    "reasoning_effort": ["none", "low", "high", "xhigh"]
                                },
                                "default_options": {"reasoning_effort": "high"},
                                "worker_count": 1,
                                "recommended_parallel_slots": 1,
                                "worker_names": ["omarchy"],
                            },
                            {
                                "id": "inkling-2-mini-iq4-nl",
                                "label": "Inkling 2 Mini",
                                "context_limit": 32768,
                                "architecture_context_limit": 65536,
                                "options": {
                                    "reasoning_effort": [
                                        "minimal",
                                        "low",
                                        "medium",
                                        "high",
                                        "xhigh",
                                    ]
                                },
                                "default_options": {"reasoning_effort": "high"},
                                "worker_count": 1,
                                "recommended_parallel_slots": 2,
                                "worker_names": ["Ai's Computer"],
                            },
                        ],
                        "default_model_id": "qwen4-35b-q4-engram-q8",
                        "total_recommended_parallel_slots": 3,
                        "total_workers": 2,
                    },
                )
            if request.url.path == "/kadan/api/network/inference/chat/completions":
                body = json.loads(request.content)
                seen_requests.append(body)
                conv_id = str(body.get("conversation_id") or "")
                if ":sub:" not in conv_id and len(seen_requests) == 1:
                    # Coordinator spawns 2 parallel helpers on different models!
                    args = {
                        "tasks": [
                            {
                                "id": "scan",
                                "role": "researcher",
                                "model": "inkling-2-mini-iq4-nl",
                                "task": "Inspect the repo quickly.",
                            },
                            {
                                "id": "impl",
                                "role": "coder",
                                "model": "qwen4-35b-q4-engram-q8",
                                "owned_paths": ["app.py"],
                                "task": "Draft app.py changes.",
                            },
                        ]
                    }
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=_sse_reply(
                            "",
                            tool_calls=[
                                {
                                    "index": 0,
                                    "id": "call-sub-1",
                                    "type": "function",
                                    "function": {
                                        "name": "run_subagents",
                                        "arguments": json.dumps(args),
                                    },
                                }
                            ],
                        ),
                    )
                if ":sub:scan" in conv_id:
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=_sse_reply("Inkling scan complete."),
                    )
                if ":sub:impl" in conv_id:
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=_sse_reply("Qwen implementation complete."),
                    )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_reply("Coordinator merged both helper results."),
                )
            return httpx.Response(404)

        services = _make_services(handler, kadan_server_url="http://server/kadan")
        cfg = SessionConfig(
            thread_id=uuid4(),
            working_dir=str(tmp_path),
            model="qwen4-35b-q4-engram-q8",
            model_options={"reasoning_effort": "high"},
        )
        session = KadanHarnessSession(cfg, services)
        events = [
            ev async for ev in session.start_turn("Split this across both models")
        ]

        assert session._pool.max_parallel == 3
        sub_reqs = {
            str(r.get("conversation_id", "")).split(":sub:")[-1]: r
            for r in seen_requests
            if ":sub:" in str(r.get("conversation_id", ""))
        }
        assert sub_reqs["scan"]["model"] == "inkling-2-mini-iq4-nl"
        assert sub_reqs["scan"]["temperature"] == 1.0  # Inkling sampling
        assert sub_reqs["impl"]["model"] == "qwen4-35b-q4-engram-q8"
        assert sub_reqs["impl"]["temperature"] == 0.6  # Qwen 4 coding sampling
        assert "weight_variant" not in sub_reqs["impl"]

        # Subagent status events report each helper's model.
        sub_status_models = {
            ev.raw["subagent"]["id"]: ev.raw["subagent"].get("model")
            for ev in events
            if ev.kind == "status" and isinstance(ev.raw.get("subagent"), dict)
        }
        assert sub_status_models["scan"] == "inkling-2-mini-iq4-nl"
        assert sub_status_models["impl"] == "qwen4-35b-q4-engram-q8"
        await session.close()
        await services.client.aclose()

    asyncio.run(_run())


def test_work_device_bearer_token_can_read_network_models_and_route_inference() -> None:
    """Remote computer `work_device` bearer token must not get 403 on pool/router routes."""

    async def _run() -> None:
        from kadan.api.owner_auth import hash_owner_session_token

        device_token = "kdn_own_test_remote_device_token_123456"
        device_hash = hash_owner_session_token(device_token)
        remote_machine_id = uuid4()

        server_app = create_app(
            Settings(
                tsuchi_url="http://tsuchi",
                hikari_url="http://host-hikari",
                machine_id=str(uuid4()),
                machine_role="host",
            )
        )

        def backend_handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "tsuchi":
                if request.url.path == "/api/owner-auth/status":
                    return httpx.Response(
                        200,
                        json={"configured": True, "password_updated_at": None},
                    )
                if request.url.path == "/api/owner-auth/sessions/resolve":
                    body = json.loads(request.content)
                    if body.get("token_hash") == device_hash:
                        return httpx.Response(
                            200,
                            json={
                                "id": str(uuid4()),
                                "kind": "work_device",
                                "machine_id": str(remote_machine_id),
                                "label": "omarchy",
                                "revoked_at": None,
                            },
                        )
                    return httpx.Response(404)
            if request.url.host == "host-hikari":
                if request.url.path == "/v1/models":
                    return httpx.Response(
                        200,
                        json=_hikari_models_payload(
                            selected="inkling-2-mini-iq4-nl",
                            models=[_model_row("inkling-2-mini-iq4-nl")],
                        ),
                    )
                if request.url.path == "/v1/chat/completions":
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=_sse_reply("Served with device token!"),
                    )
            return httpx.Response(404)

        async with server_app.router.lifespan_context(server_app):
            await server_app.state.services.client.aclose()
            server_app.state.services.client = httpx.AsyncClient(
                transport=httpx.MockTransport(backend_handler)
            )
            # Non-loopback client IP forces real owner/device-token authentication.
            asgi_transport = httpx.ASGITransport(
                app=server_app, client=("192.168.0.14", 54321)
            )
            async with httpx.AsyncClient(
                transport=asgi_transport, base_url="http://192.168.0.19:8000"
            ) as remote_client:
                # Unauthenticated remote caller is rejected with 401.
                unauth = await remote_client.get("/api/network/models")
                assert unauth.status_code == 401

                # Authenticated work_device bearer token succeeds (200, NOT 403!).
                headers = {"Authorization": f"Bearer {device_token}"}
                models_resp = await remote_client.get(
                    "/api/network/models", headers=headers
                )
                assert models_resp.status_code == 200
                snap = NetworkModelPoolSnapshot.model_validate(models_resp.json())
                assert [m.id for m in snap.models] == ["inkling-2-mini-iq4-nl"]

                infer_resp = await remote_client.post(
                    "/api/network/inference/chat/completions",
                    headers=headers,
                    json={
                        "model": "inkling-2-mini-iq4-nl",
                        "messages": [{"role": "user", "content": "ping"}],
                        "stream": True,
                    },
                )
                assert infer_resp.status_code == 200
                assert "Served with device token!" in infer_resp.text

    asyncio.run(_run())


def test_local_qwen4_merged_when_server_pool_missing_it_and_no_inkling_fallback_when_offline(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        server_up = True
        local_hikari_up = True

        def handler(request: httpx.Request) -> httpx.Response:
            if (
                request.url.host == "server"
                and request.url.path == "/kadan/api/network/models"
            ):
                if not server_up:
                    raise httpx.ConnectError("server down")
                # Server only knows about Inkling 2 Mini right after restart.
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "id": "inkling-2-mini-iq4-nl",
                                "label": "Inkling 2 Mini",
                                "context_limit": 131072,
                                "architecture_context_limit": 1048576,
                                "options": {
                                    "reasoning_effort": [
                                        "minimal",
                                        "low",
                                        "medium",
                                        "high",
                                        "xhigh",
                                    ]
                                },
                                "default_options": {"reasoning_effort": "high"},
                                "worker_count": 1,
                                "recommended_parallel_slots": 3,
                                "worker_names": ["Ai's Computer"],
                                "available": True,
                            }
                        ],
                        "default_model_id": "inkling-2-mini-iq4-nl",
                        "total_recommended_parallel_slots": 3,
                        "total_workers": 1,
                    },
                )
            if (
                request.url.host == "127.0.0.1"
                and request.url.path == "/hikari/v1/models"
            ):
                if not local_hikari_up:
                    raise httpx.ConnectError("local hikari starting")
                return httpx.Response(
                    200,
                    json=_hikari_models_payload(
                        selected="qwen4-35b-q4-engram-q8",
                        models=[_model_row("qwen4-35b-q4-engram-q8")],
                    ),
                )
            return httpx.Response(404)

        work_dir = tmp_path / "work-local"
        services = _make_services(
            handler,
            kadan_server_url="http://server/kadan",
            local_api_url="http://127.0.0.1:9000",
            local_host_auth_token="local-secret",
            local_work_dir=str(work_dir),
        )
        adapter = KadanHarnessAdapter()

        # 1. Server online without remote heartbeat yet: local Qwen 4 is still merged in.
        online = await adapter.check_availability(services)
        assert online.auth.status == "ready"
        assert [m.id for m in online.models] == [
            "inkling-2-mini-iq4-nl",
            "qwen4-35b-q4-engram-q8",
        ]
        assert all(m.available for m in online.models)
        assert (work_dir / "kadan-local-model.json").is_file()

        # 2. Server goes down while local Qwen 4 is running: Qwen 4 selectable, Inkling greyed out.
        server_up = False
        offline = await adapter.check_availability(services)
        assert offline.auth.status == "ready"
        assert offline.default_model == "qwen4-35b-q4-engram-q8"
        assert [(m.id, m.available, m.unavailable_reason) for m in offline.models] == [
            ("qwen4-35b-q4-engram-q8", True, None),
            ("inkling-2-mini-iq4-nl", False, "Offline"),
        ]

        # 3. Both server and local Hikari temporarily unreachable: remembers Qwen 4 (Offline),
        # never falls back to pretending Inkling 2 Mini is selectable.
        local_hikari_up = False
        starting = await adapter.check_availability(services)
        assert starting.auth.status == "not_connected"
        assert starting.default_model == "qwen4-35b-q4-engram-q8"
        assert [(m.id, m.available, m.unavailable_reason) for m in starting.models] == [
            ("qwen4-35b-q4-engram-q8", False, "Offline"),
            ("inkling-2-mini-iq4-nl", False, "Offline"),
        ]
        await services.client.aclose()

    asyncio.run(_run())


def test_offline_list_machines_refreshes_local_kadan_harness(tmp_path: Path) -> None:
    from kadan.work.contract import (
        HarnessAuthStatus,
        HarnessAvailability,
        HarnessModelInfo,
    )
    from kadan.work.registry import HarnessRegistry

    machine_id = uuid4()

    class _FakeKadanAdapter:
        harness_id = "kadan"

        async def check_availability(self, services) -> HarnessAvailability:
            return HarnessAvailability(
                harness_id="kadan",
                display_name="Kadan",
                description="Kadan Server model.",
                installed=True,
                binary_path="hikari-worker-llm",
                auth=HarnessAuthStatus(
                    status="ready",
                    login_method="local",
                    account_label="Kadan Server",
                    message="Ready on Kadan Server.",
                ),
                models=[
                    HarnessModelInfo(
                        id="qwen4-35b-q4-engram-q8",
                        label="Qwen 4 35B",
                        description="Kadan Server coding model.",
                        available=True,
                    ),
                    HarnessModelInfo(
                        id="inkling-2-mini-iq4-nl",
                        label="Inkling 2 Mini",
                        description="Kadan Server coding model.",
                        available=False,
                        unavailable_reason="Offline",
                    ),
                ],
                default_model="qwen4-35b-q4-engram-q8",
                supports_steer=True,
                supports_resume=True,
                supports_approvals=True,
                supports_questions=True,
                supports_images=True,
            )

    async def _run() -> None:
        # Local SQLite mirror still holds stale server-online harnesses where Inkling 2 Mini was available.
        stale_machine = {
            "id": str(machine_id),
            "display_name": "omarchy",
            "role": "remote",
            "os": "linux",
            "hostname": "omarchy",
            "app_version": "0.1.0",
            "status": "online",
            "online": True,
            "last_seen_at": "2026-12-04T20:00:00Z",
            "created_at": "2026-12-04T19:00:00Z",
            "updated_at": "2026-12-04T20:00:00Z",
            "version": 1,
            "harnesses": [
                {
                    "id": "kadan",
                    "display_name": "Kadan",
                    "description": "Kadan Server model.",
                    "installed": True,
                    "auth_source": "server",
                    "auth": {
                        "status": "ready",
                        "login_method": "local",
                        "message": "Ready on Kadan Server.",
                    },
                    "models": [
                        {
                            "id": "inkling-2-mini-iq4-nl",
                            "label": "Inkling 2 Mini",
                            "description": "Kadan Server coding model.",
                            "options": {},
                            "default_options": {},
                            "available": True,
                        }
                    ],
                    "default_model": "inkling-2-mini-iq4-nl",
                }
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/work/machines":
                return httpx.Response(200, json=[stale_machine])
            return httpx.Response(404)

        services = _make_services(
            handler,
            machine_id=str(machine_id),
            offline_mode=True,
            local_api_url="http://127.0.0.1:9000",
            local_work_dir=str(tmp_path),
        )
        services.work.registry = HarnessRegistry([_FakeKadanAdapter()])  # type: ignore[list-item]
        machines = await services.work.list_machines()
        assert len(machines) == 1
        kadan_harness = next(h for h in machines[0].harnesses if h.id == "kadan")
        assert kadan_harness.default_model == "qwen4-35b-q4-engram-q8"
        assert [
            (m.id, m.available, m.unavailable_reason) for m in kadan_harness.models
        ] == [
            ("qwen4-35b-q4-engram-q8", True, None),
            ("inkling-2-mini-iq4-nl", False, "Offline"),
        ]
        await services.client.aclose()

    asyncio.run(_run())


def test_host_harness_keeps_offline_remote_model_greyed_out_after_disconnect() -> None:
    async def _run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json=_hikari_models_payload(
                        selected="inkling-2-mini-iq4-nl",
                        models=[_model_row("inkling-2-mini-iq4-nl")],
                    ),
                )
            return httpx.Response(404)

        services = _make_services(handler, machine_role="host")
        remote_id = uuid4()
        services.network_agent_broker.register_listener(remote_id)
        services.model_pool.upsert_remote(
            remote_id,
            NetworkAgentUpsert(
                computer_name="omarchy",
                role="remote",
                agent_enabled=True,
                online=True,
                llm_models=[
                    FederatedModelEntry(
                        id="qwen4-35b-q4-engram-q8",
                        label="Qwen 4 35B",
                        status="complete",
                        inference_available=True,
                        recommended_parallel_slots=1,
                        max_concurrent_llm_slots=2,
                    )
                ],
                selected_model_id="qwen4-35b-q4-engram-q8",
                recommended_parallel_slots=1,
                max_concurrent_llm_slots=2,
            ),
        )
        # Disconnect the remote worker (e.g. while restarting).
        services.model_pool.remove_remote(remote_id)
        services.network_agent_broker.disconnect(remote_id, "offline")
        assert not services.model_pool.has_remote_members(
            broker=services.network_agent_broker
        )
        assert services.model_pool.has_known_remote_models()

        avail = await KadanHarnessAdapter().check_availability(services)
        assert avail.auth.status == "ready"
        assert [(m.id, m.available, m.unavailable_reason) for m in avail.models] == [
            ("inkling-2-mini-iq4-nl", True, None),
            ("qwen4-35b-q4-engram-q8", False, "Offline"),
        ]
        await services.client.aclose()

    asyncio.run(_run())

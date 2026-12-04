"""Unit tests for Chat vision attachment hydration and Qwen 4 runner profiles."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
from PIL import Image

from kadan.api.config import ServiceError
from kadan.api.pydantic_models.agent_runs import RunMessage
from kadan.api.pydantic_models.resources import Message, Resource
from kadan.api.services import LocalServices
from kadan.runner.agent_runs import (
    CHAT_DRY_MULTIPLIER,
    CHAT_REASONING_EFFORT,
    CHAT_TEMPERATURE,
    QWEN4_CHAT_REASONING_EFFORT,
    QWEN4_CHAT_TEMPERATURE,
    QWEN4_CHAT_TOP_K,
    QWEN4_CHAT_TOP_P,
    AgentRuns,
)
from kadan.runner.chat_images import (
    MAX_CHAT_IMAGES_PER_CONTEXT,
    load_transcript_image_attachments,
    normalize_chat_image_bytes,
)
from kadan.runner.memory_queue import MemoryQueue, parse_extraction_json
from kadan.runner.transcript import transcript_messages


def _make_image_bytes(fmt: str = "PNG", mode: str = "RGB", size=(16, 16)) -> bytes:
    buf = BytesIO()
    img = Image.new(mode, size, (128, 64, 220, 255) if "A" in mode else (128, 64, 220))
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_normalize_chat_image_bytes_handles_png_jpeg_webp_and_invalid():
    png_raw = _make_image_bytes("PNG")
    jpeg_raw = _make_image_bytes("JPEG")
    webp_raw = _make_image_bytes("WEBP", mode="RGBA")

    png_url = normalize_chat_image_bytes(png_raw)
    jpeg_url = normalize_chat_image_bytes(jpeg_raw)
    webp_url = normalize_chat_image_bytes(webp_raw)

    assert png_url is not None and png_url.startswith("data:image/png;base64,")
    assert jpeg_url is not None and jpeg_url.startswith("data:image/png;base64,")
    assert webp_url is not None and webp_url.startswith("data:image/png;base64,")
    assert normalize_chat_image_bytes(b"") is None
    assert normalize_chat_image_bytes(b"not an image") is None


def test_load_transcript_image_attachments_filters_verifies_caps_and_caches():
    png_raw = _make_image_bytes("PNG")
    png_sha = hashlib.sha256(png_raw).hexdigest()
    good_ids = [uuid4() for _ in range(MAX_CHAT_IMAGES_PER_CONTEXT + 2)]
    pdf_id = uuid4()
    trashed_id = uuid4()
    bad_sha_id = uuid4()
    assistant_img_id = uuid4()

    metas = {
        str(aid): {
            "id": str(aid),
            "agent_key": "yu",
            "is_image": True,
            "size_bytes": len(png_raw),
            "sha256": png_sha,
            "deleted_at": None,
        }
        for aid in (*good_ids, assistant_img_id)
    }
    metas[str(pdf_id)] = {
        "id": str(pdf_id),
        "agent_key": "yu",
        "is_image": False,
        "size_bytes": 120,
        "sha256": "0" * 64,
        "deleted_at": None,
    }
    metas[str(trashed_id)] = {
        "id": str(trashed_id),
        "agent_key": "yu",
        "is_image": True,
        "size_bytes": len(png_raw),
        "sha256": png_sha,
        "deleted_at": datetime.now(UTC).isoformat(),
    }
    metas[str(bad_sha_id)] = {
        "id": str(bad_sha_id),
        "agent_key": "yu",
        "is_image": True,
        "size_bytes": len(png_raw),
        "sha256": "f" * 64,
        "deleted_at": None,
    }

    content_fetches: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        content_fetches.append(str(request.url))
        return httpx.Response(200, content=png_raw)

    async def json_request(service: str, method: str, path: str, **kwargs):
        assert service == "Tsuchi" and method == "GET"
        asset_key = path.rsplit("/", 1)[-1]
        if asset_key not in metas:
            raise ServiceError("Not found", 404)
        return metas[asset_key]

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            services = SimpleNamespace(
                client=client,
                settings=SimpleNamespace(tsuchi_url="http://tsuchi.test"),
                json_request=json_request,
                auth_headers=lambda: {"X-Kadan-Local-Token": "tok"},
            )
            transcript = [
                RunMessage(role="user", content="oldest", attachment_ids=good_ids[:3]),
                RunMessage(
                    role="assistant", content="reply", attachment_ids=[assistant_img_id]
                ),
                RunMessage(
                    role="user",
                    content="mixed",
                    attachment_ids=[pdf_id, trashed_id, bad_sha_id, *good_ids[3:]],
                ),
            ]
            cache: dict = {}
            resolved = await load_transcript_image_attachments(
                services, "yu", transcript, cache=cache
            )
            assert len(resolved) == MAX_CHAT_IMAGES_PER_CONTEXT
            # Newest user message images are prioritized over oldest.
            for newest in good_ids[3:]:
                assert newest in resolved
            assert assistant_img_id not in resolved
            assert pdf_id not in resolved
            assert trashed_id not in resolved
            assert bad_sha_id not in resolved

            # Second call with same cache makes zero extra HTTP fetches.
            before = len(content_fetches)
            resolved_again = await load_transcript_image_attachments(
                services, "yu", transcript, cache=cache
            )
            assert resolved_again == resolved
            assert len(content_fetches) == before

            # Projecting onto LangChain messages embeds image_url on user turns only.
            projected = transcript_messages(transcript, image_data_urls=resolved)
            user_msgs = [m for m in projected if m.type == "human"]
            assert isinstance(user_msgs[-1].content, list)
            assert user_msgs[-1].content[0] == {"type": "text", "text": "mixed"}
            image_parts = [
                p for p in user_msgs[-1].content if p.get("type") == "image_url"
            ]
            assert len(image_parts) == len(good_ids[3:])
            # Assistant message remains plain string even if attachment_ids were set.
            ai_reply = next(
                m for m in projected if m.type == "ai" and m.content == "reply"
            )
            assert isinstance(ai_reply.content, str)

    asyncio.run(scenario())


def test_qwen4_inference_status_never_enables_abliterated_companion():
    async def scenario():
        services = object.__new__(LocalServices)

        async def fake_json_request(service, method, path, **kwargs):
            return {
                "selected_model_id": "qwen4-35b-q4-engram-q4",
                "models": [
                    {
                        "id": "qwen4-35b-q4-engram-q4",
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
            }

        services.json_request = fake_json_request  # type: ignore[method-assign]
        status = await services.inference_status()
        assert status.state == "ready"
        assert status.model_id == "qwen4-35b-q4-engram-q4"
        assert status.abliterated_available is False

    asyncio.run(scenario())


def test_agent_runs_uses_qwen4_sampling_only_for_qwen4_and_preserves_inkling():
    from kadan.api.pydantic_models.agent_runs import AgentRun, RunCall, ToolCommand
    from kadan.runner.tools import TOOLS_BY_NAME

    recorded: list[tuple[str | None, dict]] = []

    class RecordingInference:
        async def call(self, messages, model_id, conversation_key, tools, **kwargs):
            recorded.append((model_id, dict(kwargs)))
            return RunCall(command=ToolCommand(tool="finish"))

    async def scenario():
        services = SimpleNamespace(
            client=None,
            settings=SimpleNamespace(
                hikari_url="http://hikari.test", tsuchi_url="http://tsuchi.test"
            ),
            json_request=AsyncMock(return_value={}),
        )
        runs = AgentRuns(services)
        runs.inference = RecordingInference()
        now = datetime.now(UTC)
        run = AgentRun(
            id=uuid4(),
            agent_key="yu",
            conversation_id=uuid4(),
            status="running",
            owner_id=runs.owner,
            lease_expires_at=now + timedelta(minutes=1),
            version=1,
            created_at=now,
            updated_at=now,
        )

        finish_tools = [TOOLS_BY_NAME["finish"]]
        await runs._infer_once(run, [], "qwen4-35b-q4-engram-q4", finish_tools)
        await runs._infer_once(run, [], "inkling-2-mini-iq4-nl", finish_tools)

        qwen_model, qwen_kwargs = recorded[0]
        inkling_model, inkling_kwargs = recorded[1]

        assert qwen_model == "qwen4-35b-q4-engram-q4"
        assert qwen_kwargs["reasoning_effort"] == QWEN4_CHAT_REASONING_EFFORT
        assert qwen_kwargs["temperature"] == QWEN4_CHAT_TEMPERATURE
        assert qwen_kwargs["top_p"] == QWEN4_CHAT_TOP_P
        assert qwen_kwargs["top_k"] == QWEN4_CHAT_TOP_K
        assert "dry_multiplier" not in qwen_kwargs
        assert "presence_penalty" not in qwen_kwargs

        assert inkling_model == "inkling-2-mini-iq4-nl"
        assert inkling_kwargs["reasoning_effort"] == CHAT_REASONING_EFFORT
        assert inkling_kwargs["temperature"] == CHAT_TEMPERATURE
        assert inkling_kwargs["dry_multiplier"] == CHAT_DRY_MULTIPLIER

    asyncio.run(scenario())


def test_parse_extraction_json_normalizes_qwen_null_and_empty_id_fields():
    payload = parse_extraction_json(
        '{"memories": [{"action": "create", "memory_id": "", "title": "User name", '
        '"markdown": "Andrew", "tags": null}], "persona_markdown": "# Identity\\n- Name: Yu"}'
    )
    assert len(payload.memories) == 1
    assert payload.memories[0].memory_id is None
    assert payload.memories[0].tags == []
    assert payload.persona_markdown == "# Identity\n- Name: Yu"

    empty = parse_extraction_json('{"memories": null, "persona_markdown": null}')
    assert empty.memories == []
    assert empty.persona_markdown is None


def test_memory_queue_qwen4_budget_and_failure_backoff():
    now = datetime.now(UTC)
    conv_id = uuid4()
    msg1_id = uuid4()
    msg2_id = uuid4()
    conversation = Resource(
        id=conv_id,
        agent_key="yu",
        kind="conversation",
        title="Chat",
        version=2,
        created_at=now - timedelta(minutes=5),
        updated_at=now - timedelta(minutes=1),
        messages=[
            Message(
                id=msg1_id,
                role="user",
                content="My name is Andrew",
                created_at=now - timedelta(minutes=2),
            )
        ],
    )

    complete_calls: list[dict] = []

    async def fake_complete_text(messages, model_id, **kwargs):
        complete_calls.append({"model_id": model_id, **kwargs})
        raise ValueError("malformed json")

    fake_inf = SimpleNamespace(
        evaluate_decisions=AsyncMock(
            return_value={
                "should_save_memory": 0.9,
                "is_core_memory": 0.9,
                "should_update_persona": 0.9,
            }
        ),
        complete_text=AsyncMock(side_effect=fake_complete_text),
    )
    services = SimpleNamespace(
        inference_status=AsyncMock(
            return_value=SimpleNamespace(
                state="ready", model_id="qwen4-35b-q4-engram-q4"
            )
        ),
        conversations=SimpleNamespace(all=AsyncMock(return_value=[conversation])),
        agent_persona=AsyncMock(return_value=None),
        list_resource_kinds=AsyncMock(return_value=[]),
        json_request=AsyncMock(return_value=[]),
    )

    async def scenario():
        queue = MemoryQueue(services, agent_keys=lambda: ["yu"], inference=fake_inf)
        queue._has_active_image_jobs = AsyncMock(return_value=False)  # type: ignore[method-assign]

        # First poll attempts extraction with Qwen4 expanded budget and fails -> records backoff.
        await queue.poll_once(now=now)
        assert len(complete_calls) == 1
        assert complete_calls[0]["max_tokens"] == 2048
        assert complete_calls[0]["reasoning_tokens"] == 512

        # Immediate second poll (25s later) is skipped due to backoff.
        await queue.poll_once(now=now + timedelta(seconds=25))
        assert len(complete_calls) == 1

        # Once a new message arrives and settles, backoff resets immediately.
        conversation.messages.append(
            Message(
                id=msg2_id,
                role="user",
                content="Please save it",
                created_at=now + timedelta(seconds=5),
            )
        )
        await queue.poll_once(now=now + timedelta(seconds=35))
        assert len(complete_calls) == 2

    asyncio.run(scenario())

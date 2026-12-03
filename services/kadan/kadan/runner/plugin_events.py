"""Background manager for remote MCP plugin wakes (SEP-3415 subscription renewal & poll watches)."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid5

from ..api.config import ServiceError
from ..api.pydantic_models.mcp import (
    McpServerRecord,
    PluginWatch,
)
from ..api.pydantic_models.routines import (
    ROUTINE_RUN_ORIGIN_CONVERSATION_ID,
    serialize_routine_event_content,
)

if TYPE_CHECKING:
    from ..api.services import LocalServices

logger = logging.getLogger(__name__)
POLL_SECONDS = 5
TERMINAL_STATUSES = frozenset(
    {
        "completed",
        "succeeded",
        "done",
        "failed",
        "error",
        "cancelled",
        "canceled",
        "interrupted",
    }
)


class PluginEvents:
    """Renews SEP-3415 MCP event subscriptions and polls fallback remote MCP plugin watches."""

    def __init__(self, services: LocalServices):
        self.services = services
        self.runner: asyncio.Task | None = None

    def start(self) -> None:
        self.runner = asyncio.create_task(self.run(), name="plugin-events")

    async def close(self) -> None:
        if self.runner:
            self.runner.cancel()
            await asyncio.gather(self.runner, return_exceptions=True)

    async def run(self) -> None:
        while True:
            try:
                await self.poll_once()
            except ServiceError as error:
                logger.warning("Plugin events poll failed: %s", error)
            except Exception:
                logger.exception("Unexpected error in plugin events loop")
            await asyncio.sleep(POLL_SECONDS)

    async def poll_once(self, *, now: datetime | None = None) -> None:
        current = now or datetime.now(UTC)
        await self._renew_due_subscriptions(current)
        await self._poll_fallback_watches()

    async def _renew_due_subscriptions(self, now: datetime) -> None:
        try:
            subs = await self.services.mcp.list_event_subscriptions(status="active")
        except ServiceError as error:
            if error.status == 404:
                return
            raise
        for sub in subs:
            if sub.expires_at <= now:
                try:
                    await self.services.json_request(
                        "Tsuchi",
                        "PUT",
                        f"/api/mcp-event-subscriptions/{sub.id}",
                        json={
                            "status": "expired",
                            "last_error": "Push wake subscription expired.",
                            "set_last_error": True,
                            "expected_version": sub.version,
                        },
                    )
                except ServiceError:
                    pass
                continue
            if sub.refresh_before is not None and sub.refresh_before <= now:
                try:
                    await self.services.mcp.refresh_event_subscription(sub)
                except ServiceError as error:
                    logger.warning(
                        "Could not refresh MCP event subscription %s: %s",
                        sub.id,
                        error,
                    )

    async def _poll_fallback_watches(self) -> None:
        try:
            raw_watches = await self.services.json_request(
                "Tsuchi",
                "GET",
                "/api/plugin-watches",
                params={"status": "watching", "mode": "poll"},
            )
        except ServiceError as error:
            if error.status == 404:
                return
            raise
        watches = [PluginWatch.model_validate(item) for item in raw_watches]
        if not watches:
            return
        servers_by_id: dict[UUID, McpServerRecord] = {
            server.id: server for server in await self.services.mcp.list_servers()
        }
        for watch in watches:
            server = servers_by_id.get(watch.server_id)
            if server is None:
                await self._update_watch(watch, status="dropped")
                continue
            if not server.enabled or server.status != "connected":
                continue
            if not watch.poll_tool:
                continue
            try:
                await self._check_poll_watch(server, watch)
            except ServiceError as error:
                logger.warning(
                    "Could not check plugin watch %s on '%s': %s",
                    watch.id,
                    server.name,
                    error,
                )

    async def _check_poll_watch(
        self, server: McpServerRecord, watch: PluginWatch
    ) -> None:
        assert watch.poll_tool is not None
        res = await self.services.mcp.call_tool(
            server, watch.poll_tool, dict(watch.poll_args)
        )
        if not isinstance(res, dict):
            return
        if "error" in res:
            err_text = str(res["error"]).lower()
            if "not found" in err_text or "404" in err_text:
                await self._update_watch(watch, status="dropped")
            return
        status_val = (
            str(res.get("status") or res.get("state") or res.get("runStatus") or "")
            .strip()
            .lower()
        )
        if status_val not in TERMINAL_STATUSES:
            return
        event_id = uuid5(watch.id, f"poll-done:{status_val}")
        payload = {
            "event_type": watch.event_name or "job_settled",
            "plugin_slug": watch.plugin_slug,
            "server_id": str(watch.server_id),
            "watch_id": str(watch.id),
            "external_ref": watch.external_ref,
            "status": status_val,
            "data": res,
            "metadata": watch.metadata,
        }
        delivered = await self._queue_event(watch, event_id=event_id, payload=payload)
        await self._update_watch(
            watch,
            status="delivered" if delivered else "dropped",
            last_event_id=str(event_id),
        )

    async def _queue_event(
        self, watch: PluginWatch, *, event_id: UUID, payload: dict[str, Any]
    ) -> bool:
        if watch.origin_conversation_id == ROUTINE_RUN_ORIGIN_CONVERSATION_ID:
            try:
                await self.services.json_request(
                    "Tsuchi",
                    "POST",
                    f"/api/agents/{watch.origin_agent_key}/routine-runs/"
                    f"{watch.origin_run_id}/events",
                    json={
                        "id": str(event_id),
                        "idempotency_key": f"plugin:{watch.id}:{event_id}",
                        "kind": "plugin",
                        "content": serialize_routine_event_content(payload),
                        "data": payload,
                    },
                )
                routine_runs = getattr(self.services, "routine_runs", None)
                if routine_runs is not None and hasattr(routine_runs, "wakeup"):
                    routine_runs.wakeup.set()
                return True
            except ServiceError as error:
                if error.status in {404, 409}:
                    return False
                raise
        try:
            await self.services.json_request(
                "Tsuchi",
                "POST",
                f"/api/agents/{watch.origin_agent_key}/resources/"
                f"{watch.origin_conversation_id}/event-runs",
                json={
                    "id": str(event_id),
                    "origin_run_id": str(watch.origin_run_id),
                    "event": {
                        "kind": "plugin",
                        "content": json.dumps(payload, ensure_ascii=False),
                    },
                },
            )
            return True
        except ServiceError as error:
            if error.status == 404 or (
                error.status == 409
                and str(error) == "Restore this item from trash before editing it"
            ):
                return False
            raise

    async def _update_watch(
        self,
        watch: PluginWatch,
        *,
        status: str,
        last_event_id: str | None = None,
    ) -> None:
        await self.services.json_request(
            "Tsuchi",
            "PUT",
            f"/api/plugin-watches/{watch.id}",
            json={
                "status": status,
                "last_event_id": last_event_id,
                "expected_version": watch.version,
            },
        )

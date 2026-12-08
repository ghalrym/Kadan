"""Typed async Tsuchi client for isolated multi-thread Regular Chat storage."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any
from uuid import UUID

import httpx
from pydantic import ValidationError
from pydantic_core import from_json

from .config import ServiceError
from .pydantic_models.assets import Asset
from .pydantic_models.regular_chat import (
    DEFAULT_REGULAR_CHAT_TITLE,
    RegularChatAttachment,
    RegularChatMemoryCursorUpdate,
    RegularChatMessage,
    RegularChatMessageImportRequest,
    RegularChatMessageImportResult,
    RegularChatMessageInput,
    RegularChatMessagesPage,
    RegularChatMessageView,
    RegularChatMessageWriteResult,
    RegularChatThread,
    RegularChatThreadCreate,
    RegularChatThreadPage,
    RegularChatThreadRename,
    RegularChatThreadWriteResult,
)

if TYPE_CHECKING:
    from .services import LocalServices

THREAD_MISSING = "This chat thread no longer exists. Reload your chats."
AUTO_TITLE_RETRY_ATTEMPTS = 3
ATTACHMENT_RESOLVE_CONCURRENCY = 16


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def suggest_fallback_title(text: str, *, max_length: int = 60) -> str:
    """Derive a concise fallback thread title from a first user message."""
    cleaned = _collapse_whitespace(text)
    if not cleaned:
        return DEFAULT_REGULAR_CHAT_TITLE
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 1].rstrip() + "…"


class RegularChatClient:
    """Async HTTP client wrapping Tsuchi's `/api/agents/{key}/regular-chats*` routes."""

    def __init__(self, services: LocalServices):
        self.services = services

    @staticmethod
    def threads_path(key: str, thread_id: UUID | None = None) -> str:
        base = f"/api/agents/{key}/regular-chats"
        return base if thread_id is None else f"{base}/{thread_id}"

    @staticmethod
    def messages_path(key: str, thread_id: UUID) -> str:
        return f"/api/agents/{key}/regular-chats/{thread_id}/messages"

    @staticmethod
    def messages_batch_path(key: str, thread_id: UUID) -> str:
        return f"/api/agents/{key}/regular-chats/{thread_id}/messages/batch"

    @staticmethod
    def memory_cursor_path(key: str, thread_id: UUID) -> str:
        return f"/api/agents/{key}/regular-chats/{thread_id}/memory-cursor"

    async def _tsuchi_json_with_status(
        self,
        method: str,
        path: str,
        *,
        timeout: float = 15,
        **kwargs: Any,
    ) -> tuple[int, Any]:
        """Issue a Tsuchi JSON request while preserving 200 vs 201 status codes."""
        client = getattr(self.services, "client", None)
        if client is None:
            payload = await self.services.json_request(
                "Tsuchi", method, path, timeout=timeout, **kwargs
            )
            default_status = 204 if method.upper() == "DELETE" else 200
            return default_status, payload

        from .services import response_error

        base = self.services.settings.tsuchi_url
        headers = self.services.auth_headers(kwargs.pop("headers", None))
        if headers:
            kwargs["headers"] = headers
        try:
            response = await client.request(
                method,
                base + path,
                timeout=httpx.Timeout(timeout, connect=3),
                **kwargs,
            )
        except httpx.RequestError as error:
            raise ServiceError(
                "Tsuchi is unavailable. Check that its local service is running."
            ) from error
        if not response.is_success:
            raise response_error(response, "Tsuchi")
        if response.status_code == 204:
            return 204, None
        try:
            return response.status_code, from_json(
                response.content, cache_strings="keys"
            )
        except ValueError as error:
            raise ServiceError(
                "Tsuchi returned an invalid response.", 502, "invalid_response"
            ) from error

    @staticmethod
    def _validate_thread(
        raw: Any, key: str, thread_id: UUID | None = None
    ) -> RegularChatThread:
        try:
            thread = RegularChatThread.model_validate(raw)
        except ValidationError as error:
            raise ServiceError(
                "Tsuchi returned an invalid regular chat thread.",
                502,
                "invalid_response",
            ) from error
        if thread.agent_key != key or (
            thread_id is not None and thread.id != thread_id
        ):
            raise ServiceError(
                "Tsuchi returned a regular chat thread outside this agent.",
                502,
                "invalid_response",
            )
        return thread

    @staticmethod
    def _validate_message(raw: Any, key: str, thread_id: UUID) -> RegularChatMessage:
        try:
            message = RegularChatMessage.model_validate(raw)
        except ValidationError as error:
            raise ServiceError(
                "Tsuchi returned an invalid regular chat message.",
                502,
                "invalid_response",
            ) from error
        if message.agent_key != key or message.thread_id != thread_id:
            raise ServiceError(
                "Tsuchi returned a regular chat message outside this thread.",
                502,
                "invalid_response",
            )
        return message

    async def list_threads(
        self,
        key: str,
        *,
        q: str = "",
        external_source: str | None = None,
        external_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        cursor: str | None = None,
    ) -> RegularChatThreadPage:
        params: dict[str, Any] = {"limit": limit}
        if q:
            params["q"] = q
        if external_source is not None:
            params["external_source"] = external_source
        if external_id is not None:
            params["external_id"] = external_id
        if cursor is not None:
            params["cursor"] = cursor
        else:
            params["offset"] = offset
        raw = await self.services.json_request(
            "Tsuchi",
            "GET",
            self.threads_path(key),
            params=params,
        )
        try:
            page = RegularChatThreadPage.model_validate(raw)
        except ValidationError as error:
            raise ServiceError(
                "Tsuchi returned an invalid regular chat list.",
                502,
                "invalid_response",
            ) from error
        if any(item.agent_key != key for item in page.items):
            raise ServiceError(
                "Tsuchi returned regular chat threads for another agent.",
                502,
                "invalid_response",
            )
        return page

    async def create_thread(
        self, key: str, value: RegularChatThreadCreate
    ) -> RegularChatThreadWriteResult:
        status_code, raw = await self._tsuchi_json_with_status(
            "POST",
            self.threads_path(key),
            json=value.model_dump(mode="json", exclude_none=True),
        )
        thread = self._validate_thread(raw, key)
        return RegularChatThreadWriteResult(thread=thread, created=(status_code == 201))

    async def get_thread(self, key: str, thread_id: UUID) -> RegularChatThread:
        try:
            raw = await self.services.json_request(
                "Tsuchi", "GET", self.threads_path(key, thread_id)
            )
        except ServiceError as error:
            if error.status == 404:
                raise ServiceError(THREAD_MISSING, 404, "not_found") from error
            raise
        return self._validate_thread(raw, key, thread_id)

    async def rename_thread(
        self, key: str, thread_id: UUID, value: RegularChatThreadRename
    ) -> RegularChatThread:
        try:
            raw = await self.services.json_request(
                "Tsuchi",
                "PUT",
                self.threads_path(key, thread_id),
                json=value.model_dump(mode="json", exclude_none=True),
            )
        except ServiceError as error:
            if error.status == 404:
                raise ServiceError(THREAD_MISSING, 404, "not_found") from error
            if error.status == 409:
                raise ServiceError(
                    "This chat changed while saving its title. Reload and try again.",
                    409,
                    "version_conflict",
                ) from error
            raise
        return self._validate_thread(raw, key, thread_id)

    async def auto_title_if_default(
        self, key: str, thread_id: UUID, title: str
    ) -> RegularChatThread | None:
        """Apply an automatic first-turn title only if the thread still has the default title."""
        cleaned = title.strip()
        if not cleaned or cleaned == DEFAULT_REGULAR_CHAT_TITLE:
            return None
        for _ in range(AUTO_TITLE_RETRY_ATTEMPTS):
            current = await self.get_thread(key, thread_id)
            if current.title.strip() != DEFAULT_REGULAR_CHAT_TITLE:
                return None
            try:
                return await self.rename_thread(
                    key,
                    thread_id,
                    RegularChatThreadRename(
                        title=cleaned,
                        expected_version=current.version,
                        preserve_updated_at=True,
                    ),
                )
            except ServiceError as error:
                if error.status != 409:
                    raise
        return None

    async def delete_thread(
        self,
        key: str,
        thread_id: UUID,
        *,
        expected_version: int | None = None,
    ) -> None:
        params = (
            {"expected_version": expected_version}
            if expected_version is not None
            else None
        )
        try:
            await self.services.json_request(
                "Tsuchi",
                "DELETE",
                self.threads_path(key, thread_id),
                params=params,
            )
        except ServiceError as error:
            if error.status == 404:
                raise ServiceError(THREAD_MISSING, 404, "not_found") from error
            if error.status == 409:
                raise ServiceError(
                    "This chat changed before it could be deleted. Reload and try again.",
                    409,
                    "version_conflict",
                ) from error
            raise

    async def list_messages(
        self,
        key: str,
        thread_id: UUID,
        *,
        after_seq: int | None = None,
        before_seq: int | None = None,
        offset: int | None = None,
        limit: int = 100,
    ) -> RegularChatMessagesPage:
        params: dict[str, Any] = {"limit": limit}
        if after_seq is not None:
            params["after_seq"] = after_seq
        if before_seq is not None:
            params["before_seq"] = before_seq
        if offset is not None:
            params["offset"] = offset
        try:
            raw = await self.services.json_request(
                "Tsuchi",
                "GET",
                self.messages_path(key, thread_id),
                params=params,
            )
        except ServiceError as error:
            if error.status == 404:
                raise ServiceError(THREAD_MISSING, 404, "not_found") from error
            raise
        try:
            page = RegularChatMessagesPage.model_validate(raw)
        except ValidationError as error:
            raise ServiceError(
                "Tsuchi returned an invalid regular chat messages page.",
                502,
                "invalid_response",
            ) from error
        if page.thread.agent_key != key or page.thread.id != thread_id:
            raise ServiceError(
                "Tsuchi returned messages for another regular chat thread.",
                502,
                "invalid_response",
            )
        if any(
            msg.agent_key != key or msg.thread_id != thread_id for msg in page.messages
        ):
            raise ServiceError(
                "Tsuchi returned messages outside this regular chat thread.",
                502,
                "invalid_response",
            )
        return page

    async def append_message(
        self,
        key: str,
        thread_id: UUID,
        value: RegularChatMessageInput,
    ) -> RegularChatMessageWriteResult:
        try:
            _, raw = await self._tsuchi_json_with_status(
                "POST",
                self.messages_path(key, thread_id),
                json=value.model_dump(mode="json", exclude_none=True),
            )
        except ServiceError as error:
            if error.status == 404:
                raise ServiceError(THREAD_MISSING, 404, "not_found") from error
            raise
        try:
            result = RegularChatMessageWriteResult.model_validate(raw)
        except ValidationError as error:
            raise ServiceError(
                "Tsuchi returned an invalid message write result.",
                502,
                "invalid_response",
            ) from error
        if (
            result.thread.agent_key != key
            or result.thread.id != thread_id
            or result.message.agent_key != key
            or result.message.thread_id != thread_id
        ):
            raise ServiceError(
                "Tsuchi returned a message outside this regular chat thread.",
                502,
                "invalid_response",
            )
        return result

    async def import_messages(
        self,
        key: str,
        thread_id: UUID,
        value: RegularChatMessageImportRequest,
    ) -> RegularChatMessageImportResult:
        try:
            _, raw = await self._tsuchi_json_with_status(
                "POST",
                self.messages_batch_path(key, thread_id),
                timeout=60,
                json=value.model_dump(mode="json", exclude_none=True),
            )
        except ServiceError as error:
            if error.status == 404:
                raise ServiceError(THREAD_MISSING, 404, "not_found") from error
            raise
        try:
            result = RegularChatMessageImportResult.model_validate(raw)
        except ValidationError as error:
            raise ServiceError(
                "Tsuchi returned an invalid batch message result.",
                502,
                "invalid_response",
            ) from error
        if result.thread.agent_key != key or result.thread.id != thread_id:
            raise ServiceError(
                "Tsuchi returned a batch result for another regular chat thread.",
                502,
                "invalid_response",
            )
        if any(
            msg.agent_key != key or msg.thread_id != thread_id
            for msg in result.messages
        ):
            raise ServiceError(
                "Tsuchi returned batch messages outside this regular chat thread.",
                502,
                "invalid_response",
            )
        return result

    async def update_memory_cursor(
        self,
        key: str,
        thread_id: UUID,
        value: RegularChatMemoryCursorUpdate,
    ) -> RegularChatThread:
        try:
            raw = await self.services.json_request(
                "Tsuchi",
                "PUT",
                self.memory_cursor_path(key, thread_id),
                json=value.model_dump(mode="json", exclude_none=True),
            )
        except ServiceError as error:
            if error.status == 404:
                raise ServiceError(THREAD_MISSING, 404, "not_found") from error
            raise
        return self._validate_thread(raw, key, thread_id)

    async def resolve_attachments(
        self, key: str, attachment_ids: Iterable[UUID]
    ) -> dict[UUID, RegularChatAttachment]:
        """Resolve Tsuchi asset metadata for Regular Chat attachment IDs."""
        unique_ids = list(dict.fromkeys(attachment_ids))
        if not unique_ids:
            return {}
        semaphore = asyncio.Semaphore(ATTACHMENT_RESOLVE_CONCURRENCY)

        async def _load_one(asset_id: UUID) -> tuple[UUID, RegularChatAttachment]:
            content_url = f"/api/agents/{key}/assets/{asset_id}/content"
            fallback = RegularChatAttachment(
                id=asset_id,
                title="Unavailable attachment",
                filename="attachment",
                media_type="application/octet-stream",
                size_bytes=0,
                is_image=False,
                content_url=content_url,
                available=False,
            )
            async with semaphore:
                try:
                    raw = await self.services.json_request(
                        "Tsuchi",
                        "GET",
                        f"/api/agents/{key}/assets/{asset_id}",
                    )
                except ServiceError as error:
                    if error.status == 404:
                        return asset_id, fallback
                    raise
            try:
                asset = Asset.model_validate(raw)
            except ValidationError:
                return asset_id, fallback
            if (
                asset.id != asset_id
                or asset.agent_key != key
                or asset.deleted_at is not None
            ):
                return asset_id, fallback
            return (
                asset_id,
                RegularChatAttachment(
                    id=asset.id,
                    title=asset.title,
                    filename=asset.filename,
                    media_type=asset.media_type,
                    size_bytes=asset.size_bytes,
                    is_image=asset.is_image,
                    content_url=content_url,
                    available=True,
                ),
            )

        pairs = await asyncio.gather(*(_load_one(item) for item in unique_ids))
        return dict(pairs)

    async def hydrate_messages(
        self, key: str, messages: list[RegularChatMessage]
    ) -> list[RegularChatMessageView]:
        """Attach resolved asset metadata to each Regular Chat message."""
        all_ids = [
            asset_id for message in messages for asset_id in message.attachment_ids
        ]
        resolved = await self.resolve_attachments(key, all_ids)
        return [
            RegularChatMessageView(
                **message.model_dump(),
                attachments=[
                    resolved[asset_id]
                    for asset_id in message.attachment_ids
                    if asset_id in resolved
                ],
            )
            for message in messages
        ]

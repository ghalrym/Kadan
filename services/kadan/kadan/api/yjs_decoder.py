"""Pure-Python Yjs v1 / lib0 binary update decoder for ChatGPT presentation checkpoints.

Zero native or third-party dependencies so Linux and Windows behave identically.
"""

from __future__ import annotations

import base64
import bisect
import json
import struct
from dataclasses import dataclass, field
from typing import Any

# lib0 `encoding.writeAny` tags
_ANY_UNDEFINED = 127
_ANY_NULL = 126
_ANY_INT = 125
_ANY_FLOAT32 = 124
_ANY_FLOAT64 = 123
_ANY_BIGINT64 = 122
_ANY_FALSE = 121
_ANY_TRUE = 120
_ANY_STRING = 119
_ANY_OBJECT = 118
_ANY_ARRAY = 117
_ANY_BYTES = 116

# Yjs content type tags (bits 0..4 of item info byte)
_STRUCT_GC = 0
_CONTENT_DELETED = 1
_CONTENT_JSON = 2
_CONTENT_BINARY = 3
_CONTENT_STRING = 4
_CONTENT_EMBED = 5
_CONTENT_FORMAT = 6
_CONTENT_TYPE = 7
_CONTENT_ANY = 8
_CONTENT_DOC = 9
_STRUCT_SKIP = 10

# Yjs shared type refs inside ContentType
_TYPE_ARRAY = 0
_TYPE_MAP = 1
_TYPE_TEXT = 2
_TYPE_XML_ELEMENT = 3
_TYPE_XML_FRAGMENT = 4
_TYPE_XML_HOOK = 5
_TYPE_XML_TEXT = 6

_MAX_CONTAINER_DEPTH = 64
_MAX_STRUCTS = 500_000


class YjsDecodeError(ValueError):
    """Raised when a Yjs v1 binary update cannot be parsed."""


class _Lib0Reader:
    """Minimal lib0 binary reader for Yjs v1 updates."""

    __slots__ = ("_buf", "_len", "_pos")

    def __init__(self, data: bytes) -> None:
        self._buf = memoryview(data)
        self._pos = 0
        self._len = len(data)

    @property
    def remaining(self) -> int:
        return self._len - self._pos

    def read_uint8(self) -> int:
        if self._pos >= self._len:
            raise YjsDecodeError("Unexpected end of Yjs buffer")
        val = self._buf[self._pos]
        self._pos += 1
        return val

    def read_bytes(self, n: int) -> bytes:
        if n < 0 or self._pos + n > self._len:
            raise YjsDecodeError("Unexpected end of Yjs buffer")
        chunk = bytes(self._buf[self._pos : self._pos + n])
        self._pos += n
        return chunk

    def read_var_uint(self) -> int:
        num = 0
        shift = 0
        while True:
            byte = self.read_uint8()
            num |= (byte & 0x7F) << shift
            if byte < 0x80:
                return num
            shift += 7
            if shift > 63:
                raise YjsDecodeError("VarUint overflow in Yjs buffer")

    def read_var_int(self) -> int:
        byte = self.read_uint8()
        negative = bool(byte & 0x40)
        num = byte & 0x3F
        shift = 6
        while byte & 0x80:
            byte = self.read_uint8()
            num |= (byte & 0x7F) << shift
            shift += 7
            if shift > 63:
                raise YjsDecodeError("VarInt overflow in Yjs buffer")
        return -num if negative else num

    def read_var_bytes(self) -> bytes:
        length = self.read_var_uint()
        return self.read_bytes(length)

    def read_var_string(self) -> str:
        raw = self.read_var_bytes()
        return raw.decode("utf-8", errors="replace")

    def read_any(self, depth: int = 0) -> Any:
        if depth > _MAX_CONTAINER_DEPTH:
            raise YjsDecodeError("Maximum nesting depth exceeded in lib0 value")
        tag = self.read_uint8()
        if tag in (_ANY_UNDEFINED, _ANY_NULL):
            return None
        if tag == _ANY_INT:
            return self.read_var_int()
        if tag == _ANY_FLOAT32:
            return struct.unpack(">f", self.read_bytes(4))[0]
        if tag == _ANY_FLOAT64:
            return struct.unpack(">d", self.read_bytes(8))[0]
        if tag == _ANY_BIGINT64:
            return struct.unpack(">q", self.read_bytes(8))[0]
        if tag == _ANY_FALSE:
            return False
        if tag == _ANY_TRUE:
            return True
        if tag == _ANY_STRING:
            return self.read_var_string()
        if tag == _ANY_OBJECT:
            count = self.read_var_uint()
            result: dict[str, Any] = {}
            for _ in range(count):
                key = self.read_var_string()
                result[key] = self.read_any(depth + 1)
            return result
        if tag == _ANY_ARRAY:
            count = self.read_var_uint()
            return [self.read_any(depth + 1) for _ in range(count)]
        if tag == _ANY_BYTES:
            return self.read_var_bytes()
        raise YjsDecodeError(f"Unsupported lib0 any tag: {tag}")


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _slice_utf16(text: str, start: int, end: int) -> str:
    raw = text.encode("utf-16-le")
    return raw[start * 2 : end * 2].decode("utf-16-le", errors="replace")


@dataclass
class _YItem:
    client: int
    clock: int
    length: int
    content_type: int
    content: Any
    origin: tuple[int, int] | None = None
    right_origin: tuple[int, int] | None = None
    parent_name: str | None = None
    parent_id: tuple[int, int] | None = None
    parent_sub: str | None = None
    # Resolved container identity: ("root", name) or ("item", (client, clock))
    resolved_parent: tuple[str, Any] | None = None
    resolved_sub: str | None = None
    # For ContentType items
    type_ref: int | None = None
    type_name: str | None = None


@dataclass
class _YStore:
    items_by_client: dict[int, list[_YItem]] = field(default_factory=dict)
    clocks_by_client: dict[int, list[int]] = field(default_factory=dict)
    deletes: dict[int, list[tuple[int, int]]] = field(default_factory=dict)

    def add_item(self, item: _YItem) -> None:
        self.items_by_client.setdefault(item.client, []).append(item)

    def finalize_index(self) -> None:
        for client, items in self.items_by_client.items():
            items.sort(key=lambda it: it.clock)
            self.clocks_by_client[client] = [it.clock for it in items]

    def find_item(self, item_id: tuple[int, int]) -> _YItem | None:
        client, clock = item_id
        clocks = self.clocks_by_client.get(client)
        if not clocks:
            return None
        idx = bisect.bisect_right(clocks, clock) - 1
        if idx < 0:
            return None
        candidate = self.items_by_client[client][idx]
        if candidate.clock <= clock < candidate.clock + candidate.length:
            return candidate
        return None

    def is_deleted(self, client: int, clock: int) -> bool:
        ranges = self.deletes.get(client)
        if not ranges:
            return False
        for start, length in ranges:
            if start <= clock < start + length:
                return True
        return False

    def is_fully_deleted(self, item: _YItem) -> bool:
        ranges = self.deletes.get(item.client)
        if not ranges:
            return False
        end = item.clock + item.length
        for start, length in ranges:
            if start <= item.clock and start + length >= end:
                return True
        return False


def decode_yjs_bytes(raw_update: Any) -> bytes | None:
    """Coerce a Yjs state update field (base64, hex, int list, Buffer dict, bytes) to bytes."""
    if raw_update is None:
        return None
    if isinstance(raw_update, (bytes, bytearray)):
        return bytes(raw_update)
    if isinstance(raw_update, list):
        if all(isinstance(x, int) and 0 <= x <= 255 for x in raw_update):
            return bytes(raw_update)
        return None
    if isinstance(raw_update, dict):
        data = raw_update.get("data")
        if isinstance(data, list) and all(
            isinstance(x, int) and 0 <= x <= 255 for x in data
        ):
            return bytes(data)
        return None
    if isinstance(raw_update, str):
        text = raw_update.strip()
        if not text:
            return None
        # Try standard / URL-safe base64 first.
        padded = text + ("=" * ((4 - len(text) % 4) % 4))
        for alt in (None, b"-_"):
            try:
                decoded = (
                    base64.b64decode(padded, altchars=alt, validate=True)
                    if alt is not None
                    else base64.b64decode(padded, validate=True)
                )
                if decoded:
                    return decoded
            except ValueError:
                pass
        # Fallback: hex string.
        try:
            return bytes.fromhex(text)
        except ValueError:
            return None
    return None


def _parse_yjs_store(data: bytes) -> _YStore:
    reader = _Lib0Reader(data)
    store = _YStore()
    num_clients = reader.read_var_uint()
    total_structs = 0

    for _ in range(num_clients):
        num_structs = reader.read_var_uint()
        client = reader.read_var_uint()
        clock = reader.read_var_uint()
        for _ in range(num_structs):
            total_structs += 1
            if total_structs > _MAX_STRUCTS:
                raise YjsDecodeError("Yjs update exceeds struct limit")
            info = reader.read_uint8()
            struct_type = info & 0x1F
            if struct_type in (_STRUCT_GC, _STRUCT_SKIP):
                length = reader.read_var_uint()
                clock += length
                continue

            has_origin = bool(info & 0x80)
            has_right_origin = bool(info & 0x40)
            has_parent_sub = bool(info & 0x20)
            cant_copy_parent = not has_origin and not has_right_origin

            origin: tuple[int, int] | None = None
            right_origin: tuple[int, int] | None = None
            parent_name: str | None = None
            parent_id: tuple[int, int] | None = None
            parent_sub: str | None = None

            if has_origin:
                origin = (reader.read_var_uint(), reader.read_var_uint())
            if has_right_origin:
                right_origin = (reader.read_var_uint(), reader.read_var_uint())
            if cant_copy_parent:
                parent_info = reader.read_var_uint()
                if parent_info == 1:
                    parent_name = reader.read_var_string()
                else:
                    parent_id = (reader.read_var_uint(), reader.read_var_uint())
                if has_parent_sub:
                    parent_sub = reader.read_var_string()

            item_len = 1
            content: Any = None
            type_ref: int | None = None
            type_name: str | None = None

            if struct_type == _CONTENT_DELETED:
                item_len = reader.read_var_uint()
            elif struct_type == _CONTENT_JSON:
                count = reader.read_var_uint()
                values: list[Any] = []
                for _ in range(count):
                    raw_val = reader.read_var_string()
                    if raw_val == "undefined":
                        values.append(None)
                    else:
                        try:
                            values.append(json.loads(raw_val))
                        except json.JSONDecodeError:
                            values.append(raw_val)
                item_len = count
                content = values
            elif struct_type == _CONTENT_BINARY:
                content = reader.read_var_bytes()
                item_len = 1
            elif struct_type == _CONTENT_STRING:
                text = reader.read_var_string()
                item_len = max(1, _utf16_len(text)) if text else 0
                content = text
            elif struct_type == _CONTENT_EMBED:
                raw_embed = reader.read_var_string()
                try:
                    content = json.loads(raw_embed)
                except json.JSONDecodeError:
                    content = raw_embed
                item_len = 1
            elif struct_type == _CONTENT_FORMAT:
                fmt_key = reader.read_var_string()
                fmt_val_raw = reader.read_var_string()
                try:
                    fmt_val = json.loads(fmt_val_raw)
                except json.JSONDecodeError:
                    fmt_val = fmt_val_raw
                content = (fmt_key, fmt_val)
                item_len = 1
            elif struct_type == _CONTENT_TYPE:
                type_ref = reader.read_var_uint()
                if type_ref in (_TYPE_XML_ELEMENT, _TYPE_XML_HOOK):
                    type_name = reader.read_var_string()
                item_len = 1
            elif struct_type == _CONTENT_ANY:
                count = reader.read_var_uint()
                content = [reader.read_any() for _ in range(count)]
                item_len = count
            elif struct_type == _CONTENT_DOC:
                guid = reader.read_var_string()
                opts = reader.read_any()
                content = {"guid": guid, "opts": opts}
                item_len = 1
            else:
                raise YjsDecodeError(f"Unsupported Yjs content type: {struct_type}")

            item = _YItem(
                client=client,
                clock=clock,
                length=item_len,
                content_type=struct_type,
                content=content,
                origin=origin,
                right_origin=right_origin,
                parent_name=parent_name,
                parent_id=parent_id,
                parent_sub=parent_sub,
                type_ref=type_ref,
                type_name=type_name,
            )
            store.add_item(item)
            clock += item_len

    # Read DeleteSet if remaining bytes exist.
    if reader.remaining > 0:
        num_ds_clients = reader.read_var_uint()
        for _ in range(num_ds_clients):
            ds_client = reader.read_var_uint()
            num_ranges = reader.read_var_uint()
            ranges = store.deletes.setdefault(ds_client, [])
            for _ in range(num_ranges):
                ds_clock = reader.read_var_uint()
                ds_len = reader.read_var_uint()
                ranges.append((ds_clock, ds_len))

    store.finalize_index()
    return store


def _resolve_parents(store: _YStore) -> None:
    all_items = [item for items in store.items_by_client.values() for item in items]
    for item in all_items:
        if item.parent_name is not None:
            item.resolved_parent = ("root", item.parent_name)
            item.resolved_sub = item.parent_sub
        elif item.parent_id is not None:
            parent_item = store.find_item(item.parent_id)
            if parent_item is not None:
                item.resolved_parent = ("item", (parent_item.client, parent_item.clock))
            else:
                item.resolved_parent = ("item", item.parent_id)
            item.resolved_sub = item.parent_sub

    # Propagate resolved parent/parent_sub through origin / right_origin references.
    unresolved = [item for item in all_items if item.resolved_parent is None]
    for _ in range(len(unresolved) + 1):
        if not unresolved:
            break
        still_unresolved: list[_YItem] = []
        progressed = False
        for item in unresolved:
            ref = None
            if item.origin is not None:
                ref = store.find_item(item.origin)
            if (
                ref is None or ref.resolved_parent is None
            ) and item.right_origin is not None:
                ref = store.find_item(item.right_origin)
            if ref is not None and ref.resolved_parent is not None:
                item.resolved_parent = ref.resolved_parent
                item.resolved_sub = ref.resolved_sub
                progressed = True
            else:
                still_unresolved.append(item)
        unresolved = still_unresolved
        if not progressed:
            break


def _order_sequence_items(store: _YStore, items: list[_YItem]) -> list[_YItem]:
    """Order sibling Yjs items using origin / right_origin pointers (YATA order)."""
    if len(items) <= 1:
        return list(items)
    ordered: list[_YItem] = []
    # Map item key (client, clock) -> index in `ordered`.
    placed: set[tuple[int, int]] = set()
    # Insert items in deterministic order: roots (no origin) first, then items whose origin is placed.
    pending = sorted(items, key=lambda it: (it.clock, it.client))
    item_keys = {(it.client, it.clock) for it in pending}

    def origin_item_key(ref: tuple[int, int] | None) -> tuple[int, int] | None:
        if ref is None:
            return None
        found = store.find_item(ref)
        if found is None:
            return None
        key = (found.client, found.clock)
        return key if key in item_keys else None

    for _ in range(len(pending) + 1):
        if not pending:
            break
        next_pending: list[_YItem] = []
        progressed = False
        for item in pending:
            left_key = origin_item_key(item.origin)
            if left_key is not None and left_key not in placed:
                next_pending.append(item)
                continue
            right_key = origin_item_key(item.right_origin)
            insert_at = 0
            if left_key is not None:
                for idx, existing in enumerate(ordered):
                    if (existing.client, existing.clock) == left_key:
                        insert_at = idx + 1
                        break
            if right_key is not None and right_key in placed:
                for idx in range(insert_at, len(ordered)):
                    if (ordered[idx].client, ordered[idx].clock) == right_key:
                        insert_at = idx
                        break
            ordered.insert(insert_at, item)
            placed.add((item.client, item.clock))
            progressed = True
        pending = next_pending
        if not progressed:
            # Remaining items with unresolvable/cyclic origins append deterministically.
            ordered.extend(pending)
            break
    return ordered


def _extract_live_string(store: _YStore, item: _YItem) -> str:
    text = item.content if isinstance(item.content, str) else ""
    if not text:
        return ""
    if store.is_fully_deleted(item):
        return ""
    ranges = store.deletes.get(item.client)
    if not ranges:
        return text
    total_u16 = _utf16_len(text)
    parts: list[str] = []
    pos = 0
    while pos < total_u16:
        if store.is_deleted(item.client, item.clock + pos):
            pos += 1
            continue
        start = pos
        while pos < total_u16 and not store.is_deleted(item.client, item.clock + pos):
            pos += 1
        parts.append(_slice_utf16(text, start, pos))
    return "".join(parts)


def _extract_live_values(store: _YStore, item: _YItem) -> list[Any]:
    if not isinstance(item.content, list):
        return []
    if store.is_fully_deleted(item):
        return []
    return [
        val
        for offset, val in enumerate(item.content)
        if not store.is_deleted(item.client, item.clock + offset)
    ]


def decode_yjs_update(raw_update: Any) -> dict[str, Any]:
    """Decode a Yjs v1 binary update into a nested Python dict of root containers."""
    data = decode_yjs_bytes(raw_update)
    if not data:
        raise YjsDecodeError("Empty Yjs update payload")
    store = _parse_yjs_store(data)
    _resolve_parents(store)

    children_by_parent: dict[tuple[str, Any], list[_YItem]] = {}
    root_names: set[str] = set()
    for items in store.items_by_client.values():
        for item in items:
            if item.resolved_parent is None:
                continue
            children_by_parent.setdefault(item.resolved_parent, []).append(item)
            if item.resolved_parent[0] == "root":
                root_names.add(item.resolved_parent[1])

    def materialize_item(item: _YItem, depth: int) -> Any:
        if depth > _MAX_CONTAINER_DEPTH:
            return None
        if item.content_type == _CONTENT_TYPE:
            return materialize_container(
                ("item", (item.client, item.clock)),
                item.type_ref,
                item.type_name,
                depth + 1,
            )
        if item.content_type == _CONTENT_STRING:
            return _extract_live_string(store, item)
        if item.content_type in (_CONTENT_ANY, _CONTENT_JSON):
            vals = _extract_live_values(store, item)
            return vals[0] if len(vals) == 1 else vals
        if item.content_type in (_CONTENT_EMBED, _CONTENT_DOC):
            return item.content
        if item.content_type == _CONTENT_BINARY:
            return item.content
        return None

    def materialize_container(
        container_key: tuple[str, Any],
        type_ref: int | None,
        type_name: str | None,
        depth: int,
    ) -> Any:
        if depth > _MAX_CONTAINER_DEPTH:
            return None
        children = children_by_parent.get(container_key, [])
        if not children:
            if type_ref in (_TYPE_TEXT, _TYPE_XML_TEXT):
                return ""
            if type_ref in (_TYPE_ARRAY, _TYPE_XML_FRAGMENT):
                return []
            return {}

        map_items = [it for it in children if it.resolved_sub is not None]
        seq_items = [it for it in children if it.resolved_sub is None]

        # Infer container type for root containers when type_ref is unknown.
        inferred = type_ref
        if inferred is None:
            if map_items and not seq_items:
                inferred = _TYPE_MAP
            elif seq_items and all(
                it.content_type in (_CONTENT_STRING, _CONTENT_FORMAT, _CONTENT_DELETED)
                for it in seq_items
            ):
                inferred = _TYPE_TEXT
            elif seq_items:
                inferred = _TYPE_ARRAY
            else:
                inferred = _TYPE_MAP

        if inferred == _TYPE_MAP:
            by_key: dict[str, list[_YItem]] = {}
            for item in map_items:
                assert item.resolved_sub is not None
                by_key.setdefault(item.resolved_sub, []).append(item)
            result: dict[str, Any] = {}
            for key, entries in by_key.items():
                ordered_entries = _order_sequence_items(store, entries)
                live = [
                    it
                    for it in ordered_entries
                    if it.content_type != _CONTENT_DELETED
                    and not store.is_fully_deleted(it)
                ]
                if not live:
                    continue
                # In YMap, the rightmost (latest) live entry wins.
                winner = live[-1]
                result[key] = materialize_item(winner, depth + 1)
            return result

        ordered_seq = _order_sequence_items(store, seq_items)
        if inferred in (_TYPE_TEXT, _TYPE_XML_TEXT):
            chunks: list[str] = []
            for item in ordered_seq:
                if item.content_type == _CONTENT_STRING:
                    chunks.append(_extract_live_string(store, item))
                elif item.content_type == _CONTENT_EMBED and isinstance(
                    item.content, dict
                ):
                    text_val = item.content.get("text")
                    if isinstance(text_val, str):
                        chunks.append(text_val)
            return "".join(chunks)

        if inferred in (_TYPE_XML_ELEMENT, _TYPE_XML_FRAGMENT):
            xml_children: list[Any] = []
            for item in ordered_seq:
                if item.content_type == _CONTENT_DELETED or store.is_fully_deleted(
                    item
                ):
                    continue
                if item.content_type == _CONTENT_STRING:
                    piece = _extract_live_string(store, item)
                    if piece:
                        xml_children.append(piece)
                elif item.content_type == _CONTENT_TYPE:
                    xml_children.append(materialize_item(item, depth + 1))
                elif item.content_type in (_CONTENT_ANY, _CONTENT_JSON):
                    xml_children.extend(_extract_live_values(store, item))
            if inferred == _TYPE_XML_ELEMENT:
                attrs: dict[str, Any] = {}
                for item in map_items:
                    if item.resolved_sub and not store.is_fully_deleted(item):
                        attrs[item.resolved_sub] = materialize_item(item, depth + 1)
                return {
                    "tag": type_name or "element",
                    "attrs": attrs,
                    "children": xml_children,
                }
            return xml_children

        # Default: YArray
        arr: list[Any] = []
        for item in ordered_seq:
            if item.content_type == _CONTENT_DELETED or store.is_fully_deleted(item):
                continue
            if item.content_type in (_CONTENT_ANY, _CONTENT_JSON):
                arr.extend(_extract_live_values(store, item))
            elif item.content_type == _CONTENT_STRING:
                piece = _extract_live_string(store, item)
                if piece:
                    arr.append(piece)
            elif item.content_type == _CONTENT_TYPE:
                arr.append(materialize_item(item, depth + 1))
            elif item.content_type in (_CONTENT_EMBED, _CONTENT_DOC, _CONTENT_BINARY):
                arr.append(item.content)
        return arr

    output: dict[str, Any] = {}
    for name in sorted(root_names):
        output[name] = materialize_container(("root", name), None, None, 0)
    return output


# ── Minimal Yjs v1 Encoder Helpers (useful for testing & round-trips) ─────────


class _Lib0Writer:
    """Minimal lib0 writer for constructing Yjs v1 updates in tests."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def write_uint8(self, value: int) -> None:
        self._buf.append(value & 0xFF)

    def write_var_uint(self, value: int) -> None:
        if value < 0:
            raise ValueError("VarUint cannot be negative")
        while value > 0x7F:
            self._buf.append(0x80 | (value & 0x7F))
            value >>= 7
        self._buf.append(value & 0x7F)

    def write_var_int(self, value: int) -> None:
        negative = value < 0
        magnitude = -value if negative else value
        first = (magnitude & 0x3F) | (0x40 if negative else 0)
        magnitude >>= 6
        if magnitude:
            self._buf.append(first | 0x80)
            while magnitude > 0x7F:
                self._buf.append(0x80 | (magnitude & 0x7F))
                magnitude >>= 7
            self._buf.append(magnitude & 0x7F)
        else:
            self._buf.append(first)

    def write_var_bytes(self, data: bytes) -> None:
        self.write_var_uint(len(data))
        self._buf.extend(data)

    def write_var_string(self, text: str) -> None:
        self.write_var_bytes(text.encode("utf-8"))

    def write_any(self, value: Any) -> None:
        if value is None:
            self.write_uint8(_ANY_NULL)
        elif isinstance(value, bool):
            self.write_uint8(_ANY_TRUE if value else _ANY_FALSE)
        elif isinstance(value, int):
            self.write_uint8(_ANY_INT)
            self.write_var_int(value)
        elif isinstance(value, float):
            self.write_uint8(_ANY_FLOAT64)
            self._buf.extend(struct.pack(">d", value))
        elif isinstance(value, str):
            self.write_uint8(_ANY_STRING)
            self.write_var_string(value)
        elif isinstance(value, (bytes, bytearray)):
            self.write_uint8(_ANY_BYTES)
            self.write_var_bytes(bytes(value))
        elif isinstance(value, list):
            self.write_uint8(_ANY_ARRAY)
            self.write_var_uint(len(value))
            for elem in value:
                self.write_any(elem)
        elif isinstance(value, dict):
            self.write_uint8(_ANY_OBJECT)
            self.write_var_uint(len(value))
            for k, v in value.items():
                self.write_var_string(str(k))
                self.write_any(v)
        else:
            self.write_uint8(_ANY_STRING)
            self.write_var_string(str(value))

    def to_bytes(self) -> bytes:
        return bytes(self._buf)


def encode_yjs_map_update(
    root_name: str,
    entries: dict[str, Any],
    *,
    client_id: int = 1,
) -> bytes:
    """Encode a nested Python dict as a valid Yjs v1 update for a root YMap.

    Uses nested YMap / YArray / YText / ContentAny structs matching Yjs v13's
    binary update wire format.
    """
    structs: list[bytes] = []
    clock = 0

    def emit_value_into_map(
        parent_name: str | None,
        parent_id: tuple[int, int] | None,
        key: str,
        value: Any,
    ) -> None:
        nonlocal clock
        w = _Lib0Writer()
        if isinstance(value, dict):
            item_clock = clock
            clock += 1
            w.write_uint8(_CONTENT_TYPE | 0x20)
            if parent_name is not None:
                w.write_var_uint(1)
                w.write_var_string(parent_name)
            else:
                assert parent_id is not None
                w.write_var_uint(0)
                w.write_var_uint(parent_id[0])
                w.write_var_uint(parent_id[1])
            w.write_var_string(key)
            w.write_var_uint(_TYPE_MAP)
            structs.append(w.to_bytes())
            for sub_key, sub_val in value.items():
                emit_value_into_map(
                    None, (client_id, item_clock), str(sub_key), sub_val
                )
        elif isinstance(value, list):
            item_clock = clock
            clock += 1
            w.write_uint8(_CONTENT_TYPE | 0x20)
            if parent_name is not None:
                w.write_var_uint(1)
                w.write_var_string(parent_name)
            else:
                assert parent_id is not None
                w.write_var_uint(0)
                w.write_var_uint(parent_id[0])
                w.write_var_uint(parent_id[1])
            w.write_var_string(key)
            w.write_var_uint(_TYPE_ARRAY)
            structs.append(w.to_bytes())
            prev_clock: int | None = None
            for elem in value:
                elem_clock = clock
                clock += 1
                ew = _Lib0Writer()
                if prev_clock is None:
                    ew.write_uint8(_CONTENT_ANY)
                    ew.write_var_uint(0)
                    ew.write_var_uint(client_id)
                    ew.write_var_uint(item_clock)
                else:
                    ew.write_uint8(_CONTENT_ANY | 0x80)
                    ew.write_var_uint(client_id)
                    ew.write_var_uint(prev_clock)
                ew.write_var_uint(1)
                ew.write_any(elem)
                structs.append(ew.to_bytes())
                prev_clock = elem_clock
        else:
            clock += 1
            w.write_uint8(_CONTENT_ANY | 0x20)
            if parent_name is not None:
                w.write_var_uint(1)
                w.write_var_string(parent_name)
            else:
                assert parent_id is not None
                w.write_var_uint(0)
                w.write_var_uint(parent_id[0])
                w.write_var_uint(parent_id[1])
            w.write_var_string(key)
            w.write_var_uint(1)
            w.write_any(value)
            structs.append(w.to_bytes())

    for k, v in entries.items():
        emit_value_into_map(root_name, None, str(k), v)

    out = _Lib0Writer()
    out.write_var_uint(1 if structs else 0)
    if structs:
        out.write_var_uint(len(structs))
        out.write_var_uint(client_id)
        out.write_var_uint(0)
        for chunk in structs:
            out._buf.extend(chunk)
    # Empty DeleteSet
    out.write_var_uint(0)
    return out.to_bytes()

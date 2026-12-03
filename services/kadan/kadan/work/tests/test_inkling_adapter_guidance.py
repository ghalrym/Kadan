"""Unit tests for the static-prefix digest invariant of the Inkling adapter.

Focus: the static prefix (the immutable system instructions — including the
write_file guidance — plus the canonical tool-schema JSON) must remain
byte-identical no matter how the per-run user message is rendered
(machine id / cwd / scope marker in the Turn-1 workspace snapshot, or any
other per-run text). `STATIC_PREFIX_DIGEST` and the prefix invariant checked
before each Hikari call are the contract that keeps the Turn-1 workspace
snapshot from ever touching what Hikari sees as the cached prefix.

Isolation: this module only drives pure module-level constants/helpers and
`InklingSessionState` construction. It performs no file I/O, no subprocesses,
no network, and no clock or machine access.
"""

from __future__ import annotations

import hashlib

from kadan.work.inkling_adapter import (
    STATIC_PREFIX_DIGEST,
    STATIC_SYSTEM_PROMPT,
    InklingSessionState,
    _build_user_message,
    compute_static_prefix_digest,
)
from kadan.work.inkling_tools import canonical_tool_schemas_json

_PROMPT = "Build the thing"

# Per-run Turn-1 markers rendered into the first user message. Each carries
# distinct machine id / cwd / scope values so the render is meaningfully
# different per run. None of this belongs in the static prefix.
_PER_RUN_USER_MARKERS = (
    "<workspace_context>\nworking_dir: /tmp/work/alpha\nmachine_id: mach-a1\nscope: thread-10\n</workspace_context>",
    "<workspace_context>\nworking_dir: /home/bob/projects/beta\nmachine_id: mach-b2\nscope: thread-20\n</workspace_context>",
    "<workspace_context>\nworking_dir: C:/Users/carol/gamma\nmachine_id: mach-c3\nscope: thread-30\n</workspace_context>",
    "<workspace_context>\nworking_dir: /tmp/üñïçødé/đ\nmachine_id: mach-ð4\nscope: thread-40\n</workspace_context>",
)


def _user_message_for(marker: str) -> dict:
    # Same rendering path the harness uses for the first user message.
    return _build_user_message(_PROMPT, workspace_context=marker)


def test_canonical_tool_schemas_json_is_byte_stable() -> None:
    first = canonical_tool_schemas_json()
    second = canonical_tool_schemas_json()

    assert isinstance(first, str)
    assert first
    assert first == second


def test_static_prefix_digest_matches_hand_rolled_sha256() -> None:
    expected = hashlib.sha256(
        STATIC_SYSTEM_PROMPT.encode("utf-8")
        + b"\x00"
        + canonical_tool_schemas_json().encode("utf-8")
    ).hexdigest()

    assert compute_static_prefix_digest() == expected
    assert STATIC_PREFIX_DIGEST == expected


def test_default_digest_is_deterministic_and_hex_encoded() -> None:
    assert compute_static_prefix_digest() == STATIC_PREFIX_DIGEST
    assert (
        compute_static_prefix_digest(
            STATIC_SYSTEM_PROMPT, canonical_tool_schemas_json()
        )
        == STATIC_PREFIX_DIGEST
    )
    assert len(STATIC_PREFIX_DIGEST) == 64
    int(STATIC_PREFIX_DIGEST, 16)  # raises unless it is real hex


def test_static_prefix_bytes_stable_across_per_run_user_markers() -> None:
    prompt_bytes_before = STATIC_SYSTEM_PROMPT.encode("utf-8")
    tools_bytes_before = canonical_tool_schemas_json().encode("utf-8")
    digest_before = STATIC_PREFIX_DIGEST

    for marker in _PER_RUN_USER_MARKERS:
        user_msg = _user_message_for(marker)

        # The marker renders into the user message, never the system prefix.
        assert user_msg["role"] == "user"
        assert marker in user_msg["content"]

        # Byte-identity of the static prefix across every render.
        assert STATIC_SYSTEM_PROMPT.encode("utf-8") == prompt_bytes_before
        assert canonical_tool_schemas_json().encode("utf-8") == tools_bytes_before
        assert STATIC_PREFIX_DIGEST == digest_before
        assert compute_static_prefix_digest() == digest_before
        assert marker not in STATIC_SYSTEM_PROMPT


def test_session_state_prefix_invariant_holds_across_per_run_user_markers() -> None:
    for marker in _PER_RUN_USER_MARKERS:
        state = InklingSessionState()
        assert state.messages[0] == {"role": "system", "content": STATIC_SYSTEM_PROMPT}
        assert state.static_prefix_digest == STATIC_PREFIX_DIGEST

        state.messages.append(_user_message_for(marker))

        # The system message stays byte-unchanged and the invariant check that
        # guards the prefix still passes after the user marker is appended.
        assert state.messages[0] == {"role": "system", "content": STATIC_SYSTEM_PROMPT}
        assert state.static_prefix_digest == STATIC_PREFIX_DIGEST
        assert (
            compute_static_prefix_digest(
                str(state.messages[0].get("content", "")),
                canonical_tool_schemas_json(),
            )
            == state.static_prefix_digest
        )
        assert state.messages[-1]["role"] == "user"
        assert marker in state.messages[-1]["content"]


def test_fresh_sessions_share_identical_static_prefix() -> None:
    sessions = [InklingSessionState() for _ in range(3)]

    contents = [session.messages[0]["content"] for session in sessions]
    digests = [session.static_prefix_digest for session in sessions]

    assert contents[0] == contents[1] == contents[2] == STATIC_SYSTEM_PROMPT
    assert digests[0] == digests[1] == digests[2] == STATIC_PREFIX_DIGEST


def test_digest_covers_prefix_bytes() -> None:
    # Negative control: the invariant is not vacuous. Byte-level perturbations
    # of either half of the prefix must change the digest.
    base = compute_static_prefix_digest()

    assert compute_static_prefix_digest(STATIC_SYSTEM_PROMPT + " ") != base
    assert (
        compute_static_prefix_digest(
            STATIC_SYSTEM_PROMPT, canonical_tool_schemas_json() + " "
        )
        != base
    )
    assert (
        compute_static_prefix_digest(
            STATIC_SYSTEM_PROMPT + " ", canonical_tool_schemas_json() + " "
        )
        != base
    )


def test_tampered_system_message_breaks_the_prefix_invariant() -> None:
    state = InklingSessionState()
    state.messages[0]["content"] = state.messages[0]["content"] + " "

    assert (
        compute_static_prefix_digest(
            str(state.messages[0]["content"]), canonical_tool_schemas_json()
        )
        != state.static_prefix_digest
    )

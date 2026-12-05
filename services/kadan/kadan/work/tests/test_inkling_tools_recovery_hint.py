"""Unit tests for the recovery hints emitted by ``validate_tool_arguments``.

Focus: the targeted ``write_file`` hint fired for over-long ``run_command``
arguments (``command`` longer than the schema limit), plus the guard rails that
keep that hint from leaking into unrelated validation failures.

Isolation: this module only drives the pure argument-validation path. It performs
no file I/O, no subprocesses, no network, and no clock or machine access.
"""

from __future__ import annotations

import json

from kadan.work.inkling_tools import validate_tool_arguments

# Schema limits mirrored from kadan/work/inkling_tools.py (RunCommandArgs).
# Kept as literals so the contract tests fail loudly if the schema changes.
COMMAND_MAX_LENGTH = 8000
CWD_MAX_LENGTH = 1024

TARGETED_WRITE_FILE_HINT = (
    "The command exceeds the length limit. Write long scripts or file "
    "contents with write_file (or edit_file) first, then execute them with "
    "run_command."
)

DEFAULT_INVALID_ARGS_HINT = (
    "No tool was executed. Correct the arguments using the bound tool schema; "
    "do not repeat the unchanged call."
)


def _problems_by_field(err: dict, field: str) -> list[dict]:
    return [p for p in err["problems"] if p["field"] == field]


def test_overlong_command_triggers_targeted_write_file_hint() -> None:
    model, err = validate_tool_arguments(
        "run_command",
        {"command": "echo hi" * 4000},  # > 8000 chars
    )

    assert model is None
    assert err is not None
    assert err["ok"] is False
    assert err["error_type"] == "invalid_arguments"
    assert err["tool"] == "run_command"
    assert err["hint"] == TARGETED_WRITE_FILE_HINT
    assert "write_file" in err["hint"]

    command_problems = _problems_by_field(err, "command")
    assert len(command_problems) == 1
    assert command_problems[0]["code"] == "string_too_long"
    assert "8000" in command_problems[0]["message"]


def test_targeted_hint_fires_for_json_string_arguments() -> None:
    # Raw arguments may arrive as a JSON string; the targeted hint must fire there too.
    raw = json.dumps({"command": "x" * (COMMAND_MAX_LENGTH + 1)})

    model, err = validate_tool_arguments("run_command", raw)

    assert model is None
    assert err is not None
    assert err["hint"] == TARGETED_WRITE_FILE_HINT


def test_command_at_limit_boundary_is_valid() -> None:
    model, err = validate_tool_arguments(
        "run_command", {"command": "x" * COMMAND_MAX_LENGTH}
    )

    assert err is None
    assert model is not None
    assert len(model.command) == COMMAND_MAX_LENGTH


def test_command_just_over_limit_triggers_targeted_hint() -> None:
    model, err = validate_tool_arguments(
        "run_command", {"command": "x" * (COMMAND_MAX_LENGTH + 1)}
    )

    assert model is None
    assert err is not None
    assert err["hint"] == TARGETED_WRITE_FILE_HINT


def test_overlong_command_alongside_other_problems_keeps_targeted_hint() -> None:
    model, err = validate_tool_arguments(
        "run_command",
        {
            "command": "x" * (COMMAND_MAX_LENGTH + 1),
            "cwd": "y" * (CWD_MAX_LENGTH + 1),
            "timeout_seconds": 601,
        },
    )

    assert model is None
    assert err is not None
    assert err["hint"] == TARGETED_WRITE_FILE_HINT
    assert any(p["field"] == "command" for p in err["problems"])


def test_empty_command_keeps_default_hint() -> None:
    model, err = validate_tool_arguments("run_command", {"command": ""})

    assert model is None
    assert err is not None
    assert err["hint"] == DEFAULT_INVALID_ARGS_HINT
    command_problems = _problems_by_field(err, "command")
    assert any(p["code"] == "string_too_short" for p in command_problems)


def test_non_string_command_keeps_default_hint() -> None:
    model, err = validate_tool_arguments("run_command", {"command": 123})

    assert model is None
    assert err is not None
    assert err["hint"] == DEFAULT_INVALID_ARGS_HINT
    command_problems = _problems_by_field(err, "command")
    assert any(p["code"] == "string_type" for p in command_problems)


def test_missing_command_keeps_default_hint() -> None:
    model, err = validate_tool_arguments("run_command", {})

    assert model is None
    assert err is not None
    assert err["hint"] == DEFAULT_INVALID_ARGS_HINT
    assert any(p["field"] == "command" for p in err["problems"])


def test_non_command_field_too_long_keeps_default_hint() -> None:
    # ``cwd`` is a length-capped field, but the targeted hint is scoped to ``command``.
    model, err = validate_tool_arguments(
        "run_command", {"command": "echo hi", "cwd": "y" * (CWD_MAX_LENGTH + 1)}
    )

    assert model is None
    assert err is not None
    assert err["hint"] == DEFAULT_INVALID_ARGS_HINT
    cwd_problems = _problems_by_field(err, "cwd")
    assert any(p["code"] == "string_too_long" for p in cwd_problems)


def test_over_limit_timeout_keeps_default_hint() -> None:
    model, err = validate_tool_arguments(
        "run_command", {"command": "echo hi", "timeout_seconds": 601}
    )

    assert model is None
    assert err is not None
    assert err["hint"] == DEFAULT_INVALID_ARGS_HINT
    assert any(p["field"] == "timeout_seconds" for p in err["problems"])


def test_extra_forbidden_field_keeps_default_hint() -> None:
    model, err = validate_tool_arguments(
        "run_command", {"command": "echo hi", "extra_bad": 1}
    )

    assert model is None
    assert err is not None
    assert err["hint"] == DEFAULT_INVALID_ARGS_HINT
    assert any(p["field"] == "extra_bad" for p in err["problems"])


def test_non_run_command_tool_with_overlong_field_keeps_default_hint() -> None:
    # The targeted hint is scoped to run_command; the same length failure on another
    # tool must not surface it.
    model, err = validate_tool_arguments(
        "read_file", {"path": "x" * (CWD_MAX_LENGTH + 1)}
    )

    assert model is None
    assert err is not None
    assert err["tool"] == "read_file"
    assert err["hint"] == DEFAULT_INVALID_ARGS_HINT


def test_valid_arguments_return_no_hint() -> None:
    model, err = validate_tool_arguments("run_command", {"command": "echo hi"})

    assert err is None
    assert model is not None


def test_non_validation_errors_keep_their_own_hints() -> None:
    # Not part of the targeted hint, but guards against accidental reuse of it.
    model, unknown = validate_tool_arguments("nonexistent_tool", {})
    assert model is None
    assert unknown is not None
    assert unknown["error_type"] == "unknown_tool"
    assert unknown["hint"] != TARGETED_WRITE_FILE_HINT

    model, invalid_json = validate_tool_arguments("run_command", "{bad json")
    assert model is None
    assert invalid_json is not None
    assert invalid_json["error_type"] == "invalid_json"
    assert invalid_json["hint"] != TARGETED_WRITE_FILE_HINT

    model, not_dict = validate_tool_arguments("run_command", [1, 2, 3])
    assert model is None
    assert not_dict is not None
    assert not_dict["error_type"] == "invalid_arguments"
    assert not_dict["hint"] != TARGETED_WRITE_FILE_HINT

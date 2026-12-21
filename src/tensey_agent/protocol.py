"""Stable wire values for the command and streaming interfaces."""

import json
import os
import sys

VERSION = 1
EXIT = {
    "internal_error": 1,
    "invalid_request": 2,
    "invalid_config": 2,
    "not_found": 3,
    "revision_conflict": 4,
    "busy": 5,
    "restart_required": 6,
    "runtime_error": 7,
    "backend_error": 8,
    "timeout": 9,
    "context_overflow": 10,
    "storage_error": 11,
    "io_error": 12,
    "cancelled": 130,
}


class AgentError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class RuntimeSetupError(ValueError):
    pass


class NotFound(ValueError):
    pass


class ContextOverflow(ValueError):
    pass


class OutputClosed(Exception):
    pass


def write(data: bytes) -> None:
    # Avoid flushing pending output at process exit after a broken pipe.
    try:
        while data:
            data = data[os.write(sys.stdout.fileno(), data) :]
    except BrokenPipeError as error:
        raise OutputClosed from error


def send(**fields) -> None:
    packet = json.dumps(
        {"version": VERSION, **fields},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    write((packet + "\n").encode(errors="backslashreplace"))


def failure(code: str, message: str, *, stream: bool, machine: bool) -> int:
    status = EXIT[code]
    error = {"code": code, "message": message, "exit_code": status}
    if stream:
        event = "cancelled" if code == "cancelled" else "error"
        send(event=event, error=error, history_saved=False)
    elif machine:
        send(ok=False, error=error)
    else:
        print(f"tensey-agent: {message}", file=sys.stderr)
    return status

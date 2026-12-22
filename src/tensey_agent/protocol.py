"""Stable wire values for the command and streaming interfaces."""

import json
import os
import sys
from concurrent.futures import Future
from contextlib import contextmanager
from queue import SimpleQueue
from threading import Thread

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
    write(_packet(fields))


def _packet(fields) -> bytes:
    packet = json.dumps(
        {"version": VERSION, **fields},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return (packet + "\n").encode(errors="backslashreplace")


@contextmanager
def stream_output():
    # Keep each JSON line intact if cancellation or the inference deadline interrupts the caller.
    pending = SimpleQueue()

    def run():
        error = None
        while (item := pending.get()) is not None:
            packet, completion = item
            if error is None:
                try:
                    write(packet)
                except (OSError, OutputClosed) as failure:
                    error = failure
            if completion is not None:
                if error is None:
                    completion.set_result(None)
                else:
                    completion.set_exception(error)

    def emit(*, wait=True, **fields):
        completion = Future() if wait else None
        pending.put((_packet(fields), completion))
        if completion is not None:
            completion.result()

    thread = Thread(target=run)
    thread.start()
    try:
        yield emit
    finally:
        pending.put(None)
        thread.join()


def failure(code: str, message: str, *, stream: bool, machine: bool, emit=send) -> int:
    status = EXIT[code]
    error = {"code": code, "message": message, "exit_code": status}
    if stream:
        event = "cancelled" if code == "cancelled" else "error"
        emit(event=event, error=error, history_saved=False)
    elif machine:
        emit(ok=False, error=error)
    else:
        print(f"tensey-agent: {message}", file=sys.stderr)
    return status

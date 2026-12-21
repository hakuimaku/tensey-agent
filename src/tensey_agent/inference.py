"""One request at a time, from prompt validation through slot release."""

import signal
import time
from collections.abc import Callable
from contextlib import contextmanager

from . import runtime, storage
from .client import Client
from .context import build_request


@contextmanager
def _deadline(seconds: float):
    # A socket timeout alone resets on each chunk, so it cannot bound a stream.
    def expired(signum, frame):
        raise RuntimeError("Inference deadline exceeded")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _release(client: Client, service: runtime.Service) -> None:
    # A disconnect can precede actual slot release by several decode steps.
    try:
        with _deadline(2):
            while client.slot()[0]:
                time.sleep(0.05)
    except (OSError, RuntimeError, ValueError):
        runtime.stop_if_current(service)


def ask(
    prompt: str,
    emit: Callable[[bytes, str], None],
    *,
    conversation_id: int | None = None,
) -> None:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    with runtime.inference_session() as (config, service, pid):
        settings = config["runtime"]
        timeout = settings["request_timeout"]
        client = Client(pid, settings["port"], timeout)
        if conversation_id is not None and not config["history"]["enabled"]:
            raise ValueError(
                "History is disabled. Omit --conversation or enable history."
            )
        response = []

        def collect(raw: bytes, content: str) -> None:
            emit(raw, content)
            if content:
                response.append(content)

        submitted = False
        try:
            with _deadline(timeout):
                busy, size = client.slot()
                if busy:
                    raise RuntimeError("Backend slot is busy")
                if size < settings["ctx_size"]:
                    raise RuntimeError("Backend context is smaller than configured")
                body = build_request(
                    config, prompt, conversation_id, client.input_tokens
                )
                runtime.verify_target(service, pid)
                submitted = True
                reason = client.stream(
                    body, collect if conversation_id is not None else emit
                )
                submitted = False
        finally:
            if submitted:
                _release(client, service)
        if conversation_id is not None and reason == "stop":
            answer = "".join(response)
            if answer.strip():
                storage.save_turn(conversation_id, prompt, answer)

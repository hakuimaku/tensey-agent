"""One request at a time, from prompt validation through slot release."""

import json
import signal
import time
from collections.abc import Callable
from contextlib import contextmanager

from . import runtime
from .client import Client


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


def ask(prompt: str, emit: Callable[[bytes, str], None]) -> None:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    with runtime.inference_session() as (config, service, pid):
        settings = config["runtime"]
        timeout = settings["request_timeout"]
        client = Client(pid, settings["port"], timeout)
        messages = []
        if system := config["prompt"]["system"]:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = json.dumps(
            {
                **config["inference"],
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            ensure_ascii=False,
        ).encode()
        submitted = False
        try:
            with _deadline(timeout):
                busy, size = client.slot()
                if busy:
                    raise RuntimeError("Backend slot is busy")
                if size < settings["ctx_size"]:
                    raise RuntimeError("Backend context is smaller than configured")
                count = client.input_tokens(body)
                output = config["inference"]["max_tokens"]
                if count + output > settings["ctx_size"]:
                    raise ValueError(
                        f"Context overflow: {count} input + {output} output exceeds "
                        f"{settings['ctx_size']} tokens"
                    )
                runtime.verify_target(service, pid)
                submitted = True
                client.stream(body, emit)
                submitted = False
        finally:
            if submitted:
                _release(client, service)

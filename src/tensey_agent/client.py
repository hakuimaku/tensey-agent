"""HTTP client for the single managed llama-server slot."""

import http.client
import json
from collections.abc import Callable
from contextlib import contextmanager

from . import runtime
from .protocol import AgentError

CHAT = "/v1/chat/completions"


class BackendError(AgentError):
    def __init__(self, message: str):
        super().__init__("backend_error", message)


def _usage(data: dict) -> dict:
    result = {}
    for source, key in (
        ("prompt_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        value = data.get(source)
        if value is not None and (type(value) is not int or value < 0):
            raise BackendError("Invalid token usage")
        result[key] = value
    return result


class Client:
    def __init__(self, pid: int, port: int, timeout: float):
        self.pid = pid
        self.port = port
        self.timeout = timeout

    @contextmanager
    def _request(self, path: str, body: bytes | None = None):
        connection = http.client.HTTPConnection(
            runtime.HOST, self.port, timeout=self.timeout
        )
        try:
            connection.connect()
            # Recheck after connect, before sending any prompt to the socket.
            if not runtime._owns_listener(self.pid, self.port):
                raise RuntimeError("Runtime listener changed")
            if body is None:
                connection.request("GET", path)
            else:
                connection.request(
                    "POST", path, body, {"Content-Type": "application/json"}
                )
            with connection.getresponse() as response:
                if response.status != 200:
                    detail = response.read(4096).decode("utf-8", errors="replace")
                    raise BackendError(
                        f"{path} returned HTTP {response.status}: {detail}"
                    )
                yield response
        except (
            http.client.HTTPException,
            json.JSONDecodeError,
            UnicodeDecodeError,
            ConnectionError,
        ) as error:
            raise BackendError(f"Backend HTTP failure: {error}") from error
        finally:
            connection.close()

    def slot(self) -> tuple[bool, int]:
        with self._request("/slots") as response:
            slots = json.load(response)
        if (
            not isinstance(slots, list)
            or len(slots) != 1
            or not isinstance(slots[0], dict)
        ):
            raise BackendError("Expected one server slot")
        busy = slots[0].get("is_processing")
        size = slots[0].get("n_ctx")
        if type(busy) is not bool or type(size) is not int or size < 1:
            raise BackendError("Invalid slot state")
        return busy, size

    def input_tokens(self, body: bytes) -> int:
        with self._request(CHAT + "/input_tokens", body) as response:
            data = json.load(response)
        count = data.get("input_tokens") if isinstance(data, dict) else None
        if type(count) is not int or count <= 0:
            raise BackendError("Invalid input token count")
        return count

    def stream(
        self, body: bytes, emit: Callable[[str, str], None]
    ) -> tuple[str, dict | None]:
        with self._request(CHAT, body) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise BackendError("Expected a chat event stream")
            finish_reason = None
            usage = None
            for line in response:
                if not line.strip() or line.startswith(b":"):
                    continue
                if not line.startswith(b"data:"):
                    raise BackendError("Invalid backend event")
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    if not finish_reason:
                        raise BackendError("Stream ended without a finish reason")
                    return finish_reason, usage
                chunk = json.loads(raw)
                if not isinstance(chunk, dict):
                    raise http.client.HTTPException("Invalid chat chunk")
                if "error" in chunk:
                    raise BackendError(f"Backend error: {chunk['error']}")
                if chunk.get("usage") is not None:
                    if not isinstance(chunk["usage"], dict):
                        raise http.client.HTTPException("Invalid token usage")
                    usage = _usage(chunk["usage"])
                choices = chunk.get("choices")
                if (
                    choices == []
                    and finish_reason
                    and isinstance(chunk.get("usage"), dict)
                ):
                    continue
                if (
                    finish_reason
                    or not isinstance(choices, list)
                    or len(choices) != 1
                    or not isinstance(choices[0], dict)
                ):
                    raise BackendError("Unexpected chat choices")
                choice = choices[0]
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    raise http.client.HTTPException("Invalid chat delta")
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None and finish_reason not in (
                    "stop",
                    "length",
                ):
                    raise BackendError(f"Unexpected finish reason: {finish_reason}")
                for field, channel in (
                    ("reasoning_content", "reasoning"),
                    ("content", "content"),
                ):
                    text = delta.get(field)
                    if text is not None and not isinstance(text, str):
                        raise BackendError(f"Invalid {channel} delta")
                    if text:
                        emit(channel, text)
            raise BackendError("Incomplete chat stream")

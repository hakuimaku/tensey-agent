"""HTTP client for the single managed llama-server slot."""

import http.client
import json
from collections.abc import Callable
from contextlib import contextmanager

from . import runtime

CHAT = "/v1/chat/completions"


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
                    raise RuntimeError(
                        f"{path} returned HTTP {response.status}: {detail}"
                    )
                yield response
        except http.client.HTTPException as error:
            raise RuntimeError(f"Backend HTTP failure: {error}") from error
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
            raise RuntimeError("Expected one server slot")
        busy = slots[0].get("is_processing")
        size = slots[0].get("n_ctx")
        if type(busy) is not bool or type(size) is not int or size < 1:
            raise RuntimeError("Invalid slot state")
        return busy, size

    def input_tokens(self, body: bytes) -> int:
        with self._request(CHAT + "/input_tokens", body) as response:
            data = json.load(response)
        count = data.get("input_tokens") if isinstance(data, dict) else None
        if type(count) is not int or count <= 0:
            raise RuntimeError("Invalid input token count")
        return count

    def stream(self, body: bytes, emit: Callable[[bytes, str], None]) -> str:
        with self._request(CHAT, body) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise RuntimeError("Expected a chat event stream")
            finish_reason = None
            for line in response:
                if not line.strip() or line.startswith(b":"):
                    continue
                if not line.startswith(b"data:"):
                    raise RuntimeError("Invalid backend event")
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    if not finish_reason:
                        raise RuntimeError("Stream ended without a finish reason")
                    return finish_reason
                chunk = json.loads(raw)
                if not isinstance(chunk, dict):
                    raise http.client.HTTPException("Invalid chat chunk")
                if "error" in chunk:
                    raise RuntimeError(f"Backend error: {chunk['error']}")
                choices = chunk.get("choices")
                if (
                    choices == []
                    and finish_reason
                    and isinstance(chunk.get("usage"), dict)
                ):
                    emit(raw, "")
                    continue
                if (
                    finish_reason
                    or not isinstance(choices, list)
                    or len(choices) != 1
                    or not isinstance(choices[0], dict)
                ):
                    raise RuntimeError("Unexpected chat choices")
                choice = choices[0]
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    raise http.client.HTTPException("Invalid chat delta")
                content = delta.get("content")
                if content is not None and not isinstance(content, str):
                    raise RuntimeError("Invalid text content")
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None and finish_reason not in (
                    "stop",
                    "length",
                ):
                    raise RuntimeError(f"Unexpected finish reason: {finish_reason}")
                emit(raw, content or "")
            raise RuntimeError("Incomplete chat stream")

import io
import json
import os
import time
import unittest
from contextlib import nullcontext
from email.message import Message
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tensey_agent import inference, runtime, storage
from tensey_agent.client import CHAT, BackendError, Client
from tensey_agent.config import load_config


class InferenceTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(
            patch.dict(
                os.environ, {"XDG_CONFIG_HOME": directory, "XDG_STATE_HOME": directory}
            )
        )
        self.config = load_config()
        self.service = runtime.Service(42, "original", {})
        session = nullcontext((self.config, self.service, 43))
        self.enterContext(
            patch.object(runtime, "inference_session", return_value=session)
        )
        self.verify = self.enterContext(patch.object(runtime, "verify_target"))
        self.client = self.enterContext(patch.object(inference, "Client")).return_value
        self.client.slot.return_value = (False, 4096)
        self.client.input_tokens.return_value = 3072
        self.client.stream.return_value = ("stop", None)

    def test_exact_fit_uses_identical_payload_with_all_sampling_and_prompt(self):
        self.config["prompt"]["system"] = "Ngắn gọn."
        prompt = "  Xin chào\n"
        inference.ask(prompt, Mock())
        body = self.client.input_tokens.call_args.args[0]
        self.assertEqual(self.client.stream.call_args.args[0], body)
        self.assertEqual(
            json.loads(body),
            {
                **self.config["inference"],
                "messages": [
                    {"role": "system", "content": "Ngắn gọn."},
                    {"role": "user", "content": prompt},
                ],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        self.verify.assert_called_once_with(self.service, 43)

    def test_capacity_with_stopped_runtime_stays_offline(self):
        storage.add_memory("Hồ sơ tiếng Việt")
        with (
            patch.object(runtime, "_locked", return_value=nullcontext()),
            patch.object(runtime, "_service", return_value=None),
            patch.object(runtime, "_manage") as manage,
        ):
            result = inference.memory_status()
        self.assertEqual(
            result,
            {
                "enabled": True,
                "status": "unavailable",
                "entries": 1,
                "budget_tokens": 512,
                "used_tokens": None,
                "remaining_tokens": None,
                "over_budget_tokens": None,
                "reason": "runtime_stopped",
            },
        )
        manage.assert_not_called()
        self.client.input_tokens.assert_not_called()

    def test_capacity_recounts_after_edits_and_model_change(self):
        note = storage.add_memory("Arch Linux")
        self.client.input_tokens.side_effect = [20, 550, 30, 40]
        with (
            patch.object(inference, "load_config", return_value=self.config),
            patch.object(
                runtime, "tokenizer_session", return_value=nullcontext(43)
            ) as session,
        ):
            over = inference.memory_status()
            storage.edit_memory(note, "Tôi dùng Linux")
            self.config["model"]["path"] = "/test/second.gguf"
            session.return_value = nullcontext(44)
            ready = inference.memory_status()
        self.assertEqual(
            (
                over["status"],
                over["used_tokens"],
                over["remaining_tokens"],
                over["over_budget_tokens"],
            ),
            ("over_budget", 530, 0, 18),
        )
        self.assertEqual(
            (
                ready["status"],
                ready["used_tokens"],
                ready["remaining_tokens"],
                ready["over_budget_tokens"],
            ),
            ("ready", 10, 502, 0),
        )
        measured = json.loads(self.client.input_tokens.call_args.args[0])
        self.assertTrue(
            measured["messages"][0]["content"].endswith('["Tôi dùng Linux"]')
        )
        self.client.stream.assert_not_called()

    def test_first_title_uses_one_stream_and_preserves_the_answer(self):
        cid = storage.create_conversation()
        self.config["runtime"]["reasoning"] = "on"
        emitted = []

        def stream(body, emit):
            self.assertEqual(body, self.client.input_tokens.call_args.args[0])
            request = json.loads(body)
            self.assertNotIn("grammar", request)
            self.assertIn("TITLE:", request["messages"][0]["content"])
            emit("reasoning", "thinking")
            emit("content", "TIT")
            emit("content", "LE: Sắp xếp nổi bọt")
            emit("content", "\n  Kết quả")
            emit("content", "\n")
            return "stop", None

        self.client.stream.side_effect = stream
        inference.ask("Sort", lambda *args: emitted.append(args), conversation_id=cid)
        self.client.stream.assert_called_once()
        self.assertEqual(
            emitted,
            [("reasoning", "thinking"), ("content", "  Kết quả"), ("content", "\n")],
        )
        with storage.conversation(cid) as (name, turns):
            self.assertEqual(name, "Sắp xếp nổi bọt")
            self.assertEqual(list(turns), [("Sort", "  Kết quả\n")])

        self.client.stream.side_effect = None
        inference.ask("More", Mock(), conversation_id=cid)
        self.assertNotIn(b"TITLE:", self.client.stream.call_args.args[0])

    def test_title_fallback_and_manual_rename(self):
        for rename in (False, True):
            cid = storage.create_conversation()

            def stream(body, emit, rename=rename, cid=cid):
                if rename:
                    storage.rename_conversation(cid, "My title")
                    emit("content", "TITLE: Suggested\n")
                emit("content", "Answer")
                return "stop", None

            self.client.stream.side_effect = stream
            inference.ask("  Hello\n  world ", Mock(), conversation_id=cid)
            with storage.conversation(cid) as (name, turns):
                self.assertEqual(name, "My title" if rename else "Hello world")
                self.assertEqual(list(turns), [("  Hello\n  world ", "Answer")])

    def test_only_complete_turns_are_saved(self):
        cid = storage.create_conversation()
        prompt = "  Hello\n"

        def stream(body, emit):
            emit("reasoning", "trace")
            emit("content", " Xin")
            emit("content", " chào\n")
            return "stop", None

        self.client.stream.side_effect = stream
        self.assertTrue(
            inference.ask(prompt, Mock(), conversation_id=cid)["history_saved"]
        )
        self.assertFalse(inference.ask(prompt, Mock())["history_saved"])
        self.assertEqual(len(storage.conversations()), 1)
        with storage.conversation(cid) as (_, turns):
            self.assertEqual(list(turns), [(prompt, " Xin chào\n")])

    def test_interrupted_or_truncated_output_never_creates_a_turn(self):
        cid = storage.create_conversation()
        for error in (KeyboardInterrupt, RuntimeError, BrokenPipeError):

            def fail(body, emit, failure=error):
                emit("content", "TITLE: Incomplete\npartial")
                raise failure

            self.client.stream.side_effect = fail
            with self.subTest(error=error), self.assertRaises(error):
                inference.ask("hello", Mock(), conversation_id=cid)

        def truncated(body, emit):
            emit("content", "TITLE: Incomplete\npartial")
            return "length", None

        self.client.stream.side_effect = truncated
        inference.ask("hello", Mock(), conversation_id=cid)
        self.client.stream.side_effect = None
        self.client.stream.return_value = ("stop", None)
        inference.ask("hello", Mock(), conversation_id=cid)
        with storage.conversation(cid) as (name, turns):
            self.assertEqual(name, "Untitled")
            self.assertEqual(list(turns), [])

    def test_disabled_history_rejects_explicit_conversation(self):
        self.config["history"]["enabled"] = False
        with (
            patch.object(storage, "conversation") as lookup,
            self.assertRaisesRegex(ValueError, "disabled"),
        ):
            inference.ask("hello", Mock(), conversation_id=1)
        lookup.assert_not_called()
        self.client.stream.assert_not_called()

    def test_overflow_rejected_before_generation(self):
        self.client.input_tokens.return_value = 3073
        with self.assertRaisesRegex(ValueError, "3073 input .*1024 output"):
            inference.ask("hello", Mock())
        self.client.stream.assert_not_called()

    def test_busy_or_smaller_slot(self):
        for state in ((True, 4096), (False, 2048)):
            self.client.slot.return_value = state
            with self.assertRaises(RuntimeError):
                inference.ask("hello", Mock())
        self.client.input_tokens.assert_not_called()
        self.client.stream.assert_not_called()

    def test_runtime_replaced_after_count(self):
        self.verify.side_effect = RuntimeError("Runtime changed")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            inference.ask("hello", Mock())
        self.client.stream.assert_not_called()

    def test_cancellation_waits_for_idle(self):
        self.client.slot.side_effect = [(False, 4096), (True, 4096), (False, 4096)]
        self.client.stream.side_effect = KeyboardInterrupt
        with (
            patch.object(runtime, "stop_if_current") as stop,
            self.assertRaises(KeyboardInterrupt),
        ):
            inference.ask("hello", Mock())
        self.assertEqual(self.client.slot.call_count, 3)
        stop.assert_not_called()

    def test_failed_release_only_stops_original_service(self):
        self.client.slot.side_effect = [(False, 4096), OSError("no slot response")]
        self.client.stream.side_effect = BrokenPipeError
        with (
            patch.object(runtime, "_service", return_value=self.service),
            patch.object(runtime, "_stop") as stop,
            self.assertRaises(BrokenPipeError),
        ):
            inference.ask("hello", Mock())
        stop.assert_called_once()
        with (
            patch.object(
                runtime, "_service", return_value=runtime.Service(42, "new", {})
            ),
            patch.object(runtime, "_stop") as stop,
        ):
            runtime.stop_if_current(self.service)
        stop.assert_not_called()

    def test_cancellation_survives_unit_collection(self):
        for result in (
            {"LoadState": "not-found"},
            {"LoadState": "loaded", "InvocationID": "other"},
        ):
            self.client.slot.side_effect = [(False, 4096), OSError("no slot response")]
            self.client.stream.side_effect = KeyboardInterrupt
            with (
                self.subTest(result=result),
                patch.object(runtime, "_service", return_value=self.service),
                patch.object(runtime.os, "pidfd_open", side_effect=ProcessLookupError),
                patch.object(runtime, "_unit", return_value=result) as unit,
                self.assertRaises(KeyboardInterrupt),
            ):
                inference.ask("hello", Mock())
            unit.assert_called_once()

    def test_backend_error_survives_failed_cleanup(self):
        self.client.slot.side_effect = [(False, 4096), OSError("no slot response")]
        self.client.stream.side_effect = BackendError("Incomplete chat stream")
        with (
            patch.object(
                runtime, "_service", side_effect=FileNotFoundError("supervisor gone")
            ),
            self.assertRaisesRegex(BackendError, "^Incomplete chat stream$"),
        ):
            inference.ask("hello", Mock())

    def test_confirmed_runtime_failure_reaches_the_chat_error(self):
        self.client.stream.side_effect = BackendError("Incomplete chat stream")
        reason = "Model stopped (llama-server exited with status 1)."
        with (
            patch.object(runtime, "failure_reason", return_value=reason) as lookup,
            self.assertRaises(BackendError) as raised,
        ):
            inference.ask("hello", Mock())
        self.assertEqual(str(raised.exception), reason)
        lookup.assert_called_once_with(self.service)

    def test_deadline_interrupts_a_continuous_stream(self):
        self.config["runtime"]["request_timeout"] = 0.05

        def produce(body, emit):
            for _ in range(100):
                emit("content", "a")
                time.sleep(0.01)

        self.client.stream.side_effect = produce
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            inference.ask("hello", Mock())
        self.assertEqual(self.client.slot.call_count, 2)


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.owned = self.enterContext(
            patch.object(runtime, "_owns_listener", return_value=True)
        )
        self.connection = self.enterContext(
            patch("http.client.HTTPConnection")
        ).return_value
        self.client = Client(43, 8090, 1)

    def respond(self, body, status=200):
        response = io.BytesIO(body)
        response.status = status
        response.headers = Message()
        response.headers["Content-Type"] = "text/event-stream"
        self.connection.getresponse.return_value = response

    def test_normalize_backend_chunks_and_preserve_content(self):
        chunks = [
            b'{"choices":[{"delta":{"role":"assistant","content":null}}]}',
            b'{"choices":[{"delta":{"reasoning_content":"trace"}}]}',
            json.dumps({"choices": [{"delta": {"content": " Xin chào\n"}}]}).encode(),
            b'{"choices":[{"delta":{},"finish_reason":"stop"}]}',
            b'{"choices":[],"usage":{"prompt_tokens":17}}',
        ]
        self.respond(
            b": ping\n\n"
            + b"".join(b"data: " + c + b"\n\n" for c in chunks)
            + b"data: [DONE]\n\n"
        )
        events = []
        reason, usage = self.client.stream(
            b"{}", lambda channel, text: events.append((channel, text))
        )
        self.assertEqual(reason, "stop")
        self.assertEqual(
            usage, {"input_tokens": 17, "output_tokens": None, "total_tokens": None}
        )
        self.assertEqual(events, [("reasoning", "trace"), ("content", " Xin chào\n")])
        self.assertEqual(self.connection.request.call_args.args[:2], ("POST", CHAT))

    def test_backend_error_and_incomplete_stream(self):
        for data in (
            b'{"error":{"message":"failed"}}',
            b"[]",
            b"invalid",
            b"[DONE]",
            b'{"choices":[{"delta":{},"finish_reason":"stop"}]}',
        ):
            self.respond(b"data: " + data + b"\n\n")
            with self.subTest(data=data), self.assertRaises((RuntimeError, ValueError)):
                self.client.stream(b"{}", Mock())
            self.assertTrue(self.connection.getresponse.return_value.closed)

    def test_http_failure_and_invalid_token_count(self):
        self.respond(b"unavailable", 503)
        with self.assertRaisesRegex(RuntimeError, "503"):
            self.client.input_tokens(b"{}")
        self.respond(b'{"input_tokens":true}')
        with self.assertRaisesRegex(RuntimeError, "token count"):
            self.client.input_tokens(b"{}")
        self.assertEqual(
            self.connection.request.call_args.args[1], CHAT + "/input_tokens"
        )

    def test_broken_backend_pipe_is_a_backend_failure(self):
        self.connection.request.side_effect = BrokenPipeError
        with self.assertRaises(BackendError):
            self.client.stream(b"{}", Mock())

    def test_no_data_sent_to_foreign_listener(self):
        self.owned.return_value = False
        with self.assertRaisesRegex(RuntimeError, "listener"):
            self.client.input_tokens(b"private")
        self.connection.request.assert_not_called()
        self.connection.close.assert_called_once()

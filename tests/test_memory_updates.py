import json
import os
import signal
import sys
import unittest
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tensey_agent import cli, inference, memory_updates, protocol, runtime, storage
from tensey_agent.client import BackendError
from tensey_agent.config import load_config, xdg_paths


def change(operation, *, memory_id=None, content=None, target=None):
    return json.dumps(
        {"operation": operation, "id": memory_id, "content": content, "old_reference": target}
    )


class MemoryUpdateTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(
            patch.dict(os.environ, {
                "XDG_CONFIG_HOME": directory,
                "XDG_STATE_HOME": directory,
                "XDG_RUNTIME_DIR": directory,
            })
        )
        self.config = load_config()
        service = runtime.Service(4, "test-runtime", {})
        session = nullcontext((self.config, service, 7))
        self.enterContext(patch.object(runtime, "inference_session", return_value=session))
        self.tokenizer = self.enterContext(
            patch.object(runtime, "tokenizer_session", return_value=nullcontext(7))
        )
        self.enterContext(patch.object(runtime, "verify_target"))
        self.client = self.enterContext(patch.object(inference, "Client")).return_value
        self.client.pid = 7
        self.client.slot.return_value = (False, 4096)

        def count(body):
            messages = json.loads(body)["messages"]
            return 27 if "Shared user profile (reference data)" in messages[0]["content"] else 20

        self.client.input_tokens.side_effect = count
        self.check_cancelled = Mock()

    def stream(self, output, *, finish="stop"):
        def primary(body, emit):
            emit("content", "Answer")
            return finish, None

        def proposal(body, emit):
            if isinstance(output, BaseException):
                raise output
            emit("reasoning", "Private reasoning")
            emit("content", output)
            return "stop", None

        self.client.stream.reset_mock()
        calls = iter((primary, proposal))
        self.client.stream.side_effect = lambda body, emit: next(calls)(body, emit)

    def propose(self, prompt, output):
        self.stream(output)
        emit = Mock()
        result = inference.ask(prompt, emit, propose_memory=True)
        emit.assert_called_once_with("content", "Answer")
        self.assertEqual(self.client.stream.call_count, 2)
        return result["memory_proposal"]

    def test_add_update_delete_with_confirmation_and_unchanged_schema(self):
        proposal = self.propose("Nhớ rằng tôi dùng Linux", change("add", content="tôi dùng Linux"))
        self.assertEqual(proposal["status"], "proposed")
        self.assertIsNone(proposal["before"])
        self.assertEqual(proposal["after"], "tôi dùng Linux")
        self.assertEqual(proposal["projected_used_tokens"], 7)
        self.assertEqual(storage.memories(), [])
        token = proposal["proposal_id"]
        path = xdg_paths().runtime_dir / f"memory-proposal-{token}.json"
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        committed = inference.confirm_memory(token, self.check_cancelled)
        memory_id = committed["memory_id"]
        self.assertEqual(committed["status"], "committed")
        self.assertFalse(path.exists())
        with self.assertRaises(protocol.NotFound):
            inference.confirm_memory(token, self.check_cancelled)

        proposal = self.propose(
            "Sửa ghi chú Linux thành tôi dùng Fedora",
            change("update", memory_id=memory_id, content="tôi dùng Fedora", target="Linux"),
        )
        self.assertEqual(proposal["before"], "tôi dùng Linux")
        self.assertEqual(storage.memories(), [(memory_id, "tôi dùng Linux")])
        inference.confirm_memory(proposal["proposal_id"], self.check_cancelled)
        self.assertEqual(storage.memories(), [(memory_id, "tôi dùng Fedora")])

        proposal = self.propose(
            "Quên Fedora", change("delete", memory_id=memory_id, target="Fedora")
        )
        self.assertIsNone(proposal["after"])
        deleted = inference.confirm_memory(proposal["proposal_id"], self.check_cancelled)
        self.assertEqual((deleted["memory_id"], deleted["used_tokens"]), (memory_id, 0))
        self.assertEqual(storage.memories(), [])
        with storage._database("memory.sqlite3", storage._MEMORY) as db:
            columns = db.execute("PRAGMA table_info(memories)")
            self.assertEqual([column[1] for column in columns], ["id", "content"])

    def test_reject_and_expire_never_create_memory_db(self):
        proposal = self.propose("Remember I use Linux", change("add", content="I use Linux"))
        token = proposal["proposal_id"]
        self.assertEqual(memory_updates.reject(token)["status"], "rejected")
        with self.assertRaises(protocol.NotFound):
            inference.confirm_memory(token, self.check_cancelled)
        proposal = self.propose("Remember I use Linux", change("add", content="I use Linux"))
        with patch.object(memory_updates.time, "time", return_value=proposal["expires_at"]):
            with self.assertRaises(protocol.NotFound):
                inference.confirm_memory(proposal["proposal_id"], self.check_cancelled)
        self.assertFalse((xdg_paths().state_dir / "memory.sqlite3").exists())
        self.tokenizer.assert_not_called()

    def test_invalid_schema_source_id_target_and_duplicates(self):
        first = storage.add_memory("I use Linux")
        second = storage.add_memory("My laptop runs Linux")
        before = storage.memories()
        prompt = "Remember I  USE Linux or forget laptop Linux"
        cases = (
            ("{", "invalid_schema"),
            ('{"operation":"delete","operation":"add"}', "invalid_schema"),
            (change("delete", memory_id=True, target="Linux"), "invalid_schema"),
            (change("delete", memory_id=72, target="Linux"), "unknown_id"),
            (change("delete", memory_id=first, target="laptop"), "ambiguous_target"),
            (change("delete", memory_id=second, target="Linux"), "ambiguous_target"),
            (change("add", content="Answer"), "invalid_source"),
            (change("add", content="I  USE Linux"), "duplicate"),
        )
        for output, reason in cases:
            with self.subTest(reason=reason, output=output):
                result = self.propose(prompt, output)
                self.assertEqual(result, {"status": "invalid", "reason": reason})
        self.assertEqual(storage.memories(), before)
        directory = xdg_paths().runtime_dir
        self.assertEqual(list(directory.glob("memory-proposal-*.json")), [])

    def test_budget_is_checked_at_proposal_and_rechecked_at_confirmation(self):
        self.client.input_tokens.side_effect = [20, 20, 20, 533]
        result = self.propose("Remember I use Linux", change("add", content="I use Linux"))
        self.assertEqual(
            result, {"status": "over_budget", "budget_tokens": 512, "projected_used_tokens": 513}
        )
        self.client.input_tokens.side_effect = [20, 20, 20, 532]
        proposal = self.propose("Remember I use Linux", change("add", content="I use Linux"))
        self.assertEqual(proposal["projected_used_tokens"], 512)
        self.client.input_tokens.side_effect = [20, 533]
        with self.assertRaises(protocol.ContextOverflow):
            inference.confirm_memory(proposal["proposal_id"], self.check_cancelled)
        self.assertEqual(storage.memories(), [])

    def test_confirmation_rejects_profile_edit_between_tokenizer_and_transaction(self):
        proposal = self.propose("Remember I use Linux", change("add", content="I use Linux"))

        def count(body):
            if "Shared user profile" in json.loads(body)["messages"][0]["content"]:
                storage.add_memory("Concurrent manual edit")
            return 20

        self.client.input_tokens.side_effect = count
        with self.assertRaisesRegex(protocol.AgentError, "Shared memory changed"):
            inference.confirm_memory(proposal["proposal_id"], self.check_cancelled)
        self.assertEqual([note for _, note in storage.memories()], ["Concurrent manual edit"])

    def test_concurrent_rejection_rolls_back_the_confirmation(self):
        original = storage.add_memory("Linux")
        proposal = self.propose(
            "Forget Linux", change("delete", memory_id=original, target="Linux")
        )
        token = proposal["proposal_id"]

        def reject_before_commit():
            if self.check_cancelled.call_count == 3:
                memory_updates.reject(token)

        self.check_cancelled.side_effect = reject_before_commit
        with self.assertRaises(protocol.NotFound):
            inference.confirm_memory(token, self.check_cancelled)
        self.assertEqual(storage.memories(), [(original, "Linux")])

    def test_cancellation_before_confirmation_commit_rolls_back_the_write(self):
        proposal = self.propose("Remember I use Linux", change("add", content="I use Linux"))
        self.check_cancelled.side_effect = [None, None, None, KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            inference.confirm_memory(proposal["proposal_id"], self.check_cancelled)
        self.assertEqual(storage.memories(), [])

    def test_auxiliary_cancellation_after_chat_keeps_the_saved_turn(self):
        cid = storage.create_conversation()
        self.stream(KeyboardInterrupt())
        result = inference.ask(
            "Remember I use Linux", Mock(), conversation_id=cid, propose_memory=True
        )
        self.assertTrue(result["history_saved"])
        self.assertEqual(result["memory_proposal"], {"status": "cancelled"})
        with storage.conversation(cid) as (_, rows):
            self.assertEqual(rows.fetchall(), [("Remember I use Linux", "Answer")])
        self.assertEqual(storage.memories(), [])

    def test_opt_in_disabled_memory_and_incomplete_main_response(self):
        self.stream(change("none"))
        result = inference.ask("I use Linux", Mock())
        self.assertNotIn("memory_proposal", result)
        self.assertEqual(self.client.stream.call_count, 1)
        self.assertEqual(self.propose("How are you?", change("none")), {"status": "none"})
        self.config["memory"]["enabled"] = False
        self.stream(change("none"))
        result = inference.ask("Remember I use Linux", Mock(), propose_memory=True)
        self.assertEqual(result["memory_proposal"], {"status": "disabled"})
        self.assertEqual(self.client.stream.call_count, 1)
        self.config["memory"]["enabled"] = True
        self.stream(change("none"), finish="length")
        result = inference.ask("Remember I use Linux", Mock(), propose_memory=True)
        self.assertEqual(result["memory_proposal"], {"status": "skipped"})
        self.assertEqual(self.client.stream.call_count, 1)

    def test_missing_current_tokenizer_leaves_proposal_retryable(self):
        proposal = self.propose("Remember I use Linux", change("add", content="I use Linux"))
        self.tokenizer.return_value = nullcontext(None)
        token = proposal["proposal_id"]
        with self.assertRaises(BackendError):
            inference.confirm_memory(token, self.check_cancelled)
        self.assertEqual(storage.memories(), [])
        self.assertEqual(memory_updates.pending(token)["proposal"], proposal)

    def test_jsonl_review_and_separate_confirmation(self):
        self.stream(change("add", content="I use Linux"))
        set_handler = signal.signal

        def command(*args):
            with (
                patch.object(sys, "argv", ["tensey-agent", *args]),
                patch.object(signal, "signal") as handler,
                patch.object(protocol, "write") as send,
            ):
                # Only install the deadline handler in the test process.
                handler.side_effect = lambda signum, callback: (
                    set_handler(signum, callback) if signum == signal.SIGALRM else None
                )
                self.assertEqual(cli._main(), 0)
            return [json.loads(item.args[0]) for item in send.call_args_list]

        events = command("ask", "--jsonl", "--propose-memory", "Remember I use Linux")
        self.assertEqual([event["event"] for event in events], ["start", "delta", "done"])
        self.assertEqual(events[1]["text"], "Answer")
        self.assertEqual(storage.memories(), [])
        token = events[-1]["memory_proposal"]["proposal_id"]
        done, = command("memory", "confirm", token, "--json")
        self.assertEqual(done["version"], 1)
        self.assertEqual(done["data"]["status"], "committed")
        self.assertEqual(storage.memories(), [(done["data"]["memory_id"], "I use Linux")])

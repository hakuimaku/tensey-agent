import json
import os
import sqlite3
import unittest
from contextlib import closing
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tensey_agent import storage
from tensey_agent.client import BackendError
from tensey_agent.config import load_config, xdg_paths
from tensey_agent.context import build_request


class ContextTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(
            patch.dict(os.environ, {"XDG_CONFIG_HOME": root, "XDG_STATE_HOME": root})
        )
        self.config = load_config()
        self.config["prompt"]["system"] = "Answer briefly."
        self.config["inference"]["max_tokens"] = 20
        self.config["runtime"]["ctx_size"] = 100
        self.cid = storage.create_conversation()

    def test_separate_files_and_cascade(self):
        storage.rename_conversation(self.cid, "Alice's chat")
        storage.save_turn(self.cid, "Hello", "Xin chào")
        self.assertEqual(storage.conversations(), [(self.cid, "Alice's chat")])
        mid = storage.add_memory("Tôi dùng Linux")
        storage.edit_memory(mid, "I use Arch Linux")
        storage.delete_conversation(self.cid)
        new_id = storage.create_conversation()
        self.assertNotEqual(new_id, self.cid)
        with self.assertRaises(sqlite3.IntegrityError):
            storage.save_turn(self.cid, "late", "response")
        with closing(sqlite3.connect(xdg_paths().state_dir / "history.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM turns").fetchone()[0], 0)
        self.assertTrue((xdg_paths().state_dir / "memory.sqlite3").is_file())
        self.assertEqual(storage.memories(), [(mid, "I use Arch Linux")])
        storage.delete_memory(mid)
        self.assertEqual(storage.memories(), [])
        self.assertEqual(storage.conversations(), [(new_id, "Untitled")])

    def test_invalid_writes_and_unknown_records(self):
        with self.assertRaises(ValueError):
            storage.rename_conversation(self.cid, " ")
        with self.assertRaises(ValueError):
            storage.add_memory("\n")
        with self.assertRaises(ValueError):
            storage.edit_memory(42, "new")
        with self.assertRaises(ValueError):
            storage.delete_memory(42)
        with self.assertRaises(ValueError):
            storage.delete_conversation(42)
        with self.assertRaises(ValueError), storage.conversation(42):
            pass

    def test_profile_priority_and_order_at_exact_context_limit(self):
        for i in range(3):
            storage.save_turn(self.cid, f"q{i}", f"a{i}")
        storage.add_memory("Đà Nẵng")
        storage.add_memory("Linux")
        self.config["history"]["max_context_tokens"] = 50
        self.config["memory"]["max_context_tokens"] = 30
        prompt = "  How are you?\n"
        count = Mock(side_effect=[20, 50, 65, 36, 80, 51])
        body, memory = build_request(self.config, prompt, self.cid, count)
        messages = json.loads(body)["messages"]
        self.assertEqual(count.call_args_list[-2].args[0], body)
        self.assertEqual(
            memory, {"status": "used", "budget_tokens": 30, "used_tokens": 29}
        )
        self.assertEqual(
            [m["role"] for m in messages],
            ["system", "user", "assistant", "user", "assistant", "user"],
        )
        self.assertTrue(messages[0]["content"].startswith("Answer briefly."))
        self.assertTrue(messages[0]["content"].endswith('["Linux", "Đà Nẵng"]'))
        self.assertEqual(
            [m["content"] for m in messages[1:]], ["q1", "a1", "q2", "a2", prompt]
        )

    def test_over_budget_profile_is_skipped_entirely(self):
        storage.save_turn(self.cid, "first", "one")
        storage.save_turn(self.cid, "second", "two")
        storage.add_memory("Arch Linux workstation")
        storage.add_memory("Linux")
        self.config["memory"]["max_context_tokens"] = 12
        count = Mock(side_effect=[30, 55, 67, 81])
        body, memory = build_request(self.config, "Arch Linux", self.cid, count)
        messages = json.loads(body)["messages"]
        self.assertEqual(
            [m["content"] for m in messages[1:]], ["second", "two", "Arch Linux"]
        )
        self.assertEqual(messages[0]["content"], "Answer briefly.")
        self.assertEqual(
            memory, {"status": "over_budget", "budget_tokens": 12, "used_tokens": 0}
        )
        self.assertEqual(len(storage.memories()), 2)

    def test_insufficient_context_keeps_profile_on_disk(self):
        storage.add_memory("Linux")
        body, memory = build_request(
            self.config, "Hello", None, Mock(side_effect=[78, 81])
        )
        self.assertEqual(memory["status"], "insufficient_context")
        self.assertEqual(memory["used_tokens"], 0)
        self.assertEqual(json.loads(body)["messages"][0]["content"], "Answer briefly.")
        self.assertEqual(len(storage.memories()), 1)

    def test_history_cannot_increase_profile_cost_past_budget(self):
        storage.add_memory("Linux")
        storage.save_turn(self.cid, "older", "old answer")
        storage.save_turn(self.cid, "recent", "new answer")
        self.config["memory"]["max_context_tokens"] = 20
        count = Mock(side_effect=[15, 30, 50, 30, 60, 39])
        body, memory = build_request(self.config, "Hello", self.cid, count)
        messages = json.loads(body)["messages"]
        self.assertEqual(memory["used_tokens"], 20)
        self.assertEqual(
            [m["content"] for m in messages[1:]], ["recent", "new answer", "Hello"]
        )

    def test_optional_profile_count_failure_uses_verified_base(self):
        storage.add_memory("Linux")
        count = Mock(side_effect=[35, BackendError("Optional tokenizer failure")])
        body, memory = build_request(self.config, "Hello", None, count)
        self.assertEqual(memory["status"], "unavailable")
        self.assertEqual(body, count.call_args_list[0].args[0])

    def test_disabled_memory_and_no_conversation_skip_storage(self):
        self.config["memory"]["enabled"] = False
        with (
            patch.object(storage, "memories") as notes,
            patch.object(storage, "conversation") as turns,
        ):
            body, memory = build_request(self.config, "Hello", None, lambda _: 78)
        self.assertEqual(len(json.loads(body)["messages"]), 2)
        self.assertEqual(memory["status"], "disabled")
        notes.assert_not_called()
        turns.assert_not_called()

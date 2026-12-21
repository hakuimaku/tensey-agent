import json
import os
import sqlite3
import unittest
from contextlib import closing
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tensey_agent import storage
from tensey_agent.config import load_config, xdg_paths
from tensey_agent.context import build_request, relevant_memories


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

    def test_ranking_matches_words_case_and_vietnamese_diacritics(self):
        storage.add_memory("Đà Nẵng")
        storage.add_memory("I use Arch Linux")
        storage.add_memory("My Linux workstation")
        storage.add_memory("Archives")
        self.assertEqual(relevant_memories("Tôi ở DA NANG."), ["Đà Nẵng"])
        self.assertEqual(
            relevant_memories("Which ARCH Linux?"),
            ["I use Arch Linux", "My Linux workstation"],
        )
        self.assertEqual(relevant_memories("arch"), ["I use Arch Linux"])
        self.assertEqual(relevant_memories("what is my ..."), [])

    def test_history_priority_and_order_at_exact_context_limit(self):
        for i in range(3):
            storage.save_turn(self.cid, f"q{i}", f"a{i}")
        storage.add_memory("Arch Linux")
        storage.add_memory("Linux")
        self.config["history"]["max_context_tokens"] = 40
        self.config["memory"]["max_context_tokens"] = 50
        prompt = "  Arch Linux?\n"
        # Full input costs 30 tokens plus 20 per pair and 10 per note.
        count = Mock(side_effect=[30, 50, 70, 80])
        body = build_request(self.config, prompt, self.cid, count)
        messages = json.loads(body)["messages"]
        self.assertEqual(count.call_args.args[0], body)
        self.assertEqual(
            [m["role"] for m in messages],
            ["system", "user", "assistant", "user", "assistant", "user"],
        )
        self.assertTrue(messages[0]["content"].startswith("Answer briefly."))
        self.assertTrue(messages[0]["content"].endswith('["Arch Linux"]'))
        self.assertEqual(
            [m["content"] for m in messages[1:]], ["q1", "a1", "q2", "a2", prompt]
        )

    def test_drop_whole_turn_and_skip_oversized_note(self):
        storage.save_turn(self.cid, "first", "one")
        storage.save_turn(self.cid, "second", "two")
        storage.add_memory("Arch Linux workstation")
        storage.add_memory("Linux")
        self.config["memory"]["max_context_tokens"] = 12
        count = Mock(side_effect=[30, 55, 81, 68, 67])
        body = build_request(self.config, "Arch Linux", self.cid, count)
        messages = json.loads(body)["messages"]
        self.assertEqual(
            [m["content"] for m in messages[1:]], ["second", "two", "Arch Linux"]
        )
        self.assertTrue(messages[0]["content"].endswith('["Linux"]'))

    def test_disabled_memory_and_no_conversation_skip_storage(self):
        self.config["memory"]["enabled"] = False
        with (
            patch.object(storage, "memories") as notes,
            patch.object(storage, "conversation") as turns,
        ):
            body = build_request(self.config, "Hello", None, lambda _: 78)
        self.assertEqual(len(json.loads(body)["messages"]), 2)
        notes.assert_not_called()
        turns.assert_not_called()

import json
import os
import signal
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tensey_agent import cli, config, protocol
from tensey_agent.client import BackendError
from tensey_agent.config import get_config, load_config, update_config, xdg_paths


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "XDG_CONFIG_HOME": root,
                    "XDG_STATE_HOME": root,
                    "XDG_DATA_HOME": root,
                    "XDG_RUNTIME_DIR": root,
                },
            )
        )
        self.path = xdg_paths().config_file

    def cli(self, *args, body=None, code=0):
        payload = body if isinstance(body, str) else json.dumps(body)
        result = subprocess.run(
            [sys.executable, "-m", "tensey_agent", *args],
            input=payload,
            text=True,
            capture_output=True,
            timeout=8,
            check=False,
        )
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        self.assertEqual(result.stderr, "")
        reply = json.loads(result.stdout)
        self.assertEqual(reply["version"], 1)
        self.assertEqual(reply["ok"], not code)
        if code:
            self.assertEqual(reply["error"]["exit_code"], code)
            return reply["error"]["code"]
        return reply["data"]

    def test_source_cli_without_site_packages(self):
        package = Path(__file__).resolve().parents[1] / "src" / "tensey_agent"
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", package, "config", "get"],
            cwd=self.path.parent.parent,
            capture_output=True,
            timeout=5,
            check=True,
        )
        self.assertEqual(json.loads(result.stdout)["data"], get_config())

    def test_every_setting_can_round_trip_through_cli(self):
        initial = self.cli("config", "get")
        fields = self.cli("config", "schema")["fields"]
        self.assertEqual(set(fields), set(initial["values"]))
        replacements = {
            "model.path": "models/custom.gguf",
            "runtime.server_bin": "bin/custom",
            "runtime.chat_template": 'hello "\\\\\n{{message}}',
            "prompt.system": 'Xin chào 🥝\n"\\\b\t\r\f\0\x7f',
        }
        changes = {}
        expected_restart = set()
        for section, settings in initial["values"].items():
            self.assertEqual(set(settings), set(fields[section]))
            changes[section] = {}
            for key, value in settings.items():
                field = fields[section][key]
                name = f"{section}.{key}"
                self.assertEqual(value, field["default"])
                self.assertTrue(field["description"])
                if section in ("runtime", "model", "safety"):
                    expected_restart.add(name)
                self.assertEqual(field["restart_required"], name in expected_restart)
                if "enum" in field:
                    new = next(v for v in field["enum"] if v != value)
                elif field["type"] == "boolean":
                    new = not value
                elif field["type"] == "integer":
                    new = value + 1
                elif field["type"] == "number":
                    new = value / 2
                else:
                    self.assertEqual(field["type"], "string")
                    new = replacements[name]
                changes[section][key] = new
        request = {"revision": initial["revision"], "changes": changes}
        preview = self.cli("config", "validate", "--stdin", body=request)
        self.assertFalse(self.path.exists())
        self.assertEqual(preview["values"], changes)
        self.assertEqual(len(preview["changed"]), 29)
        self.assertEqual(set(preview["restart_fields"]), expected_restart)
        self.assertTrue(preview["restart_required"])
        saved = self.cli("config", "set", "--stdin", body=request)
        self.assertNotEqual(saved["revision"], initial["revision"])
        self.assertEqual(saved["values"], changes)
        self.assertEqual(self.cli("config", "get")["values"], changes)
        self.assertEqual(
            load_config()["model"]["path"],
            str(xdg_paths().data_dir / "models/custom.gguf"),
        )
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(load_config()["prompt"], changes["prompt"])

    def test_invalid_and_stale_requests_leave_bytes_untouched(self):
        self.path.parent.mkdir()
        original = b"# keep me\n[runtime]\nport = 9000\n"
        self.path.write_bytes(original)
        rev = get_config()["revision"]
        for body in (
            "{",
            '{"revision":"x","changes":{},"changes":{}}',
            {"changes": {"runtime": {"threads": 7}}},
            {"revision": rev, "changes": {"bad": {"foo": 1}}},
            {"revision": rev, "changes": {"runtime": {"port": True}}},
            {
                "revision": rev,
                "changes": {"prompt": {"system": "changed"}, "inference": {"top_p": 2}},
            },
        ):
            with self.subTest(body=body):
                self.assertEqual(
                    self.cli("config", "set", "--stdin", body=body, code=2),
                    "invalid_config",
                )
                self.assertEqual(self.path.read_bytes(), original)
        req = {"revision": rev, "changes": {"runtime": {"port": 9000}}}
        self.assertEqual(self.cli("config", "set", "--stdin", body=req)["changed"], [])
        self.assertEqual(self.path.read_bytes(), original)
        self.path.write_bytes(original + b"# concurrent edit\n")
        self.assertEqual(
            self.cli("config", "set", "--stdin", body=req, code=4), "revision_conflict"
        )
        self.assertEqual(self.path.read_bytes(), original + b"# concurrent edit\n")

    def test_write_failure_and_late_edit(self):
        self.path.parent.mkdir()
        self.path.write_text("runtime.port=9000")
        req = {
            "revision": get_config()["revision"],
            "changes": {"inference": {"seed": 44}},
        }
        with (
            patch.object(os, "replace", side_effect=OSError("failed")),
            self.assertRaises(OSError),
        ):
            update_config(req, write=True)
        self.assertEqual(self.path.read_text(), "runtime.port=9000")
        with (
            patch.object(
                os,
                "fsync",
                side_effect=lambda fd: self.path.write_text("runtime.port=8888"),
            ),
            self.assertRaises(config.RevisionConflict),
        ):
            update_config(req, write=True)
        self.assertEqual(self.path.read_text(), "runtime.port=8888")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_two_writers_one_revision(self):
        rev = get_config()["revision"]
        processes = [
            self.enterContext(
                subprocess.Popen(
                    [sys.executable, "-m", "tensey_agent", "config", "set", "--stdin"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(2)
        ]
        for pid, seed in zip(processes, (12, 34), strict=True):
            pid.stdin.write(
                json.dumps({"revision": rev, "changes": {"inference": {"seed": seed}}})
            )
            pid.stdin.close()
        self.assertEqual(sorted(p.wait(timeout=8) for p in processes), [0, 4])
        winner, loser = sorted(processes, key=lambda p: p.returncode)
        self.assertEqual(json.load(loser.stdout)["error"]["code"], "revision_conflict")
        result = json.load(winner.stdout)["data"]
        self.assertEqual(get_config()["values"], result["values"])
        self.assertFalse(result["restart_required"])
        self.assertEqual(result["restart_fields"], [])

    def test_conversation_and_memory(self):
        cid = str(self.cli("conversation", "create", "--json")["id"])
        self.cli("conversation", "rename", cid, "Cà phê", "--json")
        self.assertEqual(
            self.cli("--json", "conversation", "list")["conversations"],
            [{"id": int(cid), "name": "Cà phê"}],
        )
        self.assertEqual(self.cli("conversation", "show", cid, "--json")["turns"], [])
        mid = str(self.cli("memory", "add", "A", "--json")["id"])
        self.cli("memory", "edit", mid, "B\nC", "--json")
        self.assertTrue(self.cli("conversation", "delete", cid, "--json")["deleted"])
        self.assertEqual(
            self.cli("memory", "list", "--json")["memories"],
            [{"id": int(mid), "content": "B\nC"}],
        )
        self.assertTrue(self.cli("memory", "delete", mid, "--json")["deleted"])
        capacity = self.cli("memory", "status", "--json")
        self.assertEqual(
            capacity,
            {
                "enabled": True,
                "status": "ready",
                "entries": 0,
                "budget_tokens": 512,
                "used_tokens": 0,
                "remaining_tokens": 512,
                "over_budget_tokens": 0,
                "reason": None,
            },
        )
        self.assertEqual(
            self.cli("conversation", "show", cid, "--json", code=3), "not_found"
        )
        self.assertEqual(
            self.cli("memory", "delete", "0", "--json", code=2), "invalid_request"
        )

    def test_stream_success_and_failure_after_partial_output(self):
        usage = {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
        memory = {"status": "over_budget", "budget_tokens": 512, "used_tokens": 0}
        for fail in (False, True):

            def stream(prompt, emit, *, conversation_id, control, propose_memory, failed=fail):
                self.assertEqual((prompt, conversation_id), ("hello", 8))
                self.assertFalse(propose_memory)
                emit("reasoning", "thinking")
                emit("content", " Chào\n")
                if failed:
                    raise BackendError("disconnected")
                return {
                    "usage": usage,
                    "history_saved": True,
                    "finish_reason": "stop",
                    "memory": memory,
                }

            argv = ["tensey-agent", "ask", "--jsonl", "--conversation", "8", "hello"]
            with (
                self.subTest(fail=fail),
                patch.object(sys, "argv", argv),
                patch.object(signal, "signal"),
                patch.object(cli, "ask", stream),
                patch.object(protocol, "write") as send,
            ):
                self.assertEqual(cli._main(), 8 if fail else 0)
                events = [json.loads(call.args[0]) for call in send.call_args_list]
                self.assertEqual(len(events), 4)
                self.assertTrue(all(e.pop("version") == 1 for e in events))
                self.assertEqual(events[0], {"event": "start", "conversation_id": 8})
                self.assertEqual(
                    events[1],
                    {"event": "delta", "channel": "reasoning", "text": "thinking"},
                )
                self.assertEqual(
                    events[2],
                    {"event": "delta", "channel": "content", "text": " Chào\n"},
                )
                if fail:
                    self.assertEqual(events[3]["event"], "error")
                    self.assertEqual(events[3]["error"]["code"], "backend_error")
                    self.assertFalse(events[3]["history_saved"])
                else:
                    self.assertEqual(
                        events[3],
                        {
                            "event": "done",
                            "finish_reason": "stop",
                            "usage": usage,
                            "history_saved": True,
                            "memory": memory,
                        },
                    )

    def test_stream_errors_and_cancellation_while_reading(self):
        with subprocess.Popen(
            [sys.executable, "-m", "tensey_agent", "ask", "--stdin", "--jsonl"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as p:
            self.assertEqual(
                json.loads(p.stdout.readline()),
                {"event": "start", "version": 1, "conversation_id": None},
            )
            p.send_signal(signal.SIGTERM)
            self.assertEqual(p.wait(timeout=5), 130)
            cancelled = json.load(p.stdout)
            self.assertEqual(cancelled["event"], "cancelled")
            self.assertFalse(cancelled["history_saved"])
            self.assertEqual(cancelled["error"]["exit_code"], 130)
        result = subprocess.run(
            [sys.executable, "-m", "tensey_agent", "ask", "--stdin", "--jsonl"],
            input="",
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([e["event"] for e in events], ["start", "error"])
        self.assertEqual(events[-1]["error"]["code"], "invalid_request")
        self.assertEqual(result.returncode, 2)

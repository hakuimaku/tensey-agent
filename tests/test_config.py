import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tensey_agent.config import load_config, xdg_paths


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.home)}, clear=True))

    def write_config(self, text):
        path = xdg_paths().config_file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_defaults_without_files(self):
        paths = xdg_paths()
        self.assertEqual(
            paths.config_file, self.home / ".config/tensey-agent/config.toml"
        )
        self.assertEqual(paths.state_dir, self.home / ".local/state/tensey-agent")
        self.assertIsNone(paths.runtime_dir)
        data = self.home / ".local/share/tensey-agent"
        config = load_config()
        self.assertEqual(
            config["model"]["path"], str(data / "models/gemma-4-E2B-it-Q4_K_M.gguf")
        )
        self.assertEqual(
            config["runtime"]["server_bin"], str(data / "bin/llama-server")
        )
        self.assertEqual(list(self.home.iterdir()), [])

    def test_custom_xdg_and_partial_overrides(self):
        os.environ.update(
            XDG_CONFIG_HOME=str(self.home / "cfg"),
            XDG_DATA_HOME=str(self.home / "data"),
            XDG_STATE_HOME=str(self.home / "state"),
            XDG_RUNTIME_DIR=str(self.home / "run"),
        )
        paths = xdg_paths()
        self.assertEqual(paths.config_file, self.home / "cfg/tensey-agent/config.toml")
        self.assertEqual(paths.state_dir, self.home / "state/tensey-agent")
        self.assertEqual(paths.runtime_dir, self.home / "run/tensey-agent")
        self.write_config(
            'model.path = "~/custom.gguf"\nruntime.port = 65535\n'
            'prompt.system = "Xin chào"\nhistory.enabled = false\n'
            "inference.temperature = 0\nmemory.max_context_tokens = 64\n"
            "safety.min_available_ram_mb = 1024"
        )
        config = load_config()
        self.assertEqual(config["model"]["path"], str(self.home / "custom.gguf"))
        self.assertEqual(config["runtime"]["port"], 65535)
        self.assertEqual(
            config["runtime"]["server_bin"],
            str(self.home / "data/tensey-agent/bin/llama-server"),
        )
        self.assertEqual(config["prompt"]["system"], "Xin chào")
        self.assertFalse(config["history"]["enabled"])
        self.assertEqual(config["inference"]["temperature"], 0)
        self.assertEqual(config["memory"]["max_context_tokens"], 64)
        self.assertEqual(config["safety"]["min_available_ram_mb"], 1024)

    def test_relative_xdg_and_legacy_settings_are_ignored(self):
        os.environ.update(XDG_CONFIG_HOME="relative", XDG_RUNTIME_DIR="relative")
        old = self.home / ".config/tensey/config.toml"
        old.parent.mkdir(parents=True)
        old.write_text("runtime.port = 1234", encoding="utf-8")
        self.assertIsNone(xdg_paths().runtime_dir)
        self.assertEqual(
            xdg_paths().config_file.parent, old.parent.with_name("tensey-agent")
        )
        self.assertEqual(load_config()["runtime"]["port"], 8090)

    def test_invalid_settings(self):
        for text in (
            "[unknown]",
            "runtime = 42",
            "model.name = 1",
            'model.path = " "',
            'model.path = "model.bin"',
            'runtime.server_bin = ""',
            "runtime.port = true",
            "runtime.port = 0",
            "runtime.port = 65536",
            "runtime.threads = 1.5",
            "runtime.gpu_layers = -1",
            "runtime.startup_timeout = 0",
            'runtime.reasoning = "sometimes"',
            'runtime.reasoning_format = "custom"',
            'runtime.reasoning_effort = "invalid"',
            "runtime.reasoning_budget = -2",
            "runtime.chat_template = false",
            "inference.temperature = -0.1",
            "inference.temperature = " + "9" * 400,
            "inference.min_p = nan",
            "inference.top_p = 1.1",
            "inference.seed = -2",
            "inference.repeat_penalty = 0",
            "prompt.system = false",
            "history.enabled = 1",
            "memory.max_context_tokens = -5",
            "safety.min_available_ram_mb = 0",
            "safety.temperature_warning_seconds = 0",
        ):
            with self.subTest(text=text):
                self.write_config(text)
                with self.assertRaises(ValueError):
                    load_config()

    def test_malformed_toml_reports_file(self):
        self.write_config("[runtime")
        with self.assertRaisesRegex(ValueError, "config.toml"):
            load_config()

    def test_broken_config_link_is_not_a_missing_override(self):
        path = xdg_paths().config_file
        path.parent.mkdir(parents=True)
        path.symlink_to("missing.toml")
        with self.assertRaises(FileNotFoundError):
            load_config()

import fcntl
import os
import socket
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from tensey_agent import runtime
from tensey_agent.config import load_config


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "XDG_RUNTIME_DIR": str(self.root),
                    "XDG_CONFIG_HOME": str(self.root),
                },
            )
        )
        self.model = self.root / "local model.gguf"
        self.model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + b"data")
        self.config = load_config()
        self.config["model"]["path"] = str(self.model)
        self.config["runtime"]["server_bin"] = "/bin/true"

    def test_failure_reason_uses_only_the_current_supervisor_journal(self):
        invocation_id = "f" * 32
        service = runtime.Service(42, "run", self.config, invocation_id)
        with (
            patch.object(runtime.time, "sleep"),
            patch.object(
                runtime,
                "_run",
                side_effect=[
                    RuntimeError("journalctl exited 1"),
                    "CPU temperature 89.0 °C reached the safety limit\n",
                ],
            ) as journal,
        ):
            self.assertEqual(
                runtime.failure_reason(service),
                "Model stopped because the CPU reached 89.0 °C (limit 82 °C).",
            )
        self.assertEqual(journal.call_count, 2)
        args = journal.call_args.args[0]
        self.assertIn(f"_SYSTEMD_USER_UNIT={runtime.UNIT}", args)
        self.assertIn(f"_SYSTEMD_INVOCATION_ID={invocation_id}", args)
        self.assertIn("_PID=42", args)

    def test_gguf_header_required(self):
        for contents in (
            b"GGUF",
            b"0" * 40,
            struct.pack("<4sIQQ", b"GGUF", 9, 1, 1) + b"x",
        ):
            with self.subTest(contents=contents):
                self.model.write_bytes(contents)
                with self.assertRaisesRegex(ValueError, "GGUF"):
                    runtime._settings(self.config)

    def test_reject_invalid_executable(self):
        self.config["runtime"]["server_bin"] = str(self.model)
        with self.assertRaisesRegex(ValueError, "non-executable"):
            runtime._settings(self.config)
        self.model.chmod(0o700)
        with self.assertRaisesRegex(ValueError, "native"):
            runtime._settings(self.config)

    def test_runtime_arguments(self):
        self.config["runtime"].update(
            port=9081,
            threads=3,
            ctx_size=2048,
            gpu_layers=7,
            batch_size=256,
            request_timeout=80,
        )
        args = runtime._command(runtime._settings(self.config))
        for key, value in {
            "--model": str(self.model),
            "--host": "127.0.0.1",
            "--parallel": "1",
            "--port": "9081",
            "--threads": "3",
            "--ctx-size": "2048",
            "--gpu-layers": "7",
            "--batch-size": "256",
            "--timeout": "80",
        }.items():
            self.assertEqual(args[args.index(key) + 1], value)
        self.assertNotIn("--device", args)

    def test_restart_required_for_startup_changes_only(self):
        initial = runtime._settings(self.config)
        service = runtime.Service(1, "token", initial)
        self.config["inference"]["temperature"] = 0
        self.assertEqual(initial, runtime._settings(self.config))
        for section in ("runtime", "safety"):
            for key, value in self.config[section].items():
                if type(value) is int:
                    with (
                        self.subTest(key=key),
                        patch.dict(self.config[section], {key: value + 1}),
                        self.assertRaisesRegex(
                            RuntimeError, "settings or files changed"
                        ),
                    ):
                        runtime._status(service, runtime._settings(self.config))
        for name, value in (("reasoning", "on"), ("chat_template", "chatml")):
            with (
                patch.dict(self.config["runtime"], {name: value}),
                self.assertRaisesRegex(RuntimeError, "settings or files changed"),
            ):
                runtime._status(service, runtime._settings(self.config))
        replacement = self.model.with_suffix(".new")
        replacement.write_bytes(self.model.read_bytes())
        replacement.replace(self.model)
        with self.assertRaisesRegex(RuntimeError, "restart required"):
            runtime._status(service, runtime._settings(self.config))

    def test_hardware_reserve_and_temperature(self):
        sensor = self.root / "hwmon0"
        sensor.mkdir()
        (sensor / "name").write_text("coretemp")
        memory = self.root / "meminfo"
        memory.write_text(f"MemAvailable: {4096 * 1024} kB\n")
        self.enterContext(patch.object(runtime, "HWMON", self.root))
        self.enterContext(patch.object(runtime, "MEMINFO", memory))
        safety = self.config["safety"]
        with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
            runtime._hardware(safety)
        (sensor / "temp1_input").write_text("51000")
        self.assertEqual(runtime._hardware(safety), (4096, 51))
        with self.assertRaisesRegex(RuntimeError, "RAM"):
            runtime._hardware(safety, 1024 * runtime.MIB)
        (sensor / "temp2_input").write_text("82000")
        with self.assertRaisesRegex(RuntimeError, "temperature"):
            runtime._hardware(safety)

    def test_guard_stops_and_reaps_running_child(self):
        group = self.root / runtime.UNIT
        group.mkdir()
        (group / "memory.max").write_text("1024")
        (group / "memory.swap.max").write_text("0")
        child = Mock()
        child.poll.return_value = None
        self.enterContext(patch.dict(os.environ, {"NOTIFY_SOCKET": "test"}))
        self.enterContext(patch.object(runtime, "_cgroup", return_value=group))
        self.enterContext(patch.object(runtime, "_check_port"))
        self.enterContext(patch.object(runtime.subprocess, "Popen", return_value=child))
        self.enterContext(
            patch.object(runtime, "_hardware", side_effect=[None, RuntimeError("hot")])
        )
        with self.assertRaisesRegex(RuntimeError, "hot"):
            runtime._supervise(runtime._settings(self.config), 1024)
        child.kill.assert_called_once()
        child.wait.assert_called_once()

    def test_foreign_listener_is_not_healthy(self):
        with socket.socket() as listener:
            listener.bind((runtime.HOST, 0))
            listener.listen()
            port = listener.getsockname()[1]
            with self.assertRaises(OSError):
                runtime._check_port(port)
            self.assertTrue(runtime._owns_listener(os.getpid(), port))
            self.assertFalse(runtime._healthy(os.getppid(), port))

    def test_only_health_ok_is_ready(self):
        self.enterContext(patch.object(runtime, "_owns_listener", return_value=True))
        connection = self.enterContext(
            patch.object(runtime.http.client, "HTTPConnection")
        )
        response = connection.return_value.getresponse.return_value
        for code, body, expected in (
            (503, b'{"status":"ok"}', False),
            (200, b"invalid", False),
            (200, b'{"status":"loading"}', False),
            (200, b'{"status":"ok"}', True),
        ):
            response.status = code
            response.read.return_value = body
            self.assertEqual(runtime._healthy(1, 8090), expected)

    def test_refuse_unrelated_service(self):
        props = (
            f"LoadState=loaded\nTransient=yes\nMainPID={os.getpid()}\nDescription=other"
        )
        with patch.object(runtime, "_run", return_value=props) as run:
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                runtime.manage("stop")
            run.assert_called_once()

    def test_concurrent_operation_fails_before_start(self):
        directory = self.root / "tensey-agent"
        directory.mkdir(mode=0o700)
        with (directory / "runtime.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "in progress"):
                runtime.manage("start")

    def test_startup_failure_never_stops_a_different_run(self):
        settings = runtime._settings(self.config)
        with (
            patch.object(runtime, "_run", side_effect=RuntimeError("timeout")),
            patch.object(
                runtime, "_service", return_value=runtime.Service(42, "other", settings)
            ),
            patch.object(runtime, "_stop") as stop,
            self.assertRaisesRegex(RuntimeError, "Startup failed"),
        ):
            runtime._launch(settings, 1024)
        stop.assert_not_called()

    def test_startup_failure_survives_unit_collection(self):
        settings = runtime._settings(self.config)
        for result in ("not-found\n", "loaded\n", RuntimeError("manager unavailable")):
            with (
                self.subTest(result=result),
                patch.object(runtime.uuid, "uuid4", return_value=Mock(hex="run")),
                patch.object(
                    runtime,
                    "_service",
                    return_value=runtime.Service(42, "run", settings),
                ),
                patch.object(
                    runtime,
                    "_run",
                    side_effect=[
                        RuntimeError("backend failed to become ready"),
                        RuntimeError("Unit not loaded"),
                        result,
                    ],
                ) as run,
                self.assertRaisesRegex(
                    RuntimeError, "Startup failed: backend failed to become ready"
                ),
            ):
                runtime._launch(settings, 1024)
            self.assertEqual(run.call_count, 3)

    def test_stop_succeeds_if_unit_collected_after_ownership_check(self):
        with (
            patch.object(
                runtime, "_service", return_value=runtime.Service(42, "run", {})
            ),
            patch.object(
                runtime,
                "_run",
                side_effect=[RuntimeError("Unit not loaded"), "not-found\n"],
            ) as run,
        ):
            self.assertEqual(runtime.manage("stop"), {"state": "stopped"})
        self.assertEqual(
            run.call_args_list,
            [
                call(["systemctl", "--user", "stop", runtime.UNIT], timeout=8),
                call(
                    [
                        "systemctl", "--user", "show", runtime.UNIT,
                        "--property=LoadState", "--value",
                    ]
                ),
            ],
        )

    def test_stop_preserves_failure_unless_unit_is_confirmed_missing(self):
        for result in ("loaded\n", RuntimeError("manager unavailable")):
            with (
                self.subTest(result=result),
                patch.object(
                    runtime, "_run", side_effect=[RuntimeError("stop failed"), result]
                ),
                self.assertRaisesRegex(RuntimeError, "^stop failed$"),
            ):
                runtime._stop()

    def test_stop_independent_of_config(self):
        with (
            patch.object(
                runtime, "_service", return_value=runtime.Service(1, "run", {})
            ),
            patch.object(runtime, "load_config", side_effect=ValueError),
            patch.object(runtime, "_stop") as stop,
        ):
            self.assertEqual(runtime.manage("stop"), {"state": "stopped"})
            stop.assert_called_once()

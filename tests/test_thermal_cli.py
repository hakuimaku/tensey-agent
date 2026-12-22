"""Exercise the CLI, real request socket and controlling TTY with a simulated backend."""

import fcntl
import json
import os
import pty
import socket
import subprocess
import sys
import termios
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tensey_agent import thermal
from tensey_agent.control import SOCKET_NAME, _receive, _send

HARNESS = """
import os
import time
from pathlib import Path
from tensey_agent import cli, inference, runtime

root = Path(os.environ['XDG_RUNTIME_DIR'])
identity = root / 'identity'

def service(*args):
    try:
        token = identity.read_text()
    except FileNotFoundError:
        return None
    return runtime.Service(42, token, {}, token)

def stop(expected):
    assert service() == expected
    (root / 'stopped').write_text(expected.token)
    identity.unlink()

class Client:
    def __init__(self, *args):
        pass

    def slot(self):
        return (root / 'disconnected').exists() and not (root / 'release').exists(), 10000

    def input_tokens(self, body):
        return 5

    def stream(self, body, emit):
        (root / 'stream').touch()
        try:
            while not (root / 'delta').exists():
                time.sleep(0.02)
            emit('content', 'TITLE: Test\\nResponse')
            while not (root / 'finish').exists():
                time.sleep(0.02)
            return 'stop', None
        finally:
            (root / 'disconnected').touch()

runtime._service = service
runtime._unit = lambda **kwargs: {'LoadState': 'loaded', 'InvocationID': service().token} if service() else {'LoadState': 'not-found'}
runtime._ready_pid = lambda *args: 99
runtime._settings = lambda config: {}
runtime._stop = stop
inference.Client = Client
cli.main()
"""


class ThermalCliTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = self.root / "tensey-agent"
        self.runtime.mkdir(mode=0o700)
        self.socket = self.runtime / SOCKET_NAME
        self.env = {
            **os.environ,
            **{
                f"XDG_{key}_HOME": str(self.root) for key in ("CONFIG", "DATA", "STATE")
            },
            "XDG_RUNTIME_DIR": str(self.root),
        }
        (self.root / "identity").write_text("original")
        self.monitor = thermal.Monitor(
            {"max_temperature": 82, "temperature_warning_seconds": 3},
            self.runtime,
            "original",
        )
        (self.conversation,) = self.command("conversation", "create", "--json")[
            "data"
        ].values()

    def command(self, *args, code=0):
        result = subprocess.run(
            [sys.executable, "-c", HARNESS, *args],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def start(self, name, *args, **options):
        stdout = self.enterContext((self.root / f"{name}.stdout").open("wb"))
        stderr = self.enterContext((self.root / f"{name}.stderr").open("wb"))
        process = subprocess.Popen(
            [sys.executable, "-c", HARNESS, *args],
            env=self.env,
            stdout=stdout,
            stderr=stderr,
            **options,
        )
        self.addCleanup(self.reap, process)
        return process

    @staticmethod
    def reap(process):
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)

    def wait(self, condition):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if result := condition():
                return result
            time.sleep(0.02)
        raise AssertionError("Timed out waiting for CLI test condition")

    def events(self):
        data = (self.root / "ask.stdout").read_bytes()
        return [json.loads(line) for line in data.split(b"\n")[:-1]]

    def sample(self, *, state="normal", age=0, token="original"):
        temp = 86 if state == "warning" else 42
        sensor = thermal.Sensor(
            "coretemp", "hwmon0", "temp1_input", "Package id 0", temp, False
        )
        data = self.monitor.observe([sensor], time.monotonic() - age)
        data.update(state=state, runtime_token=token, supervisor_pid=42)
        if state == "warning":
            data.update(duration_seconds=3, warning_sensor=sensor._asdict())
        thermal._replace_snapshot(self.monitor.path, data)

    def ask(self, *options):
        return self.start(
            "ask",
            "ask",
            "--jsonl",
            *options,
            "--conversation",
            str(self.conversation),
            "prompt",
        )

    def turns(self):
        return self.command("conversation", "show", str(self.conversation), "--json")[
            "data"
        ]["turns"]

    def test_snapshot_while_locked_and_stale_or_wrong_identity(self):
        self.sample()
        with (self.runtime / "runtime.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(
                self.command("thermal", "status", "--json")["data"]["temperature_c"], 42
            )
            self.sample(age=3)
            data = self.command("thermal", "status", "--json")["data"]
            self.assertEqual(
                (data["state"], data["reason"], data["temperature_c"]),
                ("unknown", "snapshot_stale", None),
            )
            self.sample(token="other")
            self.assertEqual(
                self.command("thermal", "status", "--json")["data"]["reason"],
                "runtime_changed",
            )
        (self.root / "identity").unlink()
        self.assertEqual(
            self.command("thermal", "status", "--json")["data"]["reason"],
            "runtime_stopped",
        )

    def test_thermal_transitions_before_and_during_stream_do_not_change_history(self):
        ask = self.ask("--thermal-events")
        self.wait((self.root / "stream").exists)
        self.sample(state="warning")
        self.wait(lambda: len(self.events()) == 2)
        self.assertEqual(
            [event["event"] for event in self.events()], ["start", "thermal"]
        )
        (self.root / "delta").touch()
        self.wait(lambda: any(x["event"] == "delta" for x in self.events()))
        self.sample()
        self.wait(lambda: len(self.events()) == 4)
        self.sample(state="warning")
        self.wait(lambda: len(self.events()) == 5)
        (self.root / "finish").touch()
        self.assertEqual(ask.wait(timeout=5), 0)
        self.assertEqual(
            [event["event"] for event in self.events()],
            ["start", "thermal", "delta", "thermal", "thermal", "done"],
        )
        self.assertEqual(self.turns(), [{"user": "prompt", "assistant": "Response"}])
        self.assertFalse(self.socket.exists())

    def test_busy_stop_waits_for_release_and_never_saves_partial_turn(self):
        self.sample(state="warning")
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as stale:
            stale.bind(str(self.socket))
        ask = self.ask()
        self.wait((self.root / "stream").exists)
        self.assertEqual(self.socket.stat().st_mode & 0o777, 0o600)
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
            peer.settimeout(2)
            peer.connect(str(self.socket))
            identity = _receive(peer)
            _send(peer, {**identity, "action": "stop", "request_id": "wrong"})
            self.assertEqual(_receive(peer), {"accepted": False})
        (self.root / "delta").touch()
        self.wait(lambda: any(x["event"] == "delta" for x in self.events()))
        stop = self.start("stop", "stop", "--json")
        self.wait((self.root / "disconnected").exists)
        self.assertFalse((self.root / "stopped").exists())
        self.assertEqual(
            self.command("start", "--json", code=5)["error"]["code"], "busy"
        )
        (self.root / "release").touch()
        self.assertEqual(stop.wait(timeout=5), 0)
        self.assertEqual(ask.wait(timeout=5), 130)
        self.assertEqual(
            [event["event"] for event in self.events()], ["start", "delta", "cancelled"]
        )
        self.assertFalse(self.events()[-1]["history_saved"])
        self.assertEqual((self.root / "stopped").read_text(), "original")
        self.assertEqual(self.turns(), [])
        self.assertFalse(self.socket.exists())

    def test_replacement_during_release_is_left_running(self):
        ask = self.ask()
        self.wait((self.root / "stream").exists)
        stop = self.start("stop", "stop", "--json")
        self.wait((self.root / "disconnected").exists)
        (self.root / "identity").write_text("replacement")
        (self.root / "release").touch()
        self.assertEqual(ask.wait(timeout=5), 130)
        self.assertEqual(stop.wait(timeout=5), 7)
        error = json.loads((self.root / "stop.stdout").read_text())["error"]
        self.assertIn("replacement left running", error["message"])
        self.assertFalse((self.root / "stopped").exists())
        self.assertFalse(self.socket.exists())

    def test_idle_stop_with_stale_socket(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as stale:
            stale.bind(str(self.socket))
        self.assertEqual(self.command("stop", "--json")["data"], {"state": "stopped"})
        self.assertEqual((self.root / "stopped").read_text(), "original")
        self.assertEqual(self.command("stop", "--json")["data"], {"state": "stopped"})

    def test_non_tty_warning_suggests_stop_without_waiting_for_input(self):
        self.sample(state="warning")
        (self.root / "delta").touch()
        ask = self.start("ask", "ask", "prompt", start_new_session=True)
        stderr = self.root / "ask.stderr"
        self.wait(lambda: 'Run "tensey-agent stop"' in stderr.read_text())
        (self.root / "finish").touch()
        self.assertEqual(ask.wait(timeout=5), 0, stderr.read_text())
        self.assertIn(b"Response", (self.root / "ask.stdout").read_bytes())
        self.assertFalse(self.socket.exists())

    def test_controlling_tty_stop_with_prompt_from_pipe(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)

        def attach():
            os.setsid()
            fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

        ask = self.start(
            "ask",
            "ask",
            "--stdin",
            stdin=subprocess.PIPE,
            pass_fds=(slave,),
            preexec_fn=attach,
        )
        with ask.stdin as prompt:
            prompt.write(b"from pipe")
        self.wait((self.root / "stream").exists)
        self.sample(state="warning")
        stderr = self.root / "ask.stderr"
        self.wait(lambda: 'Type "stop"' in stderr.read_text())
        os.write(master, b"stop\n")
        self.wait((self.root / "disconnected").exists)
        (self.root / "release").touch()
        self.assertEqual(ask.wait(timeout=8), 130, stderr.read_text())
        self.assertIn("Model stopped.", stderr.read_text())
        self.assertEqual((self.root / "ask.stdout").read_bytes(), b"")

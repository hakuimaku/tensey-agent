"""Manage one loopback llama-server in a transient systemd user service."""

import fcntl
import http.client
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple

# The isolated supervisor must import the exact package that started it.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensey_agent.config import load_config, xdg_paths
from tensey_agent.protocol import AgentError, RuntimeSetupError

COMMANDS = ("doctor", "start", "stop", "restart", "status")
UNIT = "tensey-agent.service"
HOST = "127.0.0.1"
MIB = 1024 * 1024
HWMON = Path("/sys/class/hwmon")
MEMINFO = Path("/proc/meminfo")
SUPERVISOR = ["-I", "-B", str(Path(__file__).resolve())]


class Service(NamedTuple):
    pid: int
    token: str
    settings: dict
    invocation_id: str = ""


def _identity(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "size": stat.st_size,
        "mtime": stat.st_mtime_ns,
        "ctime": stat.st_ctime_ns,
    }


def _settings(config: dict) -> dict:
    model = Path(config["model"]["path"]).resolve()
    binary = Path(config["runtime"]["server_bin"]).resolve()
    if not model.is_file():
        raise RuntimeSetupError(f"Missing or truncated GGUF: {model}")
    with model.open("rb") as stream:
        header = stream.read(25)
        if len(header) <= 24:
            raise RuntimeSetupError(f"Truncated GGUF: {model}")
        magic, version, tensors, metadata = struct.unpack_from("<4sIQQ", header)
    if magic != b"GGUF" or version not in (2, 3) or not tensors or not metadata:
        raise RuntimeSetupError(f"Invalid GGUF header: {model}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeSetupError(f"Missing or non-executable server: {binary}")
    with binary.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            raise RuntimeSetupError(
                f"Expected a native llama-server executable: {binary}"
            )
    return {
        "model": str(model),
        "runtime": {**config["runtime"], "server_bin": str(binary)},
        "safety": config["safety"].copy(),
        "weights": _identity(model),
        "binary": _identity(binary),
    }


def _command(settings: dict) -> list[str]:
    runtime = settings["runtime"]
    args = [
        runtime["server_bin"],
        "--model",
        settings["model"],
        "--host",
        HOST,
        "--port",
        str(runtime["port"]),
        "--threads",
        str(runtime["threads"]),
        "--gpu-layers",
        str(runtime["gpu_layers"]),
        "--ctx-size",
        str(runtime["ctx_size"]),
        "--batch-size",
        str(runtime["batch_size"]),
        "--timeout",
        str(runtime["request_timeout"]),
        "--parallel",
        "1",
        "--fit",
        "off",
        "--offline",
        "--no-ui",
        "--cors-origins",
        f"http://{HOST}:{runtime['port']}",
        "--no-mmproj",
        "--no-warmup",
        "--no-context-shift",
        "--jinja",
        "--reasoning",
        runtime["reasoning"],
        "--reasoning-budget",
        str(runtime["reasoning_budget"]),
        *([] if runtime["gpu_layers"] else ["--device", "none"]),
    ]

    if runtime["chat_template"]:
        args.extend(["--chat-template", runtime["chat_template"]])
    if runtime["reasoning_format"] != "auto":
        args.extend(["--reasoning-format", runtime["reasoning_format"]])
    if runtime["reasoning_effort"] != "default":
        args.extend(["--reasoning-effort", runtime["reasoning_effort"]])
    return args


def _server_env() -> dict[str, str]:
    # llama.cpp also accepts configuration from the session manager's environment.
    return {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}


def _hardware(safety: dict, model_bytes: int = 0) -> tuple[int, float]:
    available = next(
        (
            int(line.split()[1]) // 1024
            for line in MEMINFO.read_text().splitlines()
            if line.startswith("MemAvailable:")
        ),
        0,
    )
    reserve = safety["min_available_ram_mb"]
    if (available - reserve) * MIB <= model_bytes:
        raise RuntimeError(
            f"Insufficient RAM: {available} MiB available, {reserve} MiB reserved, "
            f"{model_bytes / MIB:.1f} MiB to load"
        )
    readings = []
    for device in HWMON.glob("hwmon*"):
        name = device / "name"
        if name.is_file() and name.read_text().strip() in {
            "coretemp",
            "k10temp",
            "zenpower",
        }:
            readings.extend(
                int(p.read_text()) / 1000 for p in device.glob("temp*_input")
            )
    if not readings or max(readings) <= 0:
        raise RuntimeError("Cannot verify CPU temperature")
    hottest = max(readings)
    if hottest >= safety["max_temperature"]:
        raise RuntimeError(f"CPU temperature {hottest:.1f} °C reached the safety limit")
    return available, hottest


def _check_port(port: int) -> None:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((HOST, port))
        listener.listen()


def _owns_listener(pid: int, port: int) -> bool:
    sockets = set()
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            sockets.add(os.readlink(fd))
        except FileNotFoundError:
            continue
    # Linux exposes IPv4 addresses in host byte order in /proc/net/tcp.
    address = int.from_bytes(socket.inet_aton(HOST), sys.byteorder)
    target = f"{address:08X}:{port:04X}"
    listeners = [
        fields[9]
        for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
        if (fields := line.split())[3] == "0A" and fields[1] == target
    ]
    return len(listeners) == 1 and f"socket:[{listeners[0]}]" in sockets


def _healthy(pid: int, port: int) -> bool:
    connection = http.client.HTTPConnection(HOST, port, timeout=0.5)
    try:
        if not _owns_listener(pid, port):
            return False
        connection.request("GET", "/health")
        response = connection.getresponse()
        if response.status != 200:
            return False
        body = json.loads(response.read(4096))
        return isinstance(body, dict) and body.get("status") == "ok"
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _cgroup(pid: int | str) -> Path:
    for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
        if line.startswith("0::/"):
            return Path("/sys/fs/cgroup") / line[4:]
    raise RuntimeError("A unified cgroup v2 hierarchy is required")


def _supervise(settings: dict, limit: int) -> None:
    group = _cgroup("self")
    if (
        group.name != UNIT
        or (group / "memory.max").read_text().strip() != str(limit)
        or (group / "memory.swap.max").read_text().strip() != "0"
    ):
        raise RuntimeError("Cannot verify the service RAM and swap limits")
    runtime = settings["runtime"]
    _hardware(settings["safety"], settings["weights"]["size"])
    _check_port(runtime["port"])
    deadline = time.monotonic() + runtime["startup_timeout"]
    notify = os.environ.pop("NOTIFY_SOCKET")
    ready = False
    child = subprocess.Popen(_command(settings), env=_server_env())
    try:
        while child.poll() is None:
            _hardware(settings["safety"])
            if not ready:
                if time.monotonic() >= deadline:
                    raise RuntimeError("llama-server startup timed out")
                if _healthy(child.pid, runtime["port"]):
                    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                        if notify.startswith("@"):
                            notify = "\0" + notify[1:]
                        sock.sendto(b"READY=1", notify)
                    ready = True
            time.sleep(0.25)
        raise RuntimeError(f"llama-server exited with status {child.returncode}")
    finally:
        child.kill()
        child.wait()


def _run(args: list[str], timeout: int = 5) -> str:
    result = subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        env=_server_env(),
    )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip() or f"{args[0]} exited {result.returncode}"
        )
    return result.stdout


def _service() -> Service | None:
    output = _run(
        [
            "systemctl",
            "--user",
            "show",
            UNIT,
            "--property=LoadState,Transient,Description,MainPID,ControlGroup,InvocationID",
        ]
    )
    props = dict(line.split("=", 1) for line in output.splitlines())
    if props["LoadState"] == "not-found":
        return None

    # The unit name alone is not proof of ownership. Match the live supervisor
    # and its per-launch token before accepting or stopping the unit.
    pid = int(props["MainPID"])
    if props["Transient"] != "yes" or pid <= 0:
        raise RuntimeError(f"Cannot establish ownership of {UNIT}")
    process = Path(f"/proc/{pid}")
    args = os.fsdecode((process / "cmdline").read_bytes()).rstrip("\0").split("\0")
    group = _cgroup(pid)
    if (
        process.stat().st_uid != os.getuid()
        or len(args) != 7
        or args[1:4] != SUPERVISOR
        or props["Description"] != f"Tensey Agent {args[4]}"
        or group != Path("/sys/fs/cgroup" + props["ControlGroup"])
        or group.name != UNIT
    ):
        raise RuntimeError(f"Refusing to manage an unrelated {UNIT}")
    return Service(pid, args[4], json.loads(args[6]), props.get("InvocationID", ""))


def failure_reason(service: Service) -> str | None:
    if not re.fullmatch(r"[0-9a-f]{32}", service.invocation_id):
        return None
    causes = (
        r"^CPU temperature ([0-9.]+) °C reached the safety limit$"
        r"|^Insufficient RAM: [0-9]+ MiB available, [0-9]+ MiB reserved, [0-9.]+ MiB to load$"
        r"|^Cannot verify CPU temperature$"
        r"|^llama-server exited with status -?[0-9]+$"
    )
    args = [
        "journalctl",
        "--user",
        "--boot",
        "--no-pager",
        "--output=cat",
        "-n",
        "1",
        "--grep",
        causes,
        f"_SYSTEMD_USER_UNIT={UNIT}",
        f"_SYSTEMD_INVOCATION_ID={service.invocation_id}",
        f"_PID={service.pid}",
    ]
    for attempt in range(2):
        # The socket can close before the supervisor's exit reaches the journal.
        if attempt:
            time.sleep(0.2)
        try:
            reason = _run(args, timeout=1).strip()
        except RuntimeError:
            continue  # journalctl exits with status 1 if the match is absent.
        except (OSError, subprocess.TimeoutExpired):
            return None
        match = re.fullmatch(causes, reason)
        if match:
            if temperature := match[1]:
                limit = service.settings["safety"]["max_temperature"]
                return f"Model stopped because the CPU reached {temperature} °C (limit {limit:g} °C)."
            return f"Model stopped ({reason})."
    return None


def _ready_pid(service: Service, settings: dict) -> int:
    pid = service.pid
    if service.settings != settings:
        raise AgentError(
            "restart_required", "Runtime settings or files changed; restart required"
        )
    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    port = settings["runtime"]["port"]
    if len(children) == 1:
        child = int(children[0])
        argv = Path(f"/proc/{child}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        if (
            list(map(os.fsdecode, argv)) == _command(settings)
            and _cgroup(child) == _cgroup(pid)
            and Path(f"/proc/{child}/exe").samefile(settings["runtime"]["server_bin"])
            and _healthy(child, port)
        ):
            return child
    raise RuntimeError("Managed llama-server is unhealthy; restart required")


def _status(service: Service, settings: dict) -> dict:
    pid = _ready_pid(service, settings)
    return {
        "state": "ready",
        "pid": pid,
        "model_path": settings["model"],
        "host": HOST,
        "port": settings["runtime"]["port"],
    }


def _stop() -> None:
    try:
        _run(["systemctl", "--user", "stop", UNIT], timeout=8)
    except (RuntimeError, subprocess.TimeoutExpired):
        # A transient unit can be collected after the ownership check.
        with suppress(OSError, RuntimeError, subprocess.TimeoutExpired):
            state = _run(
                ["systemctl", "--user", "show", UNIT, "--property=LoadState", "--value"]
            )
            if state.strip() == "not-found":
                return
        raise


def _launch(settings: dict, limit: int) -> dict:
    token = uuid.uuid4().hex
    timeout = settings["runtime"]["startup_timeout"]
    # Type=notify keeps systemd-run waiting until the owned socket passes /health.
    args = [
        "systemd-run",
        "--user",
        "--collect",
        "--service-type=notify",
        "--expand-environment=no",
        f"--unit={UNIT}",
        f"--description=Tensey Agent {token}",
        f"--property=MemoryMax={limit}",
        "--property=MemorySwapMax=0",
        "--property=KillMode=control-group",
        "--property=TimeoutStopSec=3s",
        f"--property=TimeoutStartSec={timeout}s",
        sys.executable,
        *SUPERVISOR,
        token,
        str(limit),
        json.dumps(settings),
    ]
    try:
        _run(args, timeout=timeout + 5)
        service = _service()
        if not service or service.token != token:
            raise RuntimeError("Lost ownership during startup")
        return _status(service, _settings(load_config()))
    except (Exception, KeyboardInterrupt) as error:
        try:
            service = _service()
            if service and service.token == token:
                _stop()
        except Exception as cleanup_error:
            error.add_note(f"Startup cleanup failed: {cleanup_error}")
        if isinstance(error, KeyboardInterrupt):
            raise
        reason = str(error).partition("\n")[0].rstrip(".") or "interrupted"
        raise RuntimeError(
            f"Startup failed: {reason}. Check journalctl --user -u {UNIT}"
        ) from error


def _manage(action: str) -> dict:
    if action not in COMMANDS:
        raise ValueError(f"Unknown runtime action: {action}")
    service = _service()
    if action == "stop":
        if service:
            _stop()
        return {"state": "stopped"}
    if action == "status" and not service:
        return {"state": "stopped"}
    settings = _settings(load_config())
    if service and action in ("start", "status"):
        return _status(service, settings)

    runtime = settings["runtime"]
    binary = runtime["server_bin"]
    help_text = _run([binary, "--help"])
    if any(
        flag not in help_text
        for flag in ("--model", "--host", "--port", "--cors-origins", "--parallel")
    ):
        raise RuntimeError(f"Incompatible llama-server: {binary}")
    if runtime["gpu_layers"]:
        devices = _run([binary, "--list-devices"]).partition("Available devices:")[2]
        if not devices.strip() or "(none)" in devices:
            raise RuntimeError(
                "GPU layers requested but no offload device is available"
            )
    if service and action == "restart":
        if service.settings["runtime"]["port"] != runtime["port"]:
            _check_port(runtime["port"])
        _stop()
        service = None
    available, temp = _hardware(
        settings["safety"], 0 if service else settings["weights"]["size"]
    )
    if not service:
        _check_port(runtime["port"])
    if action == "doctor":
        state = _status(service, settings) if service else {"state": "stopped"}
        return {
            **state,
            "server_bin": binary,
            "model_path": settings["model"],
            "available_ram_mb": available,
            "cpu_temperature_c": temp,
        }
    return _launch(
        settings, (available - settings["safety"]["min_available_ram_mb"]) * MIB
    )


@contextmanager
def _locked():
    directory = xdg_paths().runtime_dir
    if directory is None:
        raise RuntimeError("Set an absolute XDG_RUNTIME_DIR")
    directory.mkdir(mode=0o700, exist_ok=True)
    if (
        directory.is_symlink()
        or directory.stat().st_uid != os.getuid()
        or directory.stat().st_mode & 0o077
    ):
        raise RuntimeError(f"Unsafe runtime directory: {directory}")
    with (directory / "runtime.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise AgentError(
                "busy", "Another runtime operation is in progress"
            ) from error
        yield


def manage(action: str) -> dict:
    with _locked():
        return _manage(action)


@contextmanager
def tokenizer_session(config: dict):
    """Use the configured tokenizer only if its runtime is already running."""
    with _locked():
        service = _service()
        yield _ready_pid(service, _settings(config)) if service else None


@contextmanager
def inference_session():
    """Keep lifecycle operations and other requests out until the slot is released."""
    with _locked():
        service = _service()
        if service is None:
            _manage("start")
            service = _service()
        if service is None:
            raise RuntimeError("Runtime disappeared during startup")
        config = load_config()
        pid = _ready_pid(service, _settings(config))
        yield config, service, pid


def verify_target(service: Service, pid: int) -> None:
    if _service() != service or _ready_pid(service, _settings(load_config())) != pid:
        raise RuntimeError("Runtime changed before inference")


def stop_if_current(service: Service) -> None:
    if _service() == service:
        _stop()


if __name__ == "__main__":
    try:
        _supervise(json.loads(sys.argv[3]), int(sys.argv[2]))
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))

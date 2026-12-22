"""Manage one loopback llama-server in a transient systemd user service."""

import fcntl
import http.client
import json
import os
import re
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from pathlib import Path
from typing import NamedTuple

# The isolated supervisor must import the exact package that started it.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensey_agent import thermal
from tensey_agent.config import load_config, xdg_paths
from tensey_agent.protocol import AgentError, RuntimeSetupError

COMMANDS = ("doctor", "start", "stop", "restart", "status")
UNIT = "tensey-agent.service"
HOST = "127.0.0.1"
MIB = 1024 * 1024
MEMINFO = Path("/proc/meminfo")
SUPERVISOR = ["-I", "-B", str(Path(__file__).resolve())]
STOP_TIMEOUT = 8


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


def _check_ram(safety: dict, model_bytes: int = 0) -> int:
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
    return available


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


def _supervise(settings: dict, limit: int, token: str) -> None:
    group = _cgroup("self")
    if (
        group.name != UNIT
        or (group / "memory.max").read_text().strip() != str(limit)
        or (group / "memory.swap.max").read_text().strip() != "0"
    ):
        raise RuntimeError("Cannot verify the service RAM and swap limits")
    runtime = settings["runtime"]
    _check_ram(settings["safety"], settings["weights"]["size"])
    monitor = thermal.Monitor(settings["safety"], _runtime_directory(), token)
    readings = thermal.read_cpu_sensors()
    monitor.publish(readings)
    if thermal.hottest_sensor(readings) is None:
        raise RuntimeError("Cannot verify CPU temperature")
    _check_port(runtime["port"])
    deadline = time.monotonic() + runtime["startup_timeout"]
    notify = os.environ.pop("NOTIFY_SOCKET")
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        _serve(settings, monitor, notify, deadline, lambda: stopping)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _serve(settings, monitor, notify, deadline, stopping):
    if stopping():
        return
    ready = False
    port = settings["runtime"]["port"]
    child = subprocess.Popen(_command(settings), env=_server_env())
    try:
        while not stopping() and child.poll() is None:
            _check_ram(settings["safety"])
            monitor.publish(thermal.read_cpu_sensors())
            if not ready:
                if time.monotonic() >= deadline:
                    raise RuntimeError("llama-server startup timed out")
                if _healthy(child.pid, port):
                    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                        if notify.startswith("@"):
                            notify = "\0" + notify[1:]
                        sock.sendto(b"READY=1", notify)
                    ready = True
            time.sleep(thermal.SAMPLE_INTERVAL)
        if not stopping():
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


def _unit(timeout: float = 5) -> dict:
    output = _run(
        [
            "systemctl",
            "--user",
            "show",
            UNIT,
            "--property=LoadState,ActiveState,Transient,Description,MainPID,ControlGroup,InvocationID",
        ],
        timeout=timeout,
    )
    return dict(line.split("=", 1) for line in output.splitlines())


def _service(timeout: float = 5) -> Service | None:
    props = _unit(timeout)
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
        r"^Insufficient RAM: [0-9]+ MiB available, [0-9]+ MiB reserved, [0-9.]+ MiB to load$"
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
        if re.fullmatch(causes, reason):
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


def _verify_stopped(service: Service, deadline: float) -> None:
    while (remaining := deadline - time.monotonic()) > 0:
        unit = _unit(timeout=min(1, remaining))
        if unit["LoadState"] == "not-found":
            return
        if unit.get("InvocationID") != service.invocation_id:
            raise RuntimeError(
                "Runtime changed while stopping; replacement left running"
            )
        time.sleep(min(0.05, remaining))
    raise AgentError("timeout", "Could not confirm runtime stopped")


def _stop(service: Service) -> None:
    deadline = time.monotonic() + STOP_TIMEOUT
    try:
        fd = os.pidfd_open(service.pid)
    except ProcessLookupError:
        _verify_stopped(service, deadline)
        return
    try:
        # A stop by unit name would also target a replacement created after this check.
        unit = _unit()
        if unit["LoadState"] != "not-found":
            if _service() != service:
                raise RuntimeError(
                    "Runtime changed before Stop; replacement left running"
                )
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            exited = select.poll()
            exited.register(fd, select.POLLIN)
            if not exited.poll(max(0, int((deadline - time.monotonic()) * 1000))):
                raise AgentError("timeout", "Managed supervisor did not exit")
    finally:
        os.close(fd)
    _verify_stopped(service, deadline)


def _launch(settings: dict, limit: int, on_target=None) -> dict:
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
        f"--setenv=XDG_RUNTIME_DIR={_runtime_directory().parent}",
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
        if on_target is not None:
            on_target(token)
        _run(args, timeout=timeout + 5)
        service = _service()
        if not service or service.token != token:
            raise RuntimeError("Lost ownership during startup")
        return _status(service, _settings(load_config()))
    except (Exception, KeyboardInterrupt) as error:
        try:
            service = _service()
            if service and service.token == token:
                _stop(service)
        except Exception as cleanup_error:
            error.add_note(f"Startup cleanup failed: {cleanup_error}")
        if isinstance(error, KeyboardInterrupt):
            raise
        reason = str(error).partition("\n")[0].rstrip(".") or "interrupted"
        raise RuntimeError(
            f"Startup failed: {reason}. Check journalctl --user -u {UNIT}"
        ) from error


def _manage(action: str, on_target=None) -> dict:
    if action not in COMMANDS:
        raise ValueError(f"Unknown runtime action: {action}")
    service = _service()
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
        _stop(service)
        service = None
    available = _check_ram(
        settings["safety"], 0 if service else settings["weights"]["size"]
    )
    if not service:
        _check_port(runtime["port"])
    if action == "doctor":
        state = _status(service, settings) if service else {"state": "stopped"}
        sensor = thermal.hottest_sensor(thermal.read_cpu_sensors())
        return {
            **state,
            "server_bin": binary,
            "model_path": settings["model"],
            "available_ram_mb": available,
            "cpu_temperature_c": sensor.temperature_c if sensor else None,
        }
    return _launch(
        settings,
        (available - settings["safety"]["min_available_ram_mb"]) * MIB,
        on_target,
    )


def _runtime_directory(*, create=True) -> Path:
    directory = xdg_paths().runtime_dir
    if directory is None:
        raise RuntimeError("Set an absolute XDG_RUNTIME_DIR")
    if create:
        directory.mkdir(mode=0o700, exist_ok=True)
    if (
        directory.is_symlink()
        or directory.stat().st_uid != os.getuid()
        or directory.stat().st_mode & 0o077
    ):
        raise RuntimeError(f"Unsafe runtime directory: {directory}")
    return directory


@contextmanager
def _file_lock(path: Path, mode: int):
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_WRONLY, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError(f"Unsafe runtime lock: {path}")
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise AgentError(
                "busy", "Another runtime operation is in progress"
            ) from error
        yield
    finally:
        os.close(fd)


@contextmanager
def _locked():
    directory = _runtime_directory()
    with ExitStack() as stack:
        with _file_lock(directory / "stop.lock", fcntl.LOCK_SH):
            stack.enter_context(_file_lock(directory / "runtime.lock", fcntl.LOCK_EX))
        yield


def manual_stop(cancel_active, target=None) -> dict:
    directory = _runtime_directory()
    with _file_lock(directory / "stop.lock", fcntl.LOCK_EX):
        service = _service()
        if target is not None and service is not None and service != target:
            raise RuntimeError("Runtime changed before Stop; replacement left running")
        target = target or service
        deadline = time.monotonic() + STOP_TIMEOUT
        cancel_sent = False
        while True:
            try:
                with _file_lock(directory / "runtime.lock", fcntl.LOCK_EX):
                    service = _service()
                    if service is not None:
                        if service != target:
                            raise RuntimeError(
                                "Runtime changed before Stop; replacement left running"
                            )
                        _stop(service)
                    elif target is not None:
                        _verify_stopped(target, deadline)
                    return {"state": "stopped"}
            except AgentError as error:
                if error.code != "busy":
                    raise
            if time.monotonic() >= deadline:
                raise AgentError(
                    "timeout", "Runtime operation did not release its lock"
                )
            if not cancel_sent:
                candidate = target or _service()
                if candidate is not None and cancel_active(directory, candidate):
                    target = candidate
                    cancel_sent = True
            time.sleep(0.05)


def manage(action: str) -> dict:
    if action == "stop":
        from tensey_agent.control import cancel_request

        return manual_stop(cancel_request)
    with _locked():
        return _manage(action)


@contextmanager
def tokenizer_session(config: dict):
    """Use the configured tokenizer only if its runtime is already running."""
    with _locked():
        service = _service()
        yield _ready_pid(service, _settings(config)) if service else None


@contextmanager
def inference_session(control=None):
    """Keep lifecycle operations and other requests out until the slot is released."""
    with _locked(), control if control is not None else nullcontext():
        service = _service()
        if service is None:
            _manage("start", on_target=control.bind if control is not None else None)
            service = _service()
        if service is None:
            raise RuntimeError("Runtime disappeared during startup")
        if control is not None:
            control.bind(service.token)
        config = load_config()
        pid = _ready_pid(service, _settings(config))
        yield config, service, pid


def verify_target(service: Service, pid: int) -> None:
    if _service() != service or _ready_pid(service, _settings(load_config())) != pid:
        raise RuntimeError("Runtime changed before inference")


def stop_if_current(service: Service) -> None:
    if _service() == service:
        _stop(service)


def thermal_status(expected_token=None, *, timeout=5) -> dict:
    try:
        service = _service(timeout)
        if service is None:
            return thermal.unknown("runtime_stopped")
        if expected_token is not None and service.token != expected_token:
            return thermal.unknown("runtime_changed")
        directory = _runtime_directory(create=False)
        snapshot = thermal.read_snapshot(directory, service.pid, service.token)
        if snapshot["timestamp"] is not None and _service(timeout) != service:
            return thermal.unknown("runtime_changed")
        return snapshot
    except FileNotFoundError:
        return thermal.unknown("snapshot_unavailable")
    except (
        OSError,
        RuntimeError,
        LookupError,
        ValueError,
        TypeError,
        subprocess.TimeoutExpired,
    ):
        return thermal.unknown("runtime_unverified")


if __name__ == "__main__":
    try:
        _supervise(json.loads(sys.argv[3]), int(sys.argv[2]), sys.argv[1])
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))

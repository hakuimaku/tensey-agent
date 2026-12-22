"""Request-local thermal monitoring and cooperative stop over a private socket."""

import json
import os
import selectors
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import uuid
from contextlib import ExitStack, suppress

from . import runtime, thermal

SOCKET_NAME = "request.sock"
PACKET_LIMIT = 1024
CONTROL_TIMEOUT = 1.5
LOOKUP_TIMEOUT = 0.35


def _same_user(connection):
    credentials = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    return struct.unpack("3i", credentials)[1] == os.getuid()


def _receive(connection):
    packet, _, flags, _ = connection.recvmsg(PACKET_LIMIT)
    if flags & socket.MSG_TRUNC or not packet:
        raise ValueError("Invalid request socket packet")
    data = json.loads(packet)
    if not isinstance(data, dict):
        raise TypeError("Invalid request socket packet")
    return data


def _send(connection, data):
    connection.sendall(json.dumps(data).encode())


def cancel_request(directory, service, *, request_id=None) -> bool:
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as connection:
        connection.settimeout(CONTROL_TIMEOUT)
        try:
            connection.connect(str(directory / SOCKET_NAME))
            if not _same_user(connection):
                raise RuntimeError("Request socket has a different owner")
            identity = _receive(connection)
            if not identity:
                return False
            if identity.get("runtime_token") != service.token:
                raise RuntimeError("Active request belongs to a different runtime")
            if request_id is not None and identity.get("request_id") != request_id:
                raise RuntimeError(
                    "The original request has ended; another request is active"
                )
            if not isinstance(identity.get("request_id"), str):
                raise TypeError("Invalid request socket identity")
            _send(connection, {**identity, "action": "stop"})
            return _receive(connection).get("accepted") is True
        except (
            FileNotFoundError,
            ConnectionError,
            TimeoutError,
            ValueError,
            TypeError,
        ):
            return False


def _remove_socket(path, inode=None):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if inode is not None and info.st_ino != inode:
        return
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise RuntimeError("Unsafe request socket path")
    path.unlink()


def _open_tty():
    try:
        fd = os.open("/dev/tty", os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
    except OSError:
        return None
    with suppress(OSError):
        if os.tcgetpgrp(fd) == os.getpgrp():
            return fd
    os.close(fd)
    return None


class RequestControl:
    def __init__(self, notify, *, interactive=False):
        self.notify = notify
        self.interactive = interactive
        self.token = None
        self.request_id = uuid.uuid4().hex
        self.completed = threading.Event()
        self.gate = threading.Lock()
        self.accepting = True
        self.cancelled = False
        self.resources = ExitStack()
        self.stop_thread = None
        self.tty = None

    def bind(self, token):
        self.token = token

    def __enter__(self):
        with ExitStack() as stack:
            path = runtime._runtime_directory() / SOCKET_NAME
            _remove_socket(path)
            listener = stack.enter_context(
                socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            )
            listener.bind(str(path))
            stack.callback(_remove_socket, path, path.lstat().st_ino)
            path.chmod(0o600)
            listener.listen(2)
            listener.setblocking(False)
            if self.interactive:
                self.tty = _open_tty()
                if self.tty is not None:
                    stack.callback(os.close, self.tty)
            self.thread = threading.Thread(target=self._watch, args=(listener,))
            self.resources = stack.pop_all()
        try:
            self.thread.start()
        except BaseException:
            self.resources.close()
            raise
        return self

    def finish(self, *, check_cancelled=False):
        with self.gate:
            self.accepting = False
            if check_cancelled and self.cancelled:
                raise KeyboardInterrupt

    def __exit__(self, *_):
        try:
            self.finish()
        finally:
            self.completed.set()
            try:
                self.thread.join()
            finally:
                self.resources.close()

    def wait_for_stop(self):
        if self.stop_thread is not None:
            self.stop_thread.join()

    def _service(self):
        token = self.token
        if token is not None:
            service = runtime._service(LOOKUP_TIMEOUT)
            if service is not None and service.token == token:
                return service
        return None

    def _connection(self, listener):
        with suppress(
            OSError, RuntimeError, ValueError, TypeError, subprocess.TimeoutExpired
        ):
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(thermal.SAMPLE_INTERVAL)
                service = self._service()
                if service is None or not self.accepting or not _same_user(connection):
                    _send(connection, {})
                    return
                identity = {
                    "request_id": self.request_id,
                    "runtime_token": service.token,
                }
                _send(connection, identity)
                requested = _receive(connection)
                with self.gate:
                    if (
                        not self.accepting
                        or requested != {**identity, "action": "stop"}
                        or self._service() != service
                    ):
                        _send(connection, {"accepted": False})
                        return
                    self.accepting = False
                    self.cancelled = True
                    try:
                        _send(connection, {"accepted": True})
                    finally:
                        # The CLI already translates SIGTERM into its cancellation contract.
                        os.kill(os.getpid(), signal.SIGTERM)

    def _stop_from_tty(self, service):
        try:
            runtime.manual_stop(
                lambda directory, target: cancel_request(
                    directory, target, request_id=self.request_id
                ),
                target=service,
            )
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            print(f"tensey-agent: Stop failed: {error}", file=sys.stderr, flush=True)
        else:
            print("tensey-agent: Model stopped.", file=sys.stderr, flush=True)

    def _watch(self, listener):
        previous = None
        tty_input = b""
        tty = self.tty
        with selectors.DefaultSelector() as selector:
            selector.register(listener, selectors.EVENT_READ)
            if tty is not None:
                selector.register(tty, selectors.EVENT_READ)
            while not self.completed.is_set():
                if (
                    self.notify is not None
                    and self.token is not None
                    and self.accepting
                ):
                    snapshot = runtime.thermal_status(
                        self.token, timeout=LOOKUP_TIMEOUT
                    )
                    current = (
                        snapshot["state"],
                        snapshot["critical_sensor"] is not None,
                    )
                    if current != previous and (
                        previous is not None or snapshot["timestamp"] is not None
                    ):
                        self.notify(snapshot, tty is not None)
                        previous = current
                for key, _ in selector.select(thermal.SAMPLE_INTERVAL):
                    if self.completed.is_set():
                        break
                    if key.fileobj is listener:
                        self._connection(listener)
                    else:
                        try:
                            data = (
                                os.read(tty, PACKET_LIMIT)
                                if os.tcgetpgrp(tty) == os.getpgrp()
                                else b""
                            )
                        except OSError:
                            data = b""
                        if not data:
                            selector.unregister(tty)
                            tty = None
                            continue
                        *lines, tail = (tty_input + data).split(b"\n")
                        tty_input = tail[-PACKET_LIMIT:]
                        if any(line.strip() == b"stop" for line in lines):
                            self._tty_stop()
                            if self.stop_thread is not None:
                                selector.unregister(tty)
                                tty = None

    def _tty_stop(self):
        try:
            service = self._service()
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            service = None
        if service is None or not self.accepting:
            print(
                "tensey-agent: No verified runtime to stop yet.",
                file=sys.stderr,
                flush=True,
            )
            return
        self.stop_thread = threading.Thread(target=self._stop_from_tty, args=(service,))
        self.stop_thread.start()

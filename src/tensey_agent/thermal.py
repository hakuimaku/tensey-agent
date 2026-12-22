"""Sample CPU hwmon channels and publish the managed runtime's thermal state."""

import json
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

HWMON = Path("/sys/class/hwmon")
CPU_DRIVERS = {"coretemp", "k10temp", "zenpower"}
SAMPLE_INTERVAL = 0.25
MAX_SAMPLE_GAP = 4 * SAMPLE_INTERVAL
RECOVERY_MARGIN_C = 2


class Sensor(NamedTuple):
    driver: str
    device: str
    input: str
    label: str | None
    temperature_c: float | None
    critical_alarm: bool


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def read_cpu_sensors() -> list[Sensor]:
    readings = []
    for device in sorted(HWMON.glob("hwmon*")):
        driver = _read(device / "name")
        if driver not in CPU_DRIVERS:
            continue
        for channel in sorted(device.glob("temp*_input")):
            stem = channel.name.removesuffix("_input")
            try:
                temperature = int(_read(channel)) / 1000
            except (ValueError, OverflowError):
                temperature = None
            readings.append(
                Sensor(
                    driver,
                    device.name,
                    channel.name,
                    _read(device / f"{stem}_label") or None,
                    temperature,
                    any(
                        _read(device / f"{stem}_{alarm}_alarm") == "1"
                        for alarm in ("crit", "emergency")
                    ),
                )
            )
    return readings


def hottest_sensor(readings: list[Sensor]) -> Sensor | None:
    return max(
        (sensor for sensor in readings if sensor.temperature_c is not None),
        key=lambda sensor: sensor.temperature_c,
        default=None,
    )


def _replace_snapshot(path: Path, snapshot: dict) -> None:
    # A single supervisor owns the unit. Reuse its temporary path after a crash.
    pending = path.with_suffix(".tmp")
    pending.unlink(missing_ok=True)
    fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(snapshot, stream, allow_nan=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class Monitor:
    def __init__(self, safety: dict, directory: Path, token: str):
        self.threshold = safety["max_temperature"]
        self.warning_seconds = safety["temperature_warning_seconds"]
        self.path = directory / "thermal.json"
        self.token = token
        self.peak = None
        self.warning_sensor = None
        self.hot_since = None
        self.cool_since = None
        self.previous_sample = None
        self.previous_transition = None
        self.publish_failed = False

    def observe(self, readings: list[Sensor], now: float) -> dict:
        hottest = hottest_sensor(readings)
        temperature = hottest.temperature_c if hottest else None
        if hottest and (self.peak is None or temperature > self.peak.temperature_c):
            self.peak = hottest
        if (
            self.previous_sample is not None
            and now - self.previous_sample > MAX_SAMPLE_GAP
        ):
            self.hot_since = self.cool_since = None
        self.previous_sample = now

        duration = 0.0
        if temperature is not None and temperature >= self.threshold:
            self.cool_since = None
            if self.hot_since is None:
                self.hot_since = now
            duration = now - self.hot_since
            if self.warning_sensor is None and duration >= self.warning_seconds:
                self.warning_sensor = hottest
        else:
            self.hot_since = None
            if (
                self.warning_sensor
                and temperature is not None
                and temperature <= self.threshold - RECOVERY_MARGIN_C
            ):
                if self.cool_since is None:
                    self.cool_since = now
                if now - self.cool_since >= self.warning_seconds:
                    self.warning_sensor = None
            else:
                self.cool_since = None

        critical = next((sensor for sensor in readings if sensor.critical_alarm), None)
        if critical:
            state = "warning"
        elif temperature is None:
            state = "unknown"
        elif self.warning_sensor:
            state = "warning"
        elif self.hot_since is not None:
            state = "pending"
        else:
            state = "normal"

        return {
            "runtime_token": self.token,
            "supervisor_pid": os.getpid(),
            "timestamp": time.time(),
            "sampled_at_monotonic": now,
            "state": state,
            "temperature_c": temperature,
            "peak_c": self.peak.temperature_c if self.peak else None,
            "warning_threshold_c": self.threshold,
            "duration_seconds": duration,
            "sensor": hottest._asdict() if hottest else None,
            "peak_sensor": self.peak._asdict() if self.peak else None,
            "warning_sensor": (
                self.warning_sensor._asdict() if self.warning_sensor else None
            ),
            "critical_sensor": critical._asdict() if critical else None,
            "sensors": [sensor._asdict() for sensor in readings],
        }

    def publish(self, readings: list[Sensor]) -> None:
        snapshot = self.observe(readings, time.monotonic())
        state = snapshot["state"]
        critical = snapshot["critical_sensor"]
        transition = (state, critical is not None)
        if transition != self.previous_transition:
            sensor = critical or snapshot["warning_sensor"] or snapshot["sensor"]
            message = (
                f"CPU thermal state={state} sensor={json.dumps(sensor)} "
                f"peak_c={snapshot['peak_c']} threshold_c={self.threshold} "
                f"duration_seconds={snapshot['duration_seconds']:.2f}"
            )
            if critical:
                message += (
                    ". Driver reports a critical CPU thermal alarm. Stop the model."
                )
            print(message, file=sys.stderr, flush=True)
            self.previous_transition = transition

        try:
            _replace_snapshot(self.path, snapshot)
        except OSError as error:
            if not self.publish_failed:
                print(
                    f"Cannot publish CPU thermal state: {error}",
                    file=sys.stderr,
                    flush=True,
                )
            self.publish_failed = True
        else:
            self.publish_failed = False

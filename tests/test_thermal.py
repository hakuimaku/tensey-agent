import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tensey_agent import thermal
from tensey_agent.config import load_config


class ThermalTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.monitor = thermal.Monitor(load_config()["safety"], self.root, "runtime1")

    def sensor(self, temperature, *, alarm=False):
        return thermal.Sensor(
            "coretemp", "hwmon5", "temp1_input", "Package id 0", temperature, alarm
        )

    def test_hwmon_sources_and_read_failures(self):
        package = self.root / "hwmon3"
        package.mkdir()
        for name, value in {
            "name": "coretemp",
            "temp1_input": "82000",
            "temp1_label": "Package id 0",
            "temp2_input": "84000",
            "temp2_label": "Core 0",
            "temp3_input": "invalid",
            "temp3_crit_alarm": "1",
        }.items():
            (package / name).write_text(value)
        (package / "temp4_input").symlink_to(package / "missing")
        for index, driver, temp in ((4, "amdgpu", "99000"), (5, "k10temp", "73000")):
            device = self.root / f"hwmon{index}"
            device.mkdir()
            (device / "name").write_text(driver)
            (device / "temp1_input").write_text(temp)
        with patch.object(thermal, "HWMON", self.root):
            package, core, critical, missing, amd = thermal.read_cpu_sensors()
        self.assertEqual(
            package,
            thermal.Sensor(
                "coretemp", "hwmon3", "temp1_input", "Package id 0", 82, False
            ),
        )
        self.assertEqual(core.label, "Core 0")
        self.assertIs(
            thermal.hottest_sensor([package, core, critical, missing, amd]), core
        )
        self.assertTrue(critical.critical_alarm)
        self.assertIsNone(critical.temperature_c)
        self.assertIsNone(missing.temperature_c)
        self.assertEqual(
            (amd.driver, amd.label, amd.temperature_c), ("k10temp", None, 73)
        )

    def test_single_spike_is_saved_as_peak_without_warning(self):
        for spike in (82, 84):
            for now, temp, state in (
                (0, 42, "normal"),
                (0.25, spike, "pending"),
                (0.5, 42, "normal"),
            ):
                with self.subTest(spike=spike, state=state):
                    snapshot = self.monitor.observe([self.sensor(temp)], now + spike)
                    self.assertEqual(snapshot["state"], state)
            self.assertEqual(snapshot["peak_c"], spike)
            self.assertEqual(snapshot["peak_sensor"]["label"], "Package id 0")

    def test_warning_and_recovery_after_continuous_samples(self):
        for now in range(3):
            state = self.monitor.observe([self.sensor(84)], now)
            self.assertEqual(state["state"], "pending")
        snapshot = self.monitor.observe([self.sensor(84)], 3)
        self.assertEqual(snapshot["state"], "warning")
        self.assertEqual(snapshot["duration_seconds"], 3)
        self.assertEqual(snapshot["warning_sensor"]["input"], "temp1_input")
        for now, temp in ((4, 80), (5, 81), (6, 80), (7, 80), (8, 80)):
            self.assertEqual(
                self.monitor.observe([self.sensor(temp)], now)["state"], "warning"
            )
        self.assertEqual(self.monitor.observe([self.sensor(80)], 9)["state"], "normal")

    def test_unknown_and_missed_samples_reset_pending_duration(self):
        hot = self.sensor(86)
        self.monitor.observe([hot], 0)
        missing = self.monitor.observe([], 0.5)
        self.assertEqual(missing["state"], "unknown")
        self.assertIsNone(missing["temperature_c"])
        self.assertEqual(missing["peak_c"], 86)
        for now in (1, 10):
            snapshot = self.monitor.observe([hot], now)
            self.assertEqual(snapshot["state"], "pending")
            self.assertEqual(snapshot["duration_seconds"], 0)

    def test_critical_alarm_is_immediate_with_or_without_numeric_sample(self):
        for temperature in (None, 42):
            with self.subTest(temperature=temperature):
                critical = self.sensor(temperature, alarm=True)
                snapshot = self.monitor.observe([critical], 0)
                self.assertEqual(snapshot["state"], "warning")
                self.assertEqual(snapshot["critical_sensor"], critical._asdict())
                self.assertIsNone(snapshot["warning_sensor"])

    def test_snapshot_replaces_old_identity_and_logs_warning_once(self):
        self.monitor.path.write_text('{"runtime_token":"old"}')
        scratch = self.monitor.path.with_suffix(".tmp")
        scratch.write_text("interrupted write")
        stderr = io.StringIO()
        with (
            patch.object(thermal.sys, "stderr", stderr),
            patch.object(thermal.time, "monotonic", side_effect=[0, 1, 2, 3, 4]),
        ):
            for _ in range(5):
                self.monitor.publish([self.sensor(84)])
        snapshot = json.loads(self.monitor.path.read_text())
        self.assertEqual(snapshot["runtime_token"], "runtime1")
        self.assertEqual(snapshot["supervisor_pid"], os.getpid())
        self.assertEqual(snapshot["sampled_at_monotonic"], 4)
        self.assertGreater(snapshot["timestamp"], 0)
        self.assertEqual(snapshot["state"], "warning")
        self.assertEqual(self.monitor.path.stat().st_mode & 0o777, 0o600)
        self.assertFalse(scratch.exists())
        self.assertEqual(stderr.getvalue().count("state=warning"), 1)

    def test_snapshot_write_failure_preserves_previous_file_and_retries(self):
        old_snapshot = '{"runtime_token":"old"}'
        self.monitor.path.write_text(old_snapshot)
        stderr = io.StringIO()
        with (
            patch.object(thermal.sys, "stderr", stderr),
            patch.object(Path, "replace", side_effect=PermissionError("test")),
        ):
            self.monitor.publish([self.sensor(42)])
            self.monitor.publish([self.sensor(41)])
        self.assertEqual(self.monitor.path.read_text(), old_snapshot)
        self.assertFalse(self.monitor.path.with_suffix(".tmp").exists())
        self.assertEqual(stderr.getvalue().count("Cannot publish CPU thermal state"), 1)
        with patch.object(thermal.sys, "stderr", stderr):
            self.monitor.publish([self.sensor(40)])
        self.assertEqual(json.loads(self.monitor.path.read_text())["temperature_c"], 40)

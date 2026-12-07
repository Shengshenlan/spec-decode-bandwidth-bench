"""Unit tests for code/grab_gpu_and_run.py (0 CCU, purely offline)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import grab_gpu_and_run as grab  # noqa: E402


class TestGrabGpuAndRun(unittest.TestCase):
    def test_arm_schedule_orders(self) -> None:
        self.assertEqual(
            grab.build_arm_schedule(["M1", "M2"], "ar_spec"),
            [("M1", "ar"), ("M1", "spec"), ("M2", "ar"), ("M2", "spec")],
        )
        self.assertEqual(
            grab.build_arm_schedule(["M1", "M2"], "spec_ar"),
            [("M1", "spec"), ("M1", "ar"), ("M2", "spec"), ("M2", "ar")],
        )
        self.assertEqual(
            grab.build_arm_schedule(["M1", "M2"], "interleaved"),
            [("M1", "ar"), ("M1", "spec"), ("M2", "spec"), ("M2", "ar")],
        )

    def test_remote_job_uses_posix_lf_and_inputs(self) -> None:
        script = grab.build_remote_job(
            gpu="L4",
            label="nat15-l4-test",
            models=["M1"],
            suites=["nq_open", "spec_bench"],
            arm_order="spec_ar",
            has_inputs=True,
        )
        self.assertNotIn("\r\n", script)
        self.assertIn("cd /content/paper", script)
        self.assertIn("--inputs inputs.jsonl", script)
        spec_pos = script.index("--arm spec")
        ar_pos = script.index("--arm ar")
        self.assertLess(spec_pos, ar_pos)

    def test_classify_cli_error(self) -> None:
        self.assertEqual(grab.classify_cli_error("HTTP 401 Unauthorized", 1)[0], "auth_error")
        self.assertEqual(grab.classify_cli_error("invalid_grant: token expired", 1)[0], "auth_error")
        self.assertEqual(
            grab.classify_cli_error("503 Service Unavailable", 1),
            ("allocation_failed", "Service Unavailable"),
        )
        self.assertEqual(
            grab.classify_cli_error("TooManyAssignments on backend", 1),
            ("allocation_failed", "TooManyAssignments"),
        )

    def test_dry_run_spends_zero_ccu(self) -> None:
        rc = grab.main(["--gpu-order", "L4", "T4", "--models", "M1", "--suites", "nq_open", "spec_bench"])
        self.assertEqual(rc, 0)

    def test_make_bundle_contains_job_and_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "workloads.jsonl"
            inp.write_text('{"sample_id":"1"}\n', encoding="utf-8")
            bundle = tmp / "paper.zip"
            grab.make_bundle(bundle, "echo ok\n", inp)
            with zipfile.ZipFile(bundle) as zf:
                names = set(zf.namelist())
                self.assertIn("job.sh", names)
                self.assertIn("inputs.jsonl", names)
                for fname in grab.BUNDLE_FILES:
                    self.assertIn(fname, names)
                self.assertEqual(zf.read("job.sh"), b"echo ok\n")

    def test_confirm_aborts_immediately_when_not_logged_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "workloads.jsonl"
            inp.write_text('{"sample_id":"1"}\n', encoding="utf-8")
            with mock.patch.object(grab, "check_auth_and_sessions", return_value=(False, [], "auth_error: Unauthorized")):
                rc = grab.main([
                    "--gpu-order", "L4",
                    "--models", "M1",
                    "--suites", "nq_open",
                    "--inputs", str(inp),
                    "--out-dir", str(tmp / "out"),
                    "--confirm",
                ])
            self.assertEqual(rc, 3)

    def test_confirm_refuses_when_active_session_exists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "workloads.jsonl"
            inp.write_text('{"sample_id":"1"}\n', encoding="utf-8")
            with mock.patch.object(
                grab, "check_auth_and_sessions", return_value=(True, ["Hardware: L4 (running)"], None)
            ):
                rc = grab.main([
                    "--gpu-order", "L4",
                    "--models", "M1",
                    "--suites", "nq_open",
                    "--inputs", str(inp),
                    "--out-dir", str(tmp / "out"),
                    "--confirm",
                ])
            self.assertEqual(rc, 4)


if __name__ == "__main__":
    unittest.main()

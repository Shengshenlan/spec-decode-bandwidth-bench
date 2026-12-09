"""Offline unit tests for Route B (#22) telemetry, v2 measurement engine, and Colab grabber."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import gpu_telemetry as gt
import grab_v2
import paper_measure_v2 as pm2


class DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i + 1 for i, _ in enumerate(text.split())] or [1]


class TestGpuTelemetry(unittest.TestCase):
    def test_parse_and_throttle_detection(self) -> None:
        r_ok = gt.parse_nvidia_smi_line(
            "1590, 5001, 58, 62.4, P0, 0x0000000000000000, 4120",
            ts_utc=100.0, mono_s=10.0, phase="ar",
        )
        self.assertIsNotNone(r_ok)
        assert r_ok is not None
        self.assertEqual(r_ok["sm_clock_mhz"], 1590)
        self.assertEqual(r_ok["temp_c"], 58)
        self.assertAlmostEqual(r_ok["power_w"], 62.4)
        self.assertFalse(r_ok["throttled"])

        r_th = gt.parse_nvidia_smi_line(
            "780, 5001, 86, 68.0, P2, 0x0000000000000060, 4120",
            ts_utc=101.0, mono_s=11.0, phase="ar",
        )
        assert r_th is not None
        self.assertTrue(r_th["throttled"])

        summary = gt.summarize_telemetry([r_ok, r_th])
        self.assertEqual(summary["samples"], 2)
        self.assertEqual(summary["throttled_samples"], 1)
        self.assertTrue(summary["drift_flag"])
        self.assertGreater(summary["sm_clock_drop_pct"], 50.0)

        # Idle 210 MHz sample + steady active 1410 MHz (A100) must NOT set drift_flag
        r_idle = gt.parse_nvidia_smi_line(
            "210, 1215, 32, 43.0, P8, 0x0000000000000001, 100",
            ts_utc=99.0, mono_s=9.0, phase="load-ar",
        )
        r_a100 = gt.parse_nvidia_smi_line(
            "1410, 1215, 40, 150.0, P0, 0x0000000000000000, 18000",
            ts_utc=100.0, mono_s=10.0, phase="run-ar",
        )
        assert r_idle is not None and r_a100 is not None
        s_a100 = gt.summarize_telemetry([r_idle, r_a100, r_a100])
        self.assertFalse(s_a100["drift_flag"])
        self.assertEqual(s_a100["active_drop_below_median_pct"], 0.0)

        # Steady L4 SwPowerCap (0x4) without thermal/HW drop must NOT set drift_flag
        r_l4 = gt.parse_nvidia_smi_line(
            "1590, 6251, 68, 71.5, P0, 0x0000000000000004, 18000",
            ts_utc=100.0, mono_s=10.0, phase="run-ar",
        )
        assert r_l4 is not None
        s_l4 = gt.summarize_telemetry([r_l4, r_l4, r_l4])
        self.assertFalse(s_l4["drift_flag"])
        self.assertEqual(s_l4["power_cap_fraction"], 1.0)
        self.assertEqual(s_l4["thermal_hw_throttled_fraction"], 0.0)

    def test_slice_window_nearest_fallback(self) -> None:
        recs = [
            {"mono_s": 10.0, "sm_clock_mhz": 1410, "temp_c": 50, "throttled": False},
            {"mono_s": 12.0, "sm_clock_mhz": 1410, "temp_c": 52, "throttled": False},
        ]
        s = gt.slice_telemetry_window(recs, 10.1, 10.2)
        self.assertEqual(s["samples"], 1)
        self.assertEqual(s["sm_clock_mhz"]["median"], 1410.0)


class TestPaperMeasureV2(unittest.TestCase):
    def test_merge_intervals_and_classify(self) -> None:
        merged = pm2.merge_intervals_us([(0, 10), (5, 15), (20, 25), (25, 30)])
        self.assertAlmostEqual(merged, 25.0)
        self.assertEqual(pm2.classify_cuda_kernel("ampere_bf16_s16816gemm_bf16_128x64"), "gemm")
        self.assertEqual(pm2.classify_cuda_kernel("flash_fwd_kernel_bf16"), "attention")
        self.assertEqual(pm2.classify_cuda_kernel("vllm::rms_norm_kernel"), "norm_rope_act")

    def test_achieved_bw_utilization(self) -> None:
        # L4 M1: 3.08 GB / 300 GB/s = 10.267 ms ideal; 14.58 ms actual -> 0.7042
        u = pm2.achieved_bw_utilization(3.08, 300.0, 14.58)
        assert u is not None
        self.assertAlmostEqual(u, 0.7042, places=3)
        # A100 M1: 3.08 GB / 1555 GB/s = 1.981 ms ideal; 5.71 ms actual -> 0.3469
        u_a100 = pm2.achieved_bw_utilization(3.08, 1555.0, 5.71)
        assert u_a100 is not None
        self.assertAlmostEqual(u_a100, 0.3469, places=3)

    def test_token_f1_and_normalize(self) -> None:
        self.assertEqual(pm2.token_f1("The capital is Paris.", "capital is paris"), 1.0)
        self.assertGreater(pm2.token_f1("Paris is in France", "Paris is in Europe"), 0.7)
        self.assertEqual(pm2.token_f1("apple", "banana"), 0.0)

    def test_planned_cases_v2_and_heldout_split(self) -> None:
        tok = DummyTok()
        rows = []
        for i in range(100):
            rows.append({"suite": "nq_open", "sample_id": f"nq-{i}", "task": "qa",
                         "prompt": f"Question {i}: what?", "stop": ["\n"], "max_tokens": 32})
        tasks = ["mt_bench", "translation", "summarization", "qa", "math_reasoning", "rag"]
        idx = 1
        for t in tasks:
            for j in range(80):
                rows.append({"suite": "spec_bench", "sample_id": f"spec-bench-{idx}", "task": t,
                             "prompt": f"Task {t} item {j} prompt words here", "stop": [], "max_tokens": 64})
                idx += 1

        cases = pm2.planned_cases_v2(
            tok,
            ["fixed_v2", "nq_open", "spec_bench_240", "spec_bench_uncapped", "temp_v2"],
            rows,
        )
        by_suite = {}
        for c in cases:
            by_suite[c["suite"]] = by_suite.get(c["suite"], 0) + 1
        # fixed_v2: 8 prompts * 8 lengths * 2 reps = 128
        self.assertEqual(by_suite["fixed_v2"], 128)
        self.assertEqual(by_suite["nq_open"], 100)
        self.assertEqual(by_suite["spec_bench_240"], 240)
        self.assertEqual(by_suite["spec_bench_uncapped"], 60)
        self.assertEqual(by_suite["temp_v2"], 48)
        # Verify uncapped cap=256 and temp_v2 temp=0.6
        self.assertTrue(all(c["cap"] == 256 for c in cases if c["suite"] == "spec_bench_uncapped"))
        self.assertTrue(all(c["temperature"] == 0.6 for c in cases if c["suite"] == "temp_v2"))

    def test_poisson_trace_determinism(self) -> None:
        nq = [{"suite": "nq_open", "item": f"nq-{i}", "ids": [1, 2], "cap": 32, "stops": ["\n"], "seed": i} for i in range(10)]
        sb = [{"suite": "spec_bench_240", "item": f"sb-{i}", "ids": [1, 2, 3], "cap": 64, "stops": [], "seed": i} for i in range(10)]
        t1 = pm2.build_poisson_arrival_trace(nq, sb, rate_rps=4.0, total_requests=20)
        t2 = pm2.build_poisson_arrival_trace(nq, sb, rate_rps=4.0, total_requests=20)
        self.assertEqual([x[0] for x in t1], [x[0] for x in t2])
        self.assertEqual(len(t1), 20)
        self.assertTrue(all(t1[i][0] <= t1[i + 1][0] for i in range(19)))

    def test_grab_v2_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "v2.zip"
            sh = grab_v2.build_v2_job_script(["python3 paper_measure_v2.py --mode smoke --output /content/v2_results.jsonl"])
            self.assertNotIn("\r", sh)
            grab_v2.make_v2_bundle(dest, sh, None)
            with zipfile.ZipFile(dest) as zf:
                names = set(zf.namelist())
                self.assertIn("paper_measure_v2.py", names)
                self.assertIn("gpu_telemetry.py", names)
                self.assertIn("job.sh", names)

    def test_main_runners_never_import_stage0_hbm_throttling(self) -> None:
        """Prove programmatically that v1 and Route B runners never use fake HBM throttling."""
        forbidden = (
            "weight_bandwidth",
            "bandwidth_contention",
            "bandwidth_decode",
            "t4_clock_probe",
            "import bandwidth",
            "from bandwidth",
        )
        for runner in ("paper_measure.py", "paper_measure_v2.py"):
            src = (ROOT / "code" / runner).read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, src, f"{runner} must never depend on Stage 0 probe {bad}")

    def test_stage0_hbm_probes_declare_unreliable_status(self) -> None:
        """Every Stage 0 HBM-freeze/hook script must explicitly warn it is not used in main results."""
        for name in (
            "weight_bandwidth.py",
            "bandwidth.py",
            "t4_clock_probe.py",
            "bandwidth_contention.py",
            "bandwidth_decode.py",
        ):
            src = (ROOT / "code" / name).read_text(encoding="utf-8")
            self.assertIn("HBM_METHOD_RELIABILITY", src, f"{name} missing formal reliability notice")
            self.assertIn('"used_in_v1_or_route_b_main_results": False', src)

    def test_untied_models_exclude_unread_embed_tokens_from_decode_stream(self) -> None:
        for key in ("Q3_8B", "Q3_14B", "LL3_8B"):
            spec = pm2.V2_MODELS[key]
            self.assertFalse(spec.tie_word_embeddings)
            self.assertLess(spec.stream_gb, spec.target_gb_bf16)
        for key in ("M1", "M2", "Q3_06B", "Q3_17B", "LL3_1B"):
            spec = pm2.V2_MODELS[key]
            self.assertTrue(spec.tie_word_embeddings)
            self.assertAlmostEqual(spec.stream_gb, spec.target_gb_bf16, places=3)


if __name__ == "__main__":
    unittest.main()

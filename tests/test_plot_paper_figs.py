"""Tests for ``code/plot_paper_figs.py`` (stdlib ``unittest``; also runs under pytest).

Run with either::

    python3 -m unittest discover -s tests -v
    python3 -m pytest tests/test_plot_paper_figs.py -q

The suite covers three things the figure generator must get right:

1. the SVG it emits is well-formed, self-contained and free of overlapping
   annotation boxes (the "no overlapping text" rule of the plan),
2. the numbers baked into the figures equal the numbers recomputed
   independently from ``results/v2_paper/*.json`` (numerical completeness),
3. Fig 4 / Fig 5 degrade gracefully: ``skipped_missing_input`` when the
   Stage-2 / Stage-4 artefacts do not exist yet, full render when a simulated
   artefact is dropped in.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import random
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import plot_paper_figs as pf  # noqa: E402

SVG_NS = "{http://www.w3.org/2000/svg}"
PAPER = ROOT / "results" / "v2_paper"
HAS_INPUTS = all(
    (PAPER / name).exists()
    for name in ("archive_audit.json", "stage1_l4_results.json",
                 "hardware_profile_t4.json", "hardware_profile_l4.json"))
requires_inputs = unittest.skipUnless(HAS_INPUTS, "results/v2_paper inputs not available")


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def svg_text(svg_path: Path) -> str:
    return svg_path.read_text(encoding="utf-8")


def texts_of(svg_path: Path) -> List[str]:
    root = ET.parse(str(svg_path)).getroot()
    return [element.text or "" for element in root.iter(SVG_NS + "text")]


def copy_inputs(target: Path) -> None:
    paper = target / "results" / "v2_paper"
    paper.mkdir(parents=True, exist_ok=True)
    for name in ("archive_audit.json", "stage1_l4_results.json",
                 "hardware_profile_t4.json", "hardware_profile_l4.json"):
        shutil.copy(PAPER / name, paper / name)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestNumericHelpers(unittest.TestCase):
    def test_tick_text_keeps_integers_and_fractions(self) -> None:
        self.assertEqual(pf._tick_text(0.0), "0")
        self.assertEqual(pf._tick_text(1000.0), "1000")
        self.assertEqual(pf._tick_text(250.0), "250")
        self.assertEqual(pf._tick_text(0.25, 2), "0.25")
        self.assertEqual(pf._tick_text(1.0), "1")

    def test_fmt_trims_only_decimals(self) -> None:
        self.assertEqual(pf._fmt(3.1581832, 2), "3.16")
        self.assertEqual(pf._fmt(2.0, 2), "2")
        self.assertEqual(pf._fmt(0.7334, 3), "0.733")
        self.assertEqual(pf._fmt(None), "n/a")
        self.assertEqual(pf._pct(-0.16685), "-16.7%")

    def test_nice_ticks_cover_range(self) -> None:
        ticks = pf._nice_ticks(0.0, 3.7)
        self.assertLessEqual(min(ticks), 0.0 + 1e-9)
        self.assertLessEqual(max(ticks), 3.7 + 1e-9)
        self.assertGreaterEqual(len(ticks), 4)

    def test_crossing_batch_is_geometric_and_bracketed(self) -> None:
        # 1.02x at B=32 and 0.89x at B=64 crosses 1.0x close to 35.
        crossing = pf.crossing_batch([(32.0, 1.0169), (64.0, 0.8870)], 1.0)
        self.assertIsNotNone(crossing)
        self.assertGreater(crossing, 32.0)
        self.assertLess(crossing, 64.0)
        # geometric interpolation (not linear in batch) sits below the midpoint
        self.assertLess(crossing, 48.0)
        # a curve that never brackets the target yields None
        self.assertIsNone(pf.crossing_batch([(1.0, 1.7), (2.0, 1.5)], 1.0))
        # an exact hit returns that batch
        self.assertEqual(pf.crossing_batch([(1.0, 1.5), (8.0, 1.0)], 1.0), 8.0)


class TestTextPlacer(unittest.TestCase):
    def test_placer_avoids_overlap_and_counts_failures(self) -> None:
        clip = pf.Box(0.0, 0.0, 200.0, 200.0)
        placer = pf.TextPlacer(clip)
        coordinates = [placer.place(100.0, 100.0, "same spot", size=10.0)
                       for _ in range(6)]
        boxes = placer.boxes
        self.assertEqual(len(boxes), 6)
        for index, left in enumerate(boxes):
            for right in boxes[index + 1:]:
                self.assertLessEqual(left.intersection_area(right), 1e-6)
        self.assertGreater(len({round(y, 3) for _x, y in coordinates}), 3)

    def test_placer_clamps_to_clip(self) -> None:
        clip = pf.Box(0.0, 0.0, 120.0, 60.0)
        placer = pf.TextPlacer(clip)
        _x, y = placer.place(120.0, 2.0, "top edge label", size=11.0, anchor="end")
        self.assertGreaterEqual(y, 0.0)
        self.assertLessEqual(y, 60.0)


# ---------------------------------------------------------------------------
# Real artefacts: Fig 1 - Fig 3
# ---------------------------------------------------------------------------


@requires_inputs
class TestRenderedFigures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="figs-real-"))
        cls.manifest = pf.build(ROOT, cls.tmp, export=False)
        cls.archive = load(PAPER / "archive_audit.json")
        cls.stage1 = load(PAPER / "stage1_l4_results.json")
        cls.l4 = load(PAPER / "hardware_profile_l4.json")
        cls.t4 = load(PAPER / "hardware_profile_t4.json")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def figure(self, key: str) -> Dict[str, Any]:
        for entry in self.manifest["figures"]:
            if entry["figure"] == key:
                return entry
        raise AssertionError(f"figure {key} missing from manifest")

    # -- structure ------------------------------------------------------
    def test_manifest_records_inputs_and_counts(self) -> None:
        self.assertEqual(self.manifest["schema"], pf.SCHEMA)
        self.assertGreaterEqual(self.manifest["counts"]["rendered"], 3)
        self.assertEqual(
            self.manifest["counts"]["rendered"]
            + self.manifest["counts"]["skipped_missing_input"]
            + self.manifest["counts"].get("skipped_no_usable_rows", 0),
            5,
        )
        inputs = self.manifest["inputs"]
        self.assertTrue(inputs["archive_audit"].endswith("archive_audit.json"))
        self.assertTrue(inputs["stage1_l4_results"].endswith("stage1_l4_results.json"))
        self.assertEqual(set(inputs["hardware"]), {"t4", "l4", "a100"})

    def test_svg_documents_are_wellformed(self) -> None:
        for key in ("fig1", "fig2", "fig3"):
            entry = self.figure(key)
            self.assertEqual(entry["status"], "rendered")
            path = Path(entry["file"])
            self.assertTrue(path.exists(), f"{key} file missing")
            line = svg_text(path).splitlines()[0]
            self.assertTrue(line.startswith("<?xml"))
            root = ET.parse(str(path)).getroot()
            self.assertTrue(root.tag.endswith("svg"))
            self.assertEqual(root.get("version"), "1.1")
            width = float(root.get("width"))
            height = float(root.get("height"))
            self.assertGreater(width, 500)
            self.assertGreater(height, 400)
            self.assertEqual(root.get("viewBox"), f"0 0 {width:.0f} {height:.0f}")
            # a figure needs real content, not an empty frame
            labels = texts_of(path)
            self.assertGreater(len(labels), 20)
            # numbers must be complete: check the rendered text nodes only, since
            # attribute names such as "dominant-baseline" contain "nan".
            for label in labels:
                self.assertNotIn("NaN", label, f"{key} leaked a NaN label")
                self.assertNotIn("nan", label, f"{key} leaked a nan label")
                self.assertNotIn("None", label, f"{key} leaked a None label")
                self.assertNotIn("n/a", label, f"{key} is missing a value")

    def test_annotations_do_not_overlap(self) -> None:
        for key in ("fig1", "fig2", "fig3"):
            entry = self.figure(key)
            self.assertEqual(entry["layout"]["text_collisions"], 0,
                             f"{key} has overlapping annotation boxes")

    # -- Fig 1 numbers ---------------------------------------------------
    def test_fig1_reproduces_archive_bias_and_engine_axis(self) -> None:
        values = self.figure("fig1")["key_values"]
        checks = {item["check"]: item["observed"] for item in self.archive["checks"]}
        self.assertAlmostEqual(values["naive_relative_error"]["gsm8k"],
                               checks["gsm8k_naive_relative_error"], places=9)
        self.assertAlmostEqual(values["naive_relative_error"]["nq_open"],
                               checks["nq_open_stop_control_naive_relative_error"], places=9)
        self.assertAlmostEqual(values["naive_relative_error"]["gsm8k"], -0.16685, places=4)
        self.assertAlmostEqual(values["naive_relative_error"]["nq_open"], -0.26112, places=4)
        self.assertAlmostEqual(values["nq_goodput_inflation"],
                               checks["nq_goodput_raw_inflation"], places=9)
        self.assertAlmostEqual(values["nq_goodput_inflation"], 1.11628, places=4)

        # Recompute the engine axis independently from the per-request rows.
        def goodput(rows, task, gamma):
            selected = [row for row in rows
                        if row["task"] == task and int(row["gamma"]) == gamma]
            return (sum(row["goodput_tokens"] for row in selected)
                    / sum(row["seconds"] for row in selected))

        def flatten(engine):
            rows = []
            for run in self.stage1["vllm"]["engine_axis_m1"]:
                if run["engine"] != engine:
                    continue
                for request in run["requests"]:
                    row = dict(request)
                    row["gamma"] = run["gamma"]
                    rows.append(row)
            return rows

        engines = {"hf_sdpa": self.stage1["hf_matched_m1"],
                   "vllm_eager": flatten("vllm_cg_none"),
                   "vllm_cudagraph": flatten("vllm_cg_default")}
        for engine, rows in engines.items():
            for task in ("gsm8k", "nq_open"):
                expected = goodput(rows, task, 3) / goodput(rows, task, 0)
                self.assertAlmostEqual(values["engine_speedup"][engine][task], expected,
                                       places=9)
        # the headline numbers quoted in the issue / plan
        self.assertAlmostEqual(values["engine_speedup"]["hf_sdpa"]["gsm8k"], 0.81, places=2)
        self.assertAlmostEqual(values["engine_speedup"]["vllm_eager"]["gsm8k"], 1.02, places=2)
        self.assertAlmostEqual(values["engine_speedup"]["vllm_cudagraph"]["gsm8k"], 1.58,
                               places=2)
        self.assertAlmostEqual(values["engine_speedup"]["vllm_cudagraph"]["nq_open"], 0.64,
                               places=2)
        self.assertTrue(self.manifest["figures"][0].get("key_values"))

    def test_fig1_svg_labels_carry_the_numbers(self) -> None:
        texts = " | ".join(texts_of(Path(self.figure("fig1")["file"])))
        for token in ("-16.7%", "-26.1%", "+11.6%", "0.81x", "1.02x", "1.58x", "0.64x",
                      "GSM8K", "NQ-Open"):
            self.assertIn(token, texts, f"fig1 is missing the {token} annotation")

    # -- Fig 2 numbers ---------------------------------------------------
    def test_fig2_bandwidth_and_lm_head_share(self) -> None:
        values = self.figure("fig2")["key_values"]
        for key, payload in (("l4", self.l4), ("t4", self.t4)):
            self.assertAlmostEqual(values["bandwidth_GB_s"][key],
                                   payload["streaming_bandwidth"]["read_write_GB_s"],
                                   places=9)
            # same selection rule as the module: the native bf16 block when the
            # device supports it (T4 reports bf16 without a peak, so it falls back)
            block = None
            for candidate in payload["gemm"]["precisions"]:
                if candidate["precision"] == "bfloat16" and candidate.get("peak_tflops"):
                    block = candidate
            if block is None:
                block = payload["gemm"]["precisions"][0]
            for name, model in block["models"].items():
                measured = {float(m): value for m, value in model["F_eff_tflops"].items()
                            if value}
                self.assertAlmostEqual(values["F_eff_max_tflops"][key][name],
                                       max(measured.values()), places=9)
                plan = payload["plan"]["models"][name]
                shapes = plan["linear_shapes"]
                head = shapes["lm_head"]["K"] * shapes["lm_head"]["N"]
                body = sum(shape["K"] * shape["N"] for key_name, shape in shapes.items()
                           if key_name != "lm_head")
                body *= plan["shape"]["num_hidden_layers"]
                self.assertAlmostEqual(values["lm_head_share"][key][name],
                                       head / (head + body), places=9)
        # research-plan reference point: lm_head is 15.1% of the 1.5B linear weights
        self.assertAlmostEqual(
            values["lm_head_share"]["l4"]["qwen2.5-1.5b-instruct"], 0.1512, places=4)
        self.assertAlmostEqual(values["bandwidth_GB_s"]["t4"], 240.179, places=3)
        self.assertAlmostEqual(values["bandwidth_GB_s"]["l4"], 230.49, places=2)

    def test_fig2_svg_contains_every_model(self) -> None:
        texts = " | ".join(texts_of(Path(self.figure("fig2")["file"])))
        for token in ("Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "15.1%", "T4", "L4"):
            self.assertIn(token, texts, f"fig2 is missing {token}")

    # -- Fig 3 numbers ---------------------------------------------------
    def test_fig3_batch_knee_matches_measurements(self) -> None:
        values = self.figure("fig3")["key_values"]
        measured: Dict[str, Dict[int, Dict[str, float]]] = {}
        for run in self.stage1["vllm"]["batch_knee_m1"]:
            kind, gamma, batch = run["batch_kind"], int(run["gamma"]), int(run["batch_size"])
            rates = [rep["batch_goodput_tok_s"] for rep in run["reps"]]
            measured.setdefault(kind, {}).setdefault(gamma, {})[batch] = sum(rates) / len(rates)

        for kind, series in values["spec_vs_ar_speedup"].items():
            for batch, ratio in series:
                expected = measured[kind][3][int(batch)] / measured[kind][0][int(batch)]
                self.assertAlmostEqual(ratio, expected, places=9)

        identical = values["b_crit"]["identical"]
        diverse = values["b_crit"]["diverse"]
        # issue expectation: roughly 34 (identical) vs 22 (heterogeneous)
        self.assertAlmostEqual(identical, 34.0, delta=2.0)
        self.assertAlmostEqual(diverse, 22.0, delta=2.0)
        self.assertGreater(identical, diverse)
        # both knees must sit between the bracketing measured batches
        self.assertTrue(32 < identical < 64)
        self.assertTrue(16 < diverse < 32)

    def test_fig3_gamma_star_shift(self) -> None:
        values = self.figure("fig3")["key_values"]
        m1 = values["best"]["m1"]["gsm8k"]
        m2 = values["best"]["m2"]["gsm8k"]
        self.assertEqual(m1["gamma_star"], 3)
        self.assertEqual(m2["gamma_star"], 5)
        self.assertAlmostEqual(m1["speedup"], 1.58, places=2)
        self.assertAlmostEqual(m2["speedup"], 2.21, places=2)
        # NQ-Open never pays off for M1 (best is gamma=0) but crosses 1.0x for M2
        m1_nq = {gamma: speedup for gamma, speedup in values["curves"]["m1"]["nq_open"]}
        m2_nq = {gamma: speedup for gamma, speedup in values["curves"]["m2"]["nq_open"]}
        self.assertTrue(all(speedup < 1.0 for gamma, speedup in m1_nq.items() if gamma > 0))
        self.assertGreater(max(m2_nq.values()), 1.0)
        self.assertEqual(values["best"]["m1"]["nq_open"]["gamma_star"], 0)

    def test_fig3_svg_labels_carry_the_numbers(self) -> None:
        path = Path(self.figure("fig3")["file"])
        texts = " | ".join(texts_of(path))
        self.assertIn("B_crit", texts)
        self.assertIn("34.8", texts)
        self.assertIn("22.8", texts)
        self.assertIn("gamma*=3", texts)
        self.assertIn("gamma*=5", texts)
        self.assertIn("2.21x", texts)

    # -- graceful skip ---------------------------------------------------
    def test_optional_figures_skip_without_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="figs-skip-") as tmp:
            root = Path(tmp)
            copy_inputs(root)
            manifest = pf.build(root, root / "out", export=False)
            self.assertEqual(manifest["counts"]["rendered"], 3)
            self.assertEqual(manifest["counts"]["skipped_missing_input"], 2)
            by_key = {item["figure"]: item for item in manifest["figures"]}
            for key in ("fig4", "fig5"):
                entry = by_key[key]
                self.assertEqual(entry["status"], "skipped_missing_input")
                self.assertIsNone(entry["file"])
                self.assertTrue(entry["missing_inputs"])
                self.assertFalse((root / "out" / pf.FIGURE_FILES[key]).exists())

    def test_main_returns_zero_when_optional_inputs_are_absent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="figs-cli-") as tmp:
            root = Path(tmp) / "repo"
            out = Path(tmp) / "out"
            copy_inputs(root)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = pf.main(["--root", str(root), "--out-dir", str(out), "--no-export"])
            self.assertEqual(code, 0)
            self.assertTrue((out / pf.MANIFEST_NAME).exists())
            self.assertIn("skipped_missing_input", buffer.getvalue())


# ---------------------------------------------------------------------------
# Simulated Stage-2 / Stage-4 artefacts: full Fig 4 and Fig 5 render
# ---------------------------------------------------------------------------


class TestSimulatedOptionalInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not HAS_INPUTS:
            raise unittest.SkipTest("results/v2_paper inputs not available")
        cls.tmp = Path(tempfile.mkdtemp(prefix="figs-sim-"))
        copy_inputs(cls.tmp)
        paper = cls.tmp / "results" / "v2_paper"
        cls.calibration = {
            "generated_by": "tests",
            "predictions": [
                {"id": "gsm8k-132", "predictor": "analytic",
                 "predicted_speedup": 1.62, "measured_speedup": 1.58, "overhead_ms": 12.0},
                {"id": "gsm8k-7", "predictor": "analytic",
                 "predicted_speedup": 0.68, "measured_speedup": 0.64, "overhead_ms": 9.0},
                {"id": "nq-11", "predictor": "analytic",
                 "predicted_speedup": 0.71, "measured_speedup": 0.64, "overhead_ms": 15.0},
                {"id": "gsm8k-132", "predictor": "same_budget_lookup",
                 "predicted_speedup": 1.40, "measured_speedup": 1.58},
                {"id": "gsm8k-7", "predictor": "same_budget_lookup",
                 "predicted_speedup": 0.80, "measured_speedup": 0.64},
                {"id": "nq-11", "predictor": "same_budget_lookup",
                 "predicted_speedup": 0.90, "measured_speedup": 0.64},
            ],
        }
        cls.serving = {
            "generated_by": "tests",
            "policies": [
                {"policy": "Always-AR", "goodput_tok_s": 410.0, "e2e_p95_ms": 2100.0,
                 "ttft_p95_ms": 130.0},
                {"policy": "Best Static K", "goodput_tok_s": 520.0, "e2e_p95_ms": 2050.0,
                 "ttft_p95_ms": 140.0},
                {"policy": "Same-Budget Lookup", "goodput_tok_s": 560.0,
                 "e2e_p95_ms": 2000.0, "ttft_p95_ms": 145.0},
                {"policy": "HF Heuristic", "goodput_tok_s": 585.0, "e2e_p95_ms": 1980.0,
                 "ttft_p95_ms": 150.0},
                {"policy": "Delayed Speculation Gate (Ours)", "goodput_tok_s": 700.0,
                 "e2e_p95_ms": 1900.0, "ttft_p95_ms": 132.0, "ours": True},
                {"policy": "Oracle", "goodput_tok_s": 760.0, "e2e_p95_ms": 1850.0,
                 "ttft_p95_ms": 128.0},
            ],
        }
        (paper / "stage1_l4_calibration.json").write_text(json.dumps(cls.calibration))
        (paper / "serving_replay.json").write_text(json.dumps(cls.serving))
        cls.manifest = pf.build(cls.tmp, cls.tmp / "figs", export=False)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def entry(self, key: str) -> Dict[str, Any]:
        for item in self.manifest["figures"]:
            if item["figure"] == key:
                return item
        raise AssertionError(f"figure {key} missing")

    def test_discovery_ignores_stage1_results(self) -> None:
        found = pf.discover_optional_inputs(self.tmp)
        names = [path.name for path in found["calibration"]]
        self.assertIn("stage1_l4_calibration.json", names)
        self.assertNotIn("stage1_l4_results.json", names)
        self.assertIn("serving_replay.json", [path.name for path in found["serving"]])

    def test_fig4_renders_parity_summary(self) -> None:
        entry = self.entry("fig4")
        self.assertEqual(entry["status"], "rendered")
        raw_path = Path(entry["file"])
        path = raw_path if raw_path.is_absolute() else (self.tmp / raw_path)
        self.assertTrue(path.exists())
        ET.parse(str(path))  # well-formed
        texts = " | ".join(texts_of(path))
        self.assertIn("analytic", texts)
        self.assertIn("same_budget_lookup", texts)
        self.assertIn("MAPE", texts)
        values = entry["key_values"]
        self.assertEqual(values["n_total"], 6)
        # independent recomputation of MAPE
        for predictor, rows in self._grouped().items():
            expected = sum(abs(row["predicted_speedup"] / row["measured_speedup"] - 1.0)
                           for row in rows) / len(rows)
            self.assertAlmostEqual(values["mape"][predictor], expected, places=9)
            misfires = sum(
                1 for row in rows
                if (row["predicted_speedup"] > 1.0) != (row["measured_speedup"] > 1.0))
            self.assertAlmostEqual(values["direction_error_rate"][predictor],
                                   misfires / len(rows), places=9)
        self.assertLess(values["mape"]["analytic"], values["mape"]["same_budget_lookup"])

    def _grouped(self) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for row in self.calibration["predictions"]:
            grouped.setdefault(row["predictor"], []).append(row)
        return grouped

    def test_fig5_renders_pareto_front(self) -> None:
        entry = self.entry("fig5")
        self.assertEqual(entry["status"], "rendered")
        raw_path = Path(entry["file"])
        path = raw_path if raw_path.is_absolute() else (self.tmp / raw_path)
        self.assertTrue(path.exists())
        ET.parse(str(path))
        texts = " | ".join(texts_of(path))
        for policy in ("Always-AR", "Best Static K", "Oracle",
                       "Delayed Speculation Gate (Ours)"):
            self.assertIn(policy, texts)
        values = entry["key_values"]
        self.assertEqual(values["n"], 6)
        # Oracle has the best goodput and the lowest E2E P95 here, so it is the front
        self.assertEqual(values["frontier"], ["Oracle"])

    def test_fig4_fig5_layout_has_no_collisions(self) -> None:
        for key in ("fig4", "fig5"):
            self.assertEqual(self.entry(key)["layout"]["text_collisions"], 0)

    def test_unusable_calibration_falls_back_to_skip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="figs-bad-") as tmp:
            target = Path(tmp)
            copy_inputs(target)
            paper = target / "results" / "v2_paper"
            (paper / "stage1_l4_calibration.json").write_text(
                json.dumps({"predictions": [{"id": "x", "predicted": "high"}]}))
            manifest = pf.build(target, target / "figs", export=False)
            statuses = {item["figure"]: item["status"] for item in manifest["figures"]}
            self.assertEqual(statuses["fig4"], "skipped_no_usable_rows")
            self.assertEqual(statuses["fig5"], "skipped_missing_input")
            self.assertEqual(statuses["fig1"], "rendered")


# ---------------------------------------------------------------------------
# Export path never fails the run
# ---------------------------------------------------------------------------


@requires_inputs
class TestExportPath(unittest.TestCase):
    def test_export_reports_status_instead_of_raising(self) -> None:
        with tempfile.TemporaryDirectory(prefix="figs-export-") as tmp:
            manifest = pf.build(ROOT, Path(tmp), export=True)
            for entry in manifest["figures"]:
                if entry["status"] != "rendered":
                    continue
                self.assertIn("exports", entry)
                for suffix in (".png", ".pdf"):
                    self.assertIn(entry["exports"][suffix],
                                  {"written", "failed", "skipped_no_renderer"})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

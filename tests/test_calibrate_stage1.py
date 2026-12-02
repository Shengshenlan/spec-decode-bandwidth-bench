"""Tests for ``code/calibrate_stage1.py`` (stdlib ``unittest``; also runs under pytest).

The tests are deliberately split between two kinds of evidence:

* the *data* tests re-derive the numbers the Stage 1 archive reports
  (throughput, survival curve, engine overheads) so a silent change to a
  committed result file is caught;
* the *method* tests pin the leakage-free protocol itself: fitted parameters
  must be bit-identical when every held-out measurement is corrupted, and the
  reported metrics must match a hand-computed example.

Run with either::

    /usr/bin/python3 -m unittest discover -s tests -v
    /usr/bin/python3 -m pytest tests/test_calibrate_stage1.py -q
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import calibrate_stage1 as cs  # noqa: E402
import roofline_model as rm  # noqa: E402

PROFILE = None
RESULTS = None
CALIBRATION = None
REPORT = None


def setUpModule() -> None:  # noqa: N802 (unittest hook name)
    global PROFILE, RESULTS, CALIBRATION, REPORT
    PROFILE = cs.load_profile()
    RESULTS = cs.load_stage1_results()
    CALIBRATION = cs.fit_calibration(PROFILE, RESULTS)
    REPORT = cs.build_report()


def assert_close(case: unittest.TestCase, left: float, right: float,
                 rel: float = 1e-6, msg: str = "") -> None:
    tolerance = rel * max(abs(left), abs(right), 1e-12)
    case.assertLessEqual(
        abs(left - right), tolerance,
        msg or f"{left!r} != {right!r} (rel {rel})")


class HardwareProfileTests(unittest.TestCase):
    """``hardware_profile_l4.json`` is read without inventing constants."""

    def test_streaming_bandwidth_and_launch_cost(self) -> None:
        self.assertAlmostEqual(PROFILE.bw_eff_bytes_s / 1e9, 230.49, places=2)
        self.assertAlmostEqual(PROFILE.tau_launch_s * 1e6, 8.37, places=2)
        for model in (cs.M1, cs.M2):
            self.assertGreater(PROFILE.attn_bandwidth_bytes_s[model], 0.0)
            self.assertLessEqual(PROFILE.attn_bandwidth_bytes_s[model],
                                 PROFILE.bw_eff_bytes_s)

    def test_narrow_matrix_efficiency_covers_every_m(self) -> None:
        for model in PROFILE.shapes:
            key = model if model in PROFILE.f_eff_points else cs.DRAFT_F_EFF_SOURCE
            points = PROFILE.f_eff_points[key]
            self.assertEqual([int(m) for m, _ in points],
                             [1, 2, 4, 8, 16, 32, 64, 128], model)
            for m, value in points:
                self.assertTrue(math.isfinite(value), f"{model} M={m}")
                self.assertGreater(value, 0.0)
            # Efficiency rises then saturates and never exceeds peak.
            self.assertLessEqual(max(v for _, v in points), PROFILE.peak_flops_s)
            self.assertLess(points[0][1], points[-1][1])

    def test_unsampled_m_is_interpolated_not_invented(self) -> None:
        for model in PROFILE.shapes:
            low, mid, high = (PROFILE.f_eff(model, 2.0),
                              PROFILE.f_eff(model, 3.0),
                              PROFILE.f_eff(model, 4.0))
            self.assertLess(low, mid)
            self.assertLess(mid, high)
        head = PROFILE.lm_head_seconds[cs.M1]
        self.assertLess(head[2], PROFILE.head_seconds(cs.M1, 3.0))
        self.assertLess(PROFILE.head_seconds(cs.M1, 3.0), head[4])

    def test_linear_weight_bytes_are_derived_from_the_shape(self) -> None:
        shape = PROFILE.shapes[cs.M1]
        self.assertGreater(shape.layer_params, 0)
        self.assertAlmostEqual(shape.linear_weight_bytes, 2.0 * shape.layer_params)
        self.assertAlmostEqual(
            shape.kv_bytes_per_token,
            2 * shape.n_layers * shape.n_kv_heads * shape.head_dim * 2,
            delta=1e-6,
        )

    def test_measured_lm_head_time(self) -> None:
        for model in (cs.M1, cs.M2):
            head = PROFILE.lm_head_seconds[model]
            self.assertEqual(sorted(head), [1, 2, 4, 8, 16, 32, 64, 128])
            self.assertGreater(head[1], 0.0)
            self.assertGreater(head[128], head[1])


class Stage1RecordsTests(unittest.TestCase):
    """Parsing ``stage1_l4_results.json`` reproduces the archive numbers."""

    def test_record_counts(self) -> None:
        self.assertEqual(RESULTS.record_counts["engine_axis"], 4)
        self.assertEqual(RESULTS.record_counts["batch_knee"], 28)
        self.assertEqual(RESULTS.record_counts["gamma_sweep_m1"], 4)
        self.assertEqual(RESULTS.record_counts["gamma_sweep_m2"], 5)
        self.assertEqual(RESULTS.record_counts["hf_matched_m1"], 2)
        self.assertEqual(RESULTS.record_counts["commits_gamma3"], 328)

    def test_measured_cuda_graph_throughput(self) -> None:
        ar = cs._engine_condition(RESULTS, "vllm_cuda_graph", 0)
        spec = cs._engine_condition(RESULTS, "vllm_cuda_graph", 3)
        assert_close(self, ar.decode_goodput, 69.14, rel=1e-4)
        assert_close(self, spec.decode_goodput / ar.decode_goodput, 1.588, rel=1e-3)
        # The archive's headline end-to-end speedup is 1.465x on matched prompts.
        assert_close(self, spec.e2e_goodput / ar.e2e_goodput, 1.465, rel=1e-3)

    def test_measured_m2_three_billion_gamma_star(self) -> None:
        baseline = RESULTS.gamma_sweep_m2[0]
        speedups = {
            gamma: condition.decode_goodput / baseline.decode_goodput
            for gamma, condition in RESULTS.gamma_sweep_m2.items()
            if gamma > 0
        }
        self.assertEqual(cs._argmax(speedups), 5)
        assert_close(self, speedups[5], 2.216, rel=2e-3)

    def test_hf_records_have_no_ttft_and_are_flagged(self) -> None:
        hf = RESULTS.hf_matched_m1[0]
        self.assertFalse(hf.ttft_available)
        self.assertEqual(hf.ttft_seconds, 0.0)
        self.assertIsNone(REPORT["engine_overheads"]["hf_sdpa"]
                          ["measured_speedup_decode"])

    def test_engine_overheads_are_ordered_by_implementation(self) -> None:
        overheads = REPORT["engine_overheads"]
        self.assertEqual(
            set(overheads), {"hf_sdpa", "vllm_eager", "vllm_cuda_graph"})
        self.assertGreater(
            overheads["hf_sdpa"]["implied_tau_ar_ms"],
            overheads["vllm_eager"]["implied_tau_ar_ms"],
        )
        self.assertGreater(
            overheads["vllm_eager"]["implied_tau_ar_ms"],
            overheads["vllm_cuda_graph"]["implied_tau_ar_ms"],
        )
        # CUDA Graphs should shrink the speculative round overhead too.
        self.assertGreater(
            overheads["hf_sdpa"]["implied_tau_spec_round_ms"],
            overheads["vllm_cuda_graph"]["implied_tau_spec_round_ms"],
        )

    def test_tau_spec_is_measured_per_gamma(self) -> None:
        cuda = REPORT["engine_overheads"]["vllm_cuda_graph"]
        by_gamma = cuda["tau_spec_by_gamma_ms"]
        self.assertEqual(sorted(int(g) for g in by_gamma), [1, 2, 3, 5, 8])
        values = [by_gamma[str(g)] for g in (1, 2, 3, 5, 8)]
        for earlier, later in zip(values, values[1:]):
            self.assertLess(earlier, later)
        # At gamma=3 the implementation ordering is unambiguous.
        for better, worse in (("vllm_cuda_graph", "vllm_eager"),
                              ("vllm_eager", "hf_sdpa")):
            self.assertLess(
                REPORT["engine_overheads"][better]["tau_spec_by_gamma_ms"]["3"],
                REPORT["engine_overheads"][worse]["tau_spec_by_gamma_ms"]["3"],
            )


class SurvivalTests(unittest.TestCase):
    """``mu(gamma) = 1 + sum_j S_j`` is fitted from real commits."""

    def test_curve_matches_archive_commits(self) -> None:
        fit = CALIBRATION.survival
        self.assertEqual(fit.gamma, 3)
        self.assertEqual(fit.rounds, 328)
        for measured, expected in zip(fit.survival, (0.7988, 0.6982, 0.6037)):
            assert_close(self, measured, expected, rel=5e-4)
        assert_close(self, fit.mean_yield(3), 3.1006, rel=1e-4)
        assert_close(self, fit.measured_mean_yield, 3.1006, rel=1e-4)
        self.assertTrue(0.0 < fit.tail_ratio < 1.0)

    def test_survival_is_monotone_and_consistent_with_hazards(self) -> None:
        fit = CALIBRATION.survival
        self.assertEqual(len(fit.survival), len(fit.hazard))
        for earlier, later in zip(fit.survival, fit.survival[1:]):
            self.assertGreaterEqual(earlier, later)
        self.assertAlmostEqual(fit.hazard[0], fit.survival[0], places=12)
        for index in range(1, len(fit.hazard)):
            self.assertAlmostEqual(
                fit.hazard[index],
                fit.survival[index] / fit.survival[index - 1],
                places=12,
            )
        # mean_yield must equal 1 + sum S for both the measured and extended gamma.
        extended = fit.prefix_survival(8)
        self.assertAlmostEqual(
            fit.mean_yield(8), 1.0 + sum(extended.survival()[1:]), places=10)
        self.assertEqual(len(extended.survival()), 9)

    def test_recovers_a_known_survival_curve(self) -> None:
        # P(A >= 1) = 0.8, P(A >= 2) = 0.6, P(A >= 3) = 0.4 -> Y in {2,3,4}.
        commits = [4] * 40 + [3] * 20 + [2] * 20 + [1] * 20
        fit = cs.fit_survival(commits, gamma=3)
        assert_close(self, fit.survival[0], 0.8, rel=1e-9)
        assert_close(self, fit.survival[1], 0.6, rel=1e-9)
        assert_close(self, fit.survival[2], 0.4, rel=1e-9)
        assert_close(self, fit.measured_mean_yield, 2.8, rel=1e-9)

    def test_mean_yield_is_monotone_in_gamma(self) -> None:
        yields = [CALIBRATION.survival.mean_yield(g) for g in (1, 2, 3, 5, 8)]
        for earlier, later in zip(yields, yields[1:]):
            self.assertLess(earlier, later)


class LeakageFreeSplitTests(unittest.TestCase):
    """The fitted parameters may only see calibration conditions."""

    def test_calibration_conditions_are_the_declared_subset(self) -> None:
        conditions = cs.calibration_conditions(RESULTS)
        self.assertEqual(len(conditions), 14)
        for condition in conditions:
            self.assertEqual(condition.engine, "vllm_cuda_graph")
            self.assertIn(condition.gamma, cs.CAL_GAMMAS)
            self.assertIn(condition.batch, cs.CAL_BATCHES)
        labels = {condition.label for condition in conditions}
        self.assertIn("vllm_cuda_graph-g0", labels)
        self.assertIn("vllm_cuda_graph-g3", labels)

    def test_held_out_conditions_are_disjoint(self) -> None:
        split = cs.holdout_split(RESULTS)
        calibration = set(split["calibration"]["conditions"])
        held_out = set(split["held_out"]["conditions"])
        self.assertFalse(calibration & held_out)
        by_label = {
            condition.label: condition
            for condition in RESULTS.batch_knee
        }
        for label in held_out:
            if label.startswith("batch-"):
                self.assertIn(by_label[label].batch, cs.HELD_OUT_BATCHES)
        for gamma in cs.HELD_OUT_GAMMAS:
            self.assertIn(f"m1-g{gamma}", held_out)

    def test_lookup_baseline_gets_exactly_the_same_budget(self) -> None:
        lookup = cs.fit_lookup(RESULTS, budget=8)
        self.assertEqual(lookup.n_used, 8)
        self.assertEqual(len(cs._lookup_records(RESULTS)), 8)
        split = cs.holdout_split(RESULTS)
        self.assertEqual(split["lookup_budget"]["records"], lookup.n_used)

    def test_fit_is_invariant_to_every_held_out_measurement(self) -> None:
        def corrupt(condition):
            if condition in RESULTS.batch_knee and condition.batch in cs.HELD_OUT_BATCHES:
                return replace(condition,
                               wall_seconds=condition.wall_seconds * 1.75,
                               goodput_tokens=condition.goodput_tokens * 0.5)
            return condition

        mutated_sweeps = {
            gamma: replace(condition, wall_seconds=condition.wall_seconds * 1.75,
                           goodput_tokens=condition.goodput_tokens * 0.5)
            for gamma, condition in RESULTS.gamma_sweep_m1.items()
            if gamma in cs.HELD_OUT_GAMMAS
        }
        mutated_m2 = {
            gamma: replace(condition, wall_seconds=condition.wall_seconds * 1.75,
                           goodput_tokens=condition.goodput_tokens * 0.5)
            for gamma, condition in RESULTS.gamma_sweep_m2.items()
        }
        mutated = replace(
            RESULTS,
            batch_knee=tuple(corrupt(c) for c in RESULTS.batch_knee),
            gamma_sweep_m1=mutated_sweeps,
            gamma_sweep_m2=mutated_m2,
        )
        baseline = cs._canonical(CALIBRATION.as_dict())
        refitted = cs.fit_calibration(PROFILE, mutated)
        self.assertEqual(baseline, cs._canonical(refitted.as_dict()))

        # The corruption must be effective, otherwise the invariance test is vacuous.
        baseline_condition = cs._engine_condition(RESULTS, "vllm_cuda_graph", 0)
        clean_rows = cs._gamma_holdout_rows(
            CALIBRATION, RESULTS, cs.M1, RESULTS.gamma_sweep_m1, baseline_condition,
            section="gamma_sweep_m1")
        dirty_rows = cs._gamma_holdout_rows(
            CALIBRATION, mutated, cs.M1, mutated_sweeps, baseline_condition,
            section="gamma_sweep_m1")
        clean = [row["measured_speedup_e2e"]
                 for row in clean_rows if row["gamma"] == 5][0]
        dirty = [row["measured_speedup_e2e"]
                 for row in dirty_rows if row["gamma"] == 5][0]
        self.assertNotAlmostEqual(clean, dirty)


class MetricTests(unittest.TestCase):
    """Metrics are the repository's own, applied to a hand-checkable example."""

    def _rows(self):
        return [
            {"predicted_speedup_e2e": 1.10, "measured_speedup_e2e": 1.10,
             "spec_latency_ms": 20.0, "ar_latency_ms": 20.0},
            {"predicted_speedup_e2e": 1.20, "measured_speedup_e2e": 1.00,
             "spec_latency_ms": 30.0, "ar_latency_ms": 20.0},
        ]

    def test_perfect_predictions(self) -> None:
        rows = [{"predicted_speedup_e2e": value, "measured_speedup_e2e": value,
                 "spec_latency_ms": 10.0, "ar_latency_ms": 10.0}
                for value in (1.1, 1.5, 0.9)]
        metrics = cs.evaluate_rows(rows, "predicted_speedup_e2e", "measured_speedup_e2e")
        self.assertEqual(metrics["mape"], 0.0)
        self.assertEqual(metrics["r2"], 1.0)
        self.assertEqual(metrics["direction_error_rate"], 0.0)
        self.assertEqual(metrics["misfire"]["misfires"], 0)

    def test_known_errors_and_misfire(self) -> None:
        metrics = cs.evaluate_rows(
            self._rows(), "predicted_speedup_e2e", "measured_speedup_e2e")
        # MAPE: |1.10/1.10-1| + |1.20/1.00-1| over 2 = 10%.
        assert_close(self, metrics["mape"], 0.10, rel=1e-12)
        assert_close(self, metrics["mae_speedup"], 0.10, rel=1e-12)
        # Both predictions and measurements are >= 1.0, so no direction error.
        self.assertEqual(metrics["direction_error_rate"], 0.0)

        losing = [{"predicted_speedup_e2e": 1.05, "measured_speedup_e2e": 0.80,
                   "spec_latency_ms": 30.0, "ar_latency_ms": 20.0}]
        misfire = cs.evaluate_rows(
            losing, "predicted_speedup_e2e", "measured_speedup_e2e")
        self.assertEqual(misfire["direction_error_rate"], 1.0)
        self.assertEqual(misfire["misfire"]["misfires"], 1)
        assert_close(self, misfire["misfire"]["mean_extra_ms_per_request"], 10.0)
        assert_close(self, misfire["misfire"]["worst_extra_ms"], 10.0)

    def test_log_linear_crossing(self) -> None:
        crossing = cs._log_linear_crossing([(1, 1.5), (2, 1.2), (4, 0.9), (8, 0.5)])
        self.assertIsNotNone(crossing)
        self.assertTrue(2.0 < crossing < 4.0)
        # Monotone-positive data has no crossing.
        self.assertIsNone(cs._log_linear_crossing([(1, 1.5), (2, 1.2)]))
        self.assertEqual(cs._log_linear_crossing([(2, 1.0)]), 2.0)


class HeldOutAccuracyTests(unittest.TestCase):
    """Leakage-free accuracy of the analytic model vs the lookup baseline."""

    def test_gamma_axis_beats_lookup(self) -> None:
        metrics = REPORT["holdout"]["gamma_m1"]["metrics_e2e"]
        lookup = metrics["lookup_same_budget"]
        self.assertEqual(metrics["n"], 4)
        self.assertLessEqual(metrics["mape"], cs.GATE_MAX_MAPE_GAMMA)
        self.assertLess(metrics["mape"], lookup["mape"])
        self.assertEqual(metrics["direction_error_rate"], 0.0)

    def test_batch_axis_beats_lookup(self) -> None:
        metrics = REPORT["holdout"]["batch_m1"]["metrics_e2e"]
        lookup = metrics["lookup_same_budget"]
        self.assertEqual(metrics["n"], 8)
        self.assertLessEqual(metrics["mape"], cs.GATE_MAX_MAPE_E2E)
        self.assertLess(metrics["mape"], lookup["mape"])
        self.assertLessEqual(metrics["r2"], 1.0)
        self.assertGreater(metrics["r2"], 0.9)
        self.assertEqual(metrics["direction_error_rate"], 0.0)
        # A table lookup cannot see the 1.0x crossing at all.
        self.assertGreater(lookup["direction_error_rate"], 0.0)

    def test_cross_model_zero_shot_transfer(self) -> None:
        section = REPORT["holdout"]["m2_zero_shot"]
        metrics = section["metrics_e2e"]
        self.assertEqual(metrics["n"], 4)
        self.assertLessEqual(metrics["mape"], cs.GATE_MAX_MAPE_GAMMA)
        self.assertLess(metrics["mape"], metrics["lookup_same_budget"]["mape"])
        self.assertTrue(section["transfer_mode"].startswith("zero-shot"))
        self.assertEqual(section["gamma_star_measured"], 5)
        self.assertEqual(section["gamma_star_predicted"], 5)
        self.assertTrue(section["gamma_star_shift_matches"])

    def test_b_crit_prediction_within_a_quarter_octave(self) -> None:
        compared = REPORT["holdout"]["batch_m1"]["b_crit_compared"]
        self.assertAlmostEqual(compared["measured"]["identical"], 35.0, delta=1.0)
        self.assertAlmostEqual(compared["measured"]["diverse"], 23.0, delta=1.0)
        for kind in cs.BATCH_KINDS:
            error = compared["relative_errors"][kind]
            self.assertIsNotNone(error)
            self.assertLessEqual(abs(error), cs.GATE_MAX_B_CRIT_REL_ERROR)

    def test_both_models_choose_their_measured_gamma_star(self) -> None:
        for name, expected in (("gamma_m1", 3), ("m2_zero_shot", 5)):
            star = REPORT["holdout"][name]["gamma_star"]
            self.assertEqual(star["gamma_star_measured"], expected)
            self.assertEqual(star["gamma_star_predicted"], expected)
            self.assertLessEqual(
                star["predicted_regret_at_measured_star"], 0.02)

    def test_wrong_spec_choice_costs_milliseconds(self) -> None:
        misfire = REPORT["lookup_baseline"]["misfire"]
        self.assertEqual(misfire["analytic"]["misfires"], 0)
        self.assertGreater(misfire["lookup"]["misfires"], 0)
        self.assertGreater(
            misfire["lookup"]["mean_extra_ms_per_request"],
            misfire["analytic"]["mean_extra_ms_per_request"],
        )
        self.assertGreater(misfire["lookup"]["worst_extra_ms"], 0.0)

    def test_tail_sensitivity_explains_gamma_error(self) -> None:
        sensitivity = REPORT["holdout"]["gamma_m1"]["tail_sensitivity"]
        self.assertEqual(sensitivity["calibrated_tail_ratio"],
                         CALIBRATION.survival.tail_ratio)
        at_calibrated = min(
            sensitivity["sweep"],
            key=lambda entry: abs(
                entry["tail_ratio"] - sensitivity["calibrated_tail_ratio"]),
        )
        assert_close(self, at_calibrated["gamma_m1_mape"],
                     REPORT["holdout"]["gamma_m1"]["metrics_e2e"]["mape"], rel=2e-3)
        # A flatter tail is a better description of the measured gamma sweep.
        self.assertLess(sensitivity["best_mape_posthoc"],
                        at_calibrated["gamma_m1_mape"])

    def test_short_output_probe_is_flagged_as_unvalidated(self) -> None:
        probe = REPORT["holdout"]["m2_zero_shot"]["nq_short_output"]
        self.assertFalse(probe[cs.M1]["validated_against_measurement"])
        self.assertFalse(probe[cs.M2]["validated_against_measurement"])
        self.assertFalse(probe["comparison"]["nq_crossing_from_below_confirmed"])
        for model in (cs.M1, cs.M2):
            self.assertIsNotNone(probe[model]["l_crit"])
            self.assertGreater(probe[model]["speedup_at_L5"], 1.0)


class GateAndReproducibilityTests(unittest.TestCase):
    """The Go/No-Go gate and the committed report are reproducible."""

    def test_schema_and_sources(self) -> None:
        self.assertEqual(REPORT["schema"], cs.SCHEMA)
        self.assertEqual(
            REPORT["sources"]["stage1_results"]["sha256"],
            RESULTS.source_sha256,
        )
        self.assertEqual(
            REPORT["sources"]["hardware_profile"]["sha256"],
            cs._sha256(cs.PROFILE_PATH),
        )

    def test_every_gate_passes_and_flags_unverified_claims(self) -> None:
        gates = REPORT["gates"]
        self.assertTrue(gates["all_passed"])
        self.assertEqual(gates["decision"], "GO")
        names = {check["check"] for check in gates["checks"]}
        self.assertEqual(names, {
            "gamma_holdout_mape_e2e",
            "batch_holdout_mape_e2e",
            "direction_error_rate",
            "b_crit_relative_error",
            "gamma_star_argmax",
            "gamma_star_regret",
            "beats_same_budget_lookup",
        })
        for check in gates["checks"]:
            self.assertTrue(check["passed"], check["check"])
        self.assertTrue(gates["unverified_claims"])
        self.assertIn("NQ-Open", gates["unverified_claims"][0])

    def test_report_has_no_non_finite_numbers(self) -> None:
        def walk(value, path="$"):
            if isinstance(value, float):
                self.assertTrue(math.isfinite(value), path)
            elif isinstance(value, dict):
                for key, item in value.items():
                    walk(item, f"{path}.{key}")
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    walk(item, f"{path}[{index}]")

        walk(REPORT)

    def test_build_is_deterministic(self) -> None:
        again = cs.build_report()
        self.assertEqual(cs._canonical(REPORT), cs._canonical(again))

    def test_committed_output_matches_a_fresh_build(self) -> None:
        path = cs.OUTPUT_PATH
        if not path.exists():
            self.skipTest("results/v2_paper/stage1_l4_calibration.json not written yet")
        committed = json.loads(path.read_text())
        self.assertEqual(cs._canonical(committed), cs._canonical(REPORT))

    def test_cli_writes_the_structured_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            exit_code = cs.main([
                "--profile", str(cs.PROFILE_PATH),
                "--results", str(cs.RESULTS_PATH),
                "--out", str(target),
            ])
            self.assertEqual(exit_code, 0)
            payload = json.loads(target.read_text())
            self.assertEqual(payload["schema"], cs.SCHEMA)
            self.assertEqual(cs._canonical(payload), cs._canonical(REPORT))


if __name__ == "__main__":
    unittest.main()

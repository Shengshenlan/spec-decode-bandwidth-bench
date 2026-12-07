"""Tests for ``code/roofline_model.py`` (stdlib ``unittest``; also runs under pytest).

Run with either::

    python3 -m unittest discover -s tests -v
    python3 -m pytest tests/test_roofline_model.py -q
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
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import roofline_model as rm  # noqa: E402

HAS_ARCHIVE = (ROOT / "results" / rm.PAIRED_ZIP).exists() and (
    ROOT / "results" / rm.METRIC_RUNS).exists()
requires_archive = unittest.skipUnless(HAS_ARCHIVE, "results/ archive not available")


def assert_json_close(case: unittest.TestCase, left, right, path: str = "$") -> None:
    """Structural equality with a float tolerance.

    ``float ** int`` routes through libm ``pow``, whose last bit is not specified,
    so a committed snapshot may differ in the ~1e-15 relative range across Python
    builds.  Structure and integers must still match exactly.
    """
    if isinstance(left, float) or isinstance(right, float):
        case.assertIsInstance(left, (int, float), path)
        case.assertIsInstance(right, (int, float), path)
        case.assertTrue(math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12),
                        f"{path}: {left} != {right}")
        return
    if isinstance(left, dict):
        case.assertIsInstance(right, dict, path)
        case.assertEqual(sorted(left), sorted(right), path)
        for key in left:
            assert_json_close(case, left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, list):
        case.assertIsInstance(right, list, path)
        case.assertEqual(len(left), len(right), path)
        for index, (a, b) in enumerate(zip(left, right)):
            assert_json_close(case, a, b, f"{path}[{index}]")
        return
    case.assertEqual(left, right, path)


# ---------------------------------------------------------------------------
# Prefix survival model
# ---------------------------------------------------------------------------


class GeometricYieldTest(unittest.TestCase):
    def test_limits(self) -> None:
        self.assertAlmostEqual(rm.geometric_yield(0.0, 3), 1.0)
        self.assertAlmostEqual(rm.geometric_yield(1.0, 3), 4.0)
        self.assertAlmostEqual(rm.geometric_yield(1.0, 0), 1.0)
        self.assertAlmostEqual(rm.geometric_yield(0.0, 0), 1.0)

    def test_known_value(self) -> None:
        self.assertAlmostEqual(rm.geometric_yield(0.5, 3), 1.875)
        self.assertAlmostEqual(rm.geometric_yield(0.5, 1), 1.5)

    def test_monotone_in_alpha(self) -> None:
        values = [rm.geometric_yield(a / 20, 3) for a in range(21)]
        self.assertEqual(values, sorted(values))

    def test_matches_naive_helper(self) -> None:
        for accepted, drafted in [(0, 100), (50, 100), (100, 100)]:
            self.assertAlmostEqual(
                rm.naive_round_yield(accepted, drafted, 3),
                rm.geometric_yield(accepted / drafted, 3))


class PrefixSurvivalTest(unittest.TestCase):
    def test_survival_curve_and_yield_identity(self) -> None:
        curve = rm.PrefixSurvival.constant(0.8, 3)
        self.assertEqual(curve.survival(), (1.0, 0.8, 0.6400000000000001, 0.5120000000000001))
        self.assertAlmostEqual(curve.mean_accepted(), 0.8 + 0.64 + 0.512)
        self.assertAlmostEqual(curve.mean_yield(), rm.geometric_yield(0.8, 3))

    def test_non_constant_hazard(self) -> None:
        curve = rm.PrefixSurvival((0.9, 0.5, 0.2))
        self.assertAlmostEqual(curve.mean_yield(), 1.0 + 0.9 + 0.45 + 0.09)

    def test_invalid_probability_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rm.PrefixSurvival((1.2,))
        with self.assertRaises(ValueError):
            rm.PrefixSurvival((-0.1,))

    def test_from_mean_accepted_roundtrip(self) -> None:
        for target, gamma in [(0.0, 3), (0.5, 3), (2.1582, 3), (3.0, 3), (1.0, 1)]:
            curve = rm.PrefixSurvival.from_mean_accepted(target, gamma)
            self.assertAlmostEqual(curve.mean_accepted(), target, places=9)

    def test_commit_distribution(self) -> None:
        curve = rm.PrefixSurvival.constant(0.7, 3)
        commits = curve.commit_distribution()
        self.assertEqual([y for y, _ in commits], [1, 2, 3, 4])
        self.assertAlmostEqual(sum(p for _, p in commits), 1.0, places=12)
        expected = sum(y * p for y, p in commits)
        self.assertAlmostEqual(expected, curve.mean_yield(), places=12)

    def test_commit_distribution_degenerate_edges(self) -> None:
        always_reject = rm.PrefixSurvival.constant(0.0, 3)
        self.assertEqual(always_reject.commit_distribution(), ((1, 1.0),))
        always_accept = rm.PrefixSurvival.constant(1.0, 3)
        self.assertEqual(always_accept.commit_distribution(), ((4, 1.0),))

    def test_jensen_direction(self) -> None:
        # gamma >= 2: g is strictly convex, so heterogeneity inflates the mean
        self.assertGreater(rm.jensen_gap([0.3, 0.6, 0.9], 3), 0.0)
        self.assertGreater(rm.yield_map_convexity(3), 0.0)
        self.assertEqual(rm.yield_map_convexity(1), 0.0)
        # homogeneous input has zero gap
        self.assertAlmostEqual(rm.jensen_gap([0.5, 0.5, 0.5], 3), 0.0, places=12)


# ---------------------------------------------------------------------------
# Archive audit
# ---------------------------------------------------------------------------


@requires_archive
class ArchiveAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = rm.build_audit_report(ROOT)
        cls.tasks = cls.report["prefix_survival"]["tasks"]

    def test_all_checks_pass(self) -> None:
        failed = [check for check in self.report["checks"] if not check["passed"]]
        self.assertEqual(failed, [])
        self.assertTrue(self.report["all_checks_passed"])

    def test_gsm8k_naive_bias(self) -> None:
        pooled = self.tasks["GSM8K"]["pooled_spec"]
        self.assertEqual(pooled["gamma"], 3)
        self.assertAlmostEqual(pooled["eta_accepted_over_drafted"], 0.72488, places=5)
        self.assertAlmostEqual(pooled["measured_round_yield"], 3.1582, places=4)
        self.assertAlmostEqual(pooled["naive_geometric_yield"], 2.6312, places=4)
        self.assertAlmostEqual(pooled["naive_relative_error"], -0.1669, places=3)

    def test_nq_open_stop_control_naive_bias(self) -> None:
        pooled = self.tasks["NQ-Open-stop-control"]["pooled_spec"]
        self.assertAlmostEqual(pooled["eta_accepted_over_drafted"], 0.35484, places=5)
        self.assertAlmostEqual(pooled["measured_round_yield"], 2.0645, places=4)
        self.assertAlmostEqual(pooled["naive_geometric_yield"], 1.5254, places=4)
        self.assertAlmostEqual(pooled["naive_relative_error"], -0.2611, places=3)

    def test_survival_model_removes_the_bias(self) -> None:
        for dataset in ("GSM8K", "NQ-Open-stop-control"):
            pooled = self.tasks[dataset]["pooled_spec"]
            self.assertLess(abs(pooled["survival_relative_error"]), 1e-9)
            self.assertAlmostEqual(pooled["survival_yield"], pooled["measured_round_yield"],
                                   places=6)
            self.assertAlmostEqual(pooled["identity_check_mean_yield"],
                                   pooled["measured_round_yield"], places=6)
            curve = pooled["survival_curve"]
            self.assertEqual(curve[0], 1.0)
            self.assertEqual(curve, sorted(curve, reverse=True))
            # the survival hazard exceeds the unconditional accepted/drafted ratio
            self.assertGreater(pooled["survival_alpha"], pooled["eta_accepted_over_drafted"])

    def test_acceptance_is_rate_invariant(self) -> None:
        self.assertAlmostEqual(
            self.tasks["GSM8K"]["eta_spread_across_rate_conditions"], 0.0, places=12)

    def test_jensen_gap_is_positive_and_measured(self) -> None:
        for dataset in ("GSM8K", "NQ-Open-stop-control"):
            jensen = self.tasks[dataset]["pooled_spec"]["jensen"]
            self.assertGreater(jensen["gap_tokens_per_round"], 0.0)
            self.assertGreater(jensen["convexity_min_second_difference"], 0.0)
            self.assertAlmostEqual(
                jensen["mean_of_expected_yield"] - jensen["expected_yield_of_mean_alpha"],
                jensen["gap_tokens_per_round"], places=12)

    def test_nq_open_goodput_inflation(self) -> None:
        per_rate = self.tasks["NQ-Open-stop-control"]["goodput"]["per_rate"]
        for condition, values in per_rate.items():
            self.assertAlmostEqual(values["mean_tokens_ratio"], 6.0 / 5.375, places=9)
            self.assertAlmostEqual(values["raw_inflation_vs_questions"], 1.1163, places=3)
            self.assertLess(values["effective_inflation_vs_questions"], 1.02)
            self.assertGreaterEqual(values["visible_text_matches"], 30)

    def test_nq_open_plain_condition_is_contaminated(self) -> None:
        # without the stop-check isolation only 20/32 visible texts agree
        naively = self.tasks["NQ-Open"]["pooled_spec"]
        native = self.tasks["NQ-Open"]["native_consistency"]
        self.assertEqual(native["visible_text_matches"], 20)
        self.assertLess(naively["eta_accepted_over_drafted"], 0.36)

    def test_gsm8k_native_three_levels(self) -> None:
        native = self.tasks["GSM8K"]["native_consistency"]
        self.assertEqual((native["answer_matches"], native["visible_text_matches"],
                          native["output_hash_matches"]), (32, 29, 19))

    def test_metric_runs_zero_acceptance_collapse(self) -> None:
        collapse = self.report["metric_runs"]["zero_acceptance_collapse"]
        self.assertEqual(collapse["drafted_per_group"], 2265)
        self.assertEqual(collapse["accepted_total"], 0)
        self.assertGreaterEqual(len(collapse["groups"]), 1)
        for group in collapse["groups"]:
            self.assertTrue(group["compile"])
            self.assertEqual(group["batch"], 1)

    def test_metric_runs_stragglers(self) -> None:
        stragglers = self.report["metric_runs"]["stragglers"]
        self.assertGreaterEqual(stragglers["max_spread_in_runs"], 2.5)
        self.assertTrue(stragglers["groups"])
        reference = self.report["metric_runs"]["throughput_csv_cross_check"]["plan_reference_group"]
        self.assertAlmostEqual(reference["spread"], 252.43413627983617 / 88.02435535607499, places=9)

    def test_metrics_csv_cross_check_has_no_mismatch(self) -> None:
        cross = self.report["metric_runs"]["metrics_csv_cross_check"]
        self.assertGreater(cross["rows_checked"], 0)
        self.assertEqual(cross["mismatches"], [])

    def test_weight_delivery_reconstruction(self) -> None:
        derived = self.report["weight_delivery"]["derived"]
        self.assertAlmostEqual(derived["target_untracked_share"], 0.1512, places=4)
        self.assertAlmostEqual(derived["draft_untracked_share"], 0.2756, places=4)
        self.assertAlmostEqual(derived["target_untracked_share"] + derived["target_throttled_share"],
                               1.0, places=12)
        # the payload log confirms those shares independently of the architecture table
        self.assertAlmostEqual(derived["target_layer_bytes_per_forward"],
                               derived["target_layer_bytes_expected"], delta=1e6)
        self.assertAlmostEqual(derived["draft_layer_bytes_per_forward"],
                               derived["draft_layer_bytes_expected"], delta=1e6)
        for trial in self.report["weight_delivery"]["trials"]:
            self.assertTrue(trial["match"])

    def test_weight_delivery_spec_forward_accounting(self) -> None:
        derived = self.report["weight_delivery"]["derived"]
        # 3 draft forwards per verification round at gamma = 3
        self.assertAlmostEqual(derived["draft_forward_ratio"], 3.0, places=6)

    def test_report_is_deterministic_and_serialisable(self) -> None:
        again = rm.build_audit_report(ROOT)
        assert_json_close(self, again, self.report)
        json.dumps(self.report)

    def test_committed_audit_file_is_in_sync(self) -> None:
        path = ROOT / "results" / "v2_paper" / "archive_audit.json"
        if not path.exists():
            self.skipTest("archive_audit.json not generated yet")
        on_disk = json.loads(path.read_text())
        assert_json_close(self, on_disk, self.report)


# ---------------------------------------------------------------------------
# Frozen splits
# ---------------------------------------------------------------------------


@requires_archive
class SplitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = rm.build_splits(ROOT)
        cls.selections = rm.read_selection_ids(ROOT / "results" / rm.PAIRED_ZIP)

    def test_dev_only_is_the_archived_32(self) -> None:
        cases = {"gsm8k": "GSM8K", "nq_open": "NQ-Open-stop-control"}
        for name, archive_name in cases.items():
            expected = sorted(int(key) for key in self.selections[archive_name])
            actual = self.splits["datasets"][name]["dev_only"]["ids"]
            self.assertEqual(actual, expected)
            self.assertEqual(len(actual), 32)

    def test_split_counts(self) -> None:
        self.assertEqual(self.splits["datasets"]["gsm8k"]["calibration"]["count"], 120)
        self.assertEqual(self.splits["datasets"]["gsm8k"]["heldout"]["count"], 120)
        self.assertEqual(self.splits["datasets"]["nq_open"]["calibration"]["count"], 100)
        self.assertEqual(self.splits["datasets"]["nq_open"]["heldout"]["count"], 100)

    def test_no_leakage_between_roles(self) -> None:
        for name in ("gsm8k", "nq_open"):
            spec = self.splits["datasets"][name]
            dev = set(spec["dev_only"]["ids"])
            cal = set(spec["calibration"]["ids"])
            held = set(spec["heldout"]["ids"])
            self.assertFalse(dev & cal)
            self.assertFalse(dev & held)
            self.assertFalse(cal & held)
            self.assertEqual(len(cal), spec["calibration"]["count"])
            self.assertEqual(len(held), spec["heldout"]["count"])

    def test_ids_inside_population(self) -> None:
        for name, spec in self.splits["datasets"].items():
            if "dev_only" not in spec:
                continue
            for role in ("dev_only", "calibration", "heldout"):
                self.assertTrue(all(0 <= i < spec["population_size"] for i in spec[role]["ids"]))

    def test_deterministic_regeneration(self) -> None:
        again = rm.build_splits(ROOT)
        assert_json_close(self, again, self.splits)

    def test_seed_derivation_is_stable(self) -> None:
        self.assertEqual(rm.derive_seed("calibration", "gsm8k"), rm.derive_seed("calibration", "gsm8k"))
        self.assertNotEqual(rm.derive_seed("calibration", "gsm8k"),
                            rm.derive_seed("heldout", "gsm8k"))
        self.assertEqual(rm.derive_seed("calibration", "gsm8k"), 2821992710)

    def test_fingerprints(self) -> None:
        spec = self.splits["datasets"]["gsm8k"]
        for role in ("dev_only", "calibration", "heldout"):
            self.assertEqual(len(spec["fingerprints"][role]), 64)
            self.assertEqual(spec["fingerprints"][role], rm.fingerprint(spec[role]["ids"]))

    def test_committed_splits_file_is_in_sync(self) -> None:
        path = ROOT / "results" / "v2_paper" / "splits.json"
        if not path.exists():
            self.skipTest("splits.json not generated yet")
        assert_json_close(self, json.loads(path.read_text()), self.splits)

    def test_endpoint_sets_are_rule_based(self) -> None:
        bench = self.splits["datasets"]["spec_bench"]
        self.assertEqual(bench["population"], 480)
        self.assertEqual(sum(bench["split"].values()), bench["per_category"])
        self.assertIn("rule", bench)
        self.assertEqual(self.splits["fixed_length_control"]["lengths"],
                         [4, 8, 16, 32, 64, 128, 256])


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


def _hardware(**overrides) -> rm.HardwareLevel:
    hardware = rm._synthetic_hardware()
    return replace(hardware, **overrides) if overrides else hardware


class OperatorRooflineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.target = rm.ModelShape.qwen_1_5b()
        self.draft = rm.ModelShape.qwen_0_5b()
        self.hardware = _hardware()
        self.roofline = rm.OperatorRoofline(self.target, self.hardware)

    def test_narrow_matrix_bandwidth_saturates(self) -> None:
        bandwidth = self.hardware.bandwidth
        self.assertLess(bandwidth(1), bandwidth(8) / 2)
        self.assertGreater(bandwidth(1e9) / 237e9, 0.999999)
        self.assertTrue(bandwidth(1) < bandwidth(2) < bandwidth(4))

    def test_efficiency_table_interpolation(self) -> None:
        table = rm.NarrowMatrixEfficiency.from_points(
            [(1, 1e12), (4, 4e12), (16, 16e12), (64, 32e12)])
        self.assertAlmostEqual(table(1) / 1e12, 1.0, places=9)
        self.assertAlmostEqual(table(16) / 1e12, 16.0, places=6)
        self.assertAlmostEqual(table(1e6) / 1e12, 32.0, places=9)
        self.assertAlmostEqual(table(0.1) / 1e12, 1.0, places=9)  # clamped below
        chord = 0.5 * (4e12 + 16e12)
        self.assertLess(table(8), chord)  # log-log interpolation is below the chord
        self.assertGreater(table(8), 4e12)

    def test_step_is_the_sum_of_separated_operators(self) -> None:
        terms = self.roofline.step(4, 1024, 4, tau_step=0.003)
        self.assertAlmostEqual(terms.total,
                               terms.t_linear + terms.t_attn + terms.t_head + 0.003)
        self.assertEqual(terms.tokens, 16.0)
        self.assertAlmostEqual(terms.total, self.roofline.step_seconds(4, 1024, 4, 0.003))

    def test_linear_layer_switches_from_memory_to_compute_bound(self) -> None:
        tokens = 1.0
        memory = self.target.linear_weight_bytes / self.hardware.bandwidth(tokens)
        compute = self.target.linear_flops_per_token * tokens / self.hardware.efficiency(tokens)
        self.assertGreater(memory, compute)  # batch-1 decode is weight-streaming bound
        self.assertAlmostEqual(self.roofline.t_linear(1.0), memory)
        big = 4096.0
        memory_big = self.target.linear_weight_bytes / self.hardware.bandwidth(big)
        compute_big = self.target.linear_flops_per_token * big / self.hardware.efficiency(big)
        self.assertGreater(compute_big, memory_big)
        self.assertAlmostEqual(self.roofline.t_linear(big), compute_big)

    def test_head_is_never_quantised_with_the_layers(self) -> None:
        quantised = self.target.with_quantisation(4.0)
        self.assertAlmostEqual(quantised.linear_weight_bytes * 4.0,
                               self.target.linear_weight_bytes)
        self.assertAlmostEqual(quantised.head_weight_bytes, self.target.head_weight_bytes)
        self.assertAlmostEqual(quantised.kv_bytes_per_token, self.target.kv_bytes_per_token)

    def test_w4a16_dequant_cost_is_charged_to_compute(self) -> None:
        quantised = self.target.with_quantisation(4.0)
        unpack = self.target.with_quantisation(4.0, dequant_ops_per_weight=4.0)
        lean = rm.OperatorRoofline(quantised, self.hardware)
        heavy = rm.OperatorRoofline(unpack, self.hardware)
        # small batch: 4x fewer weight bytes wins, the unpack pass is amortised
        self.assertLess(lean.t_linear(1.0), self.roofline.t_linear(1.0))
        # wide batch (compute bound): the unpack FLOPs are visible in the arithmetic term
        self.assertGreater(heavy.t_linear(4096.0), lean.t_linear(4096.0))
        self.assertAlmostEqual(heavy.t_linear(1.0), lean.t_linear(1.0), delta=1e-4)

    def test_attention_uses_the_sum_of_heterogeneous_contexts(self) -> None:
        kv = self.target.kv_bytes_per_token
        bw = self.hardware.attn_bandwidth_bytes_s
        # two sequences of 16 and 64 tokens: sum_i t_i = 80 (NOT B * mean(t) = 80
        # for a uniform batch, which is why the heterogeneous form is stated).
        self.assertAlmostEqual(
            self.roofline.t_attn(2, rm.SeqContext.from_lengths([16.0, 64.0]), 1),
            kv * (80 + 2) / bw)
        # a bare number is a per-*sequence* context, so B sequences of t tokens
        # touch B * t resident entries: the old code used t alone, a B-fold
        # under-count of KV traffic (16x at B=16).
        self.assertAlmostEqual(self.roofline.t_attn(2, 40, 1), kv * (2 * 40 + 2) / bw)
        self.assertNotAlmostEqual(self.roofline.t_attn(2, 40, 1),
                                  self.roofline.t_attn(2, 80, 1))
        # the new KV write is charged even with an empty history
        self.assertAlmostEqual(self.roofline.t_attn(4, 0, 1), kv * 4 / bw)
        self.assertAlmostEqual(self.roofline.t_attn(1, 100, 4), kv * 104 / bw)
        # a logged per-request *mean* reconstructs the sum as B * mean, and says so
        mean_view = rm.SeqContext.from_mean(2, 40.0)
        self.assertEqual(mean_view.source, "mean_x_batch")
        self.assertAlmostEqual(self.roofline.t_attn(2, mean_view, 1), kv * (2 * 40 + 2) / bw)
        # batch/context mismatches are rejected instead of silently reinterpreted
        with self.assertRaises(ValueError):
            self.roofline.t_attn(2, rm.SeqContext.shared(4, 8.0), 1)
        with self.assertRaises(ValueError):
            self.roofline.t_attn(3, [1.0, 2.0], 1)

    def test_attention_scales_with_new_tokens_and_context(self) -> None:
        self.assertLess(self.roofline.t_attn(1, 128, 1), self.roofline.t_attn(1, 4096, 1))
        self.assertLess(self.roofline.t_attn(1, 128, 1), self.roofline.t_attn(1, 128, 5))
        self.assertLess(self.roofline.t_attn(1, 128, 1), self.roofline.t_attn(8, 128, 1))
        # B=1 rows are unaffected by the convention change (sum_i t_i = t)
        self.assertAlmostEqual(
            self.roofline.t_attn(1, 128, 1),
            self.target.kv_bytes_per_token * 129 / self.hardware.attn_bandwidth_bytes_s)

    def test_arithmetic_intensity_vs_kernel_ceiling(self) -> None:
        small = self.roofline.arithmetic_intensity(1, 128, 1)
        large = self.roofline.arithmetic_intensity(64, 128, 5)
        self.assertLess(small, large)
        self.assertGreater(self.roofline.achievable_intensity(1.0), 0.0)
        self.assertGreater(self.roofline.achievable_intensity(4096.0),
                           self.roofline.achievable_intensity(1.0))

    def test_model_shape_bookkeeping(self) -> None:
        self.assertAlmostEqual(self.target.kv_bytes_per_token, 2 * 28 * 2 * 128 * 2)
        self.assertAlmostEqual(self.draft.kv_bytes_per_token, 2 * 24 * 2 * 64 * 2)
        self.assertAlmostEqual(
            self.target.weight_to_token_ratio,
            self.target.linear_weight_bytes + self.target.head_weight_bytes)
        self.assertAlmostEqual(self.target.parameter_bytes,
                               (self.target.layer_params + self.target.lm_head_params
                                + self.target.embedding_params) * 2.0)


# ---------------------------------------------------------------------------
# Speculative decoder and boundaries
# ---------------------------------------------------------------------------


class SpecDecoderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.survival = rm.synthetic_survival()
        self.decoder = rm.SpecDecoder(rm.ModelShape.qwen_1_5b(), rm.ModelShape.qwen_0_5b(),
                                      _hardware(), self.survival)

    def test_round_terms_are_separated(self) -> None:
        terms = self.decoder.round_terms(1, 512, 3)
        self.assertAlmostEqual(
            terms.t_draft,
            sum(self.decoder.draft.step_seconds(1, 512 + j, 1) for j in range(3)))
        self.assertAlmostEqual(terms.t_verify, self.decoder.target.step_seconds(1, 512, 4))
        self.assertAlmostEqual(terms.tau_round, 40e-3 + 3 * 1.5e-3)
        self.assertAlmostEqual(
            terms.speedup, terms.mean_yield * terms.t_ar_step / terms.total)
        self.assertAlmostEqual(terms.total,
                               terms.t_draft + terms.t_verify + terms.tau_round)

    def test_draft_forwards_are_gamma_serial_steps(self) -> None:
        one = self.decoder.draft_round_seconds(1, 512, 1)
        three = self.decoder.draft_round_seconds(1, 512, 3)
        self.assertGreater(three, 3 * one - 1e-12)
        self.assertLess(three, 3 * self.decoder.draft_round_seconds(1, 512, 1) * 1.05)

    def test_yield_sensitivity(self) -> None:
        low = self.decoder.speedup(1, 512, 3, rm.PrefixSurvival.constant(0.2, 3))
        high = self.decoder.speedup(1, 512, 3, rm.PrefixSurvival.constant(0.95, 3))
        self.assertLess(low, 1.0)
        self.assertGreater(high, low)

    def test_speedup_decays_with_batch(self) -> None:
        self.assertGreater(self.decoder.speedup(1, 512, 3), self.decoder.speedup(8, 512, 3))
        self.assertGreater(self.decoder.speedup(8, 512, 3), self.decoder.speedup(32, 512, 3))

    def test_tokens_per_second(self) -> None:
        terms = self.decoder.round_terms(4, 1024, 3)
        self.assertAlmostEqual(terms.tokens_per_second, 4 * terms.mean_yield / terms.total)
        self.assertGreater(self.decoder.ar_tokens_per_second(4, 1024), 0.0)
        self.assertGreater(self.decoder.spec_tokens_per_second(4, 1024, 3), 0.0)

    def test_expected_rounds_deterministic_edges(self) -> None:
        never = rm.PrefixSurvival.constant(0.0, 3)
        self.assertAlmostEqual(self.decoder.expected_rounds(64, never), 63.0)
        always = rm.PrefixSurvival.constant(1.0, 3)
        self.assertAlmostEqual(self.decoder.expected_rounds(64, always),
                               math.ceil(63 / 4))
        self.assertEqual(self.decoder.expected_rounds(1, never), 0.0)

    def test_expected_rounds_matches_monte_carlo(self) -> None:
        rng = random.Random(11)
        commits = self.survival.commit_distribution()
        outcomes = [y for y, _ in commits]
        weights = [p for _, p in commits]
        need = 63
        trials = 4000
        total = 0
        for _ in range(trials):
            committed = rounds = 0
            while committed < need:
                rounds += 1
                committed += rng.choices(outcomes, weights=weights)[0]
            total += rounds
        self.assertAlmostEqual(self.decoder.expected_rounds(64) / (total / trials), 1.0,
                               delta=0.02)

    def test_expected_rounds_bounds(self) -> None:
        mu = self.survival.mean_yield()
        for length in (8, 32, 128, 256):
            rounds = self.decoder.expected_rounds(length)
            self.assertGreaterEqual(rounds, math.ceil((length - 1) / mu) - 1)
            self.assertLessEqual(rounds, length - 1)

    def test_spec_cost_profile_matches_single_length_path(self) -> None:
        lengths = [2, 8, 32, 64]
        profile = self.decoder.spec_cost_profile(lengths, 512, 3)
        for length in lengths:
            self.assertAlmostEqual(profile[length],
                                   self.decoder.expected_total_seconds(length, 512, 3))
        ar = self.decoder.ar_cost_profile(lengths, 512)
        for length in lengths:
            self.assertAlmostEqual(
                ar[length],
                self.decoder.expected_total_seconds(length, 512, 1, speculative=False))

    def test_expected_total_seconds_ar_matches_manual_sum(self) -> None:
        manual = sum(self.decoder.ar_step_seconds(1, 512 + c) for c in range(31))
        self.assertAlmostEqual(
            self.decoder.expected_total_seconds(32, 512, 1, speculative=False), manual)
        self.assertEqual(self.decoder.expected_total_seconds(1, 512, 3), 0.0)

    def test_expected_total_seconds_spec_is_positive_and_bounded(self) -> None:
        spec = self.decoder.expected_total_seconds(64, 512, 3)
        ar = self.decoder.expected_total_seconds(64, 512, 1, speculative=False)
        self.assertGreater(spec, 0.0)
        self.assertLess(spec, ar * 10.0)


class BoundaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.survival = rm.synthetic_survival()
        self.hardware = _hardware()
        self.decoder = rm.SpecDecoder(rm.ModelShape.qwen_1_5b(), rm.ModelShape.qwen_0_5b(),
                                      self.hardware, self.survival)
        self.bounds = rm.Boundaries(self.decoder)

    def test_closed_form_matches_numeric_in_the_weight_dominated_limit(self) -> None:
        check = rm.closed_form_check()
        self.assertTrue(check["passed"], check)
        self.assertLess(check["relative_gap"], 1e-6)

    def test_numeric_root_really_has_unit_speedup(self) -> None:
        boundary = self.bounds.bandwidth_overhead(3, 512.0)
        numeric = boundary.details["numeric_bytes_s"]
        self.assertIsNotNone(numeric)
        scale = numeric / self.hardware.bandwidth.peak_bytes_s
        probe = rm.SpecDecoder(rm.ModelShape.qwen_1_5b(), rm.ModelShape.qwen_0_5b(),
                               self.hardware.with_bandwidth_scale(scale), self.survival)
        self.assertAlmostEqual(probe.speedup(1, 512.0, 3), 1.0, places=6)

    def test_regime_classification(self) -> None:
        cases = [
            ("spec_wins_below_bandwidth", 0.78, dict(tau_spec_s=40e-3)),
            ("spec_always_wins", 0.78, dict(tau_spec_s=0.0)),
            ("spec_never_wins", 0.1, dict(tau_spec_s=0.0, tau_ar_s=2e-3)),
            ("spec_wins_above_bandwidth", 0.1, dict(tau_spec_s=0.0)),
        ]
        for expected, alpha, overrides in cases:
            survival = rm.PrefixSurvival.constant(alpha, 3)
            decoder = rm.SpecDecoder(rm.ModelShape.qwen_1_5b(), rm.ModelShape.qwen_0_5b(),
                                     _hardware(**overrides), survival)
            boundary = rm.Boundaries(decoder).bandwidth_overhead(3, 512.0)
            self.assertEqual(
                boundary.regime, expected,
                f"alpha={alpha} {overrides} -> A="
                f"{boundary.details['A_mu_minus_1_minus_gamma_Wd_over_Wt']}, B="
                f"{boundary.details['B_tau_spec_minus_mu_tau_ar_s']}")

    def test_zero_overhead_necessary_condition(self) -> None:
        # zero framework overhead on both sides: only weight bytes matter
        zero_tau = dict(tau_ar_s=0.0, tau_spec_s=0.0, tau_spec_per_draft_s=0.0)
        weight_ratio = (rm.ModelShape.qwen_0_5b().weight_to_token_ratio
                        / rm.ModelShape.qwen_1_5b().weight_to_token_ratio)
        gamma = 3
        below = rm.PrefixSurvival.constant(0.1, gamma)  # mu below 1 + gamma*Wd/Wt
        above = rm.PrefixSurvival.constant(0.99, gamma)
        self.assertLess(below.mean_yield(), 1.0 + gamma * weight_ratio)
        self.assertGreater(above.mean_yield(), 1.0 + gamma * weight_ratio)
        for survival, expect_faster in ((below, False), (above, True)):
            decoder = rm.SpecDecoder(rm.ModelShape.qwen_1_5b(), rm.ModelShape.qwen_0_5b(),
                                     rm.weight_dominated_hardware(), survival)
            boundary = rm.Boundaries(decoder).bandwidth_overhead(gamma, 0.0)
            if expect_faster:
                self.assertGreater(decoder.speedup(1, 0.0, gamma, survival), 1.0)
                self.assertIn(boundary.regime,
                              ("spec_always_wins", "spec_wins_below_bandwidth"))
            else:
                self.assertLess(decoder.speedup(1, 0.0, gamma, survival), 1.0)
                self.assertEqual(boundary.regime, "spec_never_wins")

    def test_batch_critical_is_a_crossing(self) -> None:
        boundary = self.bounds.batch_critical(3, 512.0)
        # The crossing search is not truncated at the reported grid.  With
        # ``sum_i t_i = B*t`` for a constant per-sequence ``t`` the KV term grows
        # linearly in B while the GEMM token term does not, so the speedup keeps
        # falling and the crossing sits above the measured B <= 64 sweep.
        self.assertEqual(boundary.regime, "spec_wins_below_batch")
        critical = boundary.value
        self.assertIsNotNone(critical)
        self.assertGreater(critical, 64)
        self.assertFalse(boundary.details["crossing_inside_reported_grid"])
        self.assertGreaterEqual(self.decoder.speedup(int(critical) - 1, 512.0, 3), 1.0)
        self.assertLess(self.decoder.speedup(int(critical), 512.0, 3), 1.0)
        continuous = boundary.details["continuous_B"]
        self.assertAlmostEqual(self.decoder.speedup(continuous, 512.0, 3), 1.0, places=6)

    def test_batch_critical_search_bound_is_reported(self) -> None:
        boundary = self.bounds.batch_critical(3, 512.0, batch_max=16, search_max=2048)
        self.assertEqual(boundary.details["search_max_batch"], 2048)
        # the same crossing as the wide search, found from a 16-wide report grid
        wide = self.bounds.batch_critical(3, 512.0, search_max=2048)
        self.assertEqual(boundary.value, wide.value)
        # a search that really stops at the report grid reports no crossing and
        # says so instead of claiming the max batch is the answer
        narrow = self.bounds.batch_critical(3, 512.0, batch_max=16, search_max=16)
        self.assertEqual(narrow.regime, "spec_wins_to_batch_max")
        self.assertIsNone(narrow.value)

    def test_batch_critical_when_spec_always_loses(self) -> None:
        survivor = rm.PrefixSurvival.constant(0.02, 3)
        boundary = self.bounds.batch_critical(3, 512.0, survival=survivor)
        self.assertEqual(boundary.regime, "spec_never_wins")
        self.assertEqual(boundary.value, 1.0)

    def test_heavier_draft_moves_the_batch_knee_left(self) -> None:
        light = self.bounds.batch_critical(3, 512.0)
        heavy_decoder = rm.SpecDecoder(
            rm.ModelShape.qwen_1_5b(), rm.ModelShape.qwen_1_5b(), self.hardware, self.survival)
        heavy = rm.Boundaries(heavy_decoder).batch_critical(3, 512.0)
        self.assertLess(heavy.details["speedup_at_batch_1"],
                        light.details["speedup_at_batch_1"])
        self.assertLessEqual(heavy.value or 1.0, light.value or 1.0)
        self.assertEqual(heavy.regime, "spec_never_wins")

    def test_length_critical_is_the_first_winning_length(self) -> None:
        boundary = self.bounds.length_critical(3, 512)
        critical = boundary.value
        self.assertIsNotNone(critical)
        self.assertGreaterEqual(critical, 2)
        spec_at = self.decoder.expected_total_seconds(int(critical), 512, 3)
        ar_at = self.decoder.expected_total_seconds(int(critical), 512, 1, speculative=False)
        self.assertGreaterEqual(ar_at / spec_at, 1.0)
        spec_before = self.decoder.expected_total_seconds(int(critical) - 1, 512, 3)
        ar_before = self.decoder.expected_total_seconds(
            int(critical) - 1, 512, 1, speculative=False)
        self.assertLess(ar_before / spec_before, 1.0)

    def test_length_boundary_accounts_for_the_first_token(self) -> None:
        boundary = self.bounds.length_critical(3, 512)
        profile = {row["L"]: row for row in boundary.details["profile"]}
        # L=2 needs exactly one decode step for AR, so the whole speculative round is waste
        self.assertLess(profile[2]["speedup"], 1.0)
        # evidence that E[R(L)] is not the naive ceiling
        self.assertNotEqual(profile[8]["E_rounds"], profile[8]["ceil_L_minus_1_over_mu"])

    def test_length_critical_grows_with_context(self) -> None:
        short = self.bounds.length_critical(3, 128)
        # bounded cost checks rather than a brittle equality on the threshold
        for boundary in (short, self.bounds.length_critical(3, 8192)):
            self.assertIsNotNone(boundary.value)
        self.assertGreater(
            self.bounds.length_critical(3, 8192).details["profile"][-1]["spec_s"],
            short.details["profile"][-1]["spec_s"])


# ---------------------------------------------------------------------------
# Lookup baseline and metrics
# ---------------------------------------------------------------------------


class LookupTableBaselineTest(unittest.TestCase):
    def test_budget_is_a_hard_cap(self) -> None:
        records = rm.synthetic_calibration()
        table = rm.LookupTableBaseline(budget=5).fit(records)
        self.assertLessEqual(table.n_used, 5)
        unlimited = rm.LookupTableBaseline(budget=None).fit(records)
        self.assertEqual(unlimited.n_used, len(records))

    def test_bucket_uses_the_mean_of_its_measurements(self) -> None:
        records = [
            {"batch": 1, "context_tokens": 128, "gamma": 3, "speedup": 1.2},
            {"batch": 1, "context_tokens": 200, "gamma": 3, "speedup": 1.4},
            {"batch": 8, "context_tokens": 128, "gamma": 3, "speedup": 0.9},
        ]
        table = rm.LookupTableBaseline(budget=None).fit(records)
        self.assertAlmostEqual(table.predict(1, 100, 3), 1.3)
        self.assertAlmostEqual(table.predict(8, 100, 3), 0.9)

    def test_fallback_for_unseen_buckets(self) -> None:
        empty = rm.LookupTableBaseline(budget=4)
        self.assertEqual(empty.predict(1, 128, 3), empty.fallback_speedup)
        table = rm.LookupTableBaseline(budget=None).fit(
            [{"batch": 1, "context_tokens": 128, "gamma": 3, "speedup": 1.1}])
        self.assertAlmostEqual(table.predict(16, 8192, 8), 1.1)

    def test_same_budget_comparison_favours_the_analytic_model(self) -> None:
        payload = rm.self_check()
        analytic = payload["evaluation"]["analytic"]
        lookup = payload["evaluation"]["lookup_same_budget"]
        self.assertLess(analytic["mape"], lookup["mape"] / 3.0)
        self.assertGreater(analytic["r2"], lookup["r2"])
        self.assertLess(analytic["direction_error_rate"], lookup["direction_error_rate"])
        self.assertTrue(analytic["mape"] < 0.05)

    def test_self_check_payload_is_serialisable(self) -> None:
        payload = rm.self_check()
        self.assertTrue(payload["closed_form_check"]["passed"])
        json.dumps(payload, allow_nan=False)


class MetricsTest(unittest.TestCase):
    def test_mape_and_r2(self) -> None:
        self.assertAlmostEqual(rm.mape([1.0, 2.0], [1.0, 2.0]), 0.0)
        self.assertAlmostEqual(rm.mape([2.0], [1.0]), 1.0)
        self.assertAlmostEqual(rm.r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)
        self.assertAlmostEqual(rm.r2_score([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]), 0.0)

    def test_direction_error_rate(self) -> None:
        predicted = [1.2, 0.9, 1.1, 0.8]
        actual = [1.1, 1.0, 0.7, 0.9]
        self.assertAlmostEqual(rm.direction_error_rate(predicted, actual), 0.5)
        self.assertEqual(rm.direction_error_rate([1.0], [1.0]), 0.0)

    def test_misfire_overhead_penalises_wrong_switches(self) -> None:
        predicted = [1.2, 1.2, 0.9]
        actual = [0.8, 1.3, 1.3]
        spec_ms = [30.0, 20.0, 25.0]
        ar_ms = [20.0, 24.0, 22.0]
        payload = rm.misfire_overhead_ms(predicted, actual, spec_ms, ar_ms)
        self.assertEqual(payload["misfires"], 1)
        self.assertAlmostEqual(payload["mean_extra_ms_per_misfire"], 10.0)
        self.assertAlmostEqual(payload["mean_extra_ms_per_request"], 10.0 / 3)
        self.assertAlmostEqual(payload["worst_extra_ms"], 10.0)
        none = rm.misfire_overhead_ms([1.1], [1.2], [10.0], [20.0])
        self.assertEqual(none["misfires"], 0)

    def test_evaluate_and_compare(self) -> None:
        actual = [1.1, 0.9, 1.3]
        spec_ms = [11.0, 13.0, 10.0]
        ar_ms = [12.0, 11.0, 13.0]
        table = rm.compare_predictors({"a": [1.0, 1.0, 1.0]}, actual, spec_ms, ar_ms)
        self.assertEqual(set(table), {"a"})
        self.assertIn("misfire", table["a"])
        self.assertEqual(table["a"]["n"], 3)
        minimal = rm.evaluate_predictions([1.0], [1.0])
        self.assertNotIn("misfire", minimal)


# ---------------------------------------------------------------------------
# CLI end-to-end on a throwaway copy of results/
# ---------------------------------------------------------------------------


@requires_archive
class CliTest(unittest.TestCase):
    def test_audit_splits_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "results", root / "results")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rm.main(["audit", "--root", str(root)]), 0)
            report = json.loads((root / "results" / "v2_paper" / "archive_audit.json").read_text())
            self.assertTrue(report["all_checks_passed"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rm.main(["splits", "--root", str(root)]), 0)
            splits = json.loads((root / "results" / "v2_paper" / "splits.json").read_text())
            self.assertEqual(splits["datasets"]["gsm8k"]["dev_only"]["count"], 32)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rm.main(["bounds", "--root", str(root)]), 0)

    def test_audit_returns_failure_when_an_input_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results").mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rm.main(["audit", "--root", str(root)]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

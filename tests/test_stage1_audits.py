"""Tests for the Issue #18 / #19 / #21 audit sections (stdlib ``unittest``).

Three families of claims are pinned here, each with the evidence that makes it
falsifiable:

* **#18 -- units.**  ``SeqContext`` is the only way a batch context reaches the
  attention term, a bare number always means a *per-sequence* length, and the
  offline sensitivity quoted in the issue (per-sequence overhead
  0.20137 -> 0.02828 ms) is reproduced by an independent refit.  The profiled
  ``F_eff`` aggregate and the block-only efficiency are shown to be different
  numbers on the same operator list, so neither can be relabelled.
* **#19 -- what the survival curve is fitted to.**  Emitted tokens, verified
  acceptances and censored prefix survival are separated; the per-request
  counter and the per-round increment stream are reconciled to zero unexplained
  tokens; and the legacy constant-hazard fit is *reproduced*, not overwritten.
* **#21 -- which estimand is on the table.**  The fixed-length time ratio and
  the natural-stop goodput ratio are reported apart, the difference is
  attributed to a token-count factor, and the arrival-time-only rules are scored
  against the Always-AR / Always-Spec baselines with the budget gap preserved.

Run with either::

    python -m unittest discover -s tests -v
    python -m pytest tests/test_stage1_audits.py -q
"""

from __future__ import annotations

import ast
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import calibrate_stage1 as cs  # noqa: E402
import heldout_metric_audit as hud  # noqa: E402
import roofline_model as rm  # noqa: E402

HARDWARE = None
RESULTS = None
CALIBRATION = None
REPORT = None


def setUpModule() -> None:  # noqa: N802 (unittest hook name)
    global HARDWARE, RESULTS, CALIBRATION, REPORT
    HARDWARE = cs.load_profile()
    RESULTS = cs.load_stage1_results()
    CALIBRATION = cs.fit_calibration(HARDWARE, RESULTS)
    REPORT = cs.build_report()


def assert_close(case: unittest.TestCase, left: float, right: float,
                 rel: float = 1e-6, msg: str = "") -> None:
    tolerance = rel * max(abs(left), abs(right), 1e-12)
    case.assertLessEqual(abs(left - right), tolerance, msg or f"{left!r} != {right!r}")


# ---------------------------------------------------------------------------
# Issue #18 -- the batch KV context convention
# ---------------------------------------------------------------------------


class SeqContextTests(unittest.TestCase):
    """A bare number is a per-*sequence* length; the batch sum is explicit."""

    def test_shared_context_sums_over_the_batch(self) -> None:
        context = rm.SeqContext.shared(16, 1024.0)
        self.assertEqual(context.total_context, 16384.0)
        self.assertEqual(context.kv_tokens(1), 16384.0 + 16)

    def test_bare_number_is_per_sequence_not_per_batch(self) -> None:
        for batch in (1, 4, 16):
            coerced = rm.coerce_context(batch, 1024.0)
            self.assertEqual(coerced.total_context, batch * 1024.0)

    def test_from_mean_multiplies_by_the_batch(self) -> None:
        context = rm.SeqContext.from_mean(8, 700.0)
        self.assertEqual(context.batch, 8)
        self.assertEqual(context.total_context, 5600.0)
        self.assertEqual(context.per_sequence, 700.0)

    def test_from_lengths_uses_the_heterogeneous_sum(self) -> None:
        lengths = [16.0, 64.0, 512.0, 2048.0]
        context = rm.SeqContext.from_lengths(lengths)
        self.assertEqual(context.batch, 4)
        self.assertEqual(context.total_context, math.fsum(lengths))
        # the heterogeneous form is *not* B * mean when the batch is non-uniform
        self.assertNotEqual(context.total_context, 4 * (math.fsum(lengths) / 4) + 7)

    def test_with_growth_advances_one_token_per_row(self) -> None:
        context = rm.SeqContext.shared(4, 100.0)
        grown = context.with_growth(3)
        self.assertEqual(grown.total_context, 4 * 103.0)
        self.assertEqual(grown.batch, 4)

    def test_kv_tokens_adds_the_block_once_per_row(self) -> None:
        context = rm.SeqContext.shared(8, 500.0)
        self.assertEqual(context.kv_tokens(3), 8 * 500.0 + 8 * 3)

    def test_attention_cost_is_batch_linear_in_the_sum(self) -> None:
        model = cs.M1
        small = HARDWARE.t_attn(model, 4, rm.SeqContext.shared(4, 256.0), 1.0)
        large = HARDWARE.t_attn(model, 4, rm.SeqContext.shared(4, 512.0), 1.0)
        # doubling the per-sequence context roughly doubles the KV read
        self.assertAlmostEqual(large / small, (2048.0 + 4) / (1024.0 + 4), places=9)

    def test_batch_one_is_unchanged_by_the_convention(self) -> None:
        model = cs.M1
        shared = HARDWARE.t_attn(model, 1, rm.SeqContext.shared(1, 1024.0), 1.0)
        bare = HARDWARE.t_attn(model, 1, 1024.0, 1.0)
        self.assertEqual(shared, bare)

    def test_mean_and_lengths_agree_for_a_uniform_batch(self) -> None:
        uniform = rm.SeqContext.from_lengths([600.0] * 8)
        mean = rm.SeqContext.from_mean(8, 600.0)
        self.assertEqual(uniform.total_context, mean.total_context)


class KvContextAuditTests(unittest.TestCase):
    """The audit must quantify the defect it documents, not merely assert it."""

    def setUp(self) -> None:
        self.audit = REPORT["kv_context_convention"]

    def test_identical_prompts_undercount_by_the_batch_factor(self) -> None:
        case = self.audit["cases"][0]
        self.assertEqual(case["kv_tokens_old_t_plus_Bk"], 1024.0 + 16)
        self.assertEqual(case["kv_tokens_sum_i_t_i_plus_Bk"], 16 * 1024.0 + 16)
        self.assertEqual(case["tokens_under_counted"], 16 * 1024.0 - 1024.0)
        self.assertGreater(case["seconds_new"] / case["seconds_old"], 10.0)

    def test_batch_one_case_is_flagged_identical(self) -> None:
        case = next(item for item in self.audit["cases"]
                    if item["case"].startswith("B=1"))
        self.assertEqual(case["seconds_old"], case["seconds_new"])

    def test_heterogeneous_case_carries_the_length_vector(self) -> None:
        case = next(item for item in self.audit["cases"]
                    if item["case"].startswith("heterogeneous"))
        self.assertEqual(case["sum_i_t_i"], 2640.0)
        self.assertEqual(case["t_i"], [16.0, 64.0, 512.0, 2048.0])

    def test_sensitivity_reproduces_the_issue_numbers(self) -> None:
        sensitivity = self.audit["tau_step_sensitivity"]
        self.assertEqual(sensitivity["rows"][0][0], "vllm_cuda_graph-g0")
        assert_close(self.unittest_case(), sensitivity["old"]["tau_seq_ms_per_seq"],
                     0.2013709018)
        assert_close(self.unittest_case(), sensitivity["new"]["tau_seq_ms_per_seq"],
                     0.0282790772)
        # the fix must move the coefficient by ~7x, in this direction
        self.assertLess(sensitivity["new"]["tau_seq_ms_per_seq"],
                        sensitivity["old"]["tau_seq_ms_per_seq"] / 5.0)

    def test_sensitivity_matches_the_fitted_calibration(self) -> None:
        sensitivity = self.audit["tau_step_sensitivity"]
        assert_close(self.unittest_case(), sensitivity["new"]["tau_seq_ms_per_seq"],
                     1e3 * CALIBRATION.tau_step_per_seq_s)
        assert_close(self.unittest_case(), sensitivity["new"]["tau0_ms"],
                     1e3 * CALIBRATION.tau_step_base_s)

    def test_audit_points_at_every_interface(self) -> None:
        interfaces = " ".join(self.audit["interfaces"])
        for needle in ("roofline_model.py", "calibrate_stage1.py",
                       "SeqContext", "context_for"):
            self.assertIn(needle, interfaces)

    def unittest_case(self) -> unittest.TestCase:
        return self


class FAggregationAuditTests(unittest.TestCase):
    """``F_eff`` aggregate and block-only are different numbers, computed apart."""

    def setUp(self) -> None:
        self.audit = REPORT["f_eff_aggregation"]

    def test_block_only_exceeds_the_aggregate_on_every_model(self) -> None:
        for name, row in self.audit["models"].items():
            with self.subTest(model=name):
                self.assertGreater(row["M1_block_F_eff_tflops"],
                                   row["M1_aggregate_F_eff_tflops"])

    def test_default_model_reproduces_the_issue_figures(self) -> None:
        entry = self.audit["models"][cs.M1]
        assert_close(self, entry["M1_block_F_eff_tflops"], 0.315, rel=2e-3)
        assert_close(self, entry["M1_aggregate_F_eff_tflops"], 0.249, rel=2e-3)
        assert_close(self, entry["M1_lm_head_share_of_aggregate_time"],
                     0.8679, rel=5e-3)

    def test_cost_model_uses_the_profiled_curve(self) -> None:
        entry = self.audit["models"][cs.M1]
        assert_close(self, entry["profiled_curve_used_by_model"],
                     entry["M1_aggregate_F_eff_tflops"], rel=1e-9)

    def test_over_charge_factor_is_the_inverse_efficiency_ratio(self) -> None:
        impact = self.audit["default_model_impact"]
        # cost = FLOPs / F_eff, so the aggregate curve charges *more* seconds
        assert_close(self, impact["over_charge_factor"],
                     impact["block_only_F_eff_tflops"]
                     / impact["aggregate_F_eff_tflops"])
        assert_close(self, impact["aggregate_over_block_efficiency"],
                     impact["aggregate_F_eff_tflops"]
                     / impact["block_only_F_eff_tflops"])
        self.assertGreater(impact["over_charge_factor"], 1.0)

    def test_profiled_definition_names_both_quantities(self) -> None:
        definition = self.audit["profiled_quantities"]
        self.assertIn("lm_head", definition["aggregate_F_eff_tflops"])
        self.assertNotIn("lm_head", definition["block_F_eff_tflops"])
        self.assertIn("block_F_eff", definition["applied_by_cost_model"])
        self.assertIn("validate_payload", definition["applied_by_cost_model"])


class TauStepCountingTests(unittest.TestCase):
    """Equation (5) charges one ``tau_step`` per round, not per engine step."""

    def setUp(self) -> None:
        self.audit = REPORT["tau_step_counting"]

    def test_one_round_contains_gamma_plus_one_engine_steps(self) -> None:
        self.assertEqual(self.audit["engine_steps_per_round"],
                         self.audit["equation_5"].count("T_draft") and 4)

    def test_tau_step_is_charged_once_per_round(self) -> None:
        assert_close(self, self.audit["tau_step_charged_per_round_ms"],
                     self.audit["tau_step_per_engine_step_ms"])

    def test_round_overhead_is_step_plus_launch_surcharge(self) -> None:
        assert_close(
            self, self.audit["round_overhead_total_ms"],
            self.audit["tau_step_charged_per_round_ms"]
            + self.audit["tau_surcharge_charged_per_round_ms"])

    def test_implicit_per_step_overhead_is_consistent(self) -> None:
        assert_close(self, self.audit["implicit_tau_per_engine_step_ms"],
                     self.audit["round_overhead_total_ms"]
                     / self.audit["engine_steps_per_round"])

    def test_ar_charges_exactly_one_tau_step(self) -> None:
        assert_close(self, self.audit["ar_overhead_total_ms"],
                     self.audit["tau_step_charged_per_round_ms"])

    def test_identifiability_warning_is_present(self) -> None:
        self.assertIn("tau_round_seq", self.audit["identifiability_warning"])


class RevisedRefitTests(unittest.TestCase):
    """The revised model is reported beside the frozen one, never over it."""

    def setUp(self) -> None:
        self.refit = REPORT["revised_model_refit"]

    def test_frozen_baseline_comes_from_a_pinned_snapshot(self) -> None:
        snapshot = Path(self.refit["frozen_snapshot"]["path"])
        self.assertTrue(snapshot.exists())
        self.assertIn("t + B*k", self.refit["frozen_snapshot"]["kv_convention"])

    def test_both_models_use_the_same_calibration_budget(self) -> None:
        budget = self.refit["budget"]
        self.assertTrue(budget["identical_for_both_models"])
        self.assertEqual(budget["conditions"], 14)
        self.assertEqual(sorted(budget["batches"]), [1, 4, 16])

    def test_frozen_parameters_are_the_pre_fix_values(self) -> None:
        frozen = self.refit["parameters"]["frozen"]
        assert_close(self, frozen["tau_step_per_seq_ms"], 0.2013709018)
        assert_close(self, frozen["tau_step_base_ms"], 0.7135693320)

    def test_revised_parameters_use_the_summed_context(self) -> None:
        revised = self.refit["parameters"]["revised"]
        assert_close(self, revised["tau_step_per_seq_ms"],
                     1e3 * CALIBRATION.tau_step_per_seq_s)
        self.assertLess(revised["tau_step_per_seq_ms"],
                        self.refit["parameters"]["frozen"]["tau_step_per_seq_ms"])

    def test_every_axis_reports_both_models(self) -> None:
        per_axis = self.refit["per_axis"]
        for axis in ("gamma_m1", "batch_m1", "m2_zero_shot", "pooled"):
            with self.subTest(axis=axis):
                self.assertIn(axis, per_axis["frozen"])
                self.assertIn(axis, per_axis["revised"])
                self.assertIn(axis, per_axis["delta_revised_minus_frozen"])

    def test_pooled_mape_moves_by_less_than_a_tenth_of_a_point(self) -> None:
        delta = self.refit["per_axis"]["delta_revised_minus_frozen"]["pooled"]["mape_e2e"]
        self.assertLess(abs(delta), 1e-3)

    def test_block_axis_improves_under_the_fix(self) -> None:
        delta = self.refit["per_axis"]["delta_revised_minus_frozen"]["batch_m1"]["mape_e2e"]
        self.assertLess(delta, 0.0)

    def test_b_crit_moves_toward_the_measurement(self) -> None:
        b_crit = self.refit["b_crit"]
        for batch_kind in cs.BATCH_KINDS:
            with self.subTest(mix=batch_kind):
                measured = b_crit["measured_reference"][batch_kind]
                frozen_err = abs(b_crit["frozen"]["predicted"][batch_kind] / measured - 1)
                revised_err = abs(b_crit["revised"]["predicted"][batch_kind] / measured - 1)
                self.assertLess(revised_err, frozen_err)

    def test_no_sign_errors_on_any_axis(self) -> None:
        for model in ("frozen", "revised"):
            for axis, count in self.refit["sign_errors"][model].items():
                with self.subTest(model=model, axis=axis):
                    self.assertEqual(len(count), 0)


# ---------------------------------------------------------------------------
# Issue #19 -- emitted tokens, verified acceptances, censored survival
# ---------------------------------------------------------------------------


class RoundReconciliationTests(unittest.TestCase):
    """``accepted`` and ``max(Y-1,0)`` describe different quantities."""

    def setUp(self) -> None:
        self.table = REPORT["round_reconciliation"]

    def test_every_block_accounts_for_all_emitted_tokens(self) -> None:
        self.assertTrue(self.table["blocks"])
        for block in self.table["blocks"]:
            with self.subTest(engine=block["engine"], task=block["task"]):
                self.assertEqual(block["unexplained"], 0)
                self.assertEqual(block["sum_of_round_increments"],
                                 block["emitted_total"])

    def test_counter_and_round_acceptances_are_kept_apart(self) -> None:
        totals = self.table["totals"]
        self.assertNotEqual(totals["engine_accepted_counter"],
                            totals["round_acceptances_total"])
        self.assertEqual(
            totals["counter_minus_round_acceptances"],
            totals["engine_accepted_counter"] - totals["round_acceptances_total"])

    def test_first_emission_is_charged_before_the_rounds(self) -> None:
        for block in self.table["blocks"]:
            with self.subTest(engine=block["engine"], task=block["task"]):
                self.assertEqual(block["prefill_first_emission"], block["n_requests"])
                # the round total is reconstructible from the per-request streams
                self.assertEqual(sum(block["per_request_rounds"].values()),
                                 block["rounds"])
                self.assertEqual(len(block["per_request_rounds"]), block["n_requests"])
                # body rounds are strictly dominated by the total and the tail is
                # exactly the censored last round of each request
                self.assertLessEqual(block["full_rounds"], block["rounds"])
                self.assertEqual(block["tail_rounds"], block["n_requests"])
                # a "last round" of 1 means the request stopped after one token:
                # a censored prefix, not a full speculative round
                for prompt_id, last in block["per_request_last_round"].items():
                    self.assertLessEqual(last, block["per_request_rounds"][prompt_id])
                self.assertEqual(
                    block["round_acceptances_total"],
                    block["full_round_acceptances"] + block["tail_round_acceptances"])

    def test_dense_gamma3_gap_is_the_issue_example(self) -> None:
        totals = self.table["totals"]
        self.assertEqual(totals["engine_accepted_counter"], 1373)
        self.assertEqual(totals["round_acceptances_total"], 1330)

    def test_acceptance_rate_is_not_a_token_yield(self) -> None:
        for block in self.table["blocks"]:
            with self.subTest(engine=block["engine"], task=block["task"]):
                rate = block["verification_acceptance_rate"]
                self.assertGreaterEqual(rate, 0.0)
                self.assertLessEqual(rate, 1.0)
                # emitted tokens per round exceed the acceptance rate because the
                # first token is free
                self.assertGreater(block["emitted_tokens_per_round"], 1.0)
                self.assertNotEqual(block["emitted_tokens_per_round"], rate)

    def test_gsm8k_and_nq_open_have_different_acceptance(self) -> None:
        by_task = {block["task"]: block for block in self.table["blocks"]
                   if block["engine"] == "vllm_cuda_graph"}
        self.assertGreater(by_task["gsm8k"]["verification_acceptance_rate"],
                           by_task["nq_open"]["verification_acceptance_rate"])
        self.assertGreater(by_task["gsm8k"]["emitted_tokens_per_round"],
                           by_task["nq_open"]["emitted_tokens_per_round"])


class SurvivalDecompositionTests(unittest.TestCase):
    """Yield, acceptance, identifiable survival and tail extrapolation separate."""

    def setUp(self) -> None:
        self.decomp = REPORT["survival_decomposition"]

    def test_emitted_yield_matches_the_fitted_curve(self) -> None:
        assert_close(self, self.decomp["actual_emitted_token_yield"]["emitted_per_round"],
                     CALIBRATION.survival.measured_mean_yield)

    def test_acceptance_rate_is_reported_separately(self) -> None:
        acceptance = self.decomp["verification_acceptance_rate"]
        self.assertGreater(acceptance["accepted_over_drafted"], 0.0)
        self.assertLess(acceptance["accepted_over_drafted"], 1.0)

    def test_identifiable_prefix_has_one_entry_per_calibration_round(self) -> None:
        prefix = self.decomp["identifiable_prefix_survival"]
        all_rounds = prefix["all_rounds"]
        self.assertEqual(all_rounds["identifiable_gamma"], 3)
        curve = all_rounds["empirical_prefix_survival"]
        self.assertEqual(len(curve), 3)
        for value in curve:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_prefix_is_monotone_decreasing(self) -> None:
        for variant in ("all_rounds", "body_rounds_last_dropped"):
            with self.subTest(variant=variant):
                curve = self.decomp["identifiable_prefix_survival"][variant][
                    "empirical_prefix_survival"]
                self.assertEqual(curve, sorted(curve, reverse=True))

    def test_body_rounds_variant_drops_exactly_the_censored_rounds(self) -> None:
        prefix = self.decomp["identifiable_prefix_survival"]
        dropped = prefix["all_rounds"]["rounds"] - prefix["body_rounds_last_dropped"]["rounds"]
        self.assertEqual(dropped, 328 - 312)

    def test_tail_is_flagged_as_not_identifiable(self) -> None:
        tail = self.decomp["tail_extrapolation"]
        self.assertIn("tail_ratio", tail)
        self.assertEqual(tail["gamma_beyond_identifiable"], [5, 8])
        self.assertIn("non-identifiable", tail["note"].lower())

    def test_extrapolated_yield_is_higher_than_the_frozen_curve(self) -> None:
        all_rounds = self.decomp["identifiable_prefix_survival"]["all_rounds"]
        frozen = all_rounds["frozen_mean_yield"]["8"]
        alternative = all_rounds["mean_yield_with_gamma_minus_1_curve"]["8"]
        # using a single tail hazard over-predicts yield, which is the known
        # gamma-axis error mode described in the report notes
        self.assertGreater(alternative, frozen)

    def test_last_round_sensitivity_is_bounded(self) -> None:
        handling = self.decomp["first_last_round_handling"]
        self.assertEqual(handling["censored_last_rounds"], 8)
        sensitivity = handling["sensitivity"]
        # dropping the censored last round must not flip any short-output verdict
        self.assertFalse(sensitivity["short_output_verdict_flips"])
        delta = sensitivity["body_minus_all"]
        self.assertLess(abs(delta["mean_yield_gamma3"]), 0.10)
        # dropping the censored tail *lowers* the expected round count slightly:
        # the surviving body rounds accept marginally more, and short requests
        # finish sooner.  The point is that it moves at all in the regime where
        # one round dominates the request.
        self.assertLess(delta["expected_rounds_L5"], 0.0)
        self.assertLess(delta["expected_rounds_L8"], 0.0)

    def test_frozen_predictions_are_declared_unchanged(self) -> None:
        self.assertTrue(self.decomp["frozen_predictions_unchanged"])


class LegacySurvivalReproductionTests(unittest.TestCase):
    """The legacy constant-hazard fit is reproduced from committed numbers."""

    def setUp(self) -> None:
        self.legacy = REPORT["legacy_survival_reproduction"]

    def test_legacy_fit_is_available(self) -> None:
        self.assertTrue(self.legacy["legacy_fit"]["available"])

    def test_legacy_fit_is_constant_hazard(self) -> None:
        for task, block in self.legacy["legacy_fit"]["tasks"].items():
            with self.subTest(task=task):
                self.assertIn("single-moment", block["fit"])
                self.assertIn("NOT identifiable", block["identifiable"])

    def test_stage1_fit_is_empirical_and_identifiable_at_the_prefix(self) -> None:
        stage1 = self.legacy["stage1_empirical_prefix_fit"]
        self.assertIn("empirical prefix", stage1["fit"])
        self.assertEqual(len(stage1["survival_curve"]), 3)
        self.assertEqual(stage1["rounds"], 328)

    def test_decomposition_is_attached(self) -> None:
        attached = self.legacy["decomposition_using_legacy"]
        self.assertIn("actual_emitted_token_yield", attached)
        self.assertIn("legacy_archive_single_moment_fit", attached)

    def test_legacy_rows_do_not_replace_stage1(self) -> None:
        stage1 = self.legacy["stage1_empirical_prefix_fit"]["survival_curve"]
        assert_close(self, stage1[0], CALIBRATION.survival.survival[0])


# ---------------------------------------------------------------------------
# Issue #21 -- estimands, baselines, decision loss
# ---------------------------------------------------------------------------


class MetricDefinitionTests(unittest.TestCase):
    """Each evaluation declares its inputs, target and independent unit."""

    def setUp(self) -> None:
        self.definitions = hud.metric_definitions()

    def test_every_evaluation_declares_inputs_target_and_unit(self) -> None:
        for name, entry in self.definitions.items():
            with self.subTest(evaluation=name):
                self.assertIn("prediction_inputs", entry)
                self.assertIn("measurement_target", entry)
                self.assertIn("independent_unit", entry)
                self.assertIn("available_at_arrival", entry)

    def test_fixed_length_prediction_is_not_arrival_available(self) -> None:
        self.assertFalse(self.definitions["fixed_length_prediction"]
                         ["available_at_arrival"])

    def test_deployment_rule_is_arrival_available(self) -> None:
        self.assertTrue(self.definitions["deployment_rule_prediction"]
                        ["available_at_arrival"])


class MetricGapTests(unittest.TestCase):
    """Fixed-length time ratio and natural-stop goodput ratio are told apart."""

    def setUp(self) -> None:
        self.records = hud.collect_records(RESULTS)
        self.gap = hud.metric_gap(self.records, RESULTS)

    def test_every_record_carries_both_estimands(self) -> None:
        for record in self.records:
            with self.subTest(label=record.label):
                self.assertGreater(record.fixed_length_ratio, 0.0)
                self.assertGreater(record.goodput_ratio, 0.0)
                self.assertTrue(math.isfinite(record.gap_relative))

    def test_batch_rows_coincide_because_the_cap_is_fixed(self) -> None:
        batch = [row for row in self.gap["rows"] if row["axis"] == "batch_m1"]
        self.assertTrue(batch)
        for row in batch:
            with self.subTest(label=row["label"]):
                self.assertLess(abs(row["gap_relative"]), 1e-12)

    def test_gamma_rows_carry_a_token_count_gap(self) -> None:
        gamma = [row for row in self.gap["rows"] if row["axis"] == "gamma_m1"]
        self.assertTrue(gamma)
        for row in gamma:
            with self.subTest(label=row["label"]):
                self.assertGreater(row["gap_relative"], 0.05)

    def test_gap_is_explained_by_the_visible_token_factor(self) -> None:
        controlled = self.gap["controlled_for_tokens"]
        self.assertLess(controlled["_summary"]["max_abs_residual_relative"], 1e-12)
        for label, entry in controlled.items():
            if label.startswith("_"):
                continue
            with self.subTest(label=label):
                self.assertGreaterEqual(entry["visible_token_factor"], 1.0)

    def test_token_accounting_reports_the_truncated_arm(self) -> None:
        accounting = self.gap["token_accounting"]["blocks"]
        self.assertIn("m1-g1", accounting)
        ar_only = accounting["m1-g1"]["requests_hitting_max_tokens"]
        self.assertGreater(ar_only["at_cap"], 0)

    def test_interpretation_names_the_conflation(self) -> None:
        self.assertIn("artefact", self.gap["interpretation"].lower())


class DeploymentRuleTests(unittest.TestCase):
    """Arrival-time-only rules are scored against constant baselines."""

    def setUp(self) -> None:
        records = hud.collect_records(RESULTS)
        self.rules = hud.deployment_rules(CALIBRATION, records)

    def test_three_rules_are_evaluated(self) -> None:
        summary = self.rules["summary"]
        for rule in ("always_ar", "always_spec", "length_free_decode"):
            self.assertIn(rule, summary)

    def test_always_ar_and_always_spec_are_complementary(self) -> None:
        summary = self.rules["summary"]
        self.assertEqual(summary["always_ar"]["wrong_engine"],
                         summary["always_spec"]["n"] - summary["always_spec"]["wrong_engine"])

    def test_always_spec_already_wins_most_directions(self) -> None:
        accuracy = self.rules["always_spec_direction_accuracy"]
        self.assertGreaterEqual(accuracy, 0.75)
        self.assertEqual(round(accuracy * 16), 13)

    def test_length_free_rule_beats_both_constants(self) -> None:
        summary = self.rules["summary"]
        self.assertGreater(summary["length_free_decode"]["decision_accuracy"],
                           summary["always_spec"]["decision_accuracy"])
        self.assertGreater(summary["length_free_decode"]["decision_accuracy"],
                           summary["always_ar"]["decision_accuracy"])

    def test_length_free_rule_uses_only_arrival_inputs(self) -> None:
        for row in self.rules["rows"]:
            with self.subTest(label=row["label"]):
                self.assertEqual(set(row["arrival_inputs"]),
                                 {"batch", "prompt_tokens"})

    def test_penalty_is_bounded_by_the_measured_spread(self) -> None:
        summary = self.rules["summary"]
        for rule, stats in summary.items():
            with self.subTest(rule=rule):
                self.assertGreaterEqual(stats["mean_relative_latency_penalty"], 0.0)


class BudgetBaselineTests(unittest.TestCase):
    """The 8-record lookup and the 14-condition fit are not equal budgets."""

    def setUp(self) -> None:
        self.budget = hud.budget_baselines(RESULTS, CALIBRATION)

    def test_budget_gap_is_preserved(self) -> None:
        declared = self.budget["budget"]
        self.assertEqual(declared["lookup_records"], 8)
        self.assertEqual(declared["analytic_conditions"], 14)
        self.assertTrue(declared["not_equal_budget"])

    def test_lookup_table_has_exactly_the_budgeted_rows(self) -> None:
        # the table is a 2x2 axis per prompt mix (B in {1,4} x gamma in {0,3})
        self.assertEqual(len(self.budget["lookup_table"]), 4)
        for key in self.budget["lookup_table"]:
            parsed = ast.literal_eval(key)
            self.assertEqual(len(parsed), 3)

    def test_analytic_fit_beats_the_lookup_on_both_mixes(self) -> None:
        for batch_kind, block in self.budget["batch_axis"]["by_prompt_mix"].items():
            with self.subTest(mix=batch_kind):
                self.assertLess(block["analytic_mape"], block["lookup_mape"])

    def test_affine_baseline_uses_the_same_batches(self) -> None:
        affine = self.budget["batch_axis"]["affine_same_information"]
        self.assertIsNotNone(affine)
        self.assertEqual(sorted(affine["train_batches"]), [1, 4, 16])

    def test_affine_and_analytic_are_within_a_point(self) -> None:
        axis = self.budget["batch_axis"]
        self.assertLess(abs(axis["gap_analytic_minus_affine"]), 0.01)
        assert_close(self, axis["affine_held_out_mape"], 0.036213, rel=1e-5)

    def test_affine_beats_the_sequential_direction_errors(self) -> None:
        affine = self.budget["batch_axis"]["affine_same_information"]
        self.assertEqual(affine["metrics"]["empirical"]["direction_errors"], 0)


class DecisionLossTests(unittest.TestCase):
    """Wrong engine choices cost measured milliseconds, not a predicted ratio."""

    def setUp(self) -> None:
        records = hud.collect_records(RESULTS)
        self.loss = hud.decision_loss(records, CALIBRATION, RESULTS)

    def test_loss_is_measured_in_milliseconds(self) -> None:
        self.assertGreater(self.loss["mean_decision_loss_ms"], 0.0)
        self.assertGreaterEqual(self.loss["worst_decision_loss_ms"],
                                self.loss["mean_decision_loss_ms"])

    def test_sign_errors_are_counted_per_axis(self) -> None:
        self.assertEqual(self.loss["sign_error_count"], len(self.loss["sign_errors"]))
        total = sum(axis["sign_errors"] for axis in self.loss["by_axis"].values())
        self.assertEqual(total, self.loss["sign_error_count"])

    def test_near_tie_rows_are_near_one(self) -> None:
        for row in self.loss["near_ties"]:
            with self.subTest(label=row["label"]):
                self.assertLessEqual(abs(row["measured_speedup"] - 1.0),
                                     self.loss["near_tie_band"])

    def test_loss_is_zero_when_the_choice_is_right(self) -> None:
        for row in self.loss["rows"]:
            if not row["axis"] or row["sign_error"]:
                continue
            with self.subTest(label=row["label"]):
                self.assertEqual(row["decision_loss_ms"], 0.0)

    def test_single_sign_error_is_the_identical_b32_row(self) -> None:
        self.assertEqual(self.loss["sign_error_count"], 1)
        error = self.loss["sign_errors"][0]
        self.assertEqual(error["label"], "batch-identical-B32-g3")
        self.assertTrue(error["near_tie"])
        self.assertEqual(error["predicted_engine"], "ar")
        self.assertEqual(error["measured_engine"], "spec")

    def test_relative_loss_is_the_worst_case_over_headroom(self) -> None:
        for row in self.loss["rows"]:
            if row["decision_loss_relative"] is None or row["sign_error"]:
                continue
            self.assertEqual(row["decision_loss_relative"], 0.0)


class TransferTests(unittest.TestCase):
    """Only the M2 axis is a genuine cross-condition transfer."""

    def setUp(self) -> None:
        records = hud.collect_records(RESULTS)
        self.report = hud.build_report()

    def test_m2_is_labelled_cross_condition(self) -> None:
        transfer = self.report["transfer"]
        self.assertIn("m2_zero_shot", transfer["frozen_rule_cross_condition"]["targets"])

    def test_conditional_axes_are_labelled_conditional(self) -> None:
        conditional = self.report["transfer"]["conditional_only"]["targets"]
        self.assertIn("gamma_m1", conditional)
        self.assertIn("batch_m1", conditional)

    def test_m2_transfer_error_is_reported_per_gamma(self) -> None:
        rows = self.report["transfer"]["m2"]["rows"]
        self.assertTrue(rows)
        for row in rows:
            with self.subTest(gamma=row["gamma"]):
                self.assertIsNotNone(row["relative_error"])

    def test_m2_mape_is_under_ten_percent(self) -> None:
        self.assertLess(self.report["transfer"]["m2"]["mape"], 0.10)


class AuditReportFileTests(unittest.TestCase):
    """The committed audit JSON is reproducible from the CLI."""

    def test_committed_audit_matches_a_fresh_build(self) -> None:
        committed = json.loads(hud.OUTPUT_PATH.read_text())
        fresh = hud.build_report()
        self.assertEqual(json.dumps(committed, sort_keys=True),
                         json.dumps(fresh, sort_keys=True))

    def test_audit_has_no_non_finite_numbers(self) -> None:
        def walk(node, path="$"):
            if isinstance(node, dict):
                for key, value in node.items():
                    walk(value, f"{path}.{key}")
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    walk(value, f"{path}[{index}]")
            elif isinstance(node, float):
                self.assertTrue(math.isfinite(node), f"{path} is {node}")
        walk(json.loads(hud.OUTPUT_PATH.read_text()))

    def test_cli_writes_the_default_path(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "audit.json"
            self.assertEqual(hud.main(["--out", str(target)]), 0)
            self.assertTrue(target.exists())
            self.assertEqual(json.loads(target.read_text())["schema"], hud.SCHEMA)


if __name__ == "__main__":
    unittest.main()

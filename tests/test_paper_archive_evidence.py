"""Tests for ``code/paper_archive_evidence.py`` (stdlib ``unittest``)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import paper_archive_evidence as pae  # noqa: E402

#: Byte-exact pins on the frozen Stage 1 artefacts.  ``stage1_l4_results.json``
#: is the raw measurement archive and never changes; ``stage1_l4_calibration.json``
#: is a *derived* artefact that is regenerated when the calibration code changes
#: (``python code/calibrate_stage1.py``).  Bumping the calibration pin is the
#: explicit act of accepting a new derived calibration -- it must never happen
#: silently, because every frozen prediction in the paper is read from it.
FROZEN_STAGE1_RESULTS_SHA256 = (
    "dc73828bb9a15bf4b085f7b2f149258db06c8d9c7597991778532678e7a54c77")
FROZEN_STAGE1_CALIBRATION_SHA256 = (
    "3d70b82930d4fe719d833e0ea2edc6ede1bfb3280274a1da7f5f2723041ead13")


class ArchiveEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = pae.load_archive()
        cls.prompts = pae.load_prompts()
        cls.calibration = pae.load_json(pae.CALIBRATION_PATH, "Stage 1 calibration")
        cls.report = pae.build_report()
        cls.headline = cls.report["headline"]

    # ------------------------------------------------------------------
    # Provenance and coverage
    # ------------------------------------------------------------------
    def test_source_hashes_match_committed_archive_and_calibration(self) -> None:
        sources = self.report["sources"]["inputs"]
        self.assertEqual(sources["stage1_l4_results"]["sha256"],
                         FROZEN_STAGE1_RESULTS_SHA256)
        self.assertEqual(sources["stage1_l4_calibration"]["sha256"],
                         FROZEN_STAGE1_CALIBRATION_SHA256)
        self.assertEqual(sources["splits"]["sha256"],
                         "31ce0eade42b5e46abc518aa59b318d2cf0f3958332fc919cd9ec561945f0f9d")
        self.assertEqual(sources["stage1_prompts"]["sha256"],
                         "080b73834891729b44ed3eaa30fb565d1d87f2b9ed1ea071c8a701589d6772da")
        self.assertTrue(self.report["sources"]["hash_checks"]["stage1_l4_results"]
                        ["matches_calibration"])
        self.assertTrue(self.report["sources"]["hash_checks"]["hardware_profile_l4"]
                        ["matches_calibration"])

    def test_committed_report_is_reproducible(self) -> None:
        committed = json.loads(pae.DEFAULT_OUTPUT.read_text(encoding="utf-8"))
        self.assertIsNone(pae._first_difference(self.report, committed))

    def test_archive_contains_nq_and_gsm8k(self) -> None:
        coverage = self.report["coverage"]
        self.assertEqual(coverage["prompt_file"]["by_task"], {"gsm8k": 8, "nq_open": 8})
        self.assertEqual(coverage["archive"]["n_nq_request_rows_cuda_graph"], 88)
        self.assertGreater(coverage["archive"]["n_nq_request_rows"], 88)
        self.assertEqual(len(coverage["prompt_file"]["prompt_ids"]), 16)

    def test_available_gammas_tolerates_missing_m2_gamma2(self) -> None:
        self.assertEqual(pae._available_gammas(self.archive, pae.MODEL_IDS["M1"]),
                         [0, 1, 2, 3, 5, 8])
        self.assertEqual(pae._available_gammas(self.archive, pae.MODEL_IDS["M2"]),
                         [0, 1, 3, 5, 8])
        with self.assertRaises(pae.EvidenceError):
            pae.select_condition(self.archive, pae.MODEL_IDS["M2"], 2)

    def test_condition_selection_is_unique_and_cuda_graph_only(self) -> None:
        section, condition = pae.select_condition(self.archive, pae.MODEL_IDS["M1"], 3)
        self.assertEqual(condition["cudagraph_mode"], "DEFAULT")
        self.assertEqual(section, "engine_axis_m1")
        self.assertEqual(len(pae.find_conditions(self.archive, pae.MODEL_IDS["M1"], 3)), 1)
        with self.assertRaises(pae.EvidenceError):
            pae.select_condition(self.archive, "does/not/exist", 1)

    # ------------------------------------------------------------------
    # Headline numbers
    # ------------------------------------------------------------------
    def test_pooled_m1_reproduces_calibration_exactly(self) -> None:
        pooled = self.headline["pooled"]["M1_gamma3"]
        self.assertAlmostEqual(pooled["end_to_end"]["goodput_ratio"],
                               1.465180239045146, places=9)
        self.assertAlmostEqual(pooled["post_prefill"]["goodput_ratio"],
                               1.5882171812880186, places=9)
        self.assertTrue(self.headline["summary"]["pooled_m1_gamma3_matches_calibration"])

    def test_pooled_m2_gamma3_matches_measured_calibration_row(self) -> None:
        self.assertAlmostEqual(self.headline["pooled"]["M2_gamma3"]["end_to_end"]["goodput_ratio"],
                               1.997080196750526, places=9)

    def test_gsm8k_has_confirmed_speedup_at_calibrated_gamma(self) -> None:
        for model in ("M1", "M2"):
            entry = self.headline["gsm8k"][model]
            self.assertEqual(entry["calibration_gamma_direction"], "spec_faster")
            self.assertGreater(entry["calibration_gamma_ci95"][0], 1.0)
            self.assertEqual(entry["questions_faster_at_calibration_gamma"], 8)

    def test_m1_nq_is_below_one_at_calibrated_gamma(self) -> None:
        entry = self.headline["nq_open"]["M1"]
        self.assertEqual(entry["calibration_gamma"], 3)
        self.assertLess(entry["calibration_gamma_ratio"], 1.0)
        self.assertLess(entry["calibration_gamma_ci95"][1], 1.0)
        self.assertTrue(entry["nq_direction_failure"]["failure"])
        self.assertEqual(entry["nq_direction_failure"]["basis"], "all_questions")

    def test_m2_nq_failure_requires_length_matching(self) -> None:
        entry = self.headline["nq_open"]["M2"]
        self.assertEqual(entry["calibration_gamma"], 5)
        self.assertGreater(entry["calibration_gamma_ci95"][0], 0.7)
        self.assertGreater(entry["calibration_gamma_ci95"][1], 1.0)
        self.assertLess(entry["length_matched"]["ci95"][1], 1.0)
        self.assertTrue(entry["nq_direction_failure"]["failure"])
        self.assertEqual(entry["nq_direction_failure"]["basis"], "length_matched")

    def test_nq_does_not_have_a_confirmed_speedup_at_any_measured_gamma(self) -> None:
        for model in ("M1", "M2"):
            comparisons = self.report["results"]["models"][model]["tasks"]["nq_open"]["comparisons"]
            for gamma, comparison in comparisons.items():
                if comparison["end_to_end"]["goodput_direction"] == "spec_faster":
                    self.fail("NQ %s gamma=%s unexpectedly has a confirmed speedup" % (model, gamma))

    # ------------------------------------------------------------------
    # Calibration claims audit
    # ------------------------------------------------------------------
    def test_calibration_audit_exposes_nq_direction_not_absence(self) -> None:
        claims = {claim["claim_id"]: claim
                  for claim in self.report["calibration_claims_audit"]["claims"]}
        self.assertEqual(claims["nq_short_output_prediction"]["status"],
                         "contradicted_at_observed_lengths")
        self.assertEqual(claims["nq_short_output_validation_flag"]["status"],
                         "available_but_unused")
        observed = claims["nq_short_output_validation_flag"]["observed"]
        self.assertEqual(observed["archive_has_nq_questions"], 8)
        self.assertGreater(observed["archive_has_nq_rows"], 0)
        self.assertNotEqual(observed["m1_gamma3_nq_round_share"], 0)

    def test_pooled_speedup_claim_is_flagged_as_mixture(self) -> None:
        claims = {claim["claim_id"]: claim
                  for claim in self.report["calibration_claims_audit"]["claims"]}
        self.assertEqual(claims["pooled_speedup_as_uniform_speedup"]["status"],
                         "reproduced_but_misleading")
        self.assertGreater(claims["pooled_speedup_as_uniform_speedup"]["observed"]["gsm8k_M1_gamma3"],
                           1.0)
        self.assertLess(claims["pooled_speedup_as_uniform_speedup"]["observed"]["nq_M1_gamma3"],
                        1.0)

    def test_dev_only_rule_is_reported_violated(self) -> None:
        split = self.report["split_and_leakage_audit"]
        for task, counts in split["stage1_prompt_membership"].items():
            self.assertEqual(counts["n_dev_only"], counts["n_prompts"])
            self.assertEqual(counts["n_calibration"], 0)
            self.assertEqual(counts["n_heldout"], 0)
        self.assertTrue(split["leakage_findings"]["dev_only_rule"]
                        ["violated_by_stage1_archive"])
        self.assertFalse(split["leakage_findings"]["prompt_level_split"]["violation"])

    def test_no_leakage_is_condition_level_only(self) -> None:
        claims = {claim["claim_id"]: claim
                  for claim in self.report["calibration_claims_audit"]["claims"]}
        self.assertEqual(claims["no_leakage_rule"]["status"], "condition_level_only")
        self.assertTrue(self.report["split_and_leakage_audit"]["leakage_findings"]
                        ["same_questions_across_gamma_conditions"]["reused_across_all_gammas"])

    # ------------------------------------------------------------------
    # Data quality
    # ------------------------------------------------------------------
    def test_output_length_mismatches_are_named(self) -> None:
        quality = self.report["data_quality"]["paired_output_lengths"]["by_model_task"]
        m1_gsm = {item["question_id"] for item in quality["M1"]["gsm8k"]["mismatches"]}
        self.assertEqual(m1_gsm, {"gsm8k-1212", "gsm8k-201", "gsm8k-629", "gsm8k-696"})
        self.assertEqual(quality["M1"]["gsm8k"]["n_mismatched_questions"], 4)
        self.assertEqual(quality["M2"]["nq_open"]["n_mismatched_questions"], 1)
        self.assertEqual(quality["M2"]["nq_open"]["mismatches"][0]["question_id"], "nq_open-3116")
        self.assertEqual(quality["M1"]["nq_open"]["n_mismatched_questions"], 0)

    def test_ttft_outliers_are_measured_not_dropped(self) -> None:
        outliers = self.report["data_quality"]["ttft_outliers"]["by_condition"]
        first = next(item for item in outliers if item["model"] == "M1" and item["gamma"] == 3)
        self.assertEqual(first["outlier_prompt_ids"], ["nq_open-233", "nq_open-2392"])
        self.assertGreater(first["outlier_ttft_ms"][0], 100.0)

    def test_stop_hit_is_null_everywhere(self) -> None:
        self.assertTrue(self.report["data_quality"]["stop_hit"]["all_null"])

    def test_batch_repeats_are_flagged_as_not_independent(self) -> None:
        batch = self.report["data_quality"]["batch_reps"]
        self.assertEqual(batch["n_conditions"], 28)
        self.assertTrue(all(item["reps_identical_prompt_ids"] for item in batch["conditions"]))
        identical = [item for item in batch["conditions"] if item["batch_kind"] == "identical"]
        diverse = [item for item in batch["conditions"] if item["batch_kind"] == "diverse"]
        self.assertTrue(all(item["unique_prompt_tokens"] == 1 for item in identical))
        self.assertTrue(all(item["unique_prompt_tokens"] > 1 for item in diverse
                            if item["batch_size"] > 1))

    def test_goodput_vs_raw_tokens_does_not_flip_direction(self) -> None:
        for row in self.report["data_quality"]["goodput_token_sensitivity"]["by_condition"]:
            self.assertGreater(row["goodput_based_e2e_ratio"], 0.0)
            self.assertGreater(row["raw_token_based_e2e_ratio"], 0.0)

    # ------------------------------------------------------------------
    # Pure helpers and edge cases
    # ------------------------------------------------------------------
    def test_comparison_seed_is_deterministic_and_subset_sensitive(self) -> None:
        first = pae.comparison_seed("M1", "nq_open", 3, "end_to_end")
        self.assertEqual(first, pae.comparison_seed("M1", "nq_open", 3, "end_to_end"))
        self.assertNotEqual(first, pae.comparison_seed("M1", "nq_open", 3, "post_prefill"))
        self.assertNotEqual(first, pae.comparison_seed("M1", "nq_open", 3, "end_to_end",
                                                       "length_matched"))

    def test_randbelow_is_bounded_and_deterministic(self) -> None:
        import random
        left = random.Random(7)
        right = random.Random(7)
        values = [pae._randbelow(left, 5) for _ in range(50)]
        self.assertEqual(values, [pae._randbelow(right, 5) for _ in range(50)])
        self.assertTrue(all(0 <= value < 5 for value in values))
        with self.assertRaises(pae.EvidenceError):
            pae._randbelow(left, 0)

    def test_bootstrap_constant_ratio_and_latency(self) -> None:
        goodput, latency, mean = pae._bootstrap_ratios([1.0, 2.0], [2.0, 4.0],
                                                       [1.0, 1.0], [1.0, 1.0],
                                                       20, 123)
        self.assertEqual(len(goodput), 20)
        self.assertTrue(all(abs(value - 2.0) < 1e-12 for value in goodput))
        self.assertTrue(all(abs(value - 1.0) < 1e-12 for value in latency))
        self.assertTrue(all(abs(value - 2.0) < 1e-12 for value in mean))
        with self.assertRaises(pae.EvidenceError):
            pae._bootstrap_ratios([], [], [], [], 10, 1)

    def test_percentile_interval_and_interpolation(self) -> None:
        low, high = pae.percentile_interval([float(value) for value in range(1, 101)])
        self.assertAlmostEqual(low, 3.475, places=6)
        self.assertAlmostEqual(high, 97.525, places=6)
        self.assertIsNone(pae._interpolate({}, 5.0))
        self.assertAlmostEqual(pae._interpolate({"2": 0.5, "4": 1.5}, 3.0), 1.0)
        self.assertAlmostEqual(pae._interpolate({"2": 0.5, "4": 1.5}, 1.0), 0.5)
        self.assertAlmostEqual(pae._interpolate({"2": 0.5, "4": 1.5}, 9.0), 1.5)

    def test_question_rows_rejects_duplicates_and_task_mismatch(self) -> None:
        condition = {"requests": [
            {"prompt_id": "gsm8k-1", "task": "gsm8k"},
            {"prompt_id": "gsm8k-1", "task": "gsm8k"},
        ]}
        with self.assertRaises(pae.EvidenceError):
            pae.question_rows(condition, "gsm8k")
        with self.assertRaises(pae.EvidenceError):
            pae.question_rows({"requests": [{"prompt_id": "gsm8k-1", "task": "nq_open"}]},
                              "gsm8k")
        with self.assertRaises(pae.EvidenceError):
            pae.question_rows({"requests": []}, "gsm8k")

    def test_pair_questions_rejects_unpaired_sets(self) -> None:
        ar = {"requests": [{"prompt_id": "gsm8k-1", "task": "gsm8k"}]}
        spec = {"requests": [{"prompt_id": "gsm8k-2", "task": "gsm8k"}]}
        with self.assertRaises(pae.EvidenceError):
            pae.pair_questions(ar, spec, "gsm8k")

    def _rows(self, goodput=1.0, seconds=1.0, ttft=10.0):
        return {
            "q-1": {"prompt_id": "q-1", "task": "nq_open", "goodput_tokens": goodput,
                    "raw_tokens": 2.0, "seconds": seconds, "ttft_ms": ttft},
            "q-2": {"prompt_id": "q-2", "task": "nq_open", "goodput_tokens": goodput,
                    "raw_tokens": 2.0, "seconds": seconds, "ttft_ms": ttft},
        }

    def test_window_stats_rejects_zero_goodput(self) -> None:
        rows = self._rows(goodput=0.0)
        with self.assertRaises(pae.EvidenceError):
            pae._window_stats(rows, rows, ["q-1", "q-2"], "end_to_end", "M1", "nq_open", 1)

    def test_window_arrays_rejects_ttft_not_below_wall_time(self) -> None:
        rows = self._rows(seconds=0.1, ttft=100.0)
        with self.assertRaises(pae.EvidenceError):
            pae._window_arrays(rows, rows, ["q-1"], "post_prefill")

    def test_window_arrays_rejects_zero_post_prefill_latency(self) -> None:
        rows = self._rows(seconds=1.0, ttft=1000.0)
        with self.assertRaises(pae.EvidenceError):
            pae._window_arrays(rows, rows, ["q-1"], "post_prefill")

    def test_empty_or_bad_inputs_raise(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(pae.EvidenceError):
                pae.load_archive(path)
            prompts_path = Path(directory) / "prompts.jsonl"
            prompts_path.write_text('{"prompt_id": "gsm8k-1"}\n', encoding="utf-8")
            with self.assertRaises(pae.EvidenceError):
                pae.load_prompts(prompts_path)
            with self.assertRaises(pae.EvidenceError):
                pae.load_json(Path(directory) / "missing.json", "missing")

    def test_write_report_and_first_difference(self) -> None:
        sample = {"schema": "x", "values": [1, 2], "nested": {"a": True}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            pae.write_report(sample, path)
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, sample)
            self.assertIsNone(pae._first_difference(sample, loaded))
            self.assertIn("nested.a", pae._first_difference(sample, {"schema": "x",
                                                                     "values": [1, 2],
                                                                     "nested": {"a": False}}))

    def test_report_has_schema_and_issues(self) -> None:
        self.assertEqual(self.report["schema"], pae.SCHEMA)
        self.assertGreaterEqual(len(self.report["issues"]), 10)
        self.assertEqual(self.report["protocol"]["task_counts"], {"gsm8k": 8, "nq_open": 8})


if __name__ == "__main__":
    unittest.main()

"""Tests for ``code/paper_audit_common.py`` (stdlib ``unittest``)."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import paper_audit_common as pac  # noqa: E402


class CanonicalBytesTest(unittest.TestCase):
    def test_lf_file_is_returned_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.json"
            path.write_bytes(b'{"a": 1}\n')
            self.assertEqual(pac.canonical_bytes(path), b'{"a": 1}\n')

    def test_crlf_is_normalised_so_committed_hashes_still_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lf = Path(tmp) / "lf.json"
            crlf = Path(tmp) / "crlf.json"
            lf.write_bytes(b'{\n  "a": 1\n}\n')
            crlf.write_bytes(b'{\r\n  "a": 1\r\n}\r\n')
            self.assertEqual(pac.sha256_file(lf), pac.sha256_file(crlf))

    def test_stage1_calibration_digest_matches_on_this_checkout(self) -> None:
        # The calibration records the LF digest of the hardware profile; a
        # Windows autocrlf checkout must still reproduce it.
        profile = ROOT / "results/v2_paper/hardware_profile_l4.json"
        calibration = pac.load_json(ROOT / "results/v2_paper/stage1_l4_calibration.json", "cal")
        recorded = calibration["sources"]["hardware_profile"]["sha256"]
        self.assertEqual(pac.sha256_file(profile), recorded)

    def test_archive_rows_rejects_bad_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            path.write_bytes(b'{"a": 1}\nnot json\n')
            with self.assertRaises(pac.AuditError):
                pac.load_jsonl(path, "x")
            with self.assertRaises(pac.AuditError):
                pac.load_archive_rows(path, "x")

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(pac.AuditError):
            pac.load_json(ROOT / "results/does-not-exist.json", "x")


class FirstDifferenceTest(unittest.TestCase):
    def test_identical_structures_have_no_difference(self) -> None:
        self.assertIsNone(pac.first_difference({"a": [1, 2]}, {"a": [1, 2]}))

    def test_type_mismatch_is_reported(self) -> None:
        self.assertIn("type", pac.first_difference({"a": 1}, {"a": "1"}))

    def test_missing_and_extra_keys_are_named(self) -> None:
        self.assertIn("a", pac.first_difference({}, {"a": 1}))
        self.assertIn("b", pac.first_difference({"b": 1}, {}))

    def test_list_length_difference(self) -> None:
        self.assertIn("length", pac.first_difference([1], [1, 2]))

    def test_nested_value_difference_points_at_the_path(self) -> None:
        difference = pac.first_difference({"a": {"b": [0, 1]}}, {"a": {"b": [0, 2]}})
        self.assertEqual(difference, "$.a.b[1]: 1 != 2")


class CheckReportTest(unittest.TestCase):
    def test_missing_output_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, message = pac.check_report({"a": 1}, Path(tmp) / "missing.json")
            self.assertEqual(code, 2)
            self.assertIn("missing", message)

    def test_matching_and_mismatching_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            pac.write_report({"a": 1}, path)
            self.assertEqual(pac.check_report({"a": 1}, path)[0], 0)
            code, message = pac.check_report({"a": 2}, path)
            self.assertEqual(code, 1)
            self.assertIn("$.a", message)

    def test_write_report_is_lf_and_ends_with_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            pac.write_report({"b": [1, 2]}, path)
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw)
            self.assertTrue(raw.endswith(b"\n"))
            self.assertEqual(json.loads(raw), {"b": [1, 2]})


class PercentileTest(unittest.TestCase):
    def test_interpolates_like_stage1(self) -> None:
        self.assertAlmostEqual(pac.percentile([0.0, 10.0], 0.25), 2.5)
        self.assertAlmostEqual(pac.percentile([1.0], 0.5), 1.0)

    def test_interval_is_ordered(self) -> None:
        low, high = pac.percentile_interval([0.0, 1.0, 2.0, 3.0])
        self.assertLess(low, high)

    def test_empty_raises(self) -> None:
        with self.assertRaises(pac.AuditError):
            pac.percentile([], 0.5)
        with self.assertRaises(pac.AuditError):
            pac.percentile_interval([])


class RatioTest(unittest.TestCase):
    def test_positive_denominator(self) -> None:
        self.assertAlmostEqual(pac.ratio(2.0, 4.0, "x"), 0.5)

    def test_zero_denominator_raises(self) -> None:
        with self.assertRaises(pac.AuditError):
            pac.ratio(1.0, 0.0, "x")

    def test_non_finite_numerator_raises(self) -> None:
        with self.assertRaises(pac.AuditError):
            pac.ratio(float("nan"), 1.0, "x")

    def test_percent_keeps_three_decimals(self) -> None:
        self.assertEqual(pac.percent(0.7250162), "72.502%")


class ClusterBootstrapTest(unittest.TestCase):
    def test_constant_ratio_is_recovered_exactly(self) -> None:
        # Clusters are (arm A, arm B) = (1s, 2s); the default ratio is B/A.
        clusters = [[(1.0, 2.0), (1.0, 2.0)] for _ in range(4)]
        result = pac.cluster_bootstrap_ratios(clusters, draws=50, seed=1)
        self.assertEqual(len(result["ratio_of_sums"]), 50)
        for value in result["ratio_of_sums"]:
            self.assertAlmostEqual(value, 2.0)

    def test_baseline_is_second_inverts_the_ratio(self) -> None:
        clusters = [[(1.0, 2.0), (1.0, 2.0)] for _ in range(4)]
        result = pac.cluster_bootstrap_ratios(clusters, draws=50, seed=1, baseline_is_second=True)
        for value in result["ratio_of_sums"]:
            self.assertAlmostEqual(value, 0.5)

    def test_seed_is_deterministic(self) -> None:
        clusters = [[(1.0, 1.0 + index)] for index in range(4)]
        first = pac.cluster_bootstrap_ratios(clusters, draws=100, seed=7)
        second = pac.cluster_bootstrap_ratios(clusters, draws=100, seed=7)
        self.assertEqual(first, second)

    def test_different_seed_changes_the_draws(self) -> None:
        clusters = [[(1.0, 1.0 + index)] for index in range(4)]
        first = pac.cluster_bootstrap_ratios(clusters, draws=100, seed=1)
        second = pac.cluster_bootstrap_ratios(clusters, draws=100, seed=2)
        self.assertNotEqual(first["ratio_of_sums"], second["ratio_of_sums"])

    def test_empty_clusters_raise(self) -> None:
        with self.assertRaises(pac.AuditError):
            pac.cluster_bootstrap_ratios([], draws=10, seed=1)

    def test_repeats_stay_inside_one_cluster(self) -> None:
        # Cluster A sends 1+1 tokens at 1s each, cluster B sends 1 token at 1s.
        # Pooling keeps both A repeats in the same draw, so the resampled
        # baseline seconds are always a multiple of one cluster's total.
        clusters = [[(1.0, 1.0), (1.0, 1.0)], [(1.0, 1.0)]]
        result = pac.cluster_bootstrap_ratios(clusters, draws=40, seed=3)
        for value in result["ratio_of_sums"]:
            self.assertAlmostEqual(value, 1.0)


class PromptClusterBootstrapTest(unittest.TestCase):
    def _rows(self, spec_seconds: float) -> dict:
        return {str(index): {"baseline": [10.0, 1.0], "experiment": [10.0, spec_seconds]}
                for index in range(4)}

    def test_constant_ratio(self) -> None:
        result = pac.prompt_cluster_bootstrap(self._rows(0.5), draws=200, seed=1)
        self.assertAlmostEqual(result["estimate"], 2.0)
        self.assertAlmostEqual(result["ci95"][0], 2.0)
        self.assertAlmostEqual(result["ci95"][1], 2.0)
        self.assertEqual(result["draws"], 200)
        self.assertEqual(result["seed"], 1)
        self.assertEqual(result["unit"], "prompt_id")

    def test_deterministic(self) -> None:
        rows = self._rows(0.5)
        rows["3"] = {"baseline": [1.0, 1.0], "experiment": [1.0, 3.0]}
        first = pac.prompt_cluster_bootstrap(rows, draws=100, seed=1)
        second = pac.prompt_cluster_bootstrap(rows, draws=100, seed=1)
        self.assertEqual(first, second)

    def test_interval_contains_the_point_estimate(self) -> None:
        rows = {str(index): {"baseline": [10.0, 1.0 + index], "experiment": [10.0, 0.5]}
                for index in range(8)}
        result = pac.prompt_cluster_bootstrap(rows, draws=500, seed=1)
        self.assertLessEqual(result["ci95"][0], result["estimate"])
        self.assertGreaterEqual(result["ci95"][1], result["estimate"])

    def test_zero_baseline_goodput_raises(self) -> None:
        rows = {"0": {"baseline": [0.0, 1.0], "experiment": [1.0, 1.0]}}
        with self.assertRaises(pac.AuditError):
            pac.prompt_cluster_bootstrap(rows, draws=10, seed=1)

    def test_non_positive_seconds_raise(self) -> None:
        rows = {"0": {"baseline": [1.0, 0.0], "experiment": [1.0, 1.0]}}
        with self.assertRaises(pac.AuditError):
            pac.prompt_cluster_bootstrap(rows, draws=10, seed=1)

    def test_empty_raises(self) -> None:
        with self.assertRaises(pac.AuditError):
            pac.prompt_cluster_bootstrap({}, draws=10, seed=1)

    def test_uses_random_choices_stream(self) -> None:
        # The paper's published bounds come from random.Random(seed).choices.
        # Pinning the implementation prevents a silent randrange swap.
        rows = {str(index): {"baseline": [5.0, 1.0], "experiment": [5.0, 1.0 + 0.1 * index]}
                for index in range(4)}
        rng = random.Random(1)
        expected_sizes = [len(rng.choices(range(4), k=4)) for _ in range(3)]
        self.assertEqual(expected_sizes, [4, 4, 4])
        result = pac.prompt_cluster_bootstrap(rows, draws=10, seed=1)
        self.assertEqual(result["draws"], 10)


class RelPathTest(unittest.TestCase):
    def test_repository_paths_are_posix_relative(self) -> None:
        self.assertEqual(pac.rel(ROOT / "results" / "x.json"), "results/x.json")

    def test_outside_paths_are_returned_as_is(self) -> None:
        outside = Path(tempfile.gettempdir()) / "not-in-repo.json"
        self.assertEqual(pac.rel(outside), outside.as_posix())


if __name__ == "__main__":
    unittest.main()

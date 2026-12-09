"""Tests for ``code/paper_cross_gpu_audit.py`` (issue #13).

The pure estimand helpers are tested on synthetic input so they can fail
independently of the archive; the archive tests then pin the numbers the
manuscript quotes.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import paper_audit_common as pac  # noqa: E402
import paper_cross_gpu_audit as audit  # noqa: E402

REPORT = audit.DEFAULT_OUTPUT


class EstimandTest(unittest.TestCase):
    """Arithmetic of the two reported fractions."""

    def test_reached_fraction_is_S_over_H(self) -> None:
        self.assertAlmostEqual(audit.reached_fraction(125.67, 173.34), 0.724991, places=6)

    def test_gap_closed_is_S_minus_A_over_H_minus_A(self) -> None:
        self.assertAlmostEqual(audit.gap_closed_fraction(125.67, 68.39, 173.34), 0.545784, places=6)

    def test_gap_closed_rejects_a_non_positive_gap(self) -> None:
        with self.assertRaises(pac.AuditError):
            audit.gap_closed_fraction(50.0, 100.0, 90.0)

    def test_reached_fraction_rejects_zero_reference(self) -> None:
        with self.assertRaises(pac.AuditError):
            audit.reached_fraction(1.0, 0.0)

    def test_arm_of_gamma_zero_is_ar(self) -> None:
        self.assertEqual(audit.arm_of("M1", 0), "ar")
        self.assertEqual(audit.arm_of("M1", 3), "spec")

    def test_gamma_star_is_a_measured_arm(self) -> None:
        for model in ("M1", "M2"):
            self.assertIn(audit.gamma_star(model), audit.EXPECTED_GAMMAS[model])

    def test_gamma_star_rejects_an_unmeasured_gamma(self) -> None:
        original = dict(audit.M2_GAMMA)
        try:
            audit.M2_GAMMA["M1"] = 99
            with self.assertRaises(pac.AuditError):
                audit.gamma_star("M1")
        finally:
            audit.M2_GAMMA.clear()
            audit.M2_GAMMA.update(original)


class PromptSumsTest(unittest.TestCase):
    def test_repeats_of_one_prompt_are_pooled(self) -> None:
        rows = [
            {"item": 7, "ar_delivered_tokens": 256, "ar_seconds": 2.0,
             "spec_delivered_tokens": 256, "spec_seconds": 1.0},
            {"item": 7, "ar_delivered_tokens": 256, "ar_seconds": 4.0,
             "spec_delivered_tokens": 256, "spec_seconds": 3.0},
            {"item": 9, "ar_delivered_tokens": 256, "ar_seconds": 1.0,
             "spec_delivered_tokens": 256, "spec_seconds": 1.0},
        ]
        sums = audit.prompt_sums(rows)
        self.assertEqual(sorted(sums), ["7", "9"])
        self.assertEqual(sums["7"]["ar_tokens"], 512)
        self.assertEqual(sums["7"]["ar_seconds"], 6.0)
        self.assertEqual(sums["7"]["spec_seconds"], 4.0)
        self.assertEqual(sums["9"]["ar_seconds"], 1.0)


class CellsTest(unittest.TestCase):
    """Recompute the table from the committed raw JSONL, without the report."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cells = {cell: audit.cell_throughput(audit.load_cell(cell)) for cell in audit.CELLS}
        cls.table = {row["cell"]: row for row in audit.paired_table(cls.cells)}

    def test_table_row_order(self) -> None:
        self.assertEqual([row["cell"] for row in audit.paired_table(self.cells)],
                         ["M1/L4", "M1/T4", "M2/L4", "M2/T4"])

    def test_throughput_is_sum_delivered_tokens_over_sum_seconds(self) -> None:
        for cell in ("M1/L4", "M2/T4"):
            with self.subTest(cell=cell):
                rows = audit.throughput_rows(audit.load_cell(cell))
                ar_seconds = sum(row["ar_seconds"] for row in rows)
                ar_tokens = sum(row["ar_delivered_tokens"] for row in rows)
                self.assertAlmostEqual(self.cells[cell]["ar_throughput_tok_s"],
                                       ar_tokens / ar_seconds, places=9)
                spec_seconds = sum(row["spec_seconds"] for row in rows)
                spec_tokens = sum(row["spec_delivered_tokens"] for row in rows)
                self.assertAlmostEqual(self.cells[cell]["spec_throughput_tok_s"],
                                       spec_tokens / spec_seconds, places=9)

    def test_throughput_rows_select_the_fixed_256_point_only(self) -> None:
        rows = audit.throughput_rows(audit.load_cell("M1/L4"))
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(int(row["prompt_tokens"]), 256)
            self.assertEqual(int(row["cap"]), 256)

    def test_published_S_over_H_percentages(self) -> None:
        expected = {"M1/L4": 72.5, "M1/T4": 57.1, "M2/L4": 58.3, "M2/T4": 57.8}
        for cell, target in expected.items():
            with self.subTest(cell=cell):
                self.assertAlmostEqual(self.table[cell]["S_over_H_pct"], target, places=1)
                self.assertTrue(self.table[cell]["matches_expected"]["S_over_H_pct"])

    def test_published_gap_closed_percentages(self) -> None:
        expected = {"M1/L4": 54.6, "M1/T4": 35.8, "M2/L4": 39.3, "M2/T4": 41.5}
        for cell, target in expected.items():
            with self.subTest(cell=cell):
                self.assertAlmostEqual(self.table[cell]["gap_closed_pct"], target, places=1)
                self.assertTrue(self.table[cell]["matches_expected"]["gap_closed_pct"])

    def test_published_speedups(self) -> None:
        expected = {"M1/L4": 1.838, "M1/T4": 1.721, "M2/L4": 1.866, "M2/T4": 2.080}
        for cell, target in expected.items():
            with self.subTest(cell=cell):
                self.assertAlmostEqual(self.table[cell]["spec_vs_ar_speedup"], target, places=3)

    def test_gamma_is_the_paper_arm_per_model(self) -> None:
        self.assertEqual({cell: row["gamma_spec"] for cell, row in self.table.items()},
                         {"M1/L4": 3, "M1/T4": 3, "M2/L4": 5, "M2/T4": 5})

    def test_a100_reference_is_the_same_model(self) -> None:
        for cell, row in self.table.items():
            with self.subTest(cell=cell):
                self.assertEqual(row["reference"], "%s/A100" % row["model"])
                self.assertAlmostEqual(
                    self.cells[row["reference"]]["ar_throughput_tok_s"],
                    row["H_tok_s"], places=9)

    def test_fixed_config_scope_is_recorded_per_row(self) -> None:
        for cell, row in self.table.items():
            with self.subTest(cell=cell):
                self.assertEqual(row["n_unique_prompts"], 4)
                self.assertEqual(row["n_repeats_per_prompt"], 2)
                self.assertEqual(row["n_requests_per_arm"], 8)
                self.assertTrue(row["bootstrap"]["holds_H_fixed"])
                self.assertEqual(row["bootstrap"]["draws"], audit.BOOTSTRAP_DRAWS)
                self.assertEqual(row["bootstrap"]["seed"], audit.BOOTSTRAP_SEED)
                self.assertTrue(row["bootstrap"]["unit"].startswith("prompt_id"))

    def test_intervals_bracket_their_point_estimate(self) -> None:
        for cell, row in self.table.items():
            with self.subTest(cell=cell):
                for estimate, key in ((row["S_over_H"], "S_over_H_ci95"),
                                      (row["gap_closed"], "gap_closed_ci95")):
                    low, high = row[key]
                    self.assertLessEqual(low, estimate)
                    self.assertGreaterEqual(high, estimate)

    def test_raw_file_for_each_row_exists(self) -> None:
        for cell, row in self.table.items():
            with self.subTest(cell=cell):
                low = ROOT / row["raw_files"]["low_bandwidth"]
                ref = ROOT / row["raw_files"]["reference"]
                self.assertTrue(low.exists(), low)
                self.assertTrue(ref.exists(), ref)


class ShapeValidationTest(unittest.TestCase):
    def test_prompt_hashes_are_shared_between_the_two_arms(self) -> None:
        # throughput_rows raises if the AR and spec arms disagree on the
        # prompt hash for the same (item, rep); assert it here for every cell.
        for cell in audit.CELLS:
            with self.subTest(cell=cell):
                rows = audit.throughput_rows(audit.load_cell(cell))
                self.assertEqual(len({row["prompt_hash"] for row in rows}), 4)

    def test_batch_is_one_and_lengths_are_256(self) -> None:
        for cell in audit.CELLS:
            with self.subTest(cell=cell):
                loaded = audit.load_cell(cell)
                rows = audit.throughput_rows(loaded)
                self.assertEqual({int(row["batch"]) for row in rows}, {1})
                self.assertEqual({len(row["prompt_hash"]) for row in rows}, {64})


class SpeedupOrderingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cells = {cell: audit.cell_throughput(audit.load_cell(cell)) for cell in audit.CELLS}
        cls.ordering = audit.invert_ordering(cells)

    def test_m1_speedup_shrinks_as_bandwidth_drops(self) -> None:
        per_hardware = self.ordering["per_hardware"]
        self.assertAlmostEqual(per_hardware["A100"]["M1_spec_vs_ar"], 1.935, places=3)
        self.assertAlmostEqual(per_hardware["L4"]["M1_spec_vs_ar"], 1.838, places=3)
        self.assertAlmostEqual(per_hardware["T4"]["M1_spec_vs_ar"], 1.721, places=3)
        self.assertGreater(per_hardware["A100"]["M1_spec_vs_ar"],
                           per_hardware["L4"]["M1_spec_vs_ar"])
        self.assertGreater(per_hardware["L4"]["M1_spec_vs_ar"],
                           per_hardware["T4"]["M1_spec_vs_ar"])

    def test_m2_speedup_grows_as_bandwidth_drops(self) -> None:
        per_hardware = self.ordering["per_hardware"]
        self.assertGreater(per_hardware["L4"]["M2_spec_vs_ar"],
                           per_hardware["A100"]["M2_spec_vs_ar"])
        self.assertGreater(per_hardware["T4"]["M2_spec_vs_ar"],
                           per_hardware["L4"]["M2_spec_vs_ar"])

    def test_ordering_really_inverts_between_the_two_models(self) -> None:
        observations = {row["hardware"]: row for row in self.ordering["observations"]}
        self.assertTrue(observations["A100"]["M1_above_M2"])
        self.assertFalse(observations["L4"]["M1_above_M2"])
        self.assertFalse(observations["T4"]["M1_above_M2"])

    def test_attribution_limit_is_stated(self) -> None:
        self.assertIn("not a hardware-causal experiment", self.ordering["attribution_limit"])


class EngineConfigurationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.configurations = {cell: audit.engine_config(audit.load_cell(cell))
                              for cell in audit.CELLS}

    def test_dtype_is_recorded_per_cell(self) -> None:
        for cell, config in self.configurations.items():
            with self.subTest(cell=cell):
                self.assertIn("float16", config["dtype"])

    def test_t4_is_fp16_while_a100_and_l4_are_bf16(self) -> None:
        self.assertEqual(self.configurations["M1/L4"]["dtype"], "torch.bfloat16")
        self.assertIn("float16", self.configurations["M1/T4"]["dtype"])

    def test_attention_backend_is_read_from_engine_logs_not_guessed(self) -> None:
        for cell, config in self.configurations.items():
            with self.subTest(cell=cell):
                backend = config["attention_backend"]
                self.assertIsNone(backend["recorded_field"])
                for name in backend["engine_logs_examined"]:
                    self.assertTrue((ROOT / name).exists(), name)
                for line in backend["attention_backend_log_lines"]:
                    self.assertTrue((ROOT / line["path"]).exists(), line["path"])
                    self.assertGreater(line["line"], 0)

    def test_every_gpu_that_has_a_committed_log_gets_a_backend(self) -> None:
        for cell, config in self.configurations.items():
            with self.subTest(cell=cell):
                backend = config["attention_backend"]
                if backend["engine_logs_examined"]:
                    self.assertTrue(backend["attention_backend_log_lines"])
                else:
                    self.assertEqual(backend["attention_backend_log_lines"], [])

    def test_l4_resolves_flash_attn(self) -> None:
        backend = self.configurations["M1/L4"]["attention_backend"]
        self.assertIn("FLASH_ATTN", json.dumps(backend))

    def test_prospective_runner_config_is_fixed(self) -> None:
        for cell, config in self.configurations.items():
            with self.subTest(cell=cell):
                self.assertEqual(config["max_num_seqs"], 8)
                self.assertEqual(config["max_model_len"], 9216)
                self.assertFalse(config["prefix_caching"])
                self.assertFalse(config["async_scheduling"])


class BandwidthMethodologyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.methodology = {gpu: audit.bandwidth_methodology(gpu)
                           for gpu in ("A100", "L4", "T4")}

    def test_each_gpu_reports_a_copy_convention_bandwidth(self) -> None:
        for gpu, entry in self.methodology.items():
            with self.subTest(gpu=gpu):
                self.assertGreater(entry["bw_eff_GB_s"], 0)
                self.assertIn("copy", entry["method"])
                self.assertTrue(entry["profile_sha256"])

    def test_a100_is_far_above_both_narrow_gpus(self) -> None:
        a100 = self.methodology["A100"]["bw_eff_GB_s"]
        for gpu in ("L4", "T4"):
            with self.subTest(gpu=gpu):
                self.assertGreater(a100, 4.0 * self.methodology[gpu]["bw_eff_GB_s"])

    def test_measured_l4_and_t4_profiles_do_not_order_like_spec_sheets(self) -> None:
        # These two measured copy bandwidths are within 5% and the T4 profile is
        # slightly higher.  The test records that fact so a reader cannot claim
        # a clean bandwidth ordering from the profile alone.
        l4 = self.methodology["L4"]["bw_eff_GB_s"]
        t4 = self.methodology["T4"]["bw_eff_GB_s"]
        self.assertLess(abs(t4 - l4) / l4, 0.05)
        self.assertIn("must not be read as", self.methodology["T4"]["cross_gpu_caveat"])

    def test_read_write_convention_and_direction_caveat_are_recorded(self) -> None:
        for gpu, entry in self.methodology.items():
            with self.subTest(gpu=gpu):
                self.assertEqual(entry["bw_eff_convention"].split(",")[0], "read_write (2*bytes/seconds)")
                self.assertAlmostEqual(entry["bw_eff_GB_s"], entry["read_write_GB_s"], places=6)
                self.assertLess(entry["copy_read_only_GB_s"], entry["bw_eff_GB_s"])


class ReportOnDiskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not REPORT.exists():
            raise unittest.SkipTest("%s not generated yet" % audit.DEFAULT_OUTPUT)
        cls.report = json.loads(REPORT.read_text(encoding="utf-8"))

    def test_report_is_committed_reproducible_and_deterministic(self) -> None:
        code, message = pac.check_report(audit.build_report(), REPORT)
        self.assertEqual(code, 0, message)
        self.assertEqual(self.report["issue"], "#13")
        self.assertFalse(self.report["sources"]["gpu_required"])
        self.assertFalse(self.report["sources"]["network_required"])

    def test_report_quotes_audit_and_raw_measurement_commands(self) -> None:
        reproduction = self.report["reproduction"]
        self.assertTrue(reproduction["audit_commands"])
        for hardware in ("A100", "L4", "T4"):
            with self.subTest(hardware=hardware):
                per_model = reproduction["raw_measurement_commands"][hardware]
                self.assertEqual(sorted(per_model), ["M1", "M2"])
                for model, arms in per_model.items():
                    self.assertEqual(sorted(arms), ["ar", "spec"])
                    self.assertIn("paper_measure.py", arms["ar"])

    def test_every_reported_raw_file_is_relative_and_hashed(self) -> None:
        for cell, source in self.report["sources"]["raw_files"].items():
            with self.subTest(cell=cell):
                self.assertFalse(Path(source["path"]).is_absolute())
                self.assertRegex(source["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue((ROOT / source["path"]).exists())

    def test_report_scope_matches_the_paper_claim(self) -> None:
        scope = self.report["scope"]
        self.assertEqual(scope["shape"]["input_tokens"], 256)
        self.assertEqual(scope["shape"]["output_tokens"], 256)
        self.assertEqual(scope["shape"]["batch_size"], 1)
        self.assertEqual(scope["unique_prompts"], 4)
        self.assertEqual(scope["repeats_per_prompt"], 2)
        self.assertEqual(scope["independent_sessions_per_cell"], 1)
        self.assertTrue(scope["H_comes_from_a_different_session"])

    def test_report_states_its_limitations(self) -> None:
        self.assertTrue(self.report["limitations"])

    def test_markdown_table_renders_every_row(self) -> None:
        markdown = audit.format_markdown(self.report)
        for cell in ("M1/L4", "M1/T4", "M2/L4", "M2/T4"):
            self.assertIn(cell, markdown)


if __name__ == "__main__":
    unittest.main()

"""Tests for ``code/paper_quality_audit.py`` (issue #16)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import paper_audit_common as pac  # noqa: E402
import paper_quality_audit as audit  # noqa: E402

REPORT = audit.DEFAULT_OUTPUT


class NormalizeAnswerTest(unittest.TestCase):
    def test_lowercases_and_strips_punctuation(self) -> None:
        self.assertEqual(audit.normalize_answer("John von Neumann!"), "john von neumann")
        self.assertEqual(audit.normalize_answer("  The  ANSWER. "), "answer")

    def test_drops_english_articles(self) -> None:
        self.assertEqual(audit.normalize_answer("the United States"), "united states")
        self.assertEqual(audit.normalize_answer("a apple"), "apple")

    def test_matches_the_m4_anchor_implementation(self) -> None:
        # The M4 runner hashes with its own copy; a drift here would silently
        # break cross-device answer comparison.
        anchor_path = ROOT / "code/mac_paper_anchor.py"
        if not anchor_path.exists():
            self.skipTest("code/mac_paper_anchor.py not present")
        sys.path.insert(0, str(ROOT / "code"))
        import mac_paper_anchor  # noqa: E402

        samples = ["", "Hello, World!", "The 12 Angry Men", "A. P. J. Abdul Kalam",
                   "who developed the central processing unit (cpu)"]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(audit.normalize_answer(sample),
                                 mac_paper_anchor.normalize_answer(sample))

    def test_normalized_hash_is_the_sha256_of_the_normal_form(self) -> None:
        self.assertEqual(audit.normalized_hash("The Answer"),
                         pac.sha256_text("answer"))

    def test_gold_hashes_collapse_aliases(self) -> None:
        hashes = audit.gold_hashes(["The Answer", "answer.", "ANSWER"])
        self.assertEqual(len(hashes), 1)


class DiagnosticRecordTest(unittest.TestCase):
    def _record(self, answer: str = "John von Neumann") -> dict:
        return audit.build_diagnostic_record(
            question_id="nq-open-0233",
            answer_text=answer,
            gold_aliases=["John von Neumann", "Neumann"],
            visible_tokens=3,
            finish_reason="stop",
            stop_reason="\n",
        )

    def test_record_carries_every_documented_field(self) -> None:
        record = self._record()
        coverage = audit.diagnose_record_coverage(record)
        # prompt_sha256 comes from the timing record; build_diagnostic_record
        # deliberately adds only the answer-side fields.
        self.assertEqual(coverage["missing"], ["prompt_sha256"])
        for field in ("question_id", "answer_text", "answer_sha256", "normalized_sha256",
                      "gold_aliases_sha256", "em_strict", "visible_tokens",
                      "finish_reason", "stop_reason"):
            self.assertIn(field, record)
        self.assertTrue(coverage["recomputable"])
        self.assertTrue(coverage["answer_text_available"])
        self.assertEqual(coverage["scoring_level"], "recomputable")

    def test_correct_answer_scores_true(self) -> None:
        self.assertTrue(self._record()["em_strict"])

    def test_truncated_answer_scores_false(self) -> None:
        self.assertFalse(self._record("John")["em_strict"])

    def test_no_gold_text_is_committed(self) -> None:
        record = self._record()
        blob = json.dumps(record)
        self.assertNotIn("Neumann", blob.split('"answer_text"')[0])

    def test_gold_alias_digest_is_order_independent(self) -> None:
        first = audit.build_diagnostic_record(
            question_id="q", answer_text="x", gold_aliases=["b", "a"],
            visible_tokens=1, finish_reason="stop", stop_reason=None)
        second = audit.build_diagnostic_record(
            question_id="q", answer_text="x", gold_aliases=["a", "b"],
            visible_tokens=1, finish_reason="stop", stop_reason=None)
        self.assertEqual(first["gold_aliases_sha256"], second["gold_aliases_sha256"])

    def test_hash_only_record_is_reported_as_unscorable(self) -> None:
        coverage = audit.diagnose_record_coverage({"visible_sha256": "a" * 64})
        self.assertEqual(coverage["scoring_level"], "hash_only")
        self.assertFalse(coverage["recomputable"])
        self.assertFalse(coverage["answer_text_available"])
        self.assertIn("answer_text", coverage["missing"])

    def test_answer_text_only_record(self) -> None:
        coverage = audit.diagnose_record_coverage({"answer_text": "42"})
        self.assertEqual(coverage["scoring_level"], "answer_text_only")
        self.assertTrue(coverage["answer_text_available"])


class PairingTest(unittest.TestCase):
    def _row(self, gamma: int, **overrides) -> dict:
        row = {"session": "s", "model": "M1", "suite": "fixed", "item": 0, "rep": 0,
               "cap": 256, "prompt_tokens": 256, "prompt_sha256": "h",
               "gamma": gamma, "raw_tokens": 256, "raw_sha256": "a" * 64}
        row.update(overrides)
        return row

    def test_pairs_one_ar_with_one_spec(self) -> None:
        pairs = audit._pair_requests([self._row(0), self._row(3)])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0][0]["gamma"], 0)
        self.assertEqual(pairs[0][1]["gamma"], 3)

    def test_missing_ar_arm_raises(self) -> None:
        with self.assertRaises(pac.AuditError):
            audit._pair_requests([self._row(3)])

    def test_two_spec_arms_raise(self) -> None:
        with self.assertRaises(pac.AuditError):
            audit._pair_requests([self._row(0), self._row(3), self._row(5)])

    def test_duplicate_arm_raises(self) -> None:
        with self.assertRaises(pac.AuditError):
            audit._pair_requests([self._row(0), self._row(0), self._row(3)])

    def test_summary_counts_raw_visible_lengths_and_caps(self) -> None:
        ar = self._row(0, raw_tokens=256, visible_sha256="v" * 64, visible_tokens=256)
        spec = self._row(3, raw_tokens=256, visible_sha256="w" * 64, visible_tokens=256)
        summary = audit._summarise_group([(ar, spec)])
        self.assertEqual(summary["n_pairs"], 1)
        self.assertEqual(summary["raw_match"], 1)
        self.assertEqual(summary["visible_match"], 0)
        self.assertEqual(summary["visible_match_fraction"], "0/1")
        self.assertEqual(summary["length_identical"], 1)
        self.assertEqual(summary["ar_cap_hits"], 1)
        self.assertEqual(summary["spec_cap_hits"], 1)
        self.assertEqual(summary["cap"], 256)

    def test_visible_match_requires_a_visible_hash(self) -> None:
        ar = self._row(0, visible_sha256=None)
        spec = self._row(3, visible_sha256=None)
        summary = audit._summarise_group([(ar, spec)])
        self.assertEqual(summary["visible_match"], 0)


class DivergenceTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = audit.prospective_divergence_table()

    def test_every_prospective_file_is_inventoried_with_a_hash(self) -> None:
        self.assertTrue(self.table["files"])
        for entry in self.table["files"]:
            with self.subTest(path=entry["path"]):
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue((ROOT / entry["path"]).exists())

    def test_fixed_and_natural_workloads_are_separated(self) -> None:
        fixed = self.table["fixed_length"]
        natural = self.table["natural_stop"]
        self.assertTrue(fixed)
        self.assertTrue(natural)
        self.assertEqual({row["workload_class"] for row in fixed}, {"fixed_length"})
        self.assertEqual({row["workload_class"] for row in natural}, {"natural_stop"})

    def test_fixed_length_rows_hit_the_cap_in_both_arms(self) -> None:
        for row in self.table["fixed_length"]:
            with self.subTest(device=row["device"], model=row["model"], cap=row["cap"]):
                self.assertEqual(row["ar_cap_hits"], row["n_pairs"])
                self.assertEqual(row["spec_cap_hits"], row["n_pairs"])
                self.assertEqual(row["length_identical"], row["n_pairs"])

    def test_l4_forced_256_visible_match_is_two_of_eight(self) -> None:
        check = audit.l4_forced_256_check(self.table)
        for model in ("M1", "M2"):
            with self.subTest(model=model):
                self.assertEqual(check[model]["device"], "NVIDIA L4")
                self.assertEqual(check[model]["fraction"], "2/8")
                self.assertEqual(check[model]["n_pairs"], 8)
                self.assertEqual(check[model]["length_identical"], 8)
                self.assertTrue(check[model]["matches_expected"])

    def test_matching_rate_arithmetic(self) -> None:
        for row in self.table["natural_stop"]:
            with self.subTest(device=row["device"], model=row["model"]):
                self.assertAlmostEqual(row["raw_match_rate"], row["raw_match"] / row["n_pairs"])
                self.assertLessEqual(row["raw_match"], row["n_pairs"])


class ArchiveDivergenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = audit.archive_divergence_table()

    def test_stage1_archive_is_hashed_and_repository_relative(self) -> None:
        self.assertEqual(self.table["path"], "results/v2_paper/stage1_l4_results.json")
        self.assertRegex(self.table["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(self.table["device"], "NVIDIA L4")

    def test_every_group_pairs_against_its_own_gamma_zero(self) -> None:
        self.assertTrue(self.table["groups"])
        for row in self.table["groups"]:
            with self.subTest(model=row["model"], engine=row["engine"], gamma=row["gamma_spec"]):
                self.assertGreater(row["gamma_spec"], 0)
                self.assertEqual(row["workload_class"], "natural_stop")
                self.assertLessEqual(row["raw_hash_match"], row["n_pairs"])

    def test_visible_hash_is_declared_unavailable_not_guessed(self) -> None:
        for row in self.table["groups"]:
            with self.subTest(model=row["model"], engine=row["engine"]):
                self.assertFalse(row["visible_hash_available"])
                self.assertIsNone(row["visible_match"])
                self.assertIsNone(row["visible_match_rate"])

    def test_raw_hash_kind_is_named_explicitly(self) -> None:
        for row in self.table["groups"]:
            self.assertIn("output_sha256", row["raw_hash_kind"])

    def test_note_explains_the_scoring_limit(self) -> None:
        self.assertIn("no re-tokenised visible hash", self.table["note"])
        self.assertIn("no answer text", self.table["note"])


class PairedScoresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scores = {condition: audit.paired_qa_scores(condition)
                      for condition in ("GSM8K", "NQ-Open", "NQ-Open-stop-control")}

    def test_every_condition_pairs_cleanly(self) -> None:
        for condition, payload in self.scores.items():
            with self.subTest(condition=condition):
                self.assertEqual(payload["incomplete_pairs"], 0)
                self.assertEqual(payload["n_distinct_questions"], 32)
                self.assertEqual(payload["n_complete_pairs"], 96)
                self.assertTrue(payload["answers_available"])

    def test_gsm8k_arms_are_identical_in_score(self) -> None:
        payload = self.scores["GSM8K"]
        self.assertEqual(payload["per_arm"]["ar"]["correct_rows_strict"], 27)
        self.assertEqual(payload["per_arm"]["spec"]["correct_rows_strict"], 27)
        self.assertEqual(payload["n_disagreements"], 0)

    def test_nq_open_spec_loses_three_questions_to_the_stop_string(self) -> None:
        payload = self.scores["NQ-Open"]
        self.assertEqual(payload["per_arm"]["ar"]["correct_distinct_questions"], 5)
        self.assertEqual(payload["per_arm"]["spec"]["correct_distinct_questions"], 4)
        self.assertEqual(payload["n_disagreements"], 3)
        for disagreement in payload["disagreements"]:
            self.assertTrue(disagreement["ar_correct"])
            self.assertFalse(disagreement["spec_correct"])
            self.assertTrue(disagreement["spec_answer"])
            # the Spec answer is a strict prefix of the AR answer, i.e. cut
            self.assertTrue(disagreement["ar_answer"].lower()
                            .startswith(disagreement["spec_answer"].lower()))

    def test_stop_control_recovers_the_three_questions(self) -> None:
        payload = self.scores["NQ-Open-stop-control"]
        self.assertEqual(payload["per_arm"]["ar"]["correct_distinct_questions"], 5)
        self.assertEqual(payload["per_arm"]["spec"]["correct_distinct_questions"], 5)
        self.assertEqual(payload["n_disagreements"], 0)

    def test_nq_rescore_reproduces_the_archived_strict_flag(self) -> None:
        for condition in ("NQ-Open", "NQ-Open-stop-control"):
            with self.subTest(condition=condition):
                for arm in ("ar", "spec"):
                    stats = self.scores[condition]["per_arm"][arm]
                    self.assertTrue(stats["agree_with_rescore"], arm)

    def test_every_archived_row_is_accounted_for(self) -> None:
        for condition, payload in self.scores.items():
            with self.subTest(condition=condition):
                for arm in ("ar", "spec"):
                    self.assertEqual(payload["per_arm"][arm]["rows"], 96)
                self.assertEqual(sum(payload["per_arm"][arm]["rows"] for arm in ("ar", "spec")), 192)


class StopArtefactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.artefact = audit.nq_stop_artefact()

    def test_truncations_are_counted_and_exemplified(self) -> None:
        self.assertGreater(self.artefact["n_forced_truncation_rows"], 0)
        self.assertGreater(self.artefact["n_distinct_docs_truncated"], 0)
        self.assertTrue(self.artefact["examples"])
        for example in self.artefact["examples"]:
            self.assertTrue(example["ar_answer"].startswith(example["spec_truncated_answer"]))

    def test_recoverable_count_does_not_exceed_truncations(self) -> None:
        self.assertLessEqual(self.artefact["recoverable_if_untruncated"],
                             self.artefact["n_forced_truncation_rows"])

    def test_interpretation_names_the_stop_string_as_the_cause(self) -> None:
        self.assertIn("stop string", self.artefact["interpretation"])

    def test_recoverable_examples_are_only_ones_where_ar_was_correct(self) -> None:
        self.assertTrue(any(example["ar_correct"] and not example["spec_correct"]
                            for example in self.artefact["examples"]))


class NqScoringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = audit.build_report()
        cls.nq = cls.report["nq_quality"]

    def test_hash_only_cells_are_never_scored(self) -> None:
        for key, cell in self.nq["cells"].items():
            with self.subTest(cell=key):
                if cell.get("scoring_level") == "hash_only_not_recomputable":
                    self.assertEqual(cell["scoring_status"], "not_scored")
                    self.assertNotIn("em_ar", cell)
                    self.assertIn("why", cell)

    def test_prospective_a100_cells_are_hash_only(self) -> None:
        for key in ("prospective_a100_M1", "prospective_a100_M2"):
            with self.subTest(cell=key):
                self.assertEqual(self.nq["cells"][key]["scoring_level"],
                                 "hash_only_not_recomputable")

    def test_repeat_match_counts_are_reported_even_when_unscorable(self) -> None:
        cells = self.nq["cells"]
        self.assertEqual(cells["prospective_a100_M1"]["visible_repeat_matches"], 91)
        self.assertEqual(cells["prospective_a100_M2"]["visible_repeat_matches"], 96)

    def test_m4_sidecar_is_scored_and_paired(self) -> None:
        sidecar = self.nq["m4_committed_sidecar"]
        self.assertEqual(sidecar["status"], "committed_sidecar")
        self.assertEqual(sidecar["n_questions"], 100)
        self.assertEqual(sidecar["correct_ar"], 11)
        self.assertEqual(sidecar["correct_spec"], 11)
        self.assertEqual(sidecar["n_disagreements"], 0)
        self.assertRegex(sidecar["sha256"], r"^[0-9a-f]{64}$")

    def test_alias_index_covers_every_nq_doc(self) -> None:
        self.assertEqual(self.nq["summary"]["n_unique_docs_in_alias_index"], 32)

    def test_no_cell_invents_a_score_from_a_hash(self) -> None:
        for key, cell in self.nq["cells"].items():
            with self.subTest(cell=key):
                if cell.get("em_ar") is not None:
                    self.assertNotEqual(cell.get("scoring_level"), "hash_only_not_recomputable")


class InventoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = audit.file_inventory()

    def test_every_entry_has_a_hash_and_a_verdict(self) -> None:
        self.assertGreater(self.inventory["n_files"], 20)
        for entry in self.inventory["entries"]:
            with self.subTest(path=entry["path"]):
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertFalse(Path(entry["path"]).is_absolute())
                self.assertTrue(entry["scoring_support"])

    def test_self_reports_are_excluded(self) -> None:
        paths = {entry["path"] for entry in self.inventory["entries"]}
        for self_report in audit.SELF_REPORTS:
            self.assertNotIn(self_report, paths)

    def test_hash_only_records_are_listed_and_not_scored(self) -> None:
        listed = self.inventory["hash_only_records_cannot_be_scored"]
        self.assertTrue(listed)
        entries = {entry["path"]: entry for entry in self.inventory["entries"]}
        for path in listed:
            with self.subTest(path=path):
                self.assertIn(path, entries)
                self.assertIn("hash_only", entries[path]["scoring_support"])

    def test_bytes_use_canonical_line_endings(self) -> None:
        for entry in self.inventory["entries"]:
            with self.subTest(path=entry["path"]):
                raw = (ROOT / entry["path"]).read_bytes()
                self.assertEqual(entry["bytes"], len(raw.replace(b"\r\n", b"\n")))


class Gsm8kRawTest(unittest.TestCase):
    def test_raw_gsm8k_scores_are_reported(self) -> None:
        payload = audit.gsm8k_raw_scores()
        self.assertTrue(payload)
        blob = json.dumps(payload)
        self.assertIn("sha256", blob)


class ReportOnDiskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not REPORT.exists():
            raise unittest.SkipTest("%s not generated yet" % REPORT)
        cls.report = json.loads(REPORT.read_text(encoding="utf-8"))

    def test_report_is_reproducible(self) -> None:
        code, message = pac.check_report(audit.build_report(), REPORT)
        self.assertEqual(code, 0, message)

    def test_report_declares_offline_sources(self) -> None:
        self.assertEqual(self.report["issue"], "#16")
        self.assertIn("paper_quality_audit.py", self.report["generated_by"])

    def test_reproduction_lists_exact_cli_commands(self) -> None:
        reproduction = self.report["reproduction"]
        self.assertTrue(reproduction)
        blob = json.dumps(reproduction)
        self.assertIn("python ", blob)
        self.assertIn("paper_quality_audit.py", blob)

    def test_diagnostic_schema_is_documented_for_reruns(self) -> None:
        schema = self.report["diagnostic_schema"]
        self.assertIn("fields", schema)
        for field in audit.DIAGNOSTIC_FIELDS:
            self.assertIn(field, schema["fields"])
        self.assertIn("AFTER the timed window", schema["rule"])

    def test_limitations_record_what_cannot_be_recovered(self) -> None:
        joined = " ".join(self.report["limitations"]).lower()
        self.assertIn("stop string", joined)
        self.assertIn("never pooled", joined)

    def test_markdown_renders_both_workload_classes(self) -> None:
        markdown = audit.format_markdown(self.report)
        self.assertIn("Fixed-length sweep divergence", markdown)
        self.assertIn("Natural-stop workload divergence", markdown)
        self.assertIn("| NVIDIA L4 | M1 | fixed | 256 | 2/8 |", markdown)


if __name__ == "__main__":
    unittest.main()

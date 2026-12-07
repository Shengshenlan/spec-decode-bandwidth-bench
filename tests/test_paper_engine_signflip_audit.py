"""Tests for ``code/paper_engine_signflip_audit.py`` (issue #20)."""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import paper_audit_common as pac  # noqa: E402
import paper_engine_signflip_audit as audit  # noqa: E402

REPORT = audit.DEFAULT_OUTPUT
GSM8K = "gsm8k"
NQ = "nq_open"


def _archive() -> dict:
    return pac.load_json(audit.ARCHIVE_PATH, "Stage 1 archive")


class ArchiveLoadingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = _archive()

    def test_both_tasks_are_present_for_every_engine(self) -> None:
        for engine in audit.ENGINES:
            with self.subTest(engine=engine):
                ar, spec = audit.engine_arms(self.archive, engine)
                self.assertEqual(set(ar), set(spec))
                self.assertGreaterEqual(len(ar), 8)

    def test_prompts_are_the_same_in_both_arms(self) -> None:
        for engine in audit.ENGINES:
            with self.subTest(engine=engine):
                ar, spec = audit.engine_arms(self.archive, engine)
                self.assertEqual(sorted(ar), sorted(spec))

    def test_index_by_prompt_rejects_duplicates(self) -> None:
        rows = [{"prompt_id": "a", "task": GSM8K}, {"prompt_id": "a", "task": GSM8K}]
        with self.assertRaises(pac.AuditError):
            audit.index_by_prompt(rows, "duplicate fixture")

    def test_index_by_prompt_exposes_the_keying(self) -> None:
        rows = [{"prompt_id": "a", "task": GSM8K}, {"prompt_id": "b", "task": GSM8K}]
        indexed = audit.index_by_prompt(rows, "fixture")
        self.assertEqual(sorted(indexed), ["a", "b"])

    def test_unknown_engine_raises(self) -> None:
        with self.assertRaises((pac.AuditError, KeyError)):
            audit.engine_arms(self.archive, "definitely-not-an-engine")


class PerPromptTokensTest(unittest.TestCase):
    def _rows(self) -> tuple:
        def row(prompt_id: str, goodput: float, seconds: float, raw: int) -> dict:
            return {"task": GSM8K, "prompt_id": prompt_id, "goodput_tokens": goodput,
                    "seconds": seconds, "raw_tokens": raw, "output_sha256": prompt_id + str(raw)}

        ar = {"p1": row("p1", 4.0, 1.0, 8), "p2": row("p2", 2.0, 2.0, 6)}
        spec = {"p1": row("p1", 5.0, 0.5, 9), "p2": row("p2", 3.0, 4.0, 7)}
        return ar, spec

    def test_returns_one_row_per_prompt_keyed_by_prompt_id(self) -> None:
        ar, spec = self._rows()
        rows = audit.per_prompt_tokens(ar, spec, GSM8K)
        self.assertEqual(sorted(rows), ["p1", "p2"])
        for prompt_id in rows:
            self.assertEqual(len(rows[prompt_id]["baseline"]), 2)
            self.assertEqual(len(rows[prompt_id]["experiment"]), 2)

    def test_goodput_is_visible_tokens_over_seconds(self) -> None:
        ar, spec = self._rows()
        rows = audit.per_prompt_tokens(ar, spec, GSM8K)
        self.assertEqual(rows["p1"]["baseline"], [4.0, 1.0])
        self.assertEqual(rows["p1"]["experiment"], [5.0, 0.5])
        # raw_tokens must not leak into the estimand: visible only.
        spec["p1"]["raw_tokens"] = 999
        self.assertEqual(audit.per_prompt_tokens(ar, spec, GSM8K)["p1"]["experiment"],
                         [5.0, 0.5])

    def test_missing_prompt_raises(self) -> None:
        ar, spec = self._rows()
        del spec["p2"]
        with self.assertRaises(KeyError):
            audit.per_prompt_tokens(ar, spec, GSM8K)

    def test_non_positive_seconds_raise(self) -> None:
        ar, spec = self._rows()
        spec["p1"]["seconds"] = 0.0
        with self.assertRaises(pac.AuditError):
            audit.per_prompt_tokens(ar, spec, GSM8K)


class PooledAndLooTest(unittest.TestCase):
    def test_pooled_ratio_is_ratio_of_sums(self) -> None:
        rows = {"a": {"baseline": [10.0, 1.0], "experiment": [10.0, 2.0]},
                "b": {"baseline": [10.0, 1.0], "experiment": [10.0, 2.0]}}
        result = audit.pooled(rows)
        self.assertAlmostEqual(result["ratio"], 0.5)
        self.assertEqual(result["n_prompts"], 2)

    def test_leave_one_out_drops_exactly_one_prompt(self) -> None:
        rows = {"a": {"baseline": [10.0, 1.0], "experiment": [10.0, 2.0]},
                "b": {"baseline": [10.0, 1.0], "experiment": [10.0, 1.0]}}
        loo = audit.leave_one_out(rows)
        self.assertEqual(loo["n_leave_one_out"], 2)
        self.assertIn("a", loo["per_prompt_removed"])
        self.assertIn("b", loo["per_prompt_removed"])
        self.assertEqual(loo["least_influential_prompt"] if "least_influential_prompt" in loo
                         else loo["influence_order"][-1], "b")
        low, high = loo["range"]
        self.assertLessEqual(low, high)

    def test_leave_one_out_of_one_prompt_leaves_no_estimate(self) -> None:
        rows = {"a": {"baseline": [10.0, 1.0], "experiment": [10.0, 2.0]}}
        with self.assertRaises((pac.AuditError, ZeroDivisionError, TypeError)):
            audit.leave_one_out(rows)


class SignFlipTest(unittest.TestCase):
    """The published intervals, recomputed from the archive."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = _archive()
        cls.results = {}
        for engine in audit.ENGINES:
            ar, spec = audit.engine_arms(cls.archive, engine)
            cls.results[engine] = {task: audit.engine_task_stats(ar, spec, task)
                                   for task in audit.TASKS}

    def test_gsm8k_hf_is_confidently_slower(self) -> None:
        stats = self.results["hf_sdpa"][GSM8K]
        self.assertAlmostEqual(stats["point_estimate"], 0.805, places=3)
        self.assertAlmostEqual(stats["ci95"][0], 0.758, places=3)
        self.assertAlmostEqual(stats["ci95"][1], 0.850, places=3)
        self.assertEqual(stats["direction"], "speculation slower (interval below 1)")

    def test_gsm8k_eager_is_a_tie(self) -> None:
        stats = self.results["vllm_eager"][GSM8K]
        self.assertAlmostEqual(stats["point_estimate"], 1.020, places=3)
        self.assertAlmostEqual(stats["ci95"][0], 0.935, places=3)
        self.assertAlmostEqual(stats["ci95"][1], 1.103, places=3)
        self.assertEqual(stats["direction"], "interval contains 1 (no confirmed direction)")

    def test_gsm8k_eager_loo_range(self) -> None:
        loo = self.results["vllm_eager"][GSM8K]["leave_one_out"]
        self.assertAlmostEqual(loo["range"][0], 0.985, places=3)
        self.assertAlmostEqual(loo["range"][1], 1.037, places=3)

    def test_gsm8k_cuda_graph_is_confidently_faster(self) -> None:
        stats = self.results["vllm_cuda_graph"][GSM8K]
        self.assertAlmostEqual(stats["point_estimate"], 1.577, places=3)
        self.assertAlmostEqual(stats["ci95"][0], 1.455, places=3)
        self.assertAlmostEqual(stats["ci95"][1], 1.702, places=3)
        self.assertEqual(stats["direction"], "speculation faster (interval above 1)")

    def test_the_sign_flip_really_happens_on_gsm8k(self) -> None:
        stats = {engine: self.results[engine][GSM8K] for engine in audit.ENGINES}
        self.assertLess(stats["hf_sdpa"]["point_estimate"], 1.0)
        # eager is a tie: its interval straddles 1 in both directions
        self.assertLess(stats["vllm_eager"]["ci95"][0], 1.0)
        self.assertGreater(stats["vllm_eager"]["ci95"][1], 1.0)
        self.assertGreater(stats["vllm_cuda_graph"]["point_estimate"], 1.0)
        self.assertGreater(stats["vllm_cuda_graph"]["ci95"][0], 1.0)
        # the ordering across engines is strictly increasing
        ordered = [stats[engine]["point_estimate"] for engine in audit.ENGINES]
        self.assertEqual(ordered, sorted(ordered))

    def test_the_engine_ordering_is_hf_lt_eager_lt_default(self) -> None:
        self.assertEqual(list(audit.ENGINES), ["hf_sdpa", "vllm_eager", "vllm_cuda_graph"])

    def test_nq_open_is_slower_on_every_engine(self) -> None:
        for engine in audit.ENGINES:
            with self.subTest(engine=engine):
                stats = self.results[engine][NQ]
                self.assertLess(stats["point_estimate"], 1.0)
                self.assertEqual(stats["direction"], "speculation slower (interval below 1)")

    def test_bootstrap_parameters_match_the_paper(self) -> None:
        for engine in audit.ENGINES:
            for task in audit.TASKS:
                with self.subTest(engine=engine, task=task):
                    bootstrap = self.results[engine][task]["bootstrap"]
                    self.assertEqual(bootstrap["draws"], audit.BOOTSTRAP_DRAWS)
                    self.assertEqual(bootstrap["seed"], audit.BOOTSTRAP_SEED)
                    self.assertEqual(bootstrap["unit"], "prompt_id")

    def test_interval_brackets_the_point_estimate(self) -> None:
        for engine in audit.ENGINES:
            for task in audit.TASKS:
                with self.subTest(engine=engine, task=task):
                    stats = self.results[engine][task]
                    self.assertLessEqual(stats["ci95"][0], stats["point_estimate"])
                    self.assertGreaterEqual(stats["ci95"][1], stats["point_estimate"])

    def test_loo_band_contains_the_point_estimate(self) -> None:
        for engine in audit.ENGINES:
            for task in audit.TASKS:
                with self.subTest(engine=engine, task=task):
                    stats = self.results[engine][task]
                    low, high = stats["leave_one_out"]["range"]
                    self.assertLessEqual(low, stats["point_estimate"] + 1e-12)
                    self.assertGreaterEqual(high, stats["point_estimate"] - 1e-12)

    def test_per_prompt_rows_cover_every_prompt(self) -> None:
        for engine in audit.ENGINES:
            for task in audit.TASKS:
                with self.subTest(engine=engine, task=task):
                    stats = self.results[engine][task]
                    self.assertEqual(len(stats["per_prompt"]), stats["n_prompts"])
                    self.assertEqual({row["prompt_id"] for row in stats["per_prompt"]},
                                     set(self._archive_prompts(task)))

    def _archive_prompts(self, task: str) -> list:
        ar, _ = audit.engine_arms(self.archive, "hf_sdpa")
        return sorted(pid for pid, row in ar.items() if row["task"] == task)


class CrossEngineDifferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        archive = _archive()
        cls.per_engine = {}
        for engine in audit.ENGINES:
            ar, spec = audit.engine_arms(archive, engine)
            cls.per_engine[engine] = {task: audit.per_prompt_tokens(ar, spec, task)
                                      for task in audit.TASKS}

    def test_same_prompt_resamples_are_reused(self) -> None:
        for task in audit.TASKS:
            with self.subTest(task=task):
                payload = audit.cross_engine_intervals(self.per_engine, task)
                self.assertTrue(payload["shared_resamples"])
                self.assertEqual(payload["draws"], audit.BOOTSTRAP_DRAWS)
                self.assertEqual(payload["seed"], audit.BOOTSTRAP_SEED)

    def test_all_three_pairs_are_reported(self) -> None:
        payload = audit.cross_engine_intervals(self.per_engine, GSM8K)
        pairs = {(row["left"], row["right"]) for row in payload["pairs"]}
        self.assertEqual(pairs, {("hf_sdpa", "vllm_eager"),
                                 ("hf_sdpa", "vllm_cuda_graph"),
                                 ("vllm_eager", "vllm_cuda_graph")})

    def test_difference_equals_the_gap_between_point_estimates(self) -> None:
        for task in audit.TASKS:
            with self.subTest(task=task):
                payload = audit.cross_engine_intervals(self.per_engine, task)
                estimator = {}
                for engine in audit.ENGINES:
                    estimator[engine] = audit.pooled(self.per_engine[engine][task])["ratio"]
                for row in payload["pairs"]:
                    self.assertAlmostEqual(row["difference"],
                                           estimator[row["left"]] - estimator[row["right"]],
                                           places=12)

    def test_interval_brackets_the_difference(self) -> None:
        for task in audit.TASKS:
            with self.subTest(task=task):
                payload = audit.cross_engine_intervals(self.per_engine, task)
                for row in payload["pairs"]:
                    self.assertLessEqual(row["ci95"][0], row["difference"])
                    self.assertGreaterEqual(row["ci95"][1], row["difference"])

    def test_hf_vs_default_excludes_zero_on_gsm8k(self) -> None:
        payload = audit.cross_engine_intervals(self.per_engine, GSM8K)
        row = next(row for row in payload["pairs"]
                   if row["left"] == "hf_sdpa" and row["right"] == "vllm_cuda_graph")
        self.assertTrue(row["interval_excludes_zero"])


class SourceAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = audit.source_audit()

    def test_the_source_is_unchanged_and_read_only(self) -> None:
        self.assertTrue(self.audit["read_only"])
        path = ROOT / self.audit["file"]
        self.assertEqual(pac.sha256_file(path), self.audit["sha256"])

    def test_hf_timing_is_synchronised_before_and_after(self) -> None:
        timing = self.audit["hf_matched"]["timing_boundaries"]
        self.assertTrue(timing["expects_synchronised_start"])
        sequence = timing["sequence_in_source"]
        self.assertEqual(sequence[0].strip(), "torch.cuda.synchronize()")
        self.assertTrue(any("t0 = time.perf_counter()" in line for line in sequence))
        self.assertTrue(any("elapsed = time.perf_counter() - t0" in line for line in sequence))
        self.assertLess(sequence.index("            torch.cuda.synchronize()"),
                        sequence.index("            t0 = time.perf_counter()"))

    def test_the_counting_hook_is_spec_arm_only(self) -> None:
        counting = self.audit["hf_matched"]["counts_only_spec_arm"]
        self.assertTrue(counting["means_ar_and_spec_are_not_instrumented_identically"])
        self.assertEqual(counting["applied_only_when"], "gamma > 0")
        self.assertIn("update_candidate_strategy", counting["hook"])

    def test_hf_stop_checking_is_stateless(self) -> None:
        stop = self.audit["hf_matched"]["stop_checking"]
        self.assertEqual(stop["class"], "_StatelessStopStrings(StoppingCriteria)")
        self.assertIn("stateless", stop["state"])
        self.assertIn("both arms", stop["applied_to"])
        self.assertTrue(stop["stop_hit_all_null"])

    def test_warmup_is_outside_the_timed_window_and_shared(self) -> None:
        warmup = self.audit["hf_matched"]["warmup"]
        self.assertFalse(warmup["in_timed_window"])
        self.assertTrue(warmup["same_across_arms"])

    def test_input_token_identity_evidence_is_stated_honestly(self) -> None:
        identity = self.audit["hf_matched"]["input_token_identity"]
        self.assertTrue(identity["available_evidence"])
        self.assertTrue(identity["not_recorded"])
        self.assertIn("cannot be re-hashed", identity["conclusion"])

    def test_vllm_timing_uses_engine_events(self) -> None:
        timing = self.audit["vllm"]["timing_boundaries"]
        self.assertIn("add_request", json.dumps(timing))


class RuntimeConfigAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = audit.runtime_config_audit(_archive())

    def test_stage1_vllm_config(self) -> None:
        stage1 = self.audit["stage1"]
        self.assertEqual(stage1["max_model_len"], 2048)
        self.assertEqual(stage1["max_num_seqs"]["engine_axis"], 16)
        self.assertEqual(stage1["max_num_seqs"]["batch_knee"], 64)
        self.assertAlmostEqual(stage1["gpu_memory_utilization"], 0.88)
        self.assertFalse(stage1["enable_prefix_caching"])
        self.assertTrue(stage1["enforce_eager"]["NONE"])
        self.assertFalse(stage1["enforce_eager"]["DEFAULT"])

    def test_prospective_runner_config_differs_and_says_so(self) -> None:
        prospective = self.audit["prospective_l4"]
        self.assertEqual(prospective["max_model_len"], 9216)
        self.assertEqual(prospective["max_num_seqs"], 8)
        self.assertFalse(prospective["enforce_eager"])
        for key in ("max_model_len", "max_num_seqs", "gpu_memory_utilization", "warmup"):
            self.assertIn(key, self.audit["differences"])

    def test_full_engine_attribution_is_separated_from_config_attribution(self) -> None:
        boundary = self.audit["attribution_boundary"]
        self.assertTrue(boundary["full_engine_comparison_licensed"])
        self.assertTrue(any("same-config" in item
                            for item in boundary["requires_a_same_config_gpu_ablation"]))
        self.assertTrue(any("compilation settings otherwise pinned" in item
                            for item in boundary["requires_a_same_config_gpu_ablation"]))

    def test_same_config_comparison_is_labelled_not_an_isolated_ablation(self) -> None:
        self.assertIn("not an isolated CUDA Graph ablation",
                      self.audit["same_config_comparison"])


class ReportOnDiskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not REPORT.exists():
            raise unittest.SkipTest("%s not generated yet" % REPORT)
        cls.report = json.loads(REPORT.read_text(encoding="utf-8"))

    def test_report_is_reproducible(self) -> None:
        code, message = pac.check_report(audit.build_report(), REPORT)
        self.assertEqual(code, 0, message)

    def test_report_passes_every_expected_check(self) -> None:
        self.assertTrue(self.report["reproduces_expected"]["all_pass"],
                        self.report["reproduces_expected"]["checks"])
        self.assertEqual(self.report["issue"], "#20")

    def test_protocol_pins_the_bootstrap(self) -> None:
        bootstrap = self.report["protocol"]["bootstrap"]
        self.assertEqual(bootstrap["draws"], 10000)
        self.assertEqual(bootstrap["seed"], 1)
        self.assertIn("choices", bootstrap["implementation"])
        self.assertTrue(self.report["protocol"]["one_run_per_condition"])

    def test_limitations_mention_the_missing_cuda_graph_ablation(self) -> None:
        joined = " ".join(self.report["limitations"])
        self.assertIn("same-config ablation", joined)

    def test_markdown_render_includes_every_task_and_engine(self) -> None:
        markdown = audit.format_markdown(self.report)
        for token in ("gsm8k", "nq_open", "hf_sdpa", "vllm_eager", "vllm_cuda_graph"):
            self.assertIn(token, markdown)


if __name__ == "__main__":
    unittest.main()

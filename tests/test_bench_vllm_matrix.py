"""Offline unit tests for :mod:`bench_vllm_matrix` (stdlib unittest / pytest).

No GPU, no vLLM, no network: model configs are written as ``config.json``
fixtures, the engine is a mock with the same ``add_request``/``step`` protocol,
and the dynamic-gamma controller is exercised as pure Python.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

import bench_vllm_matrix as bm  # noqa: E402

QWEN_05B = dict(
    vocab_size=151936,
    hidden_size=896,
    intermediate_size=4864,
    num_hidden_layers=24,
    num_attention_heads=14,
    num_key_value_heads=2,
    head_dim=64,
    max_position_embeddings=32768,
    torch_dtype="bfloat16",
    tie_word_embeddings=True,
)
QWEN_7B = dict(
    vocab_size=152064,
    hidden_size=3584,
    intermediate_size=18944,
    num_hidden_layers=28,
    num_attention_heads=28,
    num_key_value_heads=4,
    head_dim=128,
    max_position_embeddings=131072,
    torch_dtype="bfloat16",
    tie_word_embeddings=False,
)


def write_config(directory: Path, **overrides) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(QWEN_05B)
    config.update(overrides)
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def model_from_registry(name: str) -> bm.ModelConfig:
    return bm.resolve_model_config(name, allow_download=False)


def make_records(count=3, **overrides):
    records = []
    for index in range(count):
        values = dict(
            request_id=f"req-{index}",
            prompt_tokens=100,
            output_tokens=20,
            goodput_tokens=20,
            e2e_ms=100.0 + index * 10.0,
            ttft_ms=20.0 + index,
            itl_ms=[5.0, 5.0, 5.0],
            drafted=12,
            accepted=6,
            acceptance=0.5,
            rounds=6,
        )
        values.update(overrides)
        records.append(bm.RequestTelemetry(**values))
    return records


class FakeTokenizer:
    """Maps text <-> token ids for Goodput / stop-sequence tests."""

    def __init__(self, encode_map=None, decode_map=None, default_encode=None):
        self.encode_map = encode_map or {}
        self.decode_map = decode_map or {}
        self.default_encode = default_encode or {}

    def encode(self, text, add_special_tokens=False):
        if text in self.encode_map:
            return list(self.encode_map[text])
        if text in self.default_encode:
            return list(self.default_encode[text])
        raise KeyError(text)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.decode_map.get(int(i), "") for i in ids)


class ConfigTests(unittest.TestCase):
    def test_reads_huggingface_config_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = write_config(Path(tmp) / "Qwen/Qwen2.5-0.5B-Instruct")
            config = bm.resolve_model_config(str(directory), allow_download=False)
        self.assertEqual(config.vocab_size, 151936)
        self.assertEqual(config.num_key_value_heads, 2)
        self.assertEqual(config.head_dim, 64)
        self.assertEqual(config.num_hidden_layers, 24)
        params = bm.estimate_model_params(config)
        self.assertGreater(params, 450_000_000)
        self.assertLess(params, 550_000_000)

    def test_accepts_older_field_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "old-model"
            directory.mkdir()
            (directory / "config.json").write_text(
                json.dumps(
                    dict(
                        vocab_size=32000,
                        n_embd=512,
                        n_head=8,
                        n_head_kv=2,
                        n_layer=12,
                        intermediate_size=2048,
                        n_positions=2048,
                    )
                )
            )
            config = bm.ModelConfig.from_dir(directory)
        self.assertEqual(config.num_hidden_layers, 12)
        self.assertEqual(config.num_attention_heads, 8)
        self.assertEqual(config.num_key_value_heads, 2)
        self.assertEqual(config.head_dim, 64)
        self.assertEqual(config.max_position_embeddings, 2048)

    def test_registry_matches_public_dims(self):
        target = model_from_registry("Qwen/Qwen2.5-1.5B-Instruct")
        draft = model_from_registry("Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(target.vocab_size, 151936)
        self.assertEqual(draft.vocab_size, 151936)
        seven = model_from_registry("Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(seven.vocab_size, 152064)
        self.assertEqual(seven.num_key_value_heads, 4)
        # Analytic parameter count must land near the marketing name.
        self.assertLess(bm.estimate_model_params(target), 1.7e9)
        self.assertGreater(bm.estimate_model_params(target), 1.4e9)

    def test_unknown_model_offline_raises(self):
        with self.assertRaises(bm.ConfigError):
            bm.resolve_model_config("nobody/nothing", allow_download=False)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.target_7b = model_from_registry("Qwen/Qwen2.5-7B-Instruct")
        self.draft_05b = model_from_registry("Qwen/Qwen2.5-0.5B-Instruct")
        self.target_15b = model_from_registry("Qwen/Qwen2.5-1.5B-Instruct")
        self.target_14b = model_from_registry("Qwen/Qwen2.5-14B-Instruct")

    def report(self, target, draft=None, **kwargs):
        defaults = dict(
            draft_mode="draft_model" if draft else "none",
            gpu="t4",
            dtype="float16",
            batch_size=1,
            max_model_len=4096,
        )
        defaults.update(kwargs)
        options = bm.build_preflight_options(target, draft, **defaults)
        return bm.preflight_check(options)

    def codes(self, report):
        return {check.code: check.status for check in report.checks}

    def test_vocab_mismatch_blocks_7b_with_05b_draft(self):
        # The mismatch is detected from simulated HuggingFace config.json files,
        # mirroring Qwen2.5 7B (152064) + 0.5B (151936).
        with tempfile.TemporaryDirectory() as tmp:
            target = bm.ModelConfig.from_dir(write_config(Path(tmp) / "target", **QWEN_7B))
            draft = bm.ModelConfig.from_dir(write_config(Path(tmp) / "draft"))
        self.assertEqual((target.vocab_size, draft.vocab_size), (152064, 151936))
        report = self.report(target, draft, gpu="l4", dtype="bfloat16")
        self.assertFalse(report.ok)
        self.assertEqual(self.codes(report)["vocab_mismatch"], "fail")
        self.assertTrue(
            any("151936" in check.message and "152064" in check.message for check in report.failures)
        )
        # Both weight footprints are still estimated for the report.
        self.assertEqual(report.memory.draft_params, bm.estimate_model_params(draft))

    def test_vocab_mismatch_can_be_downgraded_for_diagnostics(self):
        options = bm.build_preflight_options(
            self.target_7b,
            self.draft_05b,
            draft_mode="draft_model",
            gpu="l4",
            dtype="bfloat16",
            batch_size=1,
            max_model_len=4096,
            allow_vocab_mismatch=True,
        )
        report = bm.preflight_check(options)
        self.assertEqual(self.codes(report)["vocab_mismatch"], "warn")
        self.assertTrue(report.ok)

    def test_matching_vocab_passes_on_t4(self):
        report = self.report(self.target_15b, self.draft_05b, max_model_len=8192)
        self.assertTrue(report.ok, report.format_text())
        self.assertEqual(self.codes(report)["vocab_match"], "pass")

    def test_t4_7b_fp16_blocked_on_weights(self):
        report = self.report(self.target_7b, None, gpu="t4", dtype="float16")
        self.assertFalse(report.ok)
        codes = self.codes(report)
        self.assertEqual(codes["weights_oom"], "fail")
        self.assertEqual(codes["oom"], "fail")
        self.assertGreater(report.memory.weight_gib, 14.0)

    def test_t4_bfloat16_blocked(self):
        report = self.report(self.target_15b, None, gpu="t4", dtype="bfloat16")
        self.assertFalse(report.ok)
        self.assertEqual(self.codes(report)["dtype_unsupported"], "fail")

    def test_a100_14b_8x8k_blocked(self):
        report = self.report(
            self.target_14b,
            None,
            gpu="a100-40gb",
            dtype="bfloat16",
            batch_size=8,
            max_model_len=8192,
        )
        self.assertFalse(report.ok)
        self.assertEqual(self.codes(report)["weights"], "pass")
        self.assertEqual(self.codes(report)["oom"], "fail")
        self.assertGreater(report.memory.kv_cache_gib, 10.0)

    def test_a100_14b_batch1_8k_passes(self):
        report = self.report(
            self.target_14b,
            None,
            gpu="a100-40gb",
            dtype="bfloat16",
            batch_size=1,
            max_model_len=8192,
        )
        self.assertTrue(report.ok, report.format_text())
        self.assertEqual(self.codes(report)["memory"], "pass")

    def test_context_length_and_draft_ratio_checks(self):
        report = self.report(self.target_15b, self.draft_05b, max_model_len=65536)
        self.assertFalse(report.ok)
        self.assertEqual(self.codes(report)["context_length"], "fail")
        with tempfile.TemporaryDirectory() as tmp:
            big = write_config(
                Path(tmp) / "big-draft",
                vocab_size=151936,
                hidden_size=2048,
                intermediate_size=11008,
                num_hidden_layers=36,
                num_attention_heads=16,
                num_key_value_heads=2,
                head_dim=128,
            )
            draft = bm.ModelConfig.from_dir(big)
        report = self.report(self.target_15b, draft)
        self.assertEqual(self.codes(report)["draft_larger_than_target"], "warn")

    def test_memory_formula_scales_with_batch_and_context(self):
        small = bm.estimate_memory(
            self.target_15b, None, weight_dtype="float16", batch_size=1, max_model_len=2048
        )
        large = bm.estimate_memory(
            self.target_15b, None, weight_dtype="float16", batch_size=8, max_model_len=8192
        )
        self.assertAlmostEqual(large.kv_cache_gib / small.kv_cache_gib, 32.0, places=6)
        self.assertGreater(large.total_gib, small.total_gib)
        self.assertAlmostEqual(small.weight_gib, large.weight_gib, places=6)

    def test_preflight_does_not_import_vllm(self):
        self.report(self.target_15b, self.draft_05b)
        self.assertNotIn("vllm", sys.modules)


class GoodputTests(unittest.TestCase):
    def test_truncates_at_first_stop_token(self):
        valid, hit = bm.goodput_tokens([10, 11, 12, 99, 13], [(12, 99)])
        self.assertEqual((valid, hit), (2, True))

    def test_picks_earliest_of_several_stops(self):
        valid, hit = bm.goodput_tokens([1, 2, 3, 4, 5], [(5,), (3,)])
        self.assertEqual((valid, hit), (2, True))

    def test_no_stop_counts_every_token(self):
        valid, hit = bm.goodput_tokens([1, 2, 3], [(9,)])
        self.assertEqual((valid, hit), (3, False))

    def test_text_stop_fallback_uses_tokenizer(self):
        tokenizer = FakeTokenizer(
            encode_map={"Paris.": [1, 2]},
            decode_map={1: "Par", 2: "is.", 7: "\n", 8: "foo"},
        )
        valid, hit = bm.goodput_tokens([1, 2, 7, 8], (), tokenizer=tokenizer, stop_strings=("\n",))
        self.assertEqual((valid, hit), (2, True))

    def test_stop_sequence_tokenization(self):
        tokenizer = FakeTokenizer(encode_map={"\n": [99], "\n\n": [99, 99]})
        self.assertEqual(bm.resolve_stop_sequences(tokenizer, ["\n", "\n\n"]), ((99,), (99, 99)))

    def test_aggregate_exposes_discarded_tokens(self):
        records = [
            bm.RequestTelemetry("a", output_tokens=10, goodput_tokens=6, stop_hit=True),
            bm.RequestTelemetry("b", output_tokens=8, goodput_tokens=8, stop_hit=False),
        ]
        totals = bm.aggregate_goodput(records)
        self.assertEqual(totals["output_tokens"], 18)
        self.assertEqual(totals["goodput_tokens"], 14)
        self.assertEqual(totals["discarded_tokens"], 4)
        self.assertEqual(totals["stop_hits"], 1)

    def test_nq_open_rows_get_stop_sequences(self):
        tokenizer = FakeTokenizer(encode_map={"\n": [99], "\n\n": [99, 99]})
        requests = bm.requests_from_rows(
            [dict(question="Who wrote Dune?")],
            mode="nq_open",
            tokenizer=tokenizer,
            max_tokens=8,
        )
        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertIn("Who wrote Dune?", request.prompt)
        self.assertEqual(request.stop_token_sequences, ((99,), (99, 99)))
        self.assertEqual(request.max_tokens, 8)

    def test_fixed_length_override_sets_ignore_eos(self):
        requests = bm.requests_from_rows(
            [dict(prompt="hello", max_tokens=256)],
            mode="prompt_jsonl",
            fixed_output_length=32,
        )
        self.assertEqual(requests[0].max_tokens, 32)
        self.assertTrue(requests[0].ignore_eos)


class TelemetryTests(unittest.TestCase):
    def test_zero_acceptance_is_flagged_not_averaged_away(self):
        records = [
            bm.RequestTelemetry(
                "req-0", output_tokens=255, goodput_tokens=255, e2e_ms=23850.0,
                drafted=2265, accepted=0, acceptance=0.0, rounds=255,
            ),
            bm.RequestTelemetry(
                "req-1", output_tokens=40, goodput_tokens=40, e2e_ms=900.0,
                drafted=100, accepted=60, acceptance=0.6, rounds=40,
            ),
        ]
        summary = bm.summarize_telemetry(records, wall_seconds=10.0)
        self.assertEqual(summary.zero_acceptance_requests, ["req-0"])
        self.assertTrue(records[0].zero_acceptance)
        self.assertIn("zero_acceptance", records[0].alerts)
        self.assertFalse(records[1].zero_acceptance)
        # The old bench.py reported 0.3 pooled; the collapse is visible now.
        self.assertAlmostEqual(summary.acceptance, 60 / 2365)
        self.assertAlmostEqual(summary.acceptance_excluding_zero_acceptance, 0.6)
        self.assertTrue(any(alert.kind == "zero_acceptance" for alert in summary.alerts))

    def test_straggler_request_detected(self):
        records = make_records(count=3)
        records[2].e2e_ms = 5000.0
        records[2].itl_ms = [40.0, 40.0, 40.0]
        summary = bm.summarize_telemetry(records, wall_seconds=6.0)
        self.assertEqual(summary.straggler_requests, ["req-2"])
        self.assertTrue(records[2].is_straggler)
        self.assertIn("straggler", records[2].alerts)
        self.assertEqual(records[0].alerts, [])

    def test_low_acceptance_outlier(self):
        records = make_records(count=3)
        for record in records:
            record.drafted = 12
            record.accepted = 7
            record.acceptance = 7 / 12
        records[2].accepted = 1
        records[2].acceptance = 1 / 12
        summary = bm.summarize_telemetry(records, wall_seconds=1.0)
        self.assertTrue(
            any(
                alert.kind == "low_acceptance" and alert.request_id == "req-2"
                for alert in summary.alerts
            )
        )

    def test_summary_uses_goodput_for_throughput(self):
        records = [bm.RequestTelemetry("a", output_tokens=10, goodput_tokens=4, e2e_ms=100.0)]
        summary = bm.summarize_telemetry(records, wall_seconds=2.0)
        self.assertEqual(summary.goodput_tokens, 4)
        self.assertEqual(summary.discarded_tokens, 6)
        self.assertAlmostEqual(summary.goodput_tokens_per_s, 2.0)
        self.assertAlmostEqual(summary.output_tokens_per_s, 5.0)
        self.assertAlmostEqual(summary.requests_per_s, 0.5)

    def test_percentile_matches_numpy_style(self):
        self.assertEqual(bm.percentile([], 0.95), None)
        self.assertEqual(bm.percentile([5.0], 0.95), 5.0)
        self.assertAlmostEqual(bm.percentile([0.0, 10.0], 0.5), 5.0)
        self.assertAlmostEqual(bm.percentile([1.0, 2.0, 3.0, 4.0], 0.95), 3.85)


class DynamicGammaTests(unittest.TestCase):
    def test_controller_stays_on_grid_and_never_restarts(self):
        controller = bm.DynamicGammaController(max_speculative_tokens=8)
        session = controller.begin_request("req-0", prompt_tokens=128, batch_size=1)
        seen = []
        for _ in range(6):
            plan = session.begin_round()
            seen.append(plan.gamma)
            self.assertIn(plan.gamma, bm.GAMMA_GRID)
            self.assertLessEqual(plan.gamma, 8)
            session.finish_round(
                plan, drafted=plan.gamma, accepted=plan.gamma, committed=max(plan.gamma, 1)
            )
        self.assertEqual(controller.restarts, 0)
        self.assertGreater(seen[-1], 1)  # sustained acceptance justifies speculation
        self.assertGreater(controller.estimator.survival(1), 0.95)

    def test_zero_acceptance_collapses_to_pure_ar(self):
        controller = bm.DynamicGammaController(max_speculative_tokens=8)
        session = controller.begin_request("req-1", prompt_tokens=64)
        plan = session.begin_round()
        self.assertGreater(plan.gamma, 0)
        for _ in range(8):
            plan = session.begin_round()
            session.finish_round(plan, drafted=plan.gamma, accepted=0, committed=1)
        plan = session.begin_round()
        self.assertEqual(plan.gamma, 0)
        self.assertEqual(plan.reason, "policy")
        self.assertTrue(plan.should_break(0))  # nothing to draft: target step only

    def test_early_break_truncates_proposals(self):
        controller = bm.DynamicGammaController(max_speculative_tokens=8, forced_gamma=3)
        session = controller.begin_request("req-2")
        plan = session.begin_round()
        self.assertEqual(plan.gamma, 3)
        self.assertFalse(session.on_draft_step(plan, 0))
        self.assertFalse(session.on_draft_step(plan, 1))
        self.assertTrue(session.on_draft_step(plan, 2))
        self.assertTrue(session.on_draft_step(plan, 3))
        controller = bm.DynamicGammaController(max_speculative_tokens=8, forced_gamma=0)
        plan = controller.begin_request("req-3").begin_round()
        self.assertEqual(plan.gamma, 0)
        self.assertTrue(plan.should_break(0))

    def test_warmup_gate_runs_pure_ar_first(self):
        controller = bm.DynamicGammaController(max_speculative_tokens=8, warmup_tokens=6)
        session = controller.begin_request("req-4", prompt_tokens=32)
        first = session.begin_round()
        self.assertEqual((first.gamma, first.reason), (0, "warmup_ar"))
        session.finish_round(first, drafted=0, accepted=0, committed=6)
        second = session.begin_round()
        self.assertIn(second.gamma, bm.GAMMA_GRID)
        self.assertNotEqual(second.reason, "warmup_ar")

    def test_static_fallback_uses_full_max_slots(self):
        controller = bm.StaticGammaController(5, max_speculative_tokens=8)
        session = controller.begin_request("req-5")
        plan = session.begin_round()
        self.assertEqual((plan.gamma, plan.max_speculative_tokens), (5, 8))
        self.assertFalse(plan.should_break(3))
        self.assertTrue(plan.should_break(4))
        self.assertEqual(controller.restarts, 0)

    def test_prefix_survival_tracks_positions(self):
        estimator = bm.PrefixSurvivalEstimator(max_gamma=8, prior_weight=0.0)
        estimator.observe(drafted=4, accepted=2)
        self.assertEqual(estimator.survival(1), 1.0)
        self.assertEqual(estimator.survival(2), 1.0)
        self.assertEqual(estimator.survival(3), 0.0)
        self.assertEqual(estimator.expected_tokens(3), 3.0)
        self.assertEqual(estimator.rounds, 1)

    def test_gamma_grid_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            bm.GammaGrid((0, 3, 9), max_speculative_tokens=8)
        with self.assertRaises(ValueError):
            bm.RoundPlan(9, 8)
        self.assertEqual(bm.gamma_sweep_plan(), [{"gamma": g, "draft_steps": g} for g in bm.GAMMA_GRID])


class JsonlResumeTests(unittest.TestCase):
    def test_append_read_and_completed_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "requests.jsonl"
            store = bm.JsonlStore(path)
            run = bm.RunSpec(
                model="Qwen/Qwen2.5-1.5B-Instruct",
                draft_model="Qwen/Qwen2.5-0.5B-Instruct",
                draft_mode="draft_model",
                input_mode="spec_bench",
                batch_size=1,
                temperature=0.0,
                max_tokens=16,
                max_model_len=1024,
                dtype="float16",
                cudagraph_mode="DEFAULT",
                gamma=3,
            )
            store.append_telemetry(run, 0, bm.RequestTelemetry("r0", output_tokens=3))
            store.append_telemetry(run, 1, bm.RequestTelemetry("r1", output_tokens=3))
            store.append_summary(run, bm.summarize_telemetry([], wall_seconds=1.0))
            self.assertEqual(store.completed_indices(run.run_id), {0, 1})
            self.assertEqual(len(store.records()), 3)
            self.assertEqual(len(bm.read_jsonl(path)), 3)
            # Every append is a complete line.
            self.assertTrue(path.read_text().endswith("\n"))

    def test_partial_trailing_line_is_repaired_and_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            path.write_text('{"record_type":"request","run_id":"x","request_index":0}\n{"record_type":"req')
            self.assertEqual(len(bm.read_jsonl(path)), 1)
            removed = bm.repair_jsonl_tail(path)
            self.assertGreater(removed, 0)
            self.assertTrue(path.read_text().endswith("\n"))
            bm.append_jsonl(path, dict(record_type="request", run_id="x", request_index=1))
            records = bm.read_jsonl(path)
            self.assertEqual([r["request_index"] for r in records], [0, 1])
            self.assertEqual(bm.repair_jsonl_tail(path), 0)

    def test_failed_requests_do_not_mark_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = bm.JsonlStore(Path(tmp) / "r.jsonl")
            run = bm.RunSpec(
                model="m", draft_model=None, draft_mode="none", input_mode="spec_bench",
                batch_size=1, temperature=0.0, max_tokens=8, max_model_len=512,
                dtype="float16", cudagraph_mode="NONE", gamma=0,
            )
            store.append_telemetry(run, 0, bm.RequestTelemetry("r0"), error="CUDA OOM")
            store.append_telemetry(run, 1, bm.RequestTelemetry("r1"))
            self.assertEqual(store.completed_indices(run.run_id), {1})


class MatrixTests(unittest.TestCase):
    def test_cross_product_dedupes_and_ids_are_stable(self):
        config = bm.MatrixConfig(
            batches=(1, 2),
            temperatures=(0.0, 0.6),
            dtypes=("float16", "bfloat16"),
            cudagraph_modes=("DEFAULT", "NONE"),
            gammas=(0, 3, 8),
            max_tokens=32,
        )
        specs = bm.build_matrix(config)
        self.assertEqual(len(specs), 2 * 2 * 2 * 2 * 3)
        self.assertEqual(len({spec.run_id for spec in specs}), len(specs))
        self.assertEqual(bm.build_matrix(config)[0].run_id, specs[0].run_id)
        self.assertTrue(all(s.draft_model for s in specs))

    def test_dynamic_gamma_and_fixed_length_modes(self):
        dynamic = bm.build_matrix(
            bm.MatrixConfig(dynamic_gamma=True, num_speculative_tokens=8, batches=(1,))
        )
        self.assertEqual(len(dynamic), 1)
        self.assertTrue(dynamic[0].dynamic_gamma)
        self.assertIsNone(dynamic[0].gamma)
        self.assertIn("gdyn8", dynamic[0].run_id)
        lengths = bm.build_matrix(
            bm.MatrixConfig(input_mode="fixed_length", fixed_output_lengths=(8, 32), gammas=(3,))
        )
        self.assertEqual([spec.max_tokens for spec in lengths], [8, 32])
        self.assertEqual([spec.fixed_output_length for spec in lengths], [8, 32])
        with self.assertRaises(ValueError):
            bm.build_matrix(bm.MatrixConfig(input_mode="fixed_length"))

    def test_engine_kwargs_per_draft_mode(self):
        base = dict(model="target", max_model_len=8192, dtype="bfloat16")
        draft = bm.EngineOptions(draft_model="draft", draft_mode="draft_model", num_speculative_tokens=8, **base)
        kwargs = bm.build_engine_kwargs(draft)
        self.assertEqual(kwargs["speculative_config"]["method"], "draft_model")
        self.assertEqual(kwargs["speculative_config"]["num_speculative_tokens"], 8)
        self.assertEqual(kwargs["compilation_config"]["cudagraph_mode"], "FULL_AND_PIECEWISE")
        self.assertEqual(kwargs["dtype"], "bfloat16")
        self.assertEqual(kwargs["max_model_len"], 8192)

        eager = bm.build_engine_kwargs(
            bm.EngineOptions(draft_mode="none", cudagraph_mode="NONE", **base)
        )
        self.assertNotIn("speculative_config", eager)
        self.assertEqual(eager["compilation_config"]["cudagraph_mode"], "NONE")
        self.assertEqual(eager["compilation_config"]["mode"], 0)

        eagle = bm.build_engine_kwargs(
            bm.EngineOptions(draft_model="eagle-head", draft_mode="eagle", **base)
        )
        self.assertEqual(eagle["speculative_config"]["method"], "eagle")
        self.assertEqual(eagle["speculative_config"]["model"], "eagle-head")

        ngram = bm.build_engine_kwargs(
            bm.EngineOptions(draft_mode="ngram", prompt_lookup_max=5, **base)
        )
        self.assertEqual(ngram["speculative_config"]["prompt_lookup_max"], 5)
        with self.assertRaises(ValueError):
            bm.build_speculative_config(bm.EngineOptions(model="m", draft_mode="draft_model"))

    def test_prompt_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            rows = [
                dict(request_id="p0", prompt_token_ids=[5, 6, 7], max_tokens=4, stop=["\n"]),
                dict(request_id="p1", prompt="hello", temperature=0.6),
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            loaded = bm.load_prompt_jsonl(path)
            requests = bm.requests_from_rows(loaded, mode="prompt_jsonl")
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0].prompt_token_ids, (5, 6, 7))
        self.assertEqual(requests[0].max_tokens, 4)
        self.assertEqual(requests[1].prompt, "hello")
        self.assertAlmostEqual(requests[1].temperature, 0.6)

    def test_preflight_only_cli_runs_without_vllm(self):
        base = [
            sys.executable,
            str(CODE_DIR / "bench_vllm_matrix.py"),
            "--preflight-only",
            "--offline-configs",
            "--gpu",
            "t4",
            "--dtype",
            "float16",
            "--max-model-len",
            "8192",
        ]
        ok = subprocess.run(
            base + ["--model", "Qwen/Qwen2.5-1.5B-Instruct",
                    "--draft-model", "Qwen/Qwen2.5-0.5B-Instruct",
                    "--draft-mode", "draft_model"],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("verdict: OK", ok.stdout)

        blocked = subprocess.run(
            base + ["--model", "Qwen/Qwen2.5-7B-Instruct", "--draft-mode", "none"],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(blocked.returncode, 2, blocked.stderr)
        self.assertIn("weights_oom", blocked.stdout)

    def test_print_matrix_cli(self):
        result = subprocess.run(
            [
                sys.executable, str(CODE_DIR / "bench_vllm_matrix.py"),
                "--print-matrix", "--offline-configs",
                "--draft-mode", "none", "--batch", "1", "2", "--limit", "4",
            ],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        matrix = json.loads(result.stdout)
        self.assertEqual(len(matrix), 2)
        self.assertTrue(all(run["draft_mode"] == "none" for run in matrix))


# ---------------------------------------------------------------------------
# Mock engine: offline end-to-end telemetry
# ---------------------------------------------------------------------------


class MockOutput:
    def __init__(self, request_id, token_ids, finished, drafted, accepted, gammas=None, finish_reason=None):
        self.request_id = request_id
        self.outputs = [SimpleNamespace(token_ids=list(token_ids), finish_reason=finish_reason)]
        self.finished = finished
        self.spec_counts = (drafted, accepted)
        self.gammas = list(gammas or [])


class MockEngine:
    """Implements the vLLM async-loop protocol used by :class:`RequestRunner`."""

    def __init__(self, scripts):
        self.scripts = scripts
        self.pending = {}
        self.gamma_controller = None
        self.added = []

    def add_request(self, request_id, prompt, params):
        self.pending[request_id] = 0
        self.added.append((request_id, prompt, params))

    def has_unfinished_requests(self):
        return bool(self.pending)

    def step(self):
        outputs = []
        for request_id in list(self.pending):
            script = self.scripts[request_id]
            index = self.pending[request_id]
            step = script[index]
            self.pending[request_id] = index + 1
            finished = bool(step.get("finished", index == len(script) - 1))
            outputs.append(
                MockOutput(
                    request_id,
                    step["token_ids"],
                    finished,
                    step.get("drafted", 0),
                    step.get("accepted", 0),
                    step.get("gammas"),
                    step.get("finish_reason", "stop" if finished else None),
                )
            )
            if finished:
                self.pending.pop(request_id)
        return outputs


class FakeClock:
    def __init__(self, start=0.0, tick=0.01):
        self.now = start
        self.tick = tick

    def __call__(self):
        self.now += self.tick
        return self.now


class RunnerTests(unittest.TestCase):
    def test_per_request_telemetry_and_goodput(self):
        scripts = {
            "req-a": [
                dict(token_ids=[1, 2], drafted=2, accepted=2, gammas=[2]),
                dict(token_ids=[1, 2, 7], drafted=3, accepted=1, gammas=[3]),
                dict(token_ids=[1, 2, 7, 9], drafted=2, accepted=0, finished=True, gammas=[1]),
            ]
        }
        engine = MockEngine(scripts)
        runner = bm.RequestRunner(engine, tokenizer=None, clock=FakeClock(), sampling_factory=lambda r: dict())
        request = bm.BenchRequest(
            request_id="req-a",
            prompt_token_ids=(11, 12, 13),
            max_tokens=8,
            stop_token_sequences=((7,),),
        )
        result = runner.run([request])
        self.assertEqual(len(result.records), 1)
        telemetry = result.records[0]
        self.assertEqual(telemetry.output_tokens, 4)
        self.assertEqual(telemetry.goodput_tokens, 2)  # tokens 7 and 9 are past the stop
        self.assertTrue(telemetry.stop_hit)
        self.assertEqual(telemetry.committed_per_round, [2, 1, 1])
        self.assertEqual(telemetry.rounds, 3)
        self.assertEqual((telemetry.drafted, telemetry.accepted), (7, 3))
        self.assertAlmostEqual(telemetry.acceptance, 3 / 7)
        self.assertEqual(telemetry.dynamic_gamma, [2, 3, 1])
        self.assertEqual(telemetry.spec_counts_source, "engine_per_request")
        self.assertEqual(telemetry.prompt_tokens, 3)
        self.assertEqual(telemetry.output_hash, bm.hash_token_ids([1, 2, 7, 9]))
        self.assertIsNotNone(telemetry.ttft_ms)
        self.assertIsNotNone(telemetry.e2e_ms)
        self.assertGreaterEqual(telemetry.e2e_ms, telemetry.ttft_ms)
        self.assertEqual(len(telemetry.itl_ms), 3)
        # Tokens delivered in the same engine step share a timestamp (0 ms ITL),
        # exactly like bench.py's metric sampling.
        self.assertTrue(all(value >= 0 for value in telemetry.itl_ms))
        self.assertTrue(any(value > 0 for value in telemetry.itl_ms))
        summary = result.summary()
        self.assertAlmostEqual(summary.goodput_tokens_per_s, 2 / result.wall_seconds)

    def test_batch_with_zero_acceptance_request_is_flagged(self):
        scripts = {
            "req-ok": [
                dict(token_ids=[1], drafted=2, accepted=2),
                dict(token_ids=[1, 2], drafted=2, accepted=1, finished=True),
            ],
            "req-collapse": [
                dict(token_ids=[3], drafted=8, accepted=0),
                dict(token_ids=[3, 4], drafted=8, accepted=0, finished=True),
            ],
        }
        engine = MockEngine(scripts)
        runner = bm.RequestRunner(
            engine,
            tokenizer=None,
            clock=FakeClock(tick=0.5),
            sampling_factory=lambda r: dict(),
        )
        requests = [
            bm.BenchRequest(request_id=rid, prompt_token_ids=(1,), max_tokens=2)
            for rid in ("req-ok", "req-collapse")
        ]
        result = runner.run(requests)
        summary = result.summary()
        self.assertEqual(summary.zero_acceptance_requests, ["req-collapse"])
        self.assertIn("zero_acceptance", result.records[1].alerts)
        self.assertAlmostEqual(summary.acceptance, 3 / 20)
        self.assertAlmostEqual(summary.acceptance_excluding_zero_acceptance, 3 / 4)

    def test_execute_matrix_resumes_from_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompts = Path(tmp) / "prompts.jsonl"
            prompts.write_text(
                "\n".join(
                    json.dumps(dict(request_id=f"p{i}", prompt_token_ids=[1, 2, 3], max_tokens=2))
                    for i in range(3)
                )
                + "\n"
            )
            output = Path(tmp) / "requests.jsonl"
            args = bm._parse_args(
                [
                    "--model", "Qwen/Qwen2.5-1.5B-Instruct",
                    "--draft-model", "Qwen/Qwen2.5-0.5B-Instruct",
                    "--draft-mode", "draft_model",
                    "--gpu", "t4",
                    "--dtype", "float16",
                    "--batch", "2",
                    "--input", "prompt_jsonl",
                    "--prompt-jsonl", str(prompts),
                    "--output", str(output),
                    "--offline-configs",
                ]
            )
            specs = bm.build_matrix(bm._matrix_config(args))
            rows = bm.load_prompt_jsonl(prompts)
            builds = []

            def fake_runner(engine, tokenizer):
                return bm.RequestRunner(
                    engine, tokenizer, clock=FakeClock(), sampling_factory=lambda request: {}
                )

            def factory(options):
                builds.append(options)
                scripts = {
                    f"p{i}": [
                        dict(token_ids=[9], drafted=1, accepted=1),
                        dict(token_ids=[9, 9], drafted=1, accepted=1, finished=True),
                    ]
                    for i in range(3)
                }
                return MockEngine(scripts)

            first = bm.execute_matrix(
                specs, args, store=bm.JsonlStore(output), engine_factory=factory,
                prompt_rows=rows, runner_factory=fake_runner,
            )
            self.assertEqual(first[specs[0].run_id]["status"], "ok")
            self.assertEqual(len(builds), 1)
            stored = bm.read_jsonl(output)
            request_lines = [line for line in stored if line["record_type"] == "request"]
            self.assertEqual(len(request_lines), 3)
            self.assertEqual({line["request_index"] for line in request_lines}, {0, 1, 2})
            summary_line = [line for line in stored if line["record_type"] == "run_summary"]
            self.assertEqual(len(summary_line), 1)

            second = bm.execute_matrix(
                specs, args, store=bm.JsonlStore(output), engine_factory=factory,
                prompt_rows=rows, runner_factory=fake_runner,
            )
            self.assertEqual(second[specs[0].run_id]["status"], "resumed")
            self.assertEqual(len(builds), 1)  # no engine rebuild on resume
            self.assertEqual(
                len([line for line in bm.read_jsonl(output) if line["record_type"] == "request"]), 3
            )

    def test_execute_matrix_skips_preflight_blocked_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            args = bm._parse_args(
                [
                    "--model", "Qwen/Qwen2.5-7B-Instruct",
                    "--draft-mode", "none",
                    "--gpu", "t4",
                    "--dtype", "float16",
                    "--batch", "1",
                    "--output", str(output),
                    "--offline-configs",
                    "--limit", "1",
                ]
            )
            specs = bm.build_matrix(bm._matrix_config(args))
            built = []
            results = bm.execute_matrix(
                specs, args, store=bm.JsonlStore(output),
                engine_factory=lambda options: built.append(options) or MockEngine({}),
            )
            self.assertEqual(results[specs[0].run_id]["status"], "preflight_blocked")
            self.assertEqual(built, [])
            records = bm.read_jsonl(output)
            self.assertEqual([record["record_type"] for record in records], ["preflight"])
            self.assertFalse(records[0]["report"]["ok"])


if __name__ == "__main__":
    unittest.main()

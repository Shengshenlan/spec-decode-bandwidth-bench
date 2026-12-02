"""Offline unit tests for :mod:`stage2_matrix_experiment` (stdlib unittest / pytest).

None of these tests touch a GPU, vLLM, ``datasets`` or the network: the vLLM
engine is a mock with the same ``add_request``/``step``/``get_tokenizer``
protocol, datasets are plain dicts, and the subprocess launcher is a fake
``subprocess.run``.  Coverage:

* ``--dry-run`` / ``--preflight-only`` CLI (plan, request counts, CCU estimate)
* the five model presets and their vocabulary/OOM preflight verdicts
* prompt construction and truncation for all five suites
* subprocess-isolated engine scheduling and per-request atomic JSONL output
* run-aware resume, straggler and zero-acceptance detection
"""

from __future__ import annotations

import contextlib
import io
import json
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
import stage2_matrix_experiment as s2  # noqa: E402

FAKE_SPEC_BENCH_ROWS = [
    dict(
        item_id=f"sb-{index}",
        category=category,
        turns=[dict(role="user", content=f"{category} prompt number {index}")],
    )
    for index, category in enumerate(s2.SPEC_BENCH_TASKS)
] + [
    dict(item_id="sb-extra-1", category="mt-bench", prompt="Multi-turn chat prompt"),
    dict(item_id="sb-extra-2", category="unknown-category", prompt="Plain question prompt"),
]

FAKE_NQ_ROWS = [
    dict(question=f"What is entity {index}?", answer=[f"entity {index}"])
    for index in range(5)
]


# ---------------------------------------------------------------------------
# Mock engine (same async-loop protocol the real vLLM engine exposes)
# ---------------------------------------------------------------------------


class MockOutput:
    def __init__(self, request_id, token_ids, finished, drafted, accepted):
        self.request_id = request_id
        self.outputs = [SimpleNamespace(token_ids=list(token_ids), finish_reason="stop" if finished else None)]
        self.finished = finished
        self.spec_counts = (drafted, accepted)
        self.gammas: list = []


class _EngineCore:
    def __init__(self, owner: "MockEngine") -> None:
        self.owner = owner

    def shutdown(self) -> None:
        self.owner.shutdown_calls += 1


class MockEngine:
    """Two-step greedy engine; ``zero_accept`` request ids always accept 0."""

    def __init__(self, zero_accept=(), drafted=2, accepted=1):
        self.zero_accept = set(zero_accept)
        self.drafted = drafted
        self.accepted = accepted
        self.pending: dict = {}
        self.added: list = []
        self.shutdown_calls = 0
        self.llm_engine = SimpleNamespace(engine_core=_EngineCore(self))

    def get_tokenizer(self):
        return None

    def add_request(self, request_id, prompt, params):
        self.pending[request_id] = 0
        self.added.append((request_id, prompt, params))

    def has_unfinished_requests(self):
        return bool(self.pending)

    def step(self):
        outputs = []
        for request_id in list(self.pending):
            index = self.pending[request_id]
            finished = index >= 1
            token_ids = [7] if not finished else [7, 8]
            accepted = 0 if request_id in self.zero_accept else self.accepted
            outputs.append(MockOutput(request_id, token_ids, finished, self.drafted, accepted))
            if finished:
                self.pending.pop(request_id)
            else:
                self.pending[request_id] = index + 1
        return outputs


class FakeClock:
    def __init__(self, start=0.0, step=0.1):
        self.now = start
        self.step_size = step

    def __call__(self):
        self.now += self.step_size
        return self.now


def mock_runner_factory(clock=None):
    clock = clock or FakeClock()
    return lambda engine, tokenizer: bm.RequestRunner(
        engine, tokenizer, clock=clock, sampling_factory=lambda request: {}
    )


def fake_invoker(engine_factory, runner_factory=None, calls=None):
    """An invoker that executes the worker job in-process with a mock engine."""

    def invoke(job, prompts_path, output_path, tmp_out):
        if calls is not None:
            calls.append(job)
        rows = s2.read_prompt_rows(prompts_path)
        return s2.run_engine_job(
            job, rows, output_path, engine_factory=engine_factory,
            runner_factory=runner_factory or mock_runner_factory(),
            stdout=lambda line: None,
        )

    return invoke


def ok_preflight(engine, **kwargs):
    return s2.preflight_for_engine(
        engine, gpu=kwargs.get("gpu", "l4"), allow_download=False, **{
            key: value
            for key, value in kwargs.items()
            if key in ("batch_size", "available_gib", "allow_vocab_mismatch", "target_config", "draft_config")
        }
    )


# ---------------------------------------------------------------------------
# 1. Dry run / CLI
# ---------------------------------------------------------------------------


class DryRunTests(unittest.TestCase):
    def test_dry_run_json_plan_counts_and_ccu(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = s2.main(
                [
                    "--dry-run", "--json",
                    "--models", "M1", "M4_ngram",
                    "--suites", "spec_bench", "nq_open", "long_ctx",
                    "--gammas", "0", "3",
                ]
            )
        self.assertEqual(code, 0)
        plan = json.loads(out.getvalue())
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["total_engines"], 4)  # M1 and M4_ngram, gamma 0 and 3
        per_engine = 480 + 100 + 2 * 3  # spec_bench + nq_open + 3 long-context lengths
        self.assertEqual(plan["total_requests"], per_engine * 4)
        self.assertEqual(plan["total_runs"], 4 * (1 + 1 + 3))
        self.assertGreater(plan["ccu_estimate"], 0.0)
        self.assertGreater(plan["estimated_minutes"], 0.0)
        self.assertEqual([run["suite"] for run in plan["runs"]].count("long_ctx"), 12)

    def test_dry_run_does_not_import_gpu_or_dataset_libraries(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            # Use suites with built-in prompts so no dataset import is even tempting.
            s2.main(["--dry-run", "--models", "M3", "--suites", "fixed_len", "long_ctx"])
        for module in ("torch", "vllm", "datasets"):
            self.assertNotIn(module, sys.modules, f"--dry-run imported {module}")
        self.assertIn("Stage 2 matrix plan", out.getvalue())

    def test_cli_dry_run_subprocess_is_self_contained(self):
        result = subprocess.run(
            [
                sys.executable, str(CODE_DIR / "stage2_matrix_experiment.py"),
                "--dry-run", "--json", "--models", "M1", "--suites", "nq_open",
                "--gammas", "0", "3",
            ],
            capture_output=True, text=True, cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["total_requests"], 200)
        self.assertEqual(plan["total_engines"], 2)
        self.assertIn("M1", [preset["key"] for preset in plan["models"]])

    def test_preflight_only_cli_exits_2_when_blocked(self):
        result = subprocess.run(
            [
                sys.executable, str(CODE_DIR / "stage2_matrix_experiment.py"),
                "--preflight-only", "--models", "M4_ngram", "--suites", "nq_open",
                "--gpu", "t4", "--dtype", "float16", "--offline-configs", "--gammas", "0",
            ],
            capture_output=True, text=True, cwd=REPO_ROOT,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("BLOCKED", result.stdout)

    def test_unlimited_budget_zero_means_no_deferral(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            pump = s2.main(["--dry-run", "--json", "--suites", "nq_open", "--models", "M1",
                            "--gammas", "0", "--budget-minutes", "0"])
        self.assertEqual(pump, 0)


# ---------------------------------------------------------------------------
# 2. Model presets and preflight
# ---------------------------------------------------------------------------


class PresetTests(unittest.TestCase):
    def test_all_five_presets_are_defined(self):
        self.assertEqual(
            set(s2.MODEL_PRESETS), {"M1", "M2", "M3", "M4_ngram", "M4_eagle"}
        )
        self.assertEqual(s2.MODEL_PRESETS["M1"].target, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(s2.MODEL_PRESETS["M1"].draft_model, "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(s2.MODEL_PRESETS["M2"].target, "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(s2.MODEL_PRESETS["M3"].target, "meta-llama/Llama-3.2-3B-Instruct")
        self.assertEqual(s2.MODEL_PRESETS["M3"].draft_model, "meta-llama/Llama-3.2-1B-Instruct")
        self.assertEqual(s2.MODEL_PRESETS["M4_ngram"].draft_mode, "ngram")
        self.assertIsNone(s2.MODEL_PRESETS["M4_ngram"].draft_model)
        self.assertEqual(s2.MODEL_PRESETS["M4_eagle"].draft_mode, "eagle")
        self.assertEqual(s2.MODEL_PRESETS["M4_eagle"].draft_model, s2.DEFAULT_EAGLE_MODEL)

    def test_m4_alias_expands_and_eagle_override_applies(self):
        self.assertEqual(s2.resolve_model_keys(["M4"]), ["M4_ngram", "M4_eagle"])
        presets = s2.resolve_presets(["M4"], eagle_model="acme/EAGLE-Qwen-7B")
        eagle = [preset for preset in presets if preset.draft_mode == "eagle"][0]
        self.assertEqual(eagle.draft_model, "acme/EAGLE-Qwen-7B")
        with self.assertRaises(ValueError):
            s2.resolve_model_keys(["M9"])

    def test_engine_spec_maps_gamma_to_draft_mode(self):
        plan = s2.build_plan(models=["M1"], suites=["nq_open"], gammas=[0, 3], nq_open_limit=5)
        engines = {job.engine.gamma: job.engine for job in plan.jobs()}
        self.assertEqual(engines[0].draft_mode, "none")
        self.assertIsNone(engines[0].draft_model)
        self.assertEqual(engines[3].draft_mode, "draft_model")
        self.assertEqual(engines[3].draft_model, "Qwen/Qwen2.5-0.5B-Instruct")
        options = engines[3].engine_options_dict()
        self.assertEqual(options["num_speculative_tokens"], 3)
        self.assertEqual(options["model"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(options["draft_model"], "Qwen/Qwen2.5-0.5B-Instruct")

    def test_every_preset_passes_preflight_on_l4(self):
        plan = s2.build_plan(
            models=["M1", "M2", "M3", "M4_ngram", "M4_eagle"],
            suites=["spec_bench"],
            gammas=[0, 3],
            gpu="l4",
        )
        for job in plan.jobs():
            report = s2.preflight_for_engine(job.engine, gpu="l4", allow_download=False)
            self.assertTrue(report.ok, f"{job.engine.label}: {report.format_text()}")

    def test_m1_fits_t4_but_m4_is_blocked(self):
        m1 = s2.EngineSpec(
            preset="M1", target="Qwen/Qwen2.5-1.5B-Instruct",
            draft_model="Qwen/Qwen2.5-0.5B-Instruct", draft_mode="draft_model",
            gamma=3, dtype="float16", max_model_len=4096, num_speculative_tokens=3,
        )
        self.assertTrue(s2.preflight_for_engine(m1, gpu="t4", allow_download=False).ok)

        m4 = s2.EngineSpec(
            preset="M4_ngram", target="Qwen/Qwen2.5-7B-Instruct",
            draft_mode="ngram", gamma=3, dtype="float16", max_model_len=4096,
        )
        report = s2.preflight_for_engine(m4, gpu="t4", allow_download=False)
        self.assertFalse(report.ok)
        codes = {check.code for check in report.failures}
        self.assertIn("weights_oom", codes)
        self.assertIn("oom", codes)

    def test_vocab_mismatch_is_caught_before_loading_weights(self):
        # The Qwen 7B (152064) + 0.5B (151936) pair that vLLM refuses.
        bad = s2.EngineSpec(
            preset="M4_ngram", target="Qwen/Qwen2.5-7B-Instruct",
            draft_model="Qwen/Qwen2.5-0.5B-Instruct", draft_mode="draft_model",
            gamma=3, dtype="bfloat16", max_model_len=4096, num_speculative_tokens=3,
        )
        report = s2.preflight_for_engine(bad, gpu="l4", allow_download=False)
        self.assertFalse(report.ok)
        self.assertIn("vocab_mismatch", {check.code for check in report.failures})

        good = s2.EngineSpec(
            preset="M1", target="Qwen/Qwen2.5-1.5B-Instruct",
            draft_model="Qwen/Qwen2.5-0.5B-Instruct", draft_mode="draft_model",
            gamma=3, dtype="bfloat16", max_model_len=4096, num_speculative_tokens=3,
        )
        report = s2.preflight_for_engine(good, gpu="l4", allow_download=False)
        self.assertTrue(report.ok)
        self.assertIn("vocab_match", {check.code for check in report.checks})

    def test_eagle_head_config_is_best_effort(self):
        engine = s2.EngineSpec(
            preset="M4_eagle", target="Qwen/Qwen2.5-7B-Instruct",
            draft_model="some-org/not-in-registry", draft_mode="eagle",
            gamma=3, dtype="bfloat16", max_model_len=4096,
        )
        report = s2.preflight_for_engine(engine, gpu="l4", allow_download=False)
        self.assertTrue(report.ok, report.format_text())  # unknown head never crashes preflight


# ---------------------------------------------------------------------------
# 3. Prompt construction and truncation
# ---------------------------------------------------------------------------


class PromptTests(unittest.TestCase):
    def test_spec_bench_keeps_six_subtask_labels(self):
        rows = s2.normalize_spec_bench_rows(FAKE_SPEC_BENCH_ROWS)
        self.assertEqual(len(rows), len(FAKE_SPEC_BENCH_ROWS))
        self.assertEqual({row["task"] for row in rows}, set(s2.SPEC_BENCH_TASKS))
        self.assertEqual(len(s2.SPEC_BENCH_TASKS), 6)
        self.assertEqual(s2.SPEC_BENCH_TOTAL, 480)
        # Limited view preserves the original ordering and labels.
        limited = s2.normalize_spec_bench_rows(FAKE_SPEC_BENCH_ROWS, limit=3)
        self.assertEqual([row["task"] for row in limited], list(s2.SPEC_BENCH_TASKS)[:3])

    def test_task_label_aliases_and_keyword_inference(self):
        self.assertEqual(s2.canonical_task_label("MT-Bench"), "mt_bench")
        self.assertEqual(s2.canonical_task_label("gsm8k"), "math_reasoning")
        self.assertEqual(s2.canonical_task_label("retrieval_augmented"), "rag")
        self.assertEqual(s2.infer_task_label("Translate this sentence: hi"), "translation")
        self.assertEqual(s2.infer_task_label("Summarize: a long passage"), "summarization")
        self.assertEqual(s2.infer_task_label("How much do 3 pens cost?"), "math_reasoning")
        self.assertEqual(s2.infer_task_label("hello there"), "qa")
        self.assertEqual(s2.infer_task_label("hello", "unknown"), "qa")

    def test_spec_bench_flattens_multi_turn_prompts(self):
        row = dict(turns=[dict(role="user", content="first"), dict(role="assistant", content="second")])
        text = s2.flatten_prompt_text(row)
        self.assertIn("first", text)
        self.assertIn("second", text)

    def test_nq_open_rows_add_question_template_and_stops(self):
        rows = s2.normalize_nq_open_rows(FAKE_NQ_ROWS, limit=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["prompt"], "Question: What is entity 0?\nAnswer:")
        self.assertEqual(tuple(rows[0]["stop"]), bm.NQ_OPEN_STOP_STRINGS)
        self.assertEqual(rows[0]["task"], "qa")

    def test_fixed_length_reuses_one_prompt_batch_for_every_L(self):
        table = s2.normalize_fixed_length_rows(s2.FIXED_LENGTH_BASE_PROMPTS, (8, 256), count=4)
        self.assertEqual(set(table), {8, 256})
        for length, rows in table.items():
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(row["ignore_eos"] for row in rows))
            self.assertTrue(all(row["max_tokens"] == length for row in rows))
        self.assertEqual(
            [row["prompt"] for row in table[8]], [row["prompt"] for row in table[256]]
        )

    def test_long_context_prompt_lengths_are_2k_4k_8k(self):
        table = s2.normalize_long_context_rows(s2.LONG_CONTEXT_BASE_TEXT, (2048, 4096, 8192), count=1)
        lengths = {context: len(rows[0]["prompt"]) for context, rows in table.items()}
        self.assertGreaterEqual(lengths[2048], 2048 * 4)
        self.assertGreaterEqual(lengths[4096], 4096 * 4)
        self.assertGreaterEqual(lengths[8192], 8192 * 4)
        self.assertAlmostEqual(lengths[8192] / lengths[2048], 4.0, delta=0.5)
        self.assertEqual(table[8192][0]["task"], "rag")

    def test_plan_builds_all_five_suites_with_limits(self):
        plan = s2.build_plan(
            models=["M1"], suites=["spec_bench", "nq_open", "fixed_len", "long_ctx", "temp_check"],
            gammas=[0], spec_bench_limit=12, nq_open_limit=5,
            fixed_lengths=(8, 64), long_context_lengths=(2048, 8192), temp_check_limit=3,
        )
        runs = {run.run_id: run for run in plan.runs}
        self.assertEqual(runs["M1-g0-spec_bench"].request_count, 12)
        self.assertEqual(runs["M1-g0-nq_open"].request_count, 5)
        self.assertEqual(runs["M1-g0-fixed-L8"].request_count, len(s2.FIXED_LENGTH_BASE_PROMPTS))
        self.assertEqual(runs["M1-g0-fixed-L8"].fixed_output_length, 8)
        self.assertEqual(runs["M1-g0-long-ctx8192"].context_tokens, 8192)
        self.assertEqual(runs["M1-g0-temp_check-T0.6"].temperature, 0.6)
        self.assertEqual(runs["M1-g0-temp_check-T0.6"].request_count, 3)
        # One engine process serves every suite of the same engine signature.
        self.assertEqual(len(plan.jobs()), 1)
        by_suite = plan.requests_by_suite()
        self.assertEqual(
            by_suite,
            {
                "spec_bench": 12,
                "nq_open": 5,
                "fixed_len": 2 * len(s2.FIXED_LENGTH_BASE_PROMPTS),
                "long_ctx": 4,
                "temp_check": 3,
            },
        )
        self.assertEqual(plan.total_requests, 12 + 5 + 2 * len(s2.FIXED_LENGTH_BASE_PROMPTS) + 2 * 2 + 3)
        self.assertIn("requests by suite", plan.format_text())

    def test_materialized_rows_carry_stable_ids_and_metadata(self):
        plan = s2.build_plan(models=["M1"], suites=["nq_open"], gammas=[0], nq_open_limit=3)
        rows = s2.materialize_prompt_rows(plan, {"nq_open": FAKE_NQ_ROWS})
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["request_index"] for row in rows], [0, 1, 2])
        self.assertEqual(rows[0]["request_id"], "M1-g0-nq_open#0000")
        self.assertEqual(rows[0]["run_id"], "M1-g0-nq_open")
        self.assertEqual(rows[0]["metadata"]["task"], "qa")
        self.assertIsNotNone(rows[0]["metadata"]["prompt_id"])

    def test_temperature_and_fixed_length_overrides_reach_requests(self):
        plan = s2.build_plan(
            models=["M1"], suites=["fixed_len", "temp_check"], gammas=[0],
            fixed_lengths=(16,), temp_check_limit=2,
        )
        rows = s2.materialize_prompt_rows(plan, {"spec_bench": FAKE_SPEC_BENCH_ROWS})
        fixed_rows = [row for row in rows if row["suite"] == "fixed_len"]
        temp_rows = [row for row in rows if row["suite"] == "temp_check"]
        requests = bm.requests_from_rows(
            fixed_rows, mode="prompt_jsonl", fixed_output_length=16, temperature=0.0
        )
        self.assertTrue(all(request.ignore_eos for request in requests))
        self.assertTrue(all(request.max_tokens == 16 for request in requests))
        self.assertTrue(all(row["temperature"] == 0.6 for row in temp_rows))
        self.assertTrue(all(row["max_tokens"] == 128 for row in temp_rows))


# ---------------------------------------------------------------------------
# 4. Subprocess isolation and scheduling
# ---------------------------------------------------------------------------


class IsolationTests(unittest.TestCase):
    def test_engine_grouping_lets_ar_baselines_share_one_process(self):
        plan = s2.build_plan(models=["M4"], suites=["nq_open"], gammas=[0, 3], nq_open_limit=2)
        jobs = plan.jobs()
        # gamma=0 for M4_ngram and M4_eagle is the same engine signature.
        self.assertEqual(len(jobs), 3)
        shared = [job for job in jobs if job.engine.gamma == 0][0]
        self.assertEqual(len(shared.runs), 2)
        self.assertEqual({run.preset for run in shared.runs}, {"M4_ngram", "M4_eagle"})

    def test_invoke_worker_builds_isolated_command(self):
        captured = {}

        def fake_run(cmd, capture_output=False, text=False, timeout=None):
            captured["cmd"] = cmd
            out_path = Path(cmd[cmd.index("--worker-out") + 1])
            out_path.write_text(json.dumps(dict(status="ok", engine=dict(label="fake"))))
            return SimpleNamespace(returncode=0, stdout="worker ok\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            job = dict(engine=dict(preset="M1", target="t", label="M1-g0"), runs=[], warmup=True)
            result = s2.invoke_worker(
                job, Path(tmp) / "prompts.jsonl", Path(tmp) / "out.jsonl",
                Path(tmp) / "worker.json", runner=fake_run, stdout=lambda line: None,
            )
        self.assertEqual(result["status"], "ok")
        cmd = captured["cmd"]
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[1], str(Path(s2.__file__).resolve()))
        self.assertIn("--worker-job", cmd)
        self.assertIn("--output", cmd)
        payload = json.loads(cmd[cmd.index("--worker-job") + 1])
        self.assertEqual(payload["engine"]["label"], "M1-g0")

    def test_invoke_worker_surfaces_subprocess_failure(self):
        def fake_run(cmd, capture_output=False, text=False, timeout=None):
            return SimpleNamespace(returncode=1, stdout="", stderr="CUDA out of memory")

        with tempfile.TemporaryDirectory() as tmp:
            result = s2.invoke_worker(
                dict(engine=dict(label="M1-g0"), runs=[]),
                Path(tmp) / "p.jsonl", Path(tmp) / "o.jsonl", Path(tmp) / "w.json",
                runner=fake_run, stdout=lambda line: None,
            )
        self.assertEqual(result["status"], "error")
        self.assertIn("CUDA out of memory", result["stderr_tail"])

    def test_worker_shuts_engine_down_and_appends_per_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            plan = s2.build_plan(
                models=["M1"], suites=["nq_open"], gammas=[0], nq_open_limit=3, batch_size=3
            )
            rows = s2.materialize_prompt_rows(plan, {"nq_open": FAKE_NQ_ROWS})
            job = dict(
                engine=plan.jobs()[0].engine.to_dict(),
                runs=[dict(run.to_dict(), skip_indices=[]) for run in plan.jobs()[0].runs],
                warmup=False,
            )
            built = []

            def factory(options):
                built.append(options)
                return MockEngine()

            result = s2.run_engine_job(
                job, rows, output, engine_factory=factory,
                runner_factory=mock_runner_factory(), stdout=lambda line: None,
            )
            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(built), 1)
            self.assertEqual(built[0].model, "Qwen/Qwen2.5-1.5B-Instruct")
            self.assertEqual(built[0].draft_mode, "none")

            records = bm.read_jsonl(output)
            requests = [record for record in records if record["record_type"] == "request"]
            self.assertEqual(len(requests), 3)
            self.assertEqual({record["request_index"] for record in requests}, {0, 1, 2})
            telemetry = requests[0]["telemetry"]
            # Per-round committed token lengths are persisted (prefix-survival input).
            self.assertEqual(telemetry["committed_per_round"], [1, 1])
            self.assertEqual(telemetry["rounds"], 2)
            self.assertEqual(requests[0]["task"], "qa")
            self.assertIn("engine", requests[0])
            batches = [record for record in records if record["record_type"] == "batch_summary"]
            self.assertEqual(len(batches), 1)  # batch_size=3 -> one engine batch
            self.assertEqual(batches[0]["summary"]["requests"], 3)

    def test_worker_skips_completed_requests_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            plan = s2.build_plan(models=["M1"], suites=["nq_open"], gammas=[0], nq_open_limit=3)
            rows = s2.materialize_prompt_rows(plan, {"nq_open": FAKE_NQ_ROWS})
            job = dict(
                engine=plan.jobs()[0].engine.to_dict(),
                runs=[dict(run.to_dict(), skip_indices=[1]) for run in plan.jobs()[0].runs],
                warmup=False,
            )
            result = s2.run_engine_job(
                job, rows, output, engine_factory=lambda options: MockEngine(),
                runner_factory=mock_runner_factory(), stdout=lambda line: None,
            )
            executed = result["runs"][plan.runs[0].run_id]["executed"]
            self.assertEqual(executed, 2)
            indices = {
                record["request_index"]
                for record in bm.read_jsonl(output)
                if record["record_type"] == "request"
            }
            self.assertEqual(indices, {0, 2})


# ---------------------------------------------------------------------------
# 5. Resume, straggler and zero-acceptance detection through the driver
# ---------------------------------------------------------------------------


class DriverTests(unittest.TestCase):
    def _plan(self, limit=3):
        return s2.build_plan(
            models=["M1"], suites=["nq_open"], gammas=[0], nq_open_limit=limit, gpu="l4"
        )

    def _rows(self, plan):
        return s2.materialize_prompt_rows(plan, {"nq_open": FAKE_NQ_ROWS})

    def test_execute_plan_runs_engine_then_resumes_without_relaunch(self):
        plan = self._plan()
        rows = self._rows(plan)
        calls = []
        engines = []

        def factory(options):
            engines.append(options)
            return MockEngine()

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            first = s2.execute_plan(
                plan, output_path=output, prompt_rows=rows,
                invoker=fake_invoker(factory, calls=calls),
                preflight_fn=ok_preflight, stdout=lambda line: None,
            )
            self.assertEqual(first["runs"][plan.runs[0].run_id]["status"], "ok")
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(engines), 1)
            record_types = [record["record_type"] for record in bm.read_jsonl(output)]
            self.assertEqual(record_types.count("request"), 3)
            self.assertEqual(record_types.count("run_summary"), 1)
            self.assertEqual(
                [record["record_type"] for record in bm.read_jsonl(output)].count("batch_summary"), 3
            )  # batch_size=1 -> one summary per request
            telemetry_flags = [
                record["telemetry"]["alerts"]
                for record in bm.read_jsonl(output)
                if record["record_type"] == "request"
            ]
            self.assertTrue(all(isinstance(flags, list) for flags in telemetry_flags))

            second = s2.execute_plan(
                plan, output_path=output, prompt_rows=rows,
                invoker=fake_invoker(factory, calls=calls),
                preflight_fn=ok_preflight, stdout=lambda line: None,
            )
            self.assertEqual(second["runs"][plan.runs[0].run_id]["status"], "resumed")
            self.assertEqual(len(calls), 1)  # no engine relaunch when everything is done
            self.assertEqual(
                [record["record_type"] for record in bm.read_jsonl(output)].count("request"), 3
            )

    def test_partial_progress_passes_skip_indices_to_worker(self):
        plan = self._plan()
        rows = self._rows(plan)
        run = plan.runs[0]
        seen = []

        def stub_invoker(job, prompts_path, output_path, tmp_out):
            seen.append(job)
            return dict(status="ok")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            bm.append_jsonl(
                output,
                dict(
                    record_type="request", run_id=run.run_id, suite=run.suite,
                    preset=run.preset, request_index=0,
                    telemetry=bm.RequestTelemetry(request_id="x", output_tokens=1).to_dict(),
                    error=None, recorded_at=0.0,
                ),
            )
            results = s2.execute_plan(
                plan, output_path=output, prompt_rows=rows, invoker=stub_invoker,
                preflight_fn=ok_preflight, stdout=lambda line: None,
            )
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["runs"][0]["skip_indices"], [0])
        self.assertIn(run.run_id, results["runs"])

    def test_failed_requests_are_retried(self):
        plan = self._plan()
        rows = self._rows(plan)
        run = plan.runs[0]
        seen = []

        def stub_invoker(job, prompts_path, output_path, tmp_out):
            seen.append(job)
            return dict(status="ok")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            bm.append_jsonl(
                output,
                dict(
                    record_type="request", run_id=run.run_id, request_index=0,
                    telemetry=bm.RequestTelemetry(request_id="x", error="boom").to_dict(),
                    error="boom", recorded_at=0.0,
                ),
            )
            s2.execute_plan(
                plan, output_path=output, prompt_rows=rows, invoker=stub_invoker,
                preflight_fn=ok_preflight, stdout=lambda line: None,
            )
        self.assertEqual(seen[0]["runs"][0]["skip_indices"], [])

    def test_preflight_blocked_engine_never_spawns_a_subprocess(self):
        plan = s2.build_plan(
            models=["M4_ngram"], suites=["nq_open"], gammas=[0],
            gpu="t4", dtype="float16", nq_open_limit=2,
        )
        rows = self._rows(plan)
        calls = []

        def exploding_invoker(*args, **kwargs):
            raise AssertionError("preflight-blocked engine must not be launched")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            results = s2.execute_plan(
                plan, output_path=output, prompt_rows=rows, invoker=exploding_invoker,
                preflight_fn=ok_preflight, stdout=lambda line: None,
            )
            records = bm.read_jsonl(output)
        self.assertEqual(results["runs"][plan.runs[0].run_id]["status"], "preflight_blocked")
        self.assertEqual([record["record_type"] for record in records], ["preflight"])
        self.assertFalse(records[0]["report"]["ok"])
        self.assertEqual(calls, [])

    def test_session_budget_defers_remaining_engines(self):
        plan = s2.build_plan(models=["M1", "M2"], suites=["nq_open"], gammas=[0], nq_open_limit=2)
        rows = self._rows(plan)
        clock = FakeClock(start=0.0, step=60.0)  # every clock() tick advances one minute
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            results = s2.execute_plan(
                plan, output_path=Path(tmp) / "requests.jsonl", prompt_rows=rows,
                invoker=fake_invoker(lambda options: MockEngine(), calls=calls),
                preflight_fn=ok_preflight, budget_minutes=3.5, clock=clock,
                stdout=lambda line: None,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results["deferred"]), 1)
        self.assertEqual(
            results["runs"][plan.runs[-1].run_id]["status"], "deferred"
        )

    def test_summarize_run_file_flags_straggler_and_zero_acceptance(self):
        plan = self._plan(limit=3)
        run = plan.runs[0]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            slow = dict(
                request_id="slow", prompt_tokens=10, output_tokens=5, goodput_tokens=5,
                e2e_ms=5000.0, ttft_ms=10.0, itl_ms=[100.0, 100.0],
                drafted=8, accepted=0,
            )
            fast = [
                dict(
                    request_id=f"fast-{index}", prompt_tokens=10, output_tokens=5,
                    goodput_tokens=5, e2e_ms=100.0 + index, ttft_ms=10.0,
                    itl_ms=[5.0, 5.0], drafted=4, accepted=2,
                )
                for index in range(2)
            ]
            for payload in [slow] + fast:
                bm.append_jsonl(
                    output,
                    dict(
                        record_type="request", run_id=run.run_id, request_index=0,
                        telemetry=bm.RequestTelemetry(**payload).to_dict(),
                        error=None, recorded_at=0.0,
                    ),
                )
            summary = s2.summarize_run_file(output, run)
        self.assertIn("slow", summary["straggler_requests"])
        self.assertIn("slow", summary["zero_acceptance_requests"])
        self.assertEqual(summary["requests"], 3)
        self.assertAlmostEqual(summary["summary"]["acceptance"], 4 / 16)

    def test_completed_index_map_ignores_failed_requests_and_repairs_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "requests.jsonl"
            bm.append_jsonl(
                output,
                dict(record_type="request", run_id="r1", request_index=0, error=None, telemetry={}),
            )
            bm.append_jsonl(
                output,
                dict(record_type="request", run_id="r1", request_index=1, error="boom", telemetry={}),
            )
            with open(output, "a", encoding="utf-8") as handle:
                handle.write('{"record_type": "request", "run_id": "r1", "requ')  # crash tail
            completed = s2.completed_index_map(output)
        self.assertEqual(completed["r1"], {0})

    def test_report_file_is_written(self):
        plan = self._plan(limit=2)
        rows = self._rows(plan)
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            s2.execute_plan(
                plan, output_path=Path(tmp) / "requests.jsonl", prompt_rows=rows,
                invoker=fake_invoker(lambda options: MockEngine()),
                preflight_fn=ok_preflight, report_path=report, stdout=lambda line: None,
            )
            payload = json.loads(report.read_text())
        self.assertIn("ccu_used_estimate", payload)
        self.assertIn("plan", payload)
        self.assertEqual(payload["plan"]["total_requests"], 2)


if __name__ == "__main__":
    unittest.main()

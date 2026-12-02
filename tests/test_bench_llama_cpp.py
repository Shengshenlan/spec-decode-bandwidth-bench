"""Tests for code/bench_llama_cpp.py (stdlib unittest / pytest compatible)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import bench_llama_cpp as B  # noqa: E402


AR_LOG = """\
llama_perf_context_print:        load time =    1234.56 ms
llama_perf_context_print: prompt eval time =      10.00 ms /      8 tokens (    1.25 ms per token,   800.00 tokens per second)
llama_perf_context_print:        eval time =     100.00 ms /     16 runs   (    6.25 ms per token,   160.00 tokens per second)
llama_perf_context_print:       total time =     110.00 ms /     24 tokens
"""

OLD_AR_LOG = """\
llama_print_timings:        load time =       5.00 ms
llama_print_timings: prompt eval time =       2.00 ms /      4 tokens (    0.50 ms per token,  2000.00 tokens per second)
llama_print_timings:        eval time =       8.00 ms /     32 runs   (    0.25 ms per token,  4000.00 tokens per second)
llama_print_timings:       total time =      10.00 ms /     36 tokens
"""

SPEC_LOG = """\
llama_perf_context_print: prompt eval time =      40.00 ms /     32 tokens
llama_perf_context_print:        eval time =    1000.00 ms /    100 runs
llama_perf_context_print:       total time =    1040.00 ms /    132 tokens
main: drafted   120, accepted    60 (50.00%)
"""

SPEC_LOG_ALT = """\
llama_perf_context_print: prompt eval time =      40.00 ms /     32 tokens
llama_perf_context_print:        eval time =    1000.00 ms /    100 runs
n_draft   = 5
n_predict = 100
n_drafted = 120
n_accept  = 60
accept    = 50.000%
llama_perf_context_print: n_rounds = 60
"""


def make_spec(**overrides):
    prompt = B.PromptCase(
        prompt_id="p1",
        text="Question: explain memory bandwidth.",
        stops=("</s>",),
    )
    defaults = dict(
        backend="cpu",
        threads=4,
        gamma=0,
        max_tokens=64,
        prompt=prompt,
        target_model=Path("/models/target-f16.gguf"),
        draft_model=Path("/models/draft-f16.gguf"),
        ctx_size=2048,
        seed=42,
    )
    defaults.update(overrides)
    return B.RunSpec(**defaults)


def make_run(stdout="", stderr="", **overrides):
    defaults = dict(
        argv=["llama-cli", "-m", "x"],
        returncode=0,
        stdout=stdout,
        stderr=stderr,
        wall_s=10.0,
        chunk_times=[],
    )
    defaults.update(overrides)
    return B.RawRun(**defaults)


def write_prompts(path, rows):
    path.write_text(
        "\n".join(json.dumps(row) if not isinstance(row, str) else row for row in rows)
        + "\n",
        encoding="utf-8",
    )


def fake_binary(directory: Path, name: str, body: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = B.main(argv)
    return code, out.getvalue(), err.getvalue()


class CommandConstructionTests(unittest.TestCase):
    def test_cpu_ar_command(self):
        spec = make_spec(backend="cpu", threads=4, gamma=0, max_tokens=64)
        argv = B.build_command(
            spec,
            binaries={"cli": "/opt/llama-cli", "speculative": "/opt/llama-speculative"},
        )
        self.assertEqual(argv[0], "/opt/llama-cli")
        self.assertIn("-m", argv)
        self.assertEqual(argv[argv.index("-m") + 1], str(spec.target_model))
        self.assertEqual(argv[argv.index("-p") + 1], spec.prompt.text)
        self.assertEqual(argv[argv.index("-n") + 1], "64")
        self.assertEqual(argv[argv.index("-t") + 1], "4")
        self.assertEqual(argv[argv.index("-ngl") + 1], "0")
        self.assertEqual(argv[argv.index("--temp") + 1], "0")
        self.assertIn("--ignore-eos", argv)
        self.assertIn("--no-display-prompt", argv)
        self.assertNotIn("-md", argv)
        self.assertNotIn("--draft-max", argv)

    def test_metal_speculative_command_uses_gpu_layers_without_threads(self):
        spec = make_spec(backend="metal", threads=0, gamma=5)
        argv = B.build_command(
            spec,
            binaries={"cli": "/opt/llama-cli", "speculative": "/opt/spec"},
        )
        self.assertEqual(argv[0], "/opt/spec")
        self.assertNotIn("-t", argv)
        self.assertEqual(argv[argv.index("-ngl") + 1], "99")
        self.assertEqual(argv[argv.index("-md") + 1], str(spec.draft_model))
        self.assertEqual(argv[argv.index("--draft-max") + 1], "5")
        self.assertEqual(argv[argv.index("--draft-min") + 1], "5")

    def test_cuda_backend_matches_metal_flags(self):
        metal = B.build_command(make_spec(backend="metal", threads=0, gamma=3))
        cuda = B.build_command(make_spec(backend="cuda", threads=0, gamma=3))
        self.assertEqual(metal, cuda)

    def test_prompt_file_mode(self):
        spec = make_spec()
        argv = B.build_command(spec, prompt_via_file=True, prompt_file="/tmp/p.txt")
        self.assertEqual(argv[argv.index("-f") + 1], "/tmp/p.txt")
        self.assertNotIn("-p", argv)

    def test_speculative_requires_draft_model(self):
        spec = make_spec(gamma=2, draft_model=None)
        with self.assertRaises(ValueError):
            B.build_command(spec)

    def test_cpu_requires_positive_threads(self):
        spec = make_spec(backend="cpu", threads=0)
        with self.assertRaises(ValueError):
            B.build_command(spec)

    def test_bench_command(self):
        argv = B.build_bench_command(
            "/models/m.gguf", "cuda", 0, n_prompt=512, n_gen=128, reps=4,
            binary="/opt/llama-bench",
        )
        self.assertEqual(argv[0], "/opt/llama-bench")
        self.assertEqual(argv[argv.index("-p") + 1], "512")
        self.assertEqual(argv[argv.index("-n") + 1], "128")
        self.assertEqual(argv[argv.index("-r") + 1], "4")
        self.assertEqual(argv[argv.index("-o") + 1], "json")
        self.assertEqual(argv[argv.index("-ngl") + 1], "99")

    def test_extra_args_are_appended(self):
        spec = make_spec(extra_args=("-b", "512"))
        argv = B.build_command(spec)
        self.assertEqual(argv[-2:], ["-b", "512"])


class LogParsingTests(unittest.TestCase):
    def test_modern_ar_log(self):
        parsed = B.parse_llama_log(AR_LOG)
        self.assertAlmostEqual(parsed.load_ms, 1234.56)
        self.assertAlmostEqual(parsed.prompt_eval_ms, 10.0)
        self.assertEqual(parsed.prompt_eval_tokens, 8)
        self.assertAlmostEqual(parsed.prompt_eval_tokens_per_s, 800.0)
        self.assertAlmostEqual(parsed.decode_ms, 100.0)
        self.assertEqual(parsed.decode_tokens, 16)
        self.assertAlmostEqual(parsed.decode_tokens_per_s, 160.0)
        self.assertAlmostEqual(parsed.total_ms, 110.0)
        self.assertEqual(parsed.total_tokens, 24)
        self.assertIsNone(parsed.drafted)

    def test_old_print_timings_format(self):
        parsed = B.parse_llama_log(OLD_AR_LOG)
        self.assertAlmostEqual(parsed.prompt_eval_ms, 2.0)
        self.assertEqual(parsed.decode_tokens, 32)
        self.assertAlmostEqual(parsed.decode_tokens_per_s, 4000.0)

    def test_speculative_stats_and_round_derivation(self):
        parsed = B.parse_llama_log(SPEC_LOG, gamma=2)
        self.assertEqual(parsed.drafted, 120)
        self.assertEqual(parsed.accepted, 60)
        self.assertEqual(parsed.rounds, 60)  # 120 drafted / gamma=2
        self.assertEqual(parsed.decode_tokens, 100)

    def test_speculative_alt_stats_and_explicit_rounds(self):
        parsed = B.parse_llama_log(SPEC_LOG_ALT, gamma=3)
        self.assertEqual(parsed.drafted, 120)
        self.assertEqual(parsed.accepted, 60)
        self.assertEqual(parsed.rounds, 60)

    def test_current_speculative_format_prefers_total_drafted(self):
        # examples/speculative prints n_draft (per-round length) before the
        # n_drafted total; the total must win.
        parsed = B.parse_llama_log(SPEC_LOG_ALT, gamma=5)
        self.assertEqual(parsed.drafted, 120)
        self.assertEqual(parsed.accepted, 60)
        self.assertEqual(parsed.rounds, 60)
        without_rounds = B.parse_llama_log(
            SPEC_LOG_ALT.replace("n_rounds = 60\n", ""), gamma=5
        )
        self.assertEqual(without_rounds.rounds, 24)  # 120 / gamma=5

    def test_accept_pair_format(self):
        parsed = B.parse_llama_log("main: accepted 9/30 (30.00%)", gamma=3)
        self.assertEqual(parsed.accepted, 9)
        self.assertEqual(parsed.drafted, 30)

    def test_empty_and_garbage_logs(self):
        parsed = B.parse_llama_log("")
        self.assertIsNone(parsed.prompt_eval_ms)
        self.assertIsNone(parsed.decode_tokens)
        parsed = B.parse_llama_log("random output only\n")
        self.assertIsNone(parsed.decode_tokens)


class OutputExtractionTests(unittest.TestCase):
    def test_strips_prompt_echo_ansi_and_log_lines(self):
        prompt = "Q: hi\n"
        stdout = (
            "\x1b[32m" + prompt + "A: 42\x1b[0m\n"
            "llama_perf_context_print: prompt eval time = 1.00 ms / 2 tokens\n"
        )
        text = B.extract_output_text(stdout, prompt)
        self.assertEqual(text, "A: 42")

    def test_no_prompt_echo(self):
        self.assertEqual(B.extract_output_text("answer\n", "prompt"), "answer")

    def test_sha256_matches(self):
        text = "héllo 世界"
        self.assertEqual(
            B.sha256_text(text), hashlib.sha256(text.encode("utf-8")).hexdigest()
        )


class StopWordAndGoodputTests(unittest.TestCase):
    def test_earliest_stop_wins(self):
        result = B.truncate_at_stop("abcdefSTOPghiEND", ("END", "STOP"))
        self.assertEqual(result.text, "abcdef")
        self.assertEqual(result.stop_word, "STOP")
        self.assertTrue(result.truncated)
        self.assertEqual(result.index, 6)

    def test_no_stop(self):
        result = B.truncate_at_stop("abcdef", ("zzz", ""))
        self.assertEqual(result.text, "abcdef")
        self.assertFalse(result.truncated)
        self.assertIsNone(result.stop_word)

    def test_stop_at_start_yields_empty(self):
        result = B.truncate_at_stop("STOPtail", ("STOP",))
        self.assertEqual(result.text, "")
        self.assertEqual(result.removed_chars, 8)

    def test_percentile(self):
        self.assertIsNone(B.percentile([], 95))
        self.assertEqual(B.percentile([5.0], 95), 5.0)
        self.assertAlmostEqual(B.percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)
        self.assertAlmostEqual(B.percentile([0.0, 10.0], 95), 9.5)

    def test_build_record_truncates_goodput_proportionally(self):
        output = "a" * 200 + "STOP" + "b" * 200  # 404 chars, stop at 200
        spec = make_spec(
            gamma=2,
            max_tokens=256,
            prompt=B.PromptCase("p1", "Q", ("STOP",)),
        )
        run = make_run(
            stdout=output,
            stderr=SPEC_LOG,
            wall_s=10.0,
            chunk_times=[0.1, 0.2, 0.3, 0.4],
        )
        record = B.build_record(spec, run)
        self.assertEqual(record["status"], "ok")
        self.assertTrue(record["stop_truncated"])
        self.assertEqual(record["stop_word"], "STOP")
        self.assertEqual(record["effective_chars"], 200)
        self.assertEqual(record["goodput"]["tokens"], 50)
        self.assertEqual(record["goodput"]["token_count_method"], "char_ratio_estimate")
        self.assertAlmostEqual(record["goodput"]["tokens_per_decode_s"], 50.0)
        self.assertAlmostEqual(record["goodput"]["tokens_per_e2e_s"], 5.0)
        self.assertAlmostEqual(record["goodput"]["req_per_s"], 0.1)
        self.assertAlmostEqual(record["decode_ms_per_token"], 10.0)
        self.assertAlmostEqual(record["decode_ms_per_round"], 1000.0 / 60.0, places=3)
        self.assertEqual(record["itl_samples"], 3)
        self.assertAlmostEqual(record["itl_ms_mean"], 100.0)
        self.assertAlmostEqual(record["itl_ms_p95"], 100.0)
        self.assertEqual(record["ttft_ms"], 40.0)
        self.assertEqual(record["acceptance_rate"], 0.5)
        self.assertAlmostEqual(record["tokens_per_round"], 100.0 / 60.0, places=3)
        self.assertEqual(
            record["output_sha256"], hashlib.sha256(output.encode()).hexdigest()
        )

    def test_build_record_without_stop_uses_decode_count(self):
        spec = make_spec(gamma=0, prompt=B.PromptCase("p1", "Q", ()))
        run = make_run(stdout="hello\n", stderr=AR_LOG)
        record = B.build_record(spec, run)
        self.assertFalse(record["stop_truncated"])
        self.assertEqual(record["goodput"]["tokens"], 16)
        self.assertEqual(record["goodput"]["token_count_method"], "decode_count")
        self.assertEqual(record["itl_source"], "mean_fallback")
        self.assertAlmostEqual(record["itl_ms_mean"], 6.25)
        self.assertIsNone(record["itl_ms_p95"])

    def test_build_record_char_heuristic_when_timing_missing(self):
        spec = make_spec(prompt=B.PromptCase("p1", "Q", ()))
        run = make_run(stdout="12345678\n", stderr="")
        record = B.build_record(spec, run)
        self.assertEqual(record["goodput"]["token_count_method"], "char_heuristic")
        self.assertEqual(record["goodput"]["tokens"], 2)

    def test_build_record_marks_process_failure(self):
        spec = make_spec()
        run = make_run(stdout="", stderr="boom", returncode=2)
        record = B.build_record(spec, run)
        self.assertEqual(record["status"], "error")
        self.assertIn("exit code 2", record["error"])
        self.assertIn("boom", record["stderr_tail"])

    def test_generated_text_cannot_corrupt_speculative_stats(self):
        spec = make_spec(gamma=2, prompt=B.PromptCase("p1", "Q", ()))
        run = make_run(
            stdout="I drafted 999 and accepted 999 tokens.\n",
            stderr=SPEC_LOG,
        )
        record = B.build_record(spec, run)
        self.assertEqual(record["drafted"], 120)
        self.assertEqual(record["accepted"], 60)

    def test_build_record_is_json_serialisable(self):
        record = B.build_record(make_spec(), make_run(stdout="x\n", stderr=AR_LOG))
        json.dumps(record)


class PromptLoadingTests(unittest.TestCase):
    def test_loads_aliases_stops_and_strings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            path.write_text(
                "# comment\n\n"
                '{"id": "a", "prompt": "hello", "stop": "</s>"}\n'
                '{"prompt_id": "b", "text": "world", "stops": ["X", "Y"]}\n'
                '"bare string prompt"\n',
                encoding="utf-8",
            )
            cases = B.load_prompt_cases(path)
        self.assertEqual([case.prompt_id for case in cases], ["a", "b", "p0003"])
        self.assertEqual(cases[0].stops, ("</s>",))
        self.assertEqual(cases[1].stops, ("X", "Y"))
        self.assertEqual(cases[2].text, "bare string prompt")

    def test_duplicate_id_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            write_prompts(path, [{"id": "x", "prompt": "a"}, {"id": "x", "prompt": "b"}])
            with self.assertRaisesRegex(ValueError, "duplicate prompt id"):
                B.load_prompt_cases(path)

    def test_invalid_json_reports_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            path.write_text('{"prompt": "a"}\nnot-json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompts.jsonl:2"):
                B.load_prompt_cases(path)

    def test_empty_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            path.write_text("\n# only comment\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no prompts"):
                B.load_prompt_cases(path)


class ResumeAndAtomicWriteTests(unittest.TestCase):
    def test_resume_key_matches_issue_schema(self):
        spec = make_spec(backend="cpu", threads=4, gamma=0, max_tokens=64)
        self.assertEqual(
            spec.resume_key(),
            ("cpu", 4, "/models/target-f16.gguf", 0, 64, "p1"),
        )
        self.assertEqual(spec.resume_key(include_repeat=True)[-1], 0)

    def test_completed_keys_skip_ok_and_retry_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            base = {
                "record_type": "request",
                "backend": "cpu",
                "threads": 2,
                "model": "/m.gguf",
                "gamma": 0,
                "max_tokens": 16,
                "prompt_id": "p1",
            }
            B.append_jsonl(path, dict(base, status="ok"), fsync=False)
            B.append_jsonl(path, dict(base, status="error", returncode=1), fsync=False)
            B.append_jsonl(path, {"record_type": "run", "run_id": "x"}, fsync=False)
            path.write_text(path.read_text() + "{broken\n", encoding="utf-8")

            default = B.load_completed_keys(path)
            failed_included = B.load_completed_keys(path, include_failed=True)
            self.assertEqual(len(default), 1)
            self.assertEqual(len(failed_included), 1)  # same key, now counted
            self.assertIn(("cpu", 2, "/m.gguf", 0, 16, "p1"), default)

    def test_repeat_suffix_changes_resume_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            record = {
                "record_type": "request",
                "status": "ok",
                "backend": "cpu",
                "threads": 2,
                "model": "/m.gguf",
                "gamma": 0,
                "max_tokens": 16,
                "prompt_id": "p1",
                "repeat": 1,
            }
            B.append_jsonl(path, record, fsync=False)
            self.assertEqual(len(B.load_completed_keys(path)), 1)
            self.assertEqual(
                len(B.load_completed_keys(path, include_repeat=True)),
                1,
            )
            self.assertIn(
                ("cpu", 2, "/m.gguf", 0, 16, "p1", 1),
                B.load_completed_keys(path, include_repeat=True),
            )

    def test_bench_records_resume_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            B.append_jsonl(
                path,
                {
                    "record_type": "bandwidth",
                    "status": "ok",
                    "backend": "metal",
                    "threads": 0,
                    "model": "/m.gguf",
                    "n_prompt": 512,
                    "n_gen": 128,
                },
                fsync=False,
            )
            keys = B.load_completed_keys(path)
            self.assertIn(("bench", "metal", 0, "/m.gguf", 512, 128), keys)
            self.assertNotIn("placeholder", keys)

    def test_atomic_append_under_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "concurrent.jsonl"

            def worker(worker_id):
                for index in range(15):
                    B.append_jsonl(
                        path,
                        {
                            "record_type": "request",
                            "status": "ok",
                            "worker": worker_id,
                            "index": index,
                            "payload": "x" * 512,
                        },
                        fsync=False,
                    )

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            lines = [line for line in path.read_text().splitlines() if line]
            self.assertEqual(len(lines), 90)
            parsed = [json.loads(line) for line in lines]
            self.assertEqual(len({(row["worker"], row["index"]) for row in parsed}), 90)

    def test_diagnose_interrupted_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            path.write_text('{"a": 1}\n{"b":', encoding="utf-8")
            self.assertEqual(B.diagnose_interrupted_line(path), 9)
            path.write_text('{"a": 1}\n', encoding="utf-8")
            self.assertIsNone(B.diagnose_interrupted_line(path))


class MatrixAndModelTests(unittest.TestCase):
    def test_estimate_ctx_size_floor_and_growth(self):
        self.assertEqual(B.estimate_ctx_size(1, 16), 2048)
        self.assertGreater(B.estimate_ctx_size(100000, 16), 2048)
        self.assertLessEqual(B.estimate_ctx_size(10**7, 256), 32768)

    def test_enumerate_specs_backend_thread_expansion_and_max_runs(self):
        prompts = [B.PromptCase("a", "x"), B.PromptCase("b", "y")]
        specs = list(
            B.enumerate_specs(
                prompts=prompts,
                backends=["cpu", "metal"],
                threads=[1, 4],
                gammas=[0, 1],
                lengths=[16, 64],
                target_model="/m.gguf",
                draft_model="/d.gguf",
            )
        )
        # cpu: 2 threads, metal: 1 thread; 2 gammas * 2 lengths * 2 prompts
        self.assertEqual(len(specs), (2 + 1) * 2 * 2 * 2)
        self.assertEqual({spec.threads for spec in specs if spec.backend == "metal"}, {0})
        limited = list(
            B.enumerate_specs(
                prompts=prompts,
                backends=["cpu"],
                threads=[1],
                gammas=[0],
                lengths=[16],
                target_model="/m.gguf",
                draft_model=None,
                max_runs=1,
            )
        )
        self.assertEqual(len(limited), 1)

    def test_enumerate_specs_requires_draft_for_gamma(self):
        with self.assertRaisesRegex(ValueError, "requires a draft model"):
            list(
                B.enumerate_specs(
                    prompts=[B.PromptCase("a", "x")],
                    backends=["cpu"],
                    threads=[1],
                    gammas=[0, 3],
                    lengths=[16],
                    target_model="/m.gguf",
                    draft_model=None,
                )
            )

    def test_file_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(b"fake-weights")
            info = B.file_fingerprint(path, include_sha256=True)
        self.assertEqual(info["size_bytes"], len(b"fake-weights"))
        self.assertEqual(
            info["sha256"], hashlib.sha256(b"fake-weights").hexdigest()
        )
        self.assertIsNotNone(info["mtime"])

    def test_preset_filenames_match_published_f16_ggufs(self):
        self.assertEqual(
            B.PRESETS["M1"],
            (
                "qwen2.5-1.5b-instruct-fp16.gguf",
                "qwen2.5-0.5b-instruct-fp16.gguf",
            ),
        )
        self.assertEqual(
            B.PRESETS["M2"][0],
            "qwen2.5-3b-instruct-fp16-00001-of-00002.gguf",
        )
        self.assertTrue(B.PRESETS["M3"][0].endswith("-f16.gguf"))
        for commands in B.PRESET_DOWNLOADS.values():
            self.assertTrue(commands)

    def test_auto_backends_darwin(self):
        with mock.patch("platform.system", return_value="Darwin"):
            self.assertEqual(B.auto_backends(), ["cpu", "metal"])

    def test_install_hints(self):
        darwin = B.install_hints("Darwin")
        self.assertTrue(any("brew install llama.cpp" in hint for hint in darwin))
        linux = B.install_hints("Linux", cuda_available=True)
        self.assertTrue(any("GGML_CUDA=ON" in hint for hint in linux))


class LlamBenchParsingTests(unittest.TestCase):
    BENCH_JSON = json.dumps(
        [
            {"test": "pp512", "n_prompt": 512, "n_gen": 0, "avg_ts": 900.0, "stddev_ts": 5.0},
            {"test": "tg128", "n_prompt": 0, "n_gen": 128, "avg_ts": 100.0, "stddev_ts": 2.0},
        ]
    )

    def test_parse_bench_json_with_log_prefix(self):
        entries = B.parse_llama_bench_json("some log line\n" + self.BENCH_JSON)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[1]["test"], "tg128")

    def test_build_bench_record_derives_weight_bandwidth(self):
        run = make_run(stdout=self.BENCH_JSON, wall_s=3.0)
        record = B.build_bench_record(
            model="/models/m.gguf",
            backend="metal",
            threads=0,
            n_prompt=512,
            n_gen=128,
            reps=3,
            run=run,
            target_info={"size_bytes": 2_000_000_000},
        )
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["prefill_tokens_per_s"], 900.0)
        self.assertEqual(record["decode_tokens_per_s"], 100.0)
        self.assertAlmostEqual(record["decode_weight_gbps"], 200.0)

    def test_missing_bench_json_is_error(self):
        record = B.build_bench_record(
            model="/m.gguf",
            backend="cpu",
            threads=2,
            n_prompt=512,
            n_gen=128,
            reps=1,
            run=make_run(stdout="no json here"),
        )
        self.assertEqual(record["status"], "error")
        self.assertIn("no llama-bench JSON", record["error"])


class SummaryTests(unittest.TestCase):
    @staticmethod
    def _record(backend="cpu", ttft=10.0, wall=100.0, itl=5.0):
        return {
            "record_type": "request",
            "status": "ok",
            "backend": backend,
            "threads": 2,
            "model": "/m.gguf",
            "gamma": 0,
            "max_tokens": 16,
            "ttft_ms": ttft,
            "wall_ms": wall,
            "itl_ms_mean": itl,
            "itl_ms_p95": itl * 2,
            "decode_tokens_per_s": 100.0,
            "acceptance_rate": 0.5,
            "goodput": {
                "tokens_per_decode_s": 90.0,
                "req_per_s": 0.01,
            },
        }

    def test_groups_and_computes_p95(self):
        records = [
            self._record(ttft=10, wall=100),
            self._record(ttft=20, wall=200),
            self._record(ttft=30, wall=300),
            self._record(backend="metal", ttft=5, wall=50),
            {"record_type": "request", "status": "error", "backend": "cpu"},
        ]
        summary = B.summarize_records(records)
        self.assertEqual(len(summary), 2)
        cpu = [row for row in summary if row["backend"] == "cpu"][0]
        self.assertEqual(cpu["n_requests"], 3)
        self.assertAlmostEqual(cpu["ttft_ms_p95"], 29.0)
        self.assertAlmostEqual(cpu["e2e_ms_p95"], 290.0)
        self.assertAlmostEqual(cpu["req_per_s_mean"], 0.01)
        self.assertAlmostEqual(cpu["goodput_tokens_per_decode_s_mean"], 90.0)

    def test_cli_summary_reads_out_without_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            B.append_jsonl(out, self._record(), fsync=False)
            B.append_jsonl(
                out,
                {"record_type": "bandwidth", "status": "ok", "backend": "cpu"},
                fsync=False,
            )
            code, stdout, _ = run_main(["--summary", "--out", str(out)])
            self.assertEqual(code, 0)
            payload = json.loads(stdout)
            self.assertEqual(len(payload["request_groups"]), 1)
            self.assertEqual(payload["bench_records"], 1)


class ProcessExecutionTests(unittest.TestCase):
    def test_stdin_is_closed_and_output_captured(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = fake_binary(
                Path(tmp), "read-stdin", "#!/bin/sh\nread line\necho done\n"
            )
            run = B.run_process([str(script)], timeout_s=5)
            self.assertEqual(run.returncode, 0)
            self.assertEqual(run.stdout.strip(), "done")
            self.assertFalse(run.timed_out)

    def test_timeout_kills_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = fake_binary(
                Path(tmp), "sleepy", "#!/bin/sh\nexec sleep 5\n"
            )
            run = B.run_process([str(script)], timeout_s=0.2)
            self.assertTrue(run.timed_out)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("timeout", run.stderr)


class DryRunAndEnvTests(unittest.TestCase):
    def test_dry_run_plans_matrix_without_executing_or_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prompts = tmp_path / "prompts.jsonl"
            write_prompts(
                prompts,
                [{"id": "a", "prompt": "hello"}, {"id": "b", "prompt": "world"}],
            )
            out = tmp_path / "out.jsonl"
            code, stdout, stderr = run_main(
                [
                    "--dry-run",
                    "--prompts",
                    str(prompts),
                    "--target-model",
                    str(tmp_path / "missing-target.gguf"),
                    "--draft-model",
                    str(tmp_path / "missing-draft.gguf"),
                    "--out",
                    str(out),
                    "--backends",
                    "cpu,metal",
                    "--threads",
                    "1,4",
                    "--gammas",
                    "0,2",
                    "--lengths",
                    "16",
                ]
            )
            self.assertEqual(code, 0, stderr)
            rows = [json.loads(line) for line in stdout.splitlines() if line]
            # cpu: 2 threads, metal: 1; 2 gammas * 1 length * 2 prompts
            self.assertEqual(len(rows), (2 + 1) * 2 * 2)
            self.assertFalse(out.exists())
            self.assertIn("12 request(s) to run", stderr)
            metal_rows = [row for row in rows if row["backend"] == "metal"]
            self.assertTrue(all("-ngl" in row["argv"] for row in metal_rows))
            spec_rows = [row for row in rows if row["gamma"] == 2]
            self.assertTrue(
                all(row["argv"][0].endswith("llama-speculative") for row in spec_rows)
            )
            self.assertTrue(all(row["resume_skip"] is False for row in rows))

    def test_dry_run_skips_completed_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prompts = tmp_path / "prompts.jsonl"
            write_prompts(prompts, [{"id": "a", "prompt": "hello"}])
            out = tmp_path / "out.jsonl"
            target = str(tmp_path / "target.gguf")
            B.append_jsonl(
                out,
                {
                    "record_type": "request",
                    "status": "ok",
                    "backend": "cpu",
                    "threads": 2,
                    "model": os.path.normpath(target),
                    "gamma": 0,
                    "max_tokens": 16,
                    "prompt_id": "a",
                },
                fsync=False,
            )
            code, stdout, stderr = run_main(
                [
                    "--dry-run",
                    "--prompts",
                    str(prompts),
                    "--target-model",
                    target,
                    "--out",
                    str(out),
                    "--backends",
                    "cpu",
                    "--threads",
                    "2",
                    "--gammas",
                    "0",
                    "--lengths",
                    "16",
                ]
            )
            self.assertEqual(code, 0, stderr)
            rows = [json.loads(line) for line in stdout.splitlines() if line]
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["resume_skip"])
            self.assertIn("0 request(s) to run, 1 already complete", stderr)

    def test_dry_run_rejects_gamma_without_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompts = Path(tmp) / "prompts.jsonl"
            write_prompts(prompts, [{"id": "a", "prompt": "hello"}])
            with self.assertRaises(SystemExit) as caught:
                run_main(
                    [
                        "--dry-run",
                        "--prompts",
                        str(prompts),
                        "--target-model",
                        str(Path(tmp) / "m.gguf"),
                        "--gammas",
                        "0,2",
                    ]
                )
            self.assertEqual(caught.exception.code, 2)

    def test_check_env_finds_fake_binaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            for key, name in B.BINARY_NAMES.items():
                fake_binary(
                    bin_dir,
                    name,
                    "#!/bin/sh\n"
                    'if [ "$1" = "--version" ]; then echo "version: 9999 (test)"; fi\n'
                    "exit 0\n",
                )
            code, stdout, _ = run_main(
                ["--check-env", "--binaries-dir", str(bin_dir), "--no-gpu-probe"]
            )
            self.assertEqual(code, 0)
            report = json.loads(stdout)
            self.assertTrue(report["ready"])
            self.assertEqual(report["missing"], [])
            self.assertIn("version: 9999 (test)", report["binaries"]["cli"]["version"])

    def test_check_env_reports_missing_with_hints(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            with mock.patch.dict(os.environ, {"PATH": str(empty)}):
                code, stdout, _ = run_main(
                    ["--check-env", "--binaries-dir", str(empty), "--no-gpu-probe"]
                )
            self.assertEqual(code, 1)
            report = json.loads(stdout)
            self.assertFalse(report["ready"])
            self.assertEqual(len(report["missing"]), 3)
            self.assertTrue(report["install_hints"])

    def test_hardware_metadata_keys(self):
        hardware = B.collect_hardware(probe_gpu=False)
        for key in ("system", "machine", "python", "cpu_count", "memory_bytes", "gpu"):
            self.assertIn(key, hardware)

    def test_bench_only_dry_run_needs_no_prompts_or_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "out.jsonl"
            code, stdout, stderr = run_main(
                [
                    "--dry-run",
                    "--bench-only",
                    "--backends",
                    "cpu",
                    "--threads",
                    "2",
                    "--target-model",
                    str(tmp_path / "missing.gguf"),
                    "--out",
                    str(out),
                ]
            )
            self.assertEqual(code, 0, stderr)
            rows = [json.loads(line) for line in stdout.splitlines() if line]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["record_type"], "bandwidth")
            self.assertIn("-o", rows[0]["argv"])
            self.assertFalse(out.exists())


class EndToEndFakeBinaryTests(unittest.TestCase):
    FAKE_CLI = """#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "version: 9999 (test)"
  exit 0
fi
printf 'The answer is 42.\\n'
printf 'llama_perf_context_print: prompt eval time = 10.00 ms / 8 tokens (1.25 ms per token, 800.00 tokens per second)\\n' >&2
printf 'llama_perf_context_print: eval time = 100.00 ms / 16 runs (6.25 ms per token, 160.00 tokens per second)\\n' >&2
printf 'llama_perf_context_print: total time = 110.00 ms / 24 tokens\\n' >&2
exit 0
"""

    # Mirrors current examples/speculative: prompt echoed on stdout, perf and
    # n_draft/n_drafted counters on stderr.
    FAKE_SPECULATIVE = """#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "version: 9999 (test)"
  exit 0
fi
printf '\\n\\n'
printf 'hello'
printf ' spec answer\\n'
printf 'common_perf_print:        load time = 1.00 ms\\n' >&2
printf 'common_perf_print: prompt eval time = 3.00 ms / 2 tokens (1.50 ms per token, 666.67 tokens per second)\\n' >&2
printf 'common_perf_print:        eval time = 20.00 ms / 8 runs (2.50 ms per token, 400.00 tokens per second)\\n' >&2
printf 'common_perf_print:       total time = 23.00 ms / 10 tokens\\n' >&2
printf 'n_draft   = 3\\nn_predict = 8\\nn_drafted = 9\\nn_accept  = 6\\n' >&2
exit 0
"""

    def test_runs_and_resumes_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bin_dir = tmp_path / "bin"
            fake_binary(bin_dir, "llama-cli", self.FAKE_CLI)
            prompts = tmp_path / "prompts.jsonl"
            write_prompts(prompts, [{"id": "a", "prompt": "hello"}])
            target = tmp_path / "target.gguf"
            target.write_bytes(b"not-a-real-gguf")
            out = tmp_path / "out.jsonl"
            argv = [
                "--prompts",
                str(prompts),
                "--target-model",
                str(target),
                "--out",
                str(out),
                "--binaries-dir",
                str(bin_dir),
                "--no-gpu-probe",
                "--backends",
                "cpu",
                "--threads",
                "2",
                "--gammas",
                "0",
                "--lengths",
                "16",
                "--quiet",
            ]
            code, _, stderr = run_main(argv)
            self.assertEqual(code, 0, stderr)
            records = [json.loads(line) for line in out.read_text().splitlines()]
            requests = [row for row in records if row["record_type"] == "request"]
            self.assertEqual(len(requests), 1)
            request = requests[0]
            self.assertEqual(request["status"], "ok")
            self.assertEqual(request["decode_tokens"], 16)
            self.assertEqual(request["output_text"], "The answer is 42.")
            self.assertEqual(request["goodput"]["tokens"], 16)
            self.assertAlmostEqual(request["goodput"]["tokens_per_decode_s"], 160.0)
            self.assertTrue(request["hardware"]["system"])
            self.assertEqual(len(records), 2)  # run metadata + request

            code, _, stderr = run_main(argv)
            self.assertEqual(code, 0, stderr)
            records = [json.loads(line) for line in out.read_text().splitlines()]
            requests = [row for row in records if row["record_type"] == "request"]
            self.assertEqual(len(requests), 1, "resume must not duplicate the request")
            self.assertIn("skipped=1", stderr)

    def test_speculative_prompt_echo_and_current_stats_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bin_dir = tmp_path / "bin"
            fake_binary(bin_dir, "llama-speculative", self.FAKE_SPECULATIVE)
            prompts = tmp_path / "prompts.jsonl"
            write_prompts(prompts, [{"id": "a", "prompt": "hello"}])
            target = tmp_path / "target.gguf"
            draft = tmp_path / "draft.gguf"
            target.write_bytes(b"target")
            draft.write_bytes(b"draft")
            out = tmp_path / "out.jsonl"
            code, _, stderr = run_main(
                [
                    "--prompts", str(prompts),
                    "--target-model", str(target),
                    "--draft-model", str(draft),
                    "--out", str(out),
                    "--binaries-dir", str(bin_dir),
                    "--no-gpu-probe",
                    "--backends", "cpu",
                    "--threads", "2",
                    "--gammas", "3",
                    "--lengths", "8",
                    "--quiet",
                ]
            )
            self.assertEqual(code, 0, stderr)
            records = [json.loads(line) for line in out.read_text().splitlines()]
            request = [r for r in records if r["record_type"] == "request"][0]
            self.assertEqual(request["status"], "ok")
            self.assertEqual(request["output_text"], " spec answer")
            self.assertEqual(request["drafted"], 9)
            self.assertEqual(request["accepted"], 6)
            self.assertEqual(request["rounds"], 3)
            self.assertAlmostEqual(request["acceptance_rate"], 2.0 / 3.0, places=6)
            self.assertEqual(request["engine"], "llama-speculative")
            self.assertIn("-md", request["command"])
            self.assertIn("--draft-max", request["command"])

    def test_failure_is_recorded_and_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bin_dir = tmp_path / "bin"
            fake_binary(bin_dir, "llama-cli", "#!/bin/sh\necho boom >&2\nexit 3\n")
            prompts = tmp_path / "prompts.jsonl"
            write_prompts(prompts, [{"id": "a", "prompt": "hello"}])
            target = tmp_path / "target.gguf"
            target.write_bytes(b"x")
            out = tmp_path / "out.jsonl"
            argv = [
                "--prompts", str(prompts),
                "--target-model", str(target),
                "--out", str(out),
                "--binaries-dir", str(bin_dir),
                "--no-gpu-probe",
                "--backends", "cpu",
                "--threads", "2",
                "--gammas", "0",
                "--lengths", "16",
                "--quiet",
            ]
            code, _, _ = run_main(argv)
            self.assertEqual(code, 1)
            first = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(first[-1]["status"], "error")
            code, _, _ = run_main(argv)
            self.assertEqual(code, 1)
            requests = [
                json.loads(line)
                for line in out.read_text().splitlines()
                if json.loads(line)["record_type"] == "request"
            ]
            self.assertEqual(len(requests), 2, "failed record must be retried")


if __name__ == "__main__":
    unittest.main()

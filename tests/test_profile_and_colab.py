"""Tests for code/profile_hardware.py and code/run_colab_job.py.

Two invariants are load-bearing here:

* the profiler schema must be identical for the dry-run / CPU / CUDA backends,
  so Colab JSON can be consumed by one downstream model;
* the Colab runner must never allocate a VM without ``--confirm`` and must
  always run its cleanup (``colab stop``, HF cache removal) after a failure.

No test ever talks to the real ``colab`` CLI: plans are inspected as data and
execution tests use a stub executable that only records its argv.

Run with either ``python -m unittest tests.test_profile_and_colab -v`` or
``pytest tests/test_profile_and_colab.py -v``.
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(REPO_ROOT, "code")


def _load(name, filename):
    """Import a module by path (code/ is not a package)."""

    spec = importlib.util.spec_from_file_location(name, os.path.join(CODE_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ph = _load("profile_hardware", "profile_hardware.py")
rc = _load("run_colab_job", "run_colab_job.py")

PROFILER = os.path.join(CODE_DIR, "profile_hardware.py")
RUNNER = os.path.join(CODE_DIR, "run_colab_job.py")

TORCH_AVAILABLE = ph.torch is not None


def run_cli(argv, stdin=None):
    """Run a script in a subprocess and return (code, stdout, stderr)."""

    proc = subprocess.run(
        [sys.executable, *argv],
        input=stdin,
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def capture_main(module, argv):
    """Call ``module.main(argv)`` and return (code, stdout)."""

    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = module.main(argv)
    return code, out.getvalue()


class StubColab:
    """Executable stand-in for the colab CLI that only logs its argv."""

    def __init__(self, directory, failures=None, stdout_text="", stdout_on=None):
        self.path = os.path.join(directory, "colab-stub")
        self.log = os.path.join(directory, "colab-calls.log")
        self.failures = failures or {}
        self.stdout_text = stdout_text
        self.stdout_on = stdout_on
        script = [
            "#!/bin/sh",
            f'echo "$@" >> "{self.log}"',
            'joined="$*"',
        ]
        for needle, code in self.failures.items():
            script.append(f'case "$joined" in *"{needle}"*) exit {code} ;; esac')
        if stdout_text and stdout_on:
            script.append(f'case "$joined" in *"{stdout_on}"*) printf "{stdout_text}" ;; esac')
        elif stdout_text:
            script.append(f'printf "{stdout_text}"')
        script.append("exit 0")
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(script) + "\n")
        os.chmod(self.path, os.stat(self.path).st_mode | stat.S_IEXEC)

    def calls(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log, encoding="utf-8") as handle:
            return [line for line in handle.read().splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# profile_hardware.py: schema and plan
# --------------------------------------------------------------------------- #
class ProfilerSchemaTests(unittest.TestCase):
    def test_dry_run_payload_matches_schema(self):
        payload = ph.profile(backend="dry-run")

        ph.validate_payload(payload)
        self.assertEqual(payload["backend"], "dry_run")
        self.assertFalse(payload["measured"])
        self.assertIsNone(payload["device"])
        self.assertEqual(payload["gemm"]["M_values"], list(ph.M_VALUES))
        self.assertEqual(payload["attention_kv"]["contexts"], list(ph.CONTEXT_VALUES))
        for entry in payload["gemm"]["precisions"]:
            for model in entry["models"].values():
                self.assertEqual(set(model["F_eff_tflops"]), {str(m) for m in ph.M_VALUES})
                self.assertTrue(all(v is None for v in model["F_eff_tflops"].values()))
        for model in payload["attention_kv"]["models"].values():
            self.assertEqual(set(model["points"]), {str(t) for t in ph.CONTEXT_VALUES})
            for point in model["points"].values():
                self.assertIsNone(point["kv_read_GB_s"])
                self.assertEqual(point["skipped"], "dry_run")
        bw = payload["streaming_bandwidth"]
        for key in ("read_write_GB_s", "read_only_GB_s", "bw_eff_GB_s"):
            self.assertIn(key, bw["definition"])
            self.assertIsNone(bw[key])
        self.assertIsNone(payload["launch_overhead"]["tau_launch_us"])

    def test_dry_run_works_without_torch(self):
        with mock.patch.object(ph, "torch", None):
            payload = ph.profile(backend="auto")
            ph.validate_payload(payload)
            self.assertEqual(payload["backend"], "dry_run")
            self.assertIsNone(payload["environment"]["torch_version"])
            self.assertEqual(ph.resolve_backend("auto"), "dry_run")

    def test_dry_run_covers_every_requested_model(self):
        models = list(ph.MODEL_SHAPES)
        payload = ph.profile(backend="dry-run", models=models)
        for entry in payload["gemm"]["precisions"]:
            self.assertEqual(set(entry["models"]), set(models))
        self.assertEqual(set(payload["attention_kv"]["models"]), set(models))

    def test_grid_matches_research_plan(self):
        self.assertEqual(ph.M_VALUES, (1, 2, 4, 8, 16, 32, 64, 128))
        self.assertEqual(ph.CONTEXT_VALUES, (512, 2048, 4096, 8192))

    def test_real_model_dimensions(self):
        plan = ph.build_plan()
        qwen = plan["models"]
        self.assertEqual(qwen["qwen2.5-1.5b-instruct"]["shape"]["vocab_size"], 151936)
        self.assertEqual(qwen["qwen2.5-3b-instruct"]["shape"]["vocab_size"], 151936)
        self.assertEqual(qwen["qwen2.5-7b-instruct"]["shape"]["vocab_size"], 152064)
        self.assertEqual(qwen["llama-3.2-3b-instruct"]["shape"]["vocab_size"], 128256)
        self.assertEqual(qwen["qwen2.5-1.5b-instruct"]["shape"]["hidden_size"], 1536)
        self.assertEqual(qwen["qwen2.5-1.5b-instruct"]["shape"]["intermediate_size"], 8960)
        self.assertEqual(qwen["qwen2.5-7b-instruct"]["shape"]["hidden_size"], 3584)
        # lm_head must be part of the measured GEMM set (research-plan 2.2).
        self.assertIn("lm_head", qwen["qwen2.5-1.5b-instruct"]["linear_shapes"])
        self.assertEqual(
            qwen["qwen2.5-1.5b-instruct"]["gemm_flops"]["1"]["lm_head"],
            2 * 1 * 1536 * 151936,
        )

    def test_kv_cache_size_is_model_specific(self):
        plan = ph.build_plan()
        qwen = plan["models"]["qwen2.5-7b-instruct"]["kv_cache_mib"]["8192"]
        # 2 * 4 kv heads * 128 head_dim * 8192 tokens * 28 layers * 2 bytes
        expected = 2 * 4 * 128 * 8192 * 28 * 2 / (1024 * 1024)
        self.assertAlmostEqual(qwen, expected, places=3)

    def test_validate_payload_rejects_broken_payloads(self):
        payload = ph.profile(backend="dry-run")

        broken = json.loads(json.dumps(payload))
        del broken["gemm"]["precisions"][0]["models"]["qwen2.5-1.5b-instruct"]["F_eff_tflops"]["1"]
        with self.assertRaises(ph.SchemaError):
            ph.validate_payload(broken)

        broken = json.loads(json.dumps(payload))
        broken["streaming_bandwidth"]["bw_eff_GB_s"] = -1.0
        with self.assertRaises(ph.SchemaError):
            ph.validate_payload(broken)

        broken = json.loads(json.dumps(payload))
        broken["launch_overhead"]["tau_launch_us"] = "fast"
        with self.assertRaises(ph.SchemaError):
            ph.validate_payload(broken)

        broken = json.loads(json.dumps(payload))
        broken["measured"] = True
        with self.assertRaises(ph.SchemaError):
            ph.validate_payload(broken)

        with self.assertRaises(ph.SchemaError):
            ph.validate_payload(payload, require_measurements=True)

    def test_dry_run_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "profile.json")
            code, stdout, stderr = run_cli(
                [PROFILER, "--backend", "dry-run", "--json", "--out", out, "--quiet"]
            )
            self.assertEqual(code, 0, stderr)
            payload = json.loads(stdout)
            ph.validate_payload(payload)
            with open(out, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["backend"], "dry_run")

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(KeyError):
            ph.profile(backend="dry-run", models=["not-a-model"])


@unittest.skipUnless(TORCH_AVAILABLE, "torch is required for the CPU smoke profile")
class ProfilerCpuSmokeTests(unittest.TestCase):
    """Fast CPU profile: proves the measured code path, not just the schema."""

    @classmethod
    def setUpClass(cls):
        cls.payload = ph.profile(
            backend="cpu",
            models=["qwen2.5-1.5b-instruct"],
            precisions=["float16"],
            m_values=(1, 2),
            contexts=(512,),
            buffer_mib=(8,),
            trials=1,
            inner=1,
            flop_budget=5e7,
            kv_budget_bytes=64 * 1024 * 1024,
            launches=8,
        )

    def test_schema_allows_measured_payload(self):
        ph.validate_payload(self.payload, require_measurements=True)
        self.assertEqual(self.payload["backend"], "cpu")
        self.assertTrue(self.payload["measured"])
        self.assertEqual(self.payload["device"], "cpu")

    def test_streaming_bandwidth_reports_both_conventions(self):
        bw = self.payload["streaming_bandwidth"]
        self.assertGreater(bw["read_write_GB_s"], 0)
        self.assertGreater(bw["read_only_GB_s"], 0)
        self.assertEqual(bw["bw_eff_GB_s"], bw["read_write_GB_s"])
        # copy rw includes read+write, so it must be at least the read-only leg.
        sample = bw["samples"][0]
        # read_write counts read+write, so it doubles the one-direction figure
        self.assertAlmostEqual(
            bw["read_write_GB_s"], 2 * sample["copy_read_only_GB_s"], delta=0.5 * bw["read_write_GB_s"]
        )
        self.assertEqual(sample["buffer_mib"], 8)

    def test_gemm_curve_reports_effective_compute(self):
        entry = self.payload["gemm"]["precisions"][0]
        self.assertEqual(entry["precision"], "float16")
        model = entry["models"]["qwen2.5-1.5b-instruct"]
        self.assertGreater(model["F_eff_tflops"]["1"], 0)
        self.assertIn("qkv_proj", model["per_shape"]["1"])
        self.assertEqual(model["per_shape"]["1"]["qkv_proj"]["flops"], 2 * 1 * 1536 * 2048)
        self.assertIn("lm_head", model["per_shape"]["1"])

    def test_attention_kv_measured(self):
        points = self.payload["attention_kv"]["models"]["qwen2.5-1.5b-instruct"]["points"]
        point = points["512"]
        self.assertGreater(point["kv_read_GB_s"], 0)
        self.assertGreater(point["attn_ms_per_layer"], 0)
        self.assertGreater(point["attn_kv_GB_s"], 0)
        self.assertIn(point["gqa_mode"], {"enable_gqa", "repeat_kv"})

    def test_launch_overhead_measured(self):
        launch = self.payload["launch_overhead"]
        self.assertGreater(launch["tau_launch_us"], 0)
        self.assertGreater(launch["launch_plus_sync_us"], 0)

    def test_errors_are_reported_not_raised(self):
        self.assertIsInstance(self.payload["errors"], list)


# --------------------------------------------------------------------------- #
# run_colab_job.py: plan construction (dry run only, 0 CCU)
# --------------------------------------------------------------------------- #
class ColabPlanTests(unittest.TestCase):
    JOB = "unit-plan"

    def build(self, *extra):
        argv = [
            "--job", self.JOB,
            "--script", PROFILER,
            "--json",
            "--dry-run",
            *extra,
        ]
        code, stdout = capture_main(rc, argv)
        self.assertEqual(code, 0)
        return json.loads(stdout)

    def test_run_mode_plan_is_isolated_and_carries_hf_env(self):
        plan = self.build("--gpu", "T4", "--artifact", "/content/results/v2_paper/p.json")

        self.assertEqual(plan["config"], "/tmp/colab-unit-plan.json")
        self.assertEqual(plan["session"], "sdbb-unit-plan")
        self.assertEqual(plan["env"]["HF_HUB_ENABLE_HF_TRANSFER"], "1")
        self.assertEqual(plan["env"]["HF_HOME"], "/content/hf_cache")
        self.assertTrue(plan["env"]["HF_HOME"].startswith("/content/"))
        self.assertNotIn("drive", plan["env"]["HF_HOME"].lower())

        # every colab invocation is namespaced by --config
        for step in plan["steps"] + plan["cleanup"]:
            self.assertEqual(step["argv"][1], "--config")
            self.assertEqual(step["argv"][2], "/tmp/colab-unit-plan.json")

        names = [step["name"] for step in plan["steps"]]
        self.assertEqual(names, ["run", "download"])
        run_argv = plan["steps"][0]["argv"]
        self.assertEqual(run_argv[3], "run")
        self.assertIn("--gpu", run_argv)
        self.assertEqual(run_argv[run_argv.index("--gpu") + 1], "T4")
        self.assertIn("--keep", run_argv)  # needed to download before release
        self.assertIn("HF_HUB_ENABLE_HF_TRANSFER=1", " ".join(run_argv))
        self.assertIn(PROFILER, run_argv)

        self.assertEqual([step["name"] for step in plan["cleanup"]], ["stop"])
        stop_argv = plan["cleanup"][0]["argv"]
        self.assertEqual(stop_argv[3], "stop")
        self.assertEqual(stop_argv[4:], ["-s", "sdbb-unit-plan"])

        self.assertEqual(plan["gpu"], "T4")
        self.assertGreater(plan["ccu_estimate"]["rate_ccu_per_hour"], 0)

    def test_run_mode_without_artifacts_releases_vm_implicitly(self):
        plan = self.build("--gpu", "L4")
        self.assertEqual([step["name"] for step in plan["steps"]], ["run"])
        self.assertNotIn("--keep", plan["steps"][0]["argv"])
        self.assertEqual(plan["cleanup"], [])

    def test_session_mode_plan_always_stops_and_cleans_cache(self):
        plan = self.build(
            "--gpu", "A100",
            "--mode", "session",
            "--artifact", "/content/results/v2_paper/matrix.json",
        )

        self.assertEqual(
            [step["name"] for step in plan["steps"]], ["new", "exec", "download"]
        )
        new_argv = plan["steps"][0]["argv"]
        self.assertEqual(new_argv[3:], ["new", "-s", "sdbb-unit-plan", "--gpu", "A100"])

        exec_argv = plan["steps"][1]["argv"]
        self.assertEqual(exec_argv[3], "exec")
        self.assertIn("-f", exec_argv)
        self.assertEqual(exec_argv[exec_argv.index("-f") + 1], PROFILER)

        download = plan["steps"][2]["argv"]
        self.assertEqual(download[3], "download")
        self.assertTrue(download[-1].startswith(plan["local_dir"]))
        self.assertTrue(download[-1].endswith("matrix.json"))

        cleanup_names = [step["name"] for step in plan["cleanup"]]
        self.assertEqual(cleanup_names, ["cache-cleanup", "stop"])
        cleanup_stdin = plan["cleanup"][0]["stdin"]
        self.assertIn("/content/hf_cache", cleanup_stdin)
        self.assertIn("rmtree", cleanup_stdin)
        self.assertEqual(plan["cleanup"][1]["argv"][3:], ["stop", "-s", "sdbb-unit-plan"])

    def test_session_mode_forwards_script_args_via_entrypoint(self):
        plan = self.build(
            "--gpu", "T4", "--mode", "session",
            "--script-arg=--backend", "--script-arg=cuda",
            "--script-arg=--out", "--script-arg=/content/p.json",
        )
        exec_step = plan["steps"][1]
        entry = exec_step["argv"][exec_step["argv"].index("-f") + 1]
        self.assertTrue(entry.endswith("colab-unit-plan-entry.py"))
        source = exec_step["files"][entry]
        self.assertIn("runpy.run_path", source)
        self.assertIn("--backend", source)
        self.assertIn("cuda", source)
        self.assertIn("sys.argv", source)

    def test_dry_run_never_touches_ccu(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = StubColab(tmp)
            code, stdout = capture_main(
                rc,
                ["--job", "nouccu", "--script", PROFILER, "--dry-run",
                 "--colab-bin", stub.path, "--gpu", "T4"],
            )
            self.assertEqual(code, 0)
            self.assertIn("dry-run", stdout)
            self.assertEqual(stub.calls(), [])

    def test_missing_confirm_prints_plan_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = StubColab(tmp)
            code, stdout = capture_main(
                rc,
                ["--job", "noconfirm", "--script", PROFILER, "--colab-bin", stub.path,
                 "--gpu", "T4"],
            )
            self.assertEqual(code, 0)
            self.assertIn("pass --confirm", stdout)
            self.assertEqual(stub.calls(), [])

    def test_missing_script_is_rejected(self):
        code, _stdout, stderr = run_cli(
            [RUNNER, "--job", "missing", "--script", "code/does-not-exist.py",
             "--dry-run"]
        )
        self.assertEqual(code, 2)
        self.assertIn("script not found", stderr)

    def test_env_pairs_must_be_key_value(self):
        argv = ["--job", "badenv", "--script", PROFILER, "--dry-run", "--env", "oops"]
        code, _stdout = capture_main(rc, argv)
        self.assertEqual(code, 2)

    def test_artifact_must_be_absolute(self):
        with self.assertRaises(rc.PlanError):
            rc.parse_artifacts(["relative/path.json"])
        self.assertEqual(
            rc.parse_artifacts(["/content/x.json:y.json"]),
            [{"remote": "/content/x.json", "local_name": "y.json"}],
        )

    def test_cleanup_path_guard(self):
        self.assertEqual(rc._check_cleanup_path("/content/hf_cache"), "/content/hf_cache")
        for bad in ("/", "/content", "/home/ubuntu/cache", "/etc/passwd"):
            with self.subTest(path=bad), self.assertRaises(rc.PlanError):
                rc._check_cleanup_path(bad)

    def test_hf_env_can_disable_transfer(self):
        env = rc.hf_env("/content/hf_cache", hf_transfer=False)
        self.assertNotIn("HF_HUB_ENABLE_HF_TRANSFER", env)
        self.assertEqual(env["HF_HOME"], "/content/hf_cache")


# --------------------------------------------------------------------------- #
# run_colab_job.py: execution against a stub CLI (still 0 CCU)
# --------------------------------------------------------------------------- #
class ColabRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="colab-stub-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.local_dir = os.path.join(self.tmp, "results")
        self.entry = os.path.join(self.tmp, "colab-runner-test-entry.py")

    def test_session_mode_stops_session_after_job_failure(self):
        stub = StubColab(self.tmp, failures={" exec ": 3})
        code, _stdout = capture_main(
            rc,
            ["--job", "fail-session", "--script", PROFILER, "--mode", "session",
             "--confirm", "--colab-bin", stub.path, "--gpu", "T4",
             "--local-dir", self.local_dir],
        )
        self.assertEqual(code, 3)
        calls = stub.calls()
        self.assertTrue(any(call.startswith("--config /tmp/colab-fail-session.json new") for call in calls), calls)
        self.assertTrue(any(" exec " in call for call in calls), calls)
        # cleanup must have run even though the job failed
        self.assertTrue(any("stop -s sdbb-fail-session" in call for call in calls), calls)
        self.assertEqual(calls[-1].strip(), "--config /tmp/colab-fail-session.json stop -s sdbb-fail-session")
        # HF env is injected on the exec call
        exec_calls = [call for call in calls if " exec " in call and " -f " in call]
        self.assertTrue(all("HF_HUB_ENABLE_HF_TRANSFER=1" in call for call in exec_calls))
        self.assertTrue(all("HF_HOME=/content/hf_cache" in call for call in exec_calls))

    def test_run_mode_downloads_artifacts_then_stops(self):
        stub = StubColab(self.tmp, stdout_text="stub-stdout\n", stdout_on=" run ")
        capture_path = os.path.join(self.tmp, "out.json")
        code, _stdout = capture_main(
            rc,
            ["--job", "ok-run", "--script", PROFILER, "--mode", "run", "--confirm",
             "--colab-bin", stub.path, "--gpu", "T4", "--local-dir", self.local_dir,
             "--artifact", "/content/results/v2_paper/profile.json",
             "--capture-stdout", capture_path],
        )
        self.assertEqual(code, 0)
        calls = stub.calls()
        self.assertEqual(len(calls), 3, calls)
        self.assertIn(" run ", calls[0])
        self.assertIn("--keep", calls[0])
        self.assertIn("--gpu T4", calls[0])
        self.assertIn(" download ", calls[1])
        self.assertIn("/content/results/v2_paper/profile.json", calls[1])
        self.assertIn(os.path.join(self.local_dir, "profile.json"), calls[1])
        self.assertIn(" stop -s sdbb-ok-run", calls[2])
        # stdout of the job is captured into the requested local file
        with open(capture_path, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "stub-stdout\n")

    def test_run_mode_failure_skips_download_but_releases_vm(self):
        stub = StubColab(self.tmp, failures={" run ": 7})
        code, _stdout = capture_main(
            rc,
            ["--job", "fail-run", "--script", PROFILER, "--mode", "run", "--confirm",
             "--colab-bin", stub.path, "--gpu", "T4", "--local-dir", self.local_dir,
             "--artifact", "/content/results/v2_paper/profile.json"],
        )
        self.assertEqual(code, 7)
        calls = stub.calls()
        self.assertFalse(any(" download " in call for call in calls), calls)
        self.assertIn("stop -s sdbb-fail-run", calls[-1])

    def test_require_artifacts_turns_download_failure_into_job_failure(self):
        stub = StubColab(self.tmp, failures={" download ": 5})
        code, _stdout = capture_main(
            rc,
            ["--job", "dl", "--script", PROFILER, "--mode", "session", "--confirm",
             "--colab-bin", stub.path, "--gpu", "L4", "--local-dir", self.local_dir,
             "--artifact", "/content/x.json", "--require-artifacts"],
        )
        self.assertEqual(code, 5)
        calls = stub.calls()
        self.assertTrue(any(" download " in call for call in calls))
        self.assertTrue(any("stop -s sdbb-dl" in call for call in calls))

    def test_session_mode_writes_generated_entrypoint(self):
        stub = StubColab(self.tmp)
        code, _stdout = capture_main(
            rc,
            ["--job", "runner-test", "--script", PROFILER, "--mode", "session",
             "--confirm", "--colab-bin", stub.path, "--gpu", "T4",
             "--script-arg=--json", "--script-arg=--backend",
             "--script-arg=dry-run", "--script-arg=--out",
             "--script-arg=" + os.path.join(self.tmp, "entry-profile.json"),
             "--local-dir", self.local_dir],
        )
        self.assertEqual(code, 0)
        entry = "/tmp/colab-runner-test-entry.py"
        self.assertTrue(os.path.isfile(entry))
        try:
            with open(entry, encoding="utf-8") as handle:
                source = handle.read()
            self.assertIn("runpy.run_path", source)
            self.assertIn("--json", source)
            self.assertIn(PROFILER, source)
            run = subprocess.run(
                [sys.executable, entry], text=True, capture_output=True,
                cwd=REPO_ROOT, check=False,
            )
            # the generated entrypoint really forwards sys.argv to the script
            self.assertEqual(run.returncode, 0, run.stderr)
            json.loads(run.stdout)
        finally:
            if os.path.exists(entry):
                os.remove(entry)

    def test_runner_reports_nonzero_and_runs_cleanup(self):
        stub = StubColab(self.tmp, failures={" exec ": 4})
        ns = rc.build_parser().parse_args(
            ["--job", "direct", "--script", PROFILER, "--mode", "session",
             "--colab-bin", stub.path, "--gpu", "T4", "--local-dir", self.local_dir]
        )
        plan = rc.build_plan(ns)
        runner = rc.Runner(dry_run=False, echo=lambda _m: None)
        self.assertEqual(runner.run(plan), 4)
        names = [step["name"] for step in runner.executed]
        self.assertIn("new", names)
        self.assertIn("stop", names)
        self.assertLess(names.index("new"), names.index("stop"))
        self.assertEqual(names[-1], "stop")


class CliSmokeTests(unittest.TestCase):
    """Both CLIs must be importable/runnable exactly as documented."""

    def test_runner_help(self):
        code, stdout, stderr = run_cli([RUNNER, "--help"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("--dry-run", stdout)
        self.assertIn("--confirm", stdout)

    def test_profiler_help(self):
        code, stdout, stderr = run_cli([PROFILER, "--help"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("--backend", stdout)
        self.assertIn("--flop-budget", stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)

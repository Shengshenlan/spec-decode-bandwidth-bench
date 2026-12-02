"""Safe Colab CLI runner for the Stage 0-5 experiment matrix.

Wraps the local ``colab`` CLI (``pip install google-colab-cli`` /
``uv tool install google-colab-cli``) so a long GPU job can be launched with
one reproducible command, and so an interrupted job can never leave a billable
VM running.

Hard rules this module implements (from ``colab skill`` and
``docs/research-plan.md`` section 5):

* **Session state is isolated per job**: every call is
  ``colab --config /tmp/colab-<job>.json ...`` so parallel or agent runs never
  share (or corrupt) ``~/.config/colab-cli/sessions.json``.
* **One-shot mode** (default): a single ``colab run --gpu <T4|L4|A100>`` call
  that allocates, executes and releases the VM by itself.
* **Session mode** is wrapped in ``try``/``finally``: the ``colab stop -s
  <name>`` step always runs, even on exception, SIGINT or SIGTERM.
* **Weights never land in Google Drive**: ``HF_HUB_ENABLE_HF_TRANSFER=1`` and
  ``HF_HOME=/content/hf_cache`` are injected automatically and the local NVMe
  cache is deleted after the job (only allow-listed remote paths under
  ``/content``, ``/tmp`` or ``/root/.cache`` can be cleaned).
* **``--dry-run`` prints the complete plan and executes nothing**, which is the
  zero-CCU way to review a command line before spending compute.
* Real execution requires ``--confirm`` so a stray invocation cannot burn CCU.

Examples::

    # zero CCU: show every command that would run
    python code/run_colab_job.py --job t4-profile --gpu T4 --mode run \
        --script code/profile_hardware.py --script-arg=--backend --script-arg=cuda \
        --artifact /content/results/v2_paper/profile.json --dry-run

    # one-shot GPU run, capture stdout into results/v2_paper/
    python code/run_colab_job.py --job t4-profile --gpu T4 --confirm \
        --capture-stdout profile_t4.json \
        --script code/profile_hardware.py --script-arg=--json --script-arg=--quiet

    # long job in a named session (always stopped in a finally block)
    python code/run_colab_job.py --job l4-specbench --gpu L4 --mode session --confirm \
        --session-timeout 14400 --script code/bench_vllm_matrix.py \
        --artifact /content/results/v2_paper/matrix.json
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

# CCU per hour, conservative upper bounds from docs/research-plan.md section 5.
CCU_RATE_PER_HOUR: dict[str, float] = {
    "CPU": 0.0,
    "T4": 2.0,
    "L4": 5.0,
    "G4": 5.0,
    "A100": 13.0,
    "H100": 13.0,
}
GPU_CHOICES = ("T4", "L4", "A100", "G4", "H100", "CPU")

RUNTIME_DIR = "/tmp"
# Remote paths that the post-job cleanup is allowed to delete.
CLEANUP_ALLOWLIST = ("/content", "/tmp", "/root/.cache")

DEFAULT_LOCAL_DIR = os.path.join("results", "v2_paper")
DEFAULT_HF_CACHE = "/content/hf_cache"
DEFAULT_SESSION_TIMEOUT = 1800.0


class PlanError(RuntimeError):
    """The requested job cannot be executed as specified."""


# --------------------------------------------------------------------------- #
# Plan dataclasses (plain dicts keep the plan JSON-serialisable / testable)
# --------------------------------------------------------------------------- #
def _step(name: str, argv: Sequence[str], *, stdin: str | None = None,
          capture_stdout: str | None = None, critical: bool = True,
          note: str = "", files: dict[str, str] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "argv": [str(part) for part in argv],
        "stdin": stdin,
        "capture_stdout": capture_stdout,
        "critical": critical,
        "note": note,
        "files": dict(files or {}),
    }


def resolve_colab_bin(explicit: str | None = None) -> str:
    """Prefer the local Colab CLI, then ``$COLAB_BIN``, then ``PATH``."""

    if explicit:
        return explicit
    env_bin = os.environ.get("COLAB_BIN")
    if env_bin:
        return env_bin
    candidate = os.path.expanduser("~/.local/bin/colab")
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    return "colab"


def hf_env(hf_cache: str = DEFAULT_HF_CACHE, hf_transfer: bool = True,
           extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment that keeps weights on local NVMe and never in Drive."""

    env = {
        "HF_HOME": hf_cache,
        "HF_HUB_CACHE": hf_cache,
        "TRANSFORMERS_CACHE": hf_cache,
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    if hf_transfer:
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    if extra:
        env.update(extra)
    return env


def _check_cleanup_path(path: str) -> str:
    normalised = os.path.normpath(path)
    if not any(
        normalised == prefix or normalised.startswith(prefix + os.sep)
        for prefix in CLEANUP_ALLOWLIST
    ):
        raise PlanError(
            f"refusing to clean {path!r}: only paths under "
            f"{', '.join(CLEANUP_ALLOWLIST)} may be deleted on the VM"
        )
    if normalised.count(os.sep) < 2:
        raise PlanError(f"refusing to clean {path!r}: path is too shallow")
    return normalised


def cleanup_code(paths: Sequence[str]) -> str:
    """Remote snippet that deletes the given directories (no Drive, no weights)."""

    checked = [_check_cleanup_path(path) for path in paths]
    return (
        "import os, shutil\n"
        f"for _path in {checked!r}:\n"
        "    shutil.rmtree(_path, ignore_errors=True)\n"
        "    print('[cleanup]', 'gone' if not os.path.exists(_path) else 'failed', _path)\n"
    )


def parse_artifacts(values: Sequence[str]) -> list[dict[str, str]]:
    """``--artifact /content/x.json[:local_name.json]`` -> dicts."""

    artifacts: list[dict[str, str]] = []
    for raw in values:
        for item in [part.strip() for part in raw.split(",") if part.strip()]:
            remote, _, local_name = item.partition(":")
            remote = remote.strip()
            local_name = local_name.strip() or os.path.basename(remote)
            if not remote.startswith("/"):
                raise PlanError(
                    f"artifact {remote!r} must be an absolute remote path under /content"
                )
            artifacts.append({"remote": remote, "local_name": local_name})
    return artifacts


def session_name_for(job: str) -> str:
    return f"sdbb-{_safe(job)}"


def _safe(job: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in job)


def entrypoint_source(script: str, script_args: Sequence[str]) -> str:
    """Generated ``colab exec -f`` entrypoint that restores ``sys.argv``."""

    return (
        '"""Auto-generated Colab entrypoint (colab exec takes no positional args)."""\n'
        "import runpy\nimport sys\n\n"
        f"SCRIPT = {script!r}\n"
        f"ARGS = {list(script_args)!r}\n"
        "sys.argv = [SCRIPT, *ARGS]\n"
        "runpy.run_path(SCRIPT, run_name='__main__')\n"
    )


def config_path_for(job: str) -> str:
    return os.path.join(RUNTIME_DIR, f"colab-{_safe(job)}.json")


def ccu_estimate(gpu: str, minutes: float) -> dict[str, Any]:
    rate = CCU_RATE_PER_HOUR.get(gpu.upper(), 0.0)
    hours = max(0.0, float(minutes)) / 60.0
    return {
        "gpu": gpu,
        "rate_ccu_per_hour": rate,
        "assumed_minutes": round(float(minutes), 1),
        "estimated_ccu": round(rate * hours, 3),
    }


# --------------------------------------------------------------------------- #
# Plan construction
# --------------------------------------------------------------------------- #
def build_plan(ns: argparse.Namespace) -> dict[str, Any]:
    """Pure function: namespace in, fully executable plan out (no side effects)."""

    job = ns.job
    gpu = ns.gpu.upper()
    if gpu not in GPU_CHOICES:
        raise PlanError(f"--gpu must be one of {', '.join(GPU_CHOICES)}")
    mode = ns.mode
    if mode not in {"run", "session"}:
        raise PlanError("--mode must be 'run' or 'session'")
    script = os.path.abspath(ns.script)
    artifacts = parse_artifacts(ns.artifact or [])
    local_dir = os.path.abspath(ns.local_dir or DEFAULT_LOCAL_DIR)
    capture_stdout = ns.capture_stdout
    if capture_stdout and not os.path.dirname(capture_stdout):
        capture_stdout = os.path.join(local_dir, capture_stdout)
    elif capture_stdout:
        capture_stdout = os.path.abspath(capture_stdout)
    session = ns.session or session_name_for(job)
    config = ns.config or config_path_for(job)
    colab_bin = resolve_colab_bin(ns.colab_bin)
    env = hf_env(
        ns.hf_cache or DEFAULT_HF_CACHE,
        hf_transfer=not ns.no_hf_transfer,
        extra=_parse_env_pairs(ns.env or []),
    )
    timeout = float(ns.timeout)
    script_args = list(ns.script_arg or [])
    base = [colab_bin, "--config", config]
    env_flags: list[str] = []
    for key, value in env.items():
        env_flags += ["--env", f"{key}={value}"]

    steps: list[dict[str, Any]] = []
    cleanup: list[dict[str, Any]] = []

    if mode == "run":
        run_argv = base + ["run", "--gpu", gpu, "--session", session]
        if timeout > 0:
            run_argv += ["--timeout", _fmt_seconds(timeout)]
        if ns.high_mem:
            run_argv += ["--high-mem", "true"]
        if artifacts or ns.keep:
            # Downloads cannot happen after the VM is released.
            run_argv += ["--keep"]
        run_argv += env_flags
        run_argv += [script, *script_args]
        steps.append(
            _step(
                "run",
                run_argv,
                capture_stdout=capture_stdout,
                note=(
                    "colab run: allocate -> execute -> download artifacts (if --keep) "
                    "-> release"
                ),
            )
        )
        for artifact in artifacts:
            steps.append(_download_step(base, session, artifact, local_dir, ns))
        if artifacts or ns.keep:
            # A kept VM must always be released, even if a download failed.
            cleanup.append(
                _step(
                    "stop",
                    base + ["stop", "-s", session],
                    critical=False,
                    note="finally: always release the VM kept for artifacts/--keep",
                )
            )
    else:
        new_argv = base + ["new", "-s", session]
        if gpu != "CPU":
            new_argv += ["--gpu", gpu]
        if ns.high_mem:
            new_argv += ["--high-mem", "true"]
        steps.append(
            _step("new", new_argv, note="allocate the named session (billable)")
        )
        if ns.install:
            steps.append(
                _step(
                    "install",
                    base + ["install", "-s", session, *ns.install],
                    note="pip/uv install on the VM before the job",
                )
            )
        exec_argv = base + ["exec", "-s", session]
        files: dict[str, str] = {}
        if script_args:
            # `colab exec` takes no positional args, so forward them through a
            # tiny generated entrypoint that restores sys.argv and runs the
            # script with __name__ == '__main__'.
            entry = os.path.join(
                os.path.dirname(config) or RUNTIME_DIR, f"colab-{_safe(job)}-entry.py"
            )
            files[entry] = entrypoint_source(script, script_args)
            exec_argv += ["-f", entry]
        else:
            exec_argv += ["-f", script]
        if timeout > 0:
            exec_argv += ["--timeout", _fmt_seconds(timeout)]
        exec_argv += env_flags
        steps.append(
            _step(
                "exec",
                exec_argv,
                capture_stdout=capture_stdout,
                note="execute the local script on the running VM (no upload needed)",
                files=files,
            )
        )
        for artifact in artifacts:
            steps.append(_download_step(base, session, artifact, local_dir, ns))
        cleanup.append(
            _step(
                "stop",
                base + ["stop", "-s", session],
                critical=False,
                note="finally: always release the session",
            )
        )

    if ns.clean_cache and mode == "session":
        cleanup.insert(
            0,
            _step(
                "cache-cleanup",
                base + ["exec", "-s", session],
                stdin=cleanup_code([env["HF_HOME"]]) + "print('[cleanup] hf cache removed')\n",
                critical=False,
                note=f"finally: delete {env['HF_HOME']} on the VM (never synced to Drive)",
            ),
        )

    plan = {
        "job": job,
        "mode": mode,
        "gpu": gpu,
        "session": session,
        "config": config,
        "colab_bin": colab_bin,
        "script": script,
        "script_args": script_args,
        "script_exists": os.path.isfile(script),
        "local_dir": local_dir,
        "capture_stdout": ns.capture_stdout,
        "env": env,
        "artifacts": artifacts,
        "steps": steps,
        "cleanup": cleanup,
        "clean_cache": bool(ns.clean_cache),
        "require_confirmation": not ns.confirm,
        "ccu_estimate": ccu_estimate(gpu, ns.assumed_minutes),
        "notes": [
            "Every colab call is namespaced by --config so parallel jobs never share state.",
            "Weights go to HF_HOME on local NVMe; Google Drive is never mounted.",
            "cpython exit codes propagate through colab run/exec.",
        ],
    }
    return plan


def _download_step(base: Sequence[str], session: str, artifact: dict[str, str],
                   local_dir: str, ns: argparse.Namespace) -> dict[str, Any]:
    return _step(
        "download",
        base
        + [
            "download",
            "-s",
            session,
            artifact["remote"],
            os.path.join(local_dir, artifact["local_name"]),
        ],
        critical=bool(ns.require_artifacts),
        note=f"artifact {artifact['remote']}",
    )


def _fmt_seconds(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _parse_env_pairs(values: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in values:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise PlanError(f"--env must be KEY=VALUE, got {item!r}")
        out[key.strip()] = value
    return out


def format_plan(plan: dict[str, Any]) -> str:
    """Human readable, copy-pasteable plan (dry-run output)."""

    lines = [
        f"job      : {plan['job']}",
        f"mode     : {plan['mode']}",
        f"gpu      : {plan['gpu']}",
        f"session  : {plan['session']}",
        f"config   : {plan['config']}",
        f"colab    : {plan['colab_bin']}",
        f"script   : {plan['script']}"
        + ("" if plan["script_exists"] else "  [MISSING]"),
        f"env      : {json.dumps(plan['env'], sort_keys=True)}",
        f"local dir: {plan['local_dir']}",
    ]
    est = plan["ccu_estimate"]
    lines.append(
        f"ccu      : ~{est['estimated_ccu']} CCU "
        f"({est['gpu']} @ {est['rate_ccu_per_hour']} CCU/h x {est['assumed_minutes']} min)"
    )
    lines.append("")
    lines.append("main steps:")
    for index, step in enumerate(plan["steps"], 1):
        lines.append(f"  {index}. [{step['name']}] {shlex.join(step['argv'])}")
        if step.get("capture_stdout"):
            lines.append(f"       stdout -> {step['capture_stdout']}")
        if step.get("stdin"):
            lines.append("       stdin  <- generated remote snippet")
        for path in (step.get("files") or {}):
            lines.append(f"       writes : {path} (generated)")
        if step.get("note"):
            lines.append(f"       note   : {step['note']}")
    if plan["cleanup"]:
        lines.append("")
        lines.append("finally (always executed):")
        for index, step in enumerate(plan["cleanup"], 1):
            lines.append(f"  {index}. [{step['name']}] {shlex.join(step['argv'])}")
            if step.get("note"):
                lines.append(f"       note   : {step['note']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
class Runner:
    """Executes a plan, streaming output, always running the cleanup steps."""

    def __init__(self, dry_run: bool = False, echo=lambda msg: print(msg, file=sys.stderr, flush=True)):
        self.dry_run = dry_run
        self.echo = echo
        self.executed: list[dict[str, Any]] = []

    def preflight(self, plan: dict[str, Any]) -> None:
        if not plan["script_exists"]:
            raise PlanError(f"script not found: {plan['script']}")
        if not self.dry_run:
            if os.sep in plan["colab_bin"] and not os.path.isfile(plan["colab_bin"]):
                raise PlanError(f"colab CLI not found: {plan['colab_bin']}")
            if shutil.which(plan["colab_bin"]) is None and not os.path.isfile(plan["colab_bin"]):
                raise PlanError(f"colab CLI not executable: {plan['colab_bin']}")

    def run(self, plan: dict[str, Any]) -> int:
        self.preflight(plan)
        status = 0
        try:
            for step in plan["steps"]:
                code = self._execute(step)
                if code != 0 and step["critical"]:
                    status = code
                    self.echo(f"error: step {step['name']!r} failed with exit {code}")
                    break
        finally:
            for step in plan["cleanup"]:
                try:
                    self._execute(step)
                except Exception as exc:  # cleanup must never mask the job result
                    self.echo(f"warning: cleanup step {step['name']!r} failed: {exc}")
        return status

    def _materialize(self, step: dict[str, Any]) -> None:
        """Write generated files (e.g. the session-mode entrypoint) to disk."""

        for path, content in (step.get("files") or {}).items():
            directory = os.path.dirname(os.path.abspath(path))
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(content)

    def _execute(self, step: dict[str, Any]) -> int:
        self.executed.append(step)
        if self.dry_run:
            self.echo(f"[dry-run] {shlex.join(step['argv'])}")
            return 0
        self._materialize(step)
        capture = step.get("capture_stdout")
        stdin_text = step.get("stdin")
        if capture:
            os.makedirs(os.path.dirname(os.path.abspath(capture)) or ".", exist_ok=True)
            self.echo(f"[run] {step['name']}: {' '.join(step['argv'])} > {capture}")
            with open(capture, "w", encoding="utf-8") as handle:
                proc = subprocess.run(
                    step["argv"],
                    input=stdin_text,
                    text=True,
                    stdout=handle,
                    check=False,
                )
            return proc.returncode
        self.echo(f"[run] {step['name']}: {shlex.join(step['argv'])}")
        proc = subprocess.run(
            step["argv"],
            input=stdin_text,
            text=True,
            check=False,
        )
        return proc.returncode


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safe Colab CLI runner (one-shot or finally-protected session).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Real runs require --confirm. Without it (or with --dry-run) only the "
            "plan is printed and no Colab VM is ever allocated."
        ),
    )
    parser.add_argument("--job", required=True, help="job id, used for config/session names")
    parser.add_argument("--gpu", default="T4", choices=GPU_CHOICES)
    parser.add_argument("--mode", default="run", choices=("run", "session"))
    parser.add_argument("--script", required=True, help="local python file to execute remotely")
    parser.add_argument("--script-arg", action="append", default=[],
                        help="argument forwarded to the remote script (repeatable)")
    parser.add_argument("--session", default=None, help="session name (default: sdbb-<job>)")
    parser.add_argument("--config", default=None,
                        help="colab session-state file (default: /tmp/colab-<job>.json)")
    parser.add_argument("--colab-bin", default=None,
                        help="path to the colab CLI (default: $COLAB_BIN or ~/.local/bin/colab)")
    parser.add_argument("--artifact", action="append", default=[],
                        help="remote path [:]local name, downloaded into --local-dir (repeatable)")
    parser.add_argument("--local-dir", default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--capture-stdout", default=None,
                        help="write the job's stdout to this local path (e.g. results/v2_paper/x.json)")
    parser.add_argument("--hf-cache", default=DEFAULT_HF_CACHE,
                        help="remote HF cache directory on local NVMe")
    parser.add_argument("--no-hf-transfer", action="store_true",
                        help="do not set HF_HUB_ENABLE_HF_TRANSFER=1")
    parser.add_argument("--env", action="append", default=[], help="extra KEY=VALUE env")
    parser.add_argument("--install", action="append", default=[],
                        help="package installed on the VM in session mode (repeatable)")
    parser.add_argument("--high-mem", action="store_true", help="request a high-RAM shape")
    parser.add_argument("--keep", action="store_true", help="keep the VM after --mode run")
    parser.add_argument("--no-clean-cache", dest="clean_cache", action="store_false",
                        help="keep /content/hf_cache on the VM")
    parser.add_argument("--require-artifacts", action="store_true",
                        help="treat a failed download as a job failure")
    parser.add_argument("--timeout", type=float, default=DEFAULT_SESSION_TIMEOUT,
                        help="seconds without output before colab gives up (0 = no limit)")
    parser.add_argument("--session-timeout", dest="timeout", type=float,
                        help=argparse.SUPPRESS)
    parser.add_argument("--assumed-minutes", type=float, default=10.0,
                        help="wall-clock guess used only for the CCU estimate")
    parser.add_argument("--confirm", action="store_true",
                        help="required to actually spend CCU (otherwise plan only)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, execute nothing")
    parser.add_argument("--json", action="store_true", help="print the plan as JSON (implies --dry-run)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    try:
        plan = build_plan(ns)
    except PlanError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    dry_run = bool(ns.dry_run or ns.json or not ns.confirm)
    if not plan["script_exists"]:
        print(f"error: script not found: {plan['script']}", file=sys.stderr)
        return 2
    if ns.json:
        json.dump(plan, sys.stdout, indent=2)
        sys.stdout.write("\n")
    elif dry_run:
        print(format_plan(plan))
        print()
    if dry_run:
        if not ns.json:
            print("dry-run: no Colab VM was allocated and nothing was executed.")
            print("pass --confirm to execute this plan.")
        return 0

    runner = Runner(dry_run=False)

    def _handler(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[sig] = signal.signal(sig, _handler)
        except (ValueError, OSError):  # pragma: no cover - non-main thread
            pass
    try:
        return runner.run(plan)
    except KeyboardInterrupt:
        print("interrupted: cleanup steps already ran", file=sys.stderr)
        return 130
    finally:
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):  # pragma: no cover
                pass


if __name__ == "__main__":
    raise SystemExit(main())

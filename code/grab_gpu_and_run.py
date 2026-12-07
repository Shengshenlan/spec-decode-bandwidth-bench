"""Cross-platform Colab GPU grabber and bounded runner for Issue #15 (and general slices).

Polls ``colab new --gpu <GPU>`` with fast-fail retries (``COLAB_CLI_ASSIGN_RETRIES=0``)
until a requested GPU allocates, uploads the frozen measurement bundle (and natural
workload inputs when needed), runs ``code/paper_measure.py`` on the remote VM while
downloading ``/content/requests.jsonl`` and ``/content/paper.log`` every few seconds,
and ALWAYS releases the VM in a ``finally`` block.

Designed to work cleanly on Windows, macOS, and Linux:
  * Auto-discovers ``colab`` / ``colab.exe`` (including Python user Scripts on Windows).
  * Stores session state and temp files under ``tempfile.gettempdir()`` instead of ``/tmp``.
  * Writes LF-only POSIX remote ``job.sh`` regardless of host OS.
  * Detects unauthenticated Colab CLI immediately and exits with actionable instructions
    instead of polling in a loop.
  * Supports ``--arm-order ar_spec | spec_ar`` for Issue #15 arm-order rotation.
  * Requires ``--confirm`` before spending any CCU (otherwise prints a 0-CCU dry-run plan).

Example (0-CCU dry-run preview):
    python code/grab_gpu_and_run.py --gpu-order L4 T4 --models M1 --suites nq_open spec_bench

Example (live grab & run for Issue #15 once logged in via `colab usage`):
    python code/grab_gpu_and_run.py --gpu-order L4 T4 --models M1 --suites nq_open spec_bench \\
        --arm-order ar_spec --minutes 45 --max-wait-minutes 60 --confirm
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
ATTEMPT_LOG = ROOT / "results" / "v2_paper" / "prospective" / "colab_attempts.jsonl"
BUNDLE_FILES = (
    "paper_measure.py",
    "stage1_l4_experiment.py",
    "stage2_matrix_experiment.py",
    "bench_vllm_matrix.py",
)
NATURAL_SUITES = frozenset({"nq_open", "spec_bench", "temp"})
AUTH_ERROR_MARKERS = (
    "Unauthorized",
    "not authenticated",
    "invalid_grant",
    "RefreshError",
    "HTTP 401",
    "401 Client Error",
    "status 401",
)
RETRYABLE_MARKERS = (
    "Service Unavailable",
    "TooManyAssignments",
    "Too many assignments",
    "Too Many Requests",
    "not have quota",
    "Backend rejected",
    "Gateway Timeout",
    "Read timed out",
    "503",
    "429",
)


def find_colab_bin(explicit: str | None = None) -> str:
    """Locate the colab CLI binary across Windows, macOS, and Linux."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env_bin = os.environ.get("COLAB_BIN")
    if env_bin:
        candidates.append(env_bin)
    found = shutil.which("colab")
    if found:
        candidates.append(found)
    home = Path.home()
    candidates.extend([
        str(home / ".local" / "bin" / "colab"),
        str(home / ".local" / "bin" / "colab.exe"),
    ])
    for pattern in (
        str(home / "AppData" / "Roaming" / "Python" / "Python*" / "Scripts" / "colab.exe"),
        str(home / "AppData" / "Local" / "Programs" / "Python" / "Python*" / "Scripts" / "colab.exe"),
    ):
        candidates.extend(sorted(glob.glob(pattern), reverse=True))
    for path in candidates:
        if path and Path(path).is_file():
            return path
    return "colab"


def default_base_dir() -> Path:
    return Path.home() / ".cache" / "specdecode-paper" / "slices"


def default_inputs_path() -> Path:
    return Path.home() / ".cache" / "specdecode-paper" / "inputs" / "paper_workloads.jsonl"


def build_arm_schedule(models: list[str], arm_order: str) -> list[tuple[str, str]]:
    """Return ordered (model, arm) pairs.

    ``ar_spec`` runs AR then Spec for every model; ``spec_ar`` reverses the arm
    order (required by Issue #15 across independent replicates); ``interleaved``
    preserves the legacy paper_colab_slice ordering (M1 ar/spec, M2 spec/ar).
    """
    schedule: list[tuple[str, str]] = []
    if arm_order == "ar_spec":
        for model in models:
            schedule.extend([(model, "ar"), (model, "spec")])
    elif arm_order == "spec_ar":
        for model in models:
            schedule.extend([(model, "spec"), (model, "ar")])
    elif arm_order == "interleaved":
        for idx, model in enumerate(models):
            arms = ("ar", "spec") if idx % 2 == 0 else ("spec", "ar")
            for arm in arms:
                schedule.append((model, arm))
    else:
        raise ValueError(f"unsupported arm_order: {arm_order}")
    return schedule


def build_remote_job(
    gpu: str,
    label: str,
    models: list[str],
    suites: list[str],
    arm_order: str = "ar_spec",
    has_inputs: bool = False,
) -> str:
    """Build an LF-only POSIX shell script to execute on the Colab Linux VM."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /content/paper",
        "export HF_HOME=/content/hf_cache",
        "export HF_HUB_ENABLE_HF_TRANSFER=1",
        "export PYTHONUNBUFFERED=1",
        "export TOKENIZERS_PARALLELISM=false",
        "python -c 'import vllm; assert vllm.__version__ == \"0.34.0\"' || "
        "python -m pip install --disable-pip-version-check vllm==0.34.0",
    ]
    for model, arm in build_arm_schedule(models, arm_order):
        cmd = [
            "python",
            "-u",
            "paper_measure.py",
            "--session",
            label,
            "--gpu",
            gpu,
            "--model",
            model,
            "--arm",
            arm,
            "--suites",
            *suites,
            "--output",
            "/content/requests.jsonl",
        ]
        if has_inputs:
            cmd.extend(["--inputs", "inputs.jsonl"])
        lines.append(" ".join(shlex.quote(tok) for tok in cmd))
    return "\n".join(lines) + "\n"


def classify_cli_error(output: str, returncode: int) -> tuple[str, str]:
    """Classify a colab CLI failure into ('auth_error' | 'allocation_failed', detail)."""
    for marker in AUTH_ERROR_MARKERS:
        if marker.lower() in output.lower():
            return "auth_error", marker
    for marker in RETRYABLE_MARKERS:
        if marker.lower() in output.lower():
            return "allocation_failed", marker
    tail = [line.strip() for line in output.splitlines() if line.strip()]
    detail = tail[-1][:200] if tail else f"rc={returncode}"
    return "allocation_failed", detail


def _fast_env() -> dict[str, str]:
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_RETRY_BACKOFF"] = "0"
    return env


def _run_colab(
    colab_bin: str,
    cfg: Path | None,
    args: list[str],
    *,
    input_text: str | None = None,
    timeout: int = 75,
) -> subprocess.CompletedProcess[str]:
    cmd = [colab_bin]
    if cfg is not None:
        cmd.extend(["--config", str(cfg)])
    cmd.extend(args)
    return subprocess.run(
        cmd,
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=_fast_env(),
    )


def check_auth_and_sessions(colab_bin: str) -> tuple[bool, list[str], str | None]:
    """Return (is_authenticated, active_hardware_lines, error_detail)."""
    try:
        proc = _run_colab(colab_bin, None, ["sessions"], timeout=30)
    except FileNotFoundError:
        return False, [], f"colab CLI not found: {colab_bin}"
    except subprocess.TimeoutExpired:
        return False, [], "colab sessions timed out (likely waiting for interactive OAuth login)"
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        kind, detail = classify_cli_error(combined, proc.returncode)
        return False, [], f"{kind}: {detail}"
    active = [line.strip() for line in (proc.stdout or "").splitlines() if "Hardware:" in line]
    return True, active, None


def query_balance(colab_bin: str) -> str | None:
    try:
        proc = _run_colab(colab_bin, None, ["usage"], timeout=35)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in (proc.stdout or "").splitlines():
        if line.lower().startswith("current balance"):
            return line.split(":", 1)[1].strip()
    return None


def log_attempt(record: dict, log_path: Path = ATTEMPT_LOG) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


def ensure_natural_inputs(inputs_path: Path, prepare_if_missing: bool) -> Path:
    if inputs_path.is_file():
        return inputs_path
    out_dir = inputs_path.parent
    if not prepare_if_missing:
        raise SystemExit(
            f"Missing natural workload inputs JSONL: {inputs_path}\n"
            f"Generate it first (0 CCU) with:\n"
            f"  python code/prepare_paper_workloads.py --out-dir {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(CODE / "prepare_paper_workloads.py"), "--out-dir", str(out_dir)]
    print(f"[grab] preparing natural inputs via: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    generated = out_dir / "paper_workloads.jsonl"
    target = inputs_path if inputs_path.is_file() else generated
    if res.returncode != 0 or not target.is_file():
        raise SystemExit(f"prepare_paper_workloads.py failed (rc={res.returncode})")
    return target


def make_bundle(bundle_path: Path, remote_script: str, inputs_path: Path | None) -> None:
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in BUNDLE_FILES:
            zf.write(CODE / name, name)
        if inputs_path is not None:
            zf.write(inputs_path, "inputs.jsonl")
        zf.writestr("job.sh", remote_script.encode("utf-8"))


def download_atomic(
    colab_bin: str,
    cfg: Path,
    session: str,
    remote_name: str,
    local_dir: Path,
    local_name: str,
) -> bool:
    target = local_dir / f"{local_name}.partial"
    try:
        res = _run_colab(
            colab_bin,
            cfg,
            ["download", "-s", session, f"/content/{remote_name}", str(target)],
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False
    if res.returncode == 0 and target.is_file():
        os.replace(target, local_dir / local_name)
        return True
    if target.exists():
        try:
            target.unlink()
        except OSError:
            pass
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-order", nargs="+", default=["L4", "T4"], choices=["L4", "T4", "A100"])
    p.add_argument("--models", nargs="+", default=["M1"], choices=["M1", "M2"])
    p.add_argument(
        "--suites",
        nargs="+",
        default=["nq_open", "spec_bench"],
        choices=["fixed", "context", "nq_open", "spec_bench", "temp"],
    )
    p.add_argument(
        "--arm-order",
        choices=["ar_spec", "spec_ar", "interleaved"],
        default="ar_spec",
        help="Arm execution order (rotate ar_spec / spec_ar across Issue #15 replicates).",
    )
    p.add_argument("--inputs", type=Path, default=None, help="Private workloads JSONL from prepare_paper_workloads.py")
    p.add_argument("--prepare-inputs", action="store_true", help="Auto-run prepare_paper_workloads.py if --inputs missing")
    p.add_argument("--prefix", default="nat15", help="Non-secret label prefix (alphanumeric/_/-)")
    p.add_argument("--minutes", type=int, default=45, help="Max runtime budget in minutes once GPU allocates (5..120)")
    p.add_argument("--max-wait-minutes", type=float, default=60.0, help="Max minutes to poll for a GPU before giving up")
    p.add_argument("--poll-interval", type=float, default=30.0, help="Seconds between full GPU-order poll rounds")
    p.add_argument("--checkpoint-seconds", type=float, default=20.0, help="Seconds between incremental downloads")
    p.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=120.0,
        help="Seconds between lightweight kernel heartbeats (prevents Colab idle-reaper; 0 to disable)",
    )
    p.add_argument("--high-mem", action="store_true", help="Request high host-RAM shape where supported")
    p.add_argument("--out-dir", type=Path, default=default_base_dir())
    p.add_argument("--colab-bin", default=None, help="Explicit path to colab executable")
    p.add_argument("--attach", type=Path, default=None, help="Re-attach to an existing live run directory (has status.json + session.json)")
    p.add_argument("--allow-existing-sessions", action="store_true", help="Proceed even if another Colab VM is active")
    p.add_argument("--confirm", action="store_true", help="Actually spend CCU (omit for 0-CCU dry-run)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (5 <= args.minutes <= 120):
        raise SystemExit("--minutes must be between 5 and 120")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", args.prefix):
        raise SystemExit("--prefix must match [A-Za-z0-9_-]{1,20}")

    colab_bin = find_colab_bin(args.colab_bin)
    if args.attach is not None:
        run_dir = args.attach
        cfg = run_dir / "session.json"
        status_path = run_dir / "status.json"
        if not cfg.is_file() or not status_path.is_file():
            raise SystemExit(f"--attach requires existing session.json and status.json in {run_dir}")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        label = str(status["label"])
        allocated_gpu = str(status["requested_gpu"])
        session = f"paper-{label}"
        args.models = list(status.get("models", args.models))
        args.suites = list(status.get("suites", args.suites))
        args.arm_order = str(status.get("arm_order", args.arm_order))
        print(f"[grab] Re-attaching to live session={session} ({allocated_gpu}) in {run_dir}", flush=True)
        needs_inputs = False
        inputs_path = None
        attached = True
    else:
        attached = False
        needs_inputs = bool(set(args.suites) & NATURAL_SUITES)
        inputs_path = args.inputs or (default_inputs_path() if needs_inputs else None)

        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        preview_label = f"{args.prefix}-{args.gpu_order[0].lower()}-{stamp}"
        preview_job = build_remote_job(
            gpu=args.gpu_order[0],
            label=preview_label,
            models=args.models,
            suites=args.suites,
            arm_order=args.arm_order,
            has_inputs=needs_inputs,
        )

        if not args.confirm:
            print("=== DRY RUN (0 CCU; pass --confirm to allocate & run) ===")
            print(f"colab_bin        : {colab_bin}")
            print(f"gpu_order        : {args.gpu_order}")
            print(f"models / suites  : {args.models} / {args.suites}")
            print(f"arm_order        : {args.arm_order} -> {build_arm_schedule(args.models, args.arm_order)}")
            print(f"inputs_path      : {inputs_path} (exists={bool(inputs_path and inputs_path.is_file())})")
            print(f"out_dir          : {args.out_dir}")
            print(f"poll / max_wait  : every {args.poll_interval}s up to {args.max_wait_minutes} min")
            print(f"run budget       : {args.minutes} min (checkpoint every {args.checkpoint_seconds}s)")
            print("--- preview remote job.sh ---")
            print(preview_job, end="")
            return 0

        if needs_inputs:
            assert inputs_path is not None
            inputs_path = ensure_natural_inputs(inputs_path, args.prepare_inputs)

        authed, active_sessions, auth_err = check_auth_and_sessions(colab_bin)
        if not authed:
            print(
                f"[grab] Colab CLI is not ready ({auth_err}).\n"
                f"Run `{colab_bin} usage` in your terminal to complete Google OAuth2 login, "
                f"then re-run this script with --confirm.",
                file=sys.stderr,
            )
            return 3
        if active_sessions and not args.allow_existing_sessions:
            print(
                "[grab] Refusing to allocate because active Colab session(s) already exist:\n  "
                + "\n  ".join(active_sessions)
                + "\nStop them (`colab stop --all`) or pass --allow-existing-sessions.",
                file=sys.stderr,
            )
            return 4

        if hasattr(os, "umask") and os.name != "nt":
            os.umask(0o077)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        poll_deadline = time.monotonic() + 60.0 * args.max_wait_minutes
        round_num = 0
        allocated_gpu = None
        label = ""
        session = ""
        run_dir = None
        cfg = None

        print(
            f"[grab] Polling {args.gpu_order} every {args.poll_interval:.0f}s "
            f"(max {args.max_wait_minutes:.0f} min) | balance={query_balance(colab_bin)}",
            flush=True,
        )

        while time.monotonic() <= poll_deadline and allocated_gpu is None:
            round_num += 1
            for gpu in args.gpu_order:
                ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
                cand_label = f"{args.prefix}-{gpu.lower()}-{ts}"
                cand_session = f"paper-{cand_label}"
                cand_dir = args.out_dir / cand_label
                cand_dir.mkdir(parents=True, exist_ok=False)
                cand_cfg = cand_dir / "session.json"
                shape = ["--high-mem", "true"] if args.high_mem else []
                t0 = time.monotonic()
                try:
                    res = _run_colab(
                        colab_bin,
                        cand_cfg,
                        ["new", "--gpu", gpu, "-s", cand_session, *shape],
                        timeout=90,
                    )
                    combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
                    rc = res.returncode
                except subprocess.TimeoutExpired:
                    combined = "Read timed out"
                    rc = 124
                elapsed = round(time.monotonic() - t0, 2)
                utc_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                if rc == 0:
                    allocated_gpu = gpu
                    label = cand_label
                    session = cand_session
                    run_dir = cand_dir
                    cfg = cand_cfg
                    print(f"[grab] ACQUIRED {gpu} in {elapsed}s (session={session})", flush=True)
                    break
                kind, detail = classify_cli_error(combined, rc)
                log_attempt({
                    "utc": utc_now,
                    "gpu": gpu,
                    "label": cand_label,
                    "state": kind,
                    "detail": detail,
                    "returncode": rc,
                    "elapsed_s": elapsed,
                    "slices": list(args.suites),
                    "models": list(args.models),
                    "arm_order": args.arm_order,
                })
                print(f"[grab] round={round_num} gpu={gpu} {kind}: {detail} ({elapsed}s)", flush=True)
                shutil.rmtree(cand_dir, ignore_errors=True)
                if kind == "auth_error":
                    print(
                        f"[grab] Authentication error detected ({detail}). Run `{colab_bin} usage` to re-login.",
                        file=sys.stderr,
                    )
                    return 3

            if allocated_gpu is None:
                remaining = poll_deadline - time.monotonic()
                if remaining <= 0:
                    break
                sleep_s = min(remaining, args.poll_interval + random.uniform(0.0, 3.0))
                time.sleep(sleep_s)

        if allocated_gpu is None or run_dir is None or cfg is None:
            print("[grab] Timed out without acquiring any GPU; 0 sessions created.", flush=True)
            return 2

        status = {
            "label": label,
            "requested_gpu": allocated_gpu,
            "models": list(args.models),
            "suites": list(args.suites),
            "arm_order": args.arm_order,
            "budget_minutes": args.minutes,
            "high_mem": args.high_mem,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "state": "allocated",
        }

    def save_status() -> None:
        (run_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    save_status()

    def _on_sigterm(*_: object) -> None:
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        if not attached:
            with tempfile.TemporaryDirectory(prefix="paper-bundle-") as tmp:
                bundle = Path(tmp) / "paper.zip"
                job_sh = build_remote_job(
                    gpu=allocated_gpu,
                    label=label,
                    models=args.models,
                    suites=args.suites,
                    arm_order=args.arm_order,
                    has_inputs=needs_inputs,
                )
                make_bundle(bundle, job_sh, inputs_path if needs_inputs else None)
                up = _run_colab(colab_bin, cfg, ["upload", "-s", session, str(bundle), "/content/paper.zip"], timeout=120)
                if up.returncode != 0:
                    raise RuntimeError(f"upload failed: {(up.stderr or up.stdout).strip()[:200]}")

            setup_py = (
                "import subprocess, zipfile, pathlib\n"
                "p = pathlib.Path('/content/paper')\n"
                "p.mkdir(exist_ok=False)\n"
                "with zipfile.ZipFile('/content/paper.zip') as f:\n"
                "    f.extractall(p)\n"
                "pathlib.Path('/content/requests.jsonl').touch()\n"
                "proc = subprocess.Popen(\n"
                "    ['bash', '-c', 'bash /content/paper/job.sh; echo $? > /content/paper.exit'],\n"
                "    stdout=open('/content/paper.log', 'w'),\n"
                "    stderr=subprocess.STDOUT,\n"
                "    start_new_session=True,\n"
                "    stdin=subprocess.DEVNULL,\n"
                ")\n"
                "print('launched', proc.pid, flush=True)\n"
            )
            launched = _run_colab(
                colab_bin,
                cfg,
                ["exec", "-s", session, "--timeout", "60"],
                input_text=setup_py,
                timeout=90,
            )
            if launched.returncode != 0:
                raise RuntimeError(f"remote launch failed: {(launched.stderr or launched.stdout).strip()[:200]}")

        status["state"] = "running"
        save_status()
        deadline = time.monotonic() + 60.0 * args.minutes
        last_heartbeat = time.monotonic()
        consecutive_failures = 0
        while time.monotonic() < deadline:
            if download_atomic(colab_bin, cfg, session, "paper.exit", run_dir, "exit.txt"):
                ok = (run_dir / "exit.txt").read_text(encoding="utf-8").strip() == "0"
                status["state"] = "complete" if ok else "engine_error"
                break
            got_req = download_atomic(colab_bin, cfg, session, "requests.jsonl", run_dir, "requests.jsonl")
            download_atomic(colab_bin, cfg, session, "paper.log", run_dir, "private-engine.log")
            if got_req:
                consecutive_failures = 0
                size = (run_dir / "requests.jsonl").stat().st_size
                n_lines = sum(1 for _ in (run_dir / "requests.jsonl").open(encoding="utf-8"))
                print(f"[{session}] checkpoint: {n_lines} JSONL lines ({size} bytes)", flush=True)
            else:
                consecutive_failures += 1
                print(
                    f"[{session}] checkpoint unavailable ({consecutive_failures}/4); VM may be busy or reclaimed",
                    flush=True,
                )
                if consecutive_failures >= 4:
                    status["state"] = "reclaimed"
                    status["detail"] = "4 consecutive checkpoint download failures"
                    break
            now_mono = time.monotonic()
            if args.heartbeat_seconds > 0 and (now_mono - last_heartbeat) >= args.heartbeat_seconds:
                try:
                    hb = _run_colab(
                        colab_bin,
                        cfg,
                        ["exec", "-s", session, "--timeout", "30"],
                        input_text="print('heartbeat', flush=True)\n",
                        timeout=45,
                    )
                    if hb.returncode == 0:
                        print(f"[{session}] kernel heartbeat ok", flush=True)
                    else:
                        print(f"[{session}] kernel heartbeat rc={hb.returncode}", flush=True)
                except subprocess.TimeoutExpired:
                    print(f"[{session}] kernel heartbeat timed out", flush=True)
                last_heartbeat = time.monotonic()
            time.sleep(min(args.checkpoint_seconds, max(0.0, deadline - time.monotonic())))
        else:
            status["state"] = "deadline"
    except KeyboardInterrupt:
        status["state"] = "interrupted"
    except Exception as exc:
        status["state"] = "runner_error"
        status["detail"] = str(exc)[:300]
    finally:
        try:
            got_final = download_atomic(colab_bin, cfg, session, "requests.jsonl", run_dir, "requests.jsonl")
            if not got_final and status.get("state") == "complete":
                status["state"] = "download_error"
            download_atomic(colab_bin, cfg, session, "paper.log", run_dir, "private-engine.log")
        finally:
            stopped = False
            for _ in range(2):
                try:
                    stop_res = _run_colab(colab_bin, cfg, ["stop", "-s", session], timeout=90)
                    if stop_res.returncode == 0:
                        stopped = True
                        break
                except subprocess.TimeoutExpired:
                    pass
            status["released"] = stopped
            status["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            status["balance_after"] = query_balance(colab_bin)
            save_status()
            log_attempt({
                "utc": status["started_utc"],
                "gpu": allocated_gpu,
                "label": label,
                "state": status["state"],
                "detail": status.get("detail"),
                "released": stopped,
                "out_dir": str(run_dir),
                "balance": status["balance_after"],
                "slices": list(args.suites),
                "models": list(args.models),
                "arm_order": args.arm_order,
                "minutes": args.minutes,
            })

    req_file = run_dir / "requests.jsonl"
    if status.get("state") == "complete" and req_file.is_file():
        summary_out = run_dir / f"{label}.summary.json"
        sum_cmd = [
            sys.executable,
            str(CODE / "paper_paired_summary.py"),
            str(req_file),
            "--out",
            str(summary_out),
        ]
        sum_res = subprocess.run(sum_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        status["summary_rc"] = sum_res.returncode
        if sum_res.returncode == 0:
            status["summary_path"] = str(summary_out)
        save_status()

    print(json.dumps(status, indent=2), flush=True)
    return 0 if status.get("state") == "complete" and status.get("released") else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Cross-platform Colab GPU grabber and bounded runner for Route B (#22).

Uses the exact battle-tested ``google-colab-cli`` protocol from
``code/grab_gpu_and_run.py``:
  * Per-run ``--config <out_dir>/session.json`` isolation
  * Fast-fail GPU polling (``COLAB_CLI_ASSIGN_RETRIES=0``)
  * Bundle zip upload (code + job.sh + optional frozen workloads)
  * Detached bash execution launched via ``colab exec -s <session>`` Python stdin
  * 20s atomic checkpoints of ``results.jsonl``, ``telemetry.jsonl``, ``run.log``
  * 120s Jupyter kernel keep-alive heartbeat (prevents Colab idle-reaper)
  * 4-consecutive-failure fail-fast reclaim detection
  * Mandatory ``finally: colab stop`` so zero billable VMs ever leak
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from typing import List, Optional, Sequence

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from grab_gpu_and_run import (
    _run_colab,
    check_auth_and_sessions,
    classify_cli_error,
    default_inputs_path,
    download_atomic,
    find_colab_bin,
    query_balance,
)

V2_BUNDLE_FILES = (
    "gpu_telemetry.py",
    "paper_measure_v2.py",
    "roofline_model.py",
    "stage2_matrix_experiment.py",
    "bench_vllm_matrix.py",
)


def build_v2_job_script(commands: Sequence[str], *, vllm_version: str = "0.34.0") -> str:
    """Build an LF-only POSIX shell script executed inside /content/v2."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /content/v2",
        "export HF_HOME=/content/hf_cache",
        "export HF_HUB_ENABLE_HF_TRANSFER=1",
        "export HF_HUB_DISABLE_PROGRESS_BARS=1",
        "export PYTHONUNBUFFERED=1",
        "export TOKENIZERS_PARALLELISM=false",
        f'python3 -c \'import vllm; assert vllm.__version__ == "{vllm_version}"\' || '
        f"python3 -m pip install -q --disable-pip-version-check vllm=={vllm_version}",
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv",
    ]
    lines.extend(commands)
    return "\n".join(lines) + "\n"


def make_v2_bundle(dest: Path, job_sh: str, inputs_path: Optional[Path]) -> Path:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in V2_BUNDLE_FILES:
            zf.write(CODE_DIR / name, arcname=name)
        zf.writestr("job.sh", job_sh.encode("utf-8"))
        if inputs_path is not None:
            zf.write(inputs_path, arcname="inputs.jsonl")
    return dest


def run_remote_v2(
    *,
    gpu_order: Sequence[str],
    session_tag: str,
    commands: Sequence[str],
    out_dir: Path,
    need_inputs: bool = True,
    max_minutes: float = 55.0,
    max_wait_minutes: float = 30.0,
    poll_interval: float = 25.0,
    checkpoint_seconds: float = 20.0,
    heartbeat_seconds: float = 120.0,
    colab_bin: Optional[str] = None,
    confirm: bool = False,
) -> int:
    cbin = find_colab_bin(colab_bin)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    session = f"v2-{session_tag}-{ts}"

    inputs_path = default_inputs_path() if need_inputs else None
    if need_inputs and (inputs_path is None or not inputs_path.is_file()):
        raise FileNotFoundError(f"missing frozen workloads: {inputs_path}")

    if not confirm:
        print(json.dumps({
            "dry_run": True,
            "colab_bin": cbin,
            "gpu_order": list(gpu_order),
            "session": session,
            "need_inputs": need_inputs,
            "max_minutes": max_minutes,
            "out_dir": str(out_dir),
            "commands": list(commands),
        }, indent=2))
        return 0

    authed, active, auth_err = check_auth_and_sessions(cbin)
    if not authed:
        raise RuntimeError(f"Colab CLI auth failed: {auth_err}")
    if active:
        raise RuntimeError(f"Refusing to start while active Colab sessions exist: {active}")

    bal_before = query_balance(cbin)
    print(f"[grab-v2] balance_before={bal_before} gpu_order={list(gpu_order)} session={session}", flush=True)

    cfg = out_dir / "session.json"
    allocated_gpu: Optional[str] = None
    poll_deadline = time.monotonic() + max_wait_minutes * 60.0
    round_num = 0

    while allocated_gpu is None and time.monotonic() < poll_deadline:
        round_num += 1
        for gpu in gpu_order:
            if cfg.exists():
                cfg.unlink(missing_ok=True)
            t0 = time.monotonic()
            try:
                res = _run_colab(cbin, cfg, ["new", "-s", session, "--gpu", gpu], timeout=120)
                combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
                rc = res.returncode
            except subprocess.TimeoutExpired:
                combined = "Read timed out (colab new exceeded 120s)"
                rc = 124
            elapsed = round(time.monotonic() - t0, 1)
            if rc == 0:
                allocated_gpu = gpu
                print(f"[grab-v2] ALLOCATED {gpu} as {session} in {elapsed}s", flush=True)
                break
            kind, detail = classify_cli_error(combined, rc)
            print(f"[grab-v2] round={round_num} gpu={gpu} {kind}: {detail} ({elapsed}s)", flush=True)
            if kind == "auth_error":
                raise RuntimeError(f"Colab auth error: {detail}")
        if allocated_gpu is None:
            rem = poll_deadline - time.monotonic()
            if rem <= 0:
                break
            time.sleep(min(rem, poll_interval + random.uniform(0.0, 3.0)))

    if allocated_gpu is None:
        print("[grab-v2] Timed out without allocating any GPU.", flush=True)
        return 2

    status = {
        "session": session,
        "gpu": allocated_gpu,
        "commands": list(commands),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "balance_before": bal_before,
        "state": "allocated",
    }

    def save_status() -> None:
        (out_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    save_status()

    def _on_sigterm(*_: object) -> None:
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        with tempfile.TemporaryDirectory(prefix="v2-bundle-") as tmp:
            bundle = Path(tmp) / "v2.zip"
            job_sh = build_v2_job_script(commands)
            make_v2_bundle(bundle, job_sh, inputs_path)
            up_ok = False
            last_up = ""
            for k in range(1, 4):
                try:
                    up = _run_colab(cbin, cfg, ["upload", "-s", session, str(bundle), "/content/v2.zip"], timeout=150)
                    if up.returncode == 0:
                        up_ok = True
                        break
                    last_up = (up.stderr or up.stdout or "").strip()[:200]
                except subprocess.TimeoutExpired:
                    last_up = "upload timed out after 150s"
                print(f"[grab-v2] upload retry {k}/3: {last_up}", flush=True)
                time.sleep(4)
            if not up_ok:
                raise RuntimeError(f"upload failed: {last_up}")

        setup_py = (
            "import subprocess, zipfile, pathlib\n"
            "p = pathlib.Path('/content/v2')\n"
            "p.mkdir(parents=True, exist_ok=True)\n"
            "with zipfile.ZipFile('/content/v2.zip') as f:\n"
            "    f.extractall(p)\n"
            "pathlib.Path('/content/v2_results.jsonl').touch()\n"
            "pathlib.Path('/content/v2_telemetry.jsonl').touch()\n"
            "proc = subprocess.Popen(\n"
            "    ['bash', '-c', 'bash /content/v2/job.sh; echo $? > /content/v2.exit'],\n"
            "    stdout=open('/content/v2.log', 'w'),\n"
            "    stderr=subprocess.STDOUT,\n"
            "    start_new_session=True,\n"
            "    stdin=subprocess.DEVNULL,\n"
            ")\n"
            "print('launched', proc.pid, flush=True)\n"
        )
        launched = None
        last_launch_err = ""
        for k in range(1, 4):
            try:
                launched = _run_colab(cbin, cfg, ["exec", "-s", session, "--timeout", "90"], input_text=setup_py, timeout=120)
                if launched.returncode == 0:
                    break
                last_launch_err = (launched.stderr or launched.stdout or "").strip()[:200]
            except subprocess.TimeoutExpired:
                last_launch_err = "launch exec timed out after 120s"
            print(f"[grab-v2] launch retry {k}/3: {last_launch_err}", flush=True)
            time.sleep(5)
        if launched is None or launched.returncode != 0:
            raise RuntimeError(f"remote launch failed: {last_launch_err}")
        print(f"[grab-v2] remote launched: {(launched.stdout or '').strip()}", flush=True)

        status["state"] = "running"
        save_status()
        start_mono = time.monotonic()
        deadline = start_mono + 60.0 * max_minutes
        last_hb = start_mono
        consecutive_failures = 0

        while time.monotonic() < deadline:
            if download_atomic(cbin, cfg, session, "v2.exit", out_dir, "exit.txt"):
                code_txt = (out_dir / "exit.txt").read_text(encoding="utf-8").strip()
                status["exit_code"] = code_txt
                status["state"] = "complete" if code_txt == "0" else "engine_error"
                break
            got_res = download_atomic(cbin, cfg, session, "v2_results.jsonl", out_dir, "results.jsonl")
            download_atomic(cbin, cfg, session, "v2_telemetry.jsonl", out_dir, "telemetry.jsonl")
            download_atomic(cbin, cfg, session, "v2.log", out_dir, "run.log")
            if got_res:
                consecutive_failures = 0
                n_lines = sum(1 for _ in (out_dir / "results.jsonl").open(encoding="utf-8"))
                t_lines = (
                    sum(1 for _ in (out_dir / "telemetry.jsonl").open(encoding="utf-8"))
                    if (out_dir / "telemetry.jsonl").is_file() else 0
                )
                elapsed_m = (time.monotonic() - start_mono) / 60.0
                tail = ""
                if (out_dir / "run.log").is_file():
                    log_lines = [l.strip() for l in (out_dir / "run.log").read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
                    if log_lines:
                        tail = log_lines[-1][:110]
                print(f"[{session}] {elapsed_m:4.1f}m | res={n_lines} tel={t_lines} | {tail}", flush=True)
            else:
                consecutive_failures += 1
                print(f"[{session}] checkpoint unavailable ({consecutive_failures}/4)", flush=True)
                if consecutive_failures >= 4:
                    status["state"] = "reclaimed"
                    break

            now_m = time.monotonic()
            if heartbeat_seconds > 0 and (now_m - last_hb) >= heartbeat_seconds:
                try:
                    hb = _run_colab(
                        cbin, cfg, ["exec", "-s", session, "--timeout", "30"],
                        input_text="print('heartbeat', flush=True)\n", timeout=45,
                    )
                    print(f"[{session}] heartbeat rc={hb.returncode}", flush=True)
                except subprocess.TimeoutExpired:
                    print(f"[{session}] heartbeat timeout", flush=True)
                last_hb = time.monotonic()

            time.sleep(min(checkpoint_seconds, max(0.0, deadline - time.monotonic())))
        else:
            status["state"] = "deadline"
    except KeyboardInterrupt:
        status["state"] = "interrupted"
    except Exception as exc:
        status["state"] = "runner_error"
        status["detail"] = str(exc)[:300]
    finally:
        try:
            download_atomic(cbin, cfg, session, "v2_results.jsonl", out_dir, "results.jsonl")
            download_atomic(cbin, cfg, session, "v2_telemetry.jsonl", out_dir, "telemetry.jsonl")
            download_atomic(cbin, cfg, session, "v2.log", out_dir, "run.log")
            download_atomic(cbin, cfg, session, "v2.exit", out_dir, "exit.txt")
        finally:
            stopped = False
            for _ in range(2):
                try:
                    sr = _run_colab(cbin, cfg, ["stop", "-s", session], timeout=90)
                    if sr.returncode == 0:
                        stopped = True
                        break
                except subprocess.TimeoutExpired:
                    pass
            status["released"] = stopped
            status["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            status["balance_after"] = query_balance(cbin)
            save_status()
            print(f"[grab-v2] finished state={status['state']} released={stopped} balance_after={status['balance_after']}", flush=True)

    return 0 if status["state"] == "complete" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-order", nargs="+", required=True, choices=["T4", "L4", "A100", "H100"])
    p.add_argument("--session-tag", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cmd", action="append", required=True, help="Remote bash command (repeatable)")
    p.add_argument("--no-inputs", action="store_true")
    p.add_argument("--max-minutes", type=float, default=55.0)
    p.add_argument("--max-wait-minutes", type=float, default=30.0)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args(argv)
    return run_remote_v2(
        gpu_order=args.gpu_order,
        session_tag=args.session_tag,
        commands=args.cmd,
        out_dir=args.out_dir,
        need_inputs=not args.no_inputs,
        max_minutes=args.max_minutes,
        max_wait_minutes=args.max_wait_minutes,
        confirm=args.confirm,
    )


if __name__ == "__main__":
    raise SystemExit(main())

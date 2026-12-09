"""Colab L4 grabber & checkpointed runner for Issue #20 same-config CUDA Graph ablation.

Reuses the proven fast-poll, kernel keep-alive heartbeat, atomic download, and
mandatory ``finally: colab stop`` machinery from ``code/grab_gpu_and_run.py`` to
execute ``code/stage1_cg_ablation.py`` on an NVIDIA L4 with identical
``max_num_seqs=16, max_model_len=2048`` across ``cudagraph_mode=NONE`` and
``cudagraph_mode=DEFAULT``.

Example (0-CCU dry-run):
    python code/grab_cg_ablation.py

Example (live L4 execution):
    python code/grab_cg_ablation.py --max-wait-minutes 20 --confirm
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

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

import grab_gpu_and_run as grab  # noqa: E402

PROMPTS_FILE = ROOT / "results" / "v2_paper" / "stage1_prompts.jsonl"
DEFAULT_OUT_JSON = ROOT / "results" / "v2_paper" / "stage1_l4_cg_ablation.json"
ABLATION_BUNDLE_FILES = (
    "stage1_cg_ablation.py",
    "stage1_l4_experiment.py",
    "stage2_matrix_experiment.py",
    "bench_vllm_matrix.py",
)


def build_ablation_job(dtype: str = "bfloat16") -> str:
    return "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /content/ablation",
        "export HF_HOME=/content/hf_cache",
        "export PYTHONUNBUFFERED=1",
        "export TOKENIZERS_PARALLELISM=false",
        "python -c 'import vllm; assert vllm.__version__ == \"0.34.0\"' || "
        "python -m pip install --disable-pip-version-check vllm==0.34.0",
        f"python -u stage1_cg_ablation.py --prompts /content/ablation/stage1_prompts.jsonl "
        f"--out /content/stage1_cg_ablation.json --dtype {dtype}",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="L4", choices=["L4", "T4", "A100"])
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--minutes", type=int, default=25)
    p.add_argument("--max-wait-minutes", type=float, default=20.0)
    p.add_argument("--poll-interval", type=float, default=25.0)
    p.add_argument("--checkpoint-seconds", type=float, default=20.0)
    p.add_argument("--heartbeat-seconds", type=float, default=120.0)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args(argv)

    colab_bin = grab.find_colab_bin()
    job_sh = build_ablation_job(args.dtype)
    if not args.confirm:
        print("=== DRY RUN (0 CCU; pass --confirm to allocate & run) ===")
        print(f"colab_bin : {colab_bin}")
        print(f"gpu/dtype : {args.gpu} / {args.dtype}")
        print(f"prompts   : {PROMPTS_FILE} (exists={PROMPTS_FILE.is_file()})")
        print(f"out_json  : {args.out_json}")
        print("--- remote job.sh ---")
        print(job_sh, end="")
        return 0

    if not PROMPTS_FILE.is_file():
        raise SystemExit(f"Missing prompts file: {PROMPTS_FILE}")

    authed, active, err = grab.check_auth_and_sessions(colab_bin)
    if not authed:
        print(f"[ablation] Colab CLI not ready: {err}", file=sys.stderr)
        return 3
    if active:
        print("[ablation] Active session exists; refusing to allocate:\n  " + "\n  ".join(active), file=sys.stderr)
        return 4

    base_dir = grab.default_base_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    poll_deadline = time.monotonic() + 60.0 * args.max_wait_minutes
    round_num = 0
    session = ""
    label = ""
    run_dir: Path | None = None
    cfg: Path | None = None

    print(
        f"[ablation] Polling {args.gpu} every {args.poll_interval:.0f}s "
        f"(max {args.max_wait_minutes:.0f} min) | balance={grab.query_balance(colab_bin)}",
        flush=True,
    )
    while time.monotonic() <= poll_deadline and run_dir is None:
        round_num += 1
        ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        cand_label = f"cg20-{args.gpu.lower()}-{ts}"
        cand_session = f"paper-{cand_label}"
        cand_dir = base_dir / cand_label
        cand_dir.mkdir(parents=True, exist_ok=False)
        cand_cfg = cand_dir / "session.json"
        t0 = time.monotonic()
        try:
            res = grab._run_colab(colab_bin, cand_cfg, ["new", "--gpu", args.gpu, "-s", cand_session], timeout=90)
            combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            rc = res.returncode
        except subprocess.TimeoutExpired:
            combined = "Read timed out"
            rc = 124
        elapsed = round(time.monotonic() - t0, 2)
        if rc == 0:
            label, session, run_dir, cfg = cand_label, cand_session, cand_dir, cand_cfg
            print(f"[ablation] ACQUIRED {args.gpu} in {elapsed}s (session={session})", flush=True)
            break
        kind, detail = grab.classify_cli_error(combined, rc)
        grab.log_attempt({
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu": args.gpu,
            "label": cand_label,
            "state": kind,
            "detail": detail,
            "returncode": rc,
            "elapsed_s": elapsed,
            "slices": ["cg_ablation_issue20"],
        })
        print(f"[ablation] round={round_num} gpu={args.gpu} {kind}: {detail} ({elapsed}s)", flush=True)
        shutil.rmtree(cand_dir, ignore_errors=True)
        if kind == "auth_error":
            return 3
        rem = poll_deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(rem, args.poll_interval + random.uniform(0.0, 3.0)))

    if run_dir is None or cfg is None:
        print("[ablation] Timed out without acquiring GPU.", flush=True)
        return 2

    status = {
        "label": label,
        "requested_gpu": args.gpu,
        "dtype": args.dtype,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "state": "allocated",
    }

    def save_status() -> None:
        (run_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    save_status()
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    try:
        with tempfile.TemporaryDirectory(prefix="ablation-bundle-") as tmp:
            bundle = Path(tmp) / "ablation.zip"
            with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
                for fname in ABLATION_BUNDLE_FILES:
                    zf.write(CODE / fname, fname)
                zf.write(PROMPTS_FILE, "stage1_prompts.jsonl")
                zf.writestr("job.sh", job_sh.encode("utf-8"))
            up = grab._run_colab(colab_bin, cfg, ["upload", "-s", session, str(bundle), "/content/ablation.zip"], timeout=120)
            if up.returncode != 0:
                time.sleep(3)
                up = grab._run_colab(colab_bin, cfg, ["upload", "-s", session, str(bundle), "/content/ablation.zip"], timeout=120)
            if up.returncode != 0:
                raise RuntimeError(f"upload failed: {(up.stderr or up.stdout).strip()[:200]}")

        setup_py = (
            "import subprocess, zipfile, pathlib\n"
            "p = pathlib.Path('/content/ablation')\n"
            "p.mkdir(exist_ok=True)\n"
            "with zipfile.ZipFile('/content/ablation.zip') as f:\n"
            "    f.extractall(p)\n"
            "proc = subprocess.Popen(\n"
            "    ['bash', '-c', 'bash /content/ablation/job.sh; echo $? > /content/ablation.exit'],\n"
            "    stdout=open('/content/ablation.log', 'w'),\n"
            "    stderr=subprocess.STDOUT,\n"
            "    start_new_session=True,\n"
            "    stdin=subprocess.DEVNULL,\n"
            ")\n"
            "print('launched', proc.pid, flush=True)\n"
        )
        launched = grab._run_colab(colab_bin, cfg, ["exec", "-s", session, "--timeout", "60"], input_text=setup_py, timeout=90)
        if launched.returncode != 0:
            time.sleep(4)
            launched = grab._run_colab(colab_bin, cfg, ["exec", "-s", session, "--timeout", "60"], input_text=setup_py, timeout=90)
        if launched.returncode != 0:
            raise RuntimeError(f"remote launch failed: {(launched.stderr or launched.stdout).strip()[:200]}")

        status["state"] = "running"
        save_status()
        deadline = time.monotonic() + 60.0 * args.minutes
        last_hb = time.monotonic()
        fails = 0
        while time.monotonic() < deadline:
            if grab.download_atomic(colab_bin, cfg, session, "ablation.exit", run_dir, "exit.txt"):
                ok = (run_dir / "exit.txt").read_text(encoding="utf-8").strip() == "0"
                status["state"] = "complete" if ok else "engine_error"
                break
            got_log = grab.download_atomic(colab_bin, cfg, session, "ablation.log", run_dir, "private-ablation.log")
            grab.download_atomic(colab_bin, cfg, session, "stage1_cg_ablation.json", run_dir, "stage1_cg_ablation.json")
            if got_log:
                fails = 0
                sz = (run_dir / "private-ablation.log").stat().st_size
                jsz = (run_dir / "stage1_cg_ablation.json").stat().st_size if (run_dir / "stage1_cg_ablation.json").is_file() else 0
                print(f"[{session}] checkpoint: log={sz}B json={jsz}B", flush=True)
            else:
                fails += 1
                print(f"[{session}] checkpoint unavailable ({fails}/4)", flush=True)
                if fails >= 4:
                    status["state"] = "reclaimed"
                    break
            if args.heartbeat_seconds > 0 and (time.monotonic() - last_hb) >= args.heartbeat_seconds:
                try:
                    hb = grab._run_colab(colab_bin, cfg, ["exec", "-s", session, "--timeout", "30"], input_text="print('hb')\n", timeout=45)
                    print(f"[{session}] kernel heartbeat rc={hb.returncode}", flush=True)
                except subprocess.TimeoutExpired:
                    print(f"[{session}] kernel heartbeat timed out", flush=True)
                last_hb = time.monotonic()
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
            grab.download_atomic(colab_bin, cfg, session, "stage1_cg_ablation.json", run_dir, "stage1_cg_ablation.json")
            grab.download_atomic(colab_bin, cfg, session, "ablation.log", run_dir, "private-ablation.log")
        finally:
            stopped = False
            for _ in range(2):
                try:
                    if grab._run_colab(colab_bin, cfg, ["stop", "-s", session], timeout=90).returncode == 0:
                        stopped = True
                        break
                except subprocess.TimeoutExpired:
                    pass
            status["released"] = stopped
            status["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            status["balance_after"] = grab.query_balance(colab_bin)
            save_status()

    local_json = run_dir / "stage1_cg_ablation.json"
    if status.get("state") == "complete" and local_json.is_file():
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_bytes(local_json.read_bytes().replace(b"\r\n", b"\n"))
        status["copied_to"] = str(args.out_json)
        save_status()

    print(json.dumps(status, indent=2), flush=True)
    return 0 if status.get("state") == "complete" and status.get("released") else 1


if __name__ == "__main__":
    raise SystemExit(main())

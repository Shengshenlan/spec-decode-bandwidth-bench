"""Fast 1-shot L4/A100 GPU probe-and-hold helper for scheduled 1-minute polling.

Sets COLAB_CLI_ASSIGN_RETRIES=0 so each 503 fails in ~2s instead of ~2min.
If a GPU is allocated, keeps the live session open, writes /tmp/sdbb-grab-active.json,
and prints a single machine-readable JSON line with status="ACQUIRED" so a subagent can
immediately attach to the exact --config and --session without risking losing the GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

COLAB_BIN = os.environ.get("COLAB_BIN") or shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")
LOCK_PATH = Path("/tmp/sdbb-grab-active.json")


def _run(cmd: list[str], env: dict[str, str], timeout: int = 90) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def _check_existing_sessions(env: dict[str, str]) -> list[str]:
    proc = _run([COLAB_BIN, "sessions"], env=env, timeout=30)
    lines = [l.strip() for l in (proc.stdout or "").splitlines() if l.strip()]
    return [l for l in lines if "Hardware:" in l]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--order", nargs="+", default=["L4", "A100"])
    p.add_argument("--lock", default=str(LOCK_PATH))
    args = p.parse_args()

    lock_file = Path(args.lock)
    if lock_file.exists():
        try:
            info = json.loads(lock_file.read_text())
        except Exception:
            info = {"raw": lock_file.read_text()}
        print(json.dumps({"status": "ALREADY_LOCKED", "lock": info}))
        return 0

    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_RETRY_BACKOFF"] = "0"

    active = _check_existing_sessions(env)
    for line in active:
        if any(f"Hardware: {g}" in line for g in args.order):
            print(json.dumps({"status": "ALREADY_ACTIVE_TARGET_GPU", "sessions": active}))
            return 0

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempts = []
    for gpu in args.order:
        cfg = f"/tmp/sdbb-grab-{gpu.lower()}-{ts}.json"
        sess = f"sdbb-grab-{gpu.lower()}-{ts}"
        t0 = time.monotonic()
        try:
            proc = _run([COLAB_BIN, "--config", cfg, "new", "--gpu", gpu, "-s", sess], env=env, timeout=75)
            elapsed = round(time.monotonic() - t0, 2)
            out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if proc.returncode == 0:
                payload = {
                    "status": "ACQUIRED",
                    "gpu": gpu,
                    "session": sess,
                    "config": cfg,
                    "utc": ts,
                    "elapsed_s": elapsed,
                    "existing_sessions_before": active,
                }
                lock_file.write_text(json.dumps(payload, indent=2))
                print(json.dumps(payload))
                return 0
            reason = "unknown"
            for marker in ("Service Unavailable", "TooManyAssignments", "not have quota", "Backend rejected"):
                if marker in out:
                    reason = marker
                    break
            if reason == "unknown":
                tail = [l.strip() for l in out.splitlines() if l.strip()]
                reason = tail[-1][:140] if tail else f"rc={proc.returncode}"
            attempts.append({"gpu": gpu, "reason": reason, "elapsed_s": elapsed})
        except subprocess.TimeoutExpired:
            attempts.append({"gpu": gpu, "reason": "timeout", "elapsed_s": 75.0})

    print(json.dumps({
        "status": "UNAVAILABLE",
        "utc": ts,
        "active_sessions": active,
        "attempts": attempts,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Try the planned GPUs in order and run one bounded slice on the first that allocates.

The cloud slices of the frozen protocol have never allocated (HTTP 503 or a CLI
allocation failure), so a person has to keep asking. This wrapper asks, records
every attempt, and stops at the first GPU that gives a session. It never runs
more than one slice per call, and `paper_colab_slice.py` always stops the
session in a `finally` block.

Attempt log (committed, one JSON object per line):
    results/v2_paper/prospective/colab_attempts.jsonl

Exit codes: 0 a slice ran and completed; 1 allocated but the slice failed;
2 nothing allocated; 64 bad usage. In every case the session is released.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
LOG = ROOT / 'results' / 'v2_paper' / 'prospective' / 'colab_attempts.jsonl'
SLICES = Path('/tmp/sd-paper-slices')


def balance():
    """Current compute-unit balance, for the record. Never fatal."""
    try:
        out = subprocess.run(['colab', 'usage'], capture_output=True, text=True, timeout=40).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if line.lower().startswith('current balance'):
            return line.split(':', 1)[1].strip()
    return None


def remote_state(out_dir: Path):
    status = out_dir / 'status.json'
    if not status.is_file():
        return 'no_status', None
    try:
        data = json.loads(status.read_text())
    except json.JSONDecodeError:
        return 'unreadable_status', None
    return data.get('state', 'unknown'), data.get('detail')


def attempt(gpu, label, args):
    out = args.out_dir / label
    if out.exists():
        raise SystemExit(f'refusing to reuse {out}')
    command = [sys.executable, str(CODE / 'paper_colab_slice.py'), '--confirm', '--gpu', gpu,
               '--label', label, '--out-dir', str(out), '--minutes', str(args.minutes),
               '--suites', *args.suites, '--models', *args.models]
    if args.inputs:
        command += ['--inputs', str(args.inputs)]
    if args.high_mem:
        command.append('--high-mem')
    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    done = subprocess.run(command, capture_output=True, text=True)
    state, detail = remote_state(out)
    record = dict(utc=started, gpu=gpu, label=label, state=state, detail=detail,
                  returncode=done.returncode, out_dir=str(out), balance=balance(),
                  slices=list(args.suites), models=list(args.models), minutes=args.minutes,
                  tail=(done.stdout.strip().splitlines() or [''])[-1][:300])
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a') as handle:
        handle.write(json.dumps(record) + '\n')
        handle.flush()
    print(json.dumps(record), flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--order', nargs='+', default=['L4', 'A100', 'T4'], choices=['L4', 'A100', 'T4'])
    p.add_argument('--suites', nargs='+', default=['fixed', 'context'],
                   choices=['fixed', 'context', 'nq_open', 'spec_bench', 'temp'])
    p.add_argument('--models', nargs='+', default=['M1'], choices=['M1', 'M2'])
    p.add_argument('--inputs', type=Path)
    p.add_argument('--minutes', type=int, default=12)
    p.add_argument('--prefix', default='retry')
    p.add_argument('--high-mem', action='store_true')
    p.add_argument('--out-dir', type=Path, default=SLICES)
    p.add_argument('--dry-run', action='store_true', help='print the planned attempts only')
    args = p.parse_args()
    if args.out_dir == SLICES:
        SLICES.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    plan = [(gpu, f'{args.prefix}-{gpu.lower()}-{stamp}') for gpu in args.order]
    if args.dry_run:
        for gpu, label in plan:
            print(gpu, label, args.out_dir / label)
        return 0
    for gpu, label in plan:
        record = attempt(gpu, label, args)
        if record['state'] != 'allocation_failed':
            print(f"stopped at {gpu}: {record['state']}", flush=True)
            return 0 if record['state'] == 'complete' else 1
    print('every GPU refused allocation; no session was created', flush=True)
    return 2


if __name__ == '__main__':
    sys.exit(main())

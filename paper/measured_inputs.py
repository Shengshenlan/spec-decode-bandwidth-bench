"""Recreate the private byte stream used by the prospective measurements.

The general workload preparer strips outer whitespace and normalizes numeric
IDs. The measured v1 protocol preserved original first-turn whitespace/file
order, used zero-padded IDs, and capped Spec-Bench continuations at 64.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from prepare_paper_workloads import SPEC_BENCH_SHA256, spec_bench_task

EXPECTED='57adf099fe0a3126b0a93d1d71c8f915b1ab46b8b04dbf119c8d25a60d102d14'


def build(prepared,official):
    rows=[r for r in map(json.loads,prepared.read_text().splitlines()) if r['suite']=='nq_open']
    raw=official.read_bytes()
    if len(rows)!=100 or hashlib.sha256(raw).hexdigest()!=SPEC_BENCH_SHA256: raise ValueError('wrong source')
    for r in map(json.loads,raw.splitlines()):
        rows.append(dict(sample_id=f"spec-bench-{r['question_id']:04d}",suite='spec_bench',task=spec_bench_task(r['category']),prompt=r['turns'][0],stop=[],max_tokens=64))
    data=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows).encode()
    if hashlib.sha256(data).hexdigest()!=EXPECTED: raise ValueError('measured input hash mismatch')
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prepared',type=Path);p.add_argument('official',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();data=build(a.prepared,a.official);a.out.write_bytes(data);a.out.chmod(0o600);print(EXPECTED,a.out)

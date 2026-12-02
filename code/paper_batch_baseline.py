"""Matched-input alternative to the legacy eight-record lookup (L4 batch axis).

An empirical baseline, chosen post hoc: fit T_mode(B)=a+bB by ordinary least
squares to the exact same B={1,4,16} calibration runs in each mix/mode, using
only mean end-to-end wall time at fixed 128 output tokens. Compare T_AR/T_spec
on B={2,8,32,64}. No hardware profile, acceptance or realized-length features.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import calibrate_stage1 as cs


def affine(points):
    x,y=zip(*points); x0,y0=mean(x),mean(y)
    slope=sum((a-x0)*(b-y0) for a,b in points)/sum((a-x0)**2 for a in x)
    return y0-slope*x0,slope


def fit(records):
    data=defaultdict(dict)
    for r in records:
        b=int(r['batch_size'])
        if b not in cs.CAL_BATCHES: continue
        key=(r['batch_kind'],int(r['gamma']))
        if b in data[key] or r['fixed_max_tokens']!=128: raise ValueError('duplicate or non-comparable calibration row')
        data[key][b]=mean(x['wall_seconds'] for x in r['reps'])
    if set(data)!={(kind,g) for kind in cs.BATCH_KINDS for g in (0,3)} or any(set(bs)!=set(cs.CAL_BATCHES) for bs in data.values()):
        raise ValueError('missing calibration condition')
    return {k:affine(sorted(v.items())) for k,v in data.items()}


def report():
    raw=json.loads(cs.RESULTS_PATH.read_text()); fits=fit(raw['vllm']['batch_knee_m1'])
    ref=json.loads(cs.OUTPUT_PATH.read_text())['holdout']['pooled']['rows']; rows=[]
    for r in ref:
        if not r.get('batch_kind'): continue
        b,kind=r['batch'],r['batch_kind']; ar=fits[kind,0]; sp=fits[kind,3]
        rows.append(dict(batch=b,mix=kind,observed=r['measured_speedup_e2e'],analytic=r['predicted_speedup_e2e'],
                         empirical=(ar[0]+b*ar[1])/(sp[0]+b*sp[1])))
    if {(r['mix'],r['batch']) for r in rows}!={(k,b) for k in cs.BATCH_KINDS for b in cs.HELD_OUT_BATCHES} or len(rows)!=8:
        raise ValueError('missing or duplicate held-out condition')
    return dict(train_batches=list(cs.CAL_BATCHES),test_batches=list(cs.HELD_OUT_BATCHES),raw_sha256=cs._sha256(cs.RESULTS_PATH),
                models={f'{k}-g{g}':dict(intercept_s=a,slope_s_per_seq=b) for (k,g),(a,b) in fits.items()},
                rows=rows, metrics={method:dict(mape=mean(abs(r[method]/r['observed']-1) for r in rows),
                    direction_errors=sum((r[method]>1)!=(r['observed']>1) for r in rows)) for method in ('empirical','analytic')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); result=report(); a.out.write_text(json.dumps(result,indent=2)+'\n'); print(result['metrics'])

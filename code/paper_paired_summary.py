"""Summarize a *complete* prospective measurement file, never merge hosts or runs.
Usage: python3 code/paper_paired_summary.py raw.jsonl --out summary.json
Intervals are matched prompt-cluster bootstraps. Fixed-length passes on the
same prompt share a draw. For the overall Spec-Bench estimate resample within
its six categories, not across an altered task mix. Times include prefill.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
from paper_measure import LENGTHS, CONTEXTS, GAMMAS, SEED
from stage1_l4_experiment import percentile


def pair(rows):
    by_key=defaultdict(dict)
    for row in rows:
        k=tuple(row[name] for name in ('session','model','suite','item','rep','cap','prompt_tokens'))
        g=row['gamma']
        if g not in (0,GAMMAS[row['model']]) or g in by_key[k]: raise ValueError(f'duplicate or unexpected arm: {k} {g}')
        if not (math.isfinite(row['seconds']) and row['seconds']>0 and 0<row['raw_tokens']<=row['cap']): raise ValueError('invalid response')
        if row['fixed'] and row['raw_tokens']!=row['cap']: raise ValueError('short forced response')
        by_key[k][g]=row
    pairs=[]
    for k,arms in by_key.items():
        if len(arms)!=2: raise ValueError(f'unpaired request: {k}')
        a,s=arms[0],arms[GAMMAS[k[1]]]
        for name in ('task','fixed','seed','temperature','source_len','prompt_sha256'):
            if a[name]!=s[name]: raise ValueError(f'{k}: unmatched {name}')
        pairs.append((a,s))
    return pairs


def cell(pairs, draws=2000, stratified=False):
    ids=defaultdict(lambda:[0.,0.,0.,0.]); strata=defaultdict(set)
    for a,s in pairs:
        item=a['item']; x=ids[item]
        for j,value in enumerate([a['seconds'],s['seconds'],a['delivered_tokens'],s['delivered_tokens']]): x[j]+=value
        strata[a['task'] if stratified else 'all'].add(item)
    def ratios(vals):
        ta,ts,na,ns=map(sum,zip(*vals)); return ta/ts, (ns/ts)/(na/ta) if na else None
    rr,gg=ratios(ids.values()); rng=random.Random(SEED)
    pools=[[ids[i] for i in sorted(group)] for group in strata.values()]; boot_r=[];boot_g=[]
    for _ in range(draws):
        v=[x for p in pools for x in rng.choices(p,k=len(p))]
        r,g=ratios(v);boot_r.append(r)
        if g is not None: boot_g.append(g)
    def interval(x):return [percentile(x,.025),percentile(x,.975)] if x else None
    def desc(col):
        rows=[p[col] for p in pairs]; total=sum(x['seconds'] for x in rows)
        return dict(seconds=total, goodput=sum(r['delivered_tokens'] for r in rows)/total,
                    raw_tokens=sum(r['raw_tokens'] for r in rows),delivered_tokens=sum(r['delivered_tokens'] for r in rows),
                    mean_raw_length=mean(r['raw_tokens'] for r in rows),
                    ttft_p95_ms=percentile([r['ttft_ms'] for r in rows if r['ttft_ms'] is not None],.95),
                    request_p95_ms=percentile([1000*r['seconds'] for r in rows],.95),
                    cap_hits=sum(r['raw_tokens']==r['cap'] for r in rows))
    return dict(n_pairs=len(pairs),n_items=len(ids),request_speedup=rr,request_ci95=interval(boot_r),
                token_goodput_speedup=gg,token_goodput_ci95=interval(boot_g) if len(boot_g)==draws else None,
                visible_matches=sum(a['visible_sha256']==s['visible_sha256'] for a,s in pairs),
                raw_matches=sum(a['raw_sha256']==s['raw_sha256'] for a,s in pairs),
                inputs_truncated=sum(a['source_len']!=a['prompt_tokens'] for a,s in pairs),
                ar=desc(0),spec=desc(1))


def summarize(path, draws=2000):
    payload=path.read_bytes(); logs=[json.loads(line) for line in payload.splitlines()]
    engines=[r for r in logs if r['record']=='engine']; done=[r for r in logs if r['record']=='complete']; rows=[r for r in logs if r['record']=='request']
    if not engines or len(engines)!=len(done) or sum(r['count'] for r in done)!=len(rows): raise ValueError('partial session or bad completion counts')
    if len({r['session'] for r in logs})!=1 or len(logs)!=len(engines)+len(done)+len(rows): raise ValueError('mixed or unknown records')
    pairs=pair(rows); all_cells={}
    for m in sorted({r['model'] for r in engines}):
        data={}; ms=[p for p in pairs if p[0]['model']==m]
        for suite in sorted({s for e in engines if e['model']==m for s in e['suites']}):
            group=[p for p in ms if p[0]['suite']==suite]; sub={}
            if suite in ('fixed','context'):
                for shape in (LENGTHS if suite=='fixed' else CONTEXTS):
                    sample=[p for p in group if p[0]['cap' if suite=='fixed' else 'prompt_tokens']==shape]
                    expected={(str(i),rep) for i in range(4) for rep in range(2 if suite=='fixed' else 1)}
                    if {(a['item'],a['rep']) for a,_ in sample}!=expected or len(sample)!=len(expected): raise ValueError(f'incomplete shape {shape}')
                    sub[str(shape)]=cell(sample,draws)
                if len(group)!=sum(r['n_pairs'] for r in sub.values()): raise ValueError('unexpected shape')
            else:
                expect={'nq_open':100,'spec_bench':480,'spec_bench_heldout':240,'temp':24}[suite]
                if len(group)!=expect or len({a['item'] for a,_ in group})!=expect: raise ValueError(f'incomplete {suite}')
                if suite in ('spec_bench','spec_bench_heldout','temp'):
                    for task in sorted({a['task'] for a,_ in group}):
                        task_pairs=[p for p in group if p[0]['task']==task]
                        if len(task_pairs)!=expect//6: raise ValueError('wrong task count')
                        sub[task]=cell(task_pairs,draws)
                sub['all']=cell(group,draws,stratified=suite in ('spec_bench','spec_bench_heldout','temp'))
            data[suite]=sub
        all_cells[m]=data
    return dict(raw_file=path.name,raw_sha256=hashlib.sha256(payload).hexdigest(),session=engines[0]['session'],
                bootstrap=dict(draws=draws,seed=SEED,unit='paired prompt',interval='percentile'),
                models=all_cells,n_pairs=len(pairs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); result=summarize(a.raw); a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(a.out,result['n_pairs'],'pairs')

"""Frozen single-threshold routing stress test on *measured isolated* requests.

The rule is blind to the task, answer and future lengths. Paired potential
outcomes are used for offline scoring only. No queueing or online-policy claim.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from paper_paired_summary import pair
from roofline_model import derive_seed


def partition(pairs):
    by_task=defaultdict(list)
    for a,s in pairs: by_task[a['task']].append((a,s))
    if sorted(map(len,by_task.values())) != [80]*6: raise ValueError('expected full 6 x 80 Spec-Bench coverage')
    train=[]; test=[]; split={}
    for task,items in sorted(by_task.items()):
        ids=sorted(int(a['item'].rsplit('-',1)[1]) for a,s in items)
        if len(set(ids))!=80: raise ValueError('duplicate benchmark ID')
        random.Random(derive_seed('calibration','spec_bench:'+task)).shuffle(ids)
        take=set(ids[:40]); split[task]={'calibration':sorted(take),'heldout':sorted(ids[40:])}
        for p in items:
            (train if int(p[0]['item'].rsplit('-',1)[1]) in take else test).append(p)
    return train,test,split


def choose(rule,prompt_len):
    return rule['short'] if rule['cut'] is None or prompt_len <= rule['cut'] else rule['long']


def fit(pairs):
    def cost(r): return sum(p[choose(r,p[0]['prompt_tokens'])]['seconds'] for p in pairs)
    static=min((dict(cut=None,short=i,long=i) for i in (0,1)),key=cost)
    # Static first is the tie break. Integer input lengths make left endpoints
    # equivalent to midpoints on training rows; fix the boundary for new rows.
    lengths=sorted({p[0]['prompt_tokens'] for p in pairs}); rules=[static]
    for lo,hi in zip(lengths,lengths[1:]):
        rules.extend(dict(cut=(lo+hi)/2,short=i,long=1-i) for i in (0,1))
    return static,min(rules,key=cost)


def score(pairs,static,stump):
    def metric(choices):
        times=[p[i]['seconds'] for p,i in zip(pairs,choices)]; ar=sum(p[0]['seconds'] for p in pairs)
        return dict(seconds=sum(times),request_rate_relative_to_ar=ar/sum(times),n=len(times),
                    spec_choices=sum(choices),wrong_choices=sum(t>min(a['seconds'],s['seconds']) for (a,s),t in zip(pairs,times)),
                    excess_seconds_vs_pair_min=sum(t-min(a['seconds'],s['seconds']) for (a,s),t in zip(pairs,times)))
    return {key:metric(choices) for key,choices in {
        'ar':[0]*len(pairs),'spec':[1]*len(pairs),'calibrated_static':[static['short']]*len(pairs),
        'prompt_stump':[choose(stump,p[0]['prompt_tokens']) for p in pairs],
        'hindsight_min':[int(s['seconds']<a['seconds']) for a,s in pairs]}.items()}


def read_complete(path,suite,expected):
    raw=path.read_bytes(); rows=[json.loads(s) for s in raw.splitlines()]; engine=rows[0]
    if engine['record']!='engine' or rows[-1]['record']!='complete' or rows[-1]['count']!=expected*2:
        raise ValueError('not a complete paired deployment')
    pairs=pair([r for r in rows if r['record']=='request']);
    if len(pairs)!=expected or any(a['suite']!=suite or a['model']!='M1' for a,s in pairs): raise ValueError('wrong workload')
    return pairs,engine,hashlib.sha256(raw).hexdigest()


def build(spec,nq):
    sb,e1,h1=read_complete(spec,'spec_bench',480); ns,e2,h2=read_complete(nq,'nq_open',100)
    for k in ('models','device','packages'):
        if e1[k]!=e2[k]: raise ValueError(f'deployments differ: {k}')
    train,test,split=partition(sb); static,stump=fit(train)
    return dict(split=split,encoding='0=AR; 1=gamma3',sha256={spec.name:h1,nq.name:h2},calibrated_static=static,
                stump=stump,heldout_spec_bench=score(test,static,stump),external_nq=score(ns,static,stump))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--nq',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); result=build(a.spec,a.nq);a.out.write_text(json.dumps(result,indent=2)+'\n'); print('rule:',result['stump'])

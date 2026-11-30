"""Read the sixteen block JSON files; compute paired bootstrap intervals over questions."""
import json
import random
import statistics as st
import sys
from pathlib import Path

def percentile(xs, q):
    xs=sorted(xs)
    rank=(len(xs)-1)*q
    lo=int(rank)
    return xs[lo]+(xs[min(lo+1,len(xs)-1)]-xs[lo])*(rank-lo)

def analyze(rows):
    configs={}
    for r in rows:
        group=configs.setdefault((r["rate"],r["spec"]),{})
        assert r["doc_id"] not in group
        group[r["doc_id"]]=r
    ids=sorted(configs[80,False])
    assert len(ids)==32 and all(sorted(g)==ids for g in configs.values())
    assert all(len({g[i]['prompt_hash'] for g in configs.values()})==1 for i in ids)
    rng=random.Random(711)
    draws=[rng.choices(ids,k=len(ids)) for _ in range(5000)]
    def tps(g, ix):
        return sum(g[i]["tokens"] for i in ix)/sum(g[i]["seconds"] for i in ix)
    def ratio(a,b,ix):
        return tps(configs[a],ix)/tps(configs[b],ix)
    def ci(fn):
        vals=[fn(ix) for ix in draws]
        return [fn(ids),percentile(vals,.025),percentile(vals,.975)]
    report={"n":len(ids),"groups":{},"paired_ratios":{}}
    for (rate,spec),g in configs.items():
        rr=list(g.values())
        report["groups"][f"{rate}-{int(spec)}"]=dict(tokens_s=tps(g,ids),questions_s=len(rr)/sum(r["seconds"] for r in rr), mean_tokens=st.mean(r["tokens"] for r in rr), p95_seconds=percentile([r["seconds"] for r in rr],.95),
            capped=sum(r["tokens"]>=256 for r in rr), delivered_GB_per_token=sum(r["payload"] for r in rr)/sum(r["tokens"] for r in rr)/1e9 if rate else None,
            strict=sum(r["strict"] for r in rr),flexible=sum(r["flexible"] for r in rr),
            measured_GBs=sum(r["payload"] for r in rr)/sum(r["delivery_s"] for r in rr)/1e9 if rate else None,
            acceptance=sum(r["accepted"] for r in rr)/sum(r["drafted"] for r in rr) if spec else None,
            answer_matches=sum(g[i]['answer']==configs[80,False][i]['answer'] for i in ids),
            output_token_matches=sum(g[i]['output_hash']==configs[80,False][i]['output_hash'] for i in ids))
    for a,b in [((40,True),(40,False)),((80,True),(80,False)),((40,True),(80,False))]:
        report["paired_ratios"][f'{a}/{b}']=ci(lambda ix:ratio(a,b,ix))
    def question_ratio(a,b,ix):
        return sum(configs[b][i]["seconds"] for i in ix)/sum(configs[a][i]["seconds"] for i in ix)
    comparisons=[((80,True),(80,False)),((40,True),(40,False)),((40,True),(80,False))]
    if (0,True) in configs:
        comparisons.append(((0,True),(0,False)))
    report["paired_questions_per_second_ratios"]={str((a,b)):ci(lambda ix:question_ratio(a,b,ix)) for a,b in comparisons}
    if (0,True) in configs:
        report["paired_ratios"]["native"]=ci(lambda ix:ratio((0,True),(0,False),ix))
    report["interaction_ratio"]=ci(lambda ix:ratio((40,True),(40,False),ix)/ratio((80,True),(80,False),ix))
    low=configs[40,True]
    baseline=configs[40,False]
    uptake=sorted(ids,key=lambda i:low[i]["accepted"]/low[i]["drafted"])
    report["exploratory_low_rate_by_acceptance"]={}
    for label,group in [("lower_half",uptake[:16]),("upper_half",uptake[16:])]:
        report["exploratory_low_rate_by_acceptance"][label]=dict(
            n=len(group), acceptance=sum(low[i]["accepted"] for i in group)/sum(low[i]["drafted"] for i in group),
            speed_ratio=tps(low,group)/tps(baseline,group))
    return report

if __name__=="__main__":
    rows=[r for p in Path(sys.argv[1]).glob('block*.json') for r in json.loads(p.read_text())]
    print(json.dumps(analyze(rows),indent=2))

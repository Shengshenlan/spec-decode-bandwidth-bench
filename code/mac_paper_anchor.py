"""Prospective 4-bit Qwen/MLX M4 deployment; see paper/protocol.md.

The local directory arguments are optional offline snapshots of the pinned Hub
revisions. Both AR and spec share the same resident target and work on fresh KV.
The stream API normally stops on EOS; use the official lower-level generation
steps for forced length. Do NOT use this greedy verifier for stochastic claims.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import re
import string
import subprocess
import time

from paper_measure import GAMMAS, SEED, append, digest, exact_prompt, planned_cases
from roofline_model import derive_seed
from stage1_l4_experiment import sha256_text, truncate_text_at_stops

MODELS = {
    'target': ('mlx-community/Qwen2.5-1.5B-Instruct-4bit','8b403126fc14f14cfc99bb4cfa72ecbc129ea677'),
    'draft': ('mlx-community/Qwen2.5-0.5B-Instruct-4bit','a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3'),
}


M2_TARGET = ('mlx-community/Qwen2.5-3B-Instruct-4bit','4f83f8f146fdf28b512a06562b671d7af4fab457')


def only_specbench_holdout(cases):
    selected=set()
    sb=[c for c in cases if c['suite']=='spec_bench']
    for task in sorted({c['task'] for c in sb}):
        ids=sorted(int(c['item'].rsplit('-',1)[1]) for c in sb if c['task']==task)
        if len(set(ids))!=80: raise ValueError('need full Spec-Bench as input')
        random.Random(derive_seed('calibration','spec_bench:'+task)).shuffle(ids)
        selected.update(ids[40:])
    kept=[]
    for c in cases:
        if c['suite']!='spec_bench': kept.append(c)
        elif int(c['item'].rsplit('-',1)[1]) in selected: kept.append(dict(c,suite='spec_bench_heldout'))
    return kept


def file_sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()


def normalize_answer(text):
    """English QA diagnostic: lowercase, strip ASCII punctuation/articles, collapse spaces."""
    plain = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', plain).split())


def time_request(mx, generators, target, draft, tok, case, gamma):
    generate_step, speculative_generate_step, stream = generators
    prompt = mx.array(case['ids']); mx.eval(prompt); mx.synchronize(stream)
    kwargs = dict(max_tokens=case['cap'], stream=stream)
    ids=[]; accepted=0; first=None; reason='length'; stop=None
    begin=time.perf_counter()
    gen=(speculative_generate_step(prompt,target,draft,num_draft_tokens=gamma,**kwargs)
         if gamma else generate_step(prompt,target,**kwargs))
    with closing(gen):
        for token,*extra in gen:
            if first is None: first=time.perf_counter()-begin
            ids.append(int(token)); accepted+=int(bool(extra[-1])) if gamma else 0
            if not case['fixed']:
                if token in tok.eos_token_ids:
                    reason='eos'; break
                if case['stops']:
                    _, stop = truncate_text_at_stops(tok.decode(ids,skip_special_tokens=True), case['stops'])
                    if stop is not None:
                        reason='stop'; break
    mx.synchronize(stream)
    elapsed=time.perf_counter()-begin
    if not ids or (case['fixed'] and len(ids)!=case['cap']):
        raise RuntimeError('engine did not return planned token count')
    visible,_=truncate_text_at_stops(tok.decode(ids,skip_special_tokens=True),case['stops'])
    v=len(tok.encode(visible,add_special_tokens=False)) if visible else 0
    return dict(seconds=elapsed, ttft_ms=1000*first, raw_tokens=len(ids), visible_tokens=v,
                delivered_tokens=len(ids) if case['fixed'] else v, accepted_emitted=accepted,
                raw_sha256=digest(ids), visible_sha256=sha256_text(visible),
                normalized_sha256=sha256_text(normalize_answer(visible)), finish_reason=reason,
                stop_reason=stop)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in MODELS: p.add_argument('--'+key,type=Path)
    p.add_argument('--suites',nargs='+',choices=['fixed','context','nq_open','spec_bench'],required=True)
    p.add_argument('--inputs',type=Path); p.add_argument('--session',required=True)
    p.add_argument('--reverse-arms', action='store_true')
    p.add_argument('--model', choices=GAMMAS, default='M1')
    p.add_argument('--spec-heldout-only', action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): p.error('use a fresh file per session; never mix or overwrite runs')
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step, speculative_generate_step, generation_stream
    from huggingface_hub import snapshot_download
    if not mx.metal.is_available(): raise RuntimeError('Metal GPU unavailable')
    models={}; meta={}
    snapshots=dict(MODELS)
    if a.model=='M2': snapshots['target']=M2_TARGET
    for key,(repo,rev) in snapshots.items():
        path=getattr(a,key) or Path(snapshot_download(repo,revision=rev))
        models[key]=load(str(path),lazy=False)
        meta[key]=dict(repo=repo,revision=rev,weights_sha256=file_sha(path/'model.safetensors'),
                       tokenizer_sha256=file_sha(path/'tokenizer.json'),
                       quantization=json.loads((path/'config.json').read_text())['quantization'])
    target,tok=models['target']; draft,dtok=models['draft']
    if tok.get_vocab()!=dtok.get_vocab(): raise ValueError('draft token IDs differ')
    raw=[json.loads(s) for s in a.inputs.read_text().splitlines() if s] if a.inputs else []
    cases=planned_cases(tok,a.suites,raw)
    if a.spec_heldout_only: cases=only_specbench_holdout(cases)
    suites=list(dict.fromkeys(c['suite'] for c in cases))
    gamma=GAMMAS[a.model]; rng=random.Random(SEED); generators=(generate_step,speculative_generate_step,generation_stream)
    common=dict(session=a.session,model=a.model); a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        append(f,dict(record='engine',**common,models=meta,suites=suites,planned_pairs=len(cases),
                      input_sha256=file_sha(a.inputs) if a.inputs else None,
                      reverse_arms=a.reverse_arms,runner_sha256=file_sha(__file__),case_generator_sha256=file_sha(Path(__file__).with_name('paper_measure.py')),
                      device=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                      memory_bytes=int(subprocess.check_output(['sysctl','-n','hw.memsize'])),
                      os=platform.platform(),python=platform.python_version(),
                      packages={k:importlib.metadata.version(k) for k in ('mlx','mlx-lm','mlx-metal','transformers')}))
        warm=dict(ids=exact_prompt(tok,'Warm up. Count to ten:',256),cap=16,fixed=True,stops=[])
        for g in (0,gamma,gamma,0): time_request(mx,generators,target,draft,tok,warm,g)
        for i,c in enumerate(cases):
            arms=[0,gamma]; rng.shuffle(arms)
            if a.reverse_arms: arms.reverse()
            for pos,g in enumerate(arms):
                data=time_request(mx,generators,target,draft,tok,c,g)
                append(f,dict(record='request',**common,gamma=g,pair_position=pos,sequence=i,
                              **{k:v for k,v in c.items() if k not in ('ids','stops')},
                              prompt_tokens=len(c['ids']),prompt_sha256=digest(c['ids']),**data))
            if i%8==0: print(f'[M4] {a.session}: {i+1}/{len(cases)} pairs',flush=True)
        append(f,dict(record='complete',**common,suites=suites,count=2*len(cases)))


if __name__=='__main__': main()

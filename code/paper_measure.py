"""Prospective B=1 measurements for paper/protocol.md. Run on a CUDA host.

One invocation = one warmed vLLM engine. Input text stays on the measurement
host; the append-only public artifact contains hashes and counts, not answers.
Never use a prompt's realized output length to choose an engine or a gamma.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import string
import subprocess
import time

from stage1_l4_experiment import _make_vllm, sha256_text
from stage2_matrix_experiment import FIXED_LENGTH_BASE_PROMPTS, LONG_CONTEXT_BASE_TEXT, MODEL_PRESETS

LENGTHS = (2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128, 256)
CONTEXTS = (2048, 4096, 8192)
GAMMAS = {'M1': 3, 'M2': 5}
MAX_CONTEXT = 9216
SEED = 20260301


def digest(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def normalize_answer(text):
    """Lowercase, strip ASCII punctuation and English articles, collapse spaces.

    Byte-identical to code/mac_paper_anchor.normalize_answer and
    code/paper_quality_audit.normalize_answer so offline EM scoring matches.
    """
    plain = (text or '').lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', plain).split())


def exact_prompt(tok, text, count):
    suffix = tok.encode(text, add_special_tokens=False)
    pad = tok.encode(LONG_CONTEXT_BASE_TEXT, add_special_tokens=False)
    if not pad or len(suffix) > count:
        raise ValueError('cannot pad prompt to requested shape')
    n = count - len(suffix)
    return (pad * ((n + len(pad) - 1) // len(pad)))[:n] + suffix


def planned_cases(tok, suites, input_rows=(), max_model_len=MAX_CONTEXT):
    cases = []
    for suite in suites:
        if suite in ('fixed', 'context'):
            shapes = ([(256, length) for length in LENGTHS] if suite == 'fixed'
                      else [(ctx, 32) for ctx in CONTEXTS])
            for rep in range(2 if suite == 'fixed' else 1):
                group = []
                for ctx, length in shapes:
                    for i, row in enumerate(FIXED_LENGTH_BASE_PROMPTS):
                        ids = exact_prompt(tok, row['prompt'], ctx)
                        group.append(dict(suite=suite, item=str(i), task=row['task'], rep=rep,
                                          ids=ids, source_len=len(ids), cap=length, fixed=True,
                                          temperature=0.0, seed=SEED+i, stops=[]))
                random.Random(SEED + rep).shuffle(group)
                cases.extend(group)
        else:
            source = 'spec_bench' if suite == 'temp' else suite
            rows = [row for row in input_rows if row['suite'] == source]
            expected = 480 if source == 'spec_bench' else 100
            if len(rows) != expected or len({r['sample_id'] for r in rows}) != expected:
                raise ValueError(f'{source}: expected {expected} unique source items, got {len(rows)}')
            counts = Counter()
            for i, row in enumerate(rows):
                task = row['task']; counts[task] += 1
                if suite == 'temp' and counts[task] > 4:
                    continue
                ids = tok.encode(row['prompt'], add_special_tokens=False)
                cap = int(row['max_tokens']) if suite == 'nq_open' else 64
                if not (0 < cap < max_model_len) or not ids:
                    raise ValueError(f'invalid cap or empty input: {row["sample_id"]}')
                cases.append(dict(suite=suite, item=str(row['sample_id']), task=task, rep=0,
                                  ids=ids[-(max_model_len-cap):], source_len=len(ids), cap=cap,
                                  fixed=False, temperature=0.6 if suite == 'temp' else 0.0,
                                  seed=SEED+i, stops=row['stop']))
            if source == 'spec_bench' and sorted(counts.values()) != [80]*6:
                raise ValueError(f'invalid Spec-Bench coverage: {counts}')
    return cases


def measure(engine, tok, case, rid):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=case['temperature'], seed=case['seed'],
                        max_tokens=case['cap'], stop=case['stops'] or None,
                        ignore_eos=case['fixed'])
    ids = case['ids']; arrivals = []; commits = []; done = None; n = 0
    begin = time.perf_counter()
    engine.add_request(rid, {'prompt_token_ids': ids}, sp)
    while engine.has_unfinished_requests():
        for out in engine.step() or ():
            now = time.perf_counter() - begin
            if out.request_id != rid:
                raise RuntimeError(f'unexpected request: {out.request_id}')
            seq = out.outputs[0]; delta = len(seq.token_ids) - n
            if delta < 0:
                raise RuntimeError('expected cumulative vLLM output')
            if delta:
                arrivals.append(now); commits.append(delta); n += delta
            if out.finished:
                done = seq; elapsed = now
    if done is None or (case['fixed'] and n != case['cap']):
        raise RuntimeError(f'missing final response or wrong forced length: {rid} n={n}')
    # vLLM stop strings (and EOS/special tokens) are not visible answer text.
    # Re-tokenization defines visible tokens for natural stops, not raw hash parity.
    visible = len(tok.encode(done.text, add_special_tokens=False)) if done.text else 0
    return dict(seconds=elapsed, ttft_ms=1e3*arrivals[0] if arrivals else None,
                commits=commits, raw_tokens=n, visible_tokens=visible,
                delivered_tokens=n if case['fixed'] else visible,
                visible_sha256=sha256_text(done.text), raw_sha256=digest(done.token_ids),
                normalized_visible_sha256=sha256_text(normalize_answer(done.text)),
                finish_reason=done.finish_reason, stop_reason=done.stop_reason)


def append(f, row):
    f.write(json.dumps(row, separators=(',', ':'), allow_nan=False, default=str)+'\n')
    f.flush(); os.fsync(f.fileno())


def runtime_metadata(llm, a):
    import torch
    cfg = llm.llm_engine.vllm_config
    model = cfg.model_config
    draft = getattr(getattr(cfg, 'speculative_config', None), 'draft_model_config', None)
    graph = cfg.compilation_config
    return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                vllm=importlib.metadata.version('vllm'), cuda=torch.version.cuda,
                driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,memory.total',
                                                '--format=csv,noheader'], text=True).strip(),
                dtype=str(model.dtype), target=model.model, draft=getattr(draft, 'model', None),
                target_revision=getattr(model.hf_config, '_commit_hash', None),
                draft_revision=getattr(getattr(draft,'hf_config',None),'_commit_hash',None),
                cuda_graph=str(graph.cudagraph_mode), async_scheduling=cfg.scheduler_config.async_scheduling,
                max_model_len=model.max_model_len, prefix_caching=cfg.cache_config.enable_prefix_caching,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=GAMMAS, required=True)
    p.add_argument('--arm', choices=['ar','spec'], required=True)
    p.add_argument('--session', required=True, help='non-secret replicate label')
    p.add_argument('--suites', nargs='+', choices=['fixed','context','nq_open','spec_bench','temp'], required=True)
    p.add_argument('--inputs', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', choices=['L4','A100','T4'], default='L4')
    a = p.parse_args()
    import torch
    if a.gpu not in torch.cuda.get_device_name(0):
        raise ValueError('allocated GPU differs from requested GPU')
    preset = MODEL_PRESETS[a.model]; gamma = 0 if a.arm == 'ar' else GAMMAS[a.model]
    llm = _make_vllm(preset.target, preset.draft_model, gamma, 'float16' if a.gpu=='T4' else 'bfloat16',
                     'DEFAULT', max_model_len=MAX_CONTEXT, max_num_seqs=8)
    try:
        tok = llm.get_tokenizer(); engine = llm.llm_engine
        raw = [json.loads(s) for s in a.inputs.read_text().splitlines() if s] if a.inputs else []
        cases = planned_cases(tok, a.suites, raw)
        keys = dict(session=a.session, model=a.model, gamma=gamma)
        with a.output.open('a', encoding='utf-8') as f:
            append(f, dict(record='engine', **keys, **runtime_metadata(llm,a), planned=len(cases), suites=a.suites))
            # Trigger lazy paths before the timed samples. Never warm a test answer.
            warm = dict(ids=exact_prompt(tok,'Warm up. Count to ten:',256), cap=16, fixed=True,
                        temperature=0., seed=0, stops=[])
            for k in range(3): measure(engine,tok,warm,f'warm-{k}')
            for i, case in enumerate(cases):
                rid=f'{a.session}-{a.model}-{a.arm}-{i}'
                outcome = measure(engine,tok,case,rid)
                params = {k:v for k,v in case.items() if k not in ('ids','stops')}
                append(f, dict(record='request', **keys, **params, prompt_tokens=len(case['ids']),
                               prompt_sha256=digest(case['ids']), **outcome))
                if i%10==0: print(f'[measure] {rid}: {i+1}/{len(cases)}', flush=True)
            append(f, dict(record='complete', **keys, suites=a.suites, count=len(cases)))
    finally:
        core = getattr(llm.llm_engine,'engine_core',None)
        if core is not None: core.shutdown()


if __name__=='__main__': main()

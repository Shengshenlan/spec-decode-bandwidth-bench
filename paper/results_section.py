"""Build the independent-device results section from committed measurements."""
from pathlib import Path
import json

PAPER=Path(__file__).resolve().parent
DATA=PAPER.parent/'results'/'v2_paper'; P=DATA/'prospective'


def read(path): return json.loads(path.read_text())
def suite(run,name): return read(P/f'{run}.summary.json')['models']['M1'][name]
def ci(xs): return f'[{xs[0]:.3f}, {xs[1]:.3f}]'


def section():
    fixed=suite('m4-shapes-1','fixed'); ctx=suite('m4-shapes-1','context')
    nq=suite('m4-nq_open-1','nq_open')['all']; repeat=suite('m4-nq_open-2','nq_open')['all']; sb=suite('m4-spec_bench-1','spec_bench')
    qual=read(P/'nq-repeat-quality.json'); rt=read(P/'routing.json'); reg=read(DATA/'paper_batch_baseline.json')['metrics']
    s=sb['all']; names={'mt_bench':'Multi-turn (first turn)','translation':'Translation','summarization':'Summarization','qa':'QA','math_reasoning':'Math reasoning','rag':'Retrieval'}
    q=qual['scores']; static=rt['calibrated_static']; stump=rt['stump']; arm=lambda i: 'draft' if i else 'AR'
    rule=(f"use {arm(stump['short'])} at every length" if stump['cut'] is None else f"use {arm(stump['short'])} up to {stump['cut']:g} input tokens and {arm(stump['long'])} above that")
    b=rt['heldout_spec_bench']; n=rt['external_nq']
    return f'''# Does the decision survive a change of deployment?

We froze a second experiment before timing it. We moved the M1 pair to a 16 GiB Apple M4 with Metal, MLX 0.32.5 and MLX-LM 0.32.2, using public 4-bit weights (group size 64) and the stock greedy draft verifier at $\\gamma=3$. The target and draft used identical tokenizer files. We compared the same resident target in both modes, with a fresh KV cache per request. Within each prompt pair a seeded shuffle determined arm order; both paths were warmed on a different prompt. The clock excludes model load and prompt tokenization but includes prefill, decoding, online stop checks, generator shutdown and synchronization. This changes device, precision and engine **together**. It tests portability of a decision rule, not the causal effect of bandwidth or quantization.

## Varying one length at a time

Four fixed prompt endings were front-padded to exactly 256 tokens. For each ending we forced 12 output lengths from 2 through 256, suppressing EOS and repeating each paired condition twice. The two passes share a prompt in the bootstrap; they are not eight independent prompts per length. The L4 extrapolation at four output tokens predicted parity or better. On the new deployment the measured speedup at four was **{fixed['4']['request_speedup']:.3f}×** ({ci(fixed['4']['request_ci95'])}), and even at 256 it was **{fixed['256']['request_speedup']:.3f}×** ({ci(fixed['256']['request_ci95'])}). No tested length had aggregate point speedup above one. The wider interval at 256 includes a win; we do not claim drafting loses on every prompt. The L4 curve is shown as a different-deployment reference, not an M4-calibrated prediction. In a second synthetic intervention we kept output at 32 and changed input to 2,048, 4,096 and 8,192 tokens. Ratios were {ctx['2048']['request_speedup']:.3f}, {ctx['4096']['request_speedup']:.3f} and {ctx['8192']['request_speedup']:.3f}, respectively. These are context-cost probes, not retrieval-quality measurements.

![Forced length on M1. Dashed: frozen L4 BF16 model, not measured. Solid: M4 4-bit measurements; whiskers resample the four paired prompts.](figures/length.svg)

## Natural stops and mixed tasks

We used the 100 frozen NQ-Open validation IDs, disjoint from the archived development and calibration sets. Five training examples provided demonstrations; a newline or EOS ended a response (32-token cap). For Spec-Bench we used **all 480 first turns**, 80 per family, without a chat wrapper or reference answers; output was capped at **64 tokens**. This bounded experiment is not the original unrestricted or multi-turn leaderboard. Input was left-truncated only if prompt plus cap exceeded 9,216 tokens ({s['inputs_truncated']}/480 prompts). We kept every example, including cap hits ({s['ar']['cap_hits']}/480 AR, {s['spec']['cap_hits']}/480 spec). Goodput counts retokenized visible text after stopping; request rate counts one completed request irrespective of response length. We use ratios of totals, not averages of per-question ratios. Intervals are 2,000 seeded matched prompt bootstrap draws, stratified by family for the pooled Spec-Bench result. They do not measure hardware-to-hardware variance.

On NQ, both arms delivered {nq['ar']['delivered_tokens']} visible tokens altogether. The spec/AR request-rate ratio was **{nq['request_speedup']:.3f}×** ({ci(nq['request_ci95'])}). P95 time to first token changed from {nq['ar']['ttft_p95_ms']:.0f} to {nq['spec']['ttft_p95_ms']:.0f} ms; P95 complete-request latency changed from {nq['ar']['request_p95_ms']:.0f} to {nq['spec']['request_p95_ms']:.0f} ms. {nq['visible_matches']}/100 visible hashes agreed. In a **post-hoc** repeat we reloaded both models and reversed within-pair order on the same 100 questions: the ratio was {repeat['request_speedup']:.3f}× ({ci(repeat['request_ci95'])}). Normalized exact match against any gold alias was {q['ar_correct']}/100 for AR and {q['spec_correct']}/100 for spec; correctness differed on {len(qual['answer_correctness_disagreements'])} questions. Labels were joined after measurement, never used to generate or stop a response. Neither similar aggregate accuracy nor similar length implies identical text.

For the complete Spec-Bench workload the request-rate ratio was **{s['request_speedup']:.3f}×** ({ci(s['request_ci95'])}), compared with **{s['token_goodput_speedup']:.3f}×** for visible-token goodput. Raw and visible hashes matched on {s['raw_matches']}/480 and {s['visible_matches']}/480 prompts, respectively. Differences are retained in the aggregates; no open-ended task-quality rating was collected. The family-level results in the figure prevent the pooled ratio from standing in for each workload.

![Paired request-rate ratios with prompt-bootstrap intervals. Multi-turn denotes the first turn only. The bottom row pools the six Spec-Bench families and excludes NQ.](figures/workloads.svg)

## What can a cheap policy recover?

For a counterfactual routing check, we divided the Spec-Bench IDs into the prespecified 40 calibration and 40 test items per family. From the 240 calibration pairs, a static rule picks the arm with lower total elapsed time; a two-leaf rule minimizes the same quantity over cuts on **input-token count alone**. The cheap rule learns to {rule}; the best calibration-static choice is {arm(static['short'])}. At evaluation the router sees no answer length, task name or future acceptance. We sum the actual isolated-request times for the chosen arms. This evaluates a routing decision on measured potential outcomes. It does not execute a mixed-policy server, include switching overhead or predict a queue tail.

| Rule | Spec-Bench test: rate vs AR | Spec chosen (/240) | NQ: rate vs AR | Spec chosen (/100) |
|---|---:|---:|---:|---:|
'''+''.join(f"| {label} | {b[key]['request_rate_relative_to_ar']:.3f}× | {b[key]['spec_choices']} | {n[key]['request_rate_relative_to_ar']:.3f}× | {n[key]['spec_choices']} |\n" for key,label in [('ar','Always AR'),('spec','Always draft'),('calibrated_static','Calibration-static'),('prompt_stump','Prompt split'),('hindsight_min','Per-pair hindsight')])+f'''
: Offline selection from paired measurements. Hindsight reads both elapsed times and benefits from timing noise; it is not deployable.

The room between the static choice and hindsight is not automatically recoverable by an online controller. Conversely, considerable batch-axis predictive power does not require an operator model. As a post-hoc stronger L4 baseline, separately fit $T(B)=a+bB$ to AR and spec wall times for each prompt mix at exactly the analytic model's batch calibration points, $B=1,4,16$. Its predicted speedup is the ratio of fitted times. On the eight excluded batch cells its MAPE was **{100*reg['empirical']['mape']:.2f}%**, versus **{100*reg['analytic']['mape']:.2f}%** for the analytic model; both got every sign right. The affine model needs no kernel profile, but does not answer an unseen model-size or draft-length query. This comparison narrows the defensible claim: the operator model organizes several axes; on this batch grid alone it is not more accurate than a simple fit.

![L4 held-out batch sizes for the heterogeneous prompt mix. Predictions use the calibration grid; connecting segments guide the eye.](figures/batch.svg)
'''


if __name__=='__main__': (PAPER/'measured-results.md').write_text(section())

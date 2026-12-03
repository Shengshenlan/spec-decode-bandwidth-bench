"""Build the prospective-results section from committed measurements only."""
from pathlib import Path
import json

PAPER = Path(__file__).resolve().parent
DATA = PAPER.parent / 'results' / 'v2_paper'
P = DATA / 'prospective'


def read(path):
    return json.loads(Path(path).read_text())


def model(run, name):
    return read(P / f'{run}.summary.json')['models'][name]


def ci(xs):
    return f'[{xs[0]:.3f}, {xs[1]:.3f}]'


def section():
    fixed = model('m4-shapes-1', 'M1')['fixed']
    ctx = model('m4-shapes-1', 'M1')['context']
    three = model('m4-m2-1', 'M2')
    nq = model('m4-nq_open-1', 'M1')['nq_open']['all']
    nq2 = model('m4-nq_open-2', 'M1')['nq_open']['all']
    sb = model('m4-spec_bench-1', 'M1')['spec_bench']
    s = sb['all']
    qual = read(P / 'nq-repeat-quality.json')
    rt = read(P / 'routing.json')
    reg = read(DATA / 'paper_batch_baseline.json')['metrics']
    q = qual['scores']
    m2f, m2nq = three['fixed'], three['nq_open']['all']
    m2sb = three['spec_bench_heldout']['all']
    pred = read(DATA / 'stage1_l4_calibration.json')['holdout']['m2_zero_shot']['nq_short_output']
    m1_pred = pred['qwen2.5-1.5b-instruct']['speedup_by_length']['4']
    m2_pred = pred['qwen2.5-3b-instruct']['speedup_by_length']['4']
    stump, static = rt['stump'], rt['calibrated_static']
    arm = lambda g: 'AR' if g == 0 else 'draft'
    rule = (f'use {arm(stump["short"])} at every input length' if stump['cut'] is None
            else f'use {arm(stump["short"])} up to {stump["cut"]:g} input tokens and {arm(stump["long"])} above')
    b, n = rt['heldout_spec_bench'], rt['external_nq']
    fam = {k: v for k, v in sb.items() if k != 'all'}
    fam_range = (min(fam, key=lambda k: fam[k]['request_speedup']), max(fam, key=lambda k: fam[k]['request_speedup']))

    return f'''# Prospective measurements on a second deployment

We ran the frozen protocol on hardware that needed no cloud allocation, and report it as a new evidence level rather than merging it into the calibration. The M1 pair moved to a 16 GiB Apple M4 with Metal, MLX 0.32.5 and MLX-LM 0.32.2, using public 4-bit weights (group size 64) and the stock greedy draft verifier at $\\gamma=3$. Target and draft share identical tokenizer files. Both modes run the same resident target with a fresh KV cache per request; a seeded shuffle fixed within-pair arm order and both paths were warmed on a different prompt. The clock excludes model load and tokenization but includes prefill, decoding, online stop checks, generator shutdown and synchronization. Device, precision and engine change **together**: this tests whether a decision rule travels, not the causal effect of bandwidth or quantization.

## Varying one length at a time

Four fixed prompt endings were front-padded to exactly 256 tokens; for each we forced 12 output lengths from 2 to 256 with EOS suppressed, twice. The two passes share prompts in the bootstrap, so the intervals resample four prompts, not eight independent ones. The frozen L4 model predicts **{m1_pred:.3f}×** for M1 at four output tokens, i.e. that speculation already pays there. Measured, it is **{fixed["4"]["request_speedup"]:.3f}×** ({ci(fixed["4"]["request_ci95"])}); at 256 tokens it is still **{fixed["256"]["request_speedup"]:.3f}×** ({ci(fixed["256"]["request_ci95"])}). No tested length has a point estimate above one, and the 256 interval covers a win, so we claim a sub-parity curve, not a loss on every prompt. Holding output at 32 and raising input to 2,048, 4,096 and 8,192 tokens gives {ctx["2048"]["request_speedup"]:.3f}, {ctx["4096"]["request_speedup"]:.3f} and {ctx["8192"]["request_speedup"]:.3f}. These are context-cost probes, not retrieval-quality measurements.

The alternative explanation for a sub-parity curve is that the 1.5B target is simply too small to amortize the draft on this device, where the four-bit kernel may already be latency-bound. We therefore ran a second, post-hoc sensitivity with the same draft, toolchain, precision and $\\gamma$ taken from the L4 choice for M2 ($\\gamma=5$), swapping in the 3B M2 snapshot and evaluating the same 96 fixed-length pairs, the same 100 NQ questions, and the 240 prespecified Spec-Bench held-out items. The larger target narrows the gap but does not restore the prediction: at four tokens it measures **{m2f["4"]["request_speedup"]:.3f}×** ({ci(m2f["4"]["request_ci95"])}) against a predicted **{m2_pred:.3f}×**, and only the 256-token cell reaches parity at **{m2f["256"]["request_speedup"]:.3f}×** ({ci(m2f["256"]["request_ci95"])}), whose interval spans 0.82--1.30. So the falsified quantity is the *level* of the short-output curve on this deployment, for both target sizes, not one small model's miss.

![Forced output length, both target sizes. Dashed lines are the frozen L4 model for the same pair, a different deployment and precision; they are reference, not predictions for this device. Whiskers resample the four paired prompts.](figures/length.svg)

## Natural stops and mixed tasks

We used the 100 frozen NQ-Open validation IDs, disjoint from the archived development and calibration sets, with five training demonstrations and a newline or EOS stop (32-token cap). For Spec-Bench we used **all 480 first turns**, 80 per family, without chat wrapping or reference answers, capped at **64 output tokens**; this is not the unrestricted or multi-turn leaderboard. Prompt plus cap never exceeded the 9,216-token limit ({s["inputs_truncated"]}/480 truncated), and every example is kept. Both arms reached the 64-token cap on {s["ar"]["cap_hits"]}/480 and {s["spec"]["cap_hits"]}/480 responses, so in practice this workload is a *fixed-length-64* test on realistic prompts, and it says nothing about the longer or unbounded outputs of the benchmark proper. Request rate counts one completed request regardless of response length; goodput counts retokenized visible text after stopping. Ratios are ratios of totals, not means of per-question ratios. Intervals are 2,000 seeded matched-prompt bootstrap draws, stratified by family for pooled Spec-Bench. They describe prompt variation, not hardware-to-hardware variation.

On NQ the spec/AR request-rate ratio was **{nq["request_speedup"]:.3f}×** ({ci(nq["request_ci95"])}); both arms delivered {nq["ar"]["delivered_tokens"]} visible tokens in total. P95 time to first token moved from {nq["ar"]["ttft_p95_ms"]:.0f} to {nq["spec"]["ttft_p95_ms"]:.0f} ms and P95 complete-request latency from {nq["ar"]["request_p95_ms"]:.0f} to {nq["spec"]["request_p95_ms"]:.0f} ms. {nq["visible_matches"]}/100 visible hashes agreed. Reloading both models in a fresh process and **reversing** within-pair arm order on the same questions reproduces the direction: {nq2["request_speedup"]:.3f}× ({ci(nq2["request_ci95"])}), with {nq2["visible_matches"]}/100 identical visible hashes. Normalized exact match against any gold alias was {q["ar_correct"]}/100 for AR and {q["spec_correct"]}/100 for drafting, with correctness differing on {len(qual["answer_correctness_disagreements"])} questions. Because the runs store only hashes of the answer text, no lenient or partial-credit score exists and none is claimed; the diagnostic establishes parity between arms, not benchmark quality. Gold aliases were joined after timing and never used to generate or stop a response.

On the complete Spec-Bench workload the ratio was **{s["request_speedup"]:.3f}×** ({ci(s["request_ci95"])}), with visible-token goodput equal to {s["token_goodput_speedup"]:.3f}× because both arms deliver the same text on {s["visible_matches"]}/480 prompts. No family clears parity: the best is {fam_range[1].replace("_", " ")} at {fam[fam_range[1]]["request_speedup"]:.3f}× and the worst is {fam_range[0].replace("_", " ")} at {fam[fam_range[0]]["request_speedup"]:.3f}×. The 3B target on the 240 held-out items gives {m2sb["request_speedup"]:.3f}× ({ci(m2sb["request_ci95"])}) and {m2nq["request_speedup"]:.3f}× on NQ, against {_m1_heldout():.3f}× for the 1.5B target on those same 240 items.

![Paired request-rate ratios with prompt-bootstrap intervals. Multi-turn is the first turn only. Dots below the fourth row are Spec-Bench families for the 1.5B target; the 3B row pools the 240 held-out items.](figures/workloads.svg)

## Does a cheap policy find the working region?

For a counterfactual routing check we split Spec-Bench into the prespecified 40 calibration and 40 test items per family. From the 240 calibration pairs, a static rule picks the arm with the lower total elapsed time, and a two-leaf rule minimizes the same quantity over cuts on **input-token count alone**. The cheap rule learns to {rule}, the same choice as the static rule ({arm(static["short"])}), and it needs no task label, answer length or future acceptance at evaluation. We then sum the actual isolated-request times of the chosen arms on the held-out items. This scores a routing decision on measured potential outcomes; it does not run a mixed-policy server and says nothing about switching overhead or queue tails.

| Rule | Spec-Bench test rate vs AR | Draft chosen (/240) | NQ rate vs AR | Draft chosen (/100) |
|---|---:|---:|---:|---:|
''' + ''.join(
        f"| {label} | {b[key]['request_rate_relative_to_ar']:.3f}× | {b[key]['spec_choices']} | {n[key]['request_rate_relative_to_ar']:.3f}× | {n[key]['spec_choices']} |\n"
        for key, label in [('ar', 'Always AR'), ('spec', 'Always draft'), ('calibrated_static', 'Calibration-static'),
                           ('prompt_stump', 'Prompt split'), ('hindsight_min', 'Per-pair hindsight')]) + f'''
: Offline selection over paired measurements. Hindsight reads both elapsed times, so it benefits from timing noise and is not deployable.

The informative part is the size of the gap. On this deployment hindsight can improve on "always AR" by only {100 * (b["hindsight_min"]["request_rate_relative_to_ar"] - 1):.2f}% on Spec-Bench and nothing at all on NQ, and the calibration-static rule captures all of it. When speculation is broadly sub-parity the arm-selection problem degenerates to arm rejection, and a single signed decision is enough. That is a weaker achievement than a controller, and we report it as such: the earlier L4 analysis had real room between static and hindsight, and this deployment does not.

## A stronger baseline for the batch axis

A reviewer's natural objection to the calibrated model is that a few fitted constants would do as well. We tested that directly on the L4 batch data. Separately for the AR and drafting arms, and separately per prompt mix, we fit $T(B)=a+bB$ by ordinary least squares on exactly the cells the analytic model uses, $B\\in\\{{1,4,16\\}}$, and predict speedup as the ratio of fitted times. On the eight excluded cells the affine fit reaches **{100 * reg["empirical"]["mape"]:.2f}%** MAPE against **{100 * reg["analytic"]["mape"]:.2f}%** for the analytic model, and both get every sign right. The analytic model is not more accurate on this grid; it is more *transferable*, because the affine fit must be refitted for each mix and cannot answer a query about an unseen model size or draft length. We report the comparison as a negative result for the stronger claim, and the paper's defensible position is the narrower one: the operator decomposition organizes several axes coherently, and its accuracy advantage is not established at the batch level.

![L4 held-out batch sizes, heterogeneous prompt mix. Predictions come from the calibration grid; segments connect points and are not a model.](figures/batch.svg)
'''


def _m1_heldout():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'code'))
    from paper_figures import heldout_m1
    return heldout_m1()['request_speedup']


if __name__ == '__main__':
    (PAPER / 'measured-results.md').write_text(section())
    print('wrote paper/measured-results.md')

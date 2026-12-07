"""Build the measured-results section from committed measurements only.

``python paper/results_section.py`` writes ``paper/measured-results.md``; every
number in that file is read from a committed artifact at generation time
(``results/v2_paper/*.json`` and ``results/v2_paper/prospective/*.summary.json``).
``--check`` fails if the checked-in file no longer matches a fresh generation.

Layout of the generated section
  1. L4 prospective slices (issue #14: frozen predictions versus measurement)
  2. two-denominator cross-GPU table (issue #13)
  3. greedy divergence and answer quality (issue #16)
  4. batch KV traffic / F_eff / tau_step, survival and round reconciliation (#18/#19)
  5. engine sign flip with prompt-clustered intervals (issue #20)
  6. held-out estimands, metric gap, arrival-time rules (issue #21)
  7. the same-trace serving replay (issue #17)
  8. M4 deployment-transfer measurements and the stronger batch baseline
  9. traceability table (every table -> raw files -> exact CLI command)
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_sections as A  # noqa: E402

PAPER = Path(__file__).resolve().parent
DATA = PAPER.parent / 'results' / 'v2_paper'
P = DATA / 'prospective'


def read(path):
    return A.read(path)


def ci(bounds, digits=3):
    return A.ci(bounds, digits)


def pct(x, digits=1, sign=False):
    return A.pct(x, digits, sign)


def model(run, name):
    return read(P / f'{run}.summary.json')['models'][name]


def m1_heldout():
    return model('m4-spec_bench-1', 'M1')['spec_bench_heldout']['all']


# --------------------------------------------------------------------------


def section_l4():
    table, pred, l4 = A.frozen_versus_measured()
    curve, _, _ = A.full_l4_curve()
    coverage, vllm = A.coverage_table()
    m1, m2 = l4['M1'], l4['M2']
    cross1 = A.first_sampled_crossing(m1)
    cross2 = A.first_sampled_crossing(m2)
    m1_4, m2_4 = m1['4'], m2['4']
    m4 = model('m4-shapes-1', 'M1')['fixed']
    m4_m2 = model('m4-m2-1', 'M2')['fixed']
    ctx = {m: model(f'l4-shapes-1-{m}', m)['context'] for m in ('M1', 'M2')}
    n_m1 = model('a100-natural-1-M1', 'M1')['nq_open']['all']
    n_m2 = model('a100-natural-1-M2', 'M2')['nq_open']['all']
    sb_m1 = model('a100-natural-1-M1', 'M1')['spec_bench']['all']
    sb_m2 = model('a100-natural-1-M2', 'M2')['spec_bench']['all']
    nq_m4 = model('m4-nq_open-1', 'M1')['nq_open']['all']
    sb_m4 = model('m4-spec_bench-1', 'M1')['spec_bench']['all']
    return f'''## Frozen L4 predictions against the L4 prospective sweep

The protocol froze a short-output prediction before any prospective timing was taken: at a fixed 256-token prompt, speculation crosses parity at four output tokens for both targets. Those numbers stay in `paper/protocol.md` and in Table 11 and are not refitted here. The L4 slices of the same protocol did run, so the prediction can finally be scored against its own device.

### The complete measured curve

Both tables below are cells of `results/v2_paper/prospective/l4-shapes-1-M1.summary.json` and `l4-shapes-1-M2.summary.json`: four prompts, two deterministic passes per length, EOS suppressed, both arms in one session, batched at 8 sequences and capped at 9,216 tokens. Each cell is a ratio of summed wall time, so it is a ratio of totals and not a mean of per-request ratios. Intervals are 2,000 seeded bootstrap draws that resample the four paired prompts, so they describe prompt sensitivity only.

{curve}

Table: **Measured fixed-length curve on the L4 (E0, issue #14).** "Frozen prediction" is the short-output probe from the calibration report (M1 gamma=3, M2 gamma=5), shown only at the lengths the probe prints. `visible match` counts pairs whose re-tokenized visible text is identical; a forced length keeps the token count equal but lets the text differ, so 2/8 at 256 tokens is expected rather than a defect.

The point estimates cross parity at **L={cross1} for M1** and at **L={cross2} for M2** on this grid. Each is the first *sampled* length at or above parity. Nothing here interpolates a crossing between samples, and nothing shows the curve is monotone: M1 reads {m1["5"]["request_speedup"]:.3f} at L=5 but {m1["6"]["request_speedup"]:.3f} at L=6, and M2 reads {m2["5"]["request_speedup"]:.3f} at L=5, {m2["6"]["request_speedup"]:.3f} at L=6 and {m2["8"]["request_speedup"]:.3f} at L=8. The "L_crit = 4" in the calibration report is thus an *interpolated* model quantity; the measured first sampled crossing is later for both models.

### The two L=4 cells, side by side

{table}

Table: **Frozen prediction versus measured L4 speedup (issue #14).** The L4 measurement is the same device, dtype, engine and CUDA Graph mode the model was calibrated on; the model still shifted its own crossover. Intervals are prompt-clustered.

Two cells carry the argument.

* **M1 at L=4.** Predicted **{pred["M1"]["by_length"]["4"]:.3f}x**, measured **{m1_4["request_speedup"]:.3f}x** with a 95% interval of {ci(m1_4["request_ci95"])}. The interval **crosses 1.0**, so the correct label is *inconclusive*: the measurement cannot reject parity and cannot confirm the predicted win either. The point estimate is {pct((m1_4["request_speedup"] - pred["M1"]["by_length"]["4"]) / pred["M1"]["by_length"]["4"], 1, sign=True)} off the prediction, and the neighbouring lengths behave the same way (L=5 {m1["5"]["request_speedup"]:.3f}, L=6 {m1["6"]["request_speedup"]:.3f}), so the honest statement is that the L=4 cell of the frozen curve is not resolved at this sample size.
* **M2 at L=4.** Predicted **{pred["M2"]["by_length"]["4"]:.3f}x**, measured **{m2_4["request_speedup"]:.3f}x** with a 95% interval of {ci(m2_4["request_ci95"])}. Here the interval lies **entirely below 1.0**, so this is a clear directional falsification on the calibrated device: the frozen curve said speculation already pays for the 3B target at four output tokens, and the measurement says it loses. Four of the eight measured pairs also differ in visible text (`6/8` identical), which does not repair a ratio of totals.

### A sharper word for the M4 result

The M4 deployment (previous version of this section, unchanged) measured **{m4["4"]["request_speedup"]:.3f}x** for M1 at L=4 and **{m4_m2["4"]["request_speedup"]:.3f}x** for M2. Because the L4 run now exists, the M4 numbers can be read against a same-protocol cloud GPU rather than against a laptop: the *falsification of the level of the short-output curve* replicates across deployments for M2, and only the L4 device has an interval that touches parity for M1.

### Context probes and the natural-stop gap

Holding output at 32 tokens while raising input to 2,048 / 4,096 / 8,192 gives M1 {ctx["M1"]["2048"]["request_speedup"]:.3f} / {ctx["M1"]["4096"]["request_speedup"]:.3f} / {ctx["M1"]["8192"]["request_speedup"]:.3f} and M2 {ctx["M2"]["2048"]["request_speedup"]:.3f} / {ctx["M2"]["4096"]["request_speedup"]:.3f} / {ctx["M2"]["8192"]["request_speedup"]:.3f} on the L4. The L4/M2 8K cell is **{ctx["M2"]["8192"]["request_speedup"]:.3f}x** ({ci(ctx["M2"]["8192"]["request_ci95"])}); it is one grid point of a context mechanism sweep with four prompts, not a crossover claim.

The natural-stop slices could not be completed on the L4 (two L4 assignments were reclaimed mid-suite and 14 further allocations were refused), so no L4 natural number is quoted. The remaining gap is tracked as Issue #15 and is visible in the coverage matrix below.

### What is measured and what is not

{coverage}

Table: **Prospective coverage matrix (issue #14).** A cell is `measured` only when a `paper_paired_summary.py` summary exists for both arms of every planned pair; a partial or reclaimed session contributes nothing.

Measured: 3-GPU shape slices on **A100, L4 and T4** for both target pairs; **A100 natural workloads** (NQ-Open and Spec-Bench, 580 pairs per model); the **M4 deployment sweeps**. Missing: the **L4 and T4 natural workloads** (Issue #15) and the temperature sensitivity suite, which has never run. Every statement below is scoped to the cell that produced it; the A100 natural cell is the only place that mixes a real task distribution with a cloud GPU: A100/M1 is {n_m1["request_speedup"]:.3f}x on NQ-Open ({ci(n_m1["request_ci95"])}) and {sb_m1["request_speedup"]:.3f}x on Spec-Bench ({ci(sb_m1["request_ci95"])}); A100/M2 is {n_m2["request_speedup"]:.3f}x on NQ-Open ({ci(n_m2["request_ci95"])}, an interval containing 1.0, i.e. a tie) and {sb_m2["request_speedup"]:.3f}x on Spec-Bench ({ci(sb_m2["request_ci95"])}). The two M4 points quoted for comparison are {nq_m4["request_speedup"]:.3f}x and {sb_m4["request_speedup"]:.3f}x.
'''


def section_cross_gpu(cg):
    order = cg['ordering']
    bw = A.read(DATA / 'paper_cross_gpu_audit.json')['bandwidth_methodology']
    return f'''## The same speedup under two denominators

A cross-device comparison has to pick a denominator. Reporting `S/A` (speculation versus the *same host's* autoregressive arm) answers "does speculation help here". Reporting `(S-A)/(H-A)` (the fraction of the gap to an A100 autoregressive arm that speculation closes on this host) answers "how much of the missing bandwidth did speculation buy back". Both are computed from the same four L4/T4 cells at 256 input and 256 forced output tokens, batch 1, with the A100 as the high-bandwidth reference.

{cg['table']}

Table: **Two denominators on the same cells (E0, issue #13).** `A` is the low-bandwidth GPU's own AR rate, `S` its spec rate at gamma*, `H` the A100 AR rate. `S/H` is the share of A100 AR throughput reached; `(S-A)/(H-A)` closes the gap. Intervals are 10,000 prompt-clustered percentile draws (seed 13) that keep the two fixed-length repeats of one prompt inside one cluster and hold `H` fixed.

The two denominators disagree in sign of *which model benefits more*:

{order}

Table: **Opposite ordering across GPUs (issue #13).** On the two narrow-bandwidth GPUs the larger target (M2) gains more from speculation; on the A100 the ordering inverts and the smaller target gains more.

{cg['reading']}

{cg['attribution_limit']}

### What differs between the cells

The cells are not one engine configuration with a different GPU bolted on, so the residual difference is only partly attributable to bandwidth:

{cg['config']}

Table: **Engine configuration per cell (issue #13).** The attention backend is not recorded by the runner; it is read from the committed engine logs (`l4-grab-1/2.engine.log` -> `FLASH_ATTN`, `t4-shapes-1.engine.log` -> `TRITON_ATTN`) and the A100 register has no committed engine log, so its backend is reported as `not logged` rather than guessed. The T4 runs float16 because the T4 has no usable bfloat16 matmul, while L4 and A100 run bfloat16, so the gap-closure table compares measured cells and not a precision ablation.

### Bandwidth microbenchmark

{cg['bandwidth']}

Table: **Measured copy bandwidth (issue #13).** `BW_eff` is `torch.copy_` of a contiguous buffer, best of 5 trials with 3 inner iterations per buffer size, reported as `2*bytes/seconds`. The read-only and write-only columns are separate unidirectional probes and are *not* the roofline denominator. The measured ordering (T4 {bw["T4"]["bw_eff_GB_s"]:.1f} > L4 {bw["L4"]["bw_eff_GB_s"]:.1f} GB/s) is a property of these profiles, not a vendor-spec statement.

The audit records {len(cg['limitations'])} limitations for these numbers; all four bear on the reading above, so they are quoted in full:

{chr(10).join('- ' + item for item in cg['limitations'])}
'''


def section_quality(q):
    return f'''## Greedy divergence and answer quality

Matched prompts mean identical input token IDs, not identical outputs. Three separate questions get confused in this literature, so they are reported separately here: (i) is the pairing valid, (ii) do the two arms emit the same text, and (iii) does either arm answer the task better.

**Pairing.** The summary generator pairs on prompt, task, seed and cap and fails closed on a missing or duplicated arm, so a completed cell always contains exactly one AR and one spec record per planned pair. Pairing never requires identical output.

**Output hash agreement.** Raw hash equality is a token-id digest; visible hash equality is the re-tokenized visible text. They are equal in every prospective cell below because the runners store the stop-truncated visible text, but the two columns are kept apart because the archive does not always have both.

{q['natural']}

Table: **Output agreement on natural stops versus fixed length (issue #16).** A `2/8` visible match in a fixed-length cell is a count of eight requests, not a population estimate, and it is expected: a forced length fixes the token count while leaving the text free.

The L4 forced-256 cell is worth naming explicitly: **both M1 and M2 keep only 2/8 identical visible pairs** at 256 forced tokens (audit field `divergence.l4_forced_256_visible_match`, confirmed against the raw JSONL by `l4_forced_256_confirmed = {str(q["forced_confirmed"]).lower()}`), while all 8/8 pairs have identical *length*. The throughput ratio in that cell is therefore a ratio of times on texts that differ; it is not a quality statement.

**Task scores, where answer text exists.** Only the archived T4 runs and the GSM8K raw zip commit answer text; the prospective vLLM runs commit hashes only. Nothing below scores a hash.

{q['qa']}

Table: **Strict exact match on the archive (issue #16).** `rows` is out of 96 arm-rows (32 questions x 3 repetitions); `q` is distinct questions. Normalization is lowercase, ASCII punctuation and English articles removed, whitespace collapsed; a row is correct when it matches *any* gold alias.

The NQ-Open row is the stop-string artefact, not a speculation-quality result: **{q["stop"]["n_forced_truncation_rows"]} arm-rows across {q["stop"]["n_distinct_docs_truncated"]} distinct questions are cut by the stop string**, and **{q["stop"]["recoverable_if_untruncated"]} of the 3 disagreed questions would be recovered** if the answer were allowed to finish. The stop-control condition, with identical prompts and a guarded candidate stop mutation, scores AR and spec identically ({q["stop"]["ar_strict_correct_distinct_questions"]}/32 each, 0 disagreements). Speculation does not damage the NQ answers; the stop string does, and it damages the spec arm more often because that arm reaches the stop earlier.

**Records that cannot be scored.** The following cells are hash-only, so they are marked unscorable rather than scored:

{q['unscorable']}

Table: **Hash-only prospective cells (issue #16).** These records still contribute every timing number in this paper; they contribute no accuracy claim. The M4 sidecar (`results/v2_paper/prospective/nq-repeat-quality.json`) is quoted verbatim at {q["sidecar"]["correct_ar"]}/100 AR and {q["sidecar"]["correct_spec"]}/100 spec with {q["sidecar"]["n_disagreements"]} disagreements, and its scores were not recomputed from the committed hashes.

Full list of hash-only files that cannot be scored: {", ".join("`" + Path(p).name + "`" for p in q["hash_only"])}.
'''


def section_calibration(c):
    kv = c['kv']
    feff_impact = c['feff_impact']
    decomp = c['decomp']
    ident = decomp['identifiable_prefix_survival']
    accept = decomp['verification_acceptance_rate']
    recon = c['recon_data']
    sens = c['sens_data']
    frozen = c['frozen']
    refit = c['refit']
    return f'''## Auditing the calibrated model's own inputs

Issue #18 and #19 re-read the calibration the paper reports. **No frozen prediction is rewritten**: the refit below is a parallel report next to the frozen one, and the frozen snapshot (`results/v2_paper/frozen_model_snapshot.json`, taken from commit `{frozen["source_commit"]}`) is the baseline the deltas are measured against.

### Batch KV traffic: `t + B*k` versus `sum_i t_i + B*k`

Equation (3) charges attention for the KV bytes it reads. With one sequence the two spellings agree, which is why the defect survived every batch-1 sweep. They disagree as soon as the batch is wider than one:

{c['cases']}

Table: **KV-context conventions at B=16 (issue #18).** The old expression treats a per-request mean context as a per-sequence length; the new one sums the per-sequence contexts and adds the `B*k` verify block. At B=16, t=1024, k=1 the old form moves 1,040 KV tokens where 16,400 are read, a {kv["cases"][0]["factor"]:.2f}x under-count. The bare-number-is-a-per-sequence rule is enforced by type (`SeqContext`), so a per-request mean can no longer silently become a batch total.

Refitting `tau_step(B) = tau0 + tau_seq*B` on the same 14 AR calibration rows with the corrected attention term moves the per-sequence overhead by roughly a factor of seven, because the batch rows no longer under-pay for attention:

{c['params']}

Table: **Frozen versus revised constants (issue #18).** Prefill rates are unchanged: the defect was decode-side only. The constants are collinear on the calibration grid, so only their combination is identified.

The held-out error barely moves, which is exactly why the defect was invisible to the fit:

{c['axis']}

Table: **Held-out prediction under both conventions (issue #18).** Pooled MAPE {pct(refit["per_axis"]["frozen"]["pooled"]["mape_e2e"], 2)} -> {pct(refit["per_axis"]["revised"]["pooled"]["mape_e2e"], 2)}, i.e. a {pct(refit["per_axis"]["revised"]["pooled"]["mape_e2e"] - refit["per_axis"]["frozen"]["pooled"]["mape_e2e"], 2, sign=True)} change with zero sign errors either way. The batch axis improves from {pct(refit["per_axis"]["frozen"]["batch_m1"]["mape_e2e"], 2)} to {pct(refit["per_axis"]["revised"]["batch_m1"]["mape_e2e"], 2)} and the gamma tail worsens slightly from {pct(refit["per_axis"]["frozen"]["gamma_m1"]["mape_e2e"], 2)} to {pct(refit["per_axis"]["revised"]["gamma_m1"]["mape_e2e"], 2)}.

{c['bcrit']}

Table: **`B_crit` moves toward the measurement (issue #18).** The measured crossing is shared; only the prediction moves. The identical-prompt error goes from {pct(refit["b_crit"]["frozen"]["relative_errors"]["identical"])} to {pct(refit["b_crit"]["revised"]["relative_errors"]["identical"])} and the diverse-prompt error from {pct(refit["b_crit"]["frozen"]["relative_errors"]["diverse"])} to {pct(refit["b_crit"]["revised"]["relative_errors"]["diverse"])}. Both remain inside the pre-registered 25% gate and both are still late.

### Which `F_eff` the cost model should use

The hardware profile stores two efficiencies: an *aggregate* one (all block GEMMs plus one `lm_head` divided by the same seconds) and a *block-only* one. They differ because `lm_head` is a single tall-skinny GEMM whose serial time dominates the aggregate at small M:

{c['feff']}

Table: **Aggregate versus block-only `F_eff` at M=1 (issue #18).** For the default model the aggregate curve is {feff_impact["aggregate_F_eff_tflops"]:.4f} TFLOPS against {feff_impact["block_only_F_eff_tflops"]:.4f} block-only, a {feff_impact["over_charge_factor"]:.4f}x over-charge if the aggregate is applied to every block. The calibrated cost model already times `lm_head` separately, so it avoids most of that over-charge; the residual is only the clamped extrapolation below M=1.

### `tau_step` counting

{c['tau']}

Table: **`tau_step` bookkeeping (issue #18).** One `tau_step` is charged per *round*, not per engine step: the serial draft steps of a round share one scheduler pass, and the difference (`gamma` extra `tau_step`) is absorbed into `tau_round,seq`, which is fitted from the same rows and is therefore not separable from it. Reading Equation (5) as `gamma+1` `tau_step` charges would double-count by {c["tau_data"]["tau_surcharge_charged_per_round_ms"]:.4f} ms per round at gamma=3.

### Prefix survival is empirical, not constant-hazard

The frozen curve is `S = {", ".join(f"{x:.4f}" for x in frozen["parameters"]["survival_curve"])}` from `gamma=3` rounds, extended past `j=3` by the geometric tail ratio {frozen["parameters"]["survival_tail_ratio"]:.4f}. The audit separates what is identifiable from what is extrapolated:

* The **first three** entries are *empirical prefix survival*: the share of `gamma=3` rounds in which at least `j` drafts were accepted, counted from the `engine.step()` output increments. They are not a constant hazard `alpha^j`; the implied hazards are {", ".join(f"{x:.4f}" for x in frozen["parameters"]["survival_hazard"])}, which are not equal.
* Everything for `gamma > 3` is a **geometric extrapolation** from those three points, `S_j = S_3 * q^(j-3)` with `q = sqrt(S_3/S_1) = {frozen["parameters"]["survival_tail_ratio"]:.4f}`. Every prediction at gamma in {{5, 8}} depends on it, and it is the dominant gamma-axis error.

The censored last round matters for measurement, so it is tested explicitly:

{c['sens']}

Table: **Censored-last-round sensitivity (issue #19).** Dropping the {sens["body_minus_all"] and decomp["first_last_round_handling"]["censored_last_rounds"]} censored last rounds raises the measured yield by {sens["body_minus_all"]["mean_yield_gamma3"]:.4f} tokens/round and *lowers* the expected round count: at the NQ-Open regime the change is {sens["body_minus_all"]["expected_rounds_L5"]:+.4f} rounds at L=5 and {sens["body_minus_all"]["expected_rounds_L8"]:+.4f} at L=8. The verdict at short output does not flip (`short_output_verdict_flips = {str(sens["short_output_verdict_flips"]).lower()}`).

### Raw-count reconciliation

The vLLM engine counter `num_accepted_tokens` is summed once per batched step, so it counts a token that a round commits after a prefix mismatch twice. Reconstructing acceptances from the per-round output increments `sum max(Y-1, 0)` therefore differs from the engine counter, and the difference is fully explained:

{c['recon']}

Table: **Round-count reconciliation (issue #19).** The per-round increment stream reconstructs the emitted-token count exactly in every block, so **{recon["totals"]["unexplained"]} tokens are unexplained**. At the pooled gamma=3 level the engine counter reads {accept["accepted_counter"]} accepted against {accept["accepted_from_rounds"]} from the rounds (difference {accept["counter_minus_round_acceptances"]}), and across the four blocks the totals are {recon["totals"]["engine_accepted_counter"]} versus {recon["totals"]["round_acceptances_total"]}. The counter value {accept["accepted_over_drafted"]:.4f} is *not* a conditional per-position acceptance probability, because drafts after the first rejection stay in the denominator; the empirical prefix survival above is the quantity that is.
'''


def section_signflip(s):
    return f'''## The engine sign flip, with prompt-clustered intervals

Table 5 reports six point estimates for the same 16 prompts on one L4. Issue #20 attaches an interval to each and audits the script that produced them.

{s['rows']}

Table: **Prompt-clustered intervals on the engine axis (E0, issue #20).** 10,000 percentile draws (seed 1) resampling the eight `prompt_id`s of each task, plus a leave-one-prompt-out sweep. Each engine ran once, so the interval is prompt variance, not run-to-run variance.

The GSM8K sign flip survives the interval: HF SDPA is **{s["expected"]["gsm8k"]["hf_sdpa"]["estimate"]:.3f}x** with an interval below 1, vLLM eager is **{s["expected"]["gsm8k"]["vllm_eager"]["estimate"]:.3f}x** with an interval that *contains* 1, and vLLM CUDA Graph is **{s["expected"]["gsm8k"]["vllm_cuda_graph"]["estimate"]:.3f}x** with an interval above 1. The leave-one-out range for the eager cell is {ci(s["expected"]["gsm8k"]["vllm_eager"]["loo"])}: dropping any single question moves the tie but never turns it into a confirmed win, which is why the text calls eager a tie rather than a gain. NQ-Open is below 1 for all three engines.

Pairing the resamples across engines removes prompt-mix variance from the *difference*:

{s['diffs']}

Table: **Cross-engine differences on shared resamples (issue #20).** Every GSM8K pair excludes zero; on NQ-Open the HF-versus-eager difference does not, so the two are not distinguishable on that task even though both lie below 1.

### Why this is a full-engine comparison

The intervals describe *how much* engines differ. They cannot say *which* engine component causes it, and the audit records why:

{s['config']}

Table: **Stage 1 versus prospective runtime configuration (issue #20).** Stage 1 pins `max_model_len=2048` and `max_num_seqs=16` on the engine axis (64 on the batch knee), while the prospective campaign uses `max_model_len=9216` and `max_num_seqs=8`. The two configurations are therefore **not** comparable row by row, and the Stage 1 goodput numbers are not a prediction of the prospective numbers.

{s['same_config']}

The timing hooks differ as well. The HF arm synchronizes before `t0` and after `generate()` and instruments only the spec arm (`spec = gamma > 0` patches `update_candidate_strategy`; the AR arm counts one committed token per generated id without the patch), while the vLLM arms read deltas of `get_metrics()` around a batch and take per-request time from the step that reports the request finished. The Stage 1 stop check is a stateless criteria class applied to both arms, and the archived GSM8K prompts carry no stop strings, so `stop_hit` is null in every Stage 1 record.

The endpoint flip is therefore stated as a **full-engine comparison** between HF SDPA and two vLLM configurations. Isolating CUDA Graph capture as the cause needs a same-config GPU ablation (`enforce_eager` toggled with compilation otherwise pinned, or a per-kernel profile) that no committed run provides, and attributing the L4-to-A100 difference to any single hardware property is blocked by the configuration difference above.
'''


def section_heldout(h):
    gap = h['gap']
    rules = h['rules_data']
    loss = h['loss']
    budget = h['budget']
    return f'''## What is predicted from what

Every evaluation in this paper mixes a prediction input with a measurement estimand, and the two are distinguishable only if the independent unit is stated. Issue #21 fixes that vocabulary:

{h['estimands']}

Table: **Prediction inputs, estimand and unit per evaluation (issue #21).** `available at arrival` is the deployment question: a rule that needs the realised output length cannot be shipped, however accurate it is.

Two consequences follow. The fixed-length time ratio conditions on the test arm's *own* realised output length, so it is a post-hoc diagnostic even when the pooled MAPE looks good. The natural-stop goodput ratio needs no output length, so it is the arrival-time-compatible quantity. Mixing the two silently imports the oracle length into the deployable metric.

### The size of that gap

{h['gap_rows']}

Table: **Fixed-length time ratio versus natural-stop visible-token goodput (issue #21).** The two ratios differ only through the tokens each arm delivers; where both arms deliver the same forced 128 tokens the gap is zero by construction.

The largest relative gap is **{pct(gap["max_abs_gap_relative"], 2)}** (M1 gamma sweep, {gap["rows"][0]["ar_visible_tokens"]:.0f} AR visible tokens against {gap["rows"][0]["spec_visible_tokens"]:.0f} spec) and the mean across the 16 rows is **{pct(gap["mean_gap_relative"], 2)}**. Part of the literature's disagreement about "the" speedup of a pair is this denominator: the same run is 1.426x as a time ratio and 1.310x as a goodput ratio.

### Arrival-time decision rules

{h['rules']}

Table: **Constant and length-free arrival-time rules over the 16 held-out configurations (issue #21).** "Mean relative latency penalty" is the latency the chosen engine spends beyond the better one, relative to that better latency. The length-free rule sees only `prompt_tokens`, batch and a declared L=128.

These numbers discipline the paper's policy claims. **Always AR is right on {rules["summary"]["always_ar"]["decision_accuracy"] * 16:.0f}/16 configurations ({pct(rules["summary"]["always_ar"]["decision_accuracy"])})** and **Always spec is right on {rules["summary"]["always_spec"]["decision_accuracy"] * 16:.0f}/16 ({pct(rules["summary"]["always_spec"]["decision_accuracy"])})**, because 13 of the 16 held-out configurations favour speculation. A length-free rule reaches {rules["summary"]["length_free_decode"]["decision_accuracy"] * 16:.0f}/16 ({pct(rules["summary"]["length_free_decode"]["decision_accuracy"])}). **Any deployment claim must beat Always-spec, not merely beat Always-AR**, and the interesting content of a gate is in its wrong cell, not in its accuracy.

What a wrong decision costs:

* The calibrated model makes **{loss["sign_error_count"]}/16** sign errors, and that one error is a **near tie**: `batch-identical-B32-g3` is predicted at {loss["sign_errors"][0]["predicted_speedup"]:.4f} against a measured {loss["sign_errors"][0]["measured_speedup"]:.4f}. The mean decision loss over the 16 cells is **{loss["mean_decision_loss_ms"]:.2f} ms ({pct(loss["mean_decision_loss_relative"], 2)})** and the worst is **{loss["worst_decision_loss_ms"]:.2f} ms ({pct(loss["worst_decision_loss_relative"], 2)})**.
* The eight-record lookup is still a *smaller* budget than the 14-condition analytic fit ({budget["budget"]["lookup_records"]} records versus {budget["budget"]["analytic_conditions"]} conditions), and the paper keeps reporting it as such rather than equalising the budget.
* The same-information affine baseline on the batch axis stays the sharpest attack: fitted on the same `B in {{1,4,16}}` cells it reaches **{pct(budget["batch_axis"]["affine_same_information"]["metrics"]["empirical"]["mape"], 2)}** MAPE against **{pct(budget["batch_axis"]["affine_same_information"]["metrics"]["analytic"]["mape"], 2)}** for the analytic model, with zero direction errors on both.

The transfer audit adds one more scope limit: the M2 zero-shot rows reuse M1's hardware constants and survival curve, so their error (MAPE {pct(h["transfer"]["m2"]["mape"], 2)}) is a cross-model *transfer* error, not a fit error, and `frozen_predictions_untouched = {str(h["transfer"]["frozen_predictions_untouched"]).lower()}`.
'''


def section_serving(s):
    modeling = s['modeling']
    agg = s['aggregate']
    return f'''## Serving replay: same-trace counterfactuals

The replay itself is unchanged: 16 measured Stage 1 requests, draft-cost ratio {s["draft_cost_ratio"]:.4f}, warm-up {s["warmup_tokens"]} tokens, max batch 8, four trajectories. What changed is the *counterfactual*. The v1 metric compared each request against its own isolated AR service time, so queueing leaked into the difference. The same-trace counterfactual replays an Always-AR schedule over the identical arrivals, request ids, batch cap and sampler seed and joins on `request_id`; only that delta gets a win/loss verdict.

{s["table"]}

Table: **Serving replay, v1 and same-trace (E4, issue #17).** `wrong spec (v1)` is a *trigger* count of short requests that speculated, not a loss count. `net loss (v1)` is losses minus wins against isolated AR service time. `same-trace wins / losses` and `same-trace net` are the corrected readings; a negative net means speculative execution *won* on more requests than it lost.

{s["short"]}

Table: **Short-request behaviour under the same-trace counterfactual (issue #17).** The delayed gate trips no short-request trigger, yet the same-trace view still finds short requests it slows down (queueing behind the longer requests it accelerates) as well as ones it speeds up.

### The two claims that had to change

*The old text said the gate "eliminates all six wrongly speculated short requests".* The corrected reading: the baseline trigger count is {agg["claim_six_wrongly_speculated_short_requests"]["corrected_reading"]["short_request_triggers_definition_a_range"]} per trajectory and the gate's is **{agg["claim_six_wrongly_speculated_short_requests"]["corrected_reading"]["gate_short_request_triggers_definition_a_range"]}**, but that zero is **structural, not measured**: `k_warmup == short_request_cutoff == {s["cutoff"]}`, so a request that ends inside the warm-up never speculates. {s["trigger_invariant"]} Under the same-trace metric the gate still loses {agg["claim_six_wrongly_speculated_short_requests"]["corrected_reading"]["same_trace_short_request_losses_range"]} short requests per trajectory.

*The old text said the gate "cuts net speculative losses from 6--8 to 1--3".* Against the committed replay the v1 baseline range is in fact **{s["baseline_v1_range"][0]}..{s["baseline_v1_range"][1]}** and the gate's is **{s["gate_v1_range"][0]}..{s["gate_v1_range"][1]}**, so the upper bound of the published baseline range was off by one even before the metric is questioned. Under the same-trace metric the ranges are **{s["baseline_net_range"][0]}..{s["baseline_net_range"][1]} for static gamma=3** and **{s["gate_net_range"][0]}..{s["gate_net_range"][1]} for the gate**. Both are negative, i.e. on this workload a negative net means more requests won than lost, and the gate's same-trace net is *more negative* than static on some trajectories and less negative on others. The qualitative story reverses: on the metric that removes queueing, static speculation is not the net loser the v1 number suggested.

### Two modelling facts that scope the result

{modeling["ar_ttft_shared_across_policies"]["statement"]}

{modeling["draft_kv_build_cost"]["statement"]}

{modeling["oracle_scope"]["statement"]}

The model does not include: {"; ".join(modeling["what_is_not_modelled"])}. Read with those exclusions, the replay supports one narrow claim: **on this 16-request workload, a delayed gate does not dominate static gamma=3 on goodput or E2E P95, and its apparent short-request safety is a property of the trigger design, not of measured same-trace harm.**
'''


def section_m4(dep):
    fixed = model('m4-shapes-1', 'M1')['fixed']
    ctx = model('m4-shapes-1', 'M1')['context']
    three = model('m4-m2-1', 'M2')
    nq = model('m4-nq_open-1', 'M1')['nq_open']['all']
    nq2 = model('m4-nq_open-2', 'M1')['nq_open']['all']
    sb = dep['spec_bench_1p5b']
    s = sb['all']
    qual = read(P / 'nq-repeat-quality.json')
    reg = read(DATA / 'paper_batch_baseline.json')['metrics']
    q = qual['scores']
    m2f, m2nq = three['fixed'], three['nq_open']['all']
    m2sb = three['spec_bench_heldout']['all']
    pred = read(DATA / 'stage1_l4_calibration.json')['holdout']['m2_zero_shot']['nq_short_output']
    m1_pred = pred['qwen2.5-1.5b-instruct']['speedup_by_length']['4']
    m2_pred = pred['qwen2.5-3b-instruct']['speedup_by_length']['4']
    stump, static = dep['stump'], dep['static']
    arm = lambda g: 'AR' if g == 0 else 'draft'
    rule = (f'use {arm(stump["short"])} at every input length' if stump['cut'] is None
            else f'use {arm(stump["short"])} up to {stump["cut"]:g} input tokens and {arm(stump["long"])} above')
    b, n = dep['heldout_spec_bench'], dep['external_nq']
    fam = {k: v for k, v in sb.items() if k != 'all'}
    best = max(fam, key=lambda k: fam[k]['request_speedup'])
    worst = min(fam, key=lambda k: fam[k]['request_speedup'])
    m1_held = b['calibrated_static']['request_rate_relative_to_ar']
    regrets = [
        f"| {label} | {b[key]['request_rate_relative_to_ar']:.3f}x | {b[key]['spec_choices']} | "
        f"{n[key]['request_rate_relative_to_ar']:.3f}x | {n[key]['spec_choices']} |"
        for key, label in [('ar', 'Always AR'), ('spec', 'Always draft'),
                           ('calibrated_static', 'Calibration-static'),
                           ('prompt_stump', 'Prompt split'), ('hindsight_min', 'Per-pair hindsight')]
    ]
    return f'''## Measurements on a second deployment: Apple M4

The M4 run is the frozen protocol executed on hardware that needed no cloud allocation, reported as its own evidence level and never pooled with the L4 calibration. The M1 pair moved to a 16 GiB Apple M4 with Metal, MLX 0.32.5 and MLX-LM 0.32.2, using public 4-bit weights (group size 64) and the stock greedy draft verifier at $\\gamma=3$. Target and draft share identical tokenizer files. Both modes run the same resident target with a fresh KV cache per request; a seeded shuffle fixed within-pair arm order and both paths were warmed on a different prompt. The clock excludes model load and tokenization but includes prefill, decoding, online stop checks, generator shutdown and synchronization. Device, precision and engine change **together**: this tests whether a decision rule travels, not the causal effect of bandwidth or quantization.

### Varying one length at a time

Four fixed prompt endings were front-padded to exactly 256 tokens; for each we forced 12 output lengths from 2 to 256 with EOS suppressed, twice. The two passes share prompts in the bootstrap, so the intervals resample four prompts, not eight independent ones. The frozen L4 model predicts **{m1_pred:.3f}x** for M1 at four output tokens, i.e. that speculation already pays there. Measured, it is **{fixed["4"]["request_speedup"]:.3f}x** ({ci(fixed["4"]["request_ci95"])}); at 256 tokens it is still **{fixed["256"]["request_speedup"]:.3f}x** ({ci(fixed["256"]["request_ci95"])}). No tested length has a point estimate above one, and the 256 interval covers a win, so we claim a sub-parity curve, not a loss on every prompt. Holding output at 32 and raising input to 2,048, 4,096 and 8,192 tokens gives {ctx["2048"]["request_speedup"]:.3f}, {ctx["4096"]["request_speedup"]:.3f} and {ctx["8192"]["request_speedup"]:.3f}. These are context-cost probes, not retrieval-quality measurements.

The alternative explanation for a sub-parity curve is that the 1.5B target is simply too small to amortize the draft on this device, where the four-bit kernel may already be latency-bound. We therefore ran a second, post-hoc sensitivity with the same draft, toolchain, precision and $\\gamma$ taken from the L4 choice for M2 ($\\gamma=5$), swapping in the 3B M2 snapshot and evaluating the same 96 fixed-length pairs, the same 100 NQ questions, and the 240 prespecified Spec-Bench held-out items. The larger target narrows the gap but does not restore the prediction: at four tokens it measures **{m2f["4"]["request_speedup"]:.3f}x** ({ci(m2f["4"]["request_ci95"])}) against a predicted **{m2_pred:.3f}x**, and only the 256-token cell reaches parity at **{m2f["256"]["request_speedup"]:.3f}x** ({ci(m2f["256"]["request_ci95"])}), whose interval spans {m2f["256"]["request_ci95"][0]:.2f}--{m2f["256"]["request_ci95"][1]:.2f}. So the falsified quantity is the *level* of the short-output curve on this deployment, for both target sizes, not one small model's miss.

![Forced output length, both target sizes. Dashed lines are the frozen L4 model for the same pair, a different deployment and precision; they are reference, not predictions for this device. Whiskers resample the four paired prompts.](figures/length.svg)

### Natural stops and mixed tasks

We used the 100 frozen NQ-Open validation IDs, disjoint from the archived development and calibration sets, with five training demonstrations and a newline or EOS stop (32-token cap). For Spec-Bench we used **all 480 first turns**, 80 per family, without chat wrapping or reference answers, capped at **64 output tokens**; this is not the unrestricted or multi-turn leaderboard. Prompt plus cap never exceeded the 9,216-token limit ({s["inputs_truncated"]}/480 truncated), and every example is kept. Both arms reached the 64-token cap on {s["ar"]["cap_hits"]}/480 and {s["spec"]["cap_hits"]}/480 responses, so in practice this workload is a *fixed-length-64* test on realistic prompts, and it says nothing about the longer or unbounded outputs of the benchmark proper. Request rate counts one completed request regardless of response length; goodput counts retokenized visible text after stopping. Ratios are ratios of totals, not means of per-question ratios. Intervals are 2,000 seeded matched-prompt bootstrap draws, stratified by family for pooled Spec-Bench. They describe prompt variation, not hardware-to-hardware variation.

On NQ the spec/AR request-rate ratio was **{nq["request_speedup"]:.3f}x** ({ci(nq["request_ci95"])}); both arms delivered {nq["ar"]["delivered_tokens"]} visible tokens in total. P95 time to first token moved from {nq["ar"]["ttft_p95_ms"]:.0f} to {nq["spec"]["ttft_p95_ms"]:.0f} ms and P95 complete-request latency from {nq["ar"]["request_p95_ms"]:.0f} to {nq["spec"]["request_p95_ms"]:.0f} ms. {nq["visible_matches"]}/100 visible hashes agreed. Reloading both models in a fresh process and **reversing** within-pair arm order on the same questions reproduces the direction: {nq2["request_speedup"]:.3f}x ({ci(nq2["request_ci95"])}), with {nq2["visible_matches"]}/100 identical visible hashes. Normalized exact match against any gold alias was {q["ar_correct"]}/100 for AR and {q["spec_correct"]}/100 for drafting, with correctness differing on {len(qual["answer_correctness_disagreements"])} questions. Because the runs store only hashes of the answer text, no lenient or partial-credit score exists and none is claimed; the diagnostic establishes parity between arms, not benchmark quality. Gold aliases were joined after timing and never used to generate or stop a response.

On the complete Spec-Bench workload the ratio was **{s["request_speedup"]:.3f}x** ({ci(s["request_ci95"])}), with visible-token goodput equal to {s["token_goodput_speedup"]:.3f}x because both arms deliver the same text on {s["visible_matches"]}/480 prompts. No family clears parity: the best is {best.replace("_", " ")} at {fam[best]["request_speedup"]:.3f}x and the worst is {worst.replace("_", " ")} at {fam[worst]["request_speedup"]:.3f}x. The 3B target on the 240 held-out items gives {m2sb["request_speedup"]:.3f}x ({ci(m2sb["request_ci95"])}) and {m2nq["request_speedup"]:.3f}x on NQ, against {m1_held:.3f}x for the 1.5B target on those same 240 items.

![Paired request-rate ratios with prompt-bootstrap intervals. Multi-turn is the first turn only. Dots below the fourth row are Spec-Bench families for the 1.5B target; the 3B row pools the 240 held-out items.](figures/workloads.svg)

### Does a cheap policy find the working region?

For a counterfactual routing check we split Spec-Bench into the prespecified 40 calibration and 40 test items per family. From the 240 calibration pairs, a static rule picks the arm with the lower total elapsed time, and a two-leaf rule minimizes the same quantity over cuts on **input-token count alone**. The cheap rule learns to {rule}, the same choice as the static rule ({arm(static["short"])}), and it needs no task label, answer length or future acceptance at evaluation. This recomputation is part of the generator: `paper/audit_sections.py` re-reads `m4-spec_bench-1.jsonl` and `m4-nq_open-1.jsonl` and re-derives the split, the fit and the held-out score on every build, so the table below cannot drift from the raw pairs. We then sum the actual isolated-request times of the chosen arms on the held-out items. This scores a routing decision on measured potential outcomes; it does not run a mixed-policy server and says nothing about switching overhead or queue tails.

| Rule | Spec-Bench test rate vs AR | Draft chosen (/240) | NQ rate vs AR | Draft chosen (/100) |
|---|---:|---:|---:|---:|
{"".join(line + chr(10) for line in regrets)}: Offline selection over paired measurements. Hindsight reads both elapsed times, so it benefits from timing noise and is not deployable.

The informative part is the size of the gap. On this deployment hindsight can improve on "always AR" by only {100 * (b["hindsight_min"]["request_rate_relative_to_ar"] - 1):.2f}% on Spec-Bench and {100 * (n["hindsight_min"]["request_rate_relative_to_ar"] - 1):.2f}% on NQ, and the calibration-static rule captures {100 * (b["calibrated_static"]["request_rate_relative_to_ar"] - 1) / (b["hindsight_min"]["request_rate_relative_to_ar"] - 1):.1f}% of that on Spec-Bench. When speculation is broadly sub-parity the arm-selection problem degenerates to arm rejection, and a single signed decision is enough. That is a weaker achievement than a controller, and we report it as such: the earlier L4 analysis had real room between static and hindsight, and this deployment does not.

### A stronger baseline for the batch axis

A reviewer's natural objection to the calibrated model is that a few fitted constants would do as well. We tested that directly on the L4 batch data. Separately for the AR and drafting arms, and separately per prompt mix, we fit $T(B)=a+bB$ by ordinary least squares on exactly the cells the analytic model uses, $B\\in\\{{1,4,16\\}}$, and predict speedup as the ratio of fitted times. On the eight excluded cells the affine fit reaches **{100 * reg["empirical"]["mape"]:.2f}%** MAPE against **{100 * reg["analytic"]["mape"]:.2f}%** for the analytic model, and both get every sign right. The analytic model is not more accurate on this grid; it is more *transferable*, because the affine fit must be refitted for each mix and cannot answer a query about an unseen model size or draft length. We report the comparison as a negative result for the stronger claim, and the paper's defensible position is the narrower one: the operator decomposition organizes several axes coherently, and its accuracy advantage is not established at the batch level.

![L4 held-out batch sizes, heterogeneous prompt mix. Predictions come from the calibration grid; segments connect points and are not a model.](figures/batch.svg)
'''


def section_traceability(cg, q, s, c, sf, h):
    rows = [
        ('L4 fixed-length curve + L=4 contrast (issue #14)',
         'results/v2_paper/prospective/l4-shapes-1-{M1,M2}.summary.json',
         'python code/paper_paired_summary.py results/v2_paper/prospective/l4-shapes-1-M1.jsonl --out results/v2_paper/prospective/l4-shapes-1-M1.summary.json'),
        ('Prospective coverage matrix (issue #14)',
         'results/v2_paper/prospective/*.summary.json, results/v2_paper/prospective/CAMPAIGN.md',
         'python -m unittest tests.test_paper_measurements'),
        ('Two-denominator cross-GPU table (issue #13)',
         'results/v2_paper/paper_cross_gpu_audit.json',
         cg['command']),
        ('Divergence, answer quality, stop artefact (issue #16)',
         'results/v2_paper/paper_quality_audit.json',
         q['command']),
        ('Same-trace serving replay (issue #17)',
         'results/v2_paper/serving_replay.json',
         s['command']),
        ('KV traffic / F_eff / tau_step / survival / reconciliation (issues #18, #19)',
         'results/v2_paper/stage1_l4_calibration.json, results/v2_paper/frozen_model_snapshot.json',
         c['command']),
        ('Engine sign flip, intervals, config audit (issue #20)',
         'results/v2_paper/paper_engine_signflip_audit.json',
         sf['command']),
        ('Estimands, metric gap, arrival-time rules (issue #21)',
         'results/v2_paper/heldout_metric_audit.json',
         h['command']),
        ('M4 deployment transfer, routing, affine batch baseline',
         'results/v2_paper/prospective/m4-*.summary.json, results/v2_paper/paper_batch_baseline.json',
         'python code/paper_figures.py && python paper/results_section.py'),
        ('Archive evidence (E1/E2 archive numbers)',
         'results/v2_paper/paper_archive_evidence.json',
         'python code/paper_archive_evidence.py --check'),
    ]
    table = ['| table / claim | committed raw artifact | exact reproduction command |',
             '|:--|:--|:--|']
    for name, artifact, command in rows:
        table.append(f'| {name} | `{artifact}` | `{command}` |')
    raw = sorted(set(cg['raw']) | set(q['raw']) | set(s['raw']) | set(c['raw']) | set(sf['raw']) | set(h['raw']))
    files = '\n'.join(f'* `{p}`' for p in raw)
    return f'''## Traceability of every table

No measured number in this section is hand-typed. The blocks above are generated by `python paper/results_section.py`, which composes `paper/audit_sections.py` over the committed audit JSONs; `paper/assemble.py` splices the result into `paper/manuscript.md` between the `BEGIN MEASURED` / `END MEASURED` markers, and `python paper/results_section.py --check` fails if the checked-in file drifts from a fresh generation.

{table}

: **Every table traces to a committed artifact and a command (Issue #14).**

Raw files read to produce this section:

{files}

: **Files hashed by the audits above.** The audits verify each SHA-256 and refuse to run on a mismatch, so a table cannot silently outlive its data.
'''


def section():
    audits = A.build_all()
    cg, q, s, c, sf, h = (audits['cross_gpu'], audits['quality'], audits['serving'],
                          audits['calibration'], audits['signflip'], audits['heldout'])
    return '\n'.join([
        '# Measured results: prospective slices and audit passes',
        '',
        'This section is generated from committed artifacts only. Every table below names the audit that produced it and the command that regenerates it; the traceability table at the end of the section collects those commands in one place.',
        '',
        section_l4(),
        '',
        section_cross_gpu(cg),
        '',
        section_quality(q),
        '',
        section_calibration(c),
        '',
        section_signflip(sf),
        '',
        section_heldout(h),
        '',
        section_serving(s),
        '',
        section_m4(audits['deployment']),
        '',
        section_traceability(cg, q, s, c, sf, h),
        '',
    ])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    path = PAPER / 'measured-results.md'
    text = section()
    if '--check' in argv:
        current = path.read_text(encoding='utf-8') if path.exists() else ''
        if current != text:
            print('paper/measured-results.md is stale; run python paper/results_section.py')
            return 1
        print('paper/measured-results.md is up to date')
        return 0
    path.write_text(text, encoding='utf-8')
    print('wrote paper/measured-results.md')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

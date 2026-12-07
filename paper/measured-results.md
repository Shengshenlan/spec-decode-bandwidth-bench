# Measured results: prospective slices and audit passes

This section is generated from committed artifacts only. Every table below names the audit that produced it and the command that regenerates it; the traceability table at the end of the section collects those commands in one place.

## Frozen L4 predictions against the L4 prospective sweep

The protocol froze a short-output prediction before any prospective timing was taken: at a fixed 256-token prompt, speculation crosses parity at four output tokens for both targets. Those numbers stay in `paper/protocol.md` and in Table 11 and are not refitted here. The L4 slices of the same protocol did run, so the prediction can finally be scored against its own device.

### The complete measured curve

Both tables below are cells of `results/v2_paper/prospective/l4-shapes-1-M1.summary.json` and `l4-shapes-1-M2.summary.json`: four prompts, two deterministic passes per length, EOS suppressed, both arms in one session, batched at 8 sequences and capped at 9,216 tokens. Each cell is a ratio of summed wall time, so it is a ratio of totals and not a mean of per-request ratios. Intervals are 2,000 seeded bootstrap draws that resample the four paired prompts, so they describe prompt sensitivity only.

| forced L | M1 measured | 95% CI | M1 frozen prediction | M1 visible match | M2 measured | 95% CI | M2 frozen prediction | M2 visible match |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2 | 0.617 | [0.607, 0.626] | 0.631 | 8/8 | 0.607 | [0.594, 0.628] | 0.623 | 8/8 |
| 3 | 0.749 | [0.623, 0.841] | 0.838 | 8/8 | 0.735 | [0.641, 0.864] | 0.897 | 8/8 |
| 4 | 0.960 | [0.803, 1.072] | 1.035 | 8/8 | 0.809 | [0.735, 0.967] | 1.148 | 6/8 |
| 5 | 1.173 | [0.953, 1.343] | 1.205 | 8/8 | 0.948 | [0.769, 1.193] | 1.359 | 6/8 |
| 6 | 1.059 | [1.051, 1.067] | 1.102 | 8/8 | 1.036 | [0.829, 1.380] | 1.541 | 6/8 |
| 8 | 1.272 | [1.115, 1.376] | 1.243 | 6/8 | 1.020 | [0.888, 1.206] | 1.565 | 6/8 |
| 12 | 1.366 | [1.233, 1.533] | 1.336 | 6/8 | 1.141 | [0.923, 1.452] | 1.815 | 6/8 |
| 16 | 1.305 | [1.167, 1.482] | 1.390 | 4/8 | 1.174 | [0.874, 1.536] | 1.888 | 6/8 |
| 32 | 1.521 | [1.370, 1.711] | 1.482 | 4/8 | 1.343 | [1.006, 1.692] | 2.066 | 6/8 |
| 64 | 1.527 | [1.342, 1.772] | 1.533 | 2/8 | 1.558 | [1.255, 1.858] | 2.161 | 2/8 |
| 128 | 1.731 | [1.583, 1.909] | 1.560 | 2/8 | 1.704 | [1.310, 2.277] | 2.211 | 2/8 |
| 256 | 1.838 | [1.687, 1.978] | 1.573 | 2/8 | 1.866 | [1.425, 2.612] | 2.237 | 2/8 |

Table: **Measured fixed-length curve on the L4 (E0, issue #14).** "Frozen prediction" is the short-output probe from the calibration report (M1 gamma=3, M2 gamma=5), shown only at the lengths the probe prints. `visible match` counts pairs whose re-tokenized visible text is identical; a forced length keeps the token count equal but lets the text differ, so 2/8 at 256 tokens is expected rather than a defect.

The point estimates cross parity at **L=5 for M1** and at **L=6 for M2** on this grid. Each is the first *sampled* length at or above parity. Nothing here interpolates a crossing between samples, and nothing shows the curve is monotone: M1 reads 1.173 at L=5 but 1.059 at L=6, and M2 reads 0.948 at L=5, 1.036 at L=6 and 1.020 at L=8. The "L_crit = 4" in the calibration report is thus an *interpolated* model quantity; the measured first sampled crossing is later for both models.

### The two L=4 cells, side by side

| model | gamma | L | frozen L4 prediction | L4 measured | 95% CI (4 prompts x 2 reps) | error | direction |
|:--|--:|--:|--:|--:|--:|--:|:--|
| M1 | 3 | 2 | 0.631x | **0.617x** | [0.607, 0.626] | -2.1% | same sign |
| M1 | 3 | 3 | 0.838x | **0.749x** | [0.623, 0.841] | -10.6% | same sign |
| M1 | 3 | 4 | 1.035x | **0.960x** | [0.803, 1.072] | -7.3% | inconclusive (interval spans 1) |
| M1 | 3 | 5 | 1.205x | **1.173x** | [0.953, 1.343] | -2.7% | inconclusive (interval spans 1) |
| M1 | 3 | 8 | 1.243x | **1.272x** | [1.115, 1.376] | +2.3% | same sign |
| M1 | 3 | 16 | 1.390x | **1.305x** | [1.167, 1.482] | -6.2% | same sign |
| M1 | 3 | 64 | 1.533x | **1.527x** | [1.342, 1.772] | -0.4% | same sign |
| M1 | 3 | 256 | 1.573x | **1.838x** | [1.687, 1.978] | +16.8% | same sign |
| M2 | 5 | 2 | 0.623x | **0.607x** | [0.594, 0.628] | -2.7% | same sign |
| M2 | 5 | 3 | 0.897x | **0.735x** | [0.641, 0.864] | -18.0% | same sign |
| M2 | 5 | 4 | 1.148x | **0.809x** | [0.735, 0.967] | -29.5% | **sign error** |
| M2 | 5 | 5 | 1.359x | **0.948x** | [0.769, 1.193] | -30.2% | inconclusive (interval spans 1) |
| M2 | 5 | 8 | 1.565x | **1.020x** | [0.888, 1.206] | -34.9% | inconclusive (interval spans 1) |
| M2 | 5 | 16 | 1.888x | **1.174x** | [0.874, 1.536] | -37.8% | inconclusive (interval spans 1) |
| M2 | 5 | 64 | 2.161x | **1.558x** | [1.255, 1.858] | -27.9% | same sign |
| M2 | 5 | 256 | 2.237x | **1.866x** | [1.425, 2.612] | -16.6% | same sign |

Table: **Frozen prediction versus measured L4 speedup (issue #14).** The L4 measurement is the same device, dtype, engine and CUDA Graph mode the model was calibrated on; the model still shifted its own crossover. Intervals are prompt-clustered.

Two cells carry the argument.

* **M1 at L=4.** Predicted **1.035x**, measured **0.960x** with a 95% interval of [0.803, 1.072]. The interval **crosses 1.0**, so the correct label is *inconclusive*: the measurement cannot reject parity and cannot confirm the predicted win either. The point estimate is -7.3% off the prediction, and the neighbouring lengths behave the same way (L=5 1.173, L=6 1.059), so the honest statement is that the L=4 cell of the frozen curve is not resolved at this sample size.
* **M2 at L=4.** Predicted **1.148x**, measured **0.809x** with a 95% interval of [0.735, 0.967]. Here the interval lies **entirely below 1.0**, so this is a clear directional falsification on the calibrated device: the frozen curve said speculation already pays for the 3B target at four output tokens, and the measurement says it loses. Two of the eight measured pairs also differ in visible text (`6/8` identical), which does not repair a ratio of totals.

### A sharper word for the M4 result

The M4 deployment (previous version of this section, unchanged) measured **0.761x** for M1 at L=4 and **0.898x** for M2. Because the L4 run now exists, the M4 numbers can be read against a same-protocol cloud GPU rather than against a laptop: the *falsification of the level of the short-output curve* replicates across deployments for M2, and only the L4 device has an interval that touches parity for M1.

### Context probes and the natural-stop gap

Holding output at 32 tokens while raising input to 2,048 / 4,096 / 8,192 gives M1 1.085 / 0.996 / 0.848 and M2 1.618 / 1.274 / 1.030 on the L4. The L4/M2 8K cell is **1.030x** ([1.011, 1.053]); it is one grid point of a context mechanism sweep with four prompts, not a crossover claim.

The natural-stop slices could not be completed on the L4 (two L4 assignments were reclaimed mid-suite and 14 further allocations were refused), so no L4 natural number is quoted. The remaining gap is tracked as Issue #15 and is visible in the coverage matrix below.

### What is measured and what is not

| deployment | engine | M1 shapes (fixed+context) | M2 shapes (fixed+context) | M1 natural (NQ + Spec-Bench = 580) | M2 natural |
|:--|:--|:--|:--|:--|:--|
| NVIDIA A100 | vLLM 0.34.0 | **measured** (108 pairs) | **measured** (108 pairs) | **measured** (580 pairs) | **measured** (580 pairs) |
| NVIDIA L4 | vLLM 0.34.0 | **measured** (108 pairs) | **measured** (108 pairs) | **measured** (580 pairs) | not measured |
| NVIDIA T4 | vLLM 0.34.0 | **measured** (108 pairs) | **measured** (108 pairs) | not measured | not measured |
| Apple M4 | MLX-LM 0.32.2, 4-bit | **measured** (108 pairs, 1.5B) | **measured** (436 pairs, 3B) | **measured** (100 NQ + 480 Spec-Bench, 1.5B) | **partial** (100 NQ + 240 held-out Spec-Bench, 3B) |

Table: **Prospective coverage matrix (issue #14).** A cell is `measured` only when a `paper_paired_summary.py` summary exists for both arms of every planned pair; a partial or reclaimed session contributes nothing.

Measured: 3-GPU shape slices on **A100, L4 and T4** for both target pairs; **A100 natural workloads** (NQ-Open and Spec-Bench, 580 pairs per model); the **M4 deployment sweeps**. Missing: the **L4 and T4 natural workloads** (Issue #15) and the temperature sensitivity suite, which has never run. Every statement below is scoped to the cell that produced it; the A100 natural cell is the only place that mixes a real task distribution with a cloud GPU: A100/M1 is 0.783x on NQ-Open ([0.728, 0.839]) and 1.553x on Spec-Bench ([1.534, 1.572]); A100/M2 is 0.962x on NQ-Open ([0.899, 1.024], an interval containing 1.0, i.e. a tie) and 1.562x on Spec-Bench ([1.537, 1.590]). The two M4 points quoted for comparison are 0.760x and 0.784x.


## The same speedup under two denominators

A cross-device comparison has to pick a denominator. Reporting `S/A` (speculation versus the *same host's* autoregressive arm) answers "does speculation help here". Reporting `(S-A)/(H-A)` (the fraction of the gap to an A100 autoregressive arm that speculation closes on this host) answers "how much of the missing bandwidth did speculation buy back". Both are computed from the same four L4/T4 cells at 256 input and 256 forced output tokens, batch 1, with the A100 as the high-bandwidth reference.

| cell | gamma | A = AR tok/s | S = spec tok/s | H = A100 AR tok/s | S/A | S/H | 95% CI (prompt-clustered) | (S-A)/(H-A) | 95% CI |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| M1/L4 | 3 | 68.39 | 125.67 | 173.34 | 1.838x | 72.5% | [0.666, 0.781] | 54.6% | [0.448, 0.638] |
| M1/T4 | 3 | 57.54 | 99.03 | 173.34 | 1.721x | 57.1% | [0.544, 0.602] | 35.8% | [0.317, 0.404] |
| M2/L4 | 5 | 36.61 | 68.31 | 117.21 | 1.866x | 58.3% | [0.445, 0.816] | 39.3% | [0.193, 0.732] |
| M2/T4 | 5 | 32.55 | 67.70 | 117.21 | 2.080x | 57.8% | [0.480, 0.682] | 41.5% | [0.281, 0.560] |

Table: **Two denominators on the same cells (E0, issue #13).** `A` is the low-bandwidth GPU's own AR rate, `S` its spec rate at gamma*, `H` the A100 AR rate. `S/H` is the share of A100 AR throughput reached; `(S-A)/(H-A)` closes the gap. Intervals are 10,000 prompt-clustered percentile draws (seed 13) that keep the two fixed-length repeats of one prompt inside one cluster and hold `H` fixed.

The two denominators disagree in sign of *which model benefits more*:

| GPU | M1 spec/AR (gamma=3) | M2 spec/AR (gamma=5) | which target benefits more |
|:--|--:|--:|:--|
| A100 | 1.935x | 1.684x | M1 |
| L4 | 1.838x | 1.866x | M2 |
| T4 | 1.721x | 2.080x | M2 |

Table: **Opposite ordering across GPUs (issue #13).** On the two narrow-bandwidth GPUs the larger target (M2) gains more from speculation; on the A100 the ordering inverts and the smaller target gains more.

On the narrow-bandwidth GPUs the hypothesis 'a larger target benefits more from speculation' is inverted at the 256-token point (M2 > M1), while on the A100 the ordering reverses (M1 1.935x vs M2 1.684x). A single scalar per GPU (BW_eff) therefore cannot attribute a speedup to hardware: the crossing depends on the target/draft pair, gamma*, and the kernel mix, not on bandwidth alone.

Speedup ratios are per-host vs that host's own AR baseline and come from different assignments, so they bound what a bandwidth-only argument may claim -- they are not a hardware-causal experiment. Isolating a hardware effect needs the same (target, draft, gamma, dtype, engine config) on each GPU, which is exactly what these cells hold fixed; the residual difference is what remains unattributed.

### What differs between the cells

The cells are not one engine configuration with a different GPU bolted on, so the residual difference is only partly attributable to bandwidth:

| cell | GPU | dtype | attention backend | max_num_seqs | max_model_len | session |
|:--|:--|:--|:--|--:|--:|:--|
| M1/A100 | NVIDIA A100-SXM4-40GB | torch.bfloat16 | not logged | 8 | 9216 | a100-shapes-1 |
| M1/L4 | NVIDIA L4 | torch.bfloat16 | FLASH_ATTN | 8 | 9216 | l4-shapes-1-M1 |
| M1/T4 | Tesla T4 | torch.float16 | TRITON_ATTN | 8 | 9216 | t4-t4-20261203T015354 |
| M2/A100 | NVIDIA A100-SXM4-40GB | torch.bfloat16 | not logged | 8 | 9216 | a100-shapes-1 |
| M2/L4 | NVIDIA L4 | torch.bfloat16 | FLASH_ATTN | 8 | 9216 | l4-shapes-1-M2 |
| M2/T4 | Tesla T4 | torch.float16 | TRITON_ATTN | 8 | 9216 | t4m2-t4-20261203T020955 |

Table: **Engine configuration per cell (issue #13).** The attention backend is not recorded by the runner; it is read from the committed engine logs (`l4-grab-1/2.engine.log` -> `FLASH_ATTN`, `t4-shapes-1.engine.log` -> `TRITON_ATTN`) and the A100 register has no committed engine log, so its backend is reported as `not logged` rather than guessed. The T4 runs float16 because the T4 has no usable bfloat16 matmul, while L4 and A100 run bfloat16, so the gap-closure table compares measured cells and not a precision ablation.

### Bandwidth microbenchmark

| GPU | BW_eff copy (GB/s) | read-only (GB/s) | write-only (GB/s) | buf/trials | dtype |
|:--|--:|--:|--:|:--|:--|
| A100 | 1364.1 | 1302.0 | 1492.3 | 64/256 MiB, 5x3 | torch.float16 |
| L4 | 230.5 | 257.5 | 258.5 | 64/256 MiB, 5x3 | torch.float16 |
| T4 | 240.2 | 269.9 | 230.7 | 64/256 MiB, 5x3 | torch.float16 |

Table: **Measured copy bandwidth (issue #13).** `BW_eff` is `torch.copy_` of a contiguous buffer, best of 5 trials with 3 inner iterations per buffer size, reported as `2*bytes/seconds`. The read-only and write-only columns are separate unidirectional probes and are *not* the roofline denominator. The measured ordering (T4 240.2 > L4 230.5 GB/s) is a property of these profiles, not a vendor-spec statement.

The audit records 4 limitations for these numbers; all four bear on the reading above, so they are quoted in full:

- One independent session per cell; the paired prompt bootstrap is not a run-to-run or seed-to-seed uncertainty estimate.
- A and S share a session, so their ratio is paired; H is a different GPU, a different day and a different session, so S/H and gap closure are cross-session comparisons of speedup-carrying absolute rates.
- Four base prompts per point; the prompt-clustered interval is coarse.
- T4 runs float16 while A100/L4 run bfloat16; that is a platform constraint, and the gap-closure table therefore compares measured cells, not a precision ablation.


## Greedy divergence and answer quality

Matched prompts mean identical input token IDs, not identical outputs. Three separate questions get confused in this literature, so they are reported separately here: (i) is the pairing valid, (ii) do the two arms emit the same text, and (iii) does either arm answer the task better.

**Pairing.** The summary generator pairs on prompt, task, seed and cap and fails closed on a missing or duplicated arm, so a completed cell always contains exactly one AR and one spec record per planned pair. Pairing never requires identical output.

**Output hash agreement.** Raw hash equality is a token-id digest; visible hash equality is the re-tokenized visible text. They are equal in every prospective cell below because the runners store the stop-truncated visible text, but the two columns are kept apart because the archive does not always have both.

| device | model | gamma | workload | raw hash match | visible hash match | AR/visible tok | spec/visible tok | cap hits AR/Spec |
|:--|:--|--:|:--|--:|--:|--:|--:|:--|
| M4 (MLX) | M1 | 3 | nq_open | 198/200 | 198/200 | 5.33 | 5.33 | 8/8 |
| M4 (MLX) | M1 | 3 | spec_bench | 445/480 | 445/480 | 63.99 | 63.99 | 480/480 |
| M4 (MLX) | M2 | 5 | nq_open | 100/100 | 100/100 | 8.47 | 8.47 | 10/10 |
| M4 (MLX) | M2 | 5 | spec_bench_heldout | 214/240 | 214/240 | 63.98 | 63.97 | 240/240 |
| A100 | M1 | 3 | nq_open | 91/100 | 91/100 | 5.16 | 4.98 | 2/2 |
| A100 | M1 | 3 | spec_bench | 295/480 | 295/480 | 62.77 | 62.90 | 462/466 |
| A100 | M2 | 5 | nq_open | 96/100 | 96/100 | 10.89 | 10.85 | 16/15 |
| A100 | M2 | 5 | spec_bench | 280/480 | 280/480 | 63.21 | 63.21 | 466/466 |

Table: **Output agreement on natural stops versus fixed length (issue #16).** A `2/8` visible match in a fixed-length cell is a count of eight requests, not a population estimate, and it is expected: a forced length fixes the token count while leaving the text free.

The L4 forced-256 cell is worth naming explicitly: **both M1 and M2 keep only 2/8 identical visible pairs** at 256 forced tokens (audit field `divergence.l4_forced_256_visible_match`, confirmed against the raw JSONL by `l4_forced_256_confirmed = true`), while all 8/8 pairs have identical *length*. The throughput ratio in that cell is therefore a ratio of times on texts that differ; it is not a quality statement.

**Task scores, where answer text exists.** Only the archived T4 runs and the GSM8K raw zip commit answer text; the prospective vLLM runs commit hashes only. Nothing below scores a hash.

| condition | AR strict EM | spec strict EM | AR mean tok | spec mean tok | disagreeing questions |
|:--|--:|--:|--:|--:|--:|
| GSM8K | 27/96 rows (9/32 q) | 27/96 rows (9/32 q) | 124.72 | 126.03 | 0 |
| NQ-Open | 15/96 rows (5/32 q) | 12/96 rows (4/32 q) | 5.38 | 3.59 | 3 |
| NQ-Open-stop-control | 15/96 rows (5/32 q) | 15/96 rows (5/32 q) | 5.38 | 6.00 | 0 |

Table: **Strict exact match on the archive (issue #16).** `rows` is out of 96 arm-rows (32 questions x 3 repetitions); `q` is distinct questions. Normalization is lowercase, ASCII punctuation and English articles removed, whitespace collapsed; a row is correct when it matches *any* gold alias.

The NQ-Open row is the stop-string artefact, not a speculation-quality result: **21 arm-rows across 7 distinct questions are cut by the stop string**, and **3 of the 3 disagreed questions would be recovered** if the answer were allowed to finish. The stop-control condition, with identical prompts and a guarded candidate stop mutation, scores AR and spec identically (5/32 each, 0 disagreements). Speculation does not damage the NQ answers; the stop string does, and it damages the spec arm more often because that arm reaches the stop earlier.

**Records that cannot be scored.** The following cells are hash-only, so they are marked unscorable rather than scored:

| cell | source | visible hash match | raw token match | scoring status |
|:--|:--|--:|--:|:--|
| A100 M1 NQ-Open | `results/v2_paper/prospective/a100-natural-1-M1.jsonl` | 91/100 | 94/100 | not scorable (hash_only_not_recomputable) |
| A100 M2 NQ-Open | `results/v2_paper/prospective/a100-natural-1-M2.jsonl` | 96/100 | 98/100 | not scorable (hash_only_not_recomputable) |
| M4 M1 NQ-Open | `results/v2_paper/prospective/m4-nq_open-1.jsonl` | 99/100 | 100/100 | not scorable (hash_only_not_recomputable) |

Table: **Hash-only prospective cells (issue #16).** These records still contribute every timing number in this paper; they contribute no accuracy claim. The M4 sidecar (`results/v2_paper/prospective/nq-repeat-quality.json`) is quoted verbatim at 11/100 AR and 11/100 spec with 0 disagreements, and its scores were not recomputed from the committed hashes.

Full list of hash-only files that cannot be scored: `a100-natural-1-M1.jsonl`, `a100-natural-1-M2.jsonl`, `m4-m2-1.jsonl`, `m4-nq_open-1.jsonl`, `m4-nq_open-2.jsonl`, `m4-spec_bench-1.jsonl`, `stage1_l4_results.json`.


## Auditing the calibrated model's own inputs

Issue #18 and #19 re-read the calibration the paper reports. **No frozen prediction is rewritten**: the refit below is a parallel report next to the frozen one, and the frozen snapshot (`results/v2_paper/frozen_model_snapshot.json`, taken from commit `f957c89`) is the baseline the deltas are measured against.

### Batch KV traffic: `t + B*k` versus `sum_i t_i + B*k`

Equation (3) charges attention for the KV bytes it reads. With one sequence the two spellings agree, which is why the defect survived every batch-1 sweep. They disagree as soon as the batch is wider than one:

| case | batch | KV tokens, old `t + B*k` | KV tokens, new `sum_i t_i + B*k` | factor |
|:--|--:|--:|--:|--:|
| identical prompts, B=16, t=1024, k=1 | 16 | 1040 | 16400 | 15.77x |

Table: **KV-context conventions at B=16 (issue #18).** The old expression treats a per-request mean context as a per-sequence length; the new one sums the per-sequence contexts and adds the `B*k` verify block. At B=16, t=1024, k=1 the old form moves 1,040 KV tokens where 16,400 are read, a 15.77x under-count. The bare-number-is-a-per-sequence rule is enforced by type (`SeqContext`), so a per-request mean can no longer silently become a batch total.

Refitting `tau_step(B) = tau0 + tau_seq*B` on the same 14 AR calibration rows with the corrected attention term moves the per-sequence overhead by roughly a factor of seven, because the batch rows no longer under-pay for attention:

| parameter | frozen (pre-#18) | revised (sum_i t_i + B*k) | delta |
|:--|--:|--:|--:|
| tau_step_base_ms | 0.71357 | 0.88349 | +0.16992 |
| tau_step_per_seq_ms | 0.20137 | 0.02828 | -0.17309 |
| tau_round_per_seq_ms | 0.72209 | 0.51652 | -0.20556 |
| prefill_rate_ar_tok_s | 17273.4 | 17273.4 | +0.0 |
| prefill_rate_spec_tok_s | 14016.2 | 14016.2 | +0.0 |

Table: **Frozen versus revised constants (issue #18).** Prefill rates are unchanged: the defect was decode-side only. The constants are collinear on the calibration grid, so only their combination is identified.

The held-out error barely moves, which is exactly why the defect was invisible to the fit:

| split | n | frozen MAPE | revised MAPE | frozen R2 | revised R2 | frozen sign errors | revised sign errors |
|:--|--:|--:|--:|--:|--:|--:|--:|
| gamma_m1 | 4 | 7.53% | 7.78% | -1.238 | -1.443 | 0 | 0 |
| batch_m1 | 8 | 3.72% | 3.55% | 0.973 | 0.973 | 0 | 0 |
| m2_zero_shot | 4 | 4.42% | 4.57% | 0.737 | 0.713 | 0 | 0 |
| pooled | 16 | 4.85% | 4.86% | 0.948 | 0.943 | 0 | 0 |

Table: **Held-out prediction under both conventions (issue #18).** Pooled MAPE 4.85% -> 4.86%, i.e. a +0.02% change with zero sign errors either way. The batch axis improves from 3.72% to 3.55% and the gamma tail worsens slightly from 7.53% to 7.78%.

| prompt mix | measured B_crit | frozen prediction | relative error | revised prediction | relative error |
|:--|--:|--:|--:|--:|--:|
| identical | 35.02 | 41.44 | 18.3% | 41.06 | 17.2% |
| diverse | 23.04 | 28.17 | 22.3% | 27.64 | 19.9% |

Table: **`B_crit` moves toward the measurement (issue #18).** The measured crossing is shared; only the prediction moves. The identical-prompt error goes from 18.3% to 17.2% and the diverse-prompt error from 22.3% to 19.9%. Both remain inside the pre-registered 25% gate and both are still late.

### Which `F_eff` the cost model should use

The hardware profile stores two efficiencies: an *aggregate* one (all block GEMMs plus one `lm_head` divided by the same seconds) and a *block-only* one. They differ because `lm_head` is a single tall-skinny GEMM whose serial time dominates the aggregate at small M:

| model | block-only F_eff (TFLOPS) | aggregate F_eff (TFLOPS) | lm_head share of aggregate time | curve used by the model |
|:--|--:|--:|--:|--:|
| llama-3.2-3b-instruct | 0.2860 | 0.2620 | 81.3% | 0.262 |
| qwen2.5-1.5b-instruct | 0.3150 | 0.2490 | 86.8% | 0.249 |
| qwen2.5-3b-instruct | 0.2700 | 0.2430 | 82.2% | 0.243 |
| qwen2.5-7b-instruct | 0.2660 | 0.2610 | 70.6% | 0.261 |

Table: **Aggregate versus block-only `F_eff` at M=1 (issue #18).** For the default model the aggregate curve is 0.2490 TFLOPS against 0.3150 block-only, a 1.2651x over-charge if the aggregate is applied to every block. The calibrated cost model already times `lm_head` separately, so it avoids most of that over-charge; the residual is only the clamped extrapolation below M=1.

### `tau_step` counting

| quantity | value |
|:--|--:|
| engine steps per round (gamma=3) | 4 |
| `tau_step` charged per round | 0.9118 ms |
| implicit per-engine-step cost | 0.3592 ms |
| `tau_round,seq*B` surcharge charged per round | 0.5249 ms |
| total per-round overhead | 1.4367 ms |

Table: **`tau_step` bookkeeping (issue #18).** One `tau_step` is charged per *round*, not per engine step: the serial draft steps of a round share one scheduler pass, and the difference (`gamma` extra `tau_step`) is absorbed into `tau_round,seq`, which is fitted from the same rows and is therefore not separable from it. Reading Equation (5) as `gamma+1` `tau_step` charges would double-count by 0.5249 ms per round at gamma=3.

### Prefix survival is empirical, not constant-hazard

The frozen curve is `S = 0.7988, 0.6982, 0.6037` from `gamma=3` rounds, extended past `j=3` by the geometric tail ratio 0.8693. The audit separates what is identifiable from what is extrapolated:

* The **first three** entries are *empirical prefix survival*: the share of `gamma=3` rounds in which at least `j` drafts were accepted, counted from the `engine.step()` output increments. They are not a constant hazard `alpha^j`; the implied hazards are 0.7988, 0.8740, 0.8646, which are not equal.
* Everything for `gamma > 3` is a **geometric extrapolation** from those three points, `S_j = S_3 * q^(j-3)` with `q = sqrt(S_3/S_1) = 0.8693`. Every prediction at gamma in {5, 8} depends on it, and it is the dominant gamma-axis error.

The censored last round matters for measurement, so it is tested explicitly:

| variant | rounds | mean yield (gamma=3) | E[R(L=5)] | E[R(L=8)] | E[R(L=128)] |
|:--|--:|--:|--:|--:|--:|
| all_rounds | 328 | 3.1006 | 1.4855 | 2.6570 | 41.3764 |
| body_rounds_last_dropped | 312 | 3.1538 | 1.4529 | 2.6134 | 40.6824 |

Table: **Censored-last-round sensitivity (issue #19).** Dropping the 8 censored last rounds raises the measured yield by 0.0532 tokens/round and *lowers* the expected round count: at the NQ-Open regime the change is -0.0325 rounds at L=5 and -0.0435 at L=8. The verdict at short output does not flip (`short_output_verdict_flips = false`).

### Raw-count reconciliation

The vLLM engine counter `num_accepted_tokens` is summed once per batched step, so it counts a token that a round commits after a prefix mismatch twice. Reconstructing acceptances from the per-round output increments `sum max(Y-1, 0)` therefore differs from the engine counter, and the difference is fully explained:

| block | rounds | round acceptances `sum max(Y-1,0)` | engine accepted counter | difference | emitted tokens | unexplained |
|:--|--:|--:|--:|--:|--:|--:|
| vllm_cuda_graph / gsm8k | 298 | 672 | 685 | 13 | 970 | 0 |
| vllm_cuda_graph / nq_open | 30 | 17 | 25 | 8 | 47 | 0 |
| vllm_eager / gsm8k | 273 | 625 | 639 | 14 | 898 | 0 |
| vllm_eager / nq_open | 29 | 16 | 24 | 8 | 45 | 0 |
| **total** | -- | 1330 | 1373 | 43 | 1960 | 0 |

Table: **Round-count reconciliation (issue #19).** The per-round increment stream reconstructs the emitted-token count exactly in every block, so **0 tokens are unexplained**. At the pooled gamma=3 level the engine counter reads 710 accepted against 689 from the rounds (difference 21), and across the four blocks the totals are 1373 versus 1330. The counter value 0.7585 is *not* a conditional per-position acceptance probability, because drafts after the first rejection stay in the denominator; the empirical prefix survival above is the quantity that is.


## The engine sign flip, with prompt-clustered intervals

Table 5 reports six point estimates for the same 16 prompts on one L4. Issue #20 attaches an interval to each and audits the script that produced them.

| task | engine | spec/AR | 95% CI (10,000 prompt-clustered draws) | LOO range | direction |
|:--|:--|--:|--:|--:|:--|
| gsm8k | hf_sdpa | 0.805x | [0.758, 0.850] | [0.796, 0.833] | speculation slower (interval below 1) |
| gsm8k | vllm_eager | 1.020x | [0.935, 1.103] | [0.985, 1.037] | interval contains 1 (no confirmed direction) |
| gsm8k | vllm_cuda_graph | 1.577x | [1.455, 1.702] | [1.532, 1.612] | speculation faster (interval above 1) |
| nq_open | hf_sdpa | 0.499x | [0.384, 0.593] | [0.460, 0.527] | speculation slower (interval below 1) |
| nq_open | vllm_eager | 0.412x | [0.340, 0.497] | [0.373, 0.424] | speculation slower (interval below 1) |
| nq_open | vllm_cuda_graph | 0.645x | [0.500, 0.827] | [0.568, 0.690] | speculation slower (interval below 1) |

Table: **Prompt-clustered intervals on the engine axis (E0, issue #20).** 10,000 percentile draws (seed 1) resampling the eight `prompt_id`s of each task, plus a leave-one-prompt-out sweep. Each engine ran once, so the interval is prompt variance, not run-to-run variance.

The GSM8K sign flip survives the interval: HF SDPA is **0.805x** with an interval below 1, vLLM eager is **1.020x** with an interval that *contains* 1, and vLLM CUDA Graph is **1.577x** with an interval above 1. The leave-one-out range for the eager cell is [0.985, 1.037]: dropping any single question moves the tie but never turns it into a confirmed win, which is why the text calls eager a tie rather than a gain. NQ-Open is below 1 for all three engines.

Pairing the resamples across engines removes prompt-mix variance from the *difference*:

| task | left | right | difference | 95% CI (shared resamples) | excludes 0 |
|:--|:--|:--|--:|--:|:--|
| gsm8k | hf_sdpa | vllm_eager | -0.215 | [-0.286, -0.142] | yes |
| gsm8k | hf_sdpa | vllm_cuda_graph | -0.772 | [-0.878, -0.671] | yes |
| gsm8k | vllm_eager | vllm_cuda_graph | -0.557 | [-0.603, -0.514] | yes |
| nq_open | hf_sdpa | vllm_eager | +0.087 | [-0.007, +0.185] | no |
| nq_open | hf_sdpa | vllm_cuda_graph | -0.146 | [-0.319, -0.006] | yes |
| nq_open | vllm_eager | vllm_cuda_graph | -0.233 | [-0.342, -0.146] | yes |

Table: **Cross-engine differences on shared resamples (issue #20).** Every GSM8K pair excludes zero; on NQ-Open the HF-versus-eager difference does not, so the two are not distinguishable on that task even though both lie below 1.

### Why this is a full-engine comparison

The intervals describe *how much* engines differ. They cannot say *which* engine component causes it, and the audit records why:

| field | Stage 1 (`stage1_l4_experiment.py`) | prospective (`paper_measure.py`) |
|:--|:--|:--|
| max_model_len | 2048 | 9216 |
| max_num_seqs | 16 (engine axis), 64 (batch knee) | 8 |
| gpu_memory_utilization | 0.88 | default 0.9 |
| dtype | bfloat16 | float16 on T4, bfloat16 elsewhere |
| warmup | 1 forced 16-token request per engine | 3 forced 16-token requests on a synthetic prompt |
| cudagraph_mode | vLLM default FULL_AND_PIECEWISE (DEFAULT) | DEFAULT |

Table: **Stage 1 versus prospective runtime configuration (issue #20).** Stage 1 pins `max_model_len=2048` and `max_num_seqs=16` on the engine axis (64 on the batch knee), while the prospective campaign uses `max_model_len=9216` and `max_num_seqs=8`. The two configurations are therefore **not** comparable row by row, and the Stage 1 goodput numbers are not a prediction of the prospective numbers.

Stage 1 eager vs DEFAULT is a genuine full-engine comparison at identical max_model_len (2048), max_num_seqs (16), gpu_memory_utilization (0.88), prefix caching (off), dtype and seed; the only intended change is enforce_eager / CUDA graph mode. It is still not an isolated CUDA Graph ablation: vLLM's DEFAULT path also enables torch.compile/inductor and graph replay sizing, and both were captured outside the timed window.

The timing hooks differ as well. The HF arm synchronizes before `t0` and after `generate()` and instruments only the spec arm (`spec = gamma > 0` patches `update_candidate_strategy`; the AR arm counts one committed token per generated id without the patch), while the vLLM arms read deltas of `get_metrics()` around a batch and take per-request time from the step that reports the request finished. The Stage 1 stop check is a stateless criteria class applied to both arms, and the archived GSM8K prompts carry no stop strings, so `stop_hit` is null in every Stage 1 record.

The endpoint flip is therefore stated as a **full-engine comparison** between HF SDPA and two vLLM configurations. Isolating CUDA Graph capture as the cause needs a same-config GPU ablation (`enforce_eager` toggled with compilation otherwise pinned, or a per-kernel profile) that no committed run provides, and attributing the L4-to-A100 difference to any single hardware property is blocked by the configuration difference above.


## What is predicted from what

Every evaluation in this paper mixes a prediction input with a measurement estimand, and the two are distinguishable only if the independent unit is stated. Issue #21 fixes that vocabulary:

| evaluation | prediction inputs | measurement estimand | independent unit | available at arrival |
|:--|:--|:--|:--|:--|
| fixed_length_time_ratio | post-hoc: realised raw_tokens of each arm | sum(AR per-prompt wall seconds) / sum(Spec wall seconds) | configuration (one sweep block) | no |
| natural_stop_goodput_ratio | none: the ratio is measured directly | visible-token goodput vs the AR arm of the same block | configuration (one sweep block) | yes |
| fixed_length_prediction | post-hoc: prompt length (arrival) + the test arm's realised output length (NOT arrival) | predicted fixed-length time ratio | configuration | no |
| deployment_rule_prediction | arrival-time only: prompt_tokens and batch | choose AR or Spec; latency of the chosen engine | configuration (a session-level rule is out of scope) | yes |
| replay_metrics | arrival-time only, plus the declared length estimate | replayed session goodput / P95 | session (out of scope for the Stage 1 tables) | yes |

Table: **Prediction inputs, estimand and unit per evaluation (issue #21).** `available at arrival` is the deployment question: a rule that needs the realised output length cannot be shipped, however accurate it is.

Two consequences follow. The fixed-length time ratio conditions on the test arm's *own* realised output length, so it is a post-hoc diagnostic even when the pooled MAPE looks good. The natural-stop goodput ratio needs no output length, so it is the arrival-time-compatible quantity. Mixing the two silently imports the oracle length into the deployable metric.

### The size of that gap

| axis | row | visible tokens AR/spec | fixed-length time ratio | natural-stop goodput ratio | relative gap |
|:--|:--|:--|--:|--:|--:|
| gamma_m1 | m1-g1 | 1085/997 | 1.4260 | 1.3103 | 8.83% |
| gamma_m1 | m1-g2 | 1085/997 | 1.5308 | 1.4067 | 8.83% |
| gamma_m1 | m1-g5 | 1085/997 | 1.4668 | 1.3479 | 8.83% |
| gamma_m1 | m1-g8 | 1085/997 | 1.2940 | 1.1891 | 8.83% |
| m2_zero_shot | m2-g1 | 1851/1834 | 1.5570 | 1.5427 | 0.93% |
| m2_zero_shot | m2-g3 | 1851/1834 | 2.0156 | 1.9971 | 0.93% |
| m2_zero_shot | m2-g5 | 1851/1834 | 2.0998 | 2.0805 | 0.93% |
| m2_zero_shot | m2-g8 | 1851/1834 | 1.9856 | 1.9674 | 0.93% |
| batch_m1 | 8 batch cells (B in {2,8,32,64}, 2 mixes) | forced 128 tokens both arms | = measured | = measured | 0.00% |

Table: **Fixed-length time ratio versus natural-stop visible-token goodput (issue #21).** The two ratios differ only through the tokens each arm delivers; where both arms deliver the same forced 128 tokens the gap is zero by construction.

The largest relative gap is **8.83%** (M1 gamma sweep, 1085 AR visible tokens against 997 spec) and the mean across the 16 rows is **2.44%**. Part of the literature's disagreement about "the" speedup of a pair is this denominator: the same run is 1.426x as a time ratio and 1.310x as a goodput ratio.

### Arrival-time decision rules

| rule | information | decisions correct (/16) | wrong engine | mean relative latency penalty |
|:--|:--|--:|--:|--:|
| Always AR | none (constant) | 3/16 (18.8%) | 13 | 54.4% |
| Always spec | none (constant) | 13/16 (81.2%) | 3 | 12.6% |
| Length-free decision rule | arrival only: prompt_tokens, batch, declared L=128 | 15/16 (93.8%) | 1 | 5.2% |

Table: **Constant and length-free arrival-time rules over the 16 held-out configurations (issue #21).** "Mean relative latency penalty" is the latency the chosen engine spends beyond the better one, relative to that better latency. The length-free rule sees only `prompt_tokens`, batch and a declared L=128.

These numbers discipline the paper's policy claims. **Always AR is right on 3/16 configurations (18.8%)** and **Always spec is right on 13/16 (81.2%)**, because 13 of the 16 held-out configurations favour speculation. A length-free rule reaches 15/16 (93.8%). **Any deployment claim must beat Always-spec, not merely beat Always-AR**, and the interesting content of a gate is in its wrong cell, not in its accuracy.

What a wrong decision costs:

* The calibrated model makes **1/16** sign errors, and that one error is a **near tie**: `batch-identical-B32-g3` is predicted at 0.9591 against a measured 1.0169. The mean decision loss over the 16 cells is **4.76 ms (0.10%)** and the worst is **76.09 ms (1.66%)**.
* The eight-record lookup is still a *smaller* budget than the 14-condition analytic fit (8 records versus 14 conditions), and the paper keeps reporting it as such rather than equalising the budget.
* The same-information affine baseline on the batch axis stays the sharpest attack: fitted on the same `B in {1,4,16}` cells it reaches **3.62%** MAPE against **3.72%** for the analytic model, with zero direction errors on both.

The transfer audit adds one more scope limit: the M2 zero-shot rows reuse M1's hardware constants and survival curve, so their error (MAPE 4.00%) is a cross-model *transfer* error, not a fit error, and `frozen_predictions_untouched = true`.


## Serving replay: same-trace counterfactuals

The replay itself is unchanged: 16 measured Stage 1 requests, draft-cost ratio 0.3290, warm-up 8 tokens, max batch 8, four trajectories. What changed is the *counterfactual*. The v1 metric compared each request against its own isolated AR service time, so queueing leaked into the difference. The same-trace counterfactual replays an Always-AR schedule over the identical arrivals, request ids, batch cap and sampler seed and joins on `request_id`; only that delta gets a win/loss verdict.

| trajectory | policy | goodput (tok/s) | vs AR | E2E P95 (ms) | TTFT P95 (ms) | wrong spec (v1) | net loss (v1) | same-trace wins / losses | same-trace net |
|:--|:--|--:|--:|--:|--:|--:|--:|:--|--:|
| poisson-load0.5 | AR | 39.48 | 1.000 | 2852.6 | 66.2 | 0 | 0 | 0 / 0 | **+0** |
| poisson-load0.5 | static gamma=3 | 39.48 | 1.000 | 1937.3 | 76.6 | 6 | 7 | 10 / 5 | **-5** |
| poisson-load0.5 | delayed gate | 39.48 | 1.000 | 2015.6 | 69.3 | 0 | 1 | 11 / 4 | **-7** |
| poisson-load0.5 | oracle | 39.48 | 1.000 | 1932.1 | 71.0 | 4 | 3 | 11 / 4 | **-7** |
| poisson-load0.95 | AR | 70.28 | 1.000 | 2859.3 | 66.7 | 0 | 0 | 0 / 0 | **+0** |
| poisson-load0.95 | static gamma=3 | 74.95 | 1.066 | 2020.9 | 71.0 | 6 | 6 | 11 / 5 | **-6** |
| poisson-load0.95 | delayed gate | 74.95 | 1.066 | 2039.7 | 84.4 | 0 | 3 | 9 / 7 | **-2** |
| poisson-load0.95 | oracle | 74.95 | 1.066 | 2004.3 | 128.0 | 4 | 7 | 9 / 7 | **-2** |
| bursty-load0.5 | AR | 24.13 | 1.000 | 2927.7 | 107.3 | 0 | 0 | 0 / 0 | **+0** |
| bursty-load0.5 | static gamma=3 | 24.13 | 1.000 | 2057.1 | 128.6 | 6 | 7 | 9 / 6 | **-3** |
| bursty-load0.5 | delayed gate | 24.13 | 1.000 | 2053.7 | 107.3 | 0 | 1 | 9 / 0 | **-9** |
| bursty-load0.5 | oracle | 24.13 | 1.000 | 2351.1 | 138.7 | 4 | 7 | 7 / 8 | **+1** |
| bursty-load0.95 | AR | 42.92 | 1.000 | 2934.5 | 107.3 | 0 | 0 | 0 / 0 | **+0** |
| bursty-load0.95 | static gamma=3 | 45.09 | 1.051 | 2063.9 | 128.6 | 6 | 7 | 11 / 5 | **-6** |
| bursty-load0.95 | delayed gate | 45.04 | 1.049 | 2060.5 | 107.3 | 0 | 1 | 10 / 1 | **-9** |
| bursty-load0.95 | oracle | 45.13 | 1.051 | 2357.9 | 138.7 | 4 | 7 | 9 / 7 | **-2** |

Table: **Serving replay, v1 and same-trace (E4, issue #17).** `wrong spec (v1)` is a *trigger* count of short requests that speculated, not a loss count. `net loss (v1)` is losses minus wins against isolated AR service time. `same-trace wins / losses` and `same-trace net` are the corrected readings; a negative net means speculative execution *won* on more requests than it lost.

| trajectory | policy | short-request same-trace wins / losses | short net | mean loss (ms) |
|:--|:--|:--|--:|--:|
| poisson-load0.5 | static gamma=3 | 2 / 4 | +2 | 12.71 |
| poisson-load0.5 | delayed gate | 3 / 3 | +0 | 13.24 |
| poisson-load0.95 | static gamma=3 | 3 / 4 | +1 | 22.42 |
| poisson-load0.95 | delayed gate | 1 / 6 | +5 | 58.48 |
| bursty-load0.5 | static gamma=3 | 1 / 5 | +4 | 24.23 |
| bursty-load0.5 | delayed gate | 0 / 0 | +0 | 0.00 |
| bursty-load0.95 | static gamma=3 | 3 / 4 | +1 | 21.49 |
| bursty-load0.95 | delayed gate | 1 / 1 | +0 | -1.00 |

Table: **Short-request behaviour under the same-trace counterfactual (issue #17).** The delayed gate trips no short-request trigger, yet the same-trace view still finds short requests it slows down (queueing behind the longer requests it accelerates) as well as ones it speeds up.

### The two claims that had to change

*The old text said the gate "eliminates all six wrongly speculated short requests".* The corrected reading: the baseline trigger count is 6 per trajectory and the gate's is **0**, but that zero is **structural, not measured**: `k_warmup == short_request_cutoff == 8`, so a request that ends inside the warm-up never speculates. 0 by construction when warmup_tokens >= cutoff_tokens: the policy emits gamma=0 for every round with generated_tokens < k_warmup and a request that ends inside the warm-up never speculates Under the same-trace metric the gate still loses 1..7 short requests per trajectory.

*The old text said the gate "cuts net speculative losses from 6--8 to 1--3".* Against the committed replay the v1 baseline range is in fact **6..7** and the gate's is **1..3**, so the upper bound of the published baseline range was off by one even before the metric is questioned. Under the same-trace metric the ranges are **-6..-3 for static gamma=3** and **-9..-2 for the gate**. Both are negative, i.e. on this workload a negative net means more requests won than lost, and the gate's same-trace net is *more negative* than static on some trajectories and less negative on others. The qualitative story reverses: on the metric that removes queueing, static speculation is not the net loser the v1 number suggested.

### Two modelling facts that scope the result

Every policy is charged the same measured per-question AR prefill (max over the admission batch). No policy may prefetch, warm, or extend prefill, and speculative prefill is not modelled.

The model has no explicit draft-prefill event. Speculative round cost comes from the measured round_scale(gamma); the one-off cost of building the drafter's KV for the prompt+warmup prefix on a delayed activation is NOT charged.

OracleController maximises per-round expected yield over round cost using hidden output length and the true acceptance curve. It is a myopic per-round greedy rule, not a proven global end-to-end goodput upper bound.

The model does not include: speculative prefill / drafter warm start outside a request; draft KV cache eviction, KV pressure or swap; a one-off draft-KV build cost on delayed activation (priced separately); continuous batching of newly arrived requests inside a running round; SLO attainment as a discriminating signal at this request count. Read with those exclusions, the replay supports one narrow claim: **on this 16-request workload, a delayed gate does not dominate static gamma=3 on goodput or E2E P95, and its apparent short-request safety is a property of the trigger design, not of measured same-trace harm.**


## Measurements on a second deployment: Apple M4

The M4 run is the frozen protocol executed on hardware that needed no cloud allocation, reported as its own evidence level and never pooled with the L4 calibration. The M1 pair moved to a 16 GiB Apple M4 with Metal, MLX 0.32.5 and MLX-LM 0.32.2, using public 4-bit weights (group size 64) and the stock greedy draft verifier at $\gamma=3$. Target and draft share identical tokenizer files. Both modes run the same resident target with a fresh KV cache per request; a seeded shuffle fixed within-pair arm order and both paths were warmed on a different prompt. The clock excludes model load and tokenization but includes prefill, decoding, online stop checks, generator shutdown and synchronization. Device, precision and engine change **together**: this tests whether a decision rule travels, not the causal effect of bandwidth or quantization.

### Varying one length at a time

Four fixed prompt endings were front-padded to exactly 256 tokens; for each we forced 12 output lengths from 2 to 256 with EOS suppressed, twice. The two passes share prompts in the bootstrap, so the intervals resample four prompts, not eight independent ones. The frozen L4 model predicts **1.035x** for M1 at four output tokens, i.e. that speculation already pays there. Measured, it is **0.761x** ([0.728, 0.795]); at 256 tokens it is still **0.933x** ([0.815, 1.071]). No tested length has a point estimate above one, and the 256 interval covers a win, so we claim a sub-parity curve, not a loss on every prompt. Holding output at 32 and raising input to 2,048, 4,096 and 8,192 tokens gives 0.805, 0.756 and 0.757. These are context-cost probes, not retrieval-quality measurements.

The alternative explanation for a sub-parity curve is that the 1.5B target is simply too small to amortize the draft on this device, where the four-bit kernel may already be latency-bound. We therefore ran a second, post-hoc sensitivity with the same draft, toolchain, precision and $\gamma$ taken from the L4 choice for M2 ($\gamma=5$), swapping in the 3B M2 snapshot and evaluating the same 96 fixed-length pairs, the same 100 NQ questions, and the 240 prespecified Spec-Bench held-out items. The larger target narrows the gap but does not restore the prediction: at four tokens it measures **0.898x** ([0.854, 0.938]) against a predicted **1.148x**, and only the 256-token cell reaches parity at **1.006x** ([0.819, 1.300]), whose interval spans 0.82--1.30. So the falsified quantity is the *level* of the short-output curve on this deployment, for both target sizes, not one small model's miss.

![Forced output length, both target sizes. Dashed lines are the frozen L4 model for the same pair, a different deployment and precision; they are reference, not predictions for this device. Whiskers resample the four paired prompts.](figures/length.svg)

### Natural stops and mixed tasks

We used the 100 frozen NQ-Open validation IDs, disjoint from the archived development and calibration sets, with five training demonstrations and a newline or EOS stop (32-token cap). For Spec-Bench we used **all 480 first turns**, 80 per family, without chat wrapping or reference answers, capped at **64 output tokens**; this is not the unrestricted or multi-turn leaderboard. Prompt plus cap never exceeded the 9,216-token limit (0/480 truncated), and every example is kept. Both arms reached the 64-token cap on 480/480 and 480/480 responses, so in practice this workload is a *fixed-length-64* test on realistic prompts, and it says nothing about the longer or unbounded outputs of the benchmark proper. Request rate counts one completed request regardless of response length; goodput counts retokenized visible text after stopping. Ratios are ratios of totals, not means of per-question ratios. Intervals are 2,000 seeded matched-prompt bootstrap draws, stratified by family for pooled Spec-Bench. They describe prompt variation, not hardware-to-hardware variation.

On NQ the spec/AR request-rate ratio was **0.760x** ([0.744, 0.775]); both arms delivered 533 visible tokens in total. P95 time to first token moved from 186 to 251 ms and P95 complete-request latency from 281 to 437 ms. 99/100 visible hashes agreed. Reloading both models in a fresh process and **reversing** within-pair arm order on the same questions reproduces the direction: 0.732x ([0.717, 0.746]), with 99/100 identical visible hashes. Normalized exact match against any gold alias was 11/100 for AR and 11/100 for drafting, with correctness differing on 0 questions. Because the runs store only hashes of the answer text, no lenient or partial-credit score exists and none is claimed; the diagnostic establishes parity between arms, not benchmark quality. Gold aliases were joined after timing and never used to generate or stop a response.

On the complete Spec-Bench workload the ratio was **0.784x** ([0.777, 0.792]), with visible-token goodput equal to 0.784x because both arms deliver the same text on 445/480 prompts. No family clears parity: the best is math reasoning at 0.901x and the worst is qa at 0.643x. The 3B target on the 240 held-out items gives 0.881x ([0.866, 0.895]) and 0.817x on NQ, against 1.000x for the 1.5B target on those same 240 items.

![Paired request-rate ratios with prompt-bootstrap intervals. Multi-turn is the first turn only. Dots below the fourth row are Spec-Bench families for the 1.5B target; the 3B row pools the 240 held-out items.](figures/workloads.svg)

### Does a cheap policy find the working region?

For a counterfactual routing check we split Spec-Bench into the prespecified 40 calibration and 40 test items per family. From the 240 calibration pairs, a static rule picks the arm with the lower total elapsed time, and a two-leaf rule minimizes the same quantity over cuts on **input-token count alone**. The cheap rule learns to use AR at every input length, the same choice as the static rule (AR), and it needs no task label, answer length or future acceptance at evaluation. This recomputation is part of the generator: `paper/audit_sections.py` re-reads `m4-spec_bench-1.jsonl` and `m4-nq_open-1.jsonl` and re-derives the split, the fit and the held-out score on every build, so the table below cannot drift from the raw pairs. We then sum the actual isolated-request times of the chosen arms on the held-out items. This scores a routing decision on measured potential outcomes; it does not run a mixed-policy server and says nothing about switching overhead or queue tails.

| Rule | Spec-Bench test rate vs AR | Draft chosen (/240) | NQ rate vs AR | Draft chosen (/100) |
|---|---:|---:|---:|---:|
| Always AR | 1.000x | 0 | 1.000x | 0 |
| Always draft | 0.784x | 240 | 0.760x | 100 |
| Calibration-static | 1.000x | 0 | 1.000x | 0 |
| Prompt split | 1.000x | 0 | 1.000x | 0 |
| Per-pair hindsight | 1.003x | 12 | 1.000x | 0 |
: Offline selection over paired measurements. Hindsight reads both elapsed times, so it benefits from timing noise and is not deployable.

The informative part is the size of the gap. On this deployment hindsight can improve on "always AR" by only 0.25% on Spec-Bench and 0.00% on NQ, and the calibration-static rule captures 0.0% of that on Spec-Bench. When speculation is broadly sub-parity the arm-selection problem degenerates to arm rejection, and a single signed decision is enough. That is a weaker achievement than a controller, and we report it as such: the earlier L4 analysis had real room between static and hindsight, and this deployment does not.

### A stronger baseline for the batch axis

A reviewer's natural objection to the calibrated model is that a few fitted constants would do as well. We tested that directly on the L4 batch data. Separately for the AR and drafting arms, and separately per prompt mix, we fit $T(B)=a+bB$ by ordinary least squares on exactly the cells the analytic model uses, $B\in\{1,4,16\}$, and predict speedup as the ratio of fitted times. On the eight excluded cells the affine fit reaches **3.62%** MAPE against **3.72%** for the analytic model, and both get every sign right. The analytic model is not more accurate on this grid; it is more *transferable*, because the affine fit must be refitted for each mix and cannot answer a query about an unseen model size or draft length. We report the comparison as a negative result for the stronger claim, and the paper's defensible position is the narrower one: the operator decomposition organizes several axes coherently, and its accuracy advantage is not established at the batch level.

![L4 held-out batch sizes, heterogeneous prompt mix. Predictions come from the calibration grid; segments connect points and are not a model.](figures/batch.svg)


## Traceability of every table

No measured number in this section is hand-typed. The blocks above are generated by `python paper/results_section.py`, which composes `paper/audit_sections.py` over the committed audit JSONs; `paper/assemble.py` splices the result into `paper/manuscript.md` between the `BEGIN MEASURED` / `END MEASURED` markers, and `python paper/results_section.py --check` fails if the checked-in file drifts from a fresh generation.

['| table / claim | committed raw artifact | exact reproduction command |', '|:--|:--|:--|', '| L4 fixed-length curve + L=4 contrast (issue #14) | `results/v2_paper/prospective/l4-shapes-1-{M1,M2}.summary.json` | `python code/paper_paired_summary.py results/v2_paper/prospective/l4-shapes-1-M1.jsonl --out results/v2_paper/prospective/l4-shapes-1-M1.summary.json` |', '| Prospective coverage matrix (issue #14) | `results/v2_paper/prospective/*.summary.json, results/v2_paper/prospective/CAMPAIGN.md` | `python -m unittest tests.test_paper_measurements` |', '| Two-denominator cross-GPU table (issue #13) | `results/v2_paper/paper_cross_gpu_audit.json` | `python code/paper_cross_gpu_audit.py --check` |', '| Divergence, answer quality, stop artefact (issue #16) | `results/v2_paper/paper_quality_audit.json` | `python code/paper_quality_audit.py --check` |', '| Same-trace serving replay (issue #17) | `results/v2_paper/serving_replay.json` | `python code/serving_replay.py smoke` |', '| KV traffic / F_eff / tau_step / survival / reconciliation (issues #18, #19) | `results/v2_paper/stage1_l4_calibration.json, results/v2_paper/frozen_model_snapshot.json` | `python code/calibrate_stage1.py` |', '| Engine sign flip, intervals, config audit (issue #20) | `results/v2_paper/paper_engine_signflip_audit.json` | `python code/paper_engine_signflip_audit.py --check` |', '| Estimands, metric gap, arrival-time rules (issue #21) | `results/v2_paper/heldout_metric_audit.json` | `python code/heldout_metric_audit.py` |', '| M4 deployment transfer, routing, affine batch baseline | `results/v2_paper/prospective/m4-*.summary.json, results/v2_paper/paper_batch_baseline.json` | `python code/paper_figures.py && python paper/results_section.py` |', '| Archive evidence (E1/E2 archive numbers) | `results/v2_paper/paper_archive_evidence.json` | `python code/paper_archive_evidence.py --check` |']

: **Every table traces to a committed artifact and a command (Issue #14).**

Raw files read to produce this section:

* `code/stage1_l4_experiment.py`
* `results/paired-benchmark-data.zip`
* `results/v2_paper/frozen_model_snapshot.json`
* `results/v2_paper/hardware_profile_l4.json`
* `results/v2_paper/heldout_metric_audit.json`
* `results/v2_paper/paper_batch_baseline.json`
* `results/v2_paper/prospective/a100-natural-1-M1.jsonl`
* `results/v2_paper/prospective/a100-natural-1-M2.jsonl`
* `results/v2_paper/prospective/a100-shapes-1-M1.jsonl`
* `results/v2_paper/prospective/a100-shapes-1-M2.jsonl`
* `results/v2_paper/prospective/l4-shapes-1-M1.jsonl`
* `results/v2_paper/prospective/l4-shapes-1-M2.jsonl`
* `results/v2_paper/prospective/t4-shapes-1-M2.jsonl`
* `results/v2_paper/prospective/t4-shapes-1.jsonl`
* `results/v2_paper/stage1_l4_calibration.json`
* `results/v2_paper/stage1_l4_results.json`

: **Files hashed by the audits above.** The audits verify each SHA-256 and refuse to run on a mismatch, so a table cannot silently outlive its data.


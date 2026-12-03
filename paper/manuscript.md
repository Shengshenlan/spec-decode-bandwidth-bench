---
title: "When Does Speculative Decoding Pay? A Matched-Prompt Measurement and Calibration Study"
author: "Anonymous Authors"
date: ""
abstract: |
  Speculative decoding is often evaluated as if its speedup were a property of the model pair and the available memory bandwidth. We measure one pair (Qwen2.5-1.5B target, Qwen2.5-0.5B draft) on one NVIDIA L4 with identical tokenized prompts and find that the sign of the effect depends on the engine stack: on GSM8K, spec/AR goodput is 0.805 under HF SDPA, 1.020 under vLLM eager, and 1.577 under vLLM CUDA Graph; on NQ-Open it is 0.499, 0.412, and 0.645. A layer-wise weight-delivery hook reproduces a 1.223x gain at a nominal 40 GB/s on a T4 and recovers 85.2% [82.6, 87.6] of the 80 GB/s AR throughput on GSM8K, but it throttles only decoder-block weights: 15.1% of target and 27.6% of draft weight bytes (chiefly lm_head and embeddings) remain on the native path, and throttled delivery is only 27--58% of request time. The "40 GB/s" label is therefore not a whole-model bandwidth, and 85.2% of an already-throttled AR baseline is 40.2% of native AR. An operator-separated roofline model, calibrated on 14 conditions and tested on 16 held-out conditions, predicts spec/AR speedup with 4.85% pooled MAPE and zero direction errors (eight-record lookup: 21.4%, three errors), but fails on the draft-length tail (gamma-only R-squared -1.24) and overpredicts natural NQ-Open rows by 60--73%. In a discrete-event replay over 16 measured requests, a delayed gate removes all six wrongly speculated short requests and cuts net speculative losses from 6--8 to 1--3, yet does not dominate static gamma=3 on end-to-end P95. We then ran the frozen prospective protocol on a second deployment, a 4-bit MLX pair on Apple M4. There the model's central conditional prediction fails: speculation is below parity at every forced output length for both target sizes (0.761x at 4 tokens and 0.933x at 256 for the 1.5B target), and on 100 held-out NQ-Open questions and 480 Spec-Bench first turns the ratios are 0.760x and 0.784x with prompt-bootstrap intervals below one. Speculative decoding is an engine-overhead phenomenon as much as a bandwidth one, software weight throttling overstates bandwidth recovery, and a calibrated crossover does not transfer across deployments without re-measurement.
keywords: "speculative decoding; memory bandwidth; roofline model; measurement; serving"
reference-section-title: References
link-citations: true
---

# Introduction

Autoregressive decoding of a large language model is memory-bound at small batch: each generated token reads the model weights and the KV cache but performs relatively little arithmetic [@pope2023scaling; @williams2009roofline]. Speculative decoding exploits this asymmetry. A small draft model proposes a block of tokens; the target model verifies the block in one forward pass; accepted tokens are kept and the target's correction token is appended [@leviathan2023; @chen2023spec]. If the draft is cheap and acceptance is high, the target performs fewer weight reads per emitted token. The idea has produced a large family of drafters, verifiers, and serving policies [@miao2024specinfer; @cai2024medusa; @li2024eagle; @fu2024lookahead; @he2024rest; @kim2023bild; @mamou2024dynamic].

The standard evaluation reports a speedup for a model pair on a benchmark, with the engine and the bandwidth regime held fixed. That presentation invites two inferences that this paper tests. The first is *engine invariance*: if speculation mainly recovers memory bandwidth, its sign should not reverse when the same prompts and the same GPU are run through a different engine stack. The second is *construct validity of bandwidth emulation*: if a software hook delivers weights at 40 GB/s instead of 80 GB/s, the resulting comparison should be interpretable as a bandwidth intervention. Both inferences are plausible; both are incomplete.

We study a single concrete setting: Qwen2.5-1.5B-Instruct as the target and Qwen2.5-0.5B-Instruct as the draft [@qwen2024report], on an NVIDIA L4, with 16 development prompts (8 GSM8K, 8 NQ-Open) [@cobbe2021gsm8k; @kwiatkowski2019nq]. The study is deliberately narrow. It is not a leaderboard of drafters, and it does not propose a new drafting algorithm. It is a measurement-validity study with four falsifiable questions.

**RQ1 (engine invariance).** Holding model pair, tokenized prompts, GPU, dtype, and decoding parameters fixed, does the sign of spec/AR goodput change across engine stacks? *Falsifier:* a sign reversal under matched prompts. *Result:* yes. On GSM8K the ratio moves from 0.805 (HF SDPA) to 1.020 (vLLM eager) to 1.577 (vLLM CUDA Graph); on NQ-Open it remains below one for M1 (0.499, 0.412, 0.645). The engine-invariance hypothesis is false.

**RQ2 (surrogate validity).** Does a layer-wise weight-delivery hook implement a whole-model bandwidth intervention at its nominal rate? *Falsifier:* weight bytes outside the hook, or request time not dominated by throttled delivery. *Result:* 15.1% of target and 27.6% of draft weight bytes are outside the hook, and throttled delivery accounts for 27--58% of request time depending on rate and arm. The "40 GB/s" label is a property of the throttled stream, not of the device's full-model bandwidth. The headline 85.2% recovery is real but is measured against an already-throttled AR baseline; it is 40.2% of native AR.

**RQ3 (held-out prediction).** Can an operator-separated roofline model, fitted without held-out gammas, batch sizes, or the second target, predict held-out spec/AR speedup and beat an eight-record lookup table? *Falsifier:* worse pooled error or direction accuracy, or a negative R-squared on a split. *Result:* partial. Pooled over 16 configuration holdouts, the model reaches 4.85% MAPE with 0/16 direction errors, versus 21.4% and 3/16 for the lookup. But the gamma-only split has R-squared -1.24, the model overpredicts gamma=5 and gamma=8, and a post-hoc NQ-Open check is 60--73% too high. The model is useful for interpolation, not for the draft-length tail or for task-conditional short answers.

**RQ4 (policy dominance).** In a no-leakage discrete-event replay, does a delayed speculation gate dominate a static draft length on goodput and tail latency while avoiding wrong speculation? *Falsifier:* no tail or goodput advantage, or higher net loss. *Result:* no. The gate eliminates all six wrongly speculated short requests and reduces net speculative losses from 6--8 to 1--3, but its goodput equals static gamma=3 and its end-to-end P95 is 0.9% worse on the Poisson high-load trajectory and 0.2% better on the bursty one. It is a safety/latency trade, not a dominant policy.

These results support a simple thesis. In this regime, speculative decoding pays when the engine's fixed per-round overhead is small relative to the target work it replaces, when the batch is small enough that the target remains bandwidth-bound, and when the output is long enough that the amortized draft and verification cost is recovered. It does not pay merely because a device has low bandwidth, and a software throttle does not turn a device into a low-bandwidth device.

The paper makes five contributions. (i) A matched-prompt, cross-engine measurement that isolates a factor usually held fixed and exhibits a sign reversal. (ii) A byte- and time-level audit of the weight-delivery surrogate, including the lm_head/embedding leak and the difference between a stream rate and a whole-model bandwidth. (iii) A position-prefix survival estimator that removes the bias of the aggregate accepted/drafted ratio (16.7% on GSM8K, 26.1% on stop-controlled NQ-Open) and quantifies the between-question Jensen gap. (iv) A leakage-free operator-separated roofline calibration with explicit held-out gates, an eight-record lookup baseline, and published negative results, including a matched-grid affine fit that is slightly *more* accurate than the analytic model on the batch axis. (v) An executed prospective test on an independent deployment that falsifies the model's short-output conditional prediction, together with the archive audit that shows the same contradiction was already visible in eight NQ-Open rows.

The scope is intentionally bounded. The Stage 1 measurements are 16 prompts on one L4 session. The archival T4 results are 32 questions per task and use a software hook, not a DRAM clock change. The replay is a discrete-event replay, not a live service. The prospective measurements are one independent deployment and two target sizes, with hardware, engine and precision changing together, so they establish that the rule does not travel, not why. The cloud slices of the same protocol never allocated a GPU, so no L4, T4 or A100 prospective timing exists in this paper. We report those boundaries as part of the result rather than as a footnote.

# Related Work and Novelty

**Speculative decoding.** Leviathan et al. formalize draft-then-verify decoding and show that the expected number of tokens per round depends on the acceptance rate and the draft length [@leviathan2023]. Chen et al. independently propose speculative sampling and demonstrate latency reductions for large models [@chen2023spec]. Subsequent work reduces draft cost or raises acceptance: SpecInfer verifies tree-structured token candidates from multiple draft models [@miao2024specinfer]; Medusa replaces the separate draft model with multiple decoding heads and tree attention [@cai2024medusa]; EAGLE drafts in the target's feature space [@li2024eagle]; Lookahead decoding generates candidates in parallel without a draft model [@fu2024lookahead]; REST retrieves draft tokens from a datastore [@he2024rest]; Big Little Decoder couples a small model with a fallback criterion [@kim2023bild]; and dynamic-lookahead methods vary the speculation length rather than fixing it [@mamou2024dynamic]. Empirical analyses also examine when the theoretical gain survives system overhead [@yan2025decoding].

**Bandwidth and roofline models.** The roofline model bounds performance by memory bandwidth and peak compute [@williams2009roofline]. Pope et al. analyze memory-bandwidth-limited Transformer inference and show why batching raises arithmetic intensity [@pope2023scaling]. vLLM/PagedAttention shows that KV-cache management and serving scheduling materially change throughput [@kwon2023vllm]. These works motivate our operator-separated cost model, but they do not answer the measurement question: whether a particular speculative-decoding comparison is a bandwidth comparison.

**Novelty relative to this literature.** We do not propose a faster drafter. The new element is the combination of four measurements that are usually reported separately: (i) matched prompts across HF SDPA, vLLM eager, and vLLM CUDA Graph, which turns the engine from an implicit constant into a manipulated factor; (ii) a byte- and time-level audit of a weight-delivery surrogate, which quantifies what the surrogate does *not* throttle; (iii) a prefix-survival estimator and a leakage-free calibration that reports held-out R-squared and direction errors rather than only mean error; and (iv) a replay that separates wrong speculation from throughput and tail latency. Each component is small. Together they change how a headline such as "speculation recovers 85% of bandwidth" should be read.

# Evidence Ledger and Method

## Evidence levels

The paper uses six evidence levels. Every quantitative statement is tagged with one of them, and no statement is promoted from a lower to a higher level. Table 1 is the ledger.

| Level | What was measured | System | Role in this paper | Not evidence for |
|:--|:--|:--|:--|:--|
| E0 | 16 matched prompts, 8 GSM8K + 8 NQ-Open, gamma in {0,1,2,3,5,8}, batch 1; HF SDPA, vLLM eager, vLLM CUDA Graph | L4, BF16, vLLM 0.34.0, torch 2.14.0+cu130 | primary engine-axis, gamma, and batch results | production serving; other GPUs; other model pairs |
| E1 | 32 paired GSM8K, 32 NQ-Open, 32 stop-controlled NQ-Open; native, 80, and 40 GB/s labels; AR and spec | T4, FP16, HF SDPA | archival effect size and losslessness | physical DRAM bandwidth; whole-model bandwidth |
| E2 | layer-wise weight delivery at 80 and 40 GB/s | T4 software hook | audit of what the hook throttles | a device bandwidth knob |
| E3 | operator-separated roofline plus prefix survival, fitted on 14 conditions, tested on 16 | L4 constants | held-out prediction, B_crit, short-output probe | measured crossover; task-conditional NQ prediction |
| E4 | four discrete-event replays, 12 policies, 16 requests each | replay of E0 | policy trade-offs | live serving; SLO attainment at scale |
| E5 | frozen prospective protocol, executed on one independent deployment: 96 forced-length pairs, 240 forced-length pairs at a second target size, 100 NQ-Open pairs twice, 480 Spec-Bench first turns, 240 held-out routing items | Apple M4, 4-bit MLX, MLX-LM 0.32.2 | falsified conditional prediction; deployment-transfer failure | an L4/T4 replicate; a bandwidth or quantization effect; production serving |
| E6 | frozen L4/T4/A100 slices of the same protocol, plus temperature sensitivity | vLLM on cloud GPU | the still-unmeasured part | a completed result |

Table: **Evidence ledger.** E0--E5 are reported here; E6 is specified and not reported, because every attempted cloud allocation failed before any request ran. A result is never used outside the row that produced it, and E5 is never pooled with E0--E4.

## Models and prompts

The target is Qwen2.5-1.5B-Instruct (28 layers, hidden size 1536, 2 KV heads, 151936-token vocabulary, tied embeddings; 1.310B parameters inside `model.layers` and 233.4M in the tied head) and the draft is Qwen2.5-0.5B-Instruct (24 layers, hidden size 896, 2 KV heads; 357.9M layer parameters and 136.1M in the tied head) [@qwen2024report]. The 3B target used for zero-shot transfer is Qwen2.5-3B-Instruct. All Stage 1 runs are greedy (temperature 0), batch 1, with the prompt tokenized once and the same token IDs passed to every arm.

The 16 development prompts are eight GSM8K questions and eight NQ-Open questions. Mean prompt length across the 16 is 547.9 tokens (GSM8K 975.1, NQ-Open 120.8). NQ-Open uses natural stop strings; GSM8K uses the dataset's answer format. The archive additionally contains 32 GSM8K questions, 32 NQ-Open questions, and a 32-question NQ-Open stop-control run. NQ-Open answers are short: the M1 CUDA-Graph gamma=3 arm averages 5.9 raw output tokens on NQ-Open versus 121.2 on GSM8K. That difference is central to the results.

## Measurement protocol and metrics

Stage 1 uses a warmed vLLM engine and the step interface: a request is added, the engine is stepped until it reports `finished`, and the stopwatch starts after tokenization. CUDA Graph is the vLLM default mode; "eager" is `cudagraph_mode=NONE`. The HF arm uses Transformers 4.57.6 with SDPA and the same draft model. The archive uses Transformers 4.57.6 and lm-evaluation-harness 0.4.9.2 [@wolf2020transformers; @evalharness]. All archive runs use SDPA because early FP16 eager runs produced non-finite logits on long prompts.

We report four throughput quantities: raw tokens/s (including stop strings and special tokens), visible-token goodput/s (the tokens a user would see), completed questions/s, and request P95. For batch runs, goodput is the aggregate over the batch. We also report acceptance as aggregate accepted/drafted tokens, mean committed tokens per verification round, TTFT, and ITL P95. The distinction between raw and visible tokens matters: a stop string can be drafted, accepted, and then removed from the visible answer, so raw-token throughput can exceed question throughput even when the answer is unchanged.

Matched prompts mean identical token IDs, not identical continuations. Greedy decoding on different attention kernels can select different tokens; Stage 1 GSM8K outputs differ in mean length across engines (121--150 tokens), and the archive's three losslessness levels (answer, visible text, raw token hash) are reported separately. Throughput ratios are therefore descriptive of the measured arms, not a controlled decomposition of output length.

## Hardware and its ordering

Table 2 lists the measured hardware constants. Two facts matter for interpretation. First, the L4 has 1.86x the FP16 peak of the T4 (121 versus 65 TFLOPS) but 4.0% *lower* measured copy bandwidth (230.5 versus 240.2 GB/s). A lower or newer SKU is not a bandwidth ordering. Second, at M=1 the measured linear-layer efficiency is 0.249 TFLOPS on the L4 in BF16 (0.21% of peak) and 0.236 TFLOPS on the T4 in FP16 (0.36% of peak); the lm_head alone reads 0.467 GB per forward and takes 1.85 ms on the L4 and 1.80 ms on the T4, i.e. 252 and 260 GB/s. These are the numbers the roofline model uses, not nameplate bandwidth.

![**Hardware skinny-GEMM and head share.** Measured copy and read-only bandwidth for the T4 and L4, effective linear-layer throughput at M=1..128, and the lm_head/decoder-weight share. The L4's lower copy bandwidth and the 15.1%/27.6% head shares are the two hardware facts that most affect the bandwidth interpretation.](../results/v2_paper/figs/fig2_hardware_skinny_gemm.svg)

| Device | Precision | FP16 peak (TFLOPS) | Copy BW (GB/s) | Read-only BW (GB/s) | tau_launch (us) | Attention BW (GB/s) | F_eff at M=1 (TFLOPS) | F_eff at M=128 (TFLOPS) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| T4 | FP16 | 65.0 | 240.2 | 269.9 | 8.03 | not used | 0.236 | 24.67 |
| L4 | BF16 | 121.0 | 230.5 | 257.5 | 8.37 | 176.9 | 0.249 | 29.25 |

Table: **Measured hardware constants.** T4 numbers are FP16 (the archive's precision); L4 numbers are BF16 (Stage 1's precision). Copy bandwidth is a read-write stream; read-only bandwidth is higher. `tau_launch` is the queue-side per-kernel dispatch cost, not the full launch-plus-sync round trip (19.5 us on the L4). The L4's attention bandwidth is lower than its copy bandwidth because KV traffic is not a pure stream. `F_eff` is the measured aggregate of the decoder linear layers including the lm_head for the full forward; the calibrated model applies it to layer parameters and times the lm_head separately from its measured wall time.

## Measurement pitfalls

Five pitfalls recur in this study; each is a result, not an anecdote.

1. **Stop strings change the denominator.** In the uncontrolled NQ-Open archive run, speculation emits 3.59 raw tokens per question versus 5.375 for AR, and only 20/32 answers match. The stop-control run makes the visible length 6.0 versus 5.375 and raises answer matches to 31/32. The visible length rises by 11.6%, so a raw-token rate can look better than a question rate; at 80 GB/s the stop-control spec arm is 0.738 of AR in raw tokens/s and 0.661 in completed questions/s. A short-answer speedup must be reported per completed question, not per token.
2. **Aggregate acceptance is not a per-position hazard.** The old formula `(1 - alpha^(gamma+1)) / (1 - alpha)` with `alpha = sum(accepted)/sum(drafted)` treats an average as a conditional probability. On GSM8K it undercounts round yield by 16.7% (2.631 versus 3.158 tokens/round); on stop-controlled NQ-Open it undercounts by 26.1% (1.525 versus 2.065). The identity `mu(gamma) = 1 + sum_j S_j` is exact once per-round commits are logged.
3. **Averages of per-request means are not aggregate rates.** The M1 gamma=3 arm has a token-weighted mean of 3.12 committed tokens per round, but the unweighted mean of per-request means is 2.35 because short NQ requests contribute few rounds. Acceptance and yield must be token-weighted.
4. **Batch stragglers and run variance are large.** In the heterogeneous batch arm, the minimum and maximum commits per round differ by 1.32 tokens on average. The archival T4 matrix contains a compile-enabled B=1 spec cell that accepted 0 of 2,265 drafts in three repetitions (8.3--8.7 tokens/s), and a B=4 spec cell with a 3.07x spread across repetitions. Single-run spec numbers are not reliable.
5. **Bitwise equality is too strong.** On GSM8K, 32/32 answers and 29/32 visible texts match native AR, but only 19/32 raw output-token sequences match. On stop-controlled NQ-Open, 31/32 answers, 31/32 visible texts, and 19/32 raw sequences match. Raw-token mismatch is a tokenization/stop artifact, not evidence of a wrong answer; answer mismatch is the stronger signal.

# An Operator-Separated Roofline Model

## Prefix survival

Let `S_j` be the probability that the first `j` drafted tokens are accepted, with `S_0 = 1`. If a full round always commits the accepted prefix plus one target token, the expected committed tokens per round is

$$\mu(\gamma) = 1 + \sum_{j=1}^{\gamma} S_j. \qquad (1)$$

This is an identity, not a model. The old geometric formula is the special case of a constant conditional hazard `alpha` applied to an *aggregate* accepted/drafted ratio; it is biased whenever acceptance varies by position or by question. We fit a constant-hazard curve `S_j = alpha^j` from the measured mean accepted tokens, a one-parameter curve consistent with the one moment the archive stores. The fitted gamma=3 curve is `[0.7988, 0.6982, 0.6037]`; the tail ratio beyond the measured positions is 0.8693, and the resulting mean yield is 3.1006. The curve shape is falsifiable once per-position logs exist; the archive's round totals identify only the sum.

Between-question heterogeneity adds a Jensen gap. Because `mu(alpha)` is convex, `E[mu(alpha_q)] >= mu(E[alpha_q])`. On GSM8K the gap is 0.0268 tokens/round (per-question alpha mean 0.7244, CV 0.1273); on stop-controlled NQ-Open it is 0.0976 (mean 0.3836, CV 0.5404). The gap is small relative to the naive-formula bias, but it shows that between-question heterogeneity is real; within-sequence clustering remains unobserved.

## Cost model

For a linear operator with `M` tokens, weight bytes `W`, and `P` parameters, the operator time is

$$T_{\mathrm{linear}}(M) = \max\left(\frac{W}{BW_{\mathrm{eff}}}, \frac{2 P M}{F_{\mathrm{eff}}(M)}\right). \qquad (2)$$

The lm_head uses its measured time at `M <= 128` and the same max form above that. Attention moves `KV_bytes_per_token * (t + B k)` bytes at a measured attention bandwidth. A decode step is

$$\begin{aligned}
T_{\mathrm{step}}(B,t,k) = {} & T_{\mathrm{linear}}(Bk) + T_{\mathrm{head}}(Bk) \\
 & + T_{\mathrm{attn}}(B,t,k) + \tau_{\mathrm{step}}(B).
\end{aligned} \qquad (3)$$

with $\tau_{\mathrm{step}}(B) = \tau_0 + \tau_{\mathrm{seq}} B$. An AR request with prompt length `t0` and output length `L` costs

$$T_{\mathrm{AR}} = \frac{B t_0}{R^{\mathrm{AR}}_{\mathrm{prefill}}} + (L-1)\,T_{\mathrm{step}}(B,t,1). \qquad (4)$$

A speculative round drafts `gamma` tokens with the draft model and verifies `gamma+1` with the target:

$$\begin{aligned}
T_{\mathrm{round}} = {} & \sum_{j=0}^{\gamma-1} T^{\mathrm{draft}}_{\mathrm{step}}(B,t+j,1) \\
 & + T^{\mathrm{target}}_{\mathrm{step}}(B,t,\gamma+1) + \tau_{\mathrm{step}}(B) \\
 & + \tau_{\mathrm{round,seq}} B + \tau_{\mathrm{launch}}.
\end{aligned} \qquad (5)$$

The expected number of rounds $E[R(L)]$ is computed by exact dynamic programming over the commit distribution implied by $S_j$; the request cost is prefill plus $E[R(L)]\,T_{\mathrm{round}}$. The speedup is $T_{\mathrm{AR}}/T_{\mathrm{spec}}$. $B_{\mathrm{crit}}$ solves speedup $=1$ for batch size; the short-output probe solves it for $L$ at a fixed 256-token prompt. Decode-only speedup excludes prefill and is reported only as a diagnostic.

The calibrated constants are `tau0 = 0.714 ms`, `tau_seq = 0.201 ms/sequence`, `tau_round_seq = 0.722 ms/sequence`, prefill rates 17,273 AR and 14,016 spec tokens/s, and the L4 constants in Table 2. The fit uses only vLLM CUDA Graph rows with gamma in {0,3} and B in {1,4,16}: 14 conditions. Held-out gammas {1,2,5,8}, batch sizes {2,8,32,64}, and all M2 rows never enter the fit. The eight-record lookup baseline uses exactly eight records (B in {1,16}, identical/diverse, gamma in {0,3}) and predicts a held-out condition from the nearest budget cell. It is the deployed controller's alternative, but it is not measurement-matched: the analytic fit uses 14 conditions and the lookup uses a subset of eight.

## What the model does not assume

The model does not assume that acceptance is constant across tasks, that the engine is fixed, or that output length is known at arrival. It *does* assume that the fitted survival curve applies to the condition being predicted, that `F_eff` measured on the target transfers to the draft, and that prefill throughput is a stable constant. All three are approximations; the survival-transfer assumption is the one that fails on NQ-Open. The model is a conditional prediction given a measured output length, not an online predictor. The replay's gate is the online counterpart; it uses request features and a fixed eight-token warmup, not the realized output length.

# Results

## The archival T4 result: what 85% does and does not mean

The archive pairs 32 GSM8K questions and 32 stop-controlled NQ-Open questions under native HF SDPA, an 80 GB/s weight-delivery label, and a 40 GB/s label, each with AR and gamma=3 speculation. Table 3 reports the throughput and tail. Three observations are immediate.

| Task | Rate | AR tok/s | Spec tok/s | Spec/AR | AR q/s | Spec q/s | P95 AR (s) | P95 Spec (s) | Answer match |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| GSM8K | native | 27.811 | 21.522 | 0.774 | 0.2230 | 0.1708 | 8.68 | 10.41 | 32/32 |
| GSM8K | 80 | 13.121 | 14.339 | 1.093 | 0.1052 | 0.1138 | 18.78 | 15.78 | 32/32 |
| GSM8K | 40 | 9.136 | 11.175 | 1.223 | 0.0732 | 0.0887 | 27.04 | 20.61 | 32/32 |
| NQ-stop | native | 25.857 | 14.607 | 0.565 | 4.811 | 2.434 | 0.423 | 0.778 | 31/32 |
| NQ-stop | 80 | 12.981 | 9.583 | 0.738 | 2.415 | 1.597 | 0.879 | 1.034 | 31/32 |
| NQ-stop | 40 | 8.893 | 7.281 | 0.819 | 1.654 | 1.213 | 1.313 | 1.388 | 31/32 |

Table: **Archival paired results (E1).** Rates 80 and 40 are labels on the throttled weight stream, not whole-model bandwidth. `q/s` is completed questions per second. The native arm is the same HF SDPA implementation without the hook. Answer match is exact match to the native AR answer, not gold correctness.

First, native speculation is slower than native AR on both tasks: 0.774 on GSM8K and 0.565 on NQ-Open. The hook changes the GSM8K sign (1.093 at 80, 1.223 at 40) but never lifts NQ-Open above one. The difference is output length: GSM8K averages 124.7--126.0 tokens, NQ-Open 3.6--6.0. Speculation's fixed per-round cost is amortized over long outputs and is not amortized over five-token answers. The NQ-Open sign is therefore not a bug in the hook; it is consistent with the cost model's output-length term.

Second, the headline recovery number is a ratio between two throttled arms. Speculation at 40 reaches 11.175 tok/s, which is 85.2% [82.6, 87.6] of AR at 80 (13.121 tok/s), a 95% paired bootstrap over the 32 GSM8K questions. But AR at 80 is itself only 47.2% of native AR (13.121/27.811), and spec at 40 is 40.2% of native AR (11.175/27.811). "Recovers 85% of bandwidth" is a statement about an already-throttled baseline; it is not a statement that speculation restores 85% of native throughput. The distinction is not semantic: a reader who takes 85% as a fraction of the 2x bandwidth loss will overestimate the absolute benefit by more than a factor of two.

Third, throughput recovery does not imply tail recovery. On GSM8K, AR at 80 has P95 18.78 s and spec at 40 has 20.61 s, 9.7% worse, despite the 85.2% throughput ratio. On stop-controlled NQ-Open the P95 ratio is 0.879/1.388 s, 57.9% worse. A policy that improves mean throughput while worsening the tail is a poor fit for a latency SLO; the archive does not measure an SLO, but it shows why one cannot infer one from the throughput ratio.

### What the hook actually throttles

The hook intercepts the per-layer weight delivery of `model.layers` and sleeps to enforce a byte rate. It does not intercept the tied lm_head/embedding matrix, the KV cache, attention, or the compute kernels. Table 4 reconstructs the byte stream from the 12 logged trials.

| Arm | Total time (s) | Throttled delivery (s) | Delivery share | Throttled bytes (GB) | Untracked head bytes (GB) | Untracked share |
|:--|--:|--:|--:|--:|--:|--:|
| AR, 80 | 20.11 | 8.40 | 41.8% | 670.9 | 119.5 | 15.1% |
| AR, 40 | 28.80 | 16.80 | 58.3% | 670.9 | 119.5 | 15.1% |
| Spec, 80 | 14.78 | 4.01 | 27.1% | 319.5 | 86.0 | 21.2% |
| Spec, 40 | 18.45 | 8.00 | 43.4% | 319.5 | 86.0 | 21.2% |

Table: **Weight-delivery accounting (E2).** "Throttled bytes" counts only the per-layer tensors the hook intercepts; "untracked head bytes" is the tied lm_head/embedding traffic that remains at native speed. Delivery share is throttled delivery time divided by total request time; the remainder is compute, attention, the unthrottled head, and launch overhead. Bytes are for the full 256-token run, not per token.

The target's untracked share is 15.1% (0.4667 GB of head bytes against 2.6207 GB of layer bytes per forward); the draft's is 27.6% (0.2723 against 0.7158). In the speculative arm the two models' bytes combine to a 21.2% run-weighted untracked share (target and draft forward counts differ). The audit's `rate * throttled_share` values (33.9 GB/s target, 29.0 GB/s draft at the 40 label) are *normalized byte shares*, not measured aggregate bandwidths; a serialized byte-weighted aggregate would be 45.8 and 51.9 GB/s, and an overlapped one would be higher. The hook measures neither. The defensible statement is narrower: the 40 label is 16.7% of the T4's measured 240.2 GB/s copy bandwidth, and it applies to 84.9% of target weight bytes and 72.4% of draft weight bytes.

The delivery share makes the same point from the time side. At 80 GB/s, throttled delivery is 41.8% of the AR request and 27.1% of the speculative request; at 40 GB/s it is 58.3% and 43.4%. Between 42% and 73% of request time is not weight delivery at all. A hook that slows one component while leaving the rest at native speed is a useful stress test, but it is not a DRAM clock change and it is not a whole-model bandwidth emulator.

### Losslessness at three levels

The archive reports three levels. On GSM8K, 32/32 answers and 29/32 visible texts match native AR, but only 19/32 raw output-token sequences match. On stop-controlled NQ-Open, 31/32 answers, 31/32 visible texts, and 19/32 raw sequences match. The uncontrolled NQ-Open run is the counterexample that motivates stop control: only 20/32 answers match, because speculation changes where the stop string is emitted. Stop control fixes the answer level to 31/32 but does not make the raw sequences identical. We therefore do not use "bitwise lossless" as a synonym for "same answer," and we do not claim gold accuracy from answer match: all of these comparisons are against the native AR output, which may itself be wrong.

## The L4 engine axis: the sign is not a model property

Table 5 holds the model pair, tokenized prompts, GPU, batch, and greedy decoding fixed and varies only the engine stack. The result is a sign reversal on GSM8K and a persistent loss on NQ-Open for M1.

| Task | Engine | AR tok/s | Spec tok/s | Spec/AR | Accept | P95 AR (s) | P95 Spec (s) |
|:--|:--|--:|--:|--:|--:|--:|--:|
| GSM8K | HF SDPA | 31.155 | 25.094 | 0.805 | 0.706 | 6.97 | 10.73 |
| GSM8K | vLLM eager | 39.207 | 39.996 | 1.020 | 0.804 | 4.67 | 3.72 |
| GSM8K | vLLM CUDA Graph | 67.045 | 105.746 | 1.577 | 0.787 | 3.32 | 1.46 |
| NQ-Open | HF SDPA | 26.805 | 13.367 | 0.499 | 0.346 | 0.396 | 0.657 |
| NQ-Open | vLLM eager | 29.521 | 12.158 | 0.412 | 0.381 | 0.279 | 0.595 |
| NQ-Open | vLLM CUDA Graph | 50.964 | 32.858 | 0.645 | 0.379 | 0.181 | 0.255 |

Table: **Engine axis at batch 1, gamma=3 versus gamma=0 (E0).** Prompt token IDs are identical across engines; continuations are not token-identical. Acceptance is the engine-reported aggregate accepted/drafted ratio and is not directly comparable across HF and vLLM because the counting conventions differ. P95 is request time, not E2E service time.

The absolute numbers show that the engine improves both arms, not just the AR baseline. Relative to HF SDPA on GSM8K, vLLM eager is 1.26x faster in AR and 1.59x faster in spec; vLLM CUDA Graph is 2.15x faster in AR and 4.21x faster in spec. A plausible mechanism is that the speculative arm issues more per-round launches and more sampling/verification bookkeeping, giving graph capture more host overhead to remove; this experiment does not separate those channels. On NQ-Open the same pattern appears (AR 1.90x, spec 2.46x from HF to CUDA Graph), but AR is already so fast and the output so short that the ratio remains below one.

The engine comparison cannot isolate CUDA Graph capture from kernel selection, attention backend, scheduling, and sampling. It is an *engine-stack* comparison, and we describe it as such. What it does establish is that "spec/AR = 1.58" and "spec/AR = 0.80" can both be true for the same model pair, prompts, and GPU. A paper that reports one number without the engine has not specified the measurement.

The acceptance ratios also move across engines (GSM8K 0.706 HF versus 0.787 CUDA Graph; NQ-Open 0.346 versus 0.379), so the engine changes both overhead and the effective acceptance accounting. Part of the sign flip is therefore not a pure overhead effect. The safe conclusion is the weaker one: the engine stack is a first-order factor, and a bandwidth-only account is incomplete.

![**Engine axis and evaluation pitfalls.** (a) The old aggregate accepted/drafted formula undercounts round yield at gamma=3 by 16.7% on GSM8K and 26.1% on stop-controlled NQ-Open. (b) On stop-controlled NQ-Open, speculation raises the visible length by 11.6% relative to AR (6.0 versus 5.375 tokens), so raw-token and per-question rates diverge. (c) The same 16 prompts on the same L4 produce a sign reversal across engine stacks.](../results/v2_paper/figs/fig1_pitfalls_and_engine_axis.svg)

## Gamma and batch: the paying region is narrow

Table 6 sweeps the draft length for both targets. M1's GSM8K optimum is gamma=3 (105.746 tok/s, 1.577x); its NQ-Open optimum is gamma=1 (38.891 tok/s, 0.763x), and every longer gamma is worse. M2's overall optimum is gamma=5 (73.994 tok/s, 2.080x over the mixed-task AR 35.566), driven by GSM8K (79.197 tok/s, 2.214x over GSM8K AR); its NQ-Open optimum is gamma=3 (39.642 tok/s, 1.231x). A single gamma is not optimal for both tasks, and the optimal gamma moves with the target.

| Model/task | AR tok/s | gamma=1 | gamma=2 | gamma=3 | gamma=5 | gamma=8 | Best gamma | Best/AR |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| M1 / GSM8K | 67.045 | 91.559 | 100.713 | 105.746 | 100.023 | 91.005 | 3 | 1.577 |
| M1 / NQ-Open | 50.964 | 38.891 | 33.551 | 32.858 | 25.106 | 18.728 | 1 | 0.763 |
| M2 / GSM8K | 35.764 | 56.261 | -- | 74.730 | 79.197 | 76.411 | 5 | 2.214 |
| M2 / NQ-Open | 32.195 | 39.293 | -- | 39.642 | 36.095 | 29.813 | 3 | 1.231 |

Table: **Draft-length sweep (E0).** M1 is Qwen2.5-1.5B + 0.5B; M2 is Qwen2.5-3B + 0.5B. M2 gamma=2 was not run. Values are visible-token goodput (tok/s); acceptance and mean output length are discussed in the text. The best gamma is per row, not a global recommendation.

The NQ-Open collapse is explained by acceptance and length together. At gamma=3, M1's NQ-Open acceptance is 0.379 versus 0.787 on GSM8K; at gamma=8 it falls to 0.284 while the draft cost triples. The target verifies a block that is mostly rejected, and the five-token answer ends before the block is amortized. M2's NQ-Open acceptance is higher at short gamma (0.636 at gamma=1, 0.461 at gamma=3), which helps explain why M2 crosses one on NQ-Open while M1 does not. In this pair, task and target size, not the device alone, decide.

Table 7 varies batch size at gamma=3 on a fixed 128-token GSM8K workload. The B=1 point (1.77x) is a best-case single-prompt measurement and is not directly comparable to the mixed-task engine axis; it isolates the batch effect. The speedup falls monotonically: 1.77 at B=1, 1.60 at B=4, 1.18 at B=16, 1.02 at B=32, and 0.89 at B=64 for identical prompts; the heterogeneous mix crosses earlier (0.95 at B=32, 0.83 at B=64). The measured B_crit is 35.0 for identical and 23.0 for diverse prompts; the model predicts 41.4 and 28.2, errors of 18.3% and 22.3%. The model is conservative about when speculation stops paying, but it gets the direction right.

| Batch | Identical AR | Identical spec | Speedup | Diverse AR | Diverse spec | Speedup |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 68.09 | 120.48 | 1.769 | 67.43 | 119.83 | 1.777 |
| 2 | 127.34 | 218.36 | 1.715 | 126.10 | 177.22 | 1.405 |
| 4 | 236.02 | 376.42 | 1.595 | 232.53 | 308.41 | 1.326 |
| 8 | 409.66 | 564.04 | 1.377 | 407.96 | 482.94 | 1.184 |
| 16 | 647.85 | 761.61 | 1.176 | 654.01 | 689.65 | 1.055 |
| 32 | 895.97 | 911.13 | 1.017 | 916.36 | 871.42 | 0.951 |
| 64 | 1121.90 | 995.15 | 0.887 | 1164.24 | 970.93 | 0.834 |

Table: **Batch knee at gamma=3, fixed 128-token outputs (E0).** Values are batch goodput in tok/s, averaged over two repetitions. Identical means the same prompt repeated; diverse means a heterogeneous prompt mix. The fixed-length workload is not the natural-stop workload of Table 5.

The batch result is the practical counterexample to "speculation is a bandwidth optimization." At large batch, the target's linear layers become substantially more compute-efficient: arithmetic intensity rises with batch, so reading the weights once for many tokens is no longer the bottleneck. The draft then adds work without displacing enough target work. The exact crossing depends on the prompt mix, but the direction is robust: B=32--64 is not a speculative-decoding regime for this pair and workload on this GPU.

![**Batch knee and gamma shift.** Aggregate goodput versus batch for identical and diverse prompts (left), and the measured gamma sweep for M1 and M2 (right). The speedup crosses one near B=35 (identical) and B=23 (diverse); the optimal gamma moves from 3 for M1 to 5 for M2.](../results/v2_paper/figs/fig3_batch_knee_and_gamma_shift.svg)

## Held-out calibration: good pooled error, bad tail

The model is fitted on 14 vLLM CUDA-Graph conditions (M1, gamma in {0,3}, B in {1,4,16}) and tested on 16 conditions that never enter the fit: M1 gammas {1,2,5,8}, M1 batch sizes {2,8,32,64} with both prompt mixes, and all four M2 gammas. The in-sample fit is tight: AR step MAPE 0.83%, spec round MAPE 1.59%, prefill MAPE 5.48%. Table 8 reports the held-out comparison against the eight-record lookup.

| Split | n | Analytic MAPE | Analytic R2 | Analytic direction | Lookup MAPE | Lookup R2 | Lookup direction |
|:--|--:|--:|--:|--:|--:|--:|--:|
| gamma (M1) | 4 | 7.53% | -1.238 | 0/4 | 32.61% | -28.70 | 0/4 |
| batch (M1) | 8 | 3.72% | 0.973 | 0/8 | 17.59% | 0.425 | 3/8 |
| M2 zero-shot | 4 | 4.42% | 0.737 | 0/4 | 17.75% | -1.736 | 0/4 |
| pooled | 16 | 4.85% | 0.948 | 0/16 | 21.39% | 0.298 | 3/16 |

Table: **Held-out prediction (E3).** "Direction" is the number of sign errors over n; a prediction is wrong in direction if it crosses 1.0 while the measurement does not, or vice versa. The lookup uses eight records drawn from the model's calibration set; it is not measurement-matched. R2 is computed on speedup values; a negative value means the predictor is worse than the mean of the held-out points.

The pooled result is strong on its own terms: 4.85% MAPE, R2 0.948, zero direction errors, versus 21.39%, 0.298, and three direction errors for the lookup. The three lookup misfires cost a mean of 160.1 ms extra per request and a worst case of 1400.9 ms, because the lookup recommends speculation where the measurement is slower. The analytic model has no such misfires on this pooled set. It also predicts the optimal gamma for both targets (M1 3, M2 5) with zero regret at the measured optimum, and it transfers the L4 constants to M2 zero-shot at 4.42% MAPE. Those are real successes.

The pooled number hides the failure. On the gamma-only split, R2 is -1.238: the model is worse than predicting the mean. Table 9 shows why. The model overpredicts gamma=5 by 11.0% and gamma=8 by 15.3% on M1. The constant-hazard tail (0.869 beyond the measured gamma=3 positions) is too optimistic; the measured curve decays faster. A post-hoc tail ratio of 0.70 would reduce the gamma MAPE to 2.57%, but choosing it after seeing the held-out gammas would be leakage, so the calibrated value is the one reported. The argmax survives the tail bias (gamma=3 remains best), but the absolute gain at long gamma does not.

| Model | gamma | Measured speedup | Predicted | Error |
|:--|--:|--:|--:|--:|
| M1 | 1 | 1.310 | 1.298 | -0.9% |
| M1 | 2 | 1.407 | 1.448 | +2.9% |
| M1 | 3 (calibration) | 1.465 | 1.507 | +2.8% |
| M1 | 5 | 1.348 | 1.496 | +11.0% |
| M1 | 8 | 1.189 | 1.371 | +15.3% |
| M2 | 1 | 1.543 | 1.508 | -2.2% |
| M2 | 3 | 1.997 | 2.023 | +1.3% |
| M2 | 5 | 2.080 | 2.179 | +4.7% |
| M2 | 8 | 1.967 | 2.152 | +9.4% |

Table: **Gamma curve, measured versus predicted (E3).** M1 gamma=3 is a calibration condition, not held out; it is shown to make the curve complete. M2 rows are zero-shot. Speedup is end-to-end, including prefill.

The B_crit errors (18.3% identical, 22.3% diverse) pass the pre-registered 25% gate but are not precise. Both predictions are later than the measurement, so the model would advise speculation in a slightly wider batch range than the data support. That is the conservative direction for a policy that uses the model to decide whether to speculate, but it is still an error.

### A failed prediction on existing NQ rows

The calibration's short-output probe is *not* an NQ-Open-specific model. It applies the pooled survival curve (dominated by the eight long GSM8K prompts) to a 256-token prompt and sweeps the output length. It predicts a crossover at L=4 for both M1 (gamma=3) and M2 (gamma=5), with speedups 1.035 and 1.148 at L=4. That prediction has never been measured with a fixed-length sweep, and the existing natural NQ rows already contradict it when it is read as an NQ prediction.

At the measured mean NQ-Open length, the model predicts 1.117 for M1 (gamma=3, 120.8 prompt tokens, 5.875 output tokens) while the measurement is 0.645; for M2 (gamma=5, 120.8 prompt tokens, 14.125 output tokens) it predicts 1.792 while the measurement is 1.121. The errors are +73.2% and +59.8%, and the M1 prediction is a sign error. These are two rows, not a held-out split, so we label them a post-hoc diagnostic. They are enough to establish the structural point: the model is not task-conditional, and a pooled survival curve cannot be used to claim an NQ-Open crossover.

| Model | gamma | Prompt tokens | Output tokens | Measured | Predicted | Error | Sign |
|:--|--:|--:|--:|--:|--:|--:|:--|
| M1 | 3 | 120.8 | 5.875 | 0.645 | 1.117 | +73.2% | wrong |
| M2 | 5 | 120.8 | 14.125 | 1.121 | 1.792 | +59.8% | right |

Table: **Natural NQ-Open diagnostic (post-hoc, not a gate).** The model uses the pooled survival curve and each model's measured mean prompt/output length. This is not a fixed-length sweep and not a pre-registered held-out split; it is a counterexample to reading the L=4 probe as an NQ-Open prediction.

The short-output probe stated a falsifiable prediction, and the frozen prospective runs in the next section settle it against the model. On a second deployment the M1 curve never crosses parity in the sampled range, so the predicted L_crit of 4 is false; the M2 curve reaches parity only at 256 tokens, with an interval spanning 0.82--1.30. The natural rows above made that reading the more likely one; the fixed-length sweep confirms it. Table 11 lists the prediction as it was frozen, so the comparison is against a number that existed before the measurement.

| L | M1 predicted | M2 predicted |
|--:|--:|--:|
| 2 | 0.631 | 0.623 |
| 3 | 0.838 | 0.897 |
| 4 | 1.035 | 1.148 |
| 5 | 1.205 | 1.359 |
| 8 | 1.243 | 1.565 |
| 16 | 1.390 | 1.888 |
| 64 | 1.533 | 2.161 |
| 256 | 1.573 | 2.237 |

Table: **Short-output probe (E3, not measured).** End-to-end speedup at a fixed 256-token prompt, pooled survival, M1 gamma=3 and M2 gamma=5. The probe's L_crit is 4 for both models. These are model outputs, not measurements; the natural NQ rows in Table 10 are the existing counterexample.

![**Held-out parity.** Analytic predictions (blue) and eight-record lookup predictions (red) against measured speedup on held-out conditions; the diagonal is parity. The analytic model has no direction errors; the lookup misfires on three of the 16 pooled conditions. The lookup points shown are those for which the eight-record budget contains an entry; Table 8 reports the full pooled comparison.](../results/v2_paper/figs/fig4_parity_plot.svg)

## Serving replay: a gate that removes harm but does not dominate

The replay is a discrete-event simulation driven by the 16 measured Stage 1 requests. It uses the measured per-request output lengths and the Stage 1 gamma sweep to model draft and verification cost; the draft-cost ratio is 0.329 and the warmup is eight tokens. Arrivals are Poisson or bursty at target loads 0.5 and 0.95; the server has a maximum batch of eight and SLOs of 500 ms TTFT, 120 ms ITL, and 5000 ms E2E. Twelve policies are compared: always-AR, static gamma in {1,3,5,8}, best static, the eight-record lookup, an HF-style confidence schedule, a confidence threshold, an aggressive fixed-5 heuristic (the artifact's `smartspec_style`; an internal baseline, not a published method), the delayed gate, and a hindsight-goodput oracle. The gate uses only request features and the first eight generated tokens: it runs AR for a fixed warmup of eight tokens and then decides whether to enable speculation; it never sees the task label, the realized total output length, or the future queue. Table 12 reports the four trajectories.

At low load, goodput is identical across policies (39.48 tok/s on Poisson-0.5, 24.13 on bursty-0.5) because the makespan is set by the last arrival and the server is idle between requests. The low-load comparison is therefore a latency comparison, not a throughput comparison. At high load, AR reaches 70.28 tok/s on Poisson-0.95 and 42.92 on bursty-0.95. Static gamma=3 reaches 74.95 (1.066x) and 45.09 (1.051x); the gate reaches 74.95 (1.066x) and 45.04 (1.049x). The gain is 5--7%, not the 1.5x of the batch-1 gamma sweep, because the replay's short requests and batch cap limit how much target work speculation can displace. Static gamma=8 is worse than gamma=3 (73.16 and 43.95), consistent with the gamma tail.

| Trajectory | Policy | Goodput (tok/s) | vs AR | E2E P95 (ms) | TTFT P95 (ms) | Wrong spec | Net loss |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Poisson-0.5 | AR | 39.48 | 1.000 | 2852.6 | 66.2 | 0 | 0 |
| Poisson-0.5 | static gamma=3 | 39.48 | 1.000 | 1937.3 | 76.6 | 6 | 7 |
| Poisson-0.5 | delayed gate | 39.48 | 1.000 | 2015.6 | 69.3 | 0 | 1 |
| Poisson-0.5 | oracle | 39.48 | 1.000 | 1932.1 | 71.0 | 4 | 3 |
| Poisson-0.95 | AR | 70.28 | 1.000 | 2859.3 | 66.7 | 0 | 0 |
| Poisson-0.95 | static gamma=3 | 74.95 | 1.066 | 2020.9 | 71.0 | 6 | 6 |
| Poisson-0.95 | delayed gate | 74.95 | 1.066 | 2039.7 | 84.4 | 0 | 3 |
| Poisson-0.95 | oracle | 74.95 | 1.066 | 2004.3 | 128.0 | 4 | 7 |
| Bursty-0.5 | AR | 24.13 | 1.000 | 2927.7 | 107.3 | 0 | 0 |
| Bursty-0.5 | static gamma=3 | 24.13 | 1.000 | 2057.1 | 128.6 | 6 | 7 |
| Bursty-0.5 | delayed gate | 24.13 | 1.000 | 2053.7 | 107.3 | 0 | 1 |
| Bursty-0.5 | oracle | 24.13 | 1.000 | 2351.1 | 138.7 | 4 | 7 |
| Bursty-0.95 | AR | 42.92 | 1.000 | 2934.5 | 107.3 | 0 | 0 |
| Bursty-0.95 | static gamma=3 | 45.09 | 1.051 | 2063.9 | 128.6 | 6 | 7 |
| Bursty-0.95 | delayed gate | 45.04 | 1.049 | 2060.5 | 107.3 | 0 | 1 |
| Bursty-0.95 | oracle | 45.13 | 1.051 | 2357.9 | 138.7 | 4 | 7 |

Table: **Serving replay (E4).** 16 requests, 7 short, mean output 67.8 tokens, draft-cost ratio 0.329, max batch 8. "Wrong spec" counts short requests that were speculated and lost; "net loss" counts lost minus won speculative requests. E2E P95 is request completion latency, not an SLO attainment rate. The oracle maximizes goodput with hindsight labels; it is not a latency upper bound (its E2E P95 is worse than the gate on bursty-0.95).

The gate does what it was designed to do: it eliminates all six wrongly speculated short requests and reduces net speculative losses from 6--8 to 1--3. It does not dominate static gamma=3. On Poisson-0.95 its E2E P95 is 2039.7 ms versus 2020.9 ms (0.9% worse), and its TTFT P95 is 84.4 ms versus 71.0 ms (18.9% worse); on bursty-0.95 its E2E P95 is 2060.5 versus 2063.9 (0.2% better), TTFT 107.3 versus 128.6 (16.6% better), and ITL 20.4 versus 28.9 ms (29.4% better). The trade is trajectory-dependent: the gate is a latency/safety hedge, not a free win. On Poisson-0.5 it is 4.0% worse in E2E P95 than static gamma=3 (2015.6 versus 1937.3 ms), but it has zero wrong-spec requests and one net loss instead of seven. A service that penalizes wrong speculation more than 4% tail latency should prefer the gate; one that does not should prefer static gamma=3.

The oracle's behavior is a useful warning. It maximizes goodput with hindsight, but its E2E P95 is 2357.9 ms on bursty-0.95, worse than the gate's 2060.5 ms. Goodput and tail latency are different objectives; an "oracle" for one is not an oracle for the other. The same caution applies to the SLOs: all reported P95s are below 500/120/5000 ms, so the SLO thresholds do not discriminate among these policies at this scale. We do not report an SLO attainment rate as a result.

![**Serving Pareto.** End-to-end P95 versus goodput for four trajectories and the compared policies. The gate (star) removes wrong speculation but sits near, not beyond, the static-gamma frontier; the hindsight-goodput oracle is not a latency oracle. The configured SLOs are above all points at this 16-request scale.](../results/v2_paper/figs/fig5_serving_pareto.svg)

# Counterexamples and Negative Results

A measurement paper is only as useful as its failures. We collect the ones that constrain the thesis.

* **Native speculation is slower on both archive tasks.** GSM8K 0.774x and NQ-Open 0.565x at native T4 speed. A paper that reports only the throttled 40 GB/s arm would miss this.
* **NQ-Open never crosses one for M1 on the L4.** The best M1 NQ-Open arm is gamma=1 at 0.763x; gamma=3 is 0.645x and gamma=8 is 0.368x. The short-answer regime is a loss, not a small win.
* **The engine sign flip is not a clean CUDA-Graph effect.** HF SDPA, vLLM eager, and vLLM CUDA Graph differ in kernels, attention backend, scheduling, and graph capture. The experiment establishes engine dependence, not a single mechanism.
* **The gate does not dominate static gamma=3.** It removes wrong speculation, but on Poisson-0.95 its E2E P95 is 0.9% worse and its TTFT P95 is 18.9% worse. On Poisson-0.5 it is 4.0% worse in E2E P95. The safety benefit is real; the performance win is not universal.
* **The model fails on the gamma tail.** Gamma-only R2 is -1.238; gamma=5 and gamma=8 are overpredicted by 11.0% and 15.3%. The argmax is right, the magnitude is not.
* **The model fails on natural NQ-Open rows.** The pooled-survival probe predicts 1.117 and 1.792 where the measurements are 0.645 and 1.121. The short-output probe is not task-conditional.
* **The weight hook's 85% is 40% of native.** Spec at 40 is 11.175 tok/s; native AR is 27.811. The 85.2% is relative to AR at 80, which is itself 47.2% of native.
* **The newer GPU does not have more copy bandwidth.** The L4's 230.5 GB/s is below the T4's 240.2 GB/s, despite 1.86x the FP16 peak. Hardware ordering by SKU is not a bandwidth ordering.
* **Batch 32--64 is not a speculative regime.** Speedup is 1.02/0.95 at B=32 and 0.89/0.83 at B=64 for identical/diverse prompts. The paying region is small batch.

These are not peripheral. They determine the scope of every positive claim: small batch, long output relative to the draft block, an engine with low per-round overhead, and a bandwidth intervention that is actually measured as such.

# Threats to Validity

**Construct validity.** The weight hook is not a DRAM clock change. It throttles 84.9% of target and 72.4% of draft weight bytes, leaves lm_head/embeddings and KV traffic at native speed, and accounts for only 27--58% of request time. The "80" and "40" labels are stream rates, not whole-model bandwidths. The serialized aggregate at the 40 label is about 45.8 GB/s for the target and 51.9 for the draft, and the audit's 33.9/29.0 values are normalized byte shares, not measured aggregates. Any claim of the form "at 40 GB/s, speculation recovers X" must specify which bytes are at 40 GB/s.

The engine axis bundles kernel selection, attention backend, scheduling, graph capture, and sampling bookkeeping. It cannot attribute the sign flip to CUDA Graph capture alone. Acceptance counting also differs between HF and vLLM, so the acceptance columns in Table 5 are descriptive, not a controlled mediator. The matched prompts are identical token IDs, but the continuations are not token-identical; GSM8K mean output length ranges from 112 to 150 tokens across engines. The throughput ratios include that composition effect.

**Internal validity.** Stage 1 is one L4 session, one machine, one driver, one vLLM version (0.34.0), one torch version (2.14.0+cu130), and 16 prompts. The archive is one T4 session with 32 questions per task. There is no independent machine replication. The archival spec cells show up to 3.07x spread across repetitions, and one compile-enabled B=1 cell accepted 0 of 2,265 drafts. Single-run spec numbers are not reliable. Stage 1 uses one run per condition; the request-level P95 is not a confidence interval. The replay uses 16 requests, so its P95 is a sensitivity statistic, not a stable tail estimate.

**External validity.** The study covers one model pair (1.5B/0.5B), one larger target (3B), two tasks (GSM8K and NQ-Open), batch 1 for Stage 1, and a replay cap of batch 8. It does not cover 7B--70B models, mixture-of-experts, quantization, long-context retrieval, multi-tenant serving, or open-ended generation. The archive's NQ-Open stop-control is a 32-question diagnostic, not a production distribution. No quality claim beyond exact match to native AR is made; answer match is not gold correctness.

**Statistical validity.** The archive's 85.2% interval is a 5,000-resample paired bootstrap over 32 GSM8K questions. The Stage 1 ratios have no such interval. The held-out splits have n=4 (gamma), n=8 (batch), and n=4 (M2), so R2 is unstable and the direction counts are coarse. The seven Go/No-Go gates were pre-registered before the held-out evaluation, but passing them is not independent replication. The post-hoc NQ diagnostic is two rows; it is a counterexample, not an estimate.

**Model validity.** The survival curve is constant-hazard and fitted from aggregate round totals; the archive cannot identify position-specific hazards. The model borrows the target's `F_eff` for the draft, treats prefill throughput as a constant, and uses `tau_launch` rather than the full launch-plus-sync cost. The natural-length predictions are conditioned on measured output length, which is unavailable at arrival; they are oracle-length diagnostics, not deployable predictions. The lookup baseline uses eight records, a subset of the model's 14 calibration conditions; it is a lower-budget baseline, not a measurement-matched one. The replay is a discrete-event model, not a live service; it does not model admission control, multi-tenant interference, or KV-cache eviction.

<!-- BEGIN MEASURED: generated by paper/results_section.py, do not edit by hand -->
# Prospective measurements on a second deployment

We ran the frozen protocol on hardware that needed no cloud allocation, and report it as a new evidence level rather than merging it into the calibration. The M1 pair moved to a 16 GiB Apple M4 with Metal, MLX 0.32.5 and MLX-LM 0.32.2, using public 4-bit weights (group size 64) and the stock greedy draft verifier at $\gamma=3$. Target and draft share identical tokenizer files. Both modes run the same resident target with a fresh KV cache per request; a seeded shuffle fixed within-pair arm order and both paths were warmed on a different prompt. The clock excludes model load and tokenization but includes prefill, decoding, online stop checks, generator shutdown and synchronization. Device, precision and engine change **together**: this tests whether a decision rule travels, not the causal effect of bandwidth or quantization.

## Varying one length at a time

Four fixed prompt endings were front-padded to exactly 256 tokens; for each we forced 12 output lengths from 2 to 256 with EOS suppressed, twice. The two passes share prompts in the bootstrap, so the intervals resample four prompts, not eight independent ones. The frozen L4 model predicts **1.035×** for M1 at four output tokens, i.e. that speculation already pays there. Measured, it is **0.761×** ([0.728, 0.795]); at 256 tokens it is still **0.933×** ([0.815, 1.071]). No tested length has a point estimate above one, and the 256 interval covers a win, so we claim a sub-parity curve, not a loss on every prompt. Holding output at 32 and raising input to 2,048, 4,096 and 8,192 tokens gives 0.805, 0.756 and 0.757. These are context-cost probes, not retrieval-quality measurements.

The alternative explanation for a sub-parity curve is that the 1.5B target is simply too small to amortize the draft on this device, where the four-bit kernel may already be latency-bound. We therefore ran a second, post-hoc sensitivity with the same draft, toolchain, precision and $\gamma$ taken from the L4 choice for M2 ($\gamma=5$), swapping in the 3B M2 snapshot and evaluating the same 96 fixed-length pairs, the same 100 NQ questions, and the 240 prespecified Spec-Bench held-out items. The larger target narrows the gap but does not restore the prediction: at four tokens it measures **0.898×** ([0.854, 0.938]) against a predicted **1.148×**, and only the 256-token cell reaches parity at **1.006×** ([0.819, 1.300]), whose interval spans 0.82--1.30. So the falsified quantity is the *level* of the short-output curve on this deployment, for both target sizes, not one small model's miss.

![Forced output length, both target sizes. Dashed lines are the frozen L4 model for the same pair, a different deployment and precision; they are reference, not predictions for this device. Whiskers resample the four paired prompts.](figures/length.svg)

## Natural stops and mixed tasks

We used the 100 frozen NQ-Open validation IDs, disjoint from the archived development and calibration sets, with five training demonstrations and a newline or EOS stop (32-token cap). For Spec-Bench we used **all 480 first turns**, 80 per family, without chat wrapping or reference answers, capped at **64 output tokens**; this is not the unrestricted or multi-turn leaderboard. Prompt plus cap never exceeded the 9,216-token limit (0/480 truncated), and every example is kept. Both arms reached the 64-token cap on 480/480 and 480/480 responses, so in practice this workload is a *fixed-length-64* test on realistic prompts, and it says nothing about the longer or unbounded outputs of the benchmark proper. Request rate counts one completed request regardless of response length; goodput counts retokenized visible text after stopping. Ratios are ratios of totals, not means of per-question ratios. Intervals are 2,000 seeded matched-prompt bootstrap draws, stratified by family for pooled Spec-Bench. They describe prompt variation, not hardware-to-hardware variation.

On NQ the spec/AR request-rate ratio was **0.760×** ([0.744, 0.775]); both arms delivered 533 visible tokens in total. P95 time to first token moved from 186 to 251 ms and P95 complete-request latency from 281 to 437 ms. 99/100 visible hashes agreed. Reloading both models in a fresh process and **reversing** within-pair arm order on the same questions reproduces the direction: 0.732× ([0.717, 0.746]), with 99/100 identical visible hashes. Normalized exact match against any gold alias was 11/100 for AR and 11/100 for drafting, with correctness differing on 0 questions. Because the runs store only hashes of the answer text, no lenient or partial-credit score exists and none is claimed; the diagnostic establishes parity between arms, not benchmark quality. Gold aliases were joined after timing and never used to generate or stop a response.

On the complete Spec-Bench workload the ratio was **0.784×** ([0.777, 0.792]), with visible-token goodput equal to 0.784× because both arms deliver the same text on 445/480 prompts. No family clears parity: the best is math reasoning at 0.901× and the worst is qa at 0.643×. The 3B target on the 240 held-out items gives 0.881× ([0.866, 0.895]) and 0.817× on NQ, against 0.784× for the 1.5B target on those same 240 items.

![Paired request-rate ratios with prompt-bootstrap intervals. Multi-turn is the first turn only. Dots below the fourth row are Spec-Bench families for the 1.5B target; the 3B row pools the 240 held-out items.](figures/workloads.svg)

## Does a cheap policy find the working region?

For a counterfactual routing check we split Spec-Bench into the prespecified 40 calibration and 40 test items per family. From the 240 calibration pairs, a static rule picks the arm with the lower total elapsed time, and a two-leaf rule minimizes the same quantity over cuts on **input-token count alone**. The cheap rule learns to use AR at every input length, the same choice as the static rule (AR), and it needs no task label, answer length or future acceptance at evaluation. We then sum the actual isolated-request times of the chosen arms on the held-out items. This scores a routing decision on measured potential outcomes; it does not run a mixed-policy server and says nothing about switching overhead or queue tails.

| Rule | Spec-Bench test rate vs AR | Draft chosen (/240) | NQ rate vs AR | Draft chosen (/100) |
|---|---:|---:|---:|---:|
| Always AR | 1.000× | 0 | 1.000× | 0 |
| Always draft | 0.784× | 240 | 0.760× | 100 |
| Calibration-static | 1.000× | 0 | 1.000× | 0 |
| Prompt split | 1.000× | 0 | 1.000× | 0 |
| Per-pair hindsight | 1.003× | 12 | 1.000× | 0 |

: Offline selection over paired measurements. Hindsight reads both elapsed times, so it benefits from timing noise and is not deployable.

The informative part is the size of the gap. On this deployment hindsight can improve on "always AR" by only 0.25% on Spec-Bench and nothing at all on NQ, and the calibration-static rule captures all of it. When speculation is broadly sub-parity the arm-selection problem degenerates to arm rejection, and a single signed decision is enough. That is a weaker achievement than a controller, and we report it as such: the earlier L4 analysis had real room between static and hindsight, and this deployment does not.

## A stronger baseline for the batch axis

A reviewer's natural objection to the calibrated model is that a few fitted constants would do as well. We tested that directly on the L4 batch data. Separately for the AR and drafting arms, and separately per prompt mix, we fit $T(B)=a+bB$ by ordinary least squares on exactly the cells the analytic model uses, $B\in\{1,4,16\}$, and predict speedup as the ratio of fitted times. On the eight excluded cells the affine fit reaches **3.62%** MAPE against **3.72%** for the analytic model, and both get every sign right. The analytic model is not more accurate on this grid; it is more *transferable*, because the affine fit must be refitted for each mix and cannot answer a query about an unseen model size or draft length. We report the comparison as a negative result for the stronger claim, and the paper's defensible position is the narrower one: the operator decomposition organizes several axes coherently, and its accuracy advantage is not established at the batch level.

![L4 held-out batch sizes, heterogeneous prompt mix. Predictions come from the calibration grid; segments connect points and are not a model.](figures/batch.svg)
<!-- END MEASURED -->

# The Frozen Protocol and What It Has Produced

The protocol was frozen and committed before any prospective timing was taken, so the predictions above cannot have been shaped by the results. Refitting the predictor on the new measurements remains prohibited; the L4 constants in this paper are unchanged. Table 15 lists the design with its execution status. The full protocol, including stop handling, hashing, and failure rules, is in the artifact.

| Suite | Items | Intervention | Primary endpoint | Status |
|:--|:--|:--|:--|:--|
| Fixed-length sweep | 4 prompts x 12 lengths x 2 passes | identical 256-token prompts; twelve forced lengths from 2 to 256; EOS suppressed; AR vs fixed gamma | paired total-wall ratio AR/spec; first sampled L at or above parity; full curve, not best point | **run on M4**, 108/108 pairs, both target sizes; not run on L4 |
| Context mechanism | 4 prompt endings x 3 contexts | 2,048/4,096/8,192 input tokens; forced L=32; same hardware/engine | whether the L=32 gain persists with context; synthetic context, not a retrieval benchmark | **run on M4**, 24/24 pairs; not run on L4 |
| NQ-Open held-out | 100 pre-frozen questions | identical few-shot templates; natural stops; paired AR/spec | request-rate ratio, visible-token goodput, TTFT, visible/raw hashes, lengths | **run on M4 twice** (200 pairs, second pass order-reversed); not run on L4 |
| Spec-Bench mixed | 480 items | first user turn; cap 64 tokens; one pass | mixed-workload throughput; no quality claim | **run on M4**, 480/480 pairs; not run on L4 |
| Model size | 240 held out + 96 + 100 | 3B target, gamma=5 from L4, same draft | does a larger target rescue the prediction | **run post-hoc on M4**, 436/436 pairs |
| Temperature sensitivity | 4 per category (24) | temperature 0.6; matched per-request seed | sensitivity only; no distributional-equivalence claim | not run |
| L4/T4/A100 | same suites | vLLM on cloud GPU | does the rule hold on the calibrated device | **six attempts, never allocated**; nothing ran |

Table: **Frozen prospective protocol.** Executed rows report measured results in the previous section; the last row is a resource failure, not a negative performance result. Cloud allocation returned HTTP 503 or a CLI allocation error on every attempt and no billable job ran, so no L4, T4 or A100 prospective timing exists. The M4 row is an independent deployment, not an L4 replicate: hardware, engine and precision change together, so a difference there falsifies transfer and cannot isolate bandwidth.

The protocol was falsifiable in advance, and here is the audit against it. The M1 fixed-length curve **never crosses parity** in the sampled range, so the predicted `L_crit = 4` is false, and not marginal: the four-token cell is 0.761x with an interval entirely below one. The predicted ordering that M2 crosses earlier fails as well, but for an uninteresting reason: neither model crosses, and the only cell at parity is M2 at 256 tokens with an interval spanning 0.82--1.30. The L=32 gain is absent rather than degraded with context, so the context mechanism cannot be said to be refuted, only unreachable. The NQ-Open run **does not show the predicted direction**: 0.760x on the first pass and 0.732x on the order-reversed repeat, both intervals below one. The M4/MLX run therefore differs from the L4 model, exactly the case the protocol said would mean the rule did not travel, while forbidding a bandwidth attribution.

This is a negative result and we treat it as the paper's second main finding, not as a caveat. The calibration gates predicted direction correctly on 16 held-out L4 conditions and still failed to predict the sign on a different engine, precision and device, which is the paper's own thesis applied to the paper's own model. The practical reading for a systems paper is narrow and checkable: a deployed engine should measure its own fixed-length curve before enabling speculation, because a crossover calibrated on another stack is not a safe prior.

The prospective measurements enter the argument as a new evidence level and are never pooled with the calibration. The protocol is included so that the result can be judged against a prediction that existed before the measurement: the prediction said a win from four output tokens onward, the measurement says sub-parity at every length in range for both target sizes.

# Conclusion

Speculative decoding is usually described as a way to trade draft compute for target memory traffic. That description is correct but incomplete. On the same L4, with the same tokenized prompts and the same model pair, the measured spec/AR ratio moves from 0.805 to 1.577 on GSM8K as the engine stack changes; on NQ-Open it stays below one for M1. The engine's per-round overhead is a first-order determinant of the sign; device bandwidth alone does not determine it. A paper that reports a speculative speedup without the engine has not specified the measurement.

The software weight-delivery hook is a useful stress test, but it is not a bandwidth knob. It leaves 15.1% of target and 27.6% of draft weight bytes on the native path, and throttled delivery is only 27--58% of request time. The headline 85.2% recovery is real as a ratio between spec at 40 and AR at 80, but it is 40.2% of native AR and it comes with a 9.7% worse GSM8K P95. "Recovers 85% of bandwidth" is not the same as "recovers 85% of throughput," and neither is the same as "meets the latency SLO."

The calibrated roofline model earns a qualified place. It predicts pooled held-out speedup at 4.85% MAPE with zero direction errors, beats the eight-record lookup, transfers to a 3B target zero-shot, and gets B_crit and gamma* right. It fails on the gamma tail (R2 -1.238), overpredicts gamma=5 and gamma=8, and fails on natural NQ-Open rows by 60--73%. The right conclusion is not "the model works" or "the model does not work"; it is "the model interpolates the measured regime and must not be used to claim a short-answer crossover it has not measured."

The delayed gate is a similar qualified result. It removes all six wrongly speculated short requests and cuts net losses from 6--8 to 1--3, but it does not dominate static gamma=3 on goodput or E2E P95. A service that values avoiding wrong speculation should consider it; a service that values tail latency alone should not assume it wins.

Three practices follow. First, report matched-prompt results with the engine named, and report raw, visible, and answer-level parity separately. Second, compute round yield from prefix survival, not from an aggregate accepted/drafted ratio; the old formula undercounts by 16.7% on GSM8K and 26.1% on stop-controlled NQ-Open. Third, treat software bandwidth emulation as a component stress test, not a device-level intervention, and report the bytes and time shares that the emulator does not cover. Fourth, and now with our own counterexample behind it, measure the fixed-length curve on the deployment that will run the speculation: a crossing calibrated on another stack failed to transfer here by a wide margin, and the cost of checking is one afternoon of paired runs.

# Artifact and Reproducibility

The supplemental artifact is self-contained and anonymous. All paths below are relative to the repository root. The audit is pure standard-library Python and recomputes the archive numbers without a GPU:

```
cd code
python3 roofline_model.py audit
python3 calibrate_stage1.py
python3 serving_replay.py smoke
python3 plot_paper_figs.py
python3 paper_archive_evidence.py --check
python3 paper_figures.py
python3 ../paper/results_section.py
#   per-run summary (any complete run)
python3 paper_paired_summary.py \\
    RUN.jsonl --out S.json
#   routing stress test on two complete runs
python3 paper_routing.py --spec SB.jsonl \
    --nq NQ.jsonl --out R.json
cd ..
python3 -m unittest discover -s tests
```

The audit writes `results/v2_paper/archive_audit.json` and reports 24/24 checks passing. The calibration writes `results/v2_paper/stage1_l4_calibration.json` and reports seven Go/No-Go gates passing with decision `GO`; `GO` means "proceed to Stage 2," not "validated for production." The serving replay writes `results/v2_paper/serving_replay.json`. The figure generator writes the five SVGs used here to `results/v2_paper/figs/` and reports zero text collisions in `figures_manifest.json`. The archive evidence audit re-derives the paper's archival numbers from the committed JSON alone and writes `paper_archive_evidence.json` in `results/v2_paper/`; `--check` reproduces it byte-for-byte.

The measured inputs are `results/v2_paper/stage1_l4_results.json` (Stage 1 L4), `results/paired-benchmark-summary.json` and `results/paired-benchmark-data.zip` (archive), `results/weight-bandwidth-results.json` (weight hook), `results/metric-runs.jsonl.gz` (archive repetitions), and `results/v2_paper/hardware_profile_{t4,l4}.json`. The frozen split is `results/v2_paper/splits.json`. The prospective measurements are `results/v2_paper/prospective/*.jsonl` with `.summary.json` siblings, produced by `code/mac_paper_anchor.py` (M4) and `code/paper_measure.py` (vLLM, for the cloud slices that never ran). Every runner writes durable JSONL with fsync and treats a resource failure as a failure, not a negative result.

The paper's claims can be checked at four levels. The archive audit recomputes the 16.7%/26.1% bias and the 15.1%/27.6% leak from the committed JSON and trial records. The calibration recomputes every held-out MAPE, R2, direction error, B_crit, and gamma* from the frozen JSON. The replay recomputes every policy's goodput, P95, wrong-spec count, and net loss from the same 16 requests. The prospective summaries recompute every ratio from the raw request records and fail closed unless both arms of every planned pair are present, so a partial run cannot enter a table. The prospective inputs are reproducible from pinned public artifacts: `code/prepare_paper_workloads.py` rebuilds the 580 prompts from the NQ-Open and Spec-Bench revisions named in `prepare_paper_workloads_provenance.json` and refuses to proceed if a pinned hash changes. Prompt and answer text is kept out of the repository; the sidecar stores ids, hashes and counts only.

The test suite is `python3 -m unittest discover -s tests` and reports 398 tests passing with 6 skips, the skips being GPU preflights on a CPU-only host. It is a regression check on the analysis code, not an independent replication of the measurements.


```{=latex}
\bibliographystyle{mlsys2025}
\bibliography{references}
```

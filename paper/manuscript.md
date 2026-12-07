---
title: "When Does Speculative Decoding Pay? A Matched-Prompt Measurement and Calibration Study"
author: "Anonymous Authors"
date: ""
abstract: |
  Speculative decoding is often evaluated as if its speedup were a property of the model pair and the available memory bandwidth. We measure one pair (Qwen2.5-1.5B target, Qwen2.5-0.5B draft) on one NVIDIA L4 with identical tokenized prompts and find that the sign of the effect depends on the engine stack: on GSM8K, spec/AR goodput is 0.805 under HF SDPA, 1.020 under vLLM eager, and 1.577 under vLLM CUDA Graph; on NQ-Open it is 0.499, 0.412, and 0.645. A layer-wise weight-delivery hook reproduces a 1.223x gain at a nominal 40 GB/s on a T4 and recovers 85.2% [82.6, 87.6] of the 80 GB/s AR throughput on GSM8K, but it throttles only decoder-block weights: 15.1% of target and 27.6% of draft weight bytes (chiefly lm_head and embeddings) remain on the native path, and throttled delivery is only 27--58% of request time. The "40 GB/s" label is therefore not a whole-model bandwidth, and 85.2% of an already-throttled AR baseline is 40.2% of native AR. An operator-separated roofline model, calibrated on 14 conditions and tested on 16 held-out conditions, predicts spec/AR speedup with 4.85% pooled MAPE and zero direction errors (eight-record lookup: 21.4%, three errors), but fails on the draft-length tail (gamma-only R-squared -1.24) and overpredicts natural NQ-Open rows by 60--73%. In a discrete-event replay over 16 measured requests, a delayed gate does not dominate static gamma=3 on goodput or on same-trace end-to-end P95, and the short-request harm it appears to remove is a property of its warm-up trigger rather than a measured effect. The frozen prospective protocol then ran on three cloud GPUs plus a laptop deployment. On the L4 the model's central conditional prediction was scored against its own device: at four forced output tokens M1 is predicted at 1.035x and measures 0.960x [0.803, 1.072], an inconclusive cell whose interval spans one, while M2 is predicted at 1.148x and measures 0.809x [0.735, 0.967], a directional falsification. On a 4-bit MLX deployment (Apple M4) the curve is sub-parity at every sampled length for both target sizes, and on natural workloads the A100 gives 0.783x on NQ-Open and 1.553x on Spec-Bench for M1. Speculative decoding is an engine-overhead phenomenon as much as a bandwidth one, software weight throttling overstates bandwidth recovery, and a calibrated crossover is scoped to the grid that measured it.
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

The scope is intentionally bounded. The Stage 1 measurements are 16 prompts on one L4 session. The archival T4 results are 32 questions per task and use a software hook, not a DRAM clock change. The replay is a discrete-event replay, not a live service. The prospective measurements did run: fixed-length and context slices on **A100, L4 and T4** for both target pairs, natural-stop NQ-Open and Spec-Bench on the **A100**, and a complete second deployment on an **Apple M4**. The two natural-workload slices on the L4 and T4 are the part of the protocol that did not complete (Issue #15), and the L4 natural attempt was a resource failure, not a negative performance result. Where hardware, engine and precision change together we claim only that a rule did not travel, never why. We report those boundaries as part of the result rather than as a footnote.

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
| E5 | 108 forced-length and context pairs per target on each of A100, L4 and T4, plus 580 natural-stop pairs per target on the A100 | vLLM 0.34.0 on cloud GPU | frozen prediction scored on its own device; cross-deployment and cross-GPU transfer | a hardware-causal experiment; L4/T4 natural workloads |
| E6 | frozen protocol on one independent deployment: 96 forced-length pairs, 240 at a second target size, 100 NQ-Open pairs twice, 480 Spec-Bench first turns, 240 held-out routing items | Apple M4, 4-bit MLX, MLX-LM 0.32.2 | deployment-transfer failure; routing degeneracy | an L4 replicate; a bandwidth or quantization effect |
| E7 | temperature sensitivity, and the natural-workload slices on L4 and T4 | vLLM on cloud GPU | the still-unmeasured part | a completed result |

Table: **Evidence ledger.** E0--E6 are reported here; E7 is specified and not reported. The L4 and T4 natural-workload slices were never allocated, and the temperature suite has not run. A result is never used outside the row that produced it, and E5/E6 are never pooled with E0--E4.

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

Table: **Draft-length sweep (E0).** M1 is Qwen2.5-1.5B + 0.5B; M2 is Qwen2.5-3B + 0.5B. M2 gamma=2 was not run. Values are visible-token goodput (tok/s); acceptance and mean output length are discussed in the text. The best gamma is per row, not a global recommendation. **This is the legacy Stage 1 table on the L4 and it is not superseded or repeated by the prospective campaign:** the L4/M2 gamma=3 NQ-Open cell (1.231x) is the only measurement of that cell and stays as reported, while the prospective L4 sweep has no natural-workload slice at all and the prospective A100/M2 NQ-Open cell is a tie (0.962x [0.899, 1.024]). The two experiments use different `max_model_len` and `max_num_seqs` (the Stage 1 versus prospective runtime-configuration table in the generated section), so they must not be compared row by row.

The NQ-Open collapse is explained by acceptance and length together. At gamma=3, M1's NQ-Open acceptance is 0.379 versus 0.787 on GSM8K; at gamma=8 it falls to 0.284 while the draft cost triples. The target verifies a block that is mostly rejected, and the five-token answer ends before the block is amortized. M2's NQ-Open acceptance is higher at short gamma (0.636 at gamma=1, 0.461 at gamma=3), which helps explain why M2 crosses one on NQ-Open while M1 does not. In this pair, task and target size, not the device alone, decide. That statement is a *Stage 1* finding: the prospective A100 natural slice agrees with it for M1 (0.783x on NQ-Open against 1.553x on Spec-Bench) but not for M2, whose A100 NQ-Open cell is a tie rather than a win.

Table 7 varies batch size at gamma=3 on a fixed 128-token GSM8K workload. The B=1 point (1.77x) is a best-case single-prompt measurement and is not directly comparable to the mixed-task engine axis; it isolates the batch effect. The speedup falls monotonically in *this grid*: 1.77 at B=1, 1.60 at B=4, 1.18 at B=16, 1.02 at B=32, and 0.89 at B=64 for identical prompts; the heterogeneous mix crosses earlier (0.95 at B=32, 0.83 at B=64). These cells are the *first sampled* crossing on B in {1,2,4,8,16,32,64} only; the interpolated `B_crit` of 35.0 (identical) and 23.0 (diverse) is the model quantity, not a measurement, and it is reported next to measured values of 35.02 and 23.04 exactly so the two are not confused. The model predicts 41.4 and 28.2 against those interpolated values, errors of 18.3% and 22.3%. The claim is scoped to M1, gamma=3, GSM8K with forced 128-token outputs, 1.5B+0.5B, and the L4; nothing here says where a different model pair, task or draft length would cross.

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

Table: **Held-out prediction (E3).** "Direction" is the number of sign errors over n; a prediction is wrong in direction if it crosses 1.0 while the measurement does not, or vice versa. The lookup uses eight records drawn from the model's calibration set; it is not measurement-matched. R2 is computed on speedup values; a negative value means the predictor is worse than the mean of the held-out points. The M2 rows transfer the L4 constants and pooled survival curve to an unseen target, so 4.42% is a cross-model transfer error, not a fit error.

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

That prediction has now been scored twice, and the score depends on the device. **On the L4, the calibration device itself**, the fixed-length sweep in the next section gives 0.960x [0.803, 1.072] at L=4 for M1, an interval spanning one, and 0.809x [0.735, 0.967] for M2, an interval entirely below one. So the L=4 cell of the frozen curve is *unresolved* for M1 and *directionally falsified* for M2. **On the M4 deployment** both targets are sub-parity at every sampled length and the predicted crossover does not occur at all. Table 11 lists the prediction exactly as it was frozen, so both comparisons are against a number that existed before any of the measurements.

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

Table: **Serving replay (E4).** 16 requests, 7 short, mean output 67.8 tokens, draft-cost ratio 0.329, max batch 8. "Wrong spec" is a *trigger* count of short requests that speculated under the v1 definition, not a measured loss count; "net loss" counts lost minus won speculative requests against each request's isolated AR service time. E2E P95 is request completion latency, not an SLO attainment rate. The oracle maximizes goodput with hindsight labels; it is not a latency upper bound (its E2E P95 is worse than the gate on bursty-0.95). The same-trace counterfactual and its ranges are in the generated section.

The gate's apparent safety benefit does not survive an audited counterfactual, and the audit is in the generated section below. The v1 metric counted a request as a *wrong speculative request* when speculating on it increased its own isolated service time, which lets queueing leak into the comparison; on that metric the gate had one or zero such requests against six for static gamma=3. Two corrections follow. First, the zero is **structural**: the gate's warm-up length equals the short-request cutoff (8 tokens), so a request that finishes inside the warm-up can never speculate, and the count is a property of the trigger design rather than a measured harm reduction. Second, replaying an Always-AR schedule over the identical arrivals, request ids, batch cap and sampler seed and joining on `request_id` changes the sign: under that same-trace counterfactual, on the static $\gamma=3$ arm the net is between -6 and -3 across the four trajectories and on the gate between -9 and -2, and the gate still slows short requests on every trajectory. On the same-trace metric neither policy is the net loser the v1 number described.

What the replay does support is a negative claim, and it holds under both metrics. The gate does not dominate static gamma=3. On Poisson-0.95 its E2E P95 is 2039.7 ms versus 2020.9 ms (0.9% worse), and its TTFT P95 is 84.4 ms versus 71.0 ms (18.9% worse); on bursty-0.95 its E2E P95 is 2060.5 versus 2063.9 (0.2% better), TTFT 107.3 versus 128.6 (16.6% better), and ITL 20.4 versus 28.9 ms (29.4% better). Its goodput equals static gamma=3 on every trajectory. The trade is trajectory-dependent, so the gate is a latency hedge, not a free win. The modeling scope also bounds the result: the replay shares one AR TTFT and one E2E latency model across all policies, it does not charge the draft KV build, and the hindsight `oracle` uses hindsight labels so it is not an upper bound on anything.

The oracle's behavior is a useful warning. It maximizes goodput with hindsight, but its E2E P95 is 2357.9 ms on bursty-0.95, worse than the gate's 2060.5 ms. Goodput and tail latency are different objectives; an "oracle" for one is not an oracle for the other. The same caution applies to the SLOs: all reported P95s are below 500/120/5000 ms, so the SLO thresholds do not discriminate among these policies at this scale. We do not report an SLO attainment rate as a result.

![**Serving Pareto.** End-to-end P95 versus goodput for four trajectories and the compared policies. The gate (star) removes wrong speculation but sits near, not beyond, the static-gamma frontier; the hindsight-goodput oracle is not a latency oracle. The configured SLOs are above all points at this 16-request scale.](../results/v2_paper/figs/fig5_serving_pareto.svg)

# Counterexamples and Negative Results

A measurement paper is only as useful as its failures. We collect the ones that constrain the thesis.

* **Native speculation is slower on both archive tasks.** GSM8K 0.774x and NQ-Open 0.565x at native T4 speed. A paper that reports only the throttled 40 GB/s arm would miss this.
* **NQ-Open never crosses one for M1 on the L4.** The best M1 NQ-Open arm is gamma=1 at 0.763x; gamma=3 is 0.645x and gamma=8 is 0.368x. The short-answer regime is a loss, not a small win.
* **The engine sign flip is not a clean CUDA-Graph effect.** HF SDPA, vLLM eager, and vLLM CUDA Graph differ in kernels, attention backend, scheduling, and graph capture. The experiment establishes engine dependence, not a single mechanism.
* **The gate does not dominate static gamma=3.** On Poisson-0.95 its E2E P95 is 0.9% worse and its TTFT P95 is 18.9% worse; on Poisson-0.5 it is 4.0% worse in E2E P95; its goodput equals static gamma=3 on all four trajectories.
* **The published 6--8 range was off by one.** The committed replay gives a v1 baseline net-loss range of 6..7, not 6..8; the gate's 1..3 is correct. The generated section states both.
* **The gate's short-request safety was a metric artefact.** Its zero trigger count is structural (`k_warmup == short_request_cutoff == 8`), and under a same-trace counterfactual its net is -9 to -2 and it still slows short requests on every trajectory.
* **The L4 natural-workload slices never ran.** NQ-Open and Spec-Bench completed on the A100 only (0.783x and 1.553x for M1; 0.962x and 1.562x for M2). That is Issue #15, and no L4 or T4 natural number is quoted anywhere in this paper.
* **The batch affine baseline is as accurate as the analytic model.** On the eight held-out L4 batch cells a same-information `T(B) = a + bB` fit reaches 3.62% MAPE against 3.72% for the analytic model, with zero direction errors on both. The analytic model's case rests on transfer, not on accuracy at the batch level.
* **Always-AR is the wrong deployment rule.** On the 16 held-out configurations speculation wins 13 times, so "always speculate" is correct 81.2% of the time and "always AR" only 18.8%. Any gate or controller must beat Always-spec to be worth measuring.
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
<!-- END MEASURED -->

# The Frozen Protocol and What It Has Produced

The protocol was frozen and committed before any prospective timing was taken, so the predictions above cannot have been shaped by the results. Refitting the predictor on the new measurements remains prohibited; the L4 constants in this paper are unchanged. Table 15 lists the design with its execution status. The full protocol, including stop handling, hashing, and failure rules, is in the artifact.

| Suite | Items | Intervention | Primary endpoint | Status |
|:--|:--|:--|:--|:--|
| Fixed-length sweep | 4 prompts x 12 lengths x 2 passes | identical 256-token prompts; twelve forced lengths from 2 to 256; EOS suppressed; AR vs fixed gamma | paired total-wall ratio AR/spec; first sampled L at or above parity; full curve, not best point | **run on A100, L4, T4** (108/108 pairs per target pair per GPU) and **on M4** (108/108 per target size) |
| Context mechanism | 4 prompt endings x 3 contexts | 2,048/4,096/8,192 input tokens; forced L=32; same hardware/engine | whether the L=32 gain persists with context; synthetic context, not a retrieval benchmark | **run on A100, L4, T4** (24/24 pairs each) and **on M4** (24/24) |
| NQ-Open held-out | 100 pre-frozen questions | identical few-shot templates; natural stops; paired AR/spec | request-rate ratio, visible-token goodput, TTFT, visible/raw hashes, lengths | **run on A100** (100 pairs per model); **run on M4 twice** (200 pairs, second pass order-reversed); **not run on L4 or T4** (Issue #15) |
| Spec-Bench mixed | 480 items | first user turn; cap 64 tokens; one pass | mixed-workload throughput; no quality claim | **run on A100** (480 pairs per model) and **on M4** (480 pairs) |
| Model size | 240 held out + 96 + 100 | 3B target, gamma=5 from L4, same draft | does a larger target rescue the prediction | **run on A100, L4, T4 and M4**, both targets |
| Temperature sensitivity | 4 per category (24) | temperature 0.6; matched per-request seed | sensitivity only; no distributional-equivalence claim | not run |
| L4/T4 natural workloads | 580 pairs per model | vLLM NQ-Open + Spec-Bench | does the natural-stop result hold off the A100 | **never allocated** (Issue #15); the L4 attempt was reclaimed mid-suite and 14 further allocations were refused |

Table: **Frozen prospective protocol.** Executed rows report measured results in the generated section below. The unexecuted rows are resource failures, not negative performance results. The M4 rows are an independent deployment, not an L4 replicate: hardware, engine and precision change together, so a difference there falsifies transfer and cannot isolate bandwidth. The A100/L4/T4 rows are the same engine configuration on three GPUs, which is what makes the two-denominator comparison in the generated section possible.

The protocol was falsifiable in advance, and here is the audit against it, device by device.

**On the L4, the calibration device.** The M2 curve is falsified at the predicted cell: the model says 1.148x at four output tokens and the measurement is 0.809x with an interval entirely below one, so the direction is wrong, not merely the magnitude. The M1 curve is *not* resolved at that cell: 1.035x predicted, 0.960x measured, interval [0.803, 1.072] spanning one. The first sampled crossing lands at L=5 for M1 and L=6 for M2 rather than the interpolated `L_crit = 4`, and neither curve is monotone, so the "crosses at four" statement is wrong for both models while only M2's is a sign error.

**On the M4 deployment.** The reported outcome belongs to the earlier version of this section and still holds: the M1 curve is sub-parity at every sampled length, 0.761x at four tokens with an interval entirely below one, and the NQ-Open run does not show the predicted direction (0.760x, and 0.732x order-reversed).

**Across GPUs.** The doubling hypothesis is inverted rather than confirmed: on L4 and T4 the larger target benefits more (1.866x versus 1.838x on the L4; 2.080x versus 1.721x on the T4), while on the A100 the ordering reverses (M2 1.684x versus M1 1.935x). A single scalar per GPU cannot attribute this, which is the paper's thesis applied to its own cross-device table.

**On natural workloads.** Only the A100 cell exists. There M1 is 0.783x on NQ-Open and 1.553x on Spec-Bench, and M2 is 0.962x (interval containing one) and 1.562x. Short answers lose and long mixed workloads win, on a cloud GPU, for both targets, and the L4/T4 versions of that measurement remain Issue #15.

This is a mixed result and we treat it as the paper's second main finding, not as a caveat. The model's *level* prediction for short output is wrong on its own calibration device for one of two targets and unresolved for the other, and it does not transfer across a change of engine, precision and device at all. Meanwhile its **direction** predictions hold in aggregate: zero sign errors over the 16 held-out L4 conditions, a correct argmax for both targets, and a correct ordering of NQ-Open versus Spec-Bench on the A100. The practical reading for a systems paper is narrow and checkable: a deployed engine should measure its own fixed-length curve before enabling speculation, because a crossover calibrated on one stack is not a safe prior for another, and even recalibrating on the same device does not fix the short-output cell.

The prospective measurements enter the argument as new evidence levels and are never pooled with the calibration. The protocol is included so that the result can be judged against a prediction that existed before the measurement.

# Conclusion

Speculative decoding is usually described as a way to trade draft compute for target memory traffic. That description is correct but incomplete. On the same L4, with the same tokenized prompts and the same model pair, the measured spec/AR ratio moves from 0.805 to 1.577 on GSM8K as the engine stack changes; on NQ-Open it stays below one for M1. The engine's per-round overhead is a first-order determinant of the sign; device bandwidth alone does not determine it. A paper that reports a speculative speedup without the engine has not specified the measurement.

The software weight-delivery hook is a useful stress test, but it is not a bandwidth knob. It leaves 15.1% of target and 27.6% of draft weight bytes on the native path, and throttled delivery is only 27--58% of request time. The headline 85.2% recovery is real as a ratio between spec at 40 and AR at 80, but it is 40.2% of native AR and it comes with a 9.7% worse GSM8K P95. "Recovers 85% of bandwidth" is not the same as "recovers 85% of throughput," and neither is the same as "meets the latency SLO."

The calibrated roofline model earns a qualified place. It predicts pooled held-out speedup at 4.85% MAPE with zero direction errors, beats the eight-record lookup, transfers to a 3B target zero-shot, and gets B_crit and gamma* right. It fails on the gamma tail (R2 -1.238), overpredicts gamma=5 and gamma=8, and fails on natural NQ-Open rows by 60--73%. The right conclusion is not "the model works" or "the model does not work"; it is "the model interpolates the measured regime and must not be used to claim a short-answer crossover it has not measured."

The delayed gate is a similar qualified result, and one of its two headline claims did not survive audit. Its zero short-request trigger count is structural rather than measured, and under a same-trace counterfactual it does not remove the short-request harm it was credited with. What remains is the negative half: it does not dominate static gamma=3 on goodput or E2E P95, so a service that values tail latency alone should not assume it wins.

Four practices follow. First, report matched-prompt results with the engine named, and report raw, visible, and answer-level parity separately. Second, compute round yield from prefix survival, not from an aggregate accepted/drafted ratio; the old formula undercounts by 16.7% on GSM8K and 26.1% on stop-controlled NQ-Open, and the engine counter is inflated by 43 acceptances across the four audited blocks for the same reason. Third, treat software bandwidth emulation as a component stress test, not a device-level intervention, and report the bytes and time shares that the emulator does not cover. Fourth, and now with our own counterexample behind it, measure the fixed-length curve on the *exact* deployment that will run the speculation: a crossing calibrated on the L4 did not survive its own L4 prospective sweep for the 3B target, and did not survive a change of engine, precision and device at all for either target. The cost of checking is one afternoon of paired runs, and every number in the generated section is regenerated from those runs by a single audit script.

# Artifact and Reproducibility

The supplemental artifact is self-contained and anonymous. All paths below are relative to the repository root. The audit is pure standard-library Python and recomputes the archive numbers without a GPU:

```
cd code
python3 roofline_model.py audit
python3 calibrate_stage1.py
python3 serving_replay.py smoke
python3 plot_paper_figs.py
python3 paper_archive_evidence.py --check
python3 paper_cross_gpu_audit.py --check
python3 paper_quality_audit.py --check
python3 paper_engine_signflip_audit.py --check
python3 heldout_metric_audit.py
python3 paper_figures.py
cd ..
python3 paper/results_section.py
python3 paper/assemble.py
```

Each `--check` invocation rebuilds the corresponding `results/v2_paper/*_audit.json` from the committed raw files, verifies every SHA-256 it depends on, and exits non-zero on any drift. `paper/results_section.py` regenerates `paper/measured-results.md` from those audit JSONs, `paper/audit_sections.py` (imported by it) and the prospective `.summary.json` files; it refuses to emit a number it cannot read from a committed artifact. `paper/results_section.py --check` fails if the checked-in section is stale. `paper/assemble.py` splices that section into this manuscript between the `BEGIN MEASURED` / `END MEASURED` markers, so the measured section cannot be edited by hand.

For any single prospective run:

```
cd code
python3 paper_paired_summary.py RUN.jsonl --out S.json
python3 paper_routing.py --spec SB.jsonl --nq NQ.jsonl --out R.json
```

The audits and what they produce: `roofline_model.py audit` writes `results/v2_paper/archive_audit.json` with 24/24 checks passing; `calibrate_stage1.py` writes `stage1_l4_calibration.json` with the seven Go/No-Go gates and decision `GO`, where `GO` means "proceed to Stage 2," not "validated for production"; `serving_replay.py smoke` writes `serving_replay.json`; `paper_archive_evidence.py` writes `paper_archive_evidence.json` and `--check` reproduces it byte-for-byte; `paper_cross_gpu_audit.py`, `paper_quality_audit.py` and `paper_engine_signflip_audit.py` write the two-denominator, divergence/quality and engine-interval audits; `heldout_metric_audit.py` writes `heldout_metric_audit.json`. `paper_figures.py` writes the three SVGs used here to `paper/figures/` and reports zero text collisions in `figures_manifest.json`.

The measured inputs are `results/v2_paper/stage1_l4_results.json` (Stage 1 L4), `results/paired-benchmark-summary.json` and `results/paired-benchmark-data.zip` (archive), `results/weight-bandwidth-results.json` (weight hook), `results/metric-runs.jsonl.gz` (archive repetitions), `results/v2_paper/hardware_profile_{t4,l4,a100}.json`, and the frozen-model snapshot `results/v2_paper/frozen_model_snapshot.json` taken from commit `f957c89`, which is the baseline the Issue #18/#19 deltas are measured against. The frozen split is `results/v2_paper/splits.json`. The prospective measurements are `results/v2_paper/prospective/*.jsonl` with `.summary.json` siblings, produced by `code/mac_paper_anchor.py` (M4) and `code/paper_measure.py` (vLLM on A100, L4 and T4). Every runner writes durable JSONL with fsync and treats a resource failure as a failure, not a negative result, which is why a reclaimed L4 session contributes no row.

The paper's claims can be checked at five levels. The archive audit recomputes the 16.7%/26.1% bias and the 15.1%/27.6% leak from the committed JSON and trial records. The calibration recomputes every held-out MAPE, R2, direction error, B_crit, gamma*, and the KV-traffic, `F_eff` and `tau_step` audits, from the frozen JSON. The replay recomputes every policy's goodput, P95, trigger count, net loss, and the same-trace counterfactual from the same 16 requests. The audits recompute the two-denominator intervals, the divergence and answer-quality tables, the engine intervals and the estimator vocabulary directly from the raw request records, verifying each SHA-256 first. The prospective summaries recompute every ratio from the raw request records and fail closed unless both arms of every planned pair are present, so a partial run cannot enter a table. The prospective inputs are reproducible from pinned public artifacts: `code/prepare_paper_workloads.py` rebuilds the 580 prompts from the NQ-Open and Spec-Bench revisions named in `prepare_paper_workloads_provenance.json` and refuses to proceed if a pinned hash changes. Prompt and answer text is kept out of the repository; the sidecar stores ids, hashes and counts only.

The test suite is `python3 -m unittest discover -s tests`. The modules that guard the audits and tables in this paper are `tests.test_paper_measurements`, `tests.test_paper_cross_gpu_audit`, `tests.test_paper_quality_audit`, `tests.test_paper_engine_signflip_audit`, `tests.test_paper_archive_evidence`, `tests.test_paper_audit_common`, `tests.test_prepare_paper_workloads`, `tests.test_roofline_model` and `tests.test_plot_paper_figs`; each runs on a CPU-only host and none of them needs a GPU. The suite is a regression check on the analysis code, not an independent replication of the measurements.

```{=latex}
\bibliographystyle{mlsys2025}
\bibliography{references}
```

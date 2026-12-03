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

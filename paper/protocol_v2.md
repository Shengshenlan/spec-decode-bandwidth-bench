# Route B Pre-Registered Protocol (`paper/protocol_v2.md`)

**Linked Issue:** `#22`
**Pre-registration Rule:** This document is committed **before** executing any Route B cloud GPU measurement. All quantitative predictions below are derived solely from v1 L4/A100 `M1/M2` measurements already committed at `a7038c3` and published hardware bandwidth specs; no Route B data may be used to refit these predictions retroactively. Every completed run (including misses, counterexamples, and throttled sessions) is archived verbatim.

---

## 1. Governing Hypothesis: Launch-Floor vs. Bandwidth-Wall Regime Law

Existing v1 `fixed (L=256)` decode-only per-step latency on `vLLM 0.34.0` (`FULL_AND_PIECEWISE` CUDA Graph, BF16):

| GPU (Nominal Peak BW) | M1 (`1.5B`, 3.08 GB) AR step | M2 (`3B`, 6.18 GB) AR step | Two-Point Linear Fit $t_{\text{AR}}(W) = \tau_0 + W / BW_{\text{eff}}$ |
|---|---:|---:|---|
| **L4** (300 GB/s) | 14.58 ms | 27.26 ms | $\tau_{0,\text{L4}} \approx 1.98\text{ ms}$, $BW_{\text{eff,L4}} \approx 244.5\text{ GB/s}$ (81.5% peak) |
| **A100-40GB** (1555 GB/s) | 5.71 ms | 8.47 ms | $\tau_{0,\text{A100}} \approx 2.97\text{ ms}$, $BW_{\text{eff,A100}} \approx 1123\text{ GB/s}$ (72.2% peak) |

Define **AR Achieved Bandwidth Utilization**:
$$U_{\text{BW}} = \frac{W_T / BW_{\text{peak}}}{t_{\text{AR,step}}}$$

and **Speculation Round-Cost Ratio**:
$$c_{\text{round}} = \frac{t_{\text{spec,round}}}{t_{\text{AR,step}}}$$

Under a naive pure-bandwidth roofline, $c_{\text{round}}^{\text{naive}} = 1 + \gamma \frac{W_D}{W_T}$ (independent of GPU). Under the **Launch-Floor Regime Law**:
$$c_{\text{round}}^{\text{regime}} \approx \frac{t_{\text{verify}}(W_T, \gamma) + \gamma \cdot t_{\text{draft,step}}(W_D, L_D) + \tau_{\text{sync}}}{t_{\text{AR,step}}(W_T)}$$
where a small multi-layer draft model (`Qwen3-0.6B`, 28 layers) stays pinned near its per-step launch floor $\tau_{0,D}$ on high-bandwidth GPUs (A100), inflating $c_{\text{round}}$ far above $c_{\text{round}}^{\text{naive}}$ when target $W_T$ is small, until either:
1. **$W_T$ scales up (`1.7B -> 8B -> 14B`)** so target decode moves from launch-floor-bound ($U_{\text{BW}} \approx 35\text{--}40\%$) to bandwidth-bound ($U_{\text{BW}} \approx 65\text{--}85\%$), OR
2. **Draft depth collapses (`28 layers -> 1 layer EAGLE-3 -> 0 layer N-gram`)**, removing the draft launch floor directly.

---

## 2. Frozen Quantitative Predictions (Pre-Measurement)

All predictions below are for `B=1`, `L=256` (`fixed_v2`, BF16, vLLM `0.34.0`, CUDA Graph `DEFAULT`):

| Model Pair | Paradigm (Draft Depth) | $\gamma$ | GPU | Pred. $t_{\text{AR}}$ (ms) | Pred. $U_{\text{BW}}$ | Naive $c_{\text{round}}$ | **Regime Pred. $c_{\text{round}}$** | Qualitative Directional Prediction |
|---|---|---:|---|---:|---:|---:|---:|---|
| `Qwen3-1.7B + 0.6B` | `draft_model` (28L) | 3 | L4 | 16.0 | 72% | 2.05 | 2.15–2.35 | Similar to Qwen2.5-M1; NQ `<1.0×`, Spec-Bench `>1.3×` |
| `Qwen3-1.7B + 0.6B` | `draft_model` (28L) | 3 | A100 | 6.0 | 37% | 2.05 | 1.90–2.40 | Launch-floor bound; NQ `<1.0×` |
| `Qwen3-8B + 0.6B` | `draft_model` (28L) | 5 | L4 | 69.0 | 79% | 1.37 | 1.45–1.60 | Bandwidth-bound; Spec-Bench speedup higher than 1.7B |
| `Qwen3-8B + 0.6B` | `draft_model` (28L) | 5 | A100 | 17.5 | 60% | 1.37 | **1.65–2.05** | **Key falsifiable gap**: A100 $c_{\text{round}}$ stays **higher** than L4 despite 5.2× higher HBM BW because 28L 0.6B draft hits launch floor |
| `Qwen3-8B + EAGLE-3` | `eagle3` (**1L**) | 5 | L4 | 69.0 | 79% | 1.06 | 1.08–1.22 | Modest improvement over 0.6B on L4 |
| `Qwen3-8B + EAGLE-3` | `eagle3` (**1L**) | 5 | A100 | 17.5 | 60% | 1.06 | **1.15–1.35** | **Key falsifiable gap**: Eliminating 28L draft floor cuts A100 $c_{\text{round}}$ sharply; EAGLE-3 gain over 0.6B is **larger on A100 than on L4** |
| `Qwen3-8B + N-gram` | `ngram` (**0L**) | 5 | L4 & A100 | 69.0 / 17.5 | 79% / 60% | ~1.00 | 1.02–1.15 | Near-zero draft cost; wins strongly on extractive tasks (`rag`, `summarization`), near-parity or slight loss on non-extractive/short `nq_open` |
| `Qwen3-14B + 0.6B` | `draft_model` (28L) | 5 | A100 | 29.3 | 65–75% | 1.20 | **1.40–1.60** | Scaling 8B -> 14B on A100 lowers $c_{\text{round}}$ and increases Spec-Bench speedup monotonically relative to 1.7B and 8B |
| `Llama-3.1-8B + 1B` | `draft_model` (**16L**) | 5 | L4 | 67.7 | 79% | 1.77 | 1.80–1.95 | Cross-family transfer; higher weight ratio (1B/8B) than Qwen3 (0.6B/8B) raises L4 $c_{\text{round}}$ |
| `Llama-3.1-8B + 1B` | `draft_model` (**16L**) | 5 | A100 | 17.3 | 60% | 1.77 | **1.55–1.85** | **Cross-family launch-depth prediction**: 16L Llama-1B has fewer layers than 28L Qwen3-0.6B, so A100 $c_{\text{round}}$ gap vs L4 is **smaller** (or reversed!) compared to Qwen3-8B+0.6B |

**Additional Frozen Predictions:**
- **P-Profile (Exp 1A)**: On `Qwen2.5-1.5B` (A100 & L4), `enforce_eager=True` exhibits >40% GPU idle bubble fraction; `compile_no_cg` recovers only part of the gap, while `cg_default` (`FULL_AND_PIECEWISE`) eliminates the majority of host launch bubbles and produces the sign-flip.
- **P-Drift (Exp 1B)**: Under dual-resident per-request AB/BA interleaving with 1 Hz `nvidia-smi` telemetry, `T4 M2` unthrottled Spec-Bench speedup lies in `[1.45×, 1.65×]` (refuting the `2.770×` single-session thermal-throttle artifact) and session-level hierarchical CIs are strictly wider than single-session prompt bootstrap CIs whenever SM clock drift occurs.
- **P-BF16 (Exp 1C)**: On the same L4 hardware and same 60 Spec-Bench prompts, `float16` exhibits a significantly higher AR-vs-Spec exact visible hash match rate than `bfloat16`, while normalized token-F1 similarity remains >0.95 for both (confirming numerical mantissa sensitivity rather than semantic corruption).
- **P-Concurrency (Exp 3A/3B)**: On `Qwen3-8B` (A100 & L4), `EAGLE-3` sustains speedup to a strictly higher concurrency knee $B_{\text{crit}}$ than `Qwen3-0.6B` draft_model; under mixed NQ-Open + Spec-Bench Poisson arrivals, a zero-oracle queue-depth gate (`disable spec when num_running > B_crit`) avoids high-load throughput collapse while preserving low-load speedup.

---

## 3. Measurement Discipline & Anti-Drift Rules

1. **1 Hz Hardware Telemetry (`code/gpu_telemetry.py`)**: Every GPU session runs a 1 Hz `nvidia-smi` sampler recording `sm_clock_mhz`, `mem_clock_mhz`, `temp_c`, `power_w`, `pstate`, `throttle_reasons`, and `mem_used_mb`. Every session JSONL carries a summary of telemetry min/median/max SM clock and throttled-sample percentage.
2. **Interleaving & Session Replication**:
   - Where dual engines fit in VRAM (`M1` on T4/L4; `M2` on L4), `Exp 1B` uses true **per-request AB/BA interleaving** inside the same session plus **3 independent Colab sessions**.
   - For single-engine 8B/14B runs, arm order alternates across replicates (`ar->spec` / `spec->ar`) and telemetry flags any session where SM clock drops >10% from median.
3. **Workload Upgrades**:
   - `fixed_v2`: 8 distinct prompts (2 per category: QA, translation, summarization, math) × 2 shuffled reps across `L ∈ {2, 4, 8, 16, 32, 64, 128, 256}` at 256 input tokens.
   - `nq_open`: all 100 pre-frozen held-out prompts (`splits.json`), with `normalized_visible_sha256` for offline strict EM against validation aliases.
   - `spec_bench_240`: the exact 240 pre-frozen held-out prompts (`40 × 6` tasks via `derive_seed('calibration', 'spec_bench:' + task)`) at `cap=64`.
   - `spec_bench_uncapped`: the first 10 held-out prompts per category (60 total) at `cap=256`.
   - `temp_v2`: the first 8 held-out prompts per category (48 total) at `temperature=0.6`, matched per-request seeds.
4. **Qwen3 Non-Thinking Discipline**: Prompts are raw completion / benchmark strings (no `<think>` trigger). Phase 0.5 smoke test explicitly checks raw outputs for `<think>` leakage before launching Phase 1–3.
5. **No Raw Text Publication**: Public JSONL artifacts record hashes, token counts, latencies, commits, and telemetry only — never raw benchmark prompts or answers.

---

### Execution Record Addendum (appended after measurements; frozen text above is unchanged)

Everything above line 69 was committed at `890e143` (2026-12-08 15:34 +0800) strictly before any Route B GPU execution (`45ceba2` onward). Notable execution deviations and disclosures recorded transparently:

1. **`disable_by_batch_size` unavailable in vLLM `0.34.0`**: Phase 0.5 smoke test (`results/v2_paper/route_b/smoke05/results.jsonl`) confirmed that vLLM `0.34.0` v1 `SpeculativeConfig` rejects `disable_by_batch_size` (`ValidationError: Unexpected keyword argument`). Consequently, the planned queue-depth gate arm of Exp 3B was omitted rather than substituted post-hoc; Exp 3B reports live continuous-batching Poisson serving across `AR`, `0.6B draft_model`, and `1L EAGLE-3`.
2. **Pre-registered `c_round` scorecard (`6/10` exact interval hits)**: Automated scoring in `code/route_b_audit.py` records 6 exact interval hits and 4 misses (`L4_Q3_17B`: `1.993` vs `[2.15, 2.35]`; `L4_Q3_8B_eagle3`: `1.248` vs `[1.08, 1.22]`; `A100_Q3_8B_eagle3`: `1.123` vs `[1.15, 1.35]`; `A100_LL3_8B`: `1.916` vs `[1.55, 1.85]`). Moreover, two-point refitting on A100 `8B/14B` yields $BW_{\text{eff}} \approx 1.37\text{ TB/s}$ (88% of peak) and $\tau_0 \approx 2.3\text{ ms}$, showing that the v1 `1.5B/3B` linear fit (`72.2%`, `2.97 ms`) underestimated large-model bandwidth efficiency due to small-model per-step latency floors.
3. **Qwen3 `<think>` leakage audit**: Phase 0.5 smoke showed `0` tags; across all full-matrix Route B sessions, `4` individual requests in `p2_hb_prof_8b14b` emitted a `<think>` token and are explicitly tracked in `results/v2_paper/route_b/route_b_audit.json`. Under the post-hoc L4 chat-template control (`closure_l4`, `enable_thinking=False`), `0/300` requests emitted `<think>`.
4. **Telemetry `drift_flag` refinement**: Initial v2 runs computed `sm_clock_drop_pct` across idle/compilation samples (`210 MHz`) and flagged L4's steady-state `72W SwPowerCap` (`0x4`). `code/gpu_telemetry.py` and `code/route_b_audit.py` now compute active inference-phase clock drops relative to active median (`>10%` threshold) separately from `SwPowerCap`, verifying `0.0%` active clock drop on A100 (`1410 MHz`), `2.8–6.7%` on L4 matrix/closure sessions, and `46.5%` active clock drop (`drift_flag=True`) on `p1b_t4_m2_rep3`.
5. **Post-hoc closure controls (`closure_l4` / `closure_a100`)**: Added after Round-2 blind review to (i) directly measure standalone `Qwen3-0.6B` and `Llama-3.2-1B` AR step latencies + profiler breakdowns, (ii) run a fair `apply_chat_template(..., enable_thinking=False)` + $\gamma \in \{3, 5\}$ EAGLE-3 control on 60 held-out Spec-Bench prompts, (iii) isolate the `B=2→4` static-batch cliff via `identical` vs `diverse` batch comparison (confirming static-batch straggler amplification rather than a CUDA Graph defect), and (iv) add A100 reversed-arm replication where GPU availability permits.


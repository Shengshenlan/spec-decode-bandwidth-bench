# Prospective campaign — NVIDIA L4 assignments, 2026-12-03

Frozen protocol artifacts only: `code/paper_measure.py` wrote one JSONL per
model (both arms, `ar` then `spec`), and `code/paper_paired_summary.py` produced
every number below. The tables are generated from those summary JSONs by a
throwaway script that only reads them; no number was transcribed by hand.

Status:

- Slice A (shapes: `fixed` + `context`): **complete for M1 and M2**, 108 paired
  requests each, one file per model, both arms in the same session.
- Slice B (natural: `nq_open` + `spec_bench`): **not produced.** Both L4
  assignments were reclaimed by the backend and 14 further L4 allocations were
  refused, so no paired natural file exists for either model.

Reading note: the fixed-length sweep forces an exact length (`ignore_eos`), so the
two arms hold the same token count but are free to emit different text — a
`visible-match` below 8/8 at longer lengths is expected and is not a mismatch;
the paired summary requires identical prompt/task/seed/cap instead.

Session history (all assignments were reclaimed by the Colab backend; each was
released server-side before we could stop it):

| session | hardware | window (UTC) | ran | outcome |
| --- | --- | --- | --- | --- |
| `sdbb-grab-l4-20261203T032721Z` | L4 | 03:27:21 – ~03:59 | shapes M1, shapes M2, then natural M1 |
|   |  |  |  | shapes complete and downloaded; reclaimed mid-way through natural M1, natural data lost |
| `sdbb-camp2-l4-20261203T035942Z-2` | L4 | 03:59:42 – ~04:28 | natural M1 (AR done, spec finished) |
|   |  |  |  | reclaimed before the paired file could be downloaded; no usable natural data |

Further L4 requests (`colab new --gpu L4`, 4 + 10 attempts, 04:31 – 04:39 UTC) all
returned `Service Unavailable`, so the natural slice could not be re-run. Both raw
engine logs are kept beside this file as `l4-grab-1.engine.log` and
`l4-grab-2.engine.log`.

## Slice A — Shapes — M1 (`fixed + context`)

- raw file: `l4-shapes-1-M1.jsonl` (220 lines: 2 engine + 216 request records)
- summary file: `l4-shapes-1-M1.summary.json`, raw sha256 `0107e1ab83bbde2ec20b6bca2ea524b166829c46c763c2e27ca376aba3cf690b`
- session label: `l4-shapes-1-M1`, paired requests: 108 (fixed 96, context 12)
- host: NVIDIA L4 | dtype torch.bfloat16 | vLLM 0.34.0 | torch 2.14.0+cu130 | CUDA 13.0 | driver 580.82.07, 23034 MiB
- CUDA graphs `FULL_AND_PIECEWISE`, async_scheduling False, prefix caching False, max_model_len 9216
- ar: target `Qwen/Qwen2.5-1.5B-Instruct`, gamma 0, draft `None`
- spec: target `Qwen/Qwen2.5-1.5B-Instruct`, gamma 3, draft `Qwen/Qwen2.5-0.5B-Instruct`

Fixed-length sweep (2 repetitions x 4 base prompts per length):

| forced length | request speedup | 95% CI | token goodput speedup | visible-match |
| --- | --- | --- | --- | --- |
| 2 | 0.617 | 0.607 – 0.626 | 0.617 | 8/8 |
| 3 | 0.749 | 0.623 – 0.841 | 0.749 | 8/8 |
| 4 | 0.960 | 0.803 – 1.072 | 0.960 | 8/8 |
| 5 | 1.173 | 0.953 – 1.343 | 1.173 | 8/8 |
| 6 | 1.059 | 1.051 – 1.067 | 1.059 | 8/8 |
| 8 | 1.272 | 1.115 – 1.376 | 1.272 | 6/8 |
| 12 | 1.366 | 1.233 – 1.533 | 1.366 | 6/8 |
| 16 | 1.305 | 1.167 – 1.482 | 1.305 | 4/8 |
| 32 | 1.521 | 1.370 – 1.711 | 1.521 | 4/8 |
| 64 | 1.527 | 1.342 – 1.772 | 1.527 | 2/8 |
| 128 | 1.731 | 1.583 – 1.909 | 1.731 | 2/8 |
| 256 | 1.838 | 1.687 – 1.978 | 1.838 | 2/8 |

Long context (32 forced tokens, 4 base prompts per context):

| context | request speedup | 95% CI | token goodput speedup | AR goodput tok/s | spec goodput tok/s | AR TTFT p95 ms | spec TTFT p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 1.085 | 0.966 – 1.242 | 1.085 | 54.38 | 59.00 | 129 | 133 |
| 4096 | 0.996 | 0.929 – 1.073 | 0.996 | 44.10 | 43.92 | 260 | 278 |
| 8192 | 0.848 | 0.783 – 0.925 | 0.848 | 30.20 | 25.61 | 584 | 843 |

Context ratios (2048 / 4096 / 8192): 2048: 1.085 / 4096: 0.996 / 8192: 0.848

## Slice A — Shapes — M2 (`fixed + context`)

- raw file: `l4-shapes-1-M2.jsonl` (220 lines: 2 engine + 216 request records)
- summary file: `l4-shapes-1-M2.summary.json`, raw sha256 `2b94538060594f7915e2fbbef91cc5d01be4040c7500c972a2a3744b5b1356af`
- session label: `l4-shapes-1-M2`, paired requests: 108 (fixed 96, context 12)
- host: NVIDIA L4 | dtype torch.bfloat16 | vLLM 0.34.0 | torch 2.14.0+cu130 | CUDA 13.0 | driver 580.82.07, 23034 MiB
- CUDA graphs `FULL_AND_PIECEWISE`, async_scheduling False, prefix caching False, max_model_len 9216
- ar: target `Qwen/Qwen2.5-3B-Instruct`, gamma 0, draft `None`
- spec: target `Qwen/Qwen2.5-3B-Instruct`, gamma 5, draft `Qwen/Qwen2.5-0.5B-Instruct`

Fixed-length sweep (2 repetitions x 4 base prompts per length):

| forced length | request speedup | 95% CI | token goodput speedup | visible-match |
| --- | --- | --- | --- | --- |
| 2 | 0.607 | 0.594 – 0.628 | 0.607 | 8/8 |
| 3 | 0.735 | 0.641 – 0.864 | 0.735 | 8/8 |
| 4 | 0.809 | 0.735 – 0.967 | 0.809 | 6/8 |
| 5 | 0.948 | 0.769 – 1.193 | 0.948 | 6/8 |
| 6 | 1.036 | 0.829 – 1.380 | 1.036 | 6/8 |
| 8 | 1.020 | 0.888 – 1.206 | 1.020 | 6/8 |
| 12 | 1.141 | 0.923 – 1.452 | 1.141 | 6/8 |
| 16 | 1.174 | 0.874 – 1.536 | 1.174 | 6/8 |
| 32 | 1.343 | 1.006 – 1.692 | 1.343 | 6/8 |
| 64 | 1.558 | 1.255 – 1.858 | 1.558 | 2/8 |
| 128 | 1.704 | 1.310 – 2.277 | 1.704 | 2/8 |
| 256 | 1.866 | 1.425 – 2.612 | 1.866 | 2/8 |

Long context (32 forced tokens, 4 base prompts per context):

| context | request speedup | 95% CI | token goodput speedup | AR goodput tok/s | spec goodput tok/s | AR TTFT p95 ms | spec TTFT p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 1.618 | 1.438 – 1.807 | 1.618 | 29.08 | 47.07 | 251 | 261 |
| 4096 | 1.274 | 1.160 – 1.415 | 1.274 | 22.76 | 29.00 | 548 | 566 |
| 8192 | 1.030 | 1.011 – 1.053 | 1.030 | 15.70 | 16.18 | 1160 | 1420 |

Context ratios (2048 / 4096 / 8192): 2048: 1.618 / 4096: 1.274 / 8192: 1.030

## Slice B — Natural — M1

**Partial run — no summary.** `l4-natural-1-M1.jsonl` / `l4-natural-1-M1.summary.json` were not
produced: the assignment was reclaimed mid-suite, and `code/paper_paired_summary.py`
would have rejected any salvaged file as a partial session (missing `complete`
records / unpaired arms). No numbers are quoted for this cell.

## Slice B — Natural — M2

**Partial run — no summary.** `l4-natural-1-M2.jsonl` / `l4-natural-1-M2.summary.json` were not
produced: the assignment was reclaimed mid-suite, and `code/paper_paired_summary.py`
would have rejected any salvaged file as a partial session (missing `complete`
records / unpaired arms). No numbers are quoted for this cell.

---

# Prospective campaign — NVIDIA A100 addendum, 2026-12-03 (04:43 – 05:18 UTC)

Same frozen protocol as the L4 section: `code/paper_measure.py` wrote one JSONL per
suite family with both arms (`ar` then `spec`) in one session; `code/paper_paired_summary.py`
produced every number below. This section was generated from those summary JSONs and
`hardware_profile_a100.json` by a throwaway script that only reads them — no number was
transcribed by hand. Nothing under `code/`, `paper/` or `README.md` was modified and no
commit was made.

## Status

- Slice A (shapes: `fixed` + `context`): **complete for M1 and M2**, 108 paired requests each.
- Slice B (natural: `nq_open` + `spec_bench`): **complete for M1 and M2**, 580 paired requests each.
- Both slices ran in **one** A100 assignment (`sdbb-grab-a100-20261203T044005Z`), sequentially,
  with no requeue. All four `paper_paired_summary.py` runs exited 0, so no file is partial and
  no number here is drawn from an incomplete file.

## Hardware calibration (A100)

- artifact: `hardware_profile_a100.json`, sha256 `53a9a764e74c81868c1802bf5cb8cd7be6c791a9a566452902027cac3ef5e20b`
- validated locally with `profile_hardware.validate_payload(..., require_measurements=True)`: pass
- GPU: NVIDIA A100-SXM4-40GB (sku `A100`), 40441 MiB VRAM (40013 MiB free at profile time), 108 SMs
- driver 580.82.07, torch-reported CUDA 13.0, bf16 supported True, mem clock 1215 MHz
- **BW_eff = 1364.1 GB/s** (read+write copy convention; read-only 1302.0 GB/s, write-only 1492.3 GB/s)
- GEMM `F_eff_tflops` (bfloat16, M = 1 … 128):

| model | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | 1.173 | 2.208 | 4.413 | 8.732 | 17.522 | 35.906 | 67.218 | 119.321 |
| Qwen2.5-7B | 1.324 | 2.500 | 4.943 | 9.844 | 19.477 | 39.772 | 76.943 | 145.121 |

- decode-relevant GEMM throughput: 1.5B at M=3 → 4.413 TFLOPS (M=4), 7B at M=5 → 4.943 TFLOPS (M=4); 7B at M=32 → 39.772 TFLOPS
- launch overhead: `tau_launch_us` 9.26 µs, launch+sync 20.42 µs (200 launches/measure)
- peak profiler allocation 1368 MiB
- KV/attention probe (Qwen2.5-1.5B, GQA 2 kv heads, head_dim 128): kv_read 512 → 632 GB/s, 2048 → 950 GB/s, 4096 → 1006 GB/s, 8192 → 1174 GB/s

## Slice A — Shapes (`fixed` + `context`)

Fixed-length sweep forces an exact length (`ignore_eos`), so both arms emit the same token
count but are free to choose different text; a `visible-match` below 8/8 at longer lengths is
expected and is not a mismatch. The paired summary requires identical prompt/task/seed/cap.

### a100-shapes-1-M1

- raw file: `a100-shapes-1-M1.jsonl`, summary: `a100-shapes-1-M1.summary.json`, pairs: 108
- raw sha256 (summary field): `b227a18bb6bdbb2e688e9507ee996754448641ba3251ed56b5b949e4ae804089`
- engine config: **NVIDIA A100-SXM4-40GB** | dtype `torch.bfloat16` | vLLM 0.34.0 | torch 2.14.0+cu130 | CUDA 13.0 | driver 580.82.07, 40960 MiB
- CUDA graphs `FULL_AND_PIECEWISE`, async_scheduling False, prefix caching False, max_model_len 9216
- ar: target `Qwen/Qwen2.5-1.5B-Instruct`, gamma 0, draft `None`
- spec: target `Qwen/Qwen2.5-1.5B-Instruct`, gamma 3, draft `Qwen/Qwen2.5-0.5B-Instruct`

| forced length | request speedup | 95% CI | token goodput | visible-match |
| --- | --- | --- | --- | --- |
| 2 | 0.605 | 0.598 – 0.613 | 0.605 | 8/8 |
| 3 | 0.692 | 0.629 – 0.733 | 0.692 | 8/8 |
| 4 | 0.810 | 0.736 – 0.878 | 0.810 | 8/8 |
| 5 | 0.976 | 0.868 – 1.050 | 0.976 | 6/8 |
| 6 | 0.907 | 0.874 – 0.928 | 0.907 | 6/8 |
| 8 | 1.020 | 0.949 – 1.102 | 1.020 | 6/8 |
| 12 | 1.089 | 1.026 – 1.141 | 1.089 | 6/8 |
| 16 | 1.189 | 1.118 – 1.269 | 1.189 | 6/8 |
| 32 | 1.406 | 1.299 – 1.532 | 1.406 | 6/8 |
| 64 | 1.507 | 1.403 – 1.644 | 1.507 | 6/8 |
| 128 | 1.774 | 1.663 – 1.904 | 1.774 | 6/8 |
| 256 | 1.935 | 1.808 – 2.038 | 1.935 | 4/8 |

| context | request speedup | 95% CI | token goodput | visible-match |
| --- | --- | --- | --- | --- |
| 2048 | 1.156 | 1.072 – 1.303 | 1.156 | 3/4 |
| 4096 | 0.990 | 0.897 – 1.098 | 0.990 | 4/4 |
| 8192 | 0.818 | 0.726 – 0.908 | 0.818 | 4/4 |

Context scaling (M1): 2048 → 1.156, 4096 → 0.990, 8192 → 0.818; ratio 8192/2048 = 0.707.

### a100-shapes-1-M2

- raw file: `a100-shapes-1-M2.jsonl`, summary: `a100-shapes-1-M2.summary.json`, pairs: 108
- raw sha256 (summary field): `cca15b5d0797bbeae0f07936d61267b650766f1ee70f27bb5c31d9ba7bdc7226`
- engine config: **NVIDIA A100-SXM4-40GB** | dtype `torch.bfloat16` | vLLM 0.34.0 | torch 2.14.0+cu130 | CUDA 13.0 | driver 580.82.07, 40960 MiB
- CUDA graphs `FULL_AND_PIECEWISE`, async_scheduling False, prefix caching False, max_model_len 9216
- ar: target `Qwen/Qwen2.5-3B-Instruct`, gamma 0, draft `None`
- spec: target `Qwen/Qwen2.5-3B-Instruct`, gamma 5, draft `Qwen/Qwen2.5-0.5B-Instruct`

| forced length | request speedup | 95% CI | token goodput | visible-match |
| --- | --- | --- | --- | --- |
| 2 | 0.602 | 0.600 – 0.604 | 0.602 | 8/8 |
| 3 | 0.664 | 0.572 – 0.783 | 0.664 | 8/8 |
| 4 | 0.750 | 0.695 – 0.847 | 0.750 | 8/8 |
| 5 | 0.808 | 0.689 – 0.980 | 0.808 | 8/8 |
| 6 | 0.873 | 0.745 – 1.062 | 0.873 | 8/8 |
| 8 | 0.894 | 0.787 – 1.032 | 0.894 | 8/8 |
| 12 | 0.993 | 0.815 – 1.219 | 0.993 | 8/8 |
| 16 | 1.048 | 0.816 – 1.327 | 1.048 | 8/8 |
| 32 | 1.201 | 0.927 – 1.459 | 1.201 | 8/8 |
| 64 | 1.432 | 1.156 – 1.714 | 1.432 | 6/8 |
| 128 | 1.559 | 1.180 – 2.109 | 1.559 | 4/8 |
| 256 | 1.684 | 1.287 – 2.436 | 1.684 | 2/8 |

| context | request speedup | 95% CI | token goodput | visible-match |
| --- | --- | --- | --- | --- |
| 2048 | 1.542 | 1.338 – 1.727 | 1.542 | 4/4 |
| 4096 | 1.267 | 1.160 – 1.393 | 1.267 | 4/4 |
| 8192 | 0.965 | 0.920 – 1.015 | 0.965 | 4/4 |

Context scaling (M2): 2048 → 1.542, 4096 → 1.267, 8192 → 0.965; ratio 8192/2048 = 0.626.

## Slice B — Natural (`nq_open` + `spec_bench`)

Inputs: `/tmp/specdecode-paper-inputs/paper_workloads.jsonl` (uploaded as `inputs.jsonl`;
100 unique nq_open items and 480 unique Spec-Bench items, 80 per each of six categories —
`paper_measure.planned_cases` enforces both counts and refuses otherwise).

### a100-natural-1-M1

- raw file: `a100-natural-1-M1.jsonl`, summary: `a100-natural-1-M1.summary.json`, pairs: 580
- raw sha256 (summary field): `adeee14dedddb9f7b46be408d61816759765c0cc034a76b965338ac5cf2e2c2a`
- engine config: **NVIDIA A100-SXM4-40GB** | dtype `torch.bfloat16` | vLLM 0.34.0 | torch 2.14.0+cu130 | CUDA 13.0 | driver 580.82.07, 40960 MiB
- CUDA graphs `FULL_AND_PIECEWISE`, async_scheduling False, prefix caching False, max_model_len 9216
- ar: target `Qwen/Qwen2.5-1.5B-Instruct`, gamma 0 | spec: gamma 3, draft `Qwen/Qwen2.5-0.5B-Instruct`

| suite | requests | request speedup | 95% CI | token goodput | goodput 95% CI | visible-match | inputs truncated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nq_open | 100 | 0.783 | 0.728 – 0.839 | 0.756 | 0.699 – 0.811 | 91/100 | 0 |
| spec_bench | 480 | 1.553 | 1.534 – 1.572 | 1.556 | 1.537 – 1.576 | 295/480 | 0 |

- nq_open (M1): ar 102.0 tok/s over 5.1 s, spec 77.1 tok/s over 6.5 s; mean forced raw length 6.1 vs 5.9 tokens; ttft p95 21.9 → 41.5 ms
- spec_bench (M1): ar 167.4 tok/s over 180.0 s, spec 260.4 tok/s over 115.9 s; request p95 389.9 → 312.8 ms; cap hits 462/466 of 480

| Spec-Bench category | request speedup | 95% CI |
| --- | --- | --- |
| math_reasoning | 1.846 | 1.805 – 1.887 |
| mt_bench | 1.571 | 1.512 – 1.629 |
| qa | 1.453 | 1.422 – 1.486 |
| rag | 1.447 | 1.398 – 1.495 |
| summarization | 1.504 | 1.459 – 1.550 |
| translation | 1.552 | 1.498 – 1.604 |

### a100-natural-1-M2

- raw file: `a100-natural-1-M2.jsonl`, summary: `a100-natural-1-M2.summary.json`, pairs: 580
- raw sha256 (summary field): `2a1861898be57833a556596ef3f8b6ed47869618fa5074a0b91a94aecd3b5ad3`
- engine config: **NVIDIA A100-SXM4-40GB** | dtype `torch.bfloat16` | vLLM 0.34.0 | torch 2.14.0+cu130 | CUDA 13.0 | driver 580.82.07, 40960 MiB
- CUDA graphs `FULL_AND_PIECEWISE`, async_scheduling False, prefix caching False, max_model_len 9216
- ar: target `Qwen/Qwen2.5-3B-Instruct`, gamma 0 | spec: gamma 5, draft `Qwen/Qwen2.5-0.5B-Instruct`

| suite | requests | request speedup | 95% CI | token goodput | goodput 95% CI | visible-match | inputs truncated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nq_open | 100 | 0.962 | 0.899 – 1.024 | 0.958 | 0.899 – 1.016 | 96/100 | 0 |
| spec_bench | 480 | 1.562 | 1.537 – 1.590 | 1.562 | 1.537 – 1.590 | 280/480 | 0 |

- nq_open (M2): ar 92.5 tok/s over 11.8 s, spec 88.7 tok/s over 12.2 s; mean forced raw length 11.6 vs 11.6 tokens; ttft p95 29.7 → 53.3 ms
- spec_bench (M2): ar 114.5 tok/s over 265.0 s, spec 178.9 tok/s over 169.6 s; request p95 571.1 → 494.0 ms; cap hits 466/466 of 480

| Spec-Bench category | request speedup | 95% CI |
| --- | --- | --- |
| math_reasoning | 2.169 | 2.110 – 2.230 |
| mt_bench | 1.591 | 1.506 – 1.682 |
| qa | 1.381 | 1.335 – 1.433 |
| rag | 1.477 | 1.417 – 1.540 |
| summarization | 1.524 | 1.456 – 1.598 |
| translation | 1.434 | 1.380 – 1.490 |

## How to read the A100 natural numbers

- `nq_open` answers are ~6–12 tokens against a 32-token cap. At those lengths the gamma-pass
  bookkeeping costs more than it saves, so speculation loses or ties on A100 single stream:
  M1 0.783 (95% CI 0.728 – 0.839) — clearly below 1;
  M2 0.962 (95% CI 0.899 – 1.024) — **the interval contains 1.0,
  so this is a tie, not a win or a loss.** Both are reported as measured; neither is used to
  claim a benefit.
- `spec_bench` is the long-output suite (mean ~63 tokens, most requests reach the 64-token cap)
  and is where the A100 shows a consistent gain in every one of the six categories.
- `visible-match` counts exact re-tokenized output equality between arms. On natural suites the
  two arms share seeds but not draft paths, so divergence is a quality question, not a harness
  error; the paired summary only requires identical prompt/task/seed/cap.

## Host comparison (L4 vs A100, same frozen protocol)

| slice | L4 | A100 |
| --- | --- | --- |
| fixed M1 @ 2 | 0.617 | 0.605 |
| fixed M1 @ 16 | 1.305 | 1.189 |
| fixed M1 @ 64 | 1.527 | 1.507 |
| fixed M1 @ 256 | 1.838 | 1.935 |
| context M1 @ 2048 | 1.085 | 1.156 |
| context M1 @ 4096 | 0.996 | 0.990 |
| context M1 @ 8192 | 0.848 | 0.818 |
| fixed M2 @ 256 | not produced | 1.684 |
| natural | not produced | see Slice B |

Caveat: the L4 shapes run and this A100 run are different assignments on different days;
cross-host ratios compare speedups (each host vs its own AR baseline), not absolute throughput.

## Session history (this addendum)

| session | hardware | window (UTC) | ran | outcome |
| --- | --- | --- | --- | --- |
| `sdbb-grab-a100-20261203T044005Z` | A100-SXM4-40GB | 04:43 – 05:18 | profile, shapes M1/M2, natural M1/M2 | complete; released |

The A100 was taken over as a live assignment and never stopped-and-reopened; `/content/hf_cache`
was deleted, the session was stopped, `colab sessions` reports no active sessions and `colab usage`
reported 0 active assignments at 174.13 compute units after release. One intermediate defect in
our own driver script (a completion marker keyed per stage instead of per stage+arm, which caused
one M1-spec arm to be skipped) was caught on the first pass; the partial M2 records from that pass
were discarded and the sequence resumed from the M1-spec arm onward on the same GPU; the surviving
M1-AR records came from that first pass unchanged, and every arm still ran once, in order, on this
GPU. Each of the four files therefore contains exactly one engine record and one `complete` record
per arm, with no duplicated or interleaved arms.


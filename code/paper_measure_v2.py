"""Route B unified measurement driver (#22) for paper/protocol_v2.md.

Supports all four Route B experimental pillars in one resumable, fail-closed,
telemetry-instrumented runner (without modifying v1 frozen measurement scripts):

  * ``smoke``       - Phase 0.5 L4 compatibility & Qwen3 non-thinking preflight
  * ``profile``     - Exp 1A: torch.profiler + CUDA-event 3-mode decoupling
                      (eager / compile_no_cg / cg_default) & GPU bubble breakdown
  * ``interleave``  - Exp 1B: Dual-resident per-request AB/BA interleaved AR/Spec
                      with 1 Hz nvidia-smi telemetry (eliminates sequential drift)
  * ``controls``    - Exp 1C: (i) L4 M2 calibration-vs-prospective config check;
                      (ii) L4 bf16 vs fp16 visible-hash & token-F1 parity check
  * ``matrix``      - Exp 2A/2B/2C: Scale ladder (1.7B/8B/14B), 3-paradigm 8B
                      (draft_model / eagle3 / ngram), and cross-family (Llama-3)
  * ``concurrency`` - Exp 3A/3B: Live vLLM static batch knee (B=1..32) and
                      Poisson mixed-arrival continuous batching (Always-AR,
                      Always-Spec, and native ``disable_by_batch_size`` gate)

Public JSONL artifacts record hashes, token counts, timings, commits, and
hardware telemetry only -- never raw benchmark prompt or answer text.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import string
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from gpu_telemetry import GpuTelemetrySampler, summarize_telemetry
from roofline_model import derive_seed
from stage2_matrix_experiment import FIXED_LENGTH_BASE_PROMPTS, LONG_CONTEXT_BASE_TEXT

SEED = 20260301
MAX_CONTEXT_V2 = 4096
FIXED_V2_LENGTHS: Tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)
CONTEXT_V2_LENGTHS: Tuple[int, ...] = (2048, 4096)

# Expand fixed-length suite from 4 to 8 distinct prompts (2 per task) for tighter CIs.
FIXED_V2_EXTRA_PROMPTS: Tuple[Dict[str, str], ...] = (
    {
        "prompt": "Question: Which planet is known as the Red Planet?\nAnswer:",
        "task": "qa",
    },
    {
        "prompt": "Translate the following English sentence into French:\nKnowledge grows when shared openly.",
        "task": "translation",
    },
    {
        "prompt": "Summarize the paragraph in one sentence:\n"
        "Modern GPUs achieve peak memory bandwidth only when kernel execution time dominates "
        "host launch latency. When models are small relative to memory bandwidth, CPU scheduling "
        "and per-layer kernel launches create idle bubbles that distort simple roofline ratios.",
        "task": "summarization",
    },
    {
        "prompt": "Question: A train travels 60 miles per hour for 2.5 hours and then 40 miles per hour for 1.5 hours. "
        "What is the total distance traveled?\nAnswer:",
        "task": "math_reasoning",
    },
)
FIXED_V2_PROMPTS: Tuple[Dict[str, str], ...] = tuple(FIXED_LENGTH_BASE_PROMPTS) + FIXED_V2_EXTRA_PROMPTS

# Nominal peak HBM/GDDR bandwidths (SI base-10 GB/s, matching NVIDIA datasheets)
# for achieved weight-only bandwidth utilization U_BW = (W_stream_GB / BW_peak_GBs) / t_step_s.
# NOTE: All measurements run natively on unmodified physical GPUs without any software
# HBM throttling, clock locking, weight hooks, or synthetic delays.
GPU_PEAK_BW_GBS: Dict[str, float] = {
    "T4": 320.0,     # NVIDIA T4 GDDR6 datasheet peak
    "L4": 300.0,     # NVIDIA L4 GDDR6 datasheet peak
    "A100": 1555.0,  # NVIDIA A100-SXM4-40GB HBM2 datasheet peak (verified via device name)
    "H100": 3350.0,  # NVIDIA H100-SXM5-80GB HBM3 datasheet peak
}

HBM_MEASUREMENT_POLICY = {
    "uses_software_hbm_throttling": False,
    "uses_clock_locking": False,
    "uses_weight_hooks": False,
    "bandwidth_source": "real_physical_gpus_with_1hz_nvidia_smi_telemetry",
    "u_bw_accounting_note": (
        "decode_stream_gb_bf16 excludes the unread full embed_tokens matrix on "
        "tie_word_embeddings=False models (B=1 decode performs a single-row embedding "
        "lookup ~8 KB while streaming all transformer blocks and lm_head in full). "
        "KV-cache bytes at ctx=256, L=256 add <2% and make weight-only U_BW a tight lower bound."
    ),
}


@dataclass(frozen=True)
class V2ModelSpec:
    key: str
    target: str
    draft: Optional[str]
    method: str  # draft_model | eagle3 | ngram
    gamma: int
    target_gb_bf16: float          # total unique checkpoint weights in SI GB (2 B/param)
    draft_gb_bf16: float           # draft unique weights in SI GB
    draft_layers: int
    family: str
    max_model_len: int = MAX_CONTEXT_V2
    tie_word_embeddings: bool = True
    decode_stream_gb_bf16: Optional[float] = None  # exact per-decode-step streamed weight GB (excl. unread embed_tokens when untied)

    @property
    def stream_gb(self) -> float:
        return self.decode_stream_gb_bf16 if self.decode_stream_gb_bf16 is not None else self.target_gb_bf16


V2_MODELS: Dict[str, V2ModelSpec] = {
    "M1": V2ModelSpec(
        "M1", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
        "draft_model", 3, 3.087, 0.988, 24, "qwen2.5",
        tie_word_embeddings=True, decode_stream_gb_bf16=3.087,
    ),
    "M2": V2ModelSpec(
        "M2", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
        "draft_model", 5, 6.172, 0.988, 24, "qwen2.5",
        tie_word_embeddings=True, decode_stream_gb_bf16=6.172,
    ),
    "Q3_17B": V2ModelSpec(
        "Q3_17B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B",
        "draft_model", 3, 3.441, 1.192, 28, "qwen3",
        tie_word_embeddings=True, decode_stream_gb_bf16=3.441,
    ),
    "Q3_8B": V2ModelSpec(
        "Q3_8B", "Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B",
        "draft_model", 5, 16.381, 1.192, 28, "qwen3",
        tie_word_embeddings=False, decode_stream_gb_bf16=15.137,  # excl. 1.245 GB unread embed_tokens
    ),
    "Q3_8B_EAGLE3": V2ModelSpec(
        "Q3_8B_EAGLE3", "Qwen/Qwen3-8B", "AngelSlim/Qwen3-8B_eagle3",
        "eagle3", 5, 16.381, 0.20, 1, "qwen3",
        tie_word_embeddings=False, decode_stream_gb_bf16=15.137,
    ),
    "Q3_8B_NGRAM": V2ModelSpec(
        "Q3_8B_NGRAM", "Qwen/Qwen3-8B", None,
        "ngram", 5, 16.381, 0.0, 0, "qwen3",
        tie_word_embeddings=False, decode_stream_gb_bf16=15.137,
    ),
    "Q3_14B": V2ModelSpec(
        "Q3_14B", "Qwen/Qwen3-14B", "Qwen/Qwen3-0.6B",
        "draft_model", 5, 29.537, 1.192, 28, "qwen3", max_model_len=2048,
        tie_word_embeddings=False, decode_stream_gb_bf16=27.981,  # excl. 1.556 GB unread embed_tokens
    ),
    "LL3_8B": V2ModelSpec(
        "LL3_8B", "unsloth/Meta-Llama-3.1-8B-Instruct", "unsloth/Llama-3.2-1B-Instruct",
        "draft_model", 5, 16.061, 2.472, 16, "llama3",
        tie_word_embeddings=False, decode_stream_gb_bf16=15.010,  # excl. 1.051 GB unread embed_tokens
    ),
    "Q3_06B": V2ModelSpec(
        "Q3_06B", "Qwen/Qwen3-0.6B", None,
        "draft_model", 0, 1.192, 0.0, 28, "qwen3",
        tie_word_embeddings=True, decode_stream_gb_bf16=1.192,
    ),
    "LL3_1B": V2ModelSpec(
        "LL3_1B", "unsloth/Llama-3.2-1B-Instruct", None,
        "draft_model", 0, 2.472, 0.0, 16, "llama3",
        tie_word_embeddings=True, decode_stream_gb_bf16=2.472,
    ),
    "OLMO_7B": V2ModelSpec(
        "OLMO_7B", "allenai/OLMo-2-1124-7B-Instruct", "allenai/OLMo-2-0425-1B-Instruct",
        "draft_model", 5, 14.60, 2.96, 16, "olmo2",
        tie_word_embeddings=False, decode_stream_gb_bf16=13.78,
    ),
}


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def digest_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def normalize_answer(text: str) -> str:
    """Byte-identical to code/paper_measure.normalize_answer for offline EM."""
    plain = (text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split())


def token_f1(text_a: str, text_b: str) -> float:
    """Normalized unigram token F1 similarity (computed in-memory; text never stored)."""
    a = normalize_answer(text_a).split()
    b = normalize_answer(text_b).split()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    common = sum((Counter(a) & Counter(b)).values())
    if common == 0:
        return 0.0
    prec = common / len(a)
    rec = common / len(b)
    return round(2.0 * prec * rec / (prec + rec), 6)


def exact_prompt_ids(tok: Any, text: str, count: int) -> List[int]:
    suffix = tok.encode(text, add_special_tokens=False)
    pad = tok.encode(LONG_CONTEXT_BASE_TEXT, add_special_tokens=False)
    if not pad or len(suffix) > count:
        raise ValueError(f"cannot pad prompt of len {len(suffix)} to {count}")
    n = count - len(suffix)
    return (pad * ((n + len(pad) - 1) // len(pad)))[:n] + suffix


def heldout_spec_bench_ids(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[int]]:
    """Deterministic 40-per-category heldout IDs matching code/paper_routing.py."""
    by_task: Dict[str, List[int]] = defaultdict(list)
    for row in rows:
        if row.get("suite") == "spec_bench":
            by_task[row["task"]].append(int(str(row["sample_id"]).rsplit("-", 1)[1]))
    if sorted(len(v) for v in by_task.values()) != [80] * 6:
        raise ValueError(f"expected 6 x 80 spec_bench items, got { {k: len(v) for k, v in by_task.items()} }")
    heldout: Dict[str, List[int]] = {}
    for task, ids in sorted(by_task.items()):
        ordered = sorted(ids)
        if len(set(ordered)) != 80:
            raise ValueError(f"duplicate spec_bench ID in {task}")
        random.Random(derive_seed("calibration", "spec_bench:" + task)).shuffle(ordered)
        heldout[task] = sorted(ordered[40:])
    return heldout


def planned_cases_v2(
    tok: Any,
    suites: Sequence[str],
    input_rows: Sequence[Dict[str, Any]] = (),
    *,
    max_model_len: int = MAX_CONTEXT_V2,
    fixed_lengths: Sequence[int] = FIXED_V2_LENGTHS,
) -> List[Dict[str, Any]]:
    """Build deterministic v2 case list for any subset of Route B suites."""
    cases: List[Dict[str, Any]] = []
    heldout_map: Optional[Dict[str, List[int]]] = None
    if any(s in ("spec_bench_240", "spec_bench_uncapped", "temp_v2") for s in suites):
        heldout_map = heldout_spec_bench_ids(input_rows)

    for suite in suites:
        if suite == "fixed_v2":
            for rep in range(2):
                group = []
                for length in fixed_lengths:
                    for i, row in enumerate(FIXED_V2_PROMPTS):
                        ids = exact_prompt_ids(tok, row["prompt"], 256)
                        group.append(dict(
                            suite="fixed_v2", item=f"f{i}", task=row["task"], rep=rep,
                            ids=ids, source_len=len(ids), cap=int(length), fixed=True,
                            temperature=0.0, seed=SEED + i, stops=[],
                        ))
                random.Random(SEED + 100 + rep).shuffle(group)
                cases.extend(group)
        elif suite == "context":
            for ctx in CONTEXT_V2_LENGTHS:
                if ctx + 32 >= max_model_len:
                    continue
                for i, row in enumerate(FIXED_LENGTH_BASE_PROMPTS):
                    ids = exact_prompt_ids(tok, row["prompt"], ctx)
                    cases.append(dict(
                        suite="context", item=f"c{i}", task=row["task"], rep=0,
                        ids=ids, source_len=len(ids), cap=32, fixed=True,
                        temperature=0.0, seed=SEED + i, stops=[],
                    ))
        elif suite == "nq_open":
            rows = [r for r in input_rows if r.get("suite") == "nq_open"]
            if len(rows) != 100:
                raise ValueError(f"expected 100 nq_open items, got {len(rows)}")
            for i, row in enumerate(rows):
                ids = tok.encode(row["prompt"], add_special_tokens=False)
                cap = int(row["max_tokens"])
                cases.append(dict(
                    suite="nq_open", item=str(row["sample_id"]), task=row["task"], rep=0,
                    ids=ids[-(max_model_len - cap):], source_len=len(ids), cap=cap,
                    fixed=False, temperature=0.0, seed=SEED + i, stops=row["stop"],
                ))
        elif suite in ("spec_bench_240", "spec_bench_uncapped", "temp_v2"):
            assert heldout_map is not None
            cap_val = 256 if suite == "spec_bench_uncapped" else 64
            temp_val = 0.6 if suite == "temp_v2" else 0.0
            limit_per_task = 10 if suite == "spec_bench_uncapped" else (8 if suite == "temp_v2" else 40)
            allowed_by_task = {t: set(ids[:limit_per_task]) for t, ids in heldout_map.items()}
            rows = [r for r in input_rows if r.get("suite") == "spec_bench"]
            for i, row in enumerate(rows):
                num_id = int(str(row["sample_id"]).rsplit("-", 1)[1])
                if num_id not in allowed_by_task.get(row["task"], ()):
                    continue
                ids = tok.encode(row["prompt"], add_special_tokens=False)
                cases.append(dict(
                    suite=suite, item=str(row["sample_id"]), task=row["task"], rep=0,
                    ids=ids[-(max_model_len - cap_val):], source_len=len(ids), cap=cap_val,
                    fixed=False, temperature=temp_val, seed=SEED + i, stops=row["stop"],
                ))
        else:
            raise ValueError(f"unknown v2 suite: {suite}")
    return cases


def merge_intervals_us(intervals: Sequence[Tuple[float, float]]) -> float:
    """Merge overlapping [start, end] intervals and return total active span."""
    valid = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not valid:
        return 0.0
    total = 0.0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def classify_cuda_kernel(name: str) -> str:
    low = (name or "").lower()
    if any(k in low for k in ("gemm", "cublas", "cutlass", "nvjet", "sgemm", "hgemm", "bgemm", "matmul")):
        return "gemm"
    if any(k in low for k in ("flash", "fmha", "paged_attention", "attention", "sdpa", "reshape_and_cache")):
        return "attention"
    if any(k in low for k in ("rms_norm", "layernorm", "rotary", "rope", "silu", "swiglu", "act_and_mul")):
        return "norm_rope_act"
    if any(k in low for k in ("sample", "topk", "argmax", "rejection", "softmax", "multinomial")):
        return "sampling_reject"
    if any(k in low for k in ("memcpy", "memset", "cat", "copy", "index", "gather", "scatter", "slice")):
        return "memory_misc"
    return "other"


def achieved_bw_utilization(target_gb: float, peak_bw_gbs: float, step_ms: float) -> Optional[float]:
    """Compute U_BW = (W_T / BW_peak) / t_step."""
    if target_gb <= 0 or peak_bw_gbs <= 0 or step_ms <= 0:
        return None
    ideal_ms = 1000.0 * target_gb / peak_bw_gbs
    return round(ideal_ms / step_ms, 4)


def build_poisson_arrival_trace(
    nq_cases: Sequence[Dict[str, Any]],
    sb_cases: Sequence[Dict[str, Any]],
    *,
    rate_rps: float,
    total_requests: int = 40,
    seed: int = SEED,
) -> List[Tuple[float, Dict[str, Any]]]:
    """Deterministic 50/50 mixed NQ-Open + Spec-Bench Poisson arrival schedule."""
    rng = random.Random(seed + int(round(rate_rps * 100)))
    pool: List[Dict[str, Any]] = []
    half = total_requests // 2
    for i in range(half):
        pool.append(dict(nq_cases[i % len(nq_cases)]))
        pool.append(dict(sb_cases[i % len(sb_cases)]))
    rng.shuffle(pool)
    t = 0.0
    trace: List[Tuple[float, Dict[str, Any]]] = []
    for idx, case in enumerate(pool):
        if idx > 0 and rate_rps > 0:
            t += rng.expovariate(rate_rps)
        trace.append((round(t, 6), case))
    return trace


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(s[idx], 4)


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":"), allow_nan=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def make_vllm_v2(
    spec: V2ModelSpec,
    *,
    arm: str,
    dtype_name: str,
    exec_mode: str = "cg_default",  # eager | compile_no_cg | cg_default
    max_model_len: Optional[int] = None,
    max_num_seqs: int = 8,
    gpu_memory_utilization: float = 0.88,
    disable_by_batch_size: Optional[int] = None,
    gamma_override: Optional[int] = None,
) -> Any:
    """Create a vLLM 0.34.0 engine with clean 3-mode compile/CG decoupling and paradigm support."""
    from vllm import LLM

    kwargs: Dict[str, Any] = dict(
        model=spec.target,
        dtype=dtype_name,
        max_model_len=int(max_model_len or spec.max_model_len),
        max_num_seqs=int(max_num_seqs),
        gpu_memory_utilization=float(gpu_memory_utilization),
        enable_prefix_caching=False,
        disable_log_stats=False,
        seed=0,
    )

    if exec_mode == "eager":
        kwargs["enforce_eager"] = True
    elif exec_mode == "compile_no_cg":
        kwargs["enforce_eager"] = False
        kwargs["compilation_config"] = {"cudagraph_mode": "NONE"}
    elif exec_mode == "cg_default":
        kwargs["enforce_eager"] = False
    else:
        raise ValueError(f"unknown exec_mode: {exec_mode}")

    try:
        from vllm.engine.arg_utils import EngineArgs
        if "async_scheduling" in inspect.signature(EngineArgs.__init__).parameters:
            kwargs["async_scheduling"] = False
    except Exception:
        pass

    gamma = 0 if arm == "ar" else int(gamma_override if gamma_override is not None else spec.gamma)
    if gamma > 0:
        if spec.method == "draft_model":
            scfg: Dict[str, Any] = dict(
                method="draft_model",
                model=spec.draft,
                num_speculative_tokens=gamma,
            )
        elif spec.method == "eagle3":
            scfg = dict(
                method="eagle3",
                model=spec.draft,
                num_speculative_tokens=gamma,
            )
        elif spec.method == "ngram":
            scfg = dict(
                method="ngram",
                num_speculative_tokens=gamma,
                prompt_lookup_max=4,
                prompt_lookup_min=2,
            )
        else:
            raise ValueError(f"unsupported spec method: {spec.method}")
        if disable_by_batch_size is not None:
            scfg["disable_by_batch_size"] = int(disable_by_batch_size)
        kwargs["speculative_config"] = scfg

    return LLM(**kwargs)


def shutdown_vllm(llm: Any) -> None:
    try:
        core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
        if core is not None:
            core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def runtime_metadata_v2(llm: Any, spec: V2ModelSpec, arm: str, exec_mode: str) -> Dict[str, Any]:
    import torch
    cfg = llm.llm_engine.vllm_config
    model = cfg.model_config
    spec_cfg = getattr(cfg, "speculative_config", None)
    draft = getattr(spec_cfg, "draft_model_config", None)
    graph = cfg.compilation_config
    return dict(
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        vllm=importlib.metadata.version("vllm"),
        cuda=torch.version.cuda,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip(),
        dtype=str(model.dtype),
        model_key=spec.key,
        arm=arm,
        method=spec.method if arm == "spec" else "ar",
        gamma=0 if arm == "ar" else spec.gamma,
        exec_mode=exec_mode,
        target=model.model,
        draft=getattr(draft, "model", None) or (spec.draft if arm == "spec" else None),
        cuda_graph=str(getattr(graph, "cudagraph_mode", None)),
        compile_mode=str(getattr(graph, "mode", getattr(graph, "level", None))),
        enforce_eager=bool(model.enforce_eager),
        async_scheduling=bool(cfg.scheduler_config.async_scheduling),
        max_model_len=int(model.max_model_len),
        max_num_seqs=int(cfg.scheduler_config.max_num_seqs),
        prefix_caching=bool(cfg.cache_config.enable_prefix_caching),
        disable_by_batch_size=getattr(spec_cfg, "disable_by_batch_size", None),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def measure_one_request(
    engine: Any,
    tok: Any,
    case: Dict[str, Any],
    rid: str,
    *,
    return_text: bool = False,
) -> Dict[str, Any]:
    from vllm import SamplingParams

    sp = SamplingParams(
        temperature=case["temperature"],
        seed=case["seed"],
        max_tokens=case["cap"],
        stop=case["stops"] or None,
        ignore_eos=case["fixed"],
    )
    ids = case["ids"]
    arrivals: List[float] = []
    commits: List[int] = []
    done = None
    n = 0
    t_mono_start = time.perf_counter()
    engine.add_request(rid, {"prompt_token_ids": ids}, sp)
    while engine.has_unfinished_requests():
        for out in engine.step() or ():
            now = time.perf_counter() - t_mono_start
            if out.request_id != rid:
                raise RuntimeError(f"unexpected request: {out.request_id}")
            seq = out.outputs[0]
            delta = len(seq.token_ids) - n
            if delta < 0:
                raise RuntimeError("expected cumulative vLLM output")
            if delta:
                arrivals.append(now)
                commits.append(delta)
                n += delta
            if out.finished:
                done = seq
                elapsed = now
    t_mono_end = time.perf_counter()
    if done is None or (case["fixed"] and n != case["cap"]):
        raise RuntimeError(f"missing final response or wrong forced length: {rid} n={n}")
    text = done.text or ""
    visible = len(tok.encode(text, add_special_tokens=False)) if text else 0
    has_think = ("<think>" in text) or ("</think>" in text)
    step_ms = None
    if len(commits) > 1 and arrivals:
        decode_ms = (elapsed - arrivals[0]) * 1000.0
        step_ms = round(decode_ms / (len(commits) - 1), 4)
    res = dict(
        seconds=elapsed,
        ttft_ms=1e3 * arrivals[0] if arrivals else None,
        step_or_round_ms=step_ms,
        commits=commits,
        rounds=len(commits),
        raw_tokens=n,
        visible_tokens=visible,
        delivered_tokens=n if case["fixed"] else visible,
        visible_sha256=sha256_text(text),
        raw_sha256=digest_ids(done.token_ids),
        normalized_visible_sha256=sha256_text(normalize_answer(text)),
        has_think_tag=has_think,
        finish_reason=done.finish_reason,
        stop_reason=done.stop_reason,
        mono_start=t_mono_start,
        mono_end=t_mono_end,
    )
    if return_text:
        res["_text"] = text
    return res


def warmup_engine(engine: Any, tok: Any, tag: str = "warm") -> None:
    warm = dict(
        ids=exact_prompt_ids(tok, "Warm up. Count to ten:", 256),
        cap=16, fixed=True, temperature=0.0, seed=0, stops=[],
    )
    for k in range(3):
        measure_one_request(engine, tok, warm, f"{tag}-{k}")


def _gpu_family_key(gpu_name: str) -> str:
    for k in ("H100", "A100", "L4", "T4"):
        if k in gpu_name:
            return k
    return "L4"


# ---------------------------------------------------------------------------
# Mode 1: Phase 0.5 Smoke test
# ---------------------------------------------------------------------------

def run_smoke_worker(args: argparse.Namespace) -> int:
    import torch
    spec = V2_MODELS[args.model]
    out_path = Path(args.output)
    gpu_name = torch.cuda.get_device_name(0)
    dtype = "float16" if "T4" in gpu_name else "bfloat16"
    t0 = time.perf_counter()
    rec: Dict[str, Any] = {
        "record": "smoke",
        "model": spec.key,
        "arm": args.arm,
        "exec_mode": args.exec_mode,
        "gpu": gpu_name,
        "dtype": dtype,
        "ok": False,
    }
    llm = None
    try:
        llm = make_vllm_v2(
            spec, arm=args.arm, dtype_name=dtype, exec_mode=args.exec_mode,
            max_model_len=2048, max_num_seqs=8,
            disable_by_batch_size=args.disable_by_batch_size,
        )
        tok = llm.get_tokenizer()
        engine = llm.llm_engine
        rec["meta"] = runtime_metadata_v2(llm, spec, args.arm, args.exec_mode)
        warmup_engine(engine, tok, f"smoke-{spec.key}-{args.arm}")
        samples = []
        for i in range(3):
            p = FIXED_V2_PROMPTS[i]
            case = dict(
                ids=exact_prompt_ids(tok, p["prompt"], 256),
                cap=32, fixed=True, temperature=0.0, seed=SEED + i, stops=[],
            )
            r = measure_one_request(engine, tok, case, f"smoke-{i}")
            samples.append({
                "task": p["task"],
                "seconds": round(r["seconds"], 4),
                "ttft_ms": round(r["ttft_ms"], 2) if r["ttft_ms"] else None,
                "step_or_round_ms": r["step_or_round_ms"],
                "rounds": r["rounds"],
                "mean_commit": round(r["raw_tokens"] / max(1, r["rounds"]), 3),
                "has_think_tag": r["has_think_tag"],
            })
        rec["samples"] = samples
        rec["any_think_tag"] = any(s["has_think_tag"] for s in samples)
        rec["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        rec["ok"] = True
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if llm is not None:
            shutdown_vllm(llm)
        rec["wall_s"] = round(time.perf_counter() - t0, 2)
        append_jsonl(out_path, rec)
        print(json.dumps(rec, separators=(",", ":")), flush=True)
    return 0 if rec["ok"] else 1


def run_smoke_suite(args: argparse.Namespace) -> int:
    models = args.models or ["Q3_8B", "Q3_8B_EAGLE3", "Q3_8B_NGRAM", "LL3_8B"]
    jobs = []
    # Also test compile_no_cg and disable_by_batch_size on Q3_8B!
    seen_ar = set()
    for m in models:
        spec = V2_MODELS[m]
        if spec.target not in seen_ar:
            jobs.append((m, "ar", "cg_default", None))
            seen_ar.add(spec.target)
        jobs.append((m, "spec", "cg_default", None))
    # Verify compile_no_cg & disable_by_batch_size support once on M1 (fast)
    jobs.append(("M1", "ar", "compile_no_cg", None))
    jobs.append(("M1", "spec", "cg_default", 8))

    failures = 0
    for m, arm, emode, dbs in jobs:
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--mode", "smoke_worker",
            "--model", m, "--arm", arm, "--exec-mode", emode,
            "--output", str(args.output),
        ]
        if dbs is not None:
            cmd.extend(["--disable-by-batch-size", str(dbs)])
        print(f"[smoke] running {m} arm={arm} mode={emode} dbs={dbs}", flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            failures += 1
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Mode 2: Exp 1A -- torch.profiler + CUDA-event 3-mode decoupling
# ---------------------------------------------------------------------------

def run_profile_worker(args: argparse.Namespace) -> int:
    # Force vLLM v1 EngineCore in-process so torch.profiler captures all CUDA
    # kernels and host launch calls directly instead of missing a child process.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from torch.profiler import ProfilerActivity, profile
    from vllm import SamplingParams

    spec = V2_MODELS[args.model]
    gpu_name = torch.cuda.get_device_name(0)
    gpu_key = _gpu_family_key(gpu_name)
    dtype = "float16" if gpu_key == "T4" else "bfloat16"
    out_path = Path(args.output)
    tel_path = Path(args.telemetry) if args.telemetry else None

    rec: Dict[str, Any] = {
        "record": "profile",
        "session": args.session,
        "model": spec.key,
        "arm": args.arm,
        "exec_mode": args.exec_mode,
        "gpu": gpu_name,
        "dtype": dtype,
        "ok": False,
    }
    llm = None
    sampler = GpuTelemetrySampler(tel_path, interval_s=1.0).start() if tel_path else None
    try:
        if sampler:
            sampler.set_phase(f"profile-{spec.key}-{args.arm}-{args.exec_mode}")
        llm = make_vllm_v2(
            spec, arm=args.arm, dtype_name=dtype, exec_mode=args.exec_mode,
            max_model_len=2048, max_num_seqs=16,
        )
        tok = llm.get_tokenizer()
        engine = llm.llm_engine
        rec["meta"] = runtime_metadata_v2(llm, spec, args.arm, args.exec_mode)
        warmup_engine(engine, tok, f"prof-{spec.key}-{args.arm}")

        # 1) Clean unprofiled wall-clock baseline on 4 prompts x L=64
        unprof_steps: List[float] = []
        unprof_ttft: List[float] = []
        unprof_cpr: List[float] = []
        for i in range(4):
            case = dict(
                ids=exact_prompt_ids(tok, FIXED_V2_PROMPTS[i]["prompt"], 256),
                cap=64, fixed=True, temperature=0.0, seed=SEED + i, stops=[],
            )
            r = measure_one_request(engine, tok, case, f"base-{i}")
            if r["step_or_round_ms"] is not None:
                unprof_steps.append(r["step_or_round_ms"])
            if r["ttft_ms"] is not None:
                unprof_ttft.append(r["ttft_ms"])
            if r["rounds"] > 1:
                unprof_cpr.append((r["raw_tokens"] - r["commits"][0]) / (r["rounds"] - 1))

        # 2) Direct per-step CUDA-event + CPU host wall breakdown (decode steps only)
        case = dict(
            ids=exact_prompt_ids(tok, FIXED_V2_PROMPTS[0]["prompt"], 256),
            cap=64, fixed=True, temperature=0.0, seed=SEED, stops=[],
        )
        sp = SamplingParams(temperature=0.0, seed=SEED, max_tokens=64, ignore_eos=True)
        torch.cuda.synchronize()
        engine.add_request("prof-decode", {"prompt_token_ids": case["ids"]}, sp)
        # Step 0 = prefill
        t_p0 = time.perf_counter()
        engine.step()
        torch.cuda.synchronize()
        prefill_wall_ms = (time.perf_counter() - t_p0) * 1000.0

        # Profile decode steps only
        decode_step_walls_ms: List[float] = []
        decode_cuda_event_ms: List[float] = []
        cuda_intervals: List[Tuple[float, float]] = []
        kernel_cat_us: Dict[str, float] = defaultdict(float)
        kernel_count = 0
        cpu_launch_calls = 0

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
        ) as prof:
            t_prof_start = time.perf_counter()
            while engine.has_unfinished_requests():
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ts0 = time.perf_counter()
                ev_s.record()
                engine.step()
                ev_e.record()
                torch.cuda.synchronize()
                decode_step_walls_ms.append((time.perf_counter() - ts0) * 1000.0)
                decode_cuda_event_ms.append(float(ev_s.elapsed_time(ev_e)))
            t_prof_wall_us = (time.perf_counter() - t_prof_start) * 1e6

        for evt in prof.events():
            dev_type = str(getattr(evt, "device_type", ""))
            name = getattr(evt, "name", "")
            tr = getattr(evt, "time_range", None)
            if "CUDA" in dev_type.upper() and tr is not None:
                dur = float(tr.end - tr.start)
                if dur > 0:
                    cuda_intervals.append((float(tr.start), float(tr.end)))
                    kernel_cat_us[classify_cuda_kernel(name)] += dur
                    kernel_count += 1
            elif "CPU" in dev_type.upper():
                if any(k in name.lower() for k in ("cudalaunch", "cudagraphlaunch")):
                    cpu_launch_calls += 1

        # Also extract key_averages() self_device_time_total as a Kineto cross-check
        ka_cuda_us = 0.0
        ka_cat_us: Dict[str, float] = defaultdict(float)
        for row in prof.key_averages():
            d_us = float(getattr(row, "self_device_time_total", getattr(row, "self_cuda_time_total", 0.0)) or 0.0)
            if d_us > 0:
                ka_cuda_us += d_us
                ka_cat_us[classify_cuda_kernel(getattr(row, "key", ""))] += d_us

        active_cuda_us = merge_intervals_us(cuda_intervals) if cuda_intervals else ka_cuda_us
        n_decode = max(1, len(decode_step_walls_ms))
        gpu_busy_frac = min(1.0, active_cuda_us / max(1.0, t_prof_wall_us))
        mean_unprof_step = sum(unprof_steps) / len(unprof_steps) if unprof_steps else None

        rec["unprofiled"] = {
            "mean_step_or_round_ms": round(mean_unprof_step, 4) if mean_unprof_step else None,
            "mean_ttft_ms": round(sum(unprof_ttft) / len(unprof_ttft), 3) if unprof_ttft else None,
            "mean_decode_commits_per_round": round(sum(unprof_cpr) / len(unprof_cpr), 4) if unprof_cpr else None,
            "u_bw_ar": achieved_bw_utilization(spec.stream_gb, GPU_PEAK_BW_GBS.get(gpu_key, 300.0), mean_unprof_step)
            if (args.arm == "ar" and mean_unprof_step) else None,
        }
        rec["profiled_decode"] = {
            "prefill_wall_ms": round(prefill_wall_ms, 3),
            "decode_steps": n_decode,
            "total_prof_wall_ms": round(t_prof_wall_us / 1000.0, 3),
            "active_cuda_ms": round(active_cuda_us / 1000.0, 3),
            "ka_self_cuda_ms": round(ka_cuda_us / 1000.0, 3),
            "idle_bubble_ms": round(max(0.0, t_prof_wall_us - active_cuda_us) / 1000.0, 3),
            "gpu_busy_fraction": round(gpu_busy_frac, 4),
            "gpu_idle_bubble_fraction": round(1.0 - gpu_busy_frac, 4),
            "mean_prof_step_ms": round(sum(decode_step_walls_ms) / n_decode, 4),
            "mean_cuda_event_step_ms": round(sum(decode_cuda_event_ms) / n_decode, 4),
            "active_cuda_per_step_ms": round((active_cuda_us / 1000.0) / n_decode, 4),
            "idle_bubble_per_step_ms": round((max(0.0, t_prof_wall_us - active_cuda_us) / 1000.0) / n_decode, 4),
            "cuda_kernels_per_step": round(kernel_count / n_decode, 2),
            "cpu_launch_calls_per_step": round(cpu_launch_calls / n_decode, 2),
            "kernel_category_ms_per_step": {
                k: round((v / 1000.0) / n_decode, 4) for k, v in sorted((kernel_cat_us or ka_cat_us).items())
            },
        }
        rec["ok"] = True
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if sampler:
            rec["telemetry"] = sampler.stop()
        if llm is not None:
            shutdown_vllm(llm)
        append_jsonl(out_path, rec)
        print(json.dumps(rec, separators=(",", ":")), flush=True)
    return 0 if rec["ok"] else 1


def run_profile_suite(args: argparse.Namespace) -> int:
    models = args.models or ["M1", "Q3_8B", "Q3_8B_EAGLE3"]
    modes = args.exec_modes or ["eager", "compile_no_cg", "cg_default"]
    failures = 0
    seen_ar = set()
    for m in models:
        spec = V2_MODELS[m]
        for emode in modes:
            for arm in ("ar", "spec"):
                if arm == "ar":
                    key = (spec.target, emode)
                    if key in seen_ar:
                        continue
                    seen_ar.add(key)
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--mode", "profile_worker",
                    "--session", args.session,
                    "--model", m, "--arm", arm, "--exec-mode", emode,
                    "--output", str(args.output),
                ]
                if args.telemetry:
                    cmd.extend(["--telemetry", str(args.telemetry)])
                print(f"[profile] {m} arm={arm} exec_mode={emode}", flush=True)
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    failures += 1
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Mode 3: Exp 1B -- Dual-resident per-request AB/BA interleaving
# ---------------------------------------------------------------------------

def run_interleave(args: argparse.Namespace) -> int:
    import torch

    spec = V2_MODELS[args.model]
    gpu_name = torch.cuda.get_device_name(0)
    gpu_key = _gpu_family_key(gpu_name)
    dtype = "float16" if gpu_key == "T4" else "bfloat16"
    out_path = Path(args.output)
    tel_path = Path(args.telemetry) if args.telemetry else None
    raw = [json.loads(s) for s in Path(args.inputs).read_text(encoding="utf-8").splitlines() if s.strip()] if args.inputs else []
    suites = args.suites or ["nq_open", "spec_bench_240"]

    sampler = GpuTelemetrySampler(tel_path, interval_s=1.0).start() if tel_path else None
    llm_ar = None
    llm_sp = None
    try:
        # Each resident engine gets 0.42 GPU mem so both coexist cleanly in VRAM.
        mem_frac = float(args.mem_util or 0.42)
        if sampler:
            sampler.set_phase("load-dual")
        llm_ar = make_vllm_v2(spec, arm="ar", dtype_name=dtype, exec_mode="cg_default",
                              max_model_len=2048, max_num_seqs=8, gpu_memory_utilization=mem_frac)
        llm_sp = make_vllm_v2(spec, arm="spec", dtype_name=dtype, exec_mode="cg_default",
                              max_model_len=2048, max_num_seqs=8, gpu_memory_utilization=mem_frac)
        tok = llm_ar.get_tokenizer()
        cases = planned_cases_v2(tok, suites, raw, max_model_len=2048)

        append_jsonl(out_path, {
            "record": "engine_dual",
            "session": args.session,
            "model": spec.key,
            "suites": suites,
            "planned_pairs": len(cases),
            "ar_meta": runtime_metadata_v2(llm_ar, spec, "ar", "cg_default"),
            "spec_meta": runtime_metadata_v2(llm_sp, spec, "spec", "cg_default"),
        })

        warmup_engine(llm_ar.llm_engine, tok, "warm-ar")
        warmup_engine(llm_sp.llm_engine, tok, "warm-sp")

        rng = random.Random(SEED + sum(ord(c) for c in args.session))
        if sampler:
            sampler.set_phase("interleave")

        for i, case in enumerate(cases):
            order = ("ar", "spec") if rng.random() < 0.5 else ("spec", "ar")
            for pos, arm in enumerate(order):
                eng = llm_ar.llm_engine if arm == "ar" else llm_sp.llm_engine
                rid = f"{args.session}-{spec.key}-{arm}-{i}"
                res = measure_one_request(eng, tok, case, rid)
                tw = sampler.window_summary(res["mono_start"], res["mono_end"]) if sampler else None
                params = {k: v for k, v in case.items() if k not in ("ids", "stops")}
                out_row = {
                    "record": "request",
                    "session": args.session,
                    "model": spec.key,
                    "arm": arm,
                    "gamma": 0 if arm == "ar" else spec.gamma,
                    "pair_order": f"{order[0]}_then_{order[1]}",
                    "order_pos": pos,
                    **params,
                    "prompt_tokens": len(case["ids"]),
                    "prompt_sha256": digest_ids(case["ids"]),
                    **{k: v for k, v in res.items() if k not in ("mono_start", "mono_end")},
                    "sm_clock_median_mhz": tw["sm_clock_mhz"]["median"] if (tw and tw.get("sm_clock_mhz")) else None,
                    "temp_c_max": tw["temp_c"]["max"] if (tw and tw.get("temp_c")) else None,
                    "throttled": bool(tw["throttled_samples"] > 0) if tw else False,
                }
                append_jsonl(out_path, out_row)
            if i % 10 == 0:
                print(f"[interleave] {args.session} {spec.key}: {i+1}/{len(cases)} pairs", flush=True)

        tel_sum = sampler.stop() if sampler else None
        sampler = None
        append_jsonl(out_path, {
            "record": "complete",
            "session": args.session,
            "model": spec.key,
            "suites": suites,
            "pairs": len(cases),
            "telemetry": tel_sum,
        })
        return 0
    finally:
        if sampler:
            sampler.stop()
        if llm_sp is not None:
            shutdown_vllm(llm_sp)
        if llm_ar is not None:
            shutdown_vllm(llm_ar)


# ---------------------------------------------------------------------------
# Mode 4: Exp 1C -- Surgical Controls (config match + bf16/fp16 parity)
# ---------------------------------------------------------------------------

def run_controls_worker(args: argparse.Namespace) -> int:
    import torch

    out_path = Path(args.output)
    spec = V2_MODELS[args.model]
    raw = [json.loads(s) for s in Path(args.inputs).read_text(encoding="utf-8").splitlines() if s.strip()] if args.inputs else []
    llm = None
    try:
        llm = make_vllm_v2(
            spec, arm=args.arm, dtype_name=args.dtype, exec_mode="cg_default",
            max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
        )
        tok = llm.get_tokenizer()
        engine = llm.llm_engine
        warmup_engine(engine, tok, f"ctrl-{args.tag}")
        append_jsonl(out_path, {
            "record": "control_engine",
            "tag": args.tag,
            "meta": runtime_metadata_v2(llm, spec, args.arm, "cg_default"),
        })
        if args.control_kind == "config_match":
            cases = planned_cases_v2(tok, ["fixed_v2"], raw, max_model_len=args.max_model_len,
                                     fixed_lengths=(2, 4, 8, 16, 32, 64, 256))
            for i, case in enumerate(cases):
                r = measure_one_request(engine, tok, case, f"cfg-{args.tag}-{i}")
                params = {k: v for k, v in case.items() if k not in ("ids", "stops")}
                append_jsonl(out_path, {
                    "record": "control_request",
                    "control_kind": "config_match",
                    "tag": args.tag,
                    "arm": args.arm,
                    "model": spec.key,
                    "dtype": args.dtype,
                    "max_model_len": args.max_model_len,
                    "max_num_seqs": args.max_num_seqs,
                    **params,
                    **{k: v for k, v in r.items() if k not in ("mono_start", "mono_end")},
                })
        elif args.control_kind == "dtype_parity":
            # 60 heldout Spec-Bench prompts (10/category), cap=64, greedy
            cases = planned_cases_v2(tok, ["spec_bench_uncapped"], raw, max_model_len=args.max_model_len)
            for c in cases:
                c["cap"] = 64
                c["suite"] = "spec_bench_60"
            texts_path = Path(args.tmp_texts)
            texts = {}
            for i, case in enumerate(cases):
                r = measure_one_request(engine, tok, case, f"dt-{args.tag}-{i}", return_text=True)
                texts[case["item"]] = r.pop("_text")
                params = {k: v for k, v in case.items() if k not in ("ids", "stops")}
                append_jsonl(out_path, {
                    "record": "control_request",
                    "control_kind": "dtype_parity",
                    "tag": args.tag,
                    "arm": args.arm,
                    "model": spec.key,
                    "dtype": args.dtype,
                    **params,
                    **{k: v for k, v in r.items() if k not in ("mono_start", "mono_end")},
                })
            texts_path.write_text(json.dumps(texts), encoding="utf-8")
        return 0
    finally:
        if llm is not None:
            shutdown_vllm(llm)


def run_controls_suite(args: argparse.Namespace) -> int:
    tmp_dir = Path("/tmp/controls_texts")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # 1) Config match on M2: (2048, 16) vs (9216, 8)
    for mml, mns in ((2048, 16), (9216, 8)):
        for arm in ("ar", "spec"):
            tag = f"m2_mml{mml}_mns{mns}_{arm}"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", "controls_worker", "--control-kind", "config_match",
                "--tag", tag, "--model", "M2", "--arm", arm, "--dtype", "bfloat16",
                "--max-model-len", str(mml), "--max-num-seqs", str(mns),
                "--inputs", str(args.inputs), "--output", str(args.output),
            ]
            print(f"[controls] {tag}", flush=True)
            subprocess.run(cmd, check=True)

    # 2) BF16 vs FP16 parity on M1 (60 Spec-Bench prompts)
    for dt in ("bfloat16", "float16"):
        for arm in ("ar", "spec"):
            tag = f"m1_{dt}_{arm}"
            tp = tmp_dir / f"{tag}.json"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", "controls_worker", "--control-kind", "dtype_parity",
                "--tag", tag, "--model", "M1", "--arm", arm, "--dtype", dt,
                "--max-model-len", "2048", "--max-num-seqs", "8",
                "--tmp-texts", str(tp),
                "--inputs", str(args.inputs), "--output", str(args.output),
            ]
            print(f"[controls] {tag}", flush=True)
            subprocess.run(cmd, check=True)
        # Compute in-memory token F1 & exact hash match, then DELETE raw text temp files!
        ar_t = json.loads((tmp_dir / f"m1_{dt}_ar.json").read_text(encoding="utf-8"))
        sp_t = json.loads((tmp_dir / f"m1_{dt}_spec.json").read_text(encoding="utf-8"))
        f1s = [token_f1(ar_t[k], sp_t[k]) for k in ar_t if k in sp_t]
        exact = sum(1 for k in ar_t if ar_t[k] == sp_t.get(k))
        norm_exact = sum(1 for k in ar_t if normalize_answer(ar_t[k]) == normalize_answer(sp_t.get(k, "")))
        append_jsonl(Path(args.output), {
            "record": "dtype_parity_summary",
            "model": "M1",
            "dtype": dt,
            "pairs": len(f1s),
            "exact_visible_match": exact,
            "exact_visible_rate": round(exact / max(1, len(f1s)), 4),
            "normalized_exact_match": norm_exact,
            "normalized_exact_rate": round(norm_exact / max(1, len(f1s)), 4),
            "mean_token_f1": round(sum(f1s) / max(1, len(f1s)), 4),
            "p10_token_f1": percentile(f1s, 0.10),
            "min_token_f1": round(min(f1s), 4) if f1s else None,
        })
        (tmp_dir / f"m1_{dt}_ar.json").unlink(missing_ok=True)
        (tmp_dir / f"m1_{dt}_spec.json").unlink(missing_ok=True)
    return 0


# ---------------------------------------------------------------------------
# Mode 5: Exp 2A/2B/2C -- Main v2 Matrix (resumable + 1 Hz telemetry)
# ---------------------------------------------------------------------------

def run_matrix_arm(args: argparse.Namespace) -> int:
    import torch

    spec = V2_MODELS[args.model]
    gpu_name = torch.cuda.get_device_name(0)
    gpu_key = _gpu_family_key(gpu_name)
    if args.gpu and args.gpu not in gpu_name:
        raise ValueError(f"allocated GPU {gpu_name!r} does not match requested {args.gpu!r}")
    dtype = "float16" if gpu_key == "T4" else "bfloat16"
    out_path = Path(args.output)
    tel_path = Path(args.telemetry) if args.telemetry else None
    raw = [json.loads(s) for s in Path(args.inputs).read_text(encoding="utf-8").splitlines() if s.strip()] if args.inputs else []
    suites = args.suites or ["fixed_v2", "nq_open", "spec_bench_240", "spec_bench_uncapped", "temp_v2"]

    # Check already-completed requests in out_path for resume safety
    done_keys = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("record") == "request" and r.get("model") == spec.key and r.get("arm") == args.arm:
                done_keys.add((r["suite"], r["item"], r.get("rep", 0), r["cap"]))

    sampler = GpuTelemetrySampler(tel_path, interval_s=1.0).start() if tel_path else None
    llm = None
    try:
        if sampler:
            sampler.set_phase(f"load-{spec.key}-{args.arm}")
        llm = make_vllm_v2(
            spec, arm=args.arm, dtype_name=dtype, exec_mode=args.exec_mode,
            max_model_len=args.max_model_len or spec.max_model_len,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=float(args.mem_util or 0.90),
            gamma_override=args.gamma_override,
        )
        tok = llm.get_tokenizer()
        engine = llm.llm_engine
        cases = planned_cases_v2(tok, suites, raw, max_model_len=args.max_model_len or spec.max_model_len)
        append_jsonl(out_path, {
            "record": "engine",
            "session": args.session,
            "model": spec.key,
            "arm": args.arm,
            "suites": suites,
            "planned": len(cases),
            "already_done": len(done_keys),
            **runtime_metadata_v2(llm, spec, args.arm, args.exec_mode),
        })
        warmup_engine(engine, tok, f"m-{spec.key}-{args.arm}")
        if sampler:
            sampler.set_phase(f"run-{spec.key}-{args.arm}")

        peak_bw = GPU_PEAK_BW_GBS.get(gpu_key, 300.0)
        for i, case in enumerate(cases):
            key = (case["suite"], case["item"], case["rep"], case["cap"])
            if key in done_keys:
                continue
            rid = f"{args.session}-{spec.key}-{args.arm}-{i}"
            res = measure_one_request(engine, tok, case, rid)
            tw = sampler.window_summary(res["mono_start"], res["mono_end"]) if sampler else None
            u_bw = (
                achieved_bw_utilization(spec.stream_gb, peak_bw, res["step_or_round_ms"])
                if (args.arm == "ar" and res["step_or_round_ms"]) else None
            )
            params = {k: v for k, v in case.items() if k not in ("ids", "stops")}
            append_jsonl(out_path, {
                "record": "request",
                "session": args.session,
                "model": spec.key,
                "arm": args.arm,
                "gamma": 0 if args.arm == "ar" else spec.gamma,
                "method": "ar" if args.arm == "ar" else spec.method,
                **params,
                "prompt_tokens": len(case["ids"]),
                "prompt_sha256": digest_ids(case["ids"]),
                **{k: v for k, v in res.items() if k not in ("mono_start", "mono_end")},
                "u_bw_ar": u_bw,
                "sm_clock_median_mhz": tw["sm_clock_mhz"]["median"] if (tw and tw.get("sm_clock_mhz")) else None,
                "temp_c_max": tw["temp_c"]["max"] if (tw and tw.get("temp_c")) else None,
                "throttled": bool(tw["throttled_samples"] > 0) if tw else False,
            })
            if i % 10 == 0:
                print(f"[matrix] {spec.key} {args.arm}: {i+1}/{len(cases)} ({case['suite']})", flush=True)

        tel_sum = sampler.stop() if sampler else None
        sampler = None
        append_jsonl(out_path, {
            "record": "complete",
            "session": args.session,
            "model": spec.key,
            "arm": args.arm,
            "suites": suites,
            "count": len(cases),
            "telemetry": tel_sum,
        })
        return 0
    finally:
        if sampler:
            sampler.stop()
        if llm is not None:
            shutdown_vllm(llm)


# ---------------------------------------------------------------------------
# Mode 6: Exp 3A & 3B -- Static Concurrency Knee + Live Poisson Serving
# ---------------------------------------------------------------------------

def _run_static_batch(engine: Any, cases: Sequence[Dict[str, Any]], tag: str, *, ignore_eos: bool, cap: int) -> Dict[str, Any]:
    from vllm import SamplingParams

    arrivals: Dict[str, List[float]] = {}
    commits: Dict[str, List[int]] = {}
    finished_t: Dict[str, float] = {}
    raw_lens: Dict[str, int] = {}

    t0 = time.perf_counter()
    for i, c in enumerate(cases):
        rid = f"{tag}-{i}"
        arrivals[rid] = []
        commits[rid] = []
        sp = SamplingParams(temperature=0.0, seed=SEED + i, max_tokens=cap,
                            stop=None if ignore_eos else (c["stops"] or None),
                            ignore_eos=ignore_eos)
        engine.add_request(rid, {"prompt_token_ids": c["ids"]}, sp)

    while engine.has_unfinished_requests():
        for out in engine.step() or ():
            now = time.perf_counter() - t0
            rid = out.request_id
            seq = out.outputs[0]
            delta = len(seq.token_ids) - sum(commits[rid])
            if delta > 0:
                arrivals[rid].append(now)
                commits[rid].append(delta)
            if out.finished:
                finished_t[rid] = now
                raw_lens[rid] = len(seq.token_ids)
    wall = time.perf_counter() - t0
    total_tok = sum(raw_lens.values())
    e2es = [finished_t[r] * 1000.0 for r in finished_t]
    ttfts = [arrivals[r][0] * 1000.0 for r in arrivals if arrivals[r]]
    cprs = [sum(v) / max(1, len(v)) for v in commits.values()]
    return {
        "batch_size": len(cases),
        "ignore_eos": ignore_eos,
        "cap": cap,
        "wall_seconds": round(wall, 4),
        "total_tokens": total_tok,
        "throughput_tok_s": round(total_tok / max(1e-6, wall), 3),
        "ttft_p50_ms": percentile(ttfts, 0.50),
        "ttft_p95_ms": percentile(ttfts, 0.95),
        "e2e_p50_ms": percentile(e2es, 0.50),
        "e2e_p95_ms": percentile(e2es, 0.95),
        "mean_commits_per_round": round(sum(cprs) / max(1, len(cprs)), 3),
    }


def _run_poisson_serving(
    engine: Any,
    trace: Sequence[Tuple[float, Dict[str, Any]]],
    tag: str,
) -> Dict[str, Any]:
    from vllm import SamplingParams

    issued: Dict[str, float] = {}
    first_tok: Dict[str, float] = {}
    done_t: Dict[str, float] = {}
    suites_by_rid: Dict[str, str] = {}
    tok_counts: Dict[str, int] = {}
    max_running = 0
    step_count = 0

    t0 = time.perf_counter()
    next_idx = 0
    n_total = len(trace)
    while next_idx < n_total or engine.has_unfinished_requests():
        now = time.perf_counter() - t0
        while next_idx < n_total and trace[next_idx][0] <= now:
            _, case = trace[next_idx]
            rid = f"{tag}-p{next_idx}"
            sp = SamplingParams(
                temperature=0.0, seed=case["seed"], max_tokens=case["cap"],
                stop=case["stops"] or None, ignore_eos=False,
            )
            issued[rid] = time.perf_counter()
            suites_by_rid[rid] = case["suite"]
            engine.add_request(rid, {"prompt_token_ids": case["ids"]}, sp)
            next_idx += 1

        if engine.has_unfinished_requests():
            step_count += 1
            outs = engine.step() or ()
            t_now = time.perf_counter()
            max_running = max(max_running, len(outs))
            for out in outs:
                rid = out.request_id
                seq = out.outputs[0]
                if len(seq.token_ids) > 0 and rid not in first_tok:
                    first_tok[rid] = (t_now - issued[rid]) * 1000.0
                if out.finished:
                    done_t[rid] = (t_now - issued[rid]) * 1000.0
                    tok_counts[rid] = len(seq.token_ids)
        else:
            # Sleep briefly until next arrival
            wait_s = max(0.001, trace[next_idx][0] - (time.perf_counter() - t0))
            time.sleep(min(0.05, wait_s))

    wall = time.perf_counter() - t0
    all_e2e = list(done_t.values())
    nq_e2e = [done_t[r] for r in done_t if suites_by_rid.get(r) == "nq_open"]
    sb_e2e = [done_t[r] for r in done_t if suites_by_rid.get(r) != "nq_open"]
    all_ttft = list(first_tok.values())
    total_tok = sum(tok_counts.values())
    return {
        "requests": len(done_t),
        "wall_seconds": round(wall, 4),
        "total_tokens": total_tok,
        "throughput_tok_s": round(total_tok / max(1e-6, wall), 3),
        "req_per_s": round(len(done_t) / max(1e-6, wall), 3),
        "max_concurrent_seen": max_running,
        "engine_steps": step_count,
        "ttft_p50_ms": percentile(all_ttft, 0.50),
        "ttft_p95_ms": percentile(all_ttft, 0.95),
        "e2e_p50_ms": percentile(all_e2e, 0.50),
        "e2e_p95_ms": percentile(all_e2e, 0.95),
        "e2e_p99_ms": percentile(all_e2e, 0.99),
        "nq_e2e_p50_ms": percentile(nq_e2e, 0.50),
        "nq_e2e_p95_ms": percentile(nq_e2e, 0.95),
        "sb_e2e_p50_ms": percentile(sb_e2e, 0.50),
        "sb_e2e_p95_ms": percentile(sb_e2e, 0.95),
    }


def run_concurrency_worker(args: argparse.Namespace) -> int:
    import torch

    spec = V2_MODELS[args.model]
    gpu_name = torch.cuda.get_device_name(0)
    gpu_key = _gpu_family_key(gpu_name)
    dtype = "float16" if gpu_key == "T4" else "bfloat16"
    out_path = Path(args.output)
    tel_path = Path(args.telemetry) if args.telemetry else None
    raw = [json.loads(s) for s in Path(args.inputs).read_text(encoding="utf-8").splitlines() if s.strip()]

    batch_sizes = [int(b) for b in (args.batch_sizes or [1, 2, 4, 8, 16, 32])]
    rates = [float(r) for r in (args.rates or [1.0, 4.0, 10.0])]
    max_b = max(batch_sizes + [32])

    sampler = GpuTelemetrySampler(tel_path, interval_s=1.0).start() if tel_path else None
    llm = None
    try:
        llm = make_vllm_v2(
            spec, arm=args.arm, dtype_name=dtype, exec_mode="cg_default",
            max_model_len=2048, max_num_seqs=max_b,
            gpu_memory_utilization=float(args.mem_util or 0.90),
            disable_by_batch_size=args.disable_by_batch_size,
        )
        tok = llm.get_tokenizer()
        engine = llm.llm_engine
        meta = runtime_metadata_v2(llm, spec, args.arm, "cg_default")
        warmup_engine(engine, tok, f"conc-{spec.key}-{args.arm}")

        nq_cases = planned_cases_v2(tok, ["nq_open"], raw, max_model_len=2048)
        sb_cases = planned_cases_v2(tok, ["spec_bench_240"], raw, max_model_len=2048)

        # Exp 3A: Static batch sweep (diverse Spec-Bench prompts, forced 64 tokens)
        static_results = []
        if sampler:
            sampler.set_phase(f"static-{spec.key}-{args.arm}")
        for b in batch_sizes:
            batch_cases = [sb_cases[i % len(sb_cases)] for i in range(b)]
            # Warm batch shape once
            _run_static_batch(engine, batch_cases, f"wb{b}", ignore_eos=True, cap=16)
            reps = [_run_static_batch(engine, batch_cases, f"b{b}-r{r}", ignore_eos=True, cap=64) for r in range(2)]
            static_results.append({"batch_size": b, "reps": reps})
            print(f"[conc-3A] {spec.key} {args.arm} dbs={args.disable_by_batch_size} B={b}: "
                  f"{reps[0]['throughput_tok_s']} / {reps[1]['throughput_tok_s']} tok/s", flush=True)

        # Exp 3B: Live Poisson mixed-arrival continuous batching
        poisson_results = []
        if sampler:
            sampler.set_phase(f"poisson-{spec.key}-{args.arm}")
        for rate in rates:
            trace = build_poisson_arrival_trace(nq_cases, sb_cases, rate_rps=rate, total_requests=48)
            pr = _run_poisson_serving(engine, trace, f"r{rate}")
            pr["arrival_rate_rps"] = rate
            poisson_results.append(pr)
            print(f"[conc-3B] {spec.key} {args.arm} dbs={args.disable_by_batch_size} rate={rate} rps: "
                  f"P95={pr['e2e_p95_ms']}ms tok/s={pr['throughput_tok_s']}", flush=True)

        tel_sum = sampler.stop() if sampler else None
        sampler = None
        append_jsonl(out_path, {
            "record": "concurrency",
            "session": args.session,
            "policy_label": args.tag or f"{args.arm}_dbs{args.disable_by_batch_size}",
            "meta": meta,
            "static_batch": static_results,
            "poisson_serving": poisson_results,
            "telemetry": tel_sum,
        })
        return 0
    finally:
        if sampler:
            sampler.stop()
        if llm is not None:
            shutdown_vllm(llm)


# ---------------------------------------------------------------------------
# Mode 7: Closure Controls -- Fair Chat-Template EAGLE-3 & B=2->4 Cliff Diag
# ---------------------------------------------------------------------------

def _apply_chat_prompt_ids(tok: Any, prompt: str, max_len: int) -> List[int]:
    """Format a prompt with the model's official non-thinking chat template."""
    msgs = [{"role": "user", "content": prompt}]
    try:
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
    ids = tok.encode(rendered, add_special_tokens=False)
    return ids[-max_len:]


def run_eagle_chat_worker(args: argparse.Namespace) -> int:
    import torch

    spec = V2_MODELS[args.model]
    gpu_name = torch.cuda.get_device_name(0)
    gpu_key = _gpu_family_key(gpu_name)
    dtype = "float16" if gpu_key == "T4" else "bfloat16"
    out_path = Path(args.output)
    tel_path = Path(args.telemetry) if args.telemetry else None
    raw = [json.loads(s) for s in Path(args.inputs).read_text(encoding="utf-8").splitlines() if s.strip()]
    heldout_map = heldout_spec_bench_ids(raw)
    allowed_by_task = {t: set(ids[:10]) for t, ids in heldout_map.items()}
    sb_rows = [
        r for r in raw
        if r.get("suite") == "spec_bench"
        and int(str(r["sample_id"]).rsplit("-", 1)[1]) in allowed_by_task.get(r["task"], ())
    ]

    sampler = GpuTelemetrySampler(tel_path, interval_s=1.0).start() if tel_path else None
    llm = None
    try:
        if sampler:
            sampler.set_phase(f"eagle_chat-{spec.key}-{args.arm}-g{args.gamma_override}")
        llm = make_vllm_v2(
            spec, arm=args.arm, dtype_name=dtype, exec_mode="cg_default",
            max_model_len=2048, max_num_seqs=8, gpu_memory_utilization=float(args.mem_util or 0.90),
            gamma_override=args.gamma_override,
        )
        tok = llm.get_tokenizer()
        engine = llm.llm_engine
        meta = runtime_metadata_v2(llm, spec, args.arm, "cg_default")
        eff_gamma = 0 if args.arm == "ar" else int(args.gamma_override if args.gamma_override is not None else spec.gamma)
        meta["gamma"] = eff_gamma
        warmup_engine(engine, tok, f"echat-{spec.key}-{args.arm}-g{eff_gamma}")
        append_jsonl(out_path, {
            "record": "eagle_chat_engine",
            "session": args.session,
            "tag": args.tag or f"{spec.key}_{args.arm}_g{eff_gamma}",
            "planned": len(sb_rows),
            "meta": meta,
        })
        for i, row in enumerate(sb_rows):
            ids = _apply_chat_prompt_ids(tok, row["prompt"], 2048 - 128)
            case = dict(
                suite="spec_bench_chat60", item=str(row["sample_id"]), task=row["task"],
                rep=0, ids=ids, source_len=len(ids), cap=128, fixed=False,
                temperature=0.0, seed=SEED + i, stops=row["stop"],
            )
            res = measure_one_request(engine, tok, case, f"echat-{eff_gamma}-{i}")
            tw = sampler.window_summary(res["mono_start"], res["mono_end"]) if sampler else None
            params = {k: v for k, v in case.items() if k not in ("ids", "stops")}
            append_jsonl(out_path, {
                "record": "eagle_chat_request",
                "session": args.session,
                "tag": args.tag or f"{spec.key}_{args.arm}_g{eff_gamma}",
                "model": spec.key,
                "arm": args.arm,
                "gamma": eff_gamma,
                "method": "ar" if args.arm == "ar" else spec.method,
                **params,
                "prompt_tokens": len(ids),
                "prompt_sha256": digest_ids(ids),
                **{k: v for k, v in res.items() if k not in ("mono_start", "mono_end")},
                "sm_clock_median_mhz": tw["sm_clock_mhz"]["median"] if (tw and tw.get("sm_clock_mhz")) else None,
            })
        tel_sum = sampler.stop() if sampler else None
        sampler = None
        append_jsonl(out_path, {
            "record": "eagle_chat_complete",
            "session": args.session,
            "tag": args.tag or f"{spec.key}_{args.arm}_g{eff_gamma}",
            "count": len(sb_rows),
            "telemetry": tel_sum,
        })
        return 0
    finally:
        if sampler:
            sampler.stop()
        if llm is not None:
            shutdown_vllm(llm)


def run_b24_diag_worker(args: argparse.Namespace) -> int:
    """Isolate the B=2->4 cliff (identical vs diverse prompts + high-B crossover)."""
    import torch

    spec = V2_MODELS[args.model]
    gpu_name = torch.cuda.get_device_name(0)
    gpu_key = _gpu_family_key(gpu_name)
    dtype = "float16" if gpu_key == "T4" else "bfloat16"
    out_path = Path(args.output)
    tel_path = Path(args.telemetry) if args.telemetry else None
    raw = [json.loads(s) for s in Path(args.inputs).read_text(encoding="utf-8").splitlines() if s.strip()]
    batch_sizes = [int(b) for b in (args.batch_sizes or [1, 2, 3, 4, 8, 16, 24, 32])]
    mml = int(args.max_model_len or 1024)

    sampler = GpuTelemetrySampler(tel_path, interval_s=1.0).start() if tel_path else None
    llm = None
    try:
        if sampler:
            sampler.set_phase(f"b24-{spec.key}-{args.arm}")
        llm = make_vllm_v2(
            spec, arm=args.arm, dtype_name=dtype, exec_mode="cg_default",
            max_model_len=mml, max_num_seqs=max(batch_sizes + [32]),
            gpu_memory_utilization=float(args.mem_util or 0.92),
        )
        tok = llm.get_tokenizer()
        engine = llm.llm_engine
        meta = runtime_metadata_v2(llm, spec, args.arm, "cg_default")
        warmup_engine(engine, tok, f"b24-{spec.key}-{args.arm}")
        sb_cases = planned_cases_v2(tok, ["spec_bench_240"], raw, max_model_len=mml)

        results = {"identical": [], "diverse": []}
        for kind in ("identical", "diverse"):
            for b in batch_sizes:
                if kind == "identical":
                    bc = [sb_cases[0] for _ in range(b)]
                else:
                    bc = [sb_cases[i % len(sb_cases)] for i in range(b)]
                _run_static_batch(engine, bc, f"w-{kind}-{b}", ignore_eos=True, cap=16)
                reps = [_run_static_batch(engine, bc, f"{kind}-{b}-r{r}", ignore_eos=True, cap=64) for r in range(2)]
                results[kind].append({"batch_size": b, "reps": reps})
                print(
                    f"[b24-diag] {spec.key} {args.arm} {kind} B={b}: "
                    f"tok/s={reps[0]['throughput_tok_s']}/{reps[1]['throughput_tok_s']} "
                    f"cpr={reps[0]['mean_commits_per_round']}",
                    flush=True,
                )
        tel_sum = sampler.stop() if sampler else None
        sampler = None
        append_jsonl(out_path, {
            "record": "b24_diag",
            "session": args.session,
            "tag": args.tag or f"{spec.key}_{args.arm}",
            "meta": meta,
            "results": results,
            "telemetry": tel_sum,
        })
        return 0
    finally:
        if sampler:
            sampler.stop()
        if llm is not None:
            shutdown_vllm(llm)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        required=True,
        choices=[
            "smoke", "smoke_worker",
            "profile", "profile_worker",
            "interleave",
            "controls", "controls_worker",
            "matrix",
            "concurrency",
            "eagle_chat",
            "b24_diag",
        ],
    )
    p.add_argument("--session", default="v2-session")
    p.add_argument("--model", choices=sorted(V2_MODELS), default="M1")
    p.add_argument("--models", nargs="+", choices=sorted(V2_MODELS))
    p.add_argument("--arm", choices=["ar", "spec"], default="ar")
    p.add_argument("--exec-mode", choices=["eager", "compile_no_cg", "cg_default"], default="cg_default")
    p.add_argument("--exec-modes", nargs="+", choices=["eager", "compile_no_cg", "cg_default"])
    p.add_argument("--suites", nargs="+", choices=["fixed_v2", "context", "nq_open", "spec_bench_240", "spec_bench_uncapped", "temp_v2"])
    p.add_argument("--gpu", choices=["T4", "L4", "A100", "H100"])
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--mem-util", type=float, default=None)
    p.add_argument("--gamma-override", type=int, default=None)
    p.add_argument("--disable-by-batch-size", type=int, default=None)
    p.add_argument("--batch-sizes", nargs="+", type=int)
    p.add_argument("--rates", nargs="+", type=float)
    p.add_argument("--control-kind", choices=["config_match", "dtype_parity"])
    p.add_argument("--tag", default="")
    p.add_argument("--tmp-texts", default="/tmp/ctrl_texts.json")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--telemetry", type=Path)
    p.add_argument("--output", type=Path, required=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "smoke":
        return run_smoke_suite(args)
    if args.mode == "smoke_worker":
        return run_smoke_worker(args)
    if args.mode == "profile":
        return run_profile_suite(args)
    if args.mode == "profile_worker":
        return run_profile_worker(args)
    if args.mode == "interleave":
        return run_interleave(args)
    if args.mode == "controls":
        return run_controls_suite(args)
    if args.mode == "controls_worker":
        return run_controls_worker(args)
    if args.mode == "matrix":
        return run_matrix_arm(args)
    if args.mode == "concurrency":
        return run_concurrency_worker(args)
    if args.mode == "eagle_chat":
        return run_eagle_chat_worker(args)
    if args.mode == "b24_diag":
        return run_b24_diag_worker(args)
    raise ValueError(f"unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())

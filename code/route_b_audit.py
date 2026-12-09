"""Offline fail-closed audit & summary builder for Route B (#22).

Aggregates all Route B cloud GPU measurements under ``results/v2_paper/route_b/``
and performs full statistical & integrity verification:
  * Pre-registered prediction scorecard against ``paper/protocol_v2.md`` (exact hits & misses)
  * 8B/14B vs 1.5B/3B two-point (tau_0, BW_eff) refit analysis
  * Exp 1A: 30-cell L4 + A100 3-mode Profiler decoupling (eager / compile_no_cg / cg_default)
  * Exp 1B: T4 M2 1 Hz telemetry asymmetric SM-clock throttling (with active-clock drift re-audit)
  * Exp 1C: L4 M2 config_match + L4 M1 bf16/fp16 parity (with exact McNemar p-value)
  * Exp 2A/2B/2C: L4 & A100 Scale Ladder (1.7B/8B/14B), 3-Paradigm 8B (0.6B/EAGLE-3/N-gram),
                  and Cross-Family Transfer (Llama-3.1-8B + 1B), reporting BOTH e2e & decode-only
                  speedups, BOTH wall-time & token-throughput ratios, prompt-level AND cluster
                  bootstrap 95% CIs, offline strict normalized NQ-Open EM, and <think> tag counts
  * Exp 3A/3B: L4 & A100 live vLLM static concurrency knee (B=1..32) and Poisson mixed-arrival
               continuous batching
  * Closure controls (L4 & A100 when present): standalone draft AR step/profiler, fair
    chat-template EAGLE-3 (gamma=3,5), B=2->4 identical-vs-diverse straggler diagnosis,
    and A100 multi-session reversed-arm replication.

Usage:
    python code/route_b_audit.py --write
    python code/route_b_audit.py --check
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import string
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import gpu_telemetry as gt
import paper_measure_v2 as pm2

RB_DIR = ROOT / "results" / "v2_paper" / "route_b"
OUT_JSON = RB_DIR / "route_b_audit.json"
DEFAULT_NQ_PARQUET = Path.home() / ".cache" / "specdecode-paper" / "inputs" / "cache" / "nq_open-validation.parquet"
SPLITS_PATH = ROOT / "results" / "v2_paper" / "splits.json"

# Frozen pre-registered c_round prediction intervals from paper/protocol_v2.md (commit 890e143).
PREREGISTERED_C_ROUND: Dict[str, Tuple[float, float]] = {
    "L4_Q3_17B_draft06b": (2.15, 2.35),
    "A100_Q3_17B_draft06b": (1.90, 2.40),
    "L4_Q3_8B_draft06b": (1.45, 1.60),
    "A100_Q3_8B_draft06b": (1.65, 2.05),
    "L4_Q3_8B_eagle3": (1.08, 1.22),
    "A100_Q3_8B_eagle3": (1.15, 1.35),
    "L4_Q3_8B_ngram": (1.02, 1.15),
    "A100_Q3_14B_draft06b": (1.40, 1.60),
    "L4_LL3_8B_draft1b": (1.80, 1.95),
    "A100_LL3_8B_draft1b": (1.55, 1.85),
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _normalize_answer(text: str) -> str:
    plain = (text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split())


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(float(v) for v in vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def _paired_bootstrap_ci(
    ar_times: Sequence[float],
    sp_times: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 20260301,
) -> Dict[str, float]:
    n = len(ar_times)
    assert n == len(sp_times) and n > 0
    point = sum(ar_times) / sum(sp_times)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        a_s = 0.0
        s_s = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            a_s += ar_times[i]
            s_s += sp_times[i]
        boots.append(a_s / s_s)
    boots.sort()
    return {
        "speedup": round(point, 4),
        "ci_lo": round(boots[int(0.025 * n_boot)], 4),
        "ci_hi": round(boots[int(0.975 * n_boot)], 4),
    }


def _cluster_bootstrap_ci(
    clusters: Dict[str, Tuple[float, float]],
    *,
    n_boot: int = 1000,
    seed: int = 20260301,
) -> Optional[Dict[str, Any]]:
    keys = sorted(clusters)
    if len(keys) < 2:
        return None
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        a_s = 0.0
        s_s = 0.0
        for _ in range(len(keys)):
            k = keys[rng.randrange(len(keys))]
            at, st = clusters[k]
            a_s += at
            s_s += st
        boots.append(a_s / s_s)
    boots.sort()
    return {
        "n_clusters": len(keys),
        "ci_lo": round(boots[int(0.025 * n_boot)], 4),
        "ci_hi": round(boots[int(0.975 * n_boot)], 4),
    }


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return round(min(1.0, 2.0 * p_tail), 6)


def _load_nq_alias_hashes() -> Optional[Dict[str, set[str]]]:
    """Load hashed normalized gold aliases for the 100 held-out NQ-Open questions."""
    if not DEFAULT_NQ_PARQUET.is_file() or not SPLITS_PATH.is_file():
        return None
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return None
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    heldout_ids = splits["datasets"]["nq_open"]["heldout"]["ids"]
    tbl = pq.read_table(DEFAULT_NQ_PARQUET, columns=["answer"]).to_pydict()["answer"]
    alias_hashes: Dict[str, set[str]] = {}
    for idx in heldout_ids:
        item_key = f"nq-open-{int(idx):04d}"
        answers = tbl[int(idx)] or []
        alias_hashes[item_key] = {_sha256_text(_normalize_answer(a)) for a in answers}
    return alias_hashes


def _pair_and_summarize(
    ar_rows: Sequence[Dict[str, Any]],
    sp_rows: Sequence[Dict[str, Any]],
    nq_aliases: Optional[Dict[str, set[str]]],
) -> Dict[str, Any]:
    ar_map = {(r["suite"], r["item"], r.get("rep", 0), r["cap"]): r for r in ar_rows}
    sp_map = {(r["suite"], r["item"], r.get("rep", 0), r["cap"]): r for r in sp_rows}
    common = sorted(set(ar_map) & set(sp_map))
    by_suite: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for k in common:
        by_suite[k[0]].append((ar_map[k], sp_map[k]))

    suites_out: Dict[str, Any] = {}
    for suite, pairs in sorted(by_suite.items()):
        ar_t = [a["seconds"] for a, _ in pairs]
        sp_t = [s["seconds"] for _, s in pairs]
        ci = _paired_bootstrap_ci(ar_t, sp_t)
        ap95 = _percentile(ar_t, 0.95)
        sp95 = _percentile(sp_t, 0.95)

        ar_tok = sum(a["raw_tokens"] for a, _ in pairs)
        sp_tok = sum(s["raw_tokens"] for _, s in pairs)
        tok_tps_ratio = (sp_tok / sum(sp_t)) / max(1e-9, ar_tok / sum(ar_t))

        # Separate TTFT from decode-only time (s = ttft + decode)
        ar_ttft_ms = sum(a["ttft_ms"] for a, _ in pairs if a.get("ttft_ms") is not None) / max(1, len(pairs))
        sp_ttft_ms = sum(s["ttft_ms"] for _, s in pairs if s.get("ttft_ms") is not None) / max(1, len(pairs))
        ar_dec_s = sum(max(0.0, a["seconds"] - (a.get("ttft_ms") or 0.0) / 1000.0) for a, _ in pairs)
        sp_dec_s = sum(max(0.0, s["seconds"] - (s.get("ttft_ms") or 0.0) / 1000.0) for _, s in pairs)
        decode_only_speedup = round(ar_dec_s / sp_dec_s, 4) if sp_dec_s > 0 else None

        cpr = sp_tok / max(1, sum(s["rounds"] for _, s in pairs))
        vis_match = sum(1 for a, s in pairs if a["visible_sha256"] == s["visible_sha256"])
        norm_match = sum(1 for a, s in pairs if a["normalized_visible_sha256"] == s["normalized_visible_sha256"])
        think_ar = sum(1 for a, _ in pairs if a.get("has_think_tag"))
        think_sp = sum(1 for _, s in pairs if s.get("has_think_tag"))

        # Cluster bootstrap: by prompt item for fixed_v2, by task category for spec_bench_*
        cluster_ci = None
        if suite == "fixed_v2":
            cl: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
            for a, s in pairs:
                cl[a["item"]][0] += a["seconds"]
                cl[a["item"]][1] += s["seconds"]
            cluster_ci = _cluster_bootstrap_ci({k: (v[0], v[1]) for k, v in cl.items()})
        elif suite.startswith("spec_bench") or suite == "temp_v2":
            cl = defaultdict(lambda: [0.0, 0.0])
            for a, s in pairs:
                cl[a["task"]][0] += a["seconds"]
                cl[a["task"]][1] += s["seconds"]
            cluster_ci = _cluster_bootstrap_ci({k: (v[0], v[1]) for k, v in cl.items()})

        entry: Dict[str, Any] = {
            "pairs": len(pairs),
            **ci,
            "throughput_ratio": round(tok_tps_ratio, 4),
            "decode_only_speedup": decode_only_speedup,
            "mean_ttft_ar_ms": round(ar_ttft_ms, 2),
            "mean_ttft_spec_ms": round(sp_ttft_ms, 2),
            "cluster_bootstrap_ci": cluster_ci,
            "ar_total_s": round(sum(ar_t), 3),
            "spec_total_s": round(sum(sp_t), 3),
            "ar_p95_ms": round(ap95 * 1000.0, 2),
            "spec_p95_ms": round(sp95 * 1000.0, 2),
            "p95_ratio": round(sp95 / max(1e-9, ap95), 4),
            "mean_commits_per_round": round(cpr, 3),
            "visible_exact_match": vis_match,
            "normalized_exact_match": norm_match,
            "think_tag_count": {"ar": think_ar, "spec": think_sp},
        }
        if suite == "nq_open" and nq_aliases is not None:
            ar_em = sum(1 for a, _ in pairs if a["normalized_visible_sha256"] in nq_aliases.get(a["item"], set()))
            sp_em = sum(1 for _, s in pairs if s["normalized_visible_sha256"] in nq_aliases.get(s["item"], set()))
            em_disagree = sum(
                1 for a, s in pairs
                if (a["normalized_visible_sha256"] in nq_aliases.get(a["item"], set()))
                != (s["normalized_visible_sha256"] in nq_aliases.get(s["item"], set()))
            )
            entry["nq_em"] = {"ar": ar_em, "spec": sp_em, "n": len(pairs), "disagreements": em_disagree}
        if suite == "fixed_v2":
            by_l = {}
            for L in sorted({a["cap"] for a, _ in pairs}):
                sub = [(a, s) for a, s in pairs if a["cap"] == L]
                by_l[str(L)] = round(sum(a["seconds"] for a, _ in sub) / sum(s["seconds"] for _, s in sub), 4)
            entry["by_length"] = by_l
            l256 = [(a, s) for a, s in pairs if a["cap"] == 256]
            if l256:
                ar_ms = sum(a["step_or_round_ms"] for a, _ in l256) / len(l256)
                sp_ms = sum(s["step_or_round_ms"] for _, s in l256) / len(l256)
                ubw = sum(a["u_bw_ar"] for a, _ in l256 if a.get("u_bw_ar")) / max(1, sum(1 for a, _ in l256 if a.get("u_bw_ar")))
                entry["l256_regime"] = {
                    "ar_step_ms": round(ar_ms, 3),
                    "spec_round_ms": round(sp_ms, 3),
                    "c_round": round(sp_ms / ar_ms, 4),
                    "u_bw_ar": round(ubw, 4),
                }
        suites_out[suite] = entry
    return suites_out


def _reaudit_telemetry_dir(subdir: str) -> Optional[Dict[str, Any]]:
    tp = RB_DIR / subdir / "telemetry.jsonl"
    if not tp.is_file():
        return None
    recs = _load_jsonl(tp)
    if not recs:
        return None
    # Prefer inference-phase samples so model compilation / loading clocks never mix with inference.
    infer = [
        r for r in recs
        if str(r.get("phase") or "").startswith(("run-", "interleave", "static-", "poisson-", "eagle_chat-", "b24-"))
    ]
    return gt.summarize_telemetry(infer if infer else recs)


def _summarize_closure_session(subdir: str, tag_prefix: str) -> Optional[Dict[str, Any]]:
    rp = RB_DIR / subdir / "results.jsonl"
    if not rp.is_file():
        return None
    rows = _load_jsonl(rp)
    out: Dict[str, Any] = {"telemetry_reaudit": _reaudit_telemetry_dir(subdir)}

    # 1) Standalone draft AR step & profiler
    drafts = {}
    for r in rows:
        if r.get("record") == "profile":
            drafts[r["model"]] = {
                "unprofiled_step_ms": r["unprofiled"]["mean_step_or_round_ms"],
                "active_cuda_ms": r["profiled_decode"]["active_cuda_per_step_ms"],
                "idle_bubble_fraction": r["profiled_decode"]["gpu_idle_bubble_fraction"],
                "u_bw_ar": r["unprofiled"]["u_bw_ar"],
                "launches_per_step": r["profiled_decode"]["cpu_launch_calls_per_step"],
            }
    out["standalone_drafts"] = drafts

    # 2) Fair chat-template EAGLE-3 control
    by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("record") == "eagle_chat_request":
            by_tag[r["tag"]].append(r)
    ar_tag = f"{tag_prefix}_chat_ar"
    if ar_tag in by_tag:
        ar_rows = by_tag[ar_tag]
        ar_s = sum(r["seconds"] for r in ar_rows)
        ar_tok = sum(r["raw_tokens"] for r in ar_rows)
        chat_cmp: Dict[str, Any] = {
            "ar": {
                "n": len(ar_rows),
                "total_s": round(ar_s, 3),
                "tok_s": round(ar_tok / ar_s, 2),
                "think_tags": sum(1 for r in ar_rows if r.get("has_think_tag")),
            }
        }
        for t in sorted(by_tag):
            if t == ar_tag:
                continue
            sub = by_tag[t]
            st = sum(r["seconds"] for r in sub)
            tok = sum(r["raw_tokens"] for r in sub)
            cpr = tok / max(1, sum(r["rounds"] for r in sub))
            ar_map = {r["item"]: r["seconds"] for r in ar_rows}
            sp_map = {r["item"]: r["seconds"] for r in sub}
            common = sorted(set(ar_map) & set(sp_map))
            ci = _paired_bootstrap_ci([ar_map[k] for k in common], [sp_map[k] for k in common]) if common else {}
            chat_cmp[t] = {
                "n": len(sub),
                **ci,
                "throughput_ratio": round((tok / st) / (ar_tok / ar_s), 4),
                "mean_commits_per_round": round(cpr, 3),
                "think_tags": sum(1 for r in sub if r.get("has_think_tag")),
            }
        out["eagle_chat_60"] = chat_cmp

    # 3) B=2->4 cliff identical vs diverse diagnosis
    b24 = {r["tag"]: r["results"] for r in rows if r.get("record") == "b24_diag"}
    ar_b = f"{tag_prefix}_b24_ar"
    sp_b = f"{tag_prefix}_b24_06b"
    if ar_b in b24 and sp_b in b24:
        b24_out: Dict[str, Any] = {}
        for kind in ("identical", "diverse"):
            ar_m = {x["batch_size"]: sum(rp["throughput_tok_s"] for rp in x["reps"]) / len(x["reps"]) for x in b24[ar_b][kind]}
            sp_m = {
                x["batch_size"]: (
                    sum(rp["throughput_tok_s"] for rp in x["reps"]) / len(x["reps"]),
                    x["reps"][0]["mean_commits_per_round"],
                )
                for x in b24[sp_b][kind]
            }
            b24_out[kind] = {
                str(b): {
                    "ar_tok_s": round(ar_m[b], 2),
                    "spec_tok_s": round(sp_m[b][0], 2),
                    "speedup": round(sp_m[b][0] / ar_m[b], 4),
                    "cpr": round(sp_m[b][1], 3),
                }
                for b in sorted(set(ar_m) & set(sp_m))
            }
        out["b24_straggler_diag"] = b24_out

    return out


def build_audit() -> Dict[str, Any]:
    nq_aliases = _load_nq_alias_hashes()

    # 1. Exp 1A: 30-cell Profiler (L4 + A100)
    prof_cells: Dict[str, List[Dict[str, Any]]] = {}
    for gpu_tag, fname in (("L4", "p1a_l4_profile/results.jsonl"), ("A100", "p2_hb_prof_8b14b/results.jsonl")):
        rows = [r for r in _load_jsonl(RB_DIR / fname) if r.get("record") == "profile"]
        prof_cells[gpu_tag] = [
            {
                "model": r["model"],
                "arm": r["arm"],
                "exec_mode": r["exec_mode"],
                "unprofiled_ms": r["unprofiled"]["mean_step_or_round_ms"],
                "active_cuda_ms": r["profiled_decode"]["active_cuda_per_step_ms"],
                "profiled_idle_bubble_fraction": r["profiled_decode"]["gpu_idle_bubble_fraction"],
                "unprofiled_non_cuda_fraction": round(
                    max(0.0, 1.0 - r["profiled_decode"]["active_cuda_per_step_ms"] / r["unprofiled"]["mean_step_or_round_ms"]),
                    4,
                ),
                "cpu_launch_calls_per_step": r["profiled_decode"]["cpu_launch_calls_per_step"],
                "u_bw_ar": r["unprofiled"]["u_bw_ar"],
            }
            for r in rows
        ]

    # 2. Exp 1B & 1C
    p1bc = _load_jsonl(RB_DIR / "p1bc_l4_controls_interleave/results.jsonl")
    dtype_parity = [r for r in p1bc if r.get("record") == "dtype_parity_summary"]
    # Exact McNemar test on paired bf16 vs fp16 exact-visible-match indicators
    dt_reqs = [r for r in p1bc if r.get("control_kind") == "dtype_parity"]
    dt_match: Dict[str, Dict[str, bool]] = defaultdict(dict)
    by_dt_item: Dict[Tuple[str, str], Dict[str, str]] = defaultdict(dict)
    for r in dt_reqs:
        by_dt_item[(r["dtype"], r["item"])][r["arm"]] = r["visible_sha256"]
    for (dt, item), arms in by_dt_item.items():
        if "ar" in arms and "spec" in arms:
            dt_match[dt][item] = (arms["ar"] == arms["spec"])
    items_both = sorted(set(dt_match["bfloat16"]) & set(dt_match["float16"]))
    fp16_only = sum(1 for k in items_both if dt_match["float16"][k] and not dt_match["bfloat16"][k])
    bf16_only = sum(1 for k in items_both if dt_match["bfloat16"][k] and not dt_match["float16"][k])
    mcnemar = {
        "pairs": len(items_both),
        "fp16_match_bf16_mismatch": fp16_only,
        "bf16_match_fp16_mismatch": bf16_only,
        "exact_two_sided_p": _mcnemar_exact_p(fp16_only, bf16_only),
    }

    cfg_rows = [r for r in p1bc if r.get("control_kind") == "config_match"]
    by_cfg = defaultdict(lambda: defaultdict(float))
    for r in cfg_rows:
        by_cfg[(r["max_model_len"], r["max_num_seqs"], r["cap"])][r["arm"]] += r["seconds"]
    config_match = {
        str(L): {
            "cfg_2048_16": round(by_cfg[(2048, 16, L)]["ar"] / by_cfg[(2048, 16, L)]["spec"], 4),
            "cfg_9216_8": round(by_cfg[(9216, 8, L)]["ar"] / by_cfg[(9216, 8, L)]["spec"], 4),
            "diff": round(
                (by_cfg[(9216, 8, L)]["ar"] / by_cfg[(9216, 8, L)]["spec"])
                - (by_cfg[(2048, 16, L)]["ar"] / by_cfg[(2048, 16, L)]["spec"]),
                4,
            ),
        }
        for L in (2, 4, 8, 16, 32, 64, 256)
    }

    t4_rep3 = _load_jsonl(RB_DIR / "p1b_t4_m2_rep3/results.jsonl")
    t4_reqs = [r for r in t4_rep3 if r.get("record") == "request"]
    t4_summary = _pair_and_summarize(
        [r for r in t4_reqs if r["arm"] == "ar"],
        [r for r in t4_reqs if r["arm"] == "spec"],
        nq_aliases,
    )

    # 3. Exp 2A/2B/2C: L4 & A100 matrices
    l4_q8_ar = [r for r in _load_jsonl(RB_DIR / "p2_l4_q3_8b_ar/results.jsonl") if r.get("record") == "request"]
    l4_q8_sp = [r for r in _load_jsonl(RB_DIR / "p2_l4_q3_8b_spec_06b_eagle3/results.jsonl") if r.get("record") == "request"]
    l4_ng17 = [r for r in _load_jsonl(RB_DIR / "p2_l4_q3_8b_ngram_q3_17b/results.jsonl") if r.get("record") == "request"]
    l4_ll3 = [r for r in _load_jsonl(RB_DIR / "p2_l4_ll3_8b/results.jsonl") if r.get("record") == "request"]

    a100_1 = _load_jsonl(RB_DIR / "p2_hb_prof_8b14b/results.jsonl")
    a100_2 = _load_jsonl(RB_DIR / "p23_a100_complete/results.jsonl")
    a100_reqs: List[Dict[str, Any]] = []
    for r in a100_1:
        if r.get("record") == "request":
            if r["model"] == "Q3_14B" and r["arm"] == "spec" and r["suite"] in ("spec_bench_240", "temp_v2"):
                continue
            a100_reqs.append(r)
    for r in a100_2:
        if r.get("record") == "request":
            a100_reqs.append(r)

    matrix: Dict[str, Any] = {
        "L4_Q3_17B_draft06b": _pair_and_summarize(
            [r for r in l4_ng17 if r["model"] == "Q3_17B" and r["arm"] == "ar"],
            [r for r in l4_ng17 if r["model"] == "Q3_17B" and r["arm"] == "spec"],
            nq_aliases,
        ),
        "L4_Q3_8B_draft06b": _pair_and_summarize(
            l4_q8_ar,
            [r for r in l4_q8_sp if r["model"] == "Q3_8B" and r["arm"] == "spec"],
            nq_aliases,
        ),
        "L4_Q3_8B_eagle3": _pair_and_summarize(
            l4_q8_ar,
            [r for r in l4_q8_sp if r["model"] == "Q3_8B_EAGLE3" and r["arm"] == "spec"],
            nq_aliases,
        ),
        "L4_Q3_8B_ngram": _pair_and_summarize(
            l4_q8_ar,
            [r for r in l4_ng17 if r["model"] == "Q3_8B_NGRAM" and r["arm"] == "spec"],
            nq_aliases,
        ),
        "L4_LL3_8B_draft1b": _pair_and_summarize(
            [r for r in l4_ll3 if r["arm"] == "ar"],
            [r for r in l4_ll3 if r["arm"] == "spec"],
            nq_aliases,
        ),
        "A100_Q3_17B_draft06b": _pair_and_summarize(
            [r for r in a100_reqs if r["model"] == "Q3_17B" and r["arm"] == "ar"],
            [r for r in a100_reqs if r["model"] == "Q3_17B" and r["arm"] == "spec"],
            nq_aliases,
        ),
        "A100_Q3_8B_draft06b": _pair_and_summarize(
            [r for r in a100_reqs if r["model"] == "Q3_8B" and r["arm"] == "ar"],
            [r for r in a100_reqs if r["model"] == "Q3_8B" and r["arm"] == "spec"],
            nq_aliases,
        ),
        "A100_Q3_8B_eagle3": _pair_and_summarize(
            [r for r in a100_reqs if r["model"] == "Q3_8B" and r["arm"] == "ar"],
            [r for r in a100_reqs if r["model"] == "Q3_8B_EAGLE3" and r["arm"] == "spec"],
            nq_aliases,
        ),
        "A100_Q3_14B_draft06b": _pair_and_summarize(
            [r for r in a100_reqs if r["model"] == "Q3_14B" and r["arm"] == "ar"],
            [r for r in a100_reqs if r["model"] == "Q3_14B" and r["arm"] == "spec"],
            nq_aliases,
        ),
        "A100_LL3_8B_draft1b": _pair_and_summarize(
            [r for r in a100_reqs if r["model"] == "LL3_8B" and r["arm"] == "ar"],
            [r for r in a100_reqs if r["model"] == "LL3_8B" and r["arm"] == "spec"],
            nq_aliases,
        ),
    }

    # Include A100 closure replicates if present
    cl_a100_path = RB_DIR / "closure_a100" / "results.jsonl"
    a100_replicates: Dict[str, Any] = {}
    if cl_a100_path.is_file():
        cl_a100_rows = [r for r in _load_jsonl(cl_a100_path) if r.get("record") == "request"]
        q8_ar_r2 = [r for r in cl_a100_rows if r["model"] == "Q3_8B" and r["arm"] == "ar"]
        q8_sp_r2 = [r for r in cl_a100_rows if r["model"] == "Q3_8B" and r["arm"] == "spec"]
        q8_ng = [r for r in cl_a100_rows if r["model"] == "Q3_8B_NGRAM" and r["arm"] == "spec"]
        q14_ar = [r for r in cl_a100_rows if r["model"] == "Q3_14B" and r["arm"] == "ar"]
        q14_sp = [r for r in cl_a100_rows if r["model"] == "Q3_14B" and r["arm"] == "spec"]
        if q8_ar_r2 and q8_sp_r2:
            a100_replicates["A100_Q3_8B_draft06b_rep2_spec_then_ar"] = _pair_and_summarize(q8_ar_r2, q8_sp_r2, nq_aliases)
        if q8_ar_r2 and q8_ng:
            a100_replicates["A100_Q3_8B_ngram"] = _pair_and_summarize(q8_ar_r2, q8_ng, nq_aliases)
        if q14_ar and q14_sp:
            a100_replicates["A100_Q3_14B_same_session_spec_then_ar"] = _pair_and_summarize(q14_ar, q14_sp, nq_aliases)

    # 4. Pre-registered c_round scorecard (honest hits & misses) + exact streamed U_BW
    cell_meta = {
        "L4_Q3_17B_draft06b": ("L4", "Q3_17B"),
        "A100_Q3_17B_draft06b": ("A100", "Q3_17B"),
        "L4_Q3_8B_draft06b": ("L4", "Q3_8B"),
        "A100_Q3_8B_draft06b": ("A100", "Q3_8B"),
        "L4_Q3_8B_eagle3": ("L4", "Q3_8B_EAGLE3"),
        "A100_Q3_8B_eagle3": ("A100", "Q3_8B_EAGLE3"),
        "L4_Q3_8B_ngram": ("L4", "Q3_8B_NGRAM"),
        "A100_Q3_14B_draft06b": ("A100", "Q3_14B"),
        "L4_LL3_8B_draft1b": ("L4", "LL3_8B"),
        "A100_LL3_8B_draft1b": ("A100", "LL3_8B"),
    }
    scorecard_rows = []
    hits = 0
    for cell, (lo, hi) in PREREGISTERED_C_ROUND.items():
        reg = matrix[cell]["fixed_v2"]["l256_regime"]
        gpu_k, m_k = cell_meta[cell]
        spec = pm2.V2_MODELS[m_k]
        u_bw_exact = pm2.achieved_bw_utilization(spec.stream_gb, pm2.GPU_PEAK_BW_GBS[gpu_k], reg["ar_step_ms"])
        reg["u_bw_ar_stream_exact"] = u_bw_exact
        reg["decode_stream_gb_bf16"] = spec.stream_gb
        meas = reg["c_round"]
        hit = lo <= meas <= hi
        if hit:
            hits += 1
        scorecard_rows.append({
            "cell": cell,
            "pred_interval": [lo, hi],
            "measured_c_round": meas,
            "hit": hit,
            "ar_step_ms": reg["ar_step_ms"],
            "u_bw_ar_total_param": reg["u_bw_ar"],
            "u_bw_ar_stream_exact": u_bw_exact,
        })
    scorecard = {"hits": hits, "total": len(scorecard_rows), "cells": scorecard_rows}

    # 5. Two-point (tau_0, BW_eff) refit on 8B/14B vs v1 1.5B/3B (both total-param and exact decode-stream)
    a100_8b_ms = matrix["A100_Q3_8B_draft06b"]["fixed_v2"]["l256_regime"]["ar_step_ms"]
    a100_14b_ms = matrix["A100_Q3_14B_draft06b"]["fixed_v2"]["l256_regime"]["ar_step_ms"]
    slope_a100_tot = (a100_14b_ms - a100_8b_ms) / (29.537 - 16.381)
    bw_eff_a100_tot = 1000.0 / slope_a100_tot
    tau0_a100_tot = a100_8b_ms - 16.381 * slope_a100_tot
    slope_a100_stream = (a100_14b_ms - a100_8b_ms) / (27.981 - 15.137)
    bw_eff_a100_stream = 1000.0 / slope_a100_stream
    tau0_a100_stream = a100_8b_ms - 15.137 * slope_a100_stream
    linear_refit = {
        "A100_8B_14B_stream_exact_refit": {
            "bw_eff_gbs": round(bw_eff_a100_stream, 1),
            "pct_of_1555_peak": round(100.0 * bw_eff_a100_stream / 1555.0, 1),
            "tau0_ms": round(tau0_a100_stream, 3),
        },
        "A100_8B_14B_total_param_refit": {
            "bw_eff_gbs": round(bw_eff_a100_tot, 1),
            "pct_of_1555_peak": round(100.0 * bw_eff_a100_tot / 1555.0, 1),
            "tau0_ms": round(tau0_a100_tot, 3),
        },
        "protocol_v2_1.5B_3B_prior": {"bw_eff_gbs": 1123.0, "pct_of_1555_peak": 72.2, "tau0_ms": 2.97},
    }

    # 6. Exp 3A & 3B: Concurrency (L4 + A100)
    def _conc_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        by_p = {r["policy_label"]: r for r in rows if r.get("record") == "concurrency"}
        out = {}
        for lbl, rec in by_p.items():
            out[lbl] = {
                "static_batch": {
                    str(x["batch_size"]): round(sum(rp["throughput_tok_s"] for rp in x["reps"]) / len(x["reps"]), 2)
                    for x in rec["static_batch"]
                },
                "poisson_serving": rec["poisson_serving"],
            }
        return out

    concurrency = {
        "L4": _conc_summary(_load_jsonl(RB_DIR / "p3_l4_concurrency/results.jsonl")),
        "A100": _conc_summary(a100_2),
    }

    # 7. Active-clock telemetry re-audit across every Route B session
    telemetry_reaudit: Dict[str, Any] = {}
    for sub in sorted(p.name for p in RB_DIR.iterdir() if p.is_dir()):
        ts = _reaudit_telemetry_dir(sub)
        if ts is not None:
            telemetry_reaudit[sub] = {
                "active_samples": ts["active_samples"],
                "active_sm_clock_mhz": ts["active_sm_clock_mhz"],
                "active_drop_below_median_pct": ts["active_drop_below_median_pct"],
                "thermal_hw_throttled_fraction": ts["thermal_hw_throttled_fraction"],
                "power_cap_fraction": ts["power_cap_fraction"],
                "drift_flag": ts["drift_flag"],
            }

    # 8. Closure controls (L4 + optional A100)
    closures: Dict[str, Any] = {}
    cl_l4 = _summarize_closure_session("closure_l4", "l4")
    if cl_l4 is not None:
        closures["L4"] = cl_l4
    cl_a100 = _summarize_closure_session("closure_a100", "a100")
    if cl_a100 is not None:
        closures["A100"] = cl_a100

    return {
        "schema": "route-b-audit/v2",
        "issue": 22,
        "protocol": "paper/protocol_v2.md",
        "hbm_measurement_policy": pm2.HBM_MEASUREMENT_POLICY,
        "protocol_v2_scorecard": scorecard,
        "linear_refit_diagnostics": linear_refit,
        "telemetry_active_clock_reaudit": telemetry_reaudit,
        "exp1a_profiler_30cells": prof_cells,
        "exp1b_t4_m2_rep3": {"suites": t4_summary, "telemetry_reaudit": telemetry_reaudit.get("p1b_t4_m2_rep3")},
        "exp1c_l4_controls": {
            "config_match_m2": config_match,
            "dtype_parity_m1": dtype_parity,
            "dtype_parity_mcnemar": mcnemar,
        },
        "exp2_scale_paradigm_family": matrix,
        "exp2_a100_replicates": a100_replicates,
        "exp3_live_concurrency": concurrency,
        "closure_controls": closures,
    }


def _verify_invariants(audit: Dict[str, Any]) -> List[str]:
    """Fail-closed integrity checks beyond byte-equality."""
    errs: List[str] = []
    if len(audit["exp1a_profiler_30cells"]["L4"]) != 15:
        errs.append("L4 profiler expected 15 cells")
    if len(audit["exp1a_profiler_30cells"]["A100"]) != 15:
        errs.append("A100 profiler expected 15 cells")
    for cell, suites in audit["exp2_scale_paradigm_family"].items():
        if suites.get("fixed_v2", {}).get("pairs") != 128:
            errs.append(f"{cell}: fixed_v2 expected 128 pairs")
        if suites.get("nq_open", {}).get("pairs") != 100:
            errs.append(f"{cell}: nq_open expected 100 pairs")
        if suites.get("spec_bench_240", {}).get("pairs") != 240:
            errs.append(f"{cell}: spec_bench_240 expected 240 pairs")
    # Confirm A100 sessions have clean active clocks (drift_flag == False)
    for sess in ("p2_hb_prof_8b14b", "p23_a100_complete"):
        t = audit["telemetry_active_clock_reaudit"].get(sess, {})
        if t.get("drift_flag"):
            errs.append(f"{sess}: unexpected active clock drift_flag=True")
    return errs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    audit = build_audit()
    errs = _verify_invariants(audit)
    if errs:
        for e in errs:
            print(f"INVARIANT FAIL: {e}", file=sys.stderr)
        return 2
    text = json.dumps(audit, indent=2) + "\n"
    if args.check:
        if not OUT_JSON.is_file() or OUT_JSON.read_text(encoding="utf-8") != text:
            print("FAIL: route_b_audit.json is out of sync; run --write", file=sys.stderr)
            return 1
        print("OK: route_b_audit.json and all fail-closed invariants verified.")
        return 0
    if args.write:
        OUT_JSON.write_text(text, encoding="utf-8")
        print(f"Wrote {OUT_JSON} ({len(text)} bytes)")
    sc = audit["protocol_v2_scorecard"]
    print(f"\nPre-registered c_round scorecard: {sc['hits']}/{sc['total']} exact hits")
    for row in sc["cells"]:
        mark = "HIT " if row["hit"] else "MISS"
        print(
            f"  [{mark}] {row['cell']:24s}: pred={row['pred_interval']} meas={row['measured_c_round']:.3f} "
            f"(U_BW_stream={row['u_bw_ar_stream_exact']*100:.1f}%, U_BW_tot={row['u_bw_ar_total_param']*100:.1f}%)"
        )
    print("\nActive-clock telemetry re-audit:")
    for sess, t in audit["telemetry_active_clock_reaudit"].items():
        sm = t["active_sm_clock_mhz"]
        print(f"  {sess:30s}: active_med={sm['median']:6.0f}MHz p10={sm['p10']:6.0f}MHz drop={t['active_drop_below_median_pct']:5.1f}% therm_hw={t['thermal_hw_throttled_fraction']*100:4.1f}% pwr_cap={t['power_cap_fraction']*100:5.1f}% drift={t['drift_flag']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

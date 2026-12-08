"""Offline fail-closed audit & summary builder for Route B (#22).

Aggregates all Route B cloud GPU measurements under ``results/v2_paper/route_b/``:
  * Exp 1A: 30-cell L4 + A100 3-mode Profiler decoupling (eager / compile_no_cg / cg_default)
  * Exp 1B: T4 M2 1 Hz telemetry asymmetric SM-clock throttling + L4 M1 dual-resident trap
  * Exp 1C: L4 M2 config_match + L4 M1 bf16/fp16 visible-hash & token-F1 parity
  * Exp 2A/2B/2C: L4 & A100 Scale Ladder (1.7B/8B/14B), 3-Paradigm 8B (0.6B/EAGLE-3/N-gram),
                  and Cross-Family Transfer (Llama-3.1-8B + 1B), with 1000-resample paired
                  prompt bootstrap 95% CIs and offline strict normalized NQ-Open EM
  * Exp 3A/3B: L4 & A100 live vLLM static concurrency knee (B=1..32) and Poisson mixed-arrival
               continuous batching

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

ROOT = Path(__file__).resolve().parent.parent
RB_DIR = ROOT / "results" / "v2_paper" / "route_b"
OUT_JSON = RB_DIR / "route_b_audit.json"
DEFAULT_NQ_PARQUET = Path.home() / ".cache" / "specdecode-paper" / "inputs" / "cache" / "nq_open-validation.parquet"
SPLITS_PATH = ROOT / "results" / "v2_paper" / "splits.json"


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
        cpr = sum(s["raw_tokens"] for _, s in pairs) / max(1, sum(s["rounds"] for _, s in pairs))
        vis_match = sum(1 for a, s in pairs if a["visible_sha256"] == s["visible_sha256"])
        norm_match = sum(1 for a, s in pairs if a["normalized_visible_sha256"] == s["normalized_visible_sha256"])
        entry: Dict[str, Any] = {
            "pairs": len(pairs),
            **ci,
            "ar_total_s": round(sum(ar_t), 3),
            "spec_total_s": round(sum(sp_t), 3),
            "ar_p95_ms": round(ap95 * 1000.0, 2),
            "spec_p95_ms": round(sp95 * 1000.0, 2),
            "p95_ratio": round(sp95 / max(1e-9, ap95), 4),
            "mean_commits_per_round": round(cpr, 3),
            "visible_exact_match": vis_match,
            "normalized_exact_match": norm_match,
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
                "idle_bubble_fraction": r["profiled_decode"]["gpu_idle_bubble_fraction"],
                "cpu_launch_calls_per_step": r["profiled_decode"]["cpu_launch_calls_per_step"],
                "u_bw_ar": r["unprofiled"]["u_bw_ar"],
            }
            for r in rows
        ]

    # 2. Exp 1B & 1C
    p1bc = _load_jsonl(RB_DIR / "p1bc_l4_controls_interleave/results.jsonl")
    dtype_parity = [r for r in p1bc if r.get("record") == "dtype_parity_summary"]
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
    t4_comp = {r["arm"]: r["telemetry"] for r in t4_rep3 if r.get("record") == "complete"}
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

    # 4. Exp 3A & 3B: Concurrency (L4 + A100)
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

    return {
        "schema": "route-b-audit/v1",
        "issue": 22,
        "protocol": "paper/protocol_v2.md",
        "exp1a_profiler_30cells": prof_cells,
        "exp1b_t4_m2_rep3": {"suites": t4_summary, "telemetry_by_arm": t4_comp},
        "exp1c_l4_controls": {"config_match_m2": config_match, "dtype_parity_m1": dtype_parity},
        "exp2_scale_paradigm_family": matrix,
        "exp3_live_concurrency": concurrency,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    audit = build_audit()
    text = json.dumps(audit, indent=2) + "\n"
    if args.check:
        if not OUT_JSON.is_file() or OUT_JSON.read_text(encoding="utf-8") != text:
            print("FAIL: route_b_audit.json is out of sync; run --write", file=sys.stderr)
            return 1
        print("OK: route_b_audit.json verified.")
        return 0
    if args.write:
        OUT_JSON.write_text(text, encoding="utf-8")
        print(f"Wrote {OUT_JSON} ({len(text)} bytes)")
    # Print NQ-Open EM audit across all 10 Route B cells!
    print("\n=== Route B NQ-Open Strict Normalized EM Audit ===")
    for cell, suites in audit["exp2_scale_paradigm_family"].items():
        nq = suites.get("nq_open", {})
        em = nq.get("nq_em")
        print(f"  {cell:24s}: speedup={nq.get('speedup'):.3f}x [{nq.get('ci_lo'):.3f}, {nq.get('ci_hi'):.3f}] | vis={nq.get('visible_exact_match')}/100 | EM={em}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

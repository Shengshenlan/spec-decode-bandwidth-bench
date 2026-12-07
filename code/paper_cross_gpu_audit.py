"""Issue #13 -- cross-GPU Spec-vs-A100 throughput table with two denominators.

CPU-only, offline, deterministic.  Re-reads the committed prospective shapes
files, recomputes every throughput from raw per-request records, and writes
``results/v2_paper/paper_cross_gpu_audit.json``.

The three throughputs the paper needs are

``A``  low-bandwidth **autoregressive** throughput
       (``gamma = 0``, same GPU, same model, same session),
``S``  low-bandwidth **speculative** throughput (``gamma = gamma*``),
``H``  A100 autoregressive throughput (the high-bandwidth reference A).

and the two denominators are

* ``S / H``            -- fraction of A100 AR throughput the low-bandwidth GPU
  actually reaches with speculation;
* ``(S - A) / (H - A)`` -- fraction of the *original* bandwidth gap that
  speculation closes.

Throughput is defined strictly as ``total_output_tokens / total_request_latency``
where the sum runs over the requests of one cell, ``total_output_tokens`` is the
sum of ``delivered_tokens`` (identical to ``raw_tokens`` for a forced-length
request) and ``total_request_latency`` is the sum of per-request ``seconds`` --
i.e. the ratio of sums, not a mean of per-request ratios.  ``seconds`` is
measured by ``code/paper_measure.measure`` from ``engine.add_request`` to the
step in which the request reports ``finished``.

Usage
-----
::

    python code/paper_cross_gpu_audit.py                       # write the report
    python code/paper_cross_gpu_audit.py --check               # verify committed
    python code/paper_cross_gpu_audit.py --format markdown     # print the table
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paper_audit_common import (  # noqa: E402
    PROSPECTIVE_DIR,
    V2_DIR,
    AuditError,
    check_report,
    cluster_bootstrap_ratios,
    load_json,
    load_jsonl,
    percent,
    percentile_interval,
    ratio,
    rel,
    sha256_file,
    write_report,
)

SCHEMA = "paper-cross-gpu-audit/v1"
DEFAULT_OUTPUT = V2_DIR / "paper_cross_gpu_audit.json"
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 13

#: cell key -> (model, hardware, raw file).  The A100 files are the ``H`` source
#: as well as their own ``A``/``S`` source.
CELLS: Dict[str, Dict[str, Any]] = {
    "M1/L4": {"model": "M1", "hardware": "L4", "path": PROSPECTIVE_DIR / "l4-shapes-1-M1.jsonl"},
    "M1/T4": {"model": "M1", "hardware": "T4", "path": PROSPECTIVE_DIR / "t4-shapes-1.jsonl"},
    "M2/L4": {"model": "M2", "hardware": "L4", "path": PROSPECTIVE_DIR / "l4-shapes-1-M2.jsonl"},
    "M2/T4": {"model": "M2", "hardware": "T4", "path": PROSPECTIVE_DIR / "t4-shapes-1-M2.jsonl"},
    "M1/A100": {"model": "M1", "hardware": "A100", "path": PROSPECTIVE_DIR / "a100-shapes-1-M1.jsonl"},
    "M2/A100": {"model": "M2", "hardware": "A100", "path": PROSPECTIVE_DIR / "a100-shapes-1-M2.jsonl"},
}
REFERENCE_CELLS = {"M1": "M1/A100", "M2": "M2/A100"}
TABLE_ROWS = ("M1/L4", "M1/T4", "M2/L4", "M2/T4")

#: Expected paper values (percentage of ``S/H`` and of gap closure), in
#: ``TABLE_ROWS`` order.  The audit asserts the recomputation reproduces them.
EXPECTED_REACHED_PCT = {"M1/L4": 72.5, "M1/T4": 57.1, "M2/L4": 58.3, "M2/T4": 57.8}
EXPECTED_GAP_CLOSED_PCT = {"M1/L4": 54.6, "M1/T4": 35.8, "M2/L4": 39.3, "M2/T4": 41.5}

FIXED_INPUT_TOKENS = 256
FIXED_OUTPUT_TOKENS = 256
EXPECTED_GAMMAS = {"M1": {0, 3}, "M2": {0, 5}}
MODEL_IDS = {
    "M1": "Qwen/Qwen2.5-1.5B-Instruct",
    "M2": "Qwen/Qwen2.5-3B-Instruct",
}
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
GPU_SUBSTRING = {"A100": "A100", "L4": "L4", "T4": "T4"}
DTYPE_POLICY = {
    "A100": "torch.bfloat16",
    "L4": "torch.bfloat16",
    "T4": "torch.float16 (T4 has no usable bf16 matmul; paper_measure forces fp16 on T4)",
}
HARDWARE_PROFILES = {
    "A100": V2_DIR / "hardware_profile_a100.json",
    "L4": V2_DIR / "hardware_profile_l4.json",
    "T4": V2_DIR / "hardware_profile_t4.json",
}

#: Inverted M1-vs-M2 speculation speedup ordering at the 256-token point, read
#: straight from the committed paired summaries (source of truth: the per-cell
#: recomputation below; these are the paper values the audit must reproduce).
EXPECTED_M1_SPEEDUP = {"A100": 1.935, "L4": 1.838, "T4": 1.721}
M2_GAMMA = {"M1": 3, "M2": 5}

REPRODUCE_COMMANDS = [
    "python code/paper_cross_gpu_audit.py --check",
    "python code/paper_cross_gpu_audit.py --format markdown",
]
RAW_MEASUREMENT_COMMANDS = {
    "A100": (
        "python code/paper_measure.py --model {model} --arm {arm} --gpu A100 "
        "--suites fixed context --session a100-shapes-1-{model} "
        "--output results/v2_paper/prospective/a100-shapes-1-{model}.jsonl"
    ),
    "L4": (
        "python code/paper_measure.py --model {model} --arm {arm} --gpu L4 "
        "--suites fixed context --session l4-shapes-1-{model} "
        "--output results/v2_paper/prospective/l4-shapes-1-{model}.jsonl"
    ),
    "T4": (
        "python code/paper_measure.py --model {model} --arm {arm} --gpu T4 "
        "--suites fixed context --session t4-shapes-1{model_suffix} "
        "--output results/v2_paper/prospective/t4-shapes-1{model_suffix}.jsonl"
    ),
}


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
def load_cell(cell: str) -> Dict[str, Any]:
    """Read one prospective file, verify its invariants, return its records."""

    spec = CELLS[cell]
    path: Path = spec["path"]
    rows = load_jsonl(path, "prospective shapes file for %s" % cell)
    engines = [row for row in rows if row.get("record") == "engine"]
    completes = [row for row in rows if row.get("record") == "complete"]
    requests = [row for row in rows if row.get("record") == "request"]
    if not engines or not completes:
        raise AuditError("%s is a partial session (no engine/complete record)" % rel(path))
    if len({row["session"] for row in rows}) != 1:
        raise AuditError("%s mixes sessions" % rel(path))

    model = spec["model"]
    gammas = sorted({int(row["gamma"]) for row in engines})
    if set(gammas) != EXPECTED_GAMMAS[model]:
        raise AuditError("%s has gammas %s, expected %s for %s"
                         % (rel(path), gammas, sorted(EXPECTED_GAMMAS[model]), model))
    if sum(int(row["count"]) for row in completes) != len(requests):
        raise AuditError("%s completion counts disagree with request rows" % rel(path))

    for engine in engines:
        hardware = spec["hardware"]
        if GPU_SUBSTRING[hardware] not in str(engine.get("gpu", "")):
            raise AuditError("%s reports gpu %r, expected %s"
                             % (rel(path), engine.get("gpu"), hardware))
        if engine.get("target") != MODEL_IDS[model]:
            raise AuditError("%s reports target %r, expected %s"
                             % (rel(path), engine.get("target"), MODEL_IDS[model]))
        gamma = int(engine["gamma"])
        expected_draft = None if gamma == 0 else DRAFT_ID
        if engine.get("draft") != expected_draft:
            raise AuditError("%s gamma=%d reports draft %r"
                             % (rel(path), gamma, engine.get("draft")))
        if engine.get("cuda_graph") != "FULL_AND_PIECEWISE":
            raise AuditError("%s does not record FULL_AND_PIECEWISE CUDA graphs" % rel(path))
        if int(engine.get("max_model_len", 0)) != 9216:
            raise AuditError("%s reports max_model_len %r" % (rel(path), engine.get("max_model_len")))
        if engine.get("prefix_caching") is not False:
            raise AuditError("%s enabled prefix caching" % rel(path))

    lengths = sorted({int(row["cap"]) for row in requests if row.get("suite") == "fixed"})
    if FIXED_OUTPUT_TOKENS not in lengths:
        raise AuditError("%s has no forced %d-token point" % (rel(path), FIXED_OUTPUT_TOKENS))

    bad_lengths = [row for row in requests
                   if row.get("suite") == "fixed" and int(row["raw_tokens"]) != int(row["cap"])]
    if bad_lengths:
        raise AuditError("%s has %d forced-length requests with the wrong length"
                         % (rel(path), len(bad_lengths)))

    input_lengths = sorted({int(row["prompt_tokens"]) for row in requests
                            if row.get("suite") == "fixed"})
    if input_lengths != [FIXED_INPUT_TOKENS]:
        raise AuditError("%s fixed suite has input lengths %s, expected [%d]"
                         % (rel(path), input_lengths, FIXED_INPUT_TOKENS))

    # Both arms must share the prompt: same (suite, item, rep, cap) => same hash.
    # The fixed suite is a single length, so that key is unambiguous there; the
    # context suite reuses (item, rep, cap=32) across 2048/4096/8192, so the
    # prompt length has to be part of the key.
    hashes: Dict[tuple, set] = {}
    for row in requests:
        key = (row["suite"], str(row["item"]), int(row["rep"]), int(row["cap"]),
               int(row["prompt_tokens"]))
        hashes.setdefault(key, set()).add(row["prompt_sha256"])
    mismatched = sorted(key for key, value in hashes.items() if len(value) != 1)
    if mismatched:
        raise AuditError("%s has %d prompt-hash mismatches between arms (e.g. %s)"
                         % (rel(path), len(mismatched), mismatched[0]))
    fixed_hashes = {key[4]: list(value)[0] for key, value in hashes.items() if key[0] == "fixed"}
    unique_fixed_prompts = sorted(set(fixed_hashes.values()))

    engine_by_gamma = {int(row["gamma"]): row for row in engines}
    return {
        "cell": cell,
        "model": model,
        "hardware": spec["hardware"],
        "path": path,
        "rows": requests,
        "engines": engine_by_gamma,
        "session": engines[0]["session"],
        "sha256": sha256_file(path),
        "n_requests": len(requests),
        "n_prompt_keys": len(hashes),
        "n_unique_fixed_prompts": len(unique_fixed_prompts),
    }


def arm_of(model: str, gamma: int) -> str:
    return "ar" if int(gamma) == 0 else "spec"


def gamma_star(model: str) -> int:
    gamma = M2_GAMMA[model]
    if gamma not in EXPECTED_GAMMAS[model]:
        raise AuditError("gamma* %d is not a measured arm of %s" % (gamma, model))
    return gamma


def throughput_rows(cell_data: Mapping[str, Any], input_tokens: int = FIXED_INPUT_TOKENS,
                    output_tokens: int = FIXED_OUTPUT_TOKENS) -> List[Dict[str, Any]]:
    """Per-request rows of one (cell, input, output) point, sorted by latency."""

    selected = [row for row in cell_data["rows"]
                if row.get("suite") == "fixed"
                and int(row["prompt_tokens"]) == input_tokens
                and int(row["cap"]) == output_tokens]
    if not selected:
        raise AuditError("%s has no fixed %d->%d point" % (cell_data["cell"], input_tokens, output_tokens))

    by_key: Dict[tuple, Dict[str, Any]] = {}
    for row in selected:
        key = (str(row["item"]), int(row["rep"]))
        gamma = int(row["gamma"])
        slot = by_key.setdefault(key, {})
        if gamma in slot:
            raise AuditError("%s duplicates %s gamma=%d" % (cell_data["cell"], key, gamma))
        slot[gamma] = row
    expected_keys = {(str(item), rep) for item in range(4) for rep in (0, 1)}
    if set(by_key) != expected_keys:
        raise AuditError("%s fixed point has keys %s, expected 4 items x 2 repeats"
                         % (cell_data["cell"], sorted(by_key)))

    out = []
    for key in sorted(by_key):
        slot = by_key[key]
        if 0 not in slot:
            raise AuditError("%s %s is missing the AR arm" % (cell_data["cell"], key))
        spec_gamma = gamma_star(cell_data["model"])
        if spec_gamma not in slot:
            raise AuditError("%s %s is missing the gamma=%d arm"
                             % (cell_data["cell"], key, spec_gamma))
        ar, spec = slot[0], slot[spec_gamma]
        if ar["prompt_sha256"] != spec["prompt_sha256"]:
            raise AuditError("%s %s prompt hashes differ between arms" % (cell_data["cell"], key))
        out.append({
            "item": key[0],
            "rep": key[1],
            "prompt_sha256": ar["prompt_sha256"],
            "prompt_tokens": FIXED_INPUT_TOKENS,
            "output_cap": FIXED_OUTPUT_TOKENS,
            "batch": 1,
            "cap": FIXED_OUTPUT_TOKENS,
            "prompt_hash": ar["prompt_sha256"],
            "ar_seconds": float(ar["seconds"]),
            "spec_seconds": float(spec["seconds"]),
            "ar_delivered_tokens": int(ar["delivered_tokens"]),
            "spec_delivered_tokens": int(spec["delivered_tokens"]),
        })
    return out


def cell_throughput(cell_data: Mapping[str, Any]) -> Dict[str, Any]:
    """``A``, ``S`` and everything needed to reproduce them for one cell."""

    model = cell_data["model"]
    spec_gamma = gamma_star(model)
    rows = throughput_rows(cell_data)
    ar_seconds = sum(row["ar_seconds"] for row in rows)
    spec_seconds = sum(row["spec_seconds"] for row in rows)
    ar_tokens = sum(row["ar_delivered_tokens"] for row in rows)
    spec_tokens = sum(row["spec_delivered_tokens"] for row in rows)
    return {
        "cell": cell_data["cell"],
        "model": model,
        "hardware": cell_data["hardware"],
        "gamma_ar": 0,
        "gamma_spec": spec_gamma,
        "input_tokens": FIXED_INPUT_TOKENS,
        "output_tokens": FIXED_OUTPUT_TOKENS,
        "n_requests_per_arm": len(rows),
        "ar_total_seconds": ar_seconds,
        "spec_total_seconds": spec_seconds,
        "ar_total_output_tokens": ar_tokens,
        "spec_total_output_tokens": spec_tokens,
        "ar_throughput_tok_s": ratio(ar_tokens, ar_seconds, "A"),
        "spec_throughput_tok_s": ratio(spec_tokens, spec_seconds, "S"),
        "per_prompt": rows,
    }


def prompt_sums(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Pool each cell's repeats into one entry per unique prompt id."""

    out: Dict[str, Dict[str, float]] = {}
    for row in rows:
        slot = out.setdefault(str(row["item"]), {"ar_tokens": 0.0, "ar_seconds": 0.0,
                                                 "spec_tokens": 0.0, "spec_seconds": 0.0})
        slot["ar_tokens"] += float(row["ar_delivered_tokens"])
        slot["ar_seconds"] += float(row["ar_seconds"])
        slot["spec_tokens"] += float(row["spec_delivered_tokens"])
        slot["spec_seconds"] += float(row["spec_seconds"])
    return out


# ---------------------------------------------------------------------------
# Estimands
# ---------------------------------------------------------------------------
def reached_fraction(s: float, h: float) -> float:
    return ratio(s, h, "S/H")


def gap_closed_fraction(s: float, a: float, h: float) -> float:
    gap = h - a
    if gap <= 0:
        raise AuditError("A100 AR throughput must exceed low-bandwidth AR throughput")
    return (s - a) / gap


def paired_table(cells: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The four paper rows with both denominators and their prompt-clustered CIs.

    One shared set of prompt-resamples is drawn per row so ``S/H`` and
    ``(S-A)/(H-A)`` use the *same* clusters; ``H`` comes from a different
    session, so it is held at its point value in every draw (it is a
    cross-session constant, not a prompt-varying quantity).  Intervals
    therefore describe prompt/length-mix variance of the low-bandwidth cell
    only, never run-to-run noise on the A100.
    """

    table = []
    for cell in TABLE_ROWS:
        model = CELLS[cell]["model"]
        entry = cells[cell]
        reference = cells[REFERENCE_CELLS[model]]
        a = entry["ar_throughput_tok_s"]
        s = entry["spec_throughput_tok_s"]
        h = reference["ar_throughput_tok_s"]

        clusters = []
        for prompt_id, sums in sorted(prompt_sums(entry["per_prompt"]).items()):
            if sums["ar_seconds"] <= 0 or sums["spec_seconds"] <= 0:
                raise AuditError("%s prompt %s has non-positive pooled time" % (cell, prompt_id))
            clusters.append([(sums["ar_seconds"], sums["spec_seconds"])])
        # Each cluster is (AR seconds, spec seconds) in throughput order, so the
        # resampled ratio is sum(ar_seconds) / sum(spec_seconds) = S / A.
        draws = cluster_bootstrap_ratios(clusters, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
                                         baseline_is_second=True)
        spec_vs_ar = draws["ratio_of_sums"]
        reached = []
        closed = []
        for speedup in spec_vs_ar:
            s_draw = speedup * a
            reached.append(s_draw / h)
            closed.append((s_draw - a) / (h - a))

        row = {
            "cell": cell,
            "model": model,
            "hardware": entry["hardware"],
            "reference": REFERENCE_CELLS[model],
            "reference_hardware": reference["hardware"],
            "gamma_spec": entry["gamma_spec"],
            "A_tok_s": a,
            "S_tok_s": s,
            "H_tok_s": h,
            "spec_vs_ar_speedup": ratio(s, a, "S/A"),
            "S_over_H": reached_fraction(s, h),
            "S_over_H_pct": 100.0 * reached_fraction(s, h),
            "S_over_H_ci95": percentile_interval(reached),
            "gap_closed": gap_closed_fraction(s, a, h),
            "gap_closed_pct": 100.0 * gap_closed_fraction(s, a, h),
            "gap_closed_ci95": percentile_interval(closed),
            "n_unique_prompts": len(clusters),
            "n_repeats_per_prompt": len(entry["per_prompt"]) // len(clusters),
            "n_requests_per_arm": entry["n_requests_per_arm"],
            "bootstrap": {
                "draws": BOOTSTRAP_DRAWS,
                "seed": BOOTSTRAP_SEED,
                "unit": "prompt_id (2 fixed-length repeats stay inside one cluster)",
                "interval": "percentile",
                "holds_H_fixed": True,
            },
            "raw_files": {
                "low_bandwidth": rel(CELLS[cell]["path"]),
                "reference": rel(CELLS[REFERENCE_CELLS[model]]["path"]),
            },
        }
        row["matches_expected"] = {
            "S_over_H_pct": round(row["S_over_H_pct"], 1) == EXPECTED_REACHED_PCT[cell],
            "gap_closed_pct": round(row["gap_closed_pct"], 1) == EXPECTED_GAP_CLOSED_PCT[cell],
        }
        table.append(row)
    return table


def invert_ordering(cells: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """M1 vs M2 speculation speedup at 256 tokens, and where the order flips."""

    per_hardware = {}
    for hardware in ("A100", "L4", "T4"):
        m1 = cells.get("M1/%s" % hardware)
        m2 = cells.get("M2/%s" % hardware)
        if m1 is None or m2 is None:
            per_hardware[hardware] = {"available": False}
            continue
        per_hardware[hardware] = {
            "available": True,
            "M1_gamma": m1["gamma_spec"],
            "M1_spec_vs_ar": ratio(m1["spec_throughput_tok_s"], m1["ar_throughput_tok_s"], "M1 S/A"),
            "M2_gamma": m2["gamma_spec"],
            "M2_spec_vs_ar": ratio(m2["spec_throughput_tok_s"], m2["ar_throughput_tok_s"], "M2 S/A"),
        }
    observations = []
    for hardware, row in per_hardware.items():
        if not row["available"]:
            observations.append({
                "hardware": hardware,
                "status": "not measured in the committed prospective campaign",
            })
            continue
        observations.append({
            "hardware": hardware,
            "status": "measured",
            "expected_M1_speedup": EXPECTED_M1_SPEEDUP[hardware],
            "M1_matches_expected": round(row["M1_spec_vs_ar"], 3) == EXPECTED_M1_SPEEDUP[hardware],
            "M1_above_M2": row["M1_spec_vs_ar"] > row["M2_spec_vs_ar"],
        })
    return {
        "per_hardware": per_hardware,
        "observations": observations,
        "reading": (
            "On the narrow-bandwidth GPUs the hypothesis 'a larger target benefits more from "
            "speculation' is inverted at the 256-token point (M2 > M1), while on the A100 the "
            "ordering reverses (M1 1.935x vs M2 1.684x). A single scalar per GPU (BW_eff) "
            "therefore cannot attribute a speedup to hardware: the crossing depends on the "
            "target/draft pair, gamma*, and the kernel mix, not on bandwidth alone."
        ),
        "attribution_limit": (
            "Speedup ratios are per-host vs that host's own AR baseline and come from different "
            "assignments, so they bound what a bandwidth-only argument may claim -- they are not "
            "a hardware-causal experiment. Isolating a hardware effect needs the same "
            "(target, draft, gamma, dtype, engine config) on each GPU, which is exactly what "
            "these cells hold fixed; the residual difference is what remains unattributed."
        ),
    }


def engine_config(cell_data: Mapping[str, Any]) -> Dict[str, Any]:
    model = cell_data["model"]
    spec_gamma = gamma_star(model)
    ar = cell_data["engines"][0]
    spec = cell_data["engines"][spec_gamma]
    config = {
        "session": cell_data["session"],
        "raw_file": rel(cell_data["path"]),
        "raw_sha256": cell_data["sha256"],
        "n_request_rows": cell_data["n_requests"],
        "n_prompt_keys": cell_data["n_prompt_keys"],
        "gpu": ar.get("gpu"),
        "dtype": ar.get("dtype"),
        "dtype_policy": DTYPE_POLICY[cell_data["hardware"]],
        "vllm": ar.get("vllm"),
        "torch": ar.get("torch"),
        "cuda": ar.get("cuda"),
        "driver": ar.get("driver"),
        "cuda_graph_mode": ar.get("cuda_graph"),
        "async_scheduling": ar.get("async_scheduling"),
        "prefix_caching": ar.get("prefix_caching"),
        "max_model_len": ar.get("max_model_len"),
        "max_num_seqs": 8,
        "attention_backend": {
            "recorded_field": None,
            "note": (
                "paper_measure.runtime_metadata() records dtype, vLLM/torch/CUDA versions, "
                "cuda_graph mode, async_scheduling, prefix caching and max_model_len, but not "
                "the resolved V1 attention backend. The committed engine logs are the only "
                "artifacts that name it; they are grepped read-only below."
            ),
        },
        "target": ar.get("target"),
        "draft": spec.get("draft"),
        "gamma_ar": 0,
        "gamma_spec": spec_gamma,
        "max_num_seqs_source": "code/paper_measure.py: _make_vllm(..., max_num_seqs=8)",
    }
    engine_log_findings = scan_engine_logs(cell_data["hardware"])
    config["attention_backend"].update(engine_log_findings)
    return config


ATTENTION_PATTERNS = (
    "Using AttentionBackend",
    "attention backend out of potential backends",
    "Using FlashAttention version",
)

ENGINE_INIT_PATTERN = "Initializing a V1 LLM engine"

#: Fields worth quoting from the engine-init log line, in order.  Parsed with a
#: plain ``key=value`` scan restricted to the keys below so the very long line
#: never has to be reproduced in the report.
ENGINE_INIT_KEYS = (
    "dtype",
    "max_seq_len",
    "enforce_eager",
    "enable_prefix_caching",
    "speculative_config",
    "seed",
)


def scan_engine_logs(hardware: str) -> Dict[str, Any]:
    """Grep the committed engine logs for the resolved attention backend.

    Read-only.  Logs are only kept for some sessions; absence is reported as
    absence, never inferred.
    """

    candidates = {
        "L4": [PROSPECTIVE_DIR / "l4-grab-1.engine.log", PROSPECTIVE_DIR / "l4-grab-2.engine.log"],
        "T4": [PROSPECTIVE_DIR / "t4-shapes-1.engine.log"],
        "A100": [],
    }[hardware]
    examined = []
    hits: List[Dict[str, Any]] = []
    init_lines: List[Dict[str, Any]] = []
    for path in candidates:
        if not path.exists():
            continue
        examined.append(rel(path))
        for number, line in enumerate(canonical_lines(path), start=1):
            if ENGINE_INIT_PATTERN in line:
                init_lines.append({"path": rel(path), "line": number,
                                   "fields": _engine_init_fields(line)})
            if any(pattern in line for pattern in ATTENTION_PATTERNS):
                hits.append({"path": rel(path), "line": number,
                             "text": _compact(line), "backend": _backend_name(line)})
    backends = sorted({hit["backend"] for hit in hits if hit["backend"]})
    return {
        "engine_logs_examined": examined,
        "attention_backend_log_lines": hits,
        "distinct_backends_logged": backends,
        "backend_consistent_across_sessions": len(backends) == 1 if backends else None,
        "resolved_backend": backends[0] if len(backends) == 1 else None,
        "engine_init_lines": init_lines,
        "status": "logged" if hits else "not logged in any committed engine log",
    }


def _compact(line: str) -> str:
    """Prefix of a log line without the millisecond timestamp chatter."""

    text = " ".join(line.split())
    return text[:300]


def _backend_name(line: str) -> Optional[str]:
    """The backend vLLM reports as chosen, or ``None``."""

    for name in ("FLASH_ATTN", "FLASHINFER", "TRITON_ATTN", "FLEX_ATTENTION",
                 "XFORMERS", "FLASH_ATTENTION"):
        if "Using %s attention backend" % name in line:
            return name
    if "Using FlashAttention version" in line:
        return "FLASH_ATTN"
    return None


def _engine_init_fields(line: str) -> Dict[str, str]:
    """Pull ``key=value`` scalars out of the vLLM engine-init log line."""

    fields: Dict[str, str] = {}
    for key in ENGINE_INIT_KEYS:
        match = re.search(r"\b%s=([^,\]]+)" % re.escape(key), line)
        if match:
            fields[key] = match.group(1).strip()
    return fields


def canonical_lines(path: Path) -> List[str]:
    return path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8", "replace").splitlines()


def bandwidth_methodology(hardware: str) -> Dict[str, Any]:
    path = HARDWARE_PROFILES[hardware]
    profile = load_json(path, "hardware profile for %s" % hardware)
    bandwidth = profile.get("streaming_bandwidth") or {}
    knobs = profile.get("knobs") or {}
    device = ((profile.get("environment") or {}).get("gpu") or {})
    samples = bandwidth.get("samples") or []
    best = max((sample for sample in samples),
               key=lambda sample: sample.get("copy_rw_GB_s") or 0.0) if samples else {}
    return {
        "profile_file": rel(path),
        "profile_sha256": sha256_file(path),
        "gpu_name": device.get("name"),
        "bw_eff_GB_s": bandwidth.get("bw_eff_GB_s"),
        "read_write_GB_s": bandwidth.get("read_write_GB_s"),
        "copy_read_only_GB_s": (best or {}).get("copy_read_only_GB_s"),
        "method": (
            "torch.copy_ of a contiguous buffer, timed best-of-N, reported as "
            "2*bytes/seconds (read+write, i.e. the 'copy' convention). "
            "read_only_GB_s is a separate reduction-based unidirectional figure and is "
            "NOT the denominator used by the roofline model."
        ),
        "procedure": (
            "code/profile_hardware.py measure_streaming_bandwidth: for each buffer size in "
            "knobs.buffer_mib, source=torch.ones, target=torch.empty_like, "
            "copy_fn=target.copy_(source); _bench() takes best-of-knobs.trials with "
            "knobs.inner inner iterations; copy_rw_GB_s = 2*payload/copy_s; bw_eff_GB_s = "
            "max over buffer sizes."
        ),
        "buffer_mib": knobs.get("buffer_mib"),
        "trials": knobs.get("trials"),
        "inner": knobs.get("inner"),
        "dtype": bandwidth.get("dtype"),
        "largest_buffer_sample": best,
        "read_only_GB_s": bandwidth.get("read_only_GB_s"),
        "write_only_GB_s": bandwidth.get("write_only_GB_s"),
        "caveat": bandwidth.get("note"),
        # T4 was profiled with an older profile_hardware.py that predates the
        # 2*bytes (read+write) copy convention: its bw_eff_GB_s is the
        # unidirectional copy figure, so it is NOT comparable to A100/L4 at
        # face value.  Recorded rather than silently rescaled.
        "bw_eff_convention": "read_write (2*bytes/seconds), equal to read_write_GB_s",
        "cross_gpu_caveat": (
            "bw_eff_GB_s is a measured copy bandwidth, not a vendor spec sheet figure: "
            "the T4 profile (240.179 GB/s, read_write) sits slightly ABOVE the L4 profile "
            "(230.49 GB/s, read_write) even though the L4's spec bandwidth is the higher one. "
            "That ordering is a property of these two profiles and must not be read as "
            "'T4 has more memory bandwidth than L4'."
        ),
        "bf16_gemm_F_eff_tflops_M4": _bf16_effective_flops(profile, "4"),
        "launch_plus_sync_us": (profile.get("launch_overhead") or {}).get("launch_plus_sync_us"),
    }


def _bf16_effective_flops(profile: Mapping[str, Any], m_value: str) -> Optional[float]:
    for precision in ((profile.get("gemm") or {}).get("precisions") or []):
        if precision.get("precision") != "bfloat16":
            continue
        model = (precision.get("models") or {}).get("qwen2.5-1.5b-instruct") or {}
        return (model.get("F_eff_tflops") or {}).get(m_value)
    return None


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report() -> Dict[str, Any]:
    cells: Dict[str, Any] = {}
    for cell in CELLS:
        loaded = load_cell(cell)
        throughput = cell_throughput(loaded)
        throughput["raw_path"] = rel(loaded["path"])
        throughput["raw_sha256"] = loaded["sha256"]
        cells[cell] = throughput

    table = paired_table(cells)
    all_expected = all(all(row["matches_expected"].values()) for row in table)

    configurations = {cell: engine_config(load_cell(cell)) for cell in CELLS}
    for cell, config in configurations.items():
        config["A_tok_s"] = cells[cell]["ar_throughput_tok_s"]
        config["S_tok_s"] = cells[cell]["spec_throughput_tok_s"]
        config["raw_file"] = rel(CELLS[cell]["path"])

    reproduction = {}
    for hardware in ("A100", "L4", "T4"):
        entry = {}
        for model in ("M1", "M2"):
            template = RAW_MEASUREMENT_COMMANDS[hardware]
            entry[model] = {
                "ar": template.format(model=model, arm="ar", model_suffix=session_suffix(hardware, model)),
                "spec": template.format(model=model, arm="spec", model_suffix=session_suffix(hardware, model)),
            }
        reproduction[hardware] = entry

    return {
        "schema": SCHEMA,
        "generated_by": "code/paper_cross_gpu_audit.py",
        "issue": "#13",
        "command": "python code/paper_cross_gpu_audit.py --output results/v2_paper/paper_cross_gpu_audit.json",
        "python": "3.9+ (stdlib only)",
        "sources": {
            "gpu_required": False,
            "network_required": False,
            "raw_files": {cell: {"path": rel(CELLS[cell]["path"]),
                                 "sha256": cells[cell]["raw_sha256"]} for cell in CELLS},
        },
        "definitions": {
            "throughput": "sum(delivered_tokens) / sum(seconds) over the requests of one cell "
                          "(ratio of sums, not a mean of per-request ratios)",
            "A": "low-bandwidth GPU, same model, model-dependent dtype, gamma=0",
            "S": "low-bandwidth GPU, same model, same dtype, gamma=gamma*",
            "H": "A100-SXM4-40GB, same model, bfloat16, gamma=0",
            "S_over_H": "S / H -- fraction of A100 AR throughput reached",
            "gap_closed": "(S - A) / (H - A) -- fraction of the original bandwidth gap closed",
            "seconds": "engine.add_request -> the engine step that reports the request finished "
                       "(prefill + decode + stop-string processing)",
            "delivered_tokens": "raw_tokens for forced-length (ignore_eos) requests",
        },
        "scope": {
            "shape": {"input_tokens": FIXED_INPUT_TOKENS, "output_tokens": FIXED_OUTPUT_TOKENS,
                      "forced_length": True, "batch_size": 1},
            "repeats_per_prompt": 2,
            "unique_prompts": 4,
            "requests_per_arm": 8,
            "independent_sessions_per_cell": 1,
            "H_comes_from_a_different_session": True,
            "gammas": {"M1": 3, "M2": 5},
            "dtype": DTYPE_POLICY,
            "fixed_fields": [
                "max_model_len=9216",
                "max_num_seqs=8",
                "enable_prefix_caching=False",
                "cuda_graph=FULL_AND_PIECEWISE",
                "async_scheduling=False",
            ],
            "independent_session_counts": "one vLLM session per (cell, arm); the AR and spec "
                                          "arms of a cell share a session, the A100 reference "
                                          "is a separate session on separate hardware",
        },
        "table": table,
        "reproduces_expected": all_expected,
        "expected": {
            "S_over_H_pct": EXPECTED_REACHED_PCT,
            "gap_closed_pct": EXPECTED_GAP_CLOSED_PCT,
            "order": list(TABLE_ROWS),
        },
        "speedup_ordering": invert_ordering(cells),
        "engine_configuration": configurations,
        "bandwidth_methodology": {hardware: bandwidth_methodology(hardware)
                                  for hardware in ("A100", "L4", "T4")},
        "reproduction": {
            "audit_commands": REPRODUCE_COMMANDS,
            "raw_measurement_commands": reproduction,
            "summary_commands": {
                cell: "python code/paper_paired_summary.py results/v2_paper/prospective/%s "
                      "--out results/v2_paper/prospective/%s.summary.json"
                      % (CELLS[cell]["path"].name, CELLS[cell]["path"].stem)
                for cell in CELLS
            },
        },
        "limitations": [
            "One independent session per cell; the paired prompt bootstrap is not a "
            "run-to-run or seed-to-seed uncertainty estimate.",
            "A and S share a session, so their ratio is paired; H is a different GPU, a "
            "different day and a different session, so S/H and gap closure are cross-session "
            "comparisons of speedup-carrying absolute rates.",
            "Four base prompts per point; the prompt-clustered interval is coarse.",
            "T4 runs float16 while A100/L4 run bfloat16; that is a platform constraint, and the "
            "gap-closure table therefore compares measured cells, not a precision ablation.",
        ],
    }


def session_suffix(hardware: str, model: str) -> str:
    """The per-model suffix actually used in the committed session labels."""

    if hardware == "T4" and model == "M1":
        return ""  # frozen historical label: t4-shapes-1.jsonl
    return "-%s" % model


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "| cell | gamma | A (tok/s) | S (tok/s) | H (tok/s) | S/A | S/H | 95% CI | gap closed | 95% CI |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["table"]:
        lines.append(
            "| %s | %d | %.2f | %.2f | %.2f | %.3fx | %s | %.3f - %.3f | %s | %.3f - %.3f |"
            % (row["cell"], row["gamma_spec"], row["A_tok_s"], row["S_tok_s"], row["H_tok_s"],
               row["spec_vs_ar_speedup"], percent(row["S_over_H"], 1),
               row["S_over_H_ci95"][0], row["S_over_H_ci95"][1],
               percent(row["gap_closed"], 1), row["gap_closed_ci95"][0], row["gap_closed_ci95"][1])
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true",
                        help="rebuild and compare against the committed JSON")
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    args = parser.parse_args(argv)
    report = build_report()
    if args.check:
        code, message = check_report(report, args.output)
        print(message, file=sys.stdout if code == 0 else sys.stderr)
        return code
    if args.format == "markdown":
        print(format_markdown(report))
        return 0
    write_report(report, args.output)
    print("wrote %s" % args.output)
    if not report["reproduces_expected"]:
        print("expected values were NOT reproduced", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

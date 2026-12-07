"""Operator-separated Roofline model + archive re-computation audit (Stage 0).

Zero CCU: pure standard library (Python >= 3.9), no GPU, no network, no
third-party dependency.  Everything below is either (a) a deterministic
re-computation of numbers stored in ``results/`` or (b) a closed-form / numeric
model whose every term is dimensionally explicit.

Subcommands
-----------
``audit``
    Recompute the Stage 0 numbers from the frozen archives
    (``results/paired-benchmark-data.zip``, ``results/weight-bandwidth-results.json``,
    ``results/metric-runs.jsonl.gz``) and write
    ``results/v2_paper/archive_audit.json``.

``splits``
    Freeze the dev / calibration / held-out question lists into
    ``results/v2_paper/splits.json`` (the original 32 questions stay ``dev_only``).

``bounds``
    Print the three dimensionally consistent boundaries of the model plus a
    synthetic calibration/evaluation self-check (no hardware required).

Why the archive audit exists
----------------------------
``code/analyze_holdout.py`` divides ``sum(accepted) / sum(drafted)`` and that
ratio is *not* the conditional acceptance probability ``alpha``: the drafted
denominator also counts every draft token produced after the first rejection.
Plugging that ratio into ``(1 - alpha^(gamma+1)) / (1 - alpha)`` therefore
under-predicts the tokens delivered per verification round.  The audit measures
that bias, replaces the formula by the position-prefix survival model
``S_j = P(A >= j)``, and separates the three "losslessness" levels of native
greedy decoding (answer / visible text / token hash).
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib

import json
import math

import random
import statistics
import sys
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_AUDIT = "archive-audit/v1"
SCHEMA_SPLITS = "splits/v1"

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
V2_DIR = RESULTS / "v2_paper"

#: ``code/gsm8k_holdout.py`` sets ``num_assistant_tokens = 3`` and a constant
#: schedule, i.e. every verification round drafts exactly ``gamma = 3`` tokens
#: (fewer only when the draft hits EOS).
ARCHIVE_GAMMA = 3

#: Seed used by ``code/gsm8k_holdout.py`` for the 32 archived dev questions.
ARCHIVE_DEV_SEED = 20261130

#: v2 seed policy.  Never reuse the archive dev ids as calibration or test data.
V2_BASE_SEED = 20260301


# ---------------------------------------------------------------------------
# small statistics helpers (stdlib only)
# ---------------------------------------------------------------------------


def mean(values: Sequence[float]) -> float:
    """Correctly rounded mean, independent of build and input order.

    ``sum`` on floats is *not* a portable accumulator: CPython 3.12+ switched it
    to compensated (Neumaier) summation while earlier builds and non-generator
    inputs use the plain left-to-right loop, and the two differ in the last
    ``ulp``.  That ulp is visible: it is exactly what separated the committed
    ``archive_audit.json`` (plain loop, ``0.7244218739544216``) from a fresh build
    on 3.12+ (``0.7244218739544214``).  ``math.fsum`` is exactly rounded on every
    build, so every float that reaches a committed JSON goes through it.

    Rounding a report to a fixed number of digits is not enough here: gate
    thresholds and mismatch checks compare the values themselves.
    """
    values = list(values)
    return math.fsum(values) / len(values) if values else float("nan")


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, identical to ``code/analyze_holdout.py``."""
    if not values:
        return float("nan")
    xs = sorted(values)
    rank = (len(xs) - 1) * q
    lo = int(rank)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (rank - lo)


def stdev(values: Sequence[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def coefficient_of_variation(values: Sequence[float]) -> float:
    m = mean(values)
    return stdev(values) / m if m else float("nan")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def fingerprint(obj: object) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _display_path(path: Path, root: Optional[Path]) -> str:
    """Repository-relative path so the committed report is machine independent."""
    if root is None:
        return path.as_posix()
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------------------
# 1. Position-prefix survival model and the Jensen bias
# ---------------------------------------------------------------------------


def geometric_yield(alpha: float, gamma: int) -> float:
    """The formula of ``code/analyze_holdout.py``: ``sum_{k=0..gamma} alpha^k``.

    ``alpha`` is meant to be the *conditional* acceptance probability at a draft
    position.  Feeding ``sum(accepted)/sum(drafted)`` into it is the bug the
    audit quantifies.
    """
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    if abs(1.0 - alpha) < 1e-12:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def _solve_mean_accepted(mean_accepted: float, gamma: int) -> float:
    """Solve ``sum_{j=1..gamma} alpha**j == mean_accepted`` for ``alpha``.

    The left side is strictly increasing on [0, 1] (for gamma >= 1), so the
    bisection below is exact to machine precision.  ``mean_accepted`` is clipped
    into ``[0, gamma]`` which is the range that any real archive can produce.
    """
    if gamma < 1:
        return 0.0
    target = min(max(float(mean_accepted), 0.0), float(gamma))
    if target <= 0.0:
        return 0.0
    if target >= gamma:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if sum(mid ** j for j in range(1, gamma + 1)) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class PrefixSurvival:
    """Per-position conditional acceptance ``p_1..p_gamma`` and its survival curve.

    ``S_j = P(A >= j) = prod_{u<=j} p_u`` with ``S_0 = 1``.  When the draft is
    never cut short by a stop condition, the expected number of tokens committed
    per verification round is exactly ``mu(gamma) = 1 + sum_{j=1..gamma} S_j``:
    the ``+1`` is the target token that always follows the accepted prefix.
    """

    alphas: Tuple[float, ...]

    def __post_init__(self) -> None:
        for alpha in self.alphas:
            if not 0.0 <= alpha <= 1.0:
                raise ValueError("conditional acceptance probabilities must lie in [0, 1]")

    @property
    def gamma(self) -> int:
        return len(self.alphas)

    @classmethod
    def constant(cls, alpha: float, gamma: int) -> "PrefixSurvival":
        return cls(tuple(float(alpha) for _ in range(gamma)))

    @classmethod
    def from_mean_accepted(cls, mean_accepted: float, gamma: int) -> "PrefixSurvival":
        """Maximum-entropy (constant-hazard) curve matching one measured moment.

        The archive stores round totals only, not per-round accepted prefixes, so
        the position curve is not identifiable beyond its sum
        ``sum_j S_j = mean accepted tokens per round``.  Constant hazard is the
        unique monotone curve of that family; the audit reports the resulting
        ``alpha`` so the assumption is visible and falsifiable once per-round
        logs exist (Stage 1+).
        """
        return cls.constant(_solve_mean_accepted(mean_accepted, gamma), gamma)

    def survival(self) -> Tuple[float, ...]:
        out: List[float] = [1.0]
        for alpha in self.alphas:
            out.append(out[-1] * alpha)
        return tuple(out)

    def mean_accepted(self) -> float:
        return sum(self.survival()[1:])

    def mean_yield(self) -> float:
        return 1.0 + self.mean_accepted()

    def commit_distribution(self) -> Tuple[Tuple[int, float], ...]:
        """Distribution of committed tokens ``Y = A + 1`` for one full round."""
        survival = self.survival()
        gamma = self.gamma
        out: List[Tuple[int, float]] = []
        for accepted in range(gamma):
            prob = survival[accepted] - survival[accepted + 1]
            if prob > 0.0:
                out.append((accepted + 1, prob))
        if survival[gamma] > 0.0:
            out.append((gamma + 1, survival[gamma]))
        return tuple(out)


def naive_round_yield(accepted: int, drafted: int, gamma: int) -> float:
    """The v1 mistake, kept as an executable reference.

    ``alpha := sum(accepted) / sum(drafted)`` then ``(1 - alpha^(gamma+1)) / (1 - alpha)``.
    """
    alpha = accepted / drafted if drafted else 0.0
    return geometric_yield(alpha, gamma)


def jensen_gap(alphas: Sequence[float], gamma: int) -> float:
    """``E[g(alpha_Q)] - g(E[alpha_Q])`` for the convex yield map ``g``.

    ``g(alpha) = sum_{k=0..gamma} alpha^k`` has ``g''(alpha) = sum k(k-1) alpha^(k-2) > 0``
    for ``gamma >= 2``, so heterogeneity in the per-question acceptance rate
    inflates the mean yield.  The archive can only expose *between-question*
    heterogeneity, which lower-bounds the stronger within-sequence temporal
    clustering that Stage 1 will log per round.
    """
    if not alphas:
        return 0.0
    return mean([geometric_yield(a, gamma) for a in alphas]) - geometric_yield(mean(alphas), gamma)


def yield_map_convexity(gamma: int, samples: int = 64) -> float:
    """Smallest finite-difference ``g''`` on (0, 1); > 0 certifies Jensen's direction."""
    if gamma < 2:
        return 0.0
    values = []
    for i in range(1, samples):
        alpha = i / samples
        h = 1e-4
        left = geometric_yield(alpha - h, gamma)
        centre = geometric_yield(alpha, gamma)
        right = geometric_yield(alpha + h, gamma)
        values.append((right - 2.0 * centre + left) / (h * h))
    return min(values)


# ---------------------------------------------------------------------------
# 2. Archive readers
# ---------------------------------------------------------------------------

PAIRED_ZIP = "paired-benchmark-data.zip"
WEIGHT_JSON = "weight-bandwidth-results.json"
METRIC_RUNS = "metric-runs.jsonl.gz"
PAIRED_SUMMARY = "paired-benchmark-summary.json"
THROUGHPUT_CSV = "throughput.csv"

CONDITIONS_DOC = (
    "rate=0 is native HF execution; rate in {40, 80} is the WeightSupply software hook; "
    "spec=True is HF assisted decoding with num_assistant_tokens=3 (blocks are "
    "rotated across the four (rate, spec) cases, so every (block, doc_id) pair "
    "appears under every condition)."
)


def read_paired_archive(path: Path) -> Dict[str, List[dict]]:
    """Read every ``<dataset>/block*.json`` row out of the paired archive."""
    datasets: Dict[str, List[dict]] = {}
    if not path.exists():
        return datasets
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if "/block" not in name or not name.endswith(".json"):
                continue
            dataset = name.split("/")[0]
            rows = json.loads(archive.read(name).decode("utf-8"))
            datasets.setdefault(dataset, []).extend(rows)
    return datasets


def read_selection_ids(path: Path) -> Dict[str, Dict[str, str]]:
    """Read ``<dataset>/selection.json`` (doc_id -> question text) from the archive."""
    out: Dict[str, Dict[str, str]] = {}
    if not path.exists():
        return out
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith("/selection.json"):
                continue
            dataset = name.split("/")[0]
            out[dataset] = json.loads(archive.read(name).decode("utf-8"))
    return out


def _group(rows: Iterable[dict]) -> Dict[Tuple[int, bool], List[dict]]:
    grouped: Dict[Tuple[int, bool], List[dict]] = {}
    for row in rows:
        grouped.setdefault((row["rate"], bool(row["spec"])), []).append(row)
    return grouped


def summarize_condition(rows: Sequence[dict]) -> dict:
    seconds = sum(row["seconds"] for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    drafted = sum(row.get("drafted", 0) for row in rows)
    accepted = sum(row.get("accepted", 0) for row in rows)
    rounds = sum(row.get("rounds", 0) for row in rows)
    return {
        "n": len(rows),
        "tokens": tokens,
        "seconds": seconds,
        "rounds": rounds,
        "drafted": drafted,
        "accepted": accepted,
        "mean_tokens": tokens / len(rows) if rows else float("nan"),
        "tokens_s": tokens / seconds if seconds else float("nan"),
        "questions_s": len(rows) / seconds if seconds else float("nan"),
        "p95_seconds": percentile([row["seconds"] for row in rows], 0.95),
        "capped": sum(1 for row in rows if row["tokens"] >= 256),
    }


def yield_analysis(rows: Sequence[dict], gamma: int = ARCHIVE_GAMMA) -> dict:
    """Compare the broken ratio formula against the measured / survival yields."""
    if not rows:
        return {"available": False}
    summary = summarize_condition(rows)
    if not summary["drafted"] or not summary["rounds"]:
        return {"available": False, "reason": "no draft counters (non-speculative condition)"}
    eta = summary["accepted"] / summary["drafted"]
    measured = summary["tokens"] / summary["rounds"]
    naive = naive_round_yield(summary["accepted"], summary["drafted"], gamma)
    mean_accepted = summary["accepted"] / summary["rounds"]
    survival = PrefixSurvival.from_mean_accepted(mean_accepted, gamma)
    survival_yield = survival.mean_yield()
    per_question_eta = [
        row["accepted"] / row["drafted"] for row in rows if row.get("drafted")
    ]
    return {
        "available": True,
        "gamma": gamma,
        "n_questions": summary["n"],
        "rounds": summary["rounds"],
        "tokens": summary["tokens"],
        "drafted": summary["drafted"],
        "accepted": summary["accepted"],
        "drafted_per_round": summary["drafted"] / summary["rounds"],
        "mean_accepted_per_round": mean_accepted,
        "measured_round_yield": measured,
        "eta_accepted_over_drafted": eta,
        "naive_geometric_yield": naive,
        "naive_relative_error": naive / measured - 1.0 if measured else float("nan"),
        "survival_alpha": survival.alphas[0],
        "survival_curve": list(survival.survival()),
        "survival_yield": survival_yield,
        "survival_relative_error": survival_yield / measured - 1.0 if measured else float("nan"),
        "identity_check_mean_yield": 1.0 + mean_accepted,
        "jensen": {
            "per_question_alpha_mean": mean(per_question_eta),
            "per_question_alpha_cv": coefficient_of_variation(per_question_eta),
            "expected_yield_of_mean_alpha": geometric_yield(mean(per_question_eta), gamma),
            "mean_of_expected_yield": mean(
                [geometric_yield(a, gamma) for a in per_question_eta]
            ),
            "gap_tokens_per_round": jensen_gap(per_question_eta, gamma),
            "convexity_min_second_difference": yield_map_convexity(gamma),
            "scope": "between-question heterogeneity; lower bound for within-sequence clustering",
        },
    }


def _pair_spec_ar(rows: Sequence[dict], rate: int) -> List[Tuple[dict, dict]]:
    spec = {(r["block"], r["doc_id"]): r for r in rows if r["spec"] and r["rate"] == rate}
    base = {(r["block"], r["doc_id"]): r for r in rows if not r["spec"] and r["rate"] == rate}
    return [(spec[key], base[key]) for key in sorted(set(spec) & set(base))]


def goodput_analysis(rows: Sequence[dict]) -> dict:
    """Raw ``tokens/s`` vs stop-word-truncated Goodput.

    The raw counter (``out.numel()``) also counts draft tokens that were emitted
    *after* the stop sequence.  The archive stores the visible ``text`` of every
    row, so the correction is exact whenever the speculative visible text equals
    the autoregressive visible text (then the effective token count is the AR
    count).  Mismatched questions keep their raw count, which makes the corrected
    number a conservative upper bound on Goodput.
    """
    if not rows:
        return {"available": False}
    per_rate: Dict[str, dict] = {}
    for rate in sorted({r["rate"] for r in rows}):
        pairs = _pair_spec_ar(rows, rate)
        if not pairs:
            continue
        spec_rows = [p[0] for p in pairs]
        base_rows = [p[1] for p in pairs]
        spec_summary = summarize_condition(spec_rows)
        base_summary = summarize_condition(base_rows)
        matched = sum(1 for s, b in pairs if s.get("text") == b.get("text"))
        effective_tokens = [
            b["tokens"] if s.get("text") == b.get("text") else s["tokens"] for s, b in pairs
        ]
        effective_spec_tokens_s = sum(effective_tokens) / spec_summary["seconds"]
        raw_ratio = spec_summary["tokens_s"] / base_summary["tokens_s"]
        qps_ratio = spec_summary["questions_s"] / base_summary["questions_s"]
        effective_ratio = effective_spec_tokens_s / base_summary["tokens_s"]
        per_rate[f"{rate}-1/{rate}-0"] = {
            "n": len(pairs),
            "spec_mean_tokens": spec_summary["mean_tokens"],
            "ar_mean_tokens": base_summary["mean_tokens"],
            "mean_tokens_ratio": spec_summary["mean_tokens"] / base_summary["mean_tokens"],
            "spec_tokens_s": spec_summary["tokens_s"],
            "ar_tokens_s": base_summary["tokens_s"],
            "raw_tokens_s_ratio": raw_ratio,
            "questions_s_ratio": qps_ratio,
            "raw_inflation_vs_questions": raw_ratio / qps_ratio if qps_ratio else float("nan"),
            "visible_text_matches": matched,
            "effective_tokens_s": effective_spec_tokens_s,
            "effective_goodput_ratio": effective_ratio,
            "effective_inflation_vs_questions": effective_ratio / qps_ratio if qps_ratio else float("nan"),
        }
    return {"available": True, "condition": "rate-1 = speculative, rate-0 = native AR", "per_rate": per_rate}


def native_consistency(rows: Sequence[dict]) -> dict:
    """Three levels of "losslessness" under native greedy decoding (rate=0)."""
    pairs = _pair_spec_ar(rows, 0)
    if not pairs:
        return {"available": False}
    return {
        "available": True,
        "n": len(pairs),
        "answer_matches": sum(1 for s, b in pairs if s["answer"] == b["answer"]),
        "visible_text_matches": sum(1 for s, b in pairs if s.get("text") == b.get("text")),
        "output_hash_matches": sum(1 for s, b in pairs if s["output_hash"] == b["output_hash"]),
        "note": "answer-level equivalence != visible-text equality != per-token bit equality",
    }


def audit_prefix_survival(datasets: Mapping[str, List[dict]], gamma: int = ARCHIVE_GAMMA) -> dict:
    tasks: Dict[str, dict] = {}
    for dataset, rows in datasets.items():
        grouped = _group(rows)
        spec_rows = [row for row in rows if row["spec"]]
        spec_configs = {
            f"{rate}-{int(spec)}": yield_analysis(sub, gamma)
            for (rate, spec), sub in sorted(grouped.items())
            if spec
        }
        ar_rows = [row for row in rows if not row["spec"]]
        spec_eta_values = [
            cfg["eta_accepted_over_drafted"]
            for cfg in spec_configs.values()
            if cfg.get("available")
        ]
        tasks[dataset] = {
            "conditions": CONDITIONS_DOC,
            "spec_configs": spec_configs,
            "pooled_spec": yield_analysis(spec_rows, gamma),
            "eta_spread_across_rate_conditions": (
                max(spec_eta_values) - min(spec_eta_values) if spec_eta_values else None
            ),
            "ar_pooled": summarize_condition(ar_rows) if ar_rows else {"available": False},
            "goodput": goodput_analysis(rows),
            "native_consistency": native_consistency(rows),
        }
    return {
        "gamma": gamma,
        "gamma_source": "code/gsm8k_holdout.py: num_assistant_tokens=3, constant schedule",
        "survival_method": (
            "the archive stores round totals only, so p_j is identified only through "
            "sum_j S_j = accepted tokens per round; the reported curve is the unique "
            "monotone constant-hazard (maximum-entropy) member and becomes falsifiable "
            "once Stage 1 logs per-round accepted prefixes"
        ),
        "interpretation": (
            "mu(gamma) = 1 + sum_j S_j is an identity once the per-round commit count is "
            "logged, so this section measures the bias of the old ratio formula and "
            "validates the identity; it is not an out-of-sample predictor. The curve "
            "shape (constant hazard here) is what governs extrapolation to unseen gamma"
        ),
        "tasks": tasks,
    }


def audit_paired_summary(path: Path, root: Optional[Path] = None) -> dict:
    """Re-read the published GSM8K trade-off: 85.2% throughput at worse P95."""
    if not path.exists():
        return {"available": False, "path": _display_path(path, root)}
    summary = json.loads(path.read_text())
    task = summary.get("GSM8K") or {}
    groups = task.get("groups") or {}
    ar80 = groups.get("80-0") or {}
    spec40 = groups.get("40-1") or {}
    ratio = (task.get("paired_ratios") or {}).get("(40, True)/(80, False)") or [None, None, None]
    return {
        "available": True,
        "path": _display_path(path, root),
        "throughput_ratio_spec40_over_ar80": ratio[0],
        "throughput_ratio_ci": ratio[1:],
        "p95_seconds_ar_80": ar80.get("p95_seconds"),
        "p95_seconds_spec_40": spec40.get("p95_seconds"),
        "tokens_s_ar_80": ar80.get("tokens_s"),
        "tokens_s_spec_40": spec40.get("tokens_s"),
        "note": "85.2% of the AR throughput is recovered while P95 gets worse",
    }


def audit_metric_runs(path: Path, csv_path: Optional[Path] = None,
                     throughput_csv: Optional[Path] = None,
                     root: Optional[Path] = None) -> dict:
    """Aggregate the vLLM runs: compile=True zero-acceptance and batch stragglers."""
    if not path.exists():
        return {"available": False, "path": _display_path(path, root)}
    runs = [json.loads(line) for line in gzip.open(path, "rt") if line.strip()]
    groups: Dict[Tuple[float, bool, int, bool], List[dict]] = {}
    for run in runs:
        groups.setdefault(
            (run["mem_util"], bool(run["compile"]), run["batch"], bool(run.get("spec"))), []
        ).append(run)

    aggregated: List[dict] = []
    for (mem, compile_flag, batch, spec_flag), reps in sorted(groups.items()):
        worked = [r for r in reps if r.get("spec") and r.get("draft_tokens")]
        tokens_s = [r["tokens_s"] for r in reps]
        seconds = [r["seconds"] for r in reps]
        drafted = sum(r.get("draft_tokens", 0) for r in reps)
        accepted = sum(r.get("accepted_tokens", 0) for r in reps)
        entry = {
            "mem_util": mem,
            "compile": compile_flag,
            "batch": batch,
            "spec": spec_flag,
            "reps": len(reps),
            "draft_tokens": drafted,
            "accepted_tokens": accepted,
            "acceptance": accepted / drafted if drafted else None,
            "tokens_s_mean": mean(tokens_s),
            "tokens_s_min": min(tokens_s),
            "tokens_s_max": max(tokens_s),
            "tokens_s_spread": (max(tokens_s) / min(tokens_s)) if min(tokens_s) else None,
            "seconds_median": statistics.median(seconds),
            "draft_tokens_per_rep": [r.get("draft_tokens") for r in reps],
            "straggler_reps": [
                {"rep": r.get("rep"), "seconds": r["seconds"], "tokens_s": r["tokens_s"],
                 "draft_tokens": r.get("draft_tokens")}
                for r in reps
                if r["seconds"] > 1.5 * statistics.median(seconds)
            ],
        }
        if worked and accepted == 0:
            entry["zero_acceptance_collapse"] = True
        aggregated.append(entry)

    collapses = [a for a in aggregated if a.get("zero_acceptance_collapse")]
    stragglers = [a for a in aggregated if a["straggler_reps"]]
    report: dict = {
        "available": True,
        "path": _display_path(path, root),
        "n_runs": len(runs),
        "aggregated": aggregated,
        "zero_acceptance_collapse": {
            "groups": [
                {"mem_util": a["mem_util"], "compile": a["compile"], "batch": a["batch"],
                 "spec": a["spec"], "draft_tokens": a["draft_tokens"],
                 "accepted_tokens": a["accepted_tokens"],
                 "reps": a["reps"], "tokens_s_mean": a["tokens_s_mean"]}
                for a in collapses
            ],
            "drafted_per_group": (
                sorted({a["draft_tokens"] for a in collapses})[0]
                if len({a["draft_tokens"] for a in collapses}) == 1 else None
            ),
            "drafted_total": sum(a["draft_tokens"] for a in collapses),
            "accepted_total": sum(a["accepted_tokens"] for a in collapses),
            "note": "compile=True batch=1 never accepts a draft token; metrics.csv logs "
                    "2265 drafted per mem_util row (two rows in this archive)",
        },
        "stragglers": {
            "groups": [
                {"mem_util": a["mem_util"], "compile": a["compile"], "batch": a["batch"],
                 "spec": a["spec"],
                 "tokens_s": [a["tokens_s_min"], a["tokens_s_mean"], a["tokens_s_max"]],
                 "spread": a["tokens_s_spread"], "reps": a["straggler_reps"]}
                for a in stragglers
            ],
            "max_spread_in_runs": max(
                (a["tokens_s_spread"] for a in aggregated if a["tokens_s_spread"]), default=None
            ),
        },
    }
    if csv_path is not None and csv_path.exists():
        report["metrics_csv_cross_check"] = _cross_check_metrics_csv(csv_path, aggregated)
    if throughput_csv is not None and throughput_csv.exists():
        report["throughput_csv_cross_check"] = _throughput_csv_cross_check(throughput_csv)
    return report


def _cross_check_metrics_csv(csv_path: Path, aggregated: Sequence[dict]) -> dict:
    rows = []
    for line in csv_path.read_text().splitlines():
        parts = line.split(",")
        if not parts or parts[0] == "mem":
            continue
        rows.append({
            "mem_util": float(parts[0]),
            "spec": parts[1] == "True",
            "compile": parts[2] == "True",
            "batch": int(parts[3]),
            "drafted": float(parts[9]) if parts[9] else None,
            "accepted": float(parts[10]) if parts[10] else None,
        })
    mismatches = []
    checked = 0
    for row in rows:
        if not row["spec"] or row["drafted"] is None:
            continue
        match = [
            a for a in aggregated
            if a["mem_util"] == row["mem_util"] and a["compile"] == row["compile"]
            and a["batch"] == row["batch"] and a["spec"] and a["draft_tokens"]
        ]
        if not match:
            continue
        checked += 1
        if match[0]["draft_tokens"] != row["drafted"] or match[0]["accepted_tokens"] != row["accepted"]:
            mismatches.append({"row": row, "aggregated": {
                "drafted": match[0]["draft_tokens"], "accepted": match[0]["accepted_tokens"]}})
    return {"available": True, "rows_checked": checked, "mismatches": mismatches}


def _throughput_csv_cross_check(csv_path: Path) -> dict:
    groups: Dict[Tuple[float, bool, int], List[float]] = {}
    for line in csv_path.read_text().splitlines():
        parts = line.split(",")
        if not parts or parts[0] == "spec":
            continue
        key = (float(parts[2]), parts[1] == "True", int(parts[3]), parts[0] == "True")
        groups.setdefault(key, []).append(float(parts[7]))
    items = []
    for key, values in groups.items():
        spread = max(values) / min(values) if min(values) else None
        if spread is None:
            continue
        items.append({"mem_util": key[0], "compile": key[1], "batch": key[2],
                      "spec": key[3], "tokens_s": values, "spread": spread})
    worst = max(items, key=lambda item: item["spread"]) if items else None
    reference = next(
        (item for item in items
         if item["mem_util"] == 0.9 and item["compile"] is False
         and item["batch"] == 8 and item["spec"] is True),
        None,
    )
    return {"available": True, "worst_group": worst, "plan_reference_group": reference}


#: Architecture constants of the two Qwen2.5 models used by every archive run.
#: ``layer_params`` are the parameters inside ``model.layers`` (the only tensors
#: that ``code/weight_bandwidth.py`` throttles); both checkpoints tie the output
#: head to the input embedding, so the untracked share is ``vocab * hidden``.
QWEN_SPECS: Dict[str, dict] = {
    "Qwen2.5-1.5B-Instruct": dict(
        n_layers=28, hidden=1536, n_kv_heads=2, head_dim=128, vocab=151936,
        layer_params=1_310_281_728, lm_head_params=233_373_696,
        embedding_params=233_373_696, tie_word_embeddings=True,
    ),
    "Qwen2.5-0.5B-Instruct": dict(
        n_layers=24, hidden=896, n_kv_heads=2, head_dim=64, vocab=151936,
        layer_params=357_869_568, lm_head_params=136_134_656,
        embedding_params=136_134_656, tie_word_embeddings=True,
    ),
}


def audit_weight_delivery(path: Path, root: Optional[Path] = None) -> dict:
    """Reconstruct what the software weight-delivery hook actually throttled.

    ``WeightSupply`` hooks only ``model.layers``; embeddings and ``lm_head`` stay
    on the native 237 GB/s path.  The archive logs every throttled byte and the
    number of per-layer calls, so both the tracked byte stream per forward and
    the missing share are recoverable exactly.
    """
    if not path.exists():
        return {"available": False, "path": _display_path(path, root)}
    payload = json.loads(path.read_text())
    trials = payload.get("trials", [])
    target = QWEN_SPECS["Qwen2.5-1.5B-Instruct"]
    draft = QWEN_SPECS["Qwen2.5-0.5B-Instruct"]
    target_layer_bytes = target["layer_params"] * 2.0
    draft_layer_bytes = draft["layer_params"] * 2.0
    target_head_bytes = target["lm_head_params"] * 2.0
    draft_head_bytes = draft["lm_head_params"] * 2.0

    per_trial = []
    for trial in trials:
        calls = trial.get("calls") or [0, 0]
        target_forwards = calls[0] / target["n_layers"] if calls[0] else 0.0
        draft_forwards = calls[1] / draft["n_layers"] if calls[1] else 0.0
        per_trial.append({
            "spec": trial["spec"],
            "trial": trial["trial"],
            "rate_gb_s": trial["rate"],
            "seconds": trial["seconds"],
            "tokens_s": trial["tokens_s"],
            "payload_bytes": trial["payload"],
            "delivery_s": trial["delivery_s"],
            "actual_GB_s": trial["actual_GB_s"],
            "match": trial["match"],
            "calls": calls,
            "target_forwards": target_forwards,
            "draft_forwards": draft_forwards,
        })

    def _median(values: Sequence[float]) -> Optional[float]:
        return statistics.median(values) if values else None

    ar = [t for t in per_trial if not t["spec"]]
    spec = [t for t in per_trial if t["spec"]]
    ar_bytes_per_forward = (
        mean([t["payload_bytes"] / t["target_forwards"] for t in ar]) if ar else None
    )
    spec_draft_bytes = [
        (t["payload_bytes"] - t["target_forwards"] * target_layer_bytes) / t["draft_forwards"]
        for t in spec if t["draft_forwards"]
    ]
    ratio_by_rate = {}
    for rate in sorted({t["rate_gb_s"] for t in per_trial}):
        ar_tps = [t["tokens_s"] for t in ar if t["rate_gb_s"] == rate]
        spec_tps = [t["tokens_s"] for t in spec if t["rate_gb_s"] == rate]
        if ar_tps and spec_tps:
            ratio_by_rate[str(rate)] = {
                "ar_tokens_s": _median(ar_tps),
                "spec_tokens_s": _median(spec_tps),
                "ratio": _median(spec_tps) / _median(ar_tps),
            }
    return {
        "available": True,
        "path": _display_path(path, root),
        "n_trials": len(per_trial),
        "trials": per_trial,
        "derived": {
            "target_layer_bytes_per_forward": ar_bytes_per_forward,
            "target_layer_bytes_expected": target_layer_bytes,
            "draft_layer_bytes_per_forward": _median(spec_draft_bytes),
            "draft_layer_bytes_expected": draft_layer_bytes,
            "target_untracked_bytes": target_head_bytes,
            "draft_untracked_bytes": draft_head_bytes,
            "target_untracked_share": target_head_bytes / (target_layer_bytes + target_head_bytes),
            "draft_untracked_share": draft_head_bytes / (draft_layer_bytes + draft_head_bytes),
            "target_throttled_share": target_layer_bytes / (target_layer_bytes + target_head_bytes),
            "draft_throttled_share": draft_layer_bytes / (draft_layer_bytes + draft_head_bytes),
            "draft_forward_ratio": (
                mean([t["draft_forwards"] for t in spec]) / mean([t["target_forwards"] for t in spec])
                if spec else None
            ),
        },
        "tokens_s_ratio_by_rate": ratio_by_rate,
        "interpretation": (
            "the rate label applies to the throttled byte stream only; the effective "
            "full-model bandwidth is rate * throttled_share, and lm_head/embeddings are "
            "never slowed down"
        ),
    }


def check_expectations(report: Mapping[str, object]) -> List[dict]:
    """Machine-checkable list of the Stage 0 claims the audit must reproduce."""
    checks: List[dict] = []

    def add(name: str, observed, expected, tol, note: str = "") -> None:
        ok = observed is not None and abs(float(observed) - float(expected)) <= tol
        checks.append({"check": name, "observed": observed, "expected": expected,
                       "tolerance": tol, "passed": bool(ok), "note": note})

    def add_ge(name: str, observed, minimum: float, note: str = "") -> None:
        ok = observed is not None and float(observed) >= minimum
        checks.append({"check": name, "observed": observed, "expected": f">= {minimum}",
                       "tolerance": None, "passed": bool(ok), "note": note})

    survival = report.get("prefix_survival", {})  # type: ignore[assignment]
    tasks = (survival or {}).get("tasks", {}) if isinstance(survival, dict) else {}

    def pooled(dataset: str) -> dict:
        task = tasks.get(dataset) or {}
        return task.get("pooled_spec") or {}

    gsm = pooled("GSM8K")
    nq = pooled("NQ-Open-stop-control")
    add("gsm8k_naive_relative_error", gsm.get("naive_relative_error"), -0.167, 0.004,
        "old (1-a^(g+1))/(1-a) formula with a=sum(acc)/sum(draft)")
    add("nq_open_stop_control_naive_relative_error", nq.get("naive_relative_error"), -0.261, 0.004)
    add("gsm8k_measured_round_yield", gsm.get("measured_round_yield"), 3.158, 0.004)
    add("nq_open_stop_control_measured_round_yield", nq.get("measured_round_yield"), 2.065, 0.004)
    add("gsm8k_naive_predicted_yield", gsm.get("naive_geometric_yield"), 2.631, 0.004)
    add("nq_open_stop_control_naive_predicted_yield", nq.get("naive_geometric_yield"), 1.525, 0.004)
    add("gsm8k_survival_relative_error", gsm.get("survival_relative_error"), 0.0, 1e-9)
    add("nq_open_stop_control_survival_relative_error", nq.get("survival_relative_error"), 0.0, 1e-9)

    paired = report.get("paired_summary") or {}
    if paired.get("available"):
        add("gsm8k_spec40_over_ar80_throughput_ratio",
            paired.get("throughput_ratio_spec40_over_ar80"), 0.8517, 0.002)
        add("gsm8k_ar80_p95_seconds", paired.get("p95_seconds_ar_80"), 18.78, 0.02)
        add("gsm8k_spec40_p95_seconds", paired.get("p95_seconds_spec_40"), 20.61, 0.02)
        checks.append({
            "check": "gsm8k_p95_regression_under_speculation",
            "observed": paired.get("p95_seconds_spec_40"),
            "expected": f"> {paired.get('p95_seconds_ar_80')}",
            "tolerance": None,
            "passed": bool((paired.get("p95_seconds_spec_40") or 0.0)
                           > (paired.get("p95_seconds_ar_80") or 0.0)),
            "note": "throughput is recovered but tail latency degrades",
        })

    goodput = ((tasks.get("NQ-Open-stop-control") or {}).get("goodput") or {})
    rate40 = (goodput.get("per_rate") or {}).get("40-1/40-0") or {}
    add("nq_goodput_raw_inflation", rate40.get("raw_inflation_vs_questions"), 1.1163, 0.002,
        "raw tokens/s ratio divided by questions/s ratio")
    add("nq_goodput_effective_inflation", rate40.get("effective_inflation_vs_questions"), 1.0, 0.02,
        "after truncating at the stop sequence")

    native = (tasks.get("GSM8K") or {}).get("native_consistency") or {}
    add("gsm8k_native_answer_matches", native.get("answer_matches"), 32, 0)
    add("gsm8k_native_text_matches", native.get("visible_text_matches"), 29, 0)
    add("gsm8k_native_hash_matches", native.get("output_hash_matches"), 19, 0)

    metric_runs = report.get("metric_runs") or {}
    collapse = (metric_runs or {}).get("zero_acceptance_collapse") or {}
    add("compile_true_zero_acceptance_drafted_per_group",
        collapse.get("drafted_per_group"), 2265, 0,
        "metrics.csv logs 2265 drafted in each mem_util row; the archive holds two rows")
    add("compile_true_zero_acceptance_accepted", collapse.get("accepted_total"), 0, 0)
    add_ge("batch_straggler_max_spread", (metric_runs or {}).get("stragglers", {}).get(
        "max_spread_in_runs"), 2.5, "repeated runs of one config differ by ~3x")
    throughput = (metric_runs or {}).get("throughput_csv_cross_check") or {}
    reference = throughput.get("plan_reference_group") or {}
    add_ge("throughput_batch_8_compile_false_spread", reference.get("spread"), 2.5,
           "plan quotes 88.6 / 252.4 / 88.0 tok/s")

    weight = report.get("weight_delivery") or {}
    derived = (weight or {}).get("derived") or {}
    add("target_untracked_share_lm_head", derived.get("target_untracked_share"), 0.151, 0.002)
    add("draft_untracked_share_lm_head", derived.get("draft_untracked_share"), 0.276, 0.002)

    jensen = (gsm.get("jensen") or {})
    checks.append({
        "check": "gsm8k_jensen_gap_positive",
        "observed": jensen.get("gap_tokens_per_round"),
        "expected": "> 0",
        "tolerance": None,
        "passed": bool(jensen.get("gap_tokens_per_round", 0) > 0),
        "note": "g(alpha) is strictly convex for gamma >= 2",
    })
    return checks


def build_audit_report(root: Path = REPO_ROOT) -> dict:
    results = root / "results"
    zip_path = results / PAIRED_ZIP
    datasets = read_paired_archive(zip_path)
    survival = audit_prefix_survival(datasets)
    report = {
        "schema": SCHEMA_AUDIT,
        "generated_by": "code/roofline_model.py audit",
        "inputs": {
            name: {"path": _display_path(path, root), "sha256": sha256_file(path),
                   "bytes": path.stat().st_size}
            for name, path in {
                "paired_benchmark_data": zip_path,
                "paired_benchmark_summary": results / PAIRED_SUMMARY,
                "weight_bandwidth_results": results / WEIGHT_JSON,
                "metric_runs": results / METRIC_RUNS,
                "throughput": results / THROUGHPUT_CSV,
            }.items() if path.exists()
        },
        "prefix_survival": survival,
        "paired_summary": audit_paired_summary(results / PAIRED_SUMMARY, root),
        "metric_runs": audit_metric_runs(
            results / METRIC_RUNS,
            csv_path=results / "metrics.csv",
            throughput_csv=results / THROUGHPUT_CSV,
            root=root,
        ),
        "weight_delivery": audit_weight_delivery(results / WEIGHT_JSON, root),
    }
    report["checks"] = check_expectations(report)
    report["all_checks_passed"] = all(check["passed"] for check in report["checks"])
    return report


def write_audit(root: Path = REPO_ROOT, out: Optional[Path] = None) -> Path:
    report = build_audit_report(root)
    target = out or (root / "results" / "v2_paper" / "archive_audit.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    # ``newline`` is explicit so a Windows checkout writes the same bytes the
    # sha256-pinned evidence files recorded (``Path.write_text`` would emit CRLF).
    target.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n",
                       encoding="utf-8", newline="\n")
    return target


# ---------------------------------------------------------------------------
# 3. Frozen dataset splits
# ---------------------------------------------------------------------------

DATASETS = {
    "gsm8k": {"population": 1319, "calibration": 120, "heldout": 120,
              "archive_dataset": "GSM8K"},
    "nq_open": {"population": 3610, "calibration": 100, "heldout": 100,
                "archive_dataset": "NQ-Open-stop-control"},
}

ENDPOINT_RULES = {
    "spec_bench": {
        "population": 480,
        "categories": ["multi_turn", "translation", "summarization", "qa", "math", "rag"],
        "per_category": 80,
        "split": {"calibration": 40, "heldout": 40},
        "rule": (
            "per category, shuffle the released index list with "
            "derive_seed('calibration:spec_bench:<category>'), take 40 calibration ids, "
            "then take 40 held-out ids; ids are frozen (sha256 recorded) when the dataset "
            "is first materialised in Stage 2"
        ),
    },
    "long_context": {
        "population": 100,
        "sources": ["GovReport", "LongBench"],
        "context_lengths": [2048, 4096, 8192],
        "split": {"calibration": 40, "heldout": 60},
        "rule": (
            "sort by sha256(f'{seed}:{source}:{doc_id}'), take the first 40 as calibration "
            "and the next 60 as held-out; identical prompts are truncated to 2K/4K/8K"
        ),
    },
    "fixed_length": {
        "lengths": [4, 8, 16, 32, 64, 128, 256],
        "rule": "same prompts as the held-out split; L is a controlled variable, not a split",
    },
}


def derive_seed(role: str, tag: str, base_seed: int = V2_BASE_SEED) -> int:
    """Deterministic, auditable seed derivation (no wall-clock, no env)."""
    digest = hashlib.sha256(f"{base_seed}:{role}:{tag}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def draw_ids(population: int, exclude: Iterable[int], count: int, seed: int) -> List[int]:
    excluded = set(int(x) for x in exclude)
    candidates = [i for i in range(population) if i not in excluded]
    if count > len(candidates):
        raise ValueError(f"cannot draw {count} ids from {len(candidates)} candidates")
    return sorted(random.Random(seed).sample(candidates, count))


def build_splits(root: Path = REPO_ROOT) -> dict:
    """Freeze dev / calibration / held-out lists; the archived 32 stay dev_only."""
    selections = read_selection_ids(root / "results" / PAIRED_ZIP)
    splits: dict = {
        "schema": SCHEMA_SPLITS,
        "generated_by": "code/roofline_model.py splits",
        "seed_policy": {
            "base_seed": V2_BASE_SEED,
            "archive_dev_seed": ARCHIVE_DEV_SEED,
            "derivation": "int(sha256('<base_seed>:<role>:<tag>').hexdigest()[:8], 16)",
            "no_reseeding": "a split is frozen once; re-running must reproduce identical ids",
        },
        "rules": {
            "dev_only": "the 32 per-task questions already used by every archive run; "
                        "never used for calibration or reporting",
            "calibration": "frozen draw, disjoint from dev_only and heldout",
            "heldout": "frozen draw, untouched until Stage 2 evaluation",
            "anti_selection": "every counter-example is kept; no early-abort/small-sample gating",
        },
        "datasets": {},
    }
    for name, spec in DATASETS.items():
        selection = selections.get(spec["archive_dataset"], {})
        dev_ids = sorted(int(key) for key in selection)
        if not dev_ids:
            raise RuntimeError(f"missing archived dev selection for {name}")
        cal_seed = derive_seed("calibration", name)
        held_seed = derive_seed("heldout", name)
        calibration = draw_ids(spec["population"], dev_ids, spec["calibration"], cal_seed)
        heldout = draw_ids(spec["population"], set(dev_ids) | set(calibration),
                           spec["heldout"], held_seed)
        overlap = (set(dev_ids) & set(calibration)) | (set(dev_ids) & set(heldout)) | (
            set(calibration) & set(heldout))
        if overlap:
            raise RuntimeError(f"split leakage for {name}: {sorted(overlap)}")
        splits["datasets"][name] = {
            "population_size": spec["population"],
            "dev_only": {"ids": dev_ids, "count": len(dev_ids),
                         "source": f"results/{PAIRED_ZIP}:{spec['archive_dataset']}/selection.json"},
            "calibration": {"ids": calibration, "count": len(calibration), "seed": cal_seed},
            "heldout": {"ids": heldout, "count": len(heldout), "seed": held_seed},
            "fingerprints": {
                "dev_only": fingerprint(dev_ids),
                "calibration": fingerprint(calibration),
                "heldout": fingerprint(heldout),
            },
        }
    splits["datasets"]["spec_bench"] = dict(ENDPOINT_RULES["spec_bench"])
    splits["datasets"]["long_context"] = dict(ENDPOINT_RULES["long_context"])
    splits["fixed_length_control"] = dict(ENDPOINT_RULES["fixed_length"])
    return splits


def write_splits(root: Path = REPO_ROOT, out: Optional[Path] = None) -> Path:
    splits = build_splits(root)
    target = out or (root / "results" / "v2_paper" / "splits.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(splits, indent=2) + "\n",
                       encoding="utf-8", newline="\n")
    return target


# ---------------------------------------------------------------------------
# 4. Operator-separated roofline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelShape:
    """Static shape of one model, with quantisation kept explicit per tensor group.

    ``weight_bits`` applies to the decoder-layer matrices only (W4A16); the
    vocabulary head keeps its own precision (``head_bits``, FP16 in every v2
    reference run) and ``dequant_ops_per_weight`` charges the unpack/scale work
    of W4A16 to the same ``F_eff(M)`` curve that already includes Tensor-Core
    wave quantisation.
    """

    name: str
    n_layers: int
    hidden: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    layer_params: int
    lm_head_params: int
    embedding_params: int = 0
    weight_bits: float = 16.0
    head_bits: float = 16.0
    kv_bits: float = 16.0
    parameter_bits: float = 16.0
    dequant_ops_per_weight: float = 0.0

    @property
    def linear_weight_bytes(self) -> float:
        return self.layer_params * self.weight_bits / 8.0

    @property
    def head_weight_bytes(self) -> float:
        return self.lm_head_params * self.head_bits / 8.0

    @property
    def parameter_bytes(self) -> float:
        return (
            self.layer_params + self.lm_head_params + self.embedding_params
        ) * self.parameter_bits / 8.0

    @property
    def kv_bytes_per_token(self) -> float:
        return 2.0 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_bits / 8.0

    @property
    def linear_flops_per_token(self) -> float:
        return 2.0 * self.layer_params

    @property
    def weight_to_token_ratio(self) -> float:
        """``W`` of the plan's boundary formula: weight bytes moved per token shipped."""
        return self.linear_weight_bytes + self.head_weight_bytes

    def head_flops(self, tokens: float) -> float:
        return 2.0 * self.lm_head_params * tokens

    def dequant_flops(self) -> float:
        """One unpack pass over the layer weights per GEMM call."""
        return self.dequant_ops_per_weight * self.layer_params

    def with_quantisation(self, weight_bits: float, dequant_ops_per_weight: float = 0.0,
                          head_bits: Optional[float] = None) -> "ModelShape":
        return replace(self, weight_bits=weight_bits,
                       dequant_ops_per_weight=dequant_ops_per_weight,
                       head_bits=self.head_bits if head_bits is None else head_bits)

    @classmethod
    def qwen_1_5b(cls, **kwargs) -> "ModelShape":
        spec = dict(QWEN_SPECS["Qwen2.5-1.5B-Instruct"])
        spec.pop("tie_word_embeddings", None)
        return cls(name="Qwen2.5-1.5B-Instruct", **spec, **kwargs)

    @classmethod
    def qwen_0_5b(cls, **kwargs) -> "ModelShape":
        spec = dict(QWEN_SPECS["Qwen2.5-0.5B-Instruct"])
        spec.pop("tie_word_embeddings", None)
        return cls(name="Qwen2.5-0.5B-Instruct", **spec, **kwargs)


@dataclass(frozen=True)
class NarrowMatrixEfficiency:
    """``F_eff(M)``: achieved FLOP/s for a GEMM with ``M`` tokens.

    This is the *measured* curve of ``profile_hardware.py``: narrow shapes lose
    to wave quantisation long before the nominal peak is reachable, so the model
    must never predict a compute knee from the datasheet number.  Until the
    calibration archive exists, ``peak * M / (M + half_saturation_m)`` is a
    transparent placeholder; ``from_points`` interpolates real measurements.
    """

    peak_flops_s: float
    half_saturation_m: float = 16.0
    floor_flops_s: float = 0.0
    points: Tuple[Tuple[float, float], ...] = ()

    def __call__(self, tokens: float) -> float:
        m = max(float(tokens), 1e-9)
        if self.points:
            return self._interpolate(m)
        return max(self.floor_flops_s, self.peak_flops_s * m / (m + self.half_saturation_m))

    def _interpolate(self, m: float) -> float:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        if m <= xs[0]:
            return ys[0]
        if m >= xs[-1]:
            return ys[-1]
        hi = bisect.bisect_left(xs, m)
        x0, x1 = xs[hi - 1], xs[hi]
        y0, y1 = ys[hi - 1], ys[hi]
        if x0 <= 0.0 or y0 <= 0.0 or y1 <= 0.0:
            frac = (m - x0) / (x1 - x0)
            return y0 + (y1 - y0) * frac
        # log-log interpolation: efficiency curves are close to a power law
        frac = math.log(m / x0) / math.log(x1 / x0)
        return math.exp(math.log(y0) + frac * (math.log(y1) - math.log(y0)))

    @classmethod
    def from_points(cls, points: Sequence[Tuple[float, float]],
                    peak_flops_s: Optional[float] = None) -> "NarrowMatrixEfficiency":
        ordered = tuple(sorted((float(m), float(f)) for m, f in points))
        peak = peak_flops_s if peak_flops_s is not None else max(f for _, f in ordered)
        return cls(peak_flops_s=peak, points=ordered)


@dataclass(frozen=True)
class NarrowBandwidth:
    """``BW(M)``: streaming bandwidth actually reached by a weight-bound GEMV.

    At ``M = 1`` a batch-one decode step is latency-bound and reaches only a
    fraction of the calibrated peak; ``half_saturation_m`` is measured, not
    assumed.
    """

    peak_bytes_s: float
    half_saturation_m: float = 3.0

    def __call__(self, tokens: float) -> float:
        m = max(float(tokens), 1e-9)
        return self.peak_bytes_s * m / (m + self.half_saturation_m)


@dataclass(frozen=True)
class HardwareLevel:
    """Calibrated device constants for one GPU/engine combination."""

    name: str
    bandwidth: NarrowBandwidth
    efficiency: NarrowMatrixEfficiency
    attn_bandwidth_bytes_s: float
    tau_ar_s: float
    tau_spec_s: float
    tau_spec_per_draft_s: float = 0.0

    def tau_spec(self, gamma: int) -> float:
        return self.tau_spec_s + gamma * self.tau_spec_per_draft_s

    def with_bandwidth_scale(self, scale: float) -> "HardwareLevel":
        if scale <= 0.0:
            raise ValueError("bandwidth scale must be positive")
        return replace(
            self,
            bandwidth=NarrowBandwidth(self.bandwidth.peak_bytes_s * scale,
                                      self.bandwidth.half_saturation_m),
            attn_bandwidth_bytes_s=self.attn_bandwidth_bytes_s * scale,
        )


@dataclass(frozen=True)
class SeqContext:
    """KV-cache context of a batch, with the per-sequence / full-batch ambiguity removed.

    ``T_attn`` reads one K/V entry per *resident* token, so the traffic is
    ``sum_i t_i + B*k``: the sum over the ``B`` sequences of their current
    context lengths plus the ``k`` new tokens each sequence appends.  Passing a
    per-request average ``t`` for a batch of ``B`` silently drops the factor of
    ``B`` (``B*t + B*k`` vs ``t + B*k``), which is a 16x error at ``B=16``.

    This type makes the convention explicit and single-sourced:

    * :meth:`shared` -- every sequence shares the same context length ``t``
      (``B=1``, identical-prompt batches, and every per-prompt prediction);
    * :meth:`from_lengths` -- a heterogeneous batch given per-sequence
      ``t_i``; the stored quantity is ``sum_i t_i``;
    * :meth:`from_mean` -- a *measured* batch row that only logged the mean
      per-request context; the stored quantity is ``B * mean`` and
      ``source`` records that this is a reconstruction, not a logged sum.

    ``total_context`` is always ``sum_i t_i``, and that is what ``t_attn``
    consumes.
    """

    batch: int
    total_context: float
    per_sequence: Optional[float] = None      # ``t`` when the batch is uniform
    source: str = "shared"                    # shared | per_sequence | mean_x_batch

    def __post_init__(self) -> None:
        if self.batch < 1:
            raise ValueError("batch must be >= 1")
        if self.total_context < 0.0:
            raise ValueError("sum_i t_i must be non-negative")
        if self.per_sequence is not None and self.per_sequence < 0.0:
            raise ValueError("per-sequence context must be non-negative")

    @classmethod
    def shared(cls, batch: int, context_tokens: float) -> "SeqContext":
        """Uniform ``t`` for all ``B`` sequences: ``sum_i t_i = B * t``."""
        return cls(batch=int(batch), total_context=float(batch) * float(context_tokens),
                   per_sequence=float(context_tokens), source="shared")

    @classmethod
    def from_lengths(cls, lengths: Sequence[float]) -> "SeqContext":
        """Heterogeneous ``t_i`` -- the only form that logs the true ``sum_i t_i``."""
        values = [float(value) for value in lengths]
        if not values:
            raise ValueError("need at least one sequence")
        mean = sum(values) / len(values)
        uniform = all(value == values[0] for value in values)
        return cls(batch=len(values), total_context=sum(values),
                   per_sequence=mean, source="shared" if uniform else "per_sequence")

    @classmethod
    def from_mean(cls, batch: int, mean_context_tokens: float) -> "SeqContext":
        """Reconstruct ``sum_i t_i = B * mean`` from a logged per-request average."""
        mean = float(mean_context_tokens)
        return cls(batch=int(batch), total_context=float(batch) * mean,
                   per_sequence=mean, source="mean_x_batch")

    @property
    def mean_context(self) -> float:
        return self.total_context / float(self.batch)

    def with_growth(self, extra_tokens: float) -> "SeqContext":
        """Same batch, every sequence ``extra_tokens`` longer (decode growth)."""
        return SeqContext(batch=self.batch,
                          total_context=self.total_context + self.batch * float(extra_tokens),
                          per_sequence=(self.per_sequence + float(extra_tokens)
                                        if self.per_sequence is not None else None),
                          source=self.source)

    def kv_tokens(self, k: float) -> float:
        """KV entries touched by one step: ``sum_i t_i + B*k``."""
        return self.total_context + self.batch * float(k)

    def as_dict(self) -> dict:
        return {
            "batch": self.batch,
            "total_context_tokens": self.total_context,
            "per_sequence_context_tokens": self.per_sequence,
            "mean_context_tokens": self.mean_context,
            "convention": "sum_i t_i + B*k",
            "source": self.source,
        }


def coerce_context(batch: int, context: object) -> SeqContext:
    """Accept a :class:`SeqContext`, a per-sequence length, or a sequence of them.

    A bare number keeps the historical per-*sequence* meaning (every sequence has
    the same ``t``), which is what ``B=1`` and identical-prompt batches are.  A
    batch of *means* must go through :meth:`SeqContext.from_mean` so the caller
    states that it is reconstructing a sum instead of reporting one.
    """
    if isinstance(context, SeqContext):
        if context.batch != int(batch):
            raise ValueError(
                f"SeqContext batch {context.batch} != step batch {batch}")
        return context
    if isinstance(context, (list, tuple)):
        if len(context) != int(batch):
            raise ValueError(
                f"{len(context)} per-sequence contexts for batch {batch}")
        return SeqContext.from_lengths(context)
    if isinstance(context, (int, float)):
        return SeqContext.shared(int(batch), float(context))
    raise TypeError(f"unsupported context spec: {type(context).__name__}")


@dataclass(frozen=True)
class StepTerms:
    """``T_step = T_linear + T_attn + T_head + tau_step`` for one engine step."""

    tokens: float
    t_linear: float
    t_attn: float
    t_head: float
    tau_step: float

    @property
    def total(self) -> float:
        return self.t_linear + self.t_attn + self.t_head + self.tau_step

    def as_dict(self) -> dict:
        return {
            "tokens": self.tokens,
            "t_linear_ms": 1e3 * self.t_linear,
            "t_attn_ms": 1e3 * self.t_attn,
            "t_head_ms": 1e3 * self.t_head,
            "tau_step_ms": 1e3 * self.tau_step,
            "total_ms": 1e3 * self.total,
        }


@dataclass(frozen=True)
class OperatorRoofline:
    """Operator-separated single-step model (no fused ``max(...)`` over operators)."""

    shape: ModelShape
    hardware: HardwareLevel
    # per-instance memo of step terms; the solver evaluates the same shape hundreds
    # of times while bisecting a boundary
    _step_cache: Dict[Tuple[int, float, float, float], "StepTerms"] = field(
        default_factory=dict, compare=False, repr=False)

    def t_linear(self, tokens: float) -> float:
        memory = self.shape.linear_weight_bytes / self.hardware.bandwidth(tokens)
        compute = (self.shape.linear_flops_per_token * tokens + self.shape.dequant_flops()) / \
            self.hardware.efficiency(tokens)
        return max(memory, compute)

    def t_head(self, tokens: float) -> float:
        memory = self.shape.head_weight_bytes / self.hardware.bandwidth(tokens)
        compute = self.shape.head_flops(tokens) / self.hardware.efficiency(tokens)
        return max(memory, compute)

    def t_attn(self, batch: int, context: object, k: float) -> float:
        """KV read of ``sum_i t_i`` resident tokens plus ``B*k`` new writes.

        ``context`` is a :class:`SeqContext`, or a per-sequence ``t`` / list of
        ``t_i`` that :func:`coerce_context` lifts into one.  There is no code
        path that takes a *per-request average* for a batch > 1: the average
        has to be turned into ``B * mean`` explicitly at the call site.
        """
        if batch < 1:
            raise ValueError("batch must be >= 1")
        resolved = coerce_context(batch, context)
        moved = self.shape.kv_bytes_per_token * resolved.kv_tokens(k)
        return moved / self.hardware.attn_bandwidth_bytes_s

    def step(self, batch: int, context_tokens: object, k: float,
             tau_step: float = 0.0) -> StepTerms:
        resolved = coerce_context(batch, context_tokens)
        key = (batch, resolved.total_context, k, tau_step)
        cached = self._step_cache.get(key)
        if cached is not None:
            return cached
        tokens = float(batch) * float(k)
        terms = StepTerms(
            tokens=tokens,
            t_linear=self.t_linear(tokens),
            t_attn=self.t_attn(batch, context_tokens, k),
            t_head=self.t_head(tokens),
            tau_step=tau_step,
        )
        self._step_cache[key] = terms
        return terms

    def step_seconds(self, batch: int, context_tokens: float, k: float,
                     tau_step: float = 0.0) -> float:
        return self.step(batch, context_tokens, k, tau_step).total

    def arithmetic_intensity(self, batch: int, context_tokens: object, k: float) -> float:
        """Verify-step FLOP/Byte, for the ``B_crit`` narrative."""
        resolved = coerce_context(batch, context_tokens)
        tokens = float(batch) * float(k)
        flops = self.shape.linear_flops_per_token * tokens + self.shape.head_flops(tokens)
        moved = (self.shape.linear_weight_bytes + self.shape.head_weight_bytes
                 + self.shape.kv_bytes_per_token * resolved.kv_tokens(k))
        return flops / moved

    def achievable_intensity(self, tokens: float) -> float:
        """``F_eff(M) / BW_linear(M)``: the kernel's own FLOP/Byte ceiling."""
        return self.hardware.efficiency(tokens) / self.hardware.bandwidth(tokens)


@dataclass(frozen=True)
class RoundTerms:
    """Per-round cost accounting for ``gamma`` drafts plus one verification."""

    batch: int
    context_tokens: float
    gamma: int
    mean_yield: float
    t_draft: float
    t_verify: float
    tau_round: float
    t_ar_step: float

    @property
    def total(self) -> float:
        return self.t_draft + self.t_verify + self.tau_round

    @property
    def speedup(self) -> float:
        return self.mean_yield * self.t_ar_step / self.total

    @property
    def tokens_per_second(self) -> float:
        return self.batch * self.mean_yield / self.total

    def as_dict(self) -> dict:
        return {
            "batch": self.batch,
            "context_tokens": self.context_tokens,
            "gamma": self.gamma,
            "mean_yield": self.mean_yield,
            "t_draft_ms": 1e3 * self.t_draft,
            "t_verify_ms": 1e3 * self.t_verify,
            "tau_round_ms": 1e3 * self.tau_round,
            "t_round_ms": 1e3 * self.total,
            "t_ar_step_ms": 1e3 * self.t_ar_step,
            "speedup": self.speedup,
            "tokens_per_second": self.tokens_per_second,
        }


class SpecDecoder:
    """Draft/verify cost model with an explicit, auditable overhead budget.

    ``spec=True`` charges the ``gamma`` draft forwards (each a full engine step on
    the draft model), one target verification over ``gamma + 1`` tokens, and the
    round overhead ``tau_spec(gamma)``.  The AR baseline charges one target step
    plus ``tau_ar``.  Nothing is shared between the two paths, so the speed-ratio
    is dimensionally consistent by construction.
    """

    def __init__(self, target: ModelShape, draft: ModelShape, hardware: HardwareLevel,
                 survival: Optional[PrefixSurvival] = None,
                 draft_step_tau: float = 0.0, verify_step_tau: float = 0.0) -> None:
        self.target = OperatorRoofline(target, hardware)
        self.draft = OperatorRoofline(draft, hardware)
        self.hardware = hardware
        self.survival = survival or PrefixSurvival.constant(0.8, ARCHIVE_GAMMA)
        self.draft_step_tau = draft_step_tau
        self.verify_step_tau = verify_step_tau
        self._round_cache: Dict[Tuple[int, float, int, PrefixSurvival], RoundTerms] = {}

    # -- cost terms ---------------------------------------------------------
    def draft_round_seconds(self, batch: int, context_tokens: float, gamma: int) -> float:
        return sum(
            self.draft.step_seconds(batch, context_tokens + j, 1.0, self.draft_step_tau)
            for j in range(gamma)
        )

    def verify_seconds(self, batch: int, context_tokens: float, gamma: int) -> float:
        return self.target.step_seconds(batch, context_tokens, gamma + 1, self.verify_step_tau)

    def ar_step_seconds(self, batch: int, context_tokens: float) -> float:
        return self.target.step_seconds(batch, context_tokens, 1.0, self.hardware.tau_ar_s)

    def round_terms(self, batch: int, context_tokens: float, gamma: int,
                    survival: Optional[PrefixSurvival] = None) -> RoundTerms:
        curve = survival or self.survival
        key = (batch, context_tokens, gamma, curve)
        cached = self._round_cache.get(key)
        if cached is not None:
            return cached
        terms = RoundTerms(
            batch=batch,
            context_tokens=context_tokens,
            gamma=gamma,
            mean_yield=curve.mean_yield(),
            t_draft=self.draft_round_seconds(batch, context_tokens, gamma),
            t_verify=self.verify_seconds(batch, context_tokens, gamma),
            tau_round=self.hardware.tau_spec(gamma),
            t_ar_step=self.ar_step_seconds(batch, context_tokens),
        )
        self._round_cache[key] = terms
        return terms

    # -- rates -------------------------------------------------------------
    def speedup(self, batch: int, context_tokens: float, gamma: int,
                survival: Optional[PrefixSurvival] = None) -> float:
        return self.round_terms(batch, context_tokens, gamma, survival).speedup

    def ar_tokens_per_second(self, batch: int, context_tokens: float) -> float:
        return batch / self.ar_step_seconds(batch, context_tokens)

    def spec_tokens_per_second(self, batch: int, context_tokens: float, gamma: int,
                               survival: Optional[PrefixSurvival] = None) -> float:
        return self.round_terms(batch, context_tokens, gamma, survival).tokens_per_second

    # -- stop-time distribution -------------------------------------------
    def expected_rounds(self, target_tokens: int,
                        survival: Optional[PrefixSurvival] = None) -> float:
        """``E[R(L)]`` for ``R(L) = inf{r : sum_{u<=r} Y_u >= L - 1}``.

        Prefill already produced token 1, so only ``L - 1`` tokens require
        decoding; the stopping time is *not* ``ceil((L-1)/E[Y])`` because ``Y`` is
        random.  The DP is exact for independent rounds.
        """
        need = max(target_tokens - 1, 0)
        if need == 0:
            return 0.0
        curve = survival or self.survival
        commits = curve.commit_distribution()
        alive: Dict[int, float] = {0: 1.0}
        expected = 0.0
        for round_index in range(1, need + 1):
            nxt: Dict[int, float] = {}
            for committed, mass in alive.items():
                for yielded, prob in commits:
                    if prob <= 0.0:
                        continue
                    new_done = committed + yielded
                    if new_done >= need:
                        expected += mass * prob * round_index
                    else:
                        nxt[new_done] = nxt.get(new_done, 0.0) + mass * prob
            alive = nxt
            if not alive:
                break
        total = sum(alive.values())
        if total > 1e-12:
            raise ArithmeticError("commit distribution never reaches the target length")
        return expected

    def spec_cost_profile(self, lengths: Sequence[int], context_tokens: float,
                          gamma: int, batch: int = 1,
                          survival: Optional[PrefixSurvival] = None) -> Dict[int, float]:
        """Expected speculative wall-clock for several output lengths in one pass.

        The unabsorbed mass ``mass_r(c)`` (probability of standing at ``c`` committed
        tokens after ``r`` rounds) does not depend on the target length, so a single
        DP yields ``E[T_spec(L)]`` for every ``L`` in ``lengths`` at once.  Each round
        costs whatever the operator model says at the context it actually runs with,
        i.e. ``t0 + c``.
        """
        wanted = sorted(set(int(length) for length in lengths))
        curve = survival or self.survival
        commits = curve.commit_distribution()
        max_need = max(wanted) - 1
        if max_need <= 0:
            return {length: 0.0 for length in wanted}
        accum = [0.0] * (max_need + 1)
        mass: Dict[int, float] = {0: 1.0}
        for _ in range(1, max_need + 1):
            weighted = [0.0] * max_need
            for committed, m in mass.items():
                if committed < max_need:
                    weighted[committed] = m * self.round_terms(
                        batch, context_tokens + committed, gamma, curve).total
            running = 0.0
            for need in range(1, max_need + 1):
                running += weighted[need - 1]
                accum[need] += running
            nxt: Dict[int, float] = {}
            for committed, m in mass.items():
                for yielded, prob in commits:
                    if prob <= 0.0:
                        continue
                    done = committed + yielded
                    if done < max_need:
                        nxt[done] = nxt.get(done, 0.0) + m * prob
            mass = nxt
            if not mass:
                break
        return {length: accum[length - 1] for length in wanted}

    def ar_cost_profile(self, lengths: Sequence[int], context_tokens: float,
                        batch: int = 1) -> Dict[int, float]:
        """Expected AR wall-clock for several output lengths (``L - 1`` decode steps)."""
        wanted = sorted(set(int(length) for length in lengths))
        max_need = max(wanted) - 1
        prefix = [0.0] * (max(max_need, 0) + 1)
        running = 0.0
        for step in range(max_need):
            running += self.ar_step_seconds(batch, context_tokens + step)
            prefix[step + 1] = running
        return {length: prefix[max(length - 1, 0)] for length in wanted}

    def expected_total_seconds(self, target_tokens: int, context_tokens: float,
                               gamma: int, batch: int = 1,
                               survival: Optional[PrefixSurvival] = None,
                               speculative: bool = True) -> float:
        """Expected wall-clock for ``L`` output tokens at batch 1 (sequence view)."""
        if speculative:
            return self.spec_cost_profile([target_tokens], context_tokens, gamma,
                                          batch, survival)[target_tokens]
        return self.ar_cost_profile([target_tokens], context_tokens, batch)[target_tokens]


# ---------------------------------------------------------------------------
# 5. The three boundaries
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Boundary:
    name: str
    regime: str
    value: Optional[float]
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"boundary": self.name, "regime": self.regime, "value": self.value,
                **self.details}


class Boundaries:
    """Solve the three dimensionally consistent boundaries of the plan (section 2.3)."""

    def __init__(self, decoder: SpecDecoder) -> None:
        self.decoder = decoder

    # -- (1) bandwidth / overhead ------------------------------------------
    def bandwidth_overhead(self, gamma: int, context_tokens: float,
                           batch: int = 1,
                           survival: Optional[PrefixSurvival] = None,
                           scale_low: float = 1e-3, scale_high: float = 1e3) -> Boundary:
        """Closed form of the weight-dominated limit, verified numerically.

        With ``A = mu - 1 - gamma * W_D / W_T`` and ``B = tau_spec(gamma) - mu * tau_AR``:

        * ``A > 0, B > 0`` -> speculation wins *below* ``BW* = A * W_T / B``
          (bandwidth-bound regime),
        * ``A > 0, B <= 0`` -> speculation always wins,
        * ``A <= 0, B < 0`` -> only above ``BW* = |A| * W_T / |B|`` (overhead-bound),
        * ``A <= 0, B >= 0`` -> never.
        """
        curve = survival or self.decoder.survival
        mu = curve.mean_yield()
        terms = self.decoder.round_terms(batch, context_tokens, gamma, curve)
        w_target = self.decoder.target.shape.weight_to_token_ratio
        w_draft = self.decoder.draft.shape.weight_to_token_ratio
        tau_spec = self.decoder.hardware.tau_spec(gamma)
        tau_ar = self.decoder.hardware.tau_ar_s
        a = mu - 1.0 - gamma * w_draft / w_target
        b = tau_spec - mu * tau_ar
        nominal_bw = self.decoder.hardware.bandwidth.peak_bytes_s
        if a > 0.0 and b > 0.0:
            regime = "spec_wins_below_bandwidth"
            bw_star = a * w_target / b
        elif a > 0.0:
            regime = "spec_always_wins"
            bw_star = None
        elif b < 0.0:
            regime = "spec_wins_above_bandwidth"
            bw_star = abs(a) * w_target / abs(b)
        else:
            regime = "spec_never_wins"
            bw_star = None

        numeric = self._solve_bandwidth_root(gamma, context_tokens, batch, curve,
                                             scale_low, scale_high)
        return Boundary(
            name="bandwidth_overhead",
            regime=regime,
            value=bw_star,
            details={
                "gamma": gamma,
                "mean_yield": mu,
                "W_target_bytes": w_target,
                "W_draft_bytes": w_draft,
                "W_draft_over_W_target": w_draft / w_target,
                "A_mu_minus_1_minus_gamma_Wd_over_Wt": a,
                "B_tau_spec_minus_mu_tau_ar_s": b,
                "tau_spec_s": tau_spec,
                "tau_ar_s": tau_ar,
                "nominal_bandwidth_bytes_s": nominal_bw,
                "closed_form_bytes_s": bw_star,
                "numeric_bytes_s": numeric,
                "closed_form_vs_numeric_relative_gap": (
                    bw_star / numeric - 1.0 if (bw_star and numeric) else None
                ),
                "round_terms": terms.as_dict(),
                "zero_overhead_min_yield": 1.0 + gamma * w_draft / w_target,
                "note": "closed form = weight-dominated limit; numeric = full operator model",
            },
        )

    def _solve_bandwidth_root(self, gamma: int, context_tokens: float, batch: int,
                              curve: PrefixSurvival, low: float, high: float) -> Optional[float]:
        """Bisect ``speedup(scale * BW_nominal) == 1`` in log-space."""
        nominal = self.decoder.hardware.bandwidth.peak_bytes_s
        base_hw = self.decoder.hardware

        def probe(scale: float) -> float:
            local = SpecDecoder(self.decoder.target.shape, self.decoder.draft.shape,
                               base_hw.with_bandwidth_scale(scale), curve,
                               self.decoder.draft_step_tau, self.decoder.verify_step_tau)
            return local.speedup(batch, context_tokens, gamma, curve) - 1.0

        f_low, f_high = probe(low), probe(high)
        if f_low * f_high > 0.0:
            return None
        lo, hi = math.log(low), math.log(high)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if probe(math.exp(mid)) * f_low > 0.0:
                lo = mid
            else:
                hi = mid
        return math.exp(0.5 * (lo + hi)) * nominal

    # -- (2) batch knee -----------------------------------------------------
    def batch_critical(self, gamma: int, context_tokens: float,
                       survival: Optional[PrefixSurvival] = None,
                       batch_max: int = 64,
                       search_max: Optional[int] = None) -> Boundary:
        """Smallest integer batch at which speculation stops paying.

        ``batch_max`` is the *reported* grid (the measured ``B in 1..64`` sweep).
        The crossing search itself continues geometrically to ``search_max``
        (default ``64 * batch_max``) so that a regime label is never an artefact
        of truncating the search at the reported grid: with the operator KV term
        ``sum_i t_i + B*k`` the speedup is not monotone in ``B`` (``t_i`` is a
        constant *per sequence*, so at large ``B`` the batch-token terms shrink
        relative to KV traffic), and a crossing can sit beyond ``batch_max``.
        """
        curve = survival or self.decoder.survival
        grid = list(range(1, batch_max + 1))
        speed_at = lambda b: self.decoder.speedup(b, context_tokens, gamma, curve)  # noqa: E731
        speeds = {b: speed_at(b) for b in grid}
        limit = int(search_max or max(batch_max, 64) * 64)
        search = list(grid)
        while search[-1] < limit:
            search.append(min(limit, search[-1] * 2))
        crossing = next((b for b in search if b > 1 and speed_at(b) < 1.0), None)
        if speeds[1] < 1.0:
            b_int, regime = 1, "spec_never_wins"
            crossing = 1
        elif crossing is None:
            b_int, regime = None, "spec_wins_to_batch_max"
        else:
            # refine the coarse doubling grid to the first integer that loses
            lo, hi = 1, crossing
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if speed_at(mid) >= 1.0:
                    lo = mid
                else:
                    hi = mid
            b_int, regime = hi, "spec_wins_below_batch"
        continuous = None
        if b_int is not None and b_int > 1 and speeds[1] >= 1.0:
            lo, hi = float(b_int - 1), float(b_int)
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if speed_at(mid) >= 1.0:
                    lo = mid
                else:
                    hi = mid
            continuous = 0.5 * (lo + hi)
        verify_ai = self.decoder.target.arithmetic_intensity(
            b_int or 1, context_tokens, gamma + 1)
        kernel_ai = self.decoder.target.achievable_intensity(float((b_int or 1) * (gamma + 1)))
        return Boundary(
            name="batch_critical",
            regime=regime,
            value=float(b_int) if b_int is not None else None,
            details={
                "gamma": gamma,
                "context_tokens": context_tokens,
                "continuous_B": continuous,
                "speedup_by_batch": {str(b): speeds[b] for b in grid},
                "speedup_at_batch_1": speeds[1],
                "search_max_batch": limit,
                "crossing_inside_reported_grid": (
                    b_int is not None and b_int <= batch_max),
                "verify_arithmetic_intensity": verify_ai,
                "kernel_intensity_ceiling": kernel_ai,
                "note": ("an integer batch is reported, with the continuous crossing "
                         "for reference; the search is not truncated at batch_max"),
            },
        )

    # -- (3) output-length threshold ---------------------------------------
    def length_critical(self, gamma: int, context_tokens: int,
                        survival: Optional[PrefixSurvival] = None,
                        length_max: int = 256, batch: int = 1) -> Boundary:
        """Smallest ``L`` where speculation pays off, with the ``L-1`` first-token credit.

        ``R(L) = inf{r : sum_{u<=r} Y_u >= L-1}`` is a stopping time over random
        per-round yields, so ``E[T_spec(L)]`` is computed by DP rather than by
        ``ceil((L-1)/E[Y])`` rounds, and each round is priced at its own context.
        """
        curve = survival or self.decoder.survival
        lengths = list(range(2, length_max + 1))
        spec_costs = self.decoder.spec_cost_profile(lengths, context_tokens, gamma,
                                                   batch, curve)
        ar_costs = self.decoder.ar_cost_profile(lengths, context_tokens, batch)
        profile = []
        crit = None
        for length in lengths:
            ar = ar_costs[length]
            spec = spec_costs[length]
            ratio = ar / spec if spec else float("inf")
            if crit is None and ratio >= 1.0:
                crit = length
            if length <= 8 or length % 16 == 0 or length == length_max:
                profile.append({"L": length, "ar_s": ar, "spec_s": spec, "speedup": ratio,
                                "E_rounds": self.decoder.expected_rounds(length, curve),
                                "ceil_L_minus_1_over_mu": math.ceil(
                                    (length - 1) / curve.mean_yield())})
        mean_yield = curve.mean_yield()
        return Boundary(
            name="length_critical",
            regime="spec_wins_from_length" if crit is not None else "spec_never_wins",
            value=float(crit) if crit is not None else None,
            details={
                "gamma": gamma,
                "context_tokens": context_tokens,
                "mean_yield": mean_yield,
                "first_token_credit": "prefill supplies token 1, so only L-1 decode steps",
                "profile": profile,
                "asymptotic_speedup": self.decoder.speedup(batch, context_tokens, gamma, curve),
                "note": "E[R(L)] is a stopping time over random per-round yields, not a ceiling",
            },
        )


# ---------------------------------------------------------------------------
# 6. Same-budget lookup baseline and evaluation metrics
# ---------------------------------------------------------------------------


@dataclass
class LookupTableBaseline:
    """Bucketed lookup with the *same calibration budget* as the analytic model.

    ``budget`` caps how many measured points may enter the table.  The analytic
    roofline has a handful of free constants (``tau_ar``, ``tau_spec`` per gamma,
    ``F_eff`` breakpoints, ``BW``), so giving the lookup table exactly that many
    measurements is the honest comparison the plan asks for.
    """

    context_edges: Tuple[float, ...] = (512.0, 2048.0, 8192.0)
    batch_edges: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
    gammas: Tuple[int, ...] = (1, 2, 3, 5, 8)
    budget: Optional[int] = 8
    fallback_speedup: float = 1.0
    table: Dict[Tuple[int, int, int], float] = field(default_factory=dict)
    n_used: int = 0

    @staticmethod
    def _bucket(value: float, edges: Sequence[float]) -> int:
        return bisect.bisect_right(list(edges), value)

    def key(self, batch: float, context_tokens: float, gamma: int) -> Tuple[int, int, int]:
        return (self._bucket(batch, self.batch_edges),
                self._bucket(context_tokens, self.context_edges), int(gamma))

    def nearest_key(self, batch: float, context_tokens: float,
                    gamma: int) -> Optional[Tuple[int, int, int]]:
        if not self.table:
            return None
        target = (self.key(batch, context_tokens, gamma))
        best, best_distance = None, float("inf")
        for candidate in self.table:
            distance = sum(
                (math.log1p(abs(candidate[i] - target[i]))) ** 2 for i in range(3)
            )
            if distance < best_distance:
                best, best_distance = candidate, distance
        return best

    def fit(self, records: Sequence[Mapping[str, float]]) -> "LookupTableBaseline":
        self.table.clear()
        self.n_used = 0
        buckets: Dict[Tuple[int, int, int], List[float]] = {}
        for record in records:
            if self.budget is not None and self.n_used >= self.budget:
                break
            key = self.key(record["batch"], record["context_tokens"], record["gamma"])
            buckets.setdefault(key, []).append(float(record["speedup"]))
            self.n_used += 1
        for key, values in buckets.items():
            self.table[key] = mean(values)
        return self

    def predict(self, batch: float, context_tokens: float, gamma: int) -> float:
        key = self.key(batch, context_tokens, gamma)
        if key in self.table:
            return self.table[key]
        nearest = self.nearest_key(batch, context_tokens, gamma)
        return self.table[nearest] if nearest is not None else self.fallback_speedup


def mape(predicted: Sequence[float], actual: Sequence[float]) -> float:
    terms = [abs(p - a) / abs(a) for p, a in zip(predicted, actual) if a != 0.0]
    return mean(terms) if terms else float("nan")


def r2_score(predicted: Sequence[float], actual: Sequence[float]) -> float:
    if len(actual) < 2:
        return float("nan")
    mu = mean(actual)
    ss_res = sum((a - p) ** 2 for p, a in zip(predicted, actual))
    ss_tot = sum((a - mu) ** 2 for a in actual)
    return 1.0 - ss_res / ss_tot if ss_tot else float("nan")


def direction_error_rate(predicted: Sequence[float], actual: Sequence[float]) -> float:
    """Fraction of samples where the model mislabels ``spec faster`` vs ``AR faster``."""
    if not actual:
        return float("nan")
    wrong = sum(1 for p, a in zip(predicted, actual) if (p >= 1.0) != (a >= 1.0))
    return wrong / len(actual)


def misfire_overhead_ms(predicted: Sequence[float], actual: Sequence[float],
                        spec_ms: Sequence[float], ar_ms: Sequence[float]) -> dict:
    """Cost of switching speculation on when it actually loses.

    Reported as the mean extra milliseconds per request over *all* evaluated
    requests (so a policy that fires often is penalised for each misfire) plus
    the per-misfire average.
    """
    extra = [
        max(0.0, s - a) for p, actual_speedup, s, a
        in zip(predicted, actual, spec_ms, ar_ms) if (p >= 1.0) and (actual_speedup < 1.0)
    ]
    return {
        "misfires": len(extra),
        "mean_extra_ms_per_request": (
            sum(extra) / len(predicted) if predicted else 0.0
        ),
        "mean_extra_ms_per_misfire": mean(extra) if extra else 0.0,
        "worst_extra_ms": max(extra) if extra else 0.0,
    }


def evaluate_predictions(predicted: Sequence[float], actual: Sequence[float],
                         spec_ms: Optional[Sequence[float]] = None,
                         ar_ms: Optional[Sequence[float]] = None) -> dict:
    out = {
        "n": len(actual),
        "mape": mape(predicted, actual),
        "r2": r2_score(predicted, actual),
        "direction_error_rate": direction_error_rate(predicted, actual),
        "mae_speedup": mean([abs(p - a) for p, a in zip(predicted, actual)]) if actual else float("nan"),
    }
    if spec_ms is not None and ar_ms is not None:
        out["misfire"] = misfire_overhead_ms(predicted, actual, spec_ms, ar_ms)
    return out


def compare_predictors(predictions: Mapping[str, Sequence[float]], actual: Sequence[float],
                       spec_ms: Optional[Sequence[float]] = None,
                       ar_ms: Optional[Sequence[float]] = None) -> dict:
    return {
        name: evaluate_predictions(values, actual, spec_ms, ar_ms)
        for name, values in predictions.items()
    }


# ---------------------------------------------------------------------------
# 7. Synthetic calibration self-check (no hardware, deterministic)
# ---------------------------------------------------------------------------


#: Placeholder constants for the self-check.  ``237 GB/s`` is the measured T4
#: streaming bandwidth of ``results/bandwidth-results.json``; the two overheads
#: and the ``F_eff`` half-saturation are chosen so that all three boundaries are
#: interior, which is what makes the solvers testable before Stage 1 exists.
#: ``profile_hardware.py`` replaces every one of them with a measurement.
SYNTHETIC_HARDWARE = dict(
    peak_bytes_s=237e9,
    bandwidth_half_saturation_m=2.5,
    peak_flops_s=65e12,
    efficiency_half_saturation_m=32.0,
    tau_ar_s=11e-3,
    tau_spec_s=40e-3,
    tau_spec_per_draft_s=1.5e-3,
    acceptance=0.78,
)


def _synthetic_hardware() -> HardwareLevel:
    return HardwareLevel(
        name="synthetic-placeholder",
        bandwidth=NarrowBandwidth(SYNTHETIC_HARDWARE["peak_bytes_s"],
                                  SYNTHETIC_HARDWARE["bandwidth_half_saturation_m"]),
        efficiency=NarrowMatrixEfficiency(SYNTHETIC_HARDWARE["peak_flops_s"],
                                          SYNTHETIC_HARDWARE["efficiency_half_saturation_m"]),
        attn_bandwidth_bytes_s=SYNTHETIC_HARDWARE["peak_bytes_s"],
        tau_ar_s=SYNTHETIC_HARDWARE["tau_ar_s"],
        tau_spec_s=SYNTHETIC_HARDWARE["tau_spec_s"],
        tau_spec_per_draft_s=SYNTHETIC_HARDWARE["tau_spec_per_draft_s"],
    )


def weight_dominated_hardware(scale: float = 1.0) -> HardwareLevel:
    """Degenerate device where the closed form of the BW boundary is exact.

    ``BW(M) = peak`` (no narrow-shape saturation), infinite compute headroom and
    no attention traffic: only weight streaming and the two ``tau`` constants
    remain, which is precisely the approximation behind the closed form.
    """
    return HardwareLevel(
        name="weight-dominated",
        bandwidth=NarrowBandwidth(peak_bytes_s=237e9 * scale, half_saturation_m=0.0),
        efficiency=NarrowMatrixEfficiency(peak_flops_s=1e18, half_saturation_m=0.0),
        attn_bandwidth_bytes_s=1e18,
        tau_ar_s=11e-3,
        tau_spec_s=40e-3,
        tau_spec_per_draft_s=1.5e-3,
    )


def synthetic_survival(acceptance: Optional[float] = None) -> PrefixSurvival:
    return PrefixSurvival.constant(
        SYNTHETIC_HARDWARE["acceptance"] if acceptance is None else acceptance, 3)


def synthetic_calibration(n_points: int = 24, seed: int = 7) -> List[dict]:
    """Deterministic (batch, context, gamma) grid with speedups from a hidden truth.

    Used by ``bounds`` and by the unit tests to check that the solver hits
    ``speedup == 1`` exactly and that the lookup baseline behaves as promised.
    Values are *synthetic placeholders*: Stage 1 replaces them with
    ``profile_hardware.py`` output.
    """
    rng = random.Random(seed)
    hardware = _synthetic_hardware()
    survival = synthetic_survival()
    decoder = SpecDecoder(ModelShape.qwen_1_5b(), ModelShape.qwen_0_5b(), hardware, survival)
    records = []
    for i in range(n_points):
        batch = [1, 2, 4, 8, 16][i % 5]
        context = [128, 512, 2048, 8192][(i // 5) % 4]
        gamma = [1, 2, 3, 5, 8][(i // 3) % 5]
        terms = decoder.round_terms(batch, context, gamma)
        truth_spec_ms = 1e3 * terms.total
        truth_ar_ms = 1e3 * terms.mean_yield * decoder.ar_step_seconds(batch, context)
        # independent run-to-run noise on the two measured latencies
        spec_ms = truth_spec_ms * (1.0 + rng.gauss(0.0, 0.02))
        ar_ms = truth_ar_ms * (1.0 + rng.gauss(0.0, 0.02))
        records.append({
            "batch": batch,
            "context_tokens": context,
            "gamma": gamma,
            "speedup": ar_ms / spec_ms,
            "spec_ms": spec_ms,
            "ar_ms": ar_ms,
            "truth_speedup": terms.speedup,
        })
    return records


def closed_form_check(gamma: int = 3, batch: int = 1, context_tokens: float = 0.0) -> dict:
    """The closed form must equal the numeric root when only weights and taus matter."""
    survival = synthetic_survival()
    decoder = SpecDecoder(ModelShape.qwen_1_5b(), ModelShape.qwen_0_5b(),
                          weight_dominated_hardware(), survival)
    boundary = Boundaries(decoder).bandwidth_overhead(gamma, context_tokens, batch=batch)
    closed, numeric = boundary.value, boundary.details["numeric_bytes_s"]
    gap = abs(closed / numeric - 1.0) if (closed and numeric) else None
    return {
        "regime": boundary.regime,
        "closed_form_bytes_s": closed,
        "numeric_bytes_s": numeric,
        "relative_gap": gap,
        "passed": gap is not None and gap < 1e-6,
    }


def self_check(seed: int = 7) -> dict:
    """End-to-end sanity run of the model, the boundaries and the baseline."""
    hardware = _synthetic_hardware()
    survival = synthetic_survival()
    decoder = SpecDecoder(ModelShape.qwen_1_5b(), ModelShape.qwen_0_5b(), hardware, survival)
    bounds = Boundaries(decoder)
    bw = bounds.bandwidth_overhead(3, 512.0)
    batch = bounds.batch_critical(3, 512.0)
    length = bounds.length_critical(3, 512)
    records = synthetic_calibration(seed=seed)
    lookup = LookupTableBaseline(budget=8).fit(records[:8])
    queries = records[8:]
    analytic = [decoder.speedup(q["batch"], q["context_tokens"], q["gamma"]) for q in queries]
    table = [lookup.predict(q["batch"], q["context_tokens"], q["gamma"]) for q in queries]
    actual = [q["speedup"] for q in queries]
    return {
        "schema": "roofline-selfcheck/v1",
        "boundaries": {"bandwidth_overhead": bw.as_dict(),
                       "batch_critical": batch.as_dict(),
                       "length_critical": {k: v for k, v in length.as_dict().items() if k != "profile"}},
        "evaluation": compare_predictors(
            {"analytic": analytic, "lookup_same_budget": table}, actual,
            [q["spec_ms"] for q in queries], [q["ar_ms"] for q in queries]),
        "closed_form_check": closed_form_check(),
        "sample_round_terms": decoder.round_terms(1, 512, 3).as_dict(),
        "synthetic_constants": SYNTHETIC_HARDWARE,
        "note": "synthetic placeholder calibration; no GPU, no CCU",
    }


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------


def _print_audit_summary(report: Mapping[str, object]) -> None:
    survival = (report.get("prefix_survival") or {}).get("tasks", {})
    for dataset in sorted(survival):
        task = survival[dataset]
        pooled = task.get("pooled_spec") or {}
        if not pooled.get("available"):
            continue
        print(f"[{dataset}] gamma={pooled['gamma']} rounds={pooled['rounds']} "
              f"tokens/round={pooled['measured_round_yield']:.4f}")
        print(f"    eta=acc/draft={pooled['eta_accepted_over_drafted']:.6f} "
              f"(not a conditional acceptance rate)")
        print(f"    naive (1-a^(g+1))/(1-a) = {pooled['naive_geometric_yield']:.4f} "
              f"({100 * pooled['naive_relative_error']:+.2f}%)")
        print(f"    survival alpha={pooled['survival_alpha']:.6f} "
              f"S={[round(x, 4) for x in pooled['survival_curve']]} "
              f"mu={pooled['survival_yield']:.4f} "
              f"({100 * pooled['survival_relative_error']:+.6f}%)")
        jensen = pooled["jensen"]
        print(f"    Jensen gap={jensen['gap_tokens_per_round']:+.4f} tok/round "
              f"(CV={jensen['per_question_alpha_cv']:.3f})")
        goodput = (task.get("goodput") or {}).get("per_rate") or {}
        for condition, values in sorted(goodput.items()):
            print(f"    goodput {condition}: raw ratio={values['raw_tokens_s_ratio']:.4f} "
                  f"q/s ratio={values['questions_s_ratio']:.4f} "
                  f"inflation={values['raw_inflation_vs_questions']:.4f} "
                  f"-> corrected {values['effective_goodput_ratio']:.4f} "
                  f"(infl {values['effective_inflation_vs_questions']:.4f}, "
                  f"text matches {values['visible_text_matches']}/{values['n']})")
        native = task.get("native_consistency") or {}
        if native.get("available"):
            print(f"    native greedy: answer {native['answer_matches']}/{native['n']}  "
                  f"text {native['visible_text_matches']}/{native['n']}  "
                  f"hash {native['output_hash_matches']}/{native['n']}")
    metric_runs = report.get("metric_runs") or {}
    collapse = (metric_runs or {}).get("zero_acceptance_collapse") or {}
    print(f"[metric-runs] compile=True zero acceptance: "
          f"{collapse.get('accepted_total')}/{collapse.get('drafted_total')} "
          f"over {len(collapse.get('groups') or [])} group(s)")
    straggle = (metric_runs or {}).get("stragglers") or {}
    print(f"[metric-runs] batch straggler groups={len(straggle.get('groups') or [])} "
          f"max spread={straggle.get('max_spread_in_runs')}")
    throughput = (metric_runs or {}).get("throughput_csv_cross_check") or {}
    if throughput.get("worst_group"):
        worst = throughput["worst_group"]
        print(f"[throughput.csv] worst spread {worst['spread']:.2f}x at "
              f"mem={worst['mem_util']} compile={worst['compile']} B={worst['batch']} "
              f"{[round(x, 2) for x in worst['tokens_s']]}")
    weight = (report.get("weight_delivery") or {}).get("derived") or {}
    if weight:
        print(f"[weight-delivery] untracked lm_head share: target "
              f"{100 * weight['target_untracked_share']:.2f}% draft "
              f"{100 * weight['draft_untracked_share']:.2f}%")
    print()
    for check in report.get("checks", []):
        state = "PASS" if check["passed"] else "FAIL"
        print(f"  [{state}] {check['check']}: observed={check['observed']} "
              f"expected={check['expected']} tol={check['tolerance']}")
    print(f"\nall_checks_passed = {report.get('all_checks_passed')}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["audit", "splits", "bounds"], nargs="?", default="audit")
    parser.add_argument("--root", default=str(REPO_ROOT), help="repository root")
    parser.add_argument("--out", default=None, help="output path override")
    parser.add_argument("--json", action="store_true", help="print the full JSON payload")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()

    if args.command == "audit":
        report = build_audit_report(root)
        target = write_audit(root, Path(args.out) if args.out else None)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_audit_summary(report)
        print(f"\nwrote {target}")
        return 0 if report["all_checks_passed"] else 1
    if args.command == "splits":
        target = write_splits(root, Path(args.out) if args.out else None)
        splits = build_splits(root)
        for name, spec in splits["datasets"].items():
            if "dev_only" in spec:
                print(f"{name}: dev_only={spec['dev_only']['count']} "
                      f"calibration={spec['calibration']['count']} "
                      f"heldout={spec['heldout']['count']}")
            else:
                print(f"{name}: rule-based endpoint set ({spec.get('population')} items)")
        if args.json:
            print(json.dumps(splits, indent=2))
        print(f"\nwrote {target}")
        return 0
    payload = self_check()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

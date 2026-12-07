"""Shared helpers for the offline (CPU-only) paper audit pipeline.

Three modules build on this one, one per GitHub issue:

* ``code/paper_cross_gpu_audit.py``   -- issue #13 (cross-GPU throughput table)
* ``code/paper_quality_audit.py``     -- issue #16 (divergence + answer quality)
* ``code/paper_engine_signflip_audit.py`` -- issue #20 (L4 engine sign-flip)

Everything here is deliberately boring: standard library only, no torch, no
vLLM, no network.  The audits re-read *committed* artifacts and must run on any
machine, so the module never launches a GPU job and never invents a number.

Byte-exact file identity on Windows
-----------------------------------
The committed archives are written with LF endings and the hashes recorded in
the summaries/calibration are hashes of those LF bytes.  A Windows checkout
made with ``core.autocrlf=true`` rewrites text files to CRLF in the working
tree, so ``sha256(path.read_bytes())`` silently disagrees with the recorded
digest on that platform.  :func:`canonical_bytes` normalises CRLF to LF and
:func:`sha256_file` hashes the canonical bytes, which reproduces the committed
digest on both LF and CRLF checkouts.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import string
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
V2_DIR = RESULTS_DIR / "v2_paper"
PROSPECTIVE_DIR = V2_DIR / "prospective"

CI_LEVEL = 0.95


class AuditError(ValueError):
    """A committed artifact cannot support the requested estimate."""


# ---------------------------------------------------------------------------
# Deterministic file + JSON access
# ---------------------------------------------------------------------------
def canonical_bytes(path: Path) -> bytes:
    """Return file bytes with CRLF normalised to LF.

    No-op on a POSIX checkout; on a Windows ``autocrlf`` checkout it restores
    the bytes that were committed, so recorded hashes still verify.
    """

    return path.read_bytes().replace(b"\r\n", b"\n")


def sha256_file(path: Path) -> str:
    """sha256 of the LF-canonical content of ``path``."""

    return hashlib.sha256(canonical_bytes(path)).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path: Path, what: str) -> Dict[str, Any]:
    if not path.exists():
        raise AuditError("missing %s at %s" % (what, path))
    try:
        data = json.loads(canonical_bytes(path).decode("utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - corrupt archive
        raise AuditError("%s is not valid JSON: %s" % (what, exc)) from exc
    if not isinstance(data, dict):
        raise AuditError("%s must be a JSON object" % what)
    return data


def load_archive_rows(path: Path, what: str) -> List[Dict[str, Any]]:
    """Alias of :func:`load_jsonl` used for committed prompt/record files."""

    return load_jsonl(path, what)


def load_jsonl(path: Path, what: str) -> List[Dict[str, Any]]:
    if not path.exists():
        raise AuditError("missing %s at %s" % (what, path))
    rows: List[Dict[str, Any]] = []
    for number, line in enumerate(canonical_bytes(path).decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditError("%s line %d is not JSON: %s" % (what, number, exc)) from exc
        if not isinstance(row, dict):
            raise AuditError("%s line %d must be a JSON object" % (what, number))
        rows.append(row)
    return rows


def rel(path: Path) -> str:
    """Repository-relative POSIX path, for reports that must not embed a CWD."""

    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:  # pragma: no cover - caller passed an outside path
        return path.as_posix()


def first_difference(left: Any, right: Any, path: str = "$") -> Optional[str]:
    """Path of the first structural difference, or ``None`` when identical."""

    if type(left) is not type(right):
        return "%s: type %s != %s" % (path, type(left).__name__, type(right).__name__)
    if isinstance(left, Mapping):
        for key in sorted(set(left) | set(right)):
            if key not in left:
                return "%s.%s: missing on disk" % (path, key)
            if key not in right:
                return "%s.%s: extra in fresh report" % (path, key)
            difference = first_difference(left[key], right[key], "%s.%s" % (path, key))
            if difference:
                return difference
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return "%s: length %d != %d" % (path, len(left), len(right))
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            difference = first_difference(left_item, right_item, "%s[%d]" % (path, index))
            if difference:
                return difference
        return None
    if left != right:
        return "%s: %r != %r" % (path, left, right)
    return None


def write_report(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    )


def check_report(report: Mapping[str, Any], path: Path) -> Tuple[int, str]:
    """``(exit_code, message)`` for a ``--check`` run against a committed JSON."""

    if not path.exists():
        return 2, "missing %s" % path
    committed = json.loads(canonical_bytes(path).decode("utf-8"))
    difference = first_difference(report, committed)
    if difference:
        return 1, "report mismatch: %s" % difference
    return 0, "report matches %s" % path


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, identical to ``stage1_l4_experiment``."""

    if not values:
        raise AuditError("cannot take a percentile of an empty sequence")
    s = sorted(values)
    rank = (len(s) - 1) * q
    lo = int(rank)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (rank - lo)


def percentile_interval(values: Sequence[float], level: float = CI_LEVEL) -> List[float]:
    tail = (1.0 - level) / 2.0
    if not values:
        raise AuditError("cannot build an interval from an empty sample")
    return [percentile(values, tail), percentile(values, 1.0 - tail)]


def ratio(numerator: float, denominator: float, what: str) -> float:
    if not math.isfinite(denominator) or denominator <= 0:
        raise AuditError("%s denominator must be positive and finite" % what)
    if not math.isfinite(numerator):
        raise AuditError("%s numerator must be finite" % what)
    return numerator / denominator


def rounded(value: Optional[float], digits: int = 4) -> Optional[float]:
    return None if value is None else round(value, digits)


def percent(value: float, digits: int = 3) -> str:
    """Exact float rendered as a percentage string, e.g. ``72.501640%``."""

    return "%.*f%%" % (digits, 100.0 * value)


def _resample_index(rng: random.Random, size: int) -> List[int]:
    """``size`` draws from ``range(size)`` with replacement.

    ``random.Random.choices`` is used on purpose: it is the exact stream the
    paper's quoted prompt-clustered intervals were produced with
    (``random.Random(1)``, 10,000 draws), and switching to ``randrange`` would
    move the third decimal of every published bound.
    """

    return rng.choices(range(size), k=size)


def cluster_bootstrap_ratios(
    clusters: Sequence[Sequence[Tuple[float, float]]],
    draws: int,
    seed: int,
    baseline_is_second: bool = False,
) -> Dict[str, List[float]]:
    """Percentile CIs for two paired estimands, resampling *clusters*.

    Each cluster (a prompt) holds its repeats as ``(arm0_seconds,
    arm1_seconds)`` pairs.  Every draw picks ``len(clusters)`` clusters with
    replacement and keeps *all* repeats inside each drawn cluster, so the
    interval reflects prompt-to-prompt variance, not run-to-run noise.

    Returns ``{"ratio_of_sums": [...], "mean_of_ratios": [...]}``.  By default
    ``ratio_of_sums`` is ``sum(arm1_seconds) / sum(arm0_seconds)`` (time B over
    time A).  With ``baseline_is_second=True`` the ratio is inverted to
    ``sum(arm0_seconds) / sum(arm1_seconds)``, which is the throughput-style
    ``A / B`` the callers actually want.
    """

    if not clusters:
        raise AuditError("need at least one cluster")
    if draws < 1:
        raise AuditError("draws must be positive")
    rng = random.Random(seed)
    out: Dict[str, List[float]] = {"ratio_of_sums": [], "mean_of_ratios": []}
    n = len(clusters)
    for _ in range(draws):
        sum_a = sum_b = 0.0
        per_cluster: List[float] = []
        for index in _resample_index(rng, n):
            cluster = clusters[index]
            cluster_a = sum(a for a, _ in cluster)
            cluster_b = sum(b for _, b in cluster)
            sum_a += cluster_a
            sum_b += cluster_b
            if cluster_a > 0:
                per_cluster.append(cluster_b / cluster_a)
        if sum_a <= 0:
            continue
        out["ratio_of_sums"].append(sum_a / sum_b if baseline_is_second else sum_b / sum_a)
        if per_cluster:
            out["mean_of_ratios"].append(sum(per_cluster) / len(per_cluster))
    if len(out["ratio_of_sums"]) != draws:  # pragma: no cover - degenerate input
        raise AuditError("bootstrap produced %d usable draws" % len(out["ratio_of_sums"]))
    return out


def prompt_cluster_bootstrap(
    per_prompt: Mapping[str, Mapping[str, Tuple[float, float]]],
    draws: int,
    seed: int,
) -> Dict[str, Any]:
    """Prompt-clustered paired bootstrap of ``visible_goodput_ratio``.

    ``per_prompt[prompt_id][arm] = (visible_tokens, seconds)`` (pooled over any
    repeats of that prompt).  The point estimate pools *all* visible tokens and
    all seconds and takes the ratio of the two arms; each bootstrap draw
    resamples prompt ids with replacement and recomputes the pooled ratio from
    the resampled prompts, so a prompt contributes all of its tokens/seconds.
    """

    if not per_prompt:
        raise AuditError("need at least one prompt")
    prompt_ids = sorted(per_prompt)
    tokens = {arm: [0.0, 0.0] for arm in ("baseline", "experiment")}
    for prompt_id in prompt_ids:
        values = per_prompt[prompt_id]
        for arm in tokens:
            vis, secs = values[arm]
            if not (math.isfinite(secs) and secs > 0):
                raise AuditError("prompt %s %s seconds must be positive" % (prompt_id, arm))
            if vis < 0:
                raise AuditError("prompt %s %s visible tokens must be >= 0" % (prompt_id, arm))
            tokens[arm][0] += vis
            tokens[arm][1] += secs

    def _ratio(acc: Mapping[str, Sequence[float]]) -> float:
        base_rate = acc["baseline"][0] / acc["baseline"][1]
        exp_rate = acc["experiment"][0] / acc["experiment"][1]
        if base_rate <= 0:
            raise AuditError("baseline visible goodput is zero; ratio is undefined")
        return exp_rate / base_rate

    point = _ratio(tokens)
    rng = random.Random(seed)
    boot: List[float] = []
    n = len(prompt_ids)
    for _ in range(draws):
        acc = {arm: [0.0, 0.0] for arm in tokens}
        for index in _resample_index(rng, n):
            values = per_prompt[prompt_ids[index]]
            for arm in tokens:
                vis, secs = values[arm]
                acc[arm][0] += vis
                acc[arm][1] += secs
        if acc["baseline"][0] <= 0:
            continue
        boot.append(_ratio(acc))
    if len(boot) != draws:  # pragma: no cover - all-zero baseline prompts
        raise AuditError("bootstrap produced %d usable draws" % len(boot))
    lower, upper = percentile_interval(boot)
    return {
        "estimate": point,
        "ci95": [lower, upper],
        "draws": draws,
        "seed": seed,
        "unit": "prompt_id",
    }

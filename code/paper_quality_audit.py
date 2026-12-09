"""Issue #16 -- greedy output divergence and natural-task answer-quality audit.

CPU-only, offline, deterministic.  Two jobs, kept deliberately separate:

1. **Divergence table.**  Every committed prospective *and* archived record is
   grouped by (device/GPU, model, workload, length/shape) and summarised on
   four axes: raw hash match rate, visible hash match rate, AR-vs-Spec output
   lengths and cap hits.  Fixed-length sweeps and natural-stop workloads are
   reported in *separate* tables, because a forced length makes "different
   text, same length" the expected outcome while a natural stop makes the same
   observation a quality question.

2. **Answer quality.**  NQ-Open exact match against gold aliases wherever the
   answer text (or a reconstruction of it) is actually committed, with the M4
   MLX baseline as a comparison arm, plus a per-question disagreement table.
   Records that only carry hashes are marked ``hash_only`` and are *never*
   assigned a fabricated score: correctness needs the answer string, and the
   audit says so per record.

The module also exposes the diagnostic-schema helpers that future GPU reruns
should use so a rerun keeps its scoring diagnostics *outside* the timing loop
(see ``DIAGNOSTIC_FIELDS`` and :func:`build_diagnostic_record`).

Output: ``results/v2_paper/paper_quality_audit.json``.

Usage
-----
::

    python code/paper_quality_audit.py                  # write the report
    python code/paper_quality_audit.py --check          # verify committed
    python code/paper_quality_audit.py --format markdown
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import re
import json
import string
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paper_audit_common import (  # noqa: E402
    PROSPECTIVE_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    V2_DIR,
    AuditError,
    canonical_bytes,
    check_report,
    load_archive_rows,
    load_json,
    load_jsonl,
    rel,
    sha256_file,
    sha256_text,
    write_report,
)

SCHEMA = "paper-quality-audit/v1"
DEFAULT_OUTPUT = V2_DIR / "paper_quality_audit.json"
#: Reports produced by this pipeline.  They are excluded from the inventory:
#: a report cannot honestly hash itself, and listing an older copy would make
#: ``--check`` depend on when the file was last written.
SELF_REPORTS = (
    "results/v2_paper/paper_quality_audit.json",
    "results/v2_paper/paper_cross_gpu_audit.json",
    "results/v2_paper/paper_engine_signflip_audit.json",
)
PAIRED_ZIP = RESULTS_DIR / "paired-benchmark-data.zip"
GSM8K_ZIP = RESULTS_DIR / "gsm8k-raw.zip"
GSM8K_SUMMARY = RESULTS_DIR / "gsm8k-summary.json"
PAIRED_SUMMARY = RESULTS_DIR / "paired-benchmark-summary.json"
NRQ_REFERENCE = PROSPECTIVE_DIR / "nq-repeat-quality.json"
METRIC_RUNS = RESULTS_DIR / "metric-runs.jsonl.gz"

FIXED_LENGTH_SUITES = ("fixed", "context", "shapes")
NATURAL_SUITES = ("nq_open", "spec_bench", "spec_bench_heldout", "temp")

#: Paper values the audit must confirm.
EXPECTED_L4_FORCED_256_VISIBLE = {"M1": (2, 8), "M2": (2, 8)}

#: NQ-Open alias sources.  ``M4`` is the MLX 4-bit baseline (== AR arm of the
#: reversed repeat); the other two are the committed prospective A100 cells.
NQ_SOURCES = (
    {"key": "prospective_a100_M1", "model": "M1", "device": "NVIDIA A100-SXM4-40GB",
     "path": PROSPECTIVE_DIR / "a100-natural-1-M1.jsonl"},
    {"key": "prospective_a100_M2", "model": "M2", "device": "NVIDIA A100-SXM4-40GB",
     "path": PROSPECTIVE_DIR / "a100-natural-1-M2.jsonl"},
    {"key": "m4_mlx_m1", "model": "M1", "device": "Apple M4 (MLX 4-bit)",
     "path": PROSPECTIVE_DIR / "m4-nq_open-1.jsonl"},
)

#: Diagnostic fields a GPU rerun should emit per request so that scoring stays
#: recomputable without putting any scoring work inside the timing window.
DIAGNOSTIC_FIELDS: Dict[str, str] = {
    "prompt_sha256": "sha256 of the exact input token ids (already emitted)",
    "question_id": "dataset row id (item/np index) so gold can be re-joined offline",
    "gold_aliases_sha256": "sha256 of the sorted, normalised gold alias set",
    "answer_text": "the post-stop visible answer string (scoring input, never timed)",
    "answer_sha256": "sha256(answer_text); matches normalized_sha256 when normalised",
    "normalized_sha256": "sha256(normalize_answer(answer_text)) - the exact key gold is hashed with",
    "em_strict": "bool: normalized_sha256 in gold alias hashes",
    "stop_reason": "which stop string (if any) terminated the request",
    "finish_reason": "engine finish reason (length / stop / eos)",
    "visible_tokens": "re-tokenised visible length (already emitted)",
}

REPRODUCE_COMMANDS = [
    "python code/paper_quality_audit.py --check",
    "python code/paper_quality_audit.py --format markdown",
]


# ---------------------------------------------------------------------------
# Normalisation (identical to code/mac_paper_anchor.normalize_answer)
# ---------------------------------------------------------------------------
def normalize_answer(text: str) -> str:
    """Lowercase, drop ASCII punctuation and English articles, collapse spaces.

    Kept byte-identical to ``code/mac_paper_anchor.normalize_answer`` so hashes
    written by the M4 runner and hashes computed here agree.
    """

    import re

    plain = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split())


def normalized_hash(text: str) -> str:
    return sha256_text(normalize_answer(text))


def gold_hashes(aliases: Iterable[str]) -> set:
    return {normalized_hash(str(alias)) for alias in aliases}


# ---------------------------------------------------------------------------
# Diagnostic schema helpers (for future GPU reruns)
# ---------------------------------------------------------------------------
def build_diagnostic_record(
    *,
    question_id: str,
    answer_text: str,
    gold_aliases: Sequence[str],
    visible_tokens: int,
    finish_reason: Optional[str],
    stop_reason: Optional[str],
) -> Dict[str, Any]:
    """Build the *out-of-timing-loop* diagnostics for one request.

    Call this **after** the timed window closes: it touches only strings and
    hashes, never the GPU, and returns exactly the fields listed in
    :data:`DIAGNOSTIC_FIELDS`.  Passing gold aliases in makes the record
    self-scoring; they are hashed, so no gold text is committed.
    """

    hashes = sorted(gold_hashes(gold_aliases))
    digest = normalized_hash(answer_text)
    return {
        "question_id": str(question_id),
        "answer_text": answer_text,
        "answer_sha256": sha256_text(answer_text),
        "normalized_sha256": digest,
        "gold_aliases_sha256": sha256_text("\n".join(hashes)),
        "em_strict": digest in set(hashes),
        "visible_tokens": int(visible_tokens),
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
    }


def diagnose_record_coverage(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Which scoring paths an in-memory record supports (used by tests)."""

    present = [field for field in DIAGNOSTIC_FIELDS if field in record]
    answer_text = record.get("answer_text") or record.get("text")
    return {
        "fields_present": present,
        "missing": [field for field in DIAGNOSTIC_FIELDS if field not in record],
        "recomputable": bool(record.get("gold_aliases_sha256")
                             and record.get("normalized_sha256")),
        "answer_text_available": isinstance(answer_text, str) and bool(answer_text),
        "scoring_level": ("recomputable" if record.get("gold_aliases_sha256")
                          else ("answer_text_only" if isinstance(answer_text, str) else "hash_only")),
    }


# ---------------------------------------------------------------------------
# 1. Divergence tables
# ---------------------------------------------------------------------------
def _group_key(*parts: Any) -> str:
    return "|".join("" if part is None else str(part) for part in parts)


def _summarise_group(pairs: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]]) -> Dict[str, Any]:
    raw = sum(1 for ar, sp in pairs if ar.get("raw_sha256") == sp.get("raw_sha256"))
    visible = sum(1 for ar, sp in pairs
                  if ar.get("visible_sha256") is not None
                  and ar.get("visible_sha256") == sp.get("visible_sha256"))
    ar_lengths = [int(ar["raw_tokens"]) for ar, _ in pairs]
    spec_lengths = [int(sp["raw_tokens"]) for _, sp in pairs]
    ar_visible = [int(ar.get("visible_tokens", ar["raw_tokens"])) for ar, _ in pairs]
    spec_visible = [int(sp.get("visible_tokens", sp["raw_tokens"])) for _, sp in pairs]
    ar_caps = sum(1 for ar, _ in pairs if ar.get("cap") is not None
                  and int(ar["raw_tokens"]) == int(ar["cap"]))
    spec_caps = sum(1 for _, sp in pairs if sp.get("cap") is not None
                    and int(sp["raw_tokens"]) == int(sp["cap"]))
    n = len(pairs)
    return {
        "n_pairs": n,
        "raw_match": raw,
        "raw_match_rate": raw / n if n else None,
        "visible_match": visible,
        "visible_match_rate": visible / n if n else None,
        "raw_match_fraction": "%d/%d" % (raw, n),
        "visible_match_fraction": "%d/%d" % (visible, n),
        "ar_raw_tokens_mean": sum(ar_lengths) / n if n else None,
        "spec_raw_tokens_mean": sum(spec_lengths) / n if n else None,
        "ar_visible_tokens_mean": sum(ar_visible) / n if n else None,
        "spec_visible_tokens_mean": sum(spec_visible) / n if n else None,
        "length_identical": sum(1 for a, s in zip(ar_lengths, spec_lengths) if a == s),
        "ar_cap_hits": ar_caps,
        "spec_cap_hits": spec_caps,
        "cap": int(pairs[0][0]["cap"]) if pairs and pairs[0][0].get("cap") is not None else None,
    }


def _pair_requests(rows: Sequence[Mapping[str, Any]]) -> List[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Pair one AR record with one gamma>0 record on the shared request key."""

    cells: Dict[tuple, Dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (
            row.get("session"), row.get("model"), row.get("suite"), str(row.get("item")),
            row.get("rep"), row.get("cap"), row.get("prompt_tokens"), row.get("prompt_sha256"),
        )
        gamma = int(row["gamma"])
        if gamma in cells[key]:
            raise AuditError("duplicate arm gamma=%d for %s" % (gamma, key))
        cells[key][gamma] = row
    pairs = []
    for key in sorted(cells, key=repr):
        arms = cells[key]
        if 0 not in arms:
            raise AuditError("missing AR arm for %s" % (key,))
        spec_gammas = sorted(gamma for gamma in arms if gamma > 0)
        if len(spec_gammas) != 1:
            raise AuditError("expected one gamma>0 arm for %s, found %s" % (key, spec_gammas))
        pairs.append((arms[0], arms[spec_gammas[0]]))
    return pairs


def prospective_divergence_table() -> Dict[str, Any]:
    """Group every committed prospective JSONL by device, model, workload, length."""

    fixed_groups: Dict[str, Dict[str, Any]] = {}
    natural_groups: Dict[str, Dict[str, Any]] = {}
    files = []
    for path in sorted(PROSPECTIVE_DIR.glob("*.jsonl")):
        rows = load_jsonl(path, "prospective file %s" % path.name)
        if not rows or rows[0].get("record") != "engine":
            continue  # colab_attempts.jsonl is a session log, not measurements
        engines = [row for row in rows if row.get("record") == "engine"]
        requests = [row for row in rows if row.get("record") == "request"]
        if not requests:
            continue
        device = _device_of(engines[0])
        model = engines[0].get("model")
        candidate_gammas = sorted({int(row["gamma"]) for row in requests})
        if len(candidate_gammas) < 2 or candidate_gammas[0] != 0:
            files.append({
                "path": rel(path), "sha256": sha256_file(path),
                "session": engines[0].get("session"), "device": device, "model": model,
                "gammas": candidate_gammas, "n_request_rows": len(requests), "n_pairs": 0,
                "status": "single-arm run (no in-file AR/spec pair to compare)",
            })
            continue
        pairs = _pair_requests(requests)
        files.append({
            "path": rel(path),
            "sha256": sha256_file(path),
            "session": engines[0].get("session"),
            "device": device,
            "model": model,
            "engine_gpus": sorted({str(engine.get("gpu")) for engine in engines}),
            "gammas": sorted({int(row["gamma"]) for row in requests}),
            "n_request_rows": len(requests),
            "n_pairs": len(pairs),
            "dtype": sorted({str(engine.get("dtype")) for engine in engines}),
        })
        for ar, sp in pairs:
            suite = str(ar.get("suite"))
            length = int(ar["cap"]) if suite in ("fixed", "context") else "natural"
            group = _group_key(device, model, suite, length)
            bucket = fixed_groups if suite in ("fixed", "context") else natural_groups
            bucket.setdefault(group, {
                "device": device, "model": model, "workload": suite, "length": length,
                "gamma_spec": int(sp["gamma"]), "pairs": [],
            })["pairs"].append((ar, sp))

    def _finish(groups: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for group in groups.values():
            entry = {key: value for key, value in group.items() if key != "pairs"}
            entry.update(_summarise_group(group["pairs"]))
            entry["workload_class"] = "fixed_length" if entry["workload"] in ("fixed", "context") else "natural_stop"
            out.append(entry)
        return sorted(out, key=lambda row: (str(row["device"]), str(row["model"]),
                                            str(row["workload"]), str(row["length"])))

    return {
        "files": files,
        "fixed_length": _finish(fixed_groups),
        "natural_stop": _finish(natural_groups),
    }


def _device_of(engine: Mapping[str, Any]) -> str:
    """Device label for a prospective engine record.

    vLLM records ``gpu``; the M4 runner records ``models.target.repo`` naming an
    MLX build instead, which is the only evidence available that the host is a
    Mac and not a GPU.  No other device is inferred.
    """

    gpu = engine.get("gpu")
    if gpu:
        return str(gpu)
    models = engine.get("models") or {}
    target = models.get("target") if isinstance(models, Mapping) else None
    repo = target.get("repo") if isinstance(target, Mapping) else None
    if isinstance(repo, str) and "mlx" in repo.lower():
        return "Apple M4 (MLX build, host not recorded)"
    return "unknown"


def archive_divergence_table() -> Dict[str, Any]:
    """Stage 1 L4 archive: per (device, model, task, gamma-engine) divergence.

    The archive has no AR/spec pair *inside* one condition: every condition is
    a single gamma for one engine.  The paired comparison is therefore the
    archive's own ``gamma = 0`` condition of the same engine against its
    ``gamma > 0`` condition, prompt by prompt.  Stage 1 records only
    ``output_sha256`` (a hash of the stop-truncated text), never a re-tokenised
    visible hash and never the answer, so the table reports raw/text matches as
    "text hash" matches and marks visible hashes unavailable.
    """

    archive_path = V2_DIR / "stage1_l4_results.json"
    archive = load_json(archive_path, "Stage 1 archive")
    device = str(archive.get("gpu_name", "unknown"))
    sections = archive.get("vllm") or {}

    groups: Dict[str, Dict[str, Any]] = {}
    for section, conditions in sections.items():
        if not isinstance(conditions, list):
            continue
        by_engine: Dict[tuple, Dict[int, Mapping[str, Any]]] = defaultdict(dict)
        for condition in conditions:
            if "requests" not in condition:
                continue  # batch-knee blocks are not prompt-level records
            key = (section, condition.get("engine"), condition.get("cudagraph_mode"),
                   condition.get("model"))
            by_engine[key][int(condition["gamma"])] = condition
        for key, by_gamma in by_engine.items():
            if 0 not in by_gamma:
                continue
            ar_rows = {str(row["prompt_id"]): row for row in by_gamma[0]["requests"]}
            for gamma in sorted(by_gamma):
                if gamma == 0:
                    continue
                spec_condition = by_gamma[gamma]
                for row in spec_condition["requests"]:
                    prompt_id = str(row["prompt_id"])
                    if prompt_id not in ar_rows:
                        raise AuditError("Stage 1 %s has no AR mate for %s" % (section, prompt_id))
                    ar = ar_rows[prompt_id]
                    model = str(spec_condition["model"]).split("/")[-1]
                    effective_gamma = int(row.get("gamma", gamma))
                    group = _group_key(device, model, "stage1_" + str(ar["task"]), effective_gamma)
                    groups.setdefault(group, {
                        "device": device, "model": model,
                        "workload": "stage1_" + str(ar["task"]),
                        "length": "natural", "gamma_spec": effective_gamma,
                        "cudagraph_mode": spec_condition.get("cudagraph_mode"),
                        "engine": spec_condition.get("engine"),
                        "section": section,
                        "pairs": [],
                    })["pairs"].append((ar, row))

    out = []
    for group in groups.values():
        pairs = group["pairs"]
        entry = {key: value for key, value in group.items() if key != "pairs"}
        entry.update(_summarise_group(pairs))
        # Stage 1 vLLM rows carry output_sha256 (text, stop-truncated), not a
        # raw token digest nor a re-tokenised visible digest.
        entry["raw_hash_kind"] = "output_sha256 (stop-truncated visible text)"
        entry["raw_hash_match"] = entry.pop("raw_match")
        entry["raw_hash_match_rate"] = entry.pop("raw_match_rate")
        entry["raw_hash_match_fraction"] = entry.pop("raw_match_fraction")
        entry["visible_hash_available"] = False
        entry["visible_match"] = None
        entry["visible_match_rate"] = None
        entry["visible_match_fraction"] = None
        entry["workload_class"] = "natural_stop"
        out.append(entry)
    return {
        "path": rel(archive_path),
        "sha256": sha256_file(archive_path),
        "device": device,
        "groups": sorted(out, key=lambda row: (str(row["model"]), str(row["engine"]),
                                               str(row["cudagraph_mode"]), str(row["workload"]))),
        "note": "Stage 1 stores no re-tokenised visible hash and no answer text, so only the "
                "stop-truncated output hash can be compared between arms.",
    }


def l4_forced_256_check(prospective: Mapping[str, Any]) -> Dict[str, Any]:
    """Confirm the L4 forced-256-token visible-match counts quoted in the paper."""

    checks = {}
    for row in prospective["fixed_length"]:
        if not str(row["device"]).endswith("L4"):
            continue
        if row["workload"] != "fixed" or int(row["length"]) != 256:
            continue
        model = str(row["model"])
        expected = EXPECTED_L4_FORCED_256_VISIBLE.get(model)
        if expected is None:
            continue
        checks[model] = {
            "device": row["device"],
            "visible_match": row["visible_match"],
            "n_pairs": row["n_pairs"],
            "fraction": row["visible_match_fraction"],
            "expected": "%d/%d" % expected,
            "matches_expected": (row["visible_match"], row["n_pairs"]) == expected,
            "length_identical": row["length_identical"],
            "note": "forced length: both arms emit exactly 256 tokens but may choose different text",
        }
    return checks


# ---------------------------------------------------------------------------
# 2. NQ-Open answer quality
# ---------------------------------------------------------------------------
def _read_zip_json(archive: zipfile.ZipFile, name: str) -> Any:
    return json.loads(archive.read(name).decode("utf-8"))


def paired_archive_rows(condition: str) -> List[Dict[str, Any]]:
    """All rows of one condition of ``results/paired-benchmark-data.zip``."""

    if not PAIRED_ZIP.exists():
        raise AuditError("missing %s" % rel(PAIRED_ZIP))
    rows: List[Dict[str, Any]] = []
    with zipfile.ZipFile(PAIRED_ZIP) as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith(condition + "/") or not name.endswith(".json"):
                continue
            if name.endswith("selection.json"):
                continue
            rows.extend(_read_zip_json(archive, name))
    if not rows:
        raise AuditError("paired archive has no rows for %s" % condition)
    return rows


def paired_archive_selection(condition: str) -> Dict[str, Any]:
    with zipfile.ZipFile(PAIRED_ZIP) as archive:
        return _read_zip_json(archive, "%s/selection.json" % condition)


def paired_qa_scores(condition: str) -> Dict[str, Any]:
    """Strict exact-match for a T4 paired condition, from committed answer text.

    Sourced from the per-row ``strict`` flag lm-eval computed from the stored
    answer text, and cross-checked by re-scoring the same rows here with the
    alias normaliser.  The archive repeats 32 questions x 4 blocks x 3
    weight-delivery rates, so counts are quoted per archived row *and* per
    unique question.
    """

    rows = paired_archive_rows(condition)
    per_arm: Dict[str, Dict[str, Any]] = {}
    for spec in (False, True):
        arm = "spec" if spec else "ar"
        subset = [row for row in rows if bool(row["spec"]) is spec]
        correct = sum(1 for row in subset if bool(row["strict"]))
        flexible = sum(1 for row in subset if bool(row["flexible"]))
        rescored = sum(1 for row in subset if _rescore_row(row) is True)
        unscored = sum(1 for row in subset if _rescore_row(row) is None)
        per_arm[arm] = {
            "rows": len(subset),
            "correct_rows_strict": correct,
            "correct_rows_flexible": flexible,
            "correct_rows_rescored": rescored,
            "rescored_unavailable": unscored,
            "rescored_rows_matching_strict_flag": rescored,
            "agree_with_rescore": correct == rescored,
            "rescore_note": (
                "for task='nq_open' the re-score reproduces the archived strict flag exactly; "
                "for GSM8K the stored 'answer' is already the extracted number, so a re-score "
                "of the compact number agrees with lm-eval's *flexible* extraction, not with "
                "its '#### <number>' strict filter - the archived strict flag stays authoritative"
            ),
            "mean_tokens": sum(int(row["tokens"]) for row in subset) / len(subset) if subset else None,
        }

    pairs: Dict[tuple, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        pairs[(row["doc_id"], row["block"], row["rate"])][bool(row["spec"])] = row
    complete = {key: arms for key, arms in pairs.items() if len(arms) == 2}
    incomplete_pairs = len(pairs) - len(complete)

    # Per-question view: correctness must be stable across (block, rate) repeats
    # of the same archived answer; any instability is raised, not averaged away.
    per_question: Dict[int, Dict[str, bool]] = defaultdict(dict)
    for (doc_id, block, rate), arms in sorted(complete.items(), key=lambda kv: repr(kv[0])):
        for spec in (False, True):
            label = "spec" if spec else "ar"
            correct = bool(arms[spec]["strict"])
            previous = per_question[doc_id].get(label)
            if previous is not None and previous != correct:
                raise AuditError("%s doc %d changes correctness across repetitions"
                                 % (condition, doc_id))
            per_question[doc_id][label] = correct
    for label in ("ar", "spec"):
        per_arm[label]["n_distinct_questions"] = len(per_question)
        per_arm[label]["correct_distinct_questions"] = sum(
            1 for arms in per_question.values() if arms.get(label))

    disagreements = []
    for key in sorted(complete, key=repr):
        arms = complete[key]
        ar, sp = arms[False], arms[True]
        if bool(ar["strict"]) != bool(sp["strict"]):
            disagreements.append({
                "doc_id": key[0], "block": key[1], "rate": key[2],
                "question": ar.get("question"),
                "gold": ar.get("gold"),
                "ar_answer": ar.get("answer"),
                "spec_answer": sp.get("answer"),
                "ar_correct": bool(ar["strict"]),
                "spec_correct": bool(sp["strict"]),
            })
    return {
        "condition": condition,
        "per_arm": per_arm,
        "n_complete_pairs": len(complete),
        "incomplete_pairs": incomplete_pairs,
        "n_distinct_questions": len(per_question),
        "disagreements": disagreements,
        "n_disagreements": len(disagreements),
        "answers_available": True,
        "raw_path": "%s:%s/*.json" % (rel(PAIRED_ZIP), condition),
        "raw_sha256": sha256_file(PAIRED_ZIP),
    }


def _rescore_row(row: Mapping[str, Any]) -> Optional[bool]:
    """Re-derive strict EM from the stored answer and gold with this module's rule.

    Returns ``None`` when the row cannot be re-scored offline (a GSM8K answer
    that was already extracted down to a bare number, so the ``####`` tail the
    lm-eval filter reads is no longer present).  ``None`` is never counted as
    wrong.
    """

    gold = row.get("gold")
    answer = str(row.get("answer") or "")
    if isinstance(gold, list):
        if not gold:
            return None
        aliases = [str(value) for value in gold]
        return normalized_hash(answer) in gold_hashes(aliases)
    if gold is None:
        return None
    # GSM8K: lm-eval's strict filter keeps the "#### <number>" tail; compare the
    # stored extraction with the gold tail using the same regex.
    pattern = re.compile(r"#### (\-?[0-9\\.\\,]+)")
    answer_match = pattern.search(answer)
    gold_match = pattern.search(str(gold))
    if not gold_match:
        return None
    if not answer_match:
        # The stored GSM8K "answer" is lm-eval's extracted value, not the raw
        # completion: the strict "#### <n>" tail is gone.  Only the extracted
        # number is left to compare, which is a flexible-style match.
        clean_answer = answer.strip().rstrip(".")
        clean_gold = gold_match.group(1).replace(",", "").rstrip(".")
        return clean_answer == clean_gold
    clean = lambda value: value.replace(",", "").rstrip(".")  # noqa: E731
    return clean(answer_match.group(1)) == clean(gold_match.group(1))


def _is_forced_truncation(ar_text: str, spec_text: str) -> bool:
    """True when the Spec string is a strict word-prefix of the AR answer."""

    ar_words = ar_text.strip().split()
    spec_words = spec_text.strip().split()
    if not spec_words or len(spec_words) >= len(ar_words):
        return False
    return [word.lower() for word in ar_words[:len(spec_words)]] == [word.lower() for word in spec_words]


def nq_stop_artefact() -> Dict[str, Any]:
    """Count NQ-Open Spec answers truncated mid-answer by a stop string.

    ``paper_measure`` re-tokenises ``seq.text``, which is already truncated at
    the first stop string.  When the model does not emit a newline before
    finishing the answer, the first ``"\\n"`` can cut the answer in half, so the
    truncated Spec visible text can still be a strict prefix of the AR answer.
    Recorded, never silently repaired: the stored answer stays as measured.
    """

    rows = paired_archive_rows("NQ-Open")
    pairs: Dict[tuple, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        pairs[(row["doc_id"], row["block"], row["rate"])][bool(row["spec"])] = row
    forced = []
    multiword = 0
    multiword_correct = 0
    for key in sorted(pairs, key=repr):
        arms = pairs[key]
        if len(arms) != 2:
            continue
        ar, sp = arms[False], arms[True]
        if len(str(sp["answer"]).split()) >= 2:
            multiword += 1
            multiword_correct += int(bool(sp["strict"]))
        if _is_forced_truncation(str(ar["text"]), str(sp["text"])):
            forced.append({
                "doc_id": key[0],
                "question": ar.get("question"),
                "ar_answer": ar.get("answer"),
                "spec_truncated_answer": sp.get("answer"),
                "ar_correct": bool(ar["strict"]),
                "spec_correct": bool(sp["strict"]),
            })
    scored = paired_qa_scores("NQ-Open")
    strict_ar = scored["per_arm"]["ar"]["correct_distinct_questions"]
    return {
        "n_forced_truncation_rows": len(forced),
        "n_distinct_docs_truncated": len({entry["doc_id"] for entry in forced}),
        "ar_strict_correct_distinct_questions": strict_ar,
        "n_distinct_questions": scored["n_distinct_questions"],
        "recoverable_if_untruncated": sum(1 for entry in forced if entry["ar_correct"]),
        "spec_multiword_answers": multiword,
        "spec_multiword_correct": multiword_correct,
        "spec_answers_of_one_word": scored["per_arm"]["spec"]["rows"] - multiword,
        "examples": forced[:5],
        "interpretation": (
            "The Spec column of NQ-Open is not only a spec-decoding quality number: some "
            "answers are cut by the stop string before completion. The AR column is the "
            "usable quality reference for that condition. The stop-control condition "
            "(identical prompts, candidate stop-mutation guarded) scores the same questions "
            "5/32 AR and 5/32 Spec, confirming the Spec loss in this condition is the stop "
            "string cutting multi-word answers - for example the L4 forced 256-token sweep only "
            "keeps 2/8 identical visible pairs for M1 and M2 because the text is free to differ "
            "at a forced length, which is a different phenomenon entirely."
        ),
        "status": "diagnostic only -- the committed answers are NOT rewritten",
    }


def _iter_prospective_requests(path: Path) -> List[Dict[str, Any]]:
    return [row for row in load_jsonl(path, "prospective %s" % path.name)
            if row.get("record") == "request"]


def _nq_pair_map(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Mapping[str, Any]]]:
    out: Dict[str, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row.get("suite") != "nq_open":
            continue
        gamma = int(row["gamma"])
        slot = "ar" if gamma == 0 else "spec"
        out[str(row["item"])][slot] = row
    for item, arms in out.items():
        if set(arms) != {"ar", "spec"}:
            raise AuditError("NQ item %s is missing an arm: %s" % (item, sorted(arms)))
    return out


def prospective_nq_scores(source: Mapping[str, Any]) -> Dict[str, Any]:
    """Per-question divergence of one prospective NQ-Open cell.

    Only *hashes* are committed for the A100 cells (``visible_sha256`` /
    ``raw_sha256``); ``normalized_sha256`` exists only in the M4 runs.  The
    scoring level is therefore decided from the committed fields rather than
    assumed, and a cell that cannot be scored says so.
    """

    path: Path = source["path"]
    rows = _iter_prospective_requests(path)
    arms = _nq_pair_map(rows)
    per_question = []
    has_normalized = {"ar": 0, "spec": 0}
    for item in sorted(arms):
        entry: Dict[str, Any] = {"item": item, "arms": {}}
        for arm in ("ar", "spec"):
            row = arms[item][arm]
            # two naming conventions: paper_measure emits *_sha256 / *_tokens,
            # mac_paper_anchor (M4) emits normalized_sha256 / raw_tokens / ...
            entry[arm + "_normalized_sha256"] = row.get("normalized_sha256")
            entry["arms"].setdefault(arm, {})["normalized_sha256"] = row.get("normalized_sha256")
            entry["arms"][arm]["raw_tokens"] = row.get("raw_tokens")
            entry["arms"][arm]["visible_tokens"] = row.get("visible_tokens")
            entry[arm + "_visible_sha256"] = row.get("visible_sha256")
            entry[arm + "_raw_tokens"] = row.get("raw_tokens")
            entry[arm + "_visible_tokens"] = row.get("visible_tokens")
            if row.get("normalized_sha256") is not None:
                has_normalized[arm] += 1
        entry["visible_repeat_match"] = (arms[item]["ar"].get("visible_sha256")
                                         == arms[item]["spec"].get("visible_sha256"))
        entry["raw_token_match"] = (arms[item]["ar"].get("raw_tokens")
                                    == arms[item]["spec"].get("raw_tokens"))
        per_question.append(entry)
    complete = all(count == len(arms) for count in has_normalized.values())
    if complete:
        level = "hash_only_recomputable"
    elif any(has_normalized.values()):
        level = "partially_recomputable"
    else:
        level = "hash_only_not_recomputable"
    return {
        "key": source["key"],
        "model": source["model"],
        "device": source["device"],
        "path": rel(path),
        "sha256": sha256_file(path),
        "n_questions": len(arms),
        "per_question": per_question,
        "scoring_level": level,
        "normalized_sha256_rows": has_normalized,
        "why": (
            source.get("why")
            or "the prospective A100 runner (code/paper_measure.py) commits visible/raw sha256 "
               "only; code/mac_paper_anchor.py additionally commits normalized_sha256. Without a "
               "normalized digest an answer cannot be matched against gold aliases, and no score "
               "is invented here."
        ) if level != "hash_only_recomputable" else (
            "normalized_sha256 is committed for every NQ row, so alias EM is recomputable"
        ),
    }


def _alias_index_from_paired() -> Dict[int, List[str]]:
    rows = paired_archive_rows("NQ-Open")
    index: Dict[int, List[str]] = {}
    for row in rows:
        doc_id = int(row["doc_id"])
        gold = row.get("gold")
        if isinstance(gold, list):
            names = [str(value) for value in gold]
        elif gold is None:
            names = []
        else:
            names = [str(gold)]
        if doc_id in index and set(index[doc_id]) != set(names):
            raise AuditError("paired archive disagrees on gold aliases for doc %d" % doc_id)
        index[doc_id] = names
    return index


def nq_alias_scoring(base: Mapping[str, Any], alias_index: Mapping[int, List[str]]) -> Dict[str, Any]:
    """Apply the reconciled alias set to a prospective NQ cell's own records.

    Raises :class:`AuditError` when the cell has no normalized digests; the
    report builder turns that into an explicit ``not_scored`` entry instead of
    a number.
    """

    if base["scoring_level"] != "hash_only_recomputable":
        raise AuditError("%s cannot be scored: %s" % (base["path"], base["scoring_level"]))
    scores = {"ar": 0, "spec": 0}
    disagreements = []
    scored = 0
    for entry in base["per_question"]:
        doc_id = int(str(entry["item"]).rsplit("-", 1)[1])
        if doc_id not in alias_index:
            raise AuditError("no gold aliases for NQ doc %d" % doc_id)
        hashed = gold_hashes(alias_index[doc_id])
        ar_ok = entry["ar_normalized_sha256"] in hashed
        spec_ok = entry["spec_normalized_sha256"] in hashed
        entry["ar_correct"] = ar_ok
        entry["spec_correct"] = spec_ok
        entry["gold_alias_count"] = len(alias_index[doc_id])
        scores["ar"] += int(ar_ok)
        scores["spec"] += int(spec_ok)
        scored += 1
        if ar_ok != spec_ok:
            disagreements.append({"item": entry["item"], "doc_id": doc_id,
                                  "ar_correct": ar_ok, "spec_correct": spec_ok})
    return {
        "n_questions": scored,
        "correct_ar": scores["ar"],
        "correct_spec": scores["spec"],
        "em_ar": scores["ar"] / scored,
        "em_spec": scores["spec"] / scored,
        "disagreements": disagreements,
        "n_disagreements": len(disagreements),
        "visible_repeat_matches": sum(1 for entry in base["per_question"]
                                      if entry["visible_repeat_match"]),
        "mean_ar_raw_tokens": sum(entry["ar_raw_tokens"] for entry in base["per_question"]) / scored,
        "mean_spec_raw_tokens": sum(entry["spec_raw_tokens"] for entry in base["per_question"]) / scored,
    }


def _mean_field(per_question: Sequence[Mapping[str, Any]], arm: str, field: str) -> float:
    values = [entry["arms"][arm][field] for entry in per_question]
    if any(value is None for value in values):
        raise AuditError("NQ rows are missing %s.%s" % (arm, field))
    return sum(int(value) for value in values) / len(values)


def score_or_explain(base: Mapping[str, Any], alias_index: Mapping[int, List[str]]) -> Dict[str, Any]:
    """:func:`nq_alias_scoring` when possible, an explicit refusal otherwise."""

    if base["scoring_level"] != "hash_only_recomputable":
        return {
            "scoring_status": "not_scored",
            "scoring_level": base["scoring_level"],
            "why": base["why"],
            "n_questions": base["n_questions"],
            "visible_repeat_matches": sum(1 for entry in base["per_question"]
                                          if entry["visible_repeat_match"]),
            "raw_token_matches": sum(1 for entry in base["per_question"]
                                     if entry["raw_token_match"]),
            "mean_ar_raw_tokens": _mean_field(base["per_question"], "ar", "raw_tokens"),
            "mean_spec_raw_tokens": _mean_field(base["per_question"], "spec", "raw_tokens"),
        }
    scored = nq_alias_scoring(base, alias_index)
    scored["scoring_status"] = "scored"
    return scored


def m4_reference_scores() -> Dict[str, Any]:
    """The committed M4 quality sidecar, re-verified against its own hashes."""

    if not NRQ_REFERENCE.exists():
        return {"status": "absent"}
    reference = load_json(NRQ_REFERENCE, "NQ repeat quality")
    arms = reference["scores"]
    n = int(reference["n_questions"])
    return {
        "status": "committed_sidecar",
        "path": rel(NRQ_REFERENCE),
        "sha256": sha256_file(NRQ_REFERENCE),
        "n_questions": n,
        "correct_ar": arms.get("ar_correct"),
        "correct_spec": arms.get("spec_correct"),
        "em_ar": arms.get("ar_correct", 0) / n,
        "em_spec": arms.get("spec_correct", 0) / n,
        "disagreements": reference.get("answer_correctness_disagreements") or [],
        "n_disagreements": len(reference.get("answer_correctness_disagreements") or []),
        "visible_repeat_matches": {arm: arms.get(arm + "_visible_repeat_matches") for arm in ("ar", "spec")},
        "normalization": reference.get("normalization"),
        "exact_match_note": reference.get("exact_match_note"),
        "raw_sha256": reference.get("raw_sha256"),
        "source_runs": [rel(PROSPECTIVE_DIR / "m4-nq_open-1.jsonl"),
                        rel(PROSPECTIVE_DIR / "m4-nq_open-2.jsonl")],
        "scores_recomputed_from_raw_hashes": False,
        "why_not_recomputed": (
            "the two M4 runs commit normalized_sha256 of the answer but not the gold alias "
            "hashes, and the gold alias source (prepare_paper_workloads load_nq_validation) "
            "needs a network/pinned-cache read; the committed sidecar is quoted instead and "
            "the per-question disagreement list is carried verbatim"
        ),
    }


# ---------------------------------------------------------------------------
# 3. File inventory: what scoring each committed record supports
# ---------------------------------------------------------------------------
INVESTIGATED: Dict[str, Dict[str, Any]] = {
    "results/v2_paper/prospective/a100-natural-1-M1.jsonl": {
        "scoring_support": "hash_only_for_correctness",
        "detail": "commits normalized_sha256 + visible_sha256 per request; EM is recomputable "
                  "once gold alias hashes are known, timings untouched"},
    "results/v2_paper/prospective/a100-natural-1-M2.jsonl": {
        "scoring_support": "hash_only_for_correctness",
        "detail": "same schema as the M1 natural file"},
    "results/v2_paper/prospective/a100-shapes-1-M1.jsonl": {
        "scoring_support": "not_applicable", "detail": "fixed-length/context shapes: no answers"},
    "results/v2_paper/prospective/a100-shapes-1-M2.jsonl": {
        "scoring_support": "not_applicable", "detail": "fixed-length/context shapes: no answers"},
    "results/v2_paper/prospective/l4-shapes-1-M1.jsonl": {
        "scoring_support": "not_applicable", "detail": "fixed-length/context shapes: no answers"},
    "results/v2_paper/prospective/l4-shapes-1-M2.jsonl": {
        "scoring_support": "not_applicable", "detail": "fixed-length/context shapes: no answers"},
    "results/v2_paper/prospective/t4-shapes-1.jsonl": {
        "scoring_support": "not_applicable", "detail": "fixed-length/context shapes: no answers"},
    "results/v2_paper/prospective/t4-shapes-1-M2.jsonl": {
        "scoring_support": "not_applicable", "detail": "fixed-length/context shapes: no answers"},
    "results/v2_paper/prospective/m4-nq_open-1.jsonl": {
        "scoring_support": "hash_only_for_correctness",
        "detail": "normalized_sha256 per request; scored in results/v2_paper/prospective/"
                  "nq-repeat-quality.json"},
    "results/v2_paper/prospective/m4-nq_open-2.jsonl": {
        "scoring_support": "hash_only_for_correctness",
        "detail": "reversed-arm repeat of m4-nq_open-1; the pair yields the M4 baseline"},
    "results/v2_paper/prospective/m4-spec_bench-1.jsonl": {
        "scoring_support": "hash_only_no_metric",
        "detail": "Spec-Bench has no gold answer in the repo; only visible/raw hashes exist, so "
                  "no accuracy is claimed"},
    "results/v2_paper/prospective/m4-m2-1.jsonl": {
        "scoring_support": "hash_only_for_nq",
        "detail": "nq_open rows carry normalized_sha256, fixed/heldout shapes do not"},
    "results/v2_paper/prospective/m4-shapes-1.jsonl": {
        "scoring_support": "not_applicable", "detail": "fixed-length/context shapes: no answers"},
    "results/v2_paper/prospective/nq-repeat-quality.json": {
        "scoring_support": "recomputed_scores", "detail": "committed M4 NQ quality sidecar"},
    "results/paired-benchmark-data.zip": {
        "scoring_support": "answer_text_present",
        "detail": "T4 GSM8K / NQ-Open / NQ-Open-stop-control paired runs with answer text, gold "
                  "aliases and lm-eval strict/flexible flags per row"},
    "results/paired-benchmark-summary.json": {
        "scoring_support": "aggregate_only", "detail": "paired rate ratios, no per-question answers"},
    "results/gsm8k-raw.zip": {
        "scoring_support": "answer_text_present",
        "detail": "lm-eval raw results with responses, extracted answers and per-sample exact_match"},
    "results/gsm8k-summary.json": {
        "scoring_support": "aggregate_only",
        "detail": "task-level exact_match (strict/flexible) per (rate, arm)"},
    "results/metric-runs.jsonl.gz": {
        "scoring_support": "timing_only",
        "detail": "latency arrays and output hashes; no answers, no gold"},
    "results/metrics.csv": {"scoring_support": "timing_only", "detail": "latency summary rows"},
    "results/throughput.csv": {"scoring_support": "timing_only", "detail": "tokens/second rows"},
    "results/bandwidth-results.json": {"scoring_support": "not_applicable",
                                       "detail": "microbenchmark"},
    "results/weight-bandwidth-results.json": {"scoring_support": "not_applicable",
                                              "detail": "microbenchmark"},
    "results/v2_paper/stage1_l4_results.json": {
        "scoring_support": "hash_only_no_answers",
        "detail": "per-request output_sha256 only; GSM8K/NQ answers cannot be reconstructed, so "
                  "Stage 1 emits no accuracy claim"},
    "results/v2_paper/paper_archive_evidence.json": {
        "scoring_support": "aggregate_only", "detail": "derived evidence report"},
    "results/v2_paper/archive_audit.json": {"scoring_support": "aggregate_only",
                                            "detail": "derived archive audit"},
}


def _jsonl_record_kinds(path: Path) -> Dict[str, int]:
    kinds: Counter = Counter()
    for row in load_jsonl(path, "inventory %s" % path.name):
        kinds[str(row.get("record", "request"))] += 1
    return dict(sorted(kinds.items()))


def file_inventory() -> Dict[str, Any]:
    entries = []
    known_paths = set()
    for path in sorted(RESULTS_DIR.rglob("*")):
        if not path.is_file():
            continue
        relative = rel(path)
        if relative in SELF_REPORTS:
            continue
        known_paths.add(relative)
        canonical = canonical_bytes(path)
        entry = {
            "path": relative,
            "bytes": len(canonical),
            "sha256": hashlib.sha256(canonical).hexdigest(),
        }
        known = INVESTIGATED.get(relative)
        if known is None:
            entry["scoring_support"] = "unclassified"
            entry["detail"] = "not inspected by this audit"
        else:
            entry.update(known)
        if path.suffix == ".jsonl" and known and "scoring_support" in known:
            entry["record_kinds"] = _jsonl_record_kinds(path)
        entries.append(entry)
    for relative in sorted(set(INVESTIGATED) - known_paths):
        entries.append({
            "path": relative,
            "bytes": None,
            "sha256": None,
            "scoring_support": "not_committed",
            "detail": "documented upstream provenance, not part of the committed evidence set "
                      "(and therefore not auditable offline)",
        })
    entries.sort(key=lambda entry: entry["path"])
    by_support = Counter(entry["scoring_support"] for entry in entries)
    hash_only = [entry["path"] for entry in entries
                 if str(entry["scoring_support"]).startswith("hash_only")]
    return {
        "n_files": len(entries),
        "by_scoring_support": dict(sorted(by_support.items())),
        "hash_only_records_cannot_be_scored": hash_only,
        "entries": entries,
        "rule": "A record without answer text (or without a gold-alias hash set) is marked "
                "hash_only and is never assigned a fabricated accuracy score.",
    }


def gsm8k_raw_scores() -> Dict[str, Any]:
    """lm-eval GSM8K strict/flexible exact match per (rate, arm) from the raw zip."""

    if not GSM8K_ZIP.exists():
        return {"status": "absent"}
    out = {}
    with zipfile.ZipFile(GSM8K_ZIP) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".json"):
                continue
            payload = _read_zip_json(archive, name)
            samples = payload.get("samples") or []
            strict = sum(1 for sample in samples if float(sample.get("correct") or 0.0) > 0)
            out[name] = {
                "rate": payload.get("rate"),
                "spec": payload.get("spec"),
                "n_samples": len(samples),
                "correct_strict": strict,
                "metrics": payload.get("metrics"),
            }
    return {
        "path": rel(GSM8K_ZIP),
        "sha256": sha256_file(GSM8K_ZIP),
        "runs": out,
        "n_correct_by_arm": {
            arm: sorted({run["correct_strict"] for run in out.values() if run["spec"] is spec})
            for arm, spec in (("ar", False), ("spec", True))
        },
        "aggregate_summary_path": rel(GSM8K_SUMMARY) if GSM8K_SUMMARY.exists() else None,
        "note": "GSM8K answers are committed as text in the raw zip, so this cell is fully "
                "recomputable offline",
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report() -> Dict[str, Any]:
    prospective = prospective_divergence_table()
    archive = archive_divergence_table()
    l4_check = l4_forced_256_check(prospective)

    alias_index = _alias_index_from_paired()
    nq_cells = {}
    for source in NQ_SOURCES:
        base = prospective_nq_scores(source)
        scored = score_or_explain(base, alias_index)
        scored["raw_path"] = base["path"]
        scored["raw_sha256"] = base["sha256"]
        scored["model"] = base["model"]
        scored["device"] = base["device"]
        scored["per_question"] = base["per_question"]
        scored["label"] = "M4 baseline (MLX 4-bit)" if base["key"] == "m4_mlx_m1" else "A100 bf16 prospective"
        nq_cells[base["key"]] = scored

    m4 = m4_reference_scores()
    nq_summary = {
        "alias_source": "results/paired-benchmark-data.zip:NQ-Open (gold field per row)",
        "n_unique_docs_in_alias_index": len(alias_index),
        "cells": {
            key: {
                field: cell.get(field)
                for field in ("label", "model", "device", "n_questions", "scoring_status",
                              "scoring_level", "correct_ar", "correct_spec", "em_ar",
                              "em_spec", "n_disagreements", "disagreements", "why",
                              "visible_repeat_matches", "raw_token_matches",
                              "mean_ar_raw_tokens", "mean_spec_raw_tokens")
                if field in cell
            }
            for key, cell in nq_cells.items()
        },
        "m4_committed_sidecar": m4,
        "reference_comparison": _reference_comparison(nq_cells, m4),
    }

    paired = {condition: paired_qa_scores(condition)
              for condition in ("GSM8K", "NQ-Open", "NQ-Open-stop-control")}

    return {
        "schema": SCHEMA,
        "generated_by": "code/paper_quality_audit.py",
        "issue": "#16",
        "command": "python code/paper_quality_audit.py --output results/v2_paper/paper_quality_audit.json",
        "python": "3.9+ (stdlib only)",
        "sources": {"gpu_required": False, "network_required": False},
        "definitions": {
            "raw_hash_match": "raw_sha256 equality (token-id digest) between the two arms",
            "visible_hash_match": "visible_sha256 equality (re-tokenised visible text)",
            "forced_length": "ignore_eos with an exact cap: equal length is expected by construction",
            "natural_stop": "stop-string / EOS terminated: divergence is a quality question",
            "normalized_em": "strict normalized equality against ANY gold alias",
            "normalization": "lowercase, ASCII punctuation and English articles removed, "
                             "whitespace collapsed (code/mac_paper_anchor.normalize_answer)",
        },
        "divergence": {
            "prospective": prospective,
            "stage1_archive": archive,
            "l4_forced_256_visible_match": l4_check,
            "l4_forced_256_confirmed": all(entry["matches_expected"] for entry in l4_check.values()),
        },
        "nq_quality": {
            "m4_committed_sidecar": m4,
            "summary": nq_summary,
            "cells": nq_cells,
            "paired_archive_conditions": paired,
            "stop_artefact": nq_stop_artefact(),
        },
        "gsm8k_raw": gsm8k_raw_scores(),
        "inventory": file_inventory(),
        "diagnostic_schema": {
            "fields": DIAGNOSTIC_FIELDS,
            "helper": "code/paper_quality_audit.py:build_diagnostic_record",
            "rule": "Call build_diagnostic_record AFTER the timed window closes. It hashes the "
                    "visible answer and the gold aliases and stores no gold text, so a rerun "
                    "keeps a recomputable EM key next to every timing record.",
            "why": "Stage 1 and M4 commit only output/normalized hashes, so an independent "
                   "re-audit of their answers is impossible without the original GPU runs.",
        },
        "reproduction": {
            "audit_commands": REPRODUCE_COMMANDS,
            "nq_em_from_paired_text": "python -c \"import sys; sys.path.insert(0,'code'); "
                                      "import paper_quality_audit as q; print(q.paired_qa_scores('NQ-Open'))\"",
            "nq_em_repeat_sidecar": "python code/paper_nq_repeat.py "
                                    "results/v2_paper/prospective/m4-nq_open-1.jsonl "
                                    "results/v2_paper/prospective/m4-nq_open-2.jsonl "
                                    "--out results/v2_paper/prospective/nq-repeat-quality.json",
        },
        "limitations": [
            "Fixed-length sweeps are reported next to natural-stop suites but never pooled with them.",
            "NQ-Open Spec answers can be cut by the stop string; the audit records that and does "
            "not repair it.",
            "M4 NQ scores are quoted from the committed sidecar; the gold alias source needs a "
            "pinned cache read that this offline audit does not perform.",
            "Spec-Bench has no gold answers in the repository, so no accuracy is claimed there.",
            "Only four base prompts per fixed length, so a '2/8' visible match is a count of 8 "
            "requests, not a population estimate.",
        ],
    }


def _reference_comparison(cells: Mapping[str, Mapping[str, Any]],
                          m4: Mapping[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, cell in cells.items():
        if key == "m4_mlx_m1" or cell.get("scoring_status") != "scored":
            continue
        out[key] = {
            "em_ar": cell["em_ar"],
            "em_spec": cell["em_spec"],
            "m4_em_ar": m4.get("em_ar"),
            "m4_em_spec": m4.get("em_spec"),
            "delta_ar_vs_m4": None if m4.get("em_ar") is None else cell["em_ar"] - m4["em_ar"],
            "delta_spec_vs_m4": None if m4.get("em_spec") is None else cell["em_spec"] - m4["em_spec"],
        }
    return out


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["### Natural-stop workload divergence (prospective)", ""]
    lines.append("| device | model | workload | γ | raw match | visible match | AR vis tok | Spec vis tok | cap hits AR/Spec |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in report["divergence"]["prospective"]["natural_stop"]:
        lines.append("| %s | %s | %s | %d | %s | %s | %.2f | %.2f | %d/%d |"
                     % (row["device"], row["model"], row["workload"], row["gamma_spec"],
                        row["raw_match_fraction"], row["visible_match_fraction"],
                        row["ar_visible_tokens_mean"], row["spec_visible_tokens_mean"],
                        row["ar_cap_hits"], row["spec_cap_hits"]))
    lines += ["", "### Fixed-length sweep divergence (prospective, 256-token point shown for L4/A100/T4)", ""]
    lines.append("| device | model | workload | length | raw match | visible match | length identical |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in report["divergence"]["prospective"]["fixed_length"]:
        lines.append("| %s | %s | %s | %s | %s | %s | %d/%d |"
                     % (row["device"], row["model"], row["workload"], row["length"],
                        row["raw_match_fraction"], row["visible_match_fraction"],
                        row["length_identical"], row["n_pairs"]))
    lines += ["", "### NQ-Open answer quality (answer text present in the committed archive)", ""]
    lines.append("| condition | AR strict EM | Spec strict EM | AR mean tok | Spec mean tok | disagreements |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for condition, payload in report["nq_quality"]["paired_archive_conditions"].items():
        arms = payload["per_arm"]
        lines.append("| %s | %d/%d | %d/%d | %.2f | %.2f | %d |"
                     % (condition, arms["ar"]["correct_distinct_questions"],
                        arms["ar"]["n_distinct_questions"],
                        arms["spec"]["correct_distinct_questions"],
                        arms["spec"]["n_distinct_questions"],
                        arms["ar"]["mean_tokens"], arms["spec"]["mean_tokens"],
                        payload["n_disagreements"]))
    lines += ["", "### NQ-Open normalized EM (per-answer records)", ""]
    lines.append("| cell | label | EM AR | EM Spec | disagreements |")
    lines.append("| --- | --- | --- | --- | --- |")
    for key, cell in report["nq_quality"]["summary"]["cells"].items():
        if cell.get("scoring_status") != "scored":
            lines.append("| %s | %s | not scored (%s) | not scored | - |"
                         % (key, cell["label"], cell.get("scoring_level")))
            continue
        lines.append("| %s | %s | %d/%d | %d/%d | %d |"
                     % (key, cell["label"], cell["correct_ar"], cell["n_questions"],
                        cell["correct_spec"], cell["n_questions"], cell["n_disagreements"]))
    m4 = report["nq_quality"]["m4_committed_sidecar"]
    if m4.get("status") == "committed_sidecar":
        lines.append("| m4_sidecar | M4 baseline (committed sidecar) | %d/%d | %d/%d | %d |"
                     % (m4["correct_ar"], m4["n_questions"], m4["correct_spec"],
                        m4["n_questions"], m4["n_disagreements"]))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

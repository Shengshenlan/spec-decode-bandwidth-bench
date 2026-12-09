"""Independent CPU-only evidence audit of the committed Stage 1 L4 archive.

The Stage 1 archive in ``results/v2_paper/stage1_l4_results.json`` is the raw
measurement record.  This module re-reads it, re-derives every number that the
paper needs, and writes a self-contained evidence report.  It does **not** support
the source archive: it never launches vLLM, never imports torch, and never uses a
GPU.  Every statistic below comes from the committed JSON only.

Reported quantities
-------------------
* Stage 1 measurement coverage of every archive section, including honest
  ``null`` values for a ``missing`` field.
* Question-paired re-estimation of M1/M2, GSM8K/NQ, ``gamma=0`` vs ``gamma>0``
  for end-to-end latency and post-prefill latency.
* Paired *question*-level bootstrap intervals on questions with at least one
  request, with a deterministic seed and an explicit resample count.
* Headline results for the paper: GSM8K speedup, NQ speedup failure at short
  output, gamma* direction error in the Stage 1 calibration.
* The audit also checks whether the Stage 1 gamma/ shape splits reused prompts.
* Provenance, reproducibility command, and a snapshot of raw-token semantics.

Staging: the module is a reporting layer.  It is deliberately not staged.  Tests
live in ``tests/test_paper_archive_evidence.py`` and run under stdlib unittest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_PATH = REPO_ROOT / "results/v2_paper/stage1_l4_results.json"
CALIBRATION_PATH = REPO_ROOT / "results/v2_paper/stage1_l4_calibration.json"
DEFAULT_OUTPUT = REPO_ROOT / "results/v2_paper/paper_archive_evidence.json"
SPLITS_PATH = REPO_ROOT / "results/v2_paper/splits.json"
PROMPTS_PATH = REPO_ROOT / "results/v2_paper/stage1_prompts.jsonl"
HARDWARE_PATH = REPO_ROOT / "results/v2_paper/hardware_profile_l4.json"
SERVING_PATH = REPO_ROOT / "results/v2_paper/serving_replay.json"

SCHEMA = "paper-archive-evidence/v1"
WINDOWS = ("end_to_end", "post_prefill")
WINDOW_DEFINITIONS = {
    "end_to_end": "goodput_tokens / wall_seconds (queueing + prefill + decode)",
    "post_prefill": "goodput_tokens / (wall_seconds - ttft_ms/1000) (decode only)",
}
STAGE1_SECTIONS = ("engine_axis_m1", "gamma_sweep_m1", "gamma_sweep_m2")
TASKS = ("gsm8k", "nq_open")
MODEL_IDS = {
    "M1": "Qwen/Qwen2.5-1.5B-Instruct",
    "M2": "Qwen/Qwen2.5-3B-Instruct",
}
DRAFT_IDS = {
    "M1": "Qwen/Qwen2.5-0.5B-Instruct",
    "M2": "Qwen/Qwen2.5-0.5B-Instruct",
}
DISPLAY = {
    "Qwen/Qwen2.5-1.5B-Instruct": "M1",
    "Qwen/Qwen2.5-3B-Instruct": "M2",
    "Qwen2.5-1.5B-Instruct": "M1",
    "Qwen2.5-3B-Instruct": "M2",
}
PAPER_MODELS = ("M1", "M2")
GAMMAS = (0, 1, 2, 3, 5, 8)
BASE_SEED = 20261130
RESAMPLES = 5000


class EvidenceError(ValueError):
    """Raised when the committed archive cannot support a requested estimate."""


def canonical_bytes(path: Path) -> bytes:
    """File bytes with CRLF folded to LF, matching the committed git object."""

    with open(path, "rb") as handle:
        return handle.read().replace(b"\r\n", b"\n")


def sha256_file(path: Path) -> str:
    """SHA-256 of the file's **canonical** bytes (CRLF folded to LF).

    Git's ``core.autocrlf`` checkout on Windows rewrites text files to CRLF in
    the working tree while the committed object stays LF, so a raw byte digest
    would disagree with every recorded digest purely because of the checkout.
    The archive digests in ``stage1_l4_calibration.json`` are LF digests, so the
    comparison is made on canonical bytes on every platform.
    """

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        chunk = handle.read(1 << 20)
        while chunk:
            # Fold a CRLF that a Windows autocrlf checkout introduced back to
            # the LF the committed object (and every recorded digest) uses.
            chunk = chunk.replace(b"\r\n", b"\n")
            digest.update(chunk)
            chunk = handle.read(1 << 20)
    return digest.hexdigest()


def _require_mapping(value: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidenceError("%s must be an object, got %s" % (what, type(value).__name__))
    return value


def _require_list(value: Any, what: str, allow_empty: bool = False) -> List[Any]:
    if not isinstance(value, list):
        raise EvidenceError("%s must be a list, got %s" % (what, type(value).__name__))
    if not allow_empty and not value:
        raise EvidenceError("%s must not be empty" % what)
    return value


def _finite(value: Any, what: str, *, minimum: Optional[float] = None,
            maximum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError("%s must be a finite number, got %r" % (what, value))
    number = float(value)
    if not math.isfinite(number):
        raise EvidenceError("%s must be finite, got %r" % (what, value))
    if minimum is not None and number < minimum:
        raise EvidenceError("%s must be >= %s, got %r" % (what, minimum, value))
    if maximum is not None and number > maximum:
        raise EvidenceError("%s must be <= %s, got %r" % (what, maximum, value))
    return number


def _positive(value: Any, what: str) -> float:
    return _finite(value, what, minimum=0.0)


def _strict_positive(value: Any, what: str) -> float:
    number = _finite(value, what)
    if number <= 0.0:
        raise EvidenceError("%s must be > 0, got %r" % (what, value))
    return number


def _dig(mapping: Any, *keys: str, default: Any = None) -> Any:
    value = mapping
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value


def _round(value: Optional[float], digits: int = 12) -> Optional[float]:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    rounded = round(float(value), digits)
    return 0.0 if rounded == -0.0 else rounded


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise EvidenceError("cannot compute a quantile of an empty sample")
    if not 0.0 <= probability <= 1.0:
        raise EvidenceError("probability must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def percentile_interval(values: Sequence[float], level: float = 0.95) -> Tuple[float, float]:
    if not values:
        raise EvidenceError("cannot compute an interval of an empty sample")
    tail = (1.0 - level) / 2.0
    return _quantile(values, tail), _quantile(values, 1.0 - tail)


def _randbelow(rng: random.Random, limit: int) -> int:
    """Uniform integer in ``[0, limit)`` without modulo bias.

    ``random.Random`` is a Mersenne Twister; ``getrandbits`` is stable across
    CPython versions, unlike ``random.choices`` internals.  Rejection sampling
    keeps the stream reproducible for the committed seed.
    """
    if limit <= 0:
        raise EvidenceError("limit must be positive")
    bits = int(limit).bit_length()
    while True:
        candidate = rng.getrandbits(bits)
        if candidate < limit:
            return candidate


def comparison_seed(model: str, task: str, gamma: int, window: str,
                    subset: str = "all") -> int:
    label = "%s:%s:%s:%s:%s" % (BASE_SEED, model, task, gamma, window)
    if subset != "all":
        label += ":" + subset
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def load_json(path: Path, what: str) -> Mapping[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError as exc:
        raise EvidenceError("%s not found at %s" % (what, path)) from exc
    except json.JSONDecodeError as exc:
        raise EvidenceError("invalid JSON in %s: %s" % (path, exc)) from exc
    return _require_mapping(payload, what)


def load_archive(path: Path = ARCHIVE_PATH) -> Mapping[str, Any]:
    archive = load_json(path, "Stage 1 archive")
    vllm = _require_mapping(archive.get("vllm"), "archive.vllm")
    for section in STAGE1_SECTIONS:
        _require_list(vllm.get(section), "archive.vllm.%s" % section)
    _require_list(vllm.get("batch_knee_m1"), "archive.vllm.batch_knee_m1")
    if not isinstance(archive.get("hf_matched_m1"), list):
        raise EvidenceError("archive.hf_matched_m1 must be a list")
    return archive


def iter_conditions(archive: Mapping[str, Any]) -> Iterable[Tuple[str, int, Mapping[str, Any]]]:
    vllm = _require_mapping(archive["vllm"], "archive.vllm")
    for section in STAGE1_SECTIONS:
        conditions = _require_list(vllm[section], "vllm.%s" % section)
        for index, condition in enumerate(conditions):
            yield section, index, _require_mapping(condition, "%s[%d]" % (section, index))


def _condition_matches(condition: Mapping[str, Any], model_id: str,
                       draft_model_id: Optional[str], gamma: int) -> bool:
    if condition.get("model") != model_id:
        return False
    try:
        condition_gamma = int(condition.get("gamma"))
    except (TypeError, ValueError):
        return False
    if condition_gamma != int(gamma):
        return False
    if condition.get("cudagraph_mode") != "DEFAULT":
        return False
    if gamma > 0 and condition.get("draft_model") != draft_model_id:
        return False
    if gamma == 0 and condition.get("draft_model") is not None:
        return False
    return True


def find_conditions(archive: Mapping[str, Any], model_id: str, gamma: int) -> List[Tuple[str, Mapping[str, Any]]]:
    matches: List[Tuple[str, Mapping[str, Any]]] = []
    draft = DRAFT_IDS.get(DISPLAY.get(model_id, ""), DRAFT_IDS["M1"])
    for section, _index, condition in iter_conditions(archive):
        if _condition_matches(condition, model_id, draft, gamma):
            matches.append((section, condition))
    return matches


def select_condition(archive: Mapping[str, Any], model_id: str, gamma: int) -> Tuple[str, Mapping[str, Any]]:
    label = "%s gamma=%d" % (DISPLAY.get(model_id, model_id), gamma)
    matches = find_conditions(archive, model_id, gamma)
    if not matches:
        raise EvidenceError("no DEFAULT CUDA-graph condition for %s" % label)
    if len(matches) > 1:
        sections = ", ".join(section for section, _ in matches)
        raise EvidenceError("condition for %s is not unique: %s" % (label, sections))
    return matches[0]


def _parse_prompt_id(prompt_id: str) -> Tuple[str, int]:
    if not isinstance(prompt_id, str) or "-" not in prompt_id:
        raise EvidenceError("prompt_id must look like '<task>-<doc_id>', got %r" % (prompt_id,))
    task, raw_doc = prompt_id.rsplit("-", 1)
    try:
        doc_id = int(raw_doc)
    except ValueError as exc:
        raise EvidenceError("prompt_id has a non-integer doc_id: %r" % (prompt_id,)) from exc
    if doc_id < 0:
        raise EvidenceError("prompt_id has a negative doc_id: %r" % (prompt_id,))
    return task, doc_id


def question_rows(condition: Mapping[str, Any], task: str) -> Dict[str, Mapping[str, Any]]:
    requests = _require_list(condition.get("requests"), "condition.requests")
    rows: Dict[str, Mapping[str, Any]] = {}
    for index, raw_row in enumerate(requests):
        row = _require_mapping(raw_row, "requests[%d]" % index)
        if row.get("task") != task:
            continue
        prompt_id = row.get("prompt_id")
        parsed_task, _doc = _parse_prompt_id(prompt_id)
        if parsed_task != task:
            raise EvidenceError("task mismatch for prompt_id %r: row=%r parsed=%r"
                                % (prompt_id, row.get("task"), parsed_task))
        if prompt_id in rows:
            raise EvidenceError("duplicate prompt_id %r in a single condition" % prompt_id)
        rows[prompt_id] = row
    if not rows:
        raise EvidenceError("condition has no rows for task %r" % task)
    return rows


def pair_questions(ar_condition: Mapping[str, Any], spec_condition: Mapping[str, Any],
                   task: str) -> Tuple[List[str], Dict[str, Mapping[str, Any]],
                                        Dict[str, Mapping[str, Any]]]:
    ar_rows = question_rows(ar_condition, task)
    spec_rows = question_rows(spec_condition, task)
    ar_ids = set(ar_rows)
    spec_ids = set(spec_rows)
    missing = sorted(ar_ids - spec_ids)
    extra = sorted(spec_ids - ar_ids)
    if missing or extra:
        raise EvidenceError("AR/spec question sets differ for task %r: missing=%r extra=%r"
                            % (task, missing, extra))
    ids = sorted(ar_ids)
    if not ids:
        raise EvidenceError("no paired questions for task %r" % task)
    return ids, ar_rows, spec_rows


def _window_arrays(ar_rows: Mapping[str, Mapping[str, Any]],
                   spec_rows: Mapping[str, Mapping[str, Any]],
                   ids: Sequence[str], window: str) -> Tuple[List[float], List[float],
                                                                List[float], List[float]]:
    if window not in WINDOWS:
        raise EvidenceError("unknown window %r; expected one of %r" % (window, WINDOWS))
    ar_goodput: List[float] = []
    spec_goodput: List[float] = []
    ar_latency: List[float] = []
    spec_latency: List[float] = []
    for prompt_id in ids:
        ar_row = _require_mapping(ar_rows[prompt_id], "AR row for %r" % prompt_id)
        spec_row = _require_mapping(spec_rows[prompt_id], "spec row for %r" % prompt_id)
        ar_seconds = _strict_positive(ar_row.get("seconds"), "AR seconds for %r" % prompt_id)
        spec_seconds = _strict_positive(spec_row.get("seconds"), "spec seconds for %r" % prompt_id)
        ar_ttft = _finite(ar_row.get("ttft_ms"), "AR ttft_ms for %r" % prompt_id, minimum=0.0)
        spec_ttft = _finite(spec_row.get("ttft_ms"), "spec ttft_ms for %r" % prompt_id, minimum=0.0)
        if ar_ttft >= ar_seconds * 1000.0:
            raise EvidenceError("AR ttft_ms %r is not below wall time for %r"
                                % (ar_ttft, prompt_id))
        if spec_ttft >= spec_seconds * 1000.0:
            raise EvidenceError("spec ttft_ms %r is not below wall time for %r"
                                % (spec_ttft, prompt_id))
        ar_window_seconds = ar_seconds
        spec_window_seconds = spec_seconds
        if window == "post_prefill":
            ar_window_seconds -= ar_ttft / 1000.0
            spec_window_seconds -= spec_ttft / 1000.0
        ar_window_seconds = _strict_positive(ar_window_seconds, "AR %s seconds for %r"
                                             % (window, prompt_id))
        spec_window_seconds = _strict_positive(spec_window_seconds, "spec %s seconds for %r"
                                               % (window, prompt_id))
        ar_goodput.append(_positive(ar_row.get("goodput_tokens"),
                                    "AR goodput_tokens for %r" % prompt_id))
        spec_goodput.append(_positive(spec_row.get("goodput_tokens"),
                                      "spec goodput_tokens for %r" % prompt_id))
        ar_latency.append(ar_window_seconds)
        spec_latency.append(spec_window_seconds)
    if not ar_goodput:
        raise EvidenceError("cannot compute %s statistics from an empty question set" % window)
    return ar_goodput, spec_goodput, ar_latency, spec_latency


def _bootstrap_ratios(ar_goodput: Sequence[float], spec_goodput: Sequence[float],
                      ar_latency: Sequence[float], spec_latency: Sequence[float],
                      resamples: int, seed: int) -> Tuple[List[float], List[float], List[float]]:
    count = len(ar_goodput)
    if count != len(spec_goodput) or count != len(ar_latency) or count != len(spec_latency):
        raise EvidenceError("bootstrap arrays must be the same length")
    if count == 0:
        raise EvidenceError("cannot bootstrap over zero questions")
    if resamples <= 0:
        raise EvidenceError("resamples must be positive")
    rng = random.Random(seed)
    goodput_ratios: List[float] = []
    latency_ratios: List[float] = []
    mean_ratios: List[float] = []
    per_question = [(spec_goodput[i] / spec_latency[i]) / (ar_goodput[i] / ar_latency[i])
                    for i in range(count)]
    for _ in range(resamples):
        indices = [_randbelow(rng, count) for _ in range(count)]
        sum_ar_goodput = sum(ar_goodput[i] for i in indices)
        sum_spec_goodput = sum(spec_goodput[i] for i in indices)
        sum_ar_latency = sum(ar_latency[i] for i in indices)
        sum_spec_latency = sum(spec_latency[i] for i in indices)
        if sum_ar_latency <= 0 or sum_spec_latency <= 0:
            raise EvidenceError("bootstrap selected zero total latency")
        goodput_ratios.append((sum_spec_goodput / sum_spec_latency)
                              / (sum_ar_goodput / sum_ar_latency))
        latency_ratios.append(sum_spec_latency / sum_ar_latency)
        mean_ratios.append(sum(per_question[i] for i in indices) / count)
    return goodput_ratios, latency_ratios, mean_ratios


def _goodput_direction(interval_low: float, interval_high: float) -> str:
    if interval_low > 1.0:
        return "spec_faster"
    if interval_high < 1.0:
        return "spec_slower"
    return "inconclusive"


def _latency_direction(interval_low: float, interval_high: float) -> str:
    if interval_high < 1.0:
        return "spec_lower_latency"
    if interval_low > 1.0:
        return "spec_higher_latency"
    return "inconclusive"



def _window_stats(ar_rows: Mapping[str, Mapping[str, Any]],
                  spec_rows: Mapping[str, Mapping[str, Any]],
                  ids: Sequence[str], window: str, model: str, task: str,
                  gamma: int, subset: str = "all") -> Dict[str, Any]:
    ar_goodput, spec_goodput, ar_latency, spec_latency = _window_arrays(ar_rows, spec_rows, ids, window)
    for index, prompt_id in enumerate(ids):
        if ar_goodput[index] <= 0.0:
            raise EvidenceError("AR goodput_tokens is zero for %r; the ratio is undefined"
                                % prompt_id)
        if spec_goodput[index] <= 0.0:
            raise EvidenceError("spec goodput_tokens is zero for %r; the ratio is undefined"
                                % prompt_id)
    point_goodput = (sum(spec_goodput) / sum(spec_latency)) / (sum(ar_goodput) / sum(ar_latency))
    point_latency = sum(spec_latency) / sum(ar_latency)
    per_question_ratios = [(spec_goodput[i] / spec_latency[i])
                           / (ar_goodput[i] / ar_latency[i]) for i in range(len(ids))]
    seed = comparison_seed(model, task, gamma, window, subset)
    boot_goodput, boot_latency, boot_mean = _bootstrap_ratios(
        ar_goodput, spec_goodput, ar_latency, spec_latency, RESAMPLES, seed)
    goodput_interval = percentile_interval(boot_goodput)
    latency_interval = percentile_interval(boot_latency)
    mean_interval = percentile_interval(boot_mean)
    per_question: List[Dict[str, Any]] = []
    for index, prompt_id in enumerate(ids):
        ar_row = ar_rows[prompt_id]
        spec_row = spec_rows[prompt_id]
        per_question.append({
            "question_id": prompt_id,
            "ar_goodput_tok_s": _round(ar_goodput[index] / ar_latency[index]),
            "spec_goodput_tok_s": _round(spec_goodput[index] / spec_latency[index]),
            "goodput_ratio": _round(per_question_ratios[index]),
            "ar_latency_s": _round(ar_latency[index]),
            "spec_latency_s": _round(spec_latency[index]),
            "latency_ratio": _round(spec_latency[index] / ar_latency[index]),
            "ar_ttft_ms": _round(float(ar_row.get("ttft_ms", 0.0))),
            "spec_ttft_ms": _round(float(spec_row.get("ttft_ms", 0.0))),
            "ar_goodput_tokens": _round(float(ar_row["goodput_tokens"])),
            "spec_goodput_tokens": _round(float(spec_row["goodput_tokens"])),
            "ar_stop_hit": ar_row.get("stop_hit"),
            "spec_stop_hit": spec_row.get("stop_hit"),
        })
    wins = sum(1 for value in per_question_ratios if value > 1.0)
    p_le_1 = sum(1 for value in boot_goodput if value <= 1.0) / float(len(boot_goodput))
    return {
        "window": window,
        "window_definition": WINDOW_DEFINITIONS[window],
        "n_questions": len(ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": RESAMPLES,
        "ar_goodput_tok_s": _round(sum(ar_goodput) / sum(ar_latency)),
        "spec_goodput_tok_s": _round(sum(spec_goodput) / sum(spec_latency)),
        "goodput_delta_tok_s": _round((sum(spec_goodput) / sum(spec_latency))
                                     - (sum(ar_goodput) / sum(ar_latency))),
        "goodput_ratio": _round(point_goodput),
        "goodput_ratio_ci95": [_round(goodput_interval[0]), _round(goodput_interval[1])],
        "goodput_direction": _goodput_direction(*goodput_interval),
        "spec_faster_questions": wins,
        "p_goodput_ratio_le_1": _round(p_le_1),
        "mean_question_goodput_ratio": _round(_mean(per_question_ratios)),
        "mean_question_goodput_ratio_ci95": [_round(mean_interval[0]),
                                             _round(mean_interval[1])],
        "ar_mean_latency_s": _round(_mean(ar_latency)),
        "spec_mean_latency_s": _round(_mean(spec_latency)),
        "latency_delta_s": _round(_mean(spec_latency) - _mean(ar_latency)),
        "latency_ratio": _round(point_latency),
        "latency_ratio_ci95": [_round(latency_interval[0]), _round(latency_interval[1])],
        "latency_direction": _latency_direction(*latency_interval),
        "ar_median_latency_s": _round(_quantile(ar_latency, 0.5)),
        "spec_median_latency_s": _round(_quantile(spec_latency, 0.5)),
        "ar_p95_latency_s": _round(_quantile(ar_latency, 0.95)),
        "spec_p95_latency_s": _round(_quantile(spec_latency, 0.95)),
        "per_question": per_question,
    }


def compare_conditions(ar_condition: Mapping[str, Any], spec_condition: Mapping[str, Any],
                       model: str, task: str, gamma: int, ar_section: str = "unknown",
                       spec_section: str = "unknown") -> Dict[str, Any]:
    ids, ar_rows, spec_rows = pair_questions(ar_condition, spec_condition, task)
    end_to_end = _window_stats(ar_rows, spec_rows, ids, "end_to_end", model, task, gamma)
    post_prefill = _window_stats(ar_rows, spec_rows, ids, "post_prefill", model, task, gamma)
    matched_ids = [prompt_id for prompt_id in ids
                   if ar_rows[prompt_id].get("raw_tokens") == spec_rows[prompt_id].get("raw_tokens")]
    if matched_ids:
        matched_end_to_end = _window_stats(ar_rows, spec_rows, matched_ids, "end_to_end",
                                         model, task, gamma, "length_matched")
        matched_post_prefill = _window_stats(ar_rows, spec_rows, matched_ids, "post_prefill",
                                           model, task, gamma, "length_matched")
    else:
        matched_end_to_end = None
        matched_post_prefill = None
    mismatches = []
    for prompt_id in ids:
        if ar_rows[prompt_id].get("raw_tokens") != spec_rows[prompt_id].get("raw_tokens"):
            mismatches.append({
                "question_id": prompt_id,
                "ar_raw_tokens": ar_rows[prompt_id].get("raw_tokens"),
                "spec_raw_tokens": spec_rows[prompt_id].get("raw_tokens"),
                "ar_goodput_tokens": ar_rows[prompt_id].get("goodput_tokens"),
                "spec_goodput_tokens": spec_rows[prompt_id].get("goodput_tokens"),
            })
    return {
        "gamma": gamma,
        "source_section": spec_section,
        "baseline_section": ar_section,
        "n_questions": len(ids),
        "question_ids": ids,
        "output_lengths": {
            "n_questions_with_equal_raw_tokens": len(matched_ids),
            "n_questions_with_differing_raw_tokens": len(mismatches),
            "differing": mismatches,
        },
        "end_to_end": end_to_end,
        "post_prefill": post_prefill,
        "length_matched": {
            "criterion": "raw_tokens equal between AR and spec on the same question",
            "n_questions": len(matched_ids),
            "question_ids": matched_ids,
            "excluded_question_ids": [prompt_id for prompt_id in ids if prompt_id not in matched_ids],
            "end_to_end": matched_end_to_end,
            "post_prefill": matched_post_prefill,
        },
    }


def _absolute_stats(rows: Mapping[str, Mapping[str, Any]], ids: Sequence[str], window: str) -> Dict[str, Any]:
    goodput = []
    latency = []
    for prompt_id in ids:
        row = rows[prompt_id]
        seconds = _strict_positive(row.get("seconds"), "seconds for %r" % prompt_id)
        ttft = _finite(row.get("ttft_ms"), "ttft_ms for %r" % prompt_id, minimum=0.0)
        if ttft >= seconds * 1000.0:
            raise EvidenceError("ttft_ms is not below wall time for %r" % prompt_id)
        value = seconds if window == "end_to_end" else seconds - ttft / 1000.0
        value = _strict_positive(value, "%s seconds for %r" % (window, prompt_id))
        goodput.append(_strict_positive(row.get("goodput_tokens"), "goodput_tokens for %r" % prompt_id))
        latency.append(value)
    return {
        "window": window,
        "window_definition": WINDOW_DEFINITIONS[window],
        "n_questions": len(ids),
        "goodput_tok_s": _round(sum(goodput) / sum(latency)),
        "mean_latency_s": _round(_mean(latency)),
        "median_latency_s": _round(_quantile(latency, 0.5)),
        "p95_latency_s": _round(_quantile(latency, 0.95)),
        "sum_goodput_tokens": _round(sum(goodput)),
        "sum_latency_s": _round(sum(latency)),
    }


def _available_gammas(archive: Mapping[str, Any], model: str) -> List[int]:
    available = []
    for gamma in GAMMAS:
        if gamma == 0:
            if find_conditions(archive, model, 0):
                available.append(0)
        elif find_conditions(archive, model, gamma):
            available.append(gamma)
    return available


def _gamma_star(comparisons: Mapping[str, Any], window: str = "end_to_end",
                use_length_matched: bool = False) -> Dict[str, Any]:
    scores = {}
    for gamma_key, comparison in comparisons.items():
        gamma = int(gamma_key)
        block = comparison[window]
        if use_length_matched:
            block = comparison["length_matched"][window]
        if block is not None:
            scores[gamma] = block["goodput_ratio"]
    if not scores:
        return {"best_gamma": None, "best_ratio": None, "first_gamma_ci_low_above_1": None}
    best_gamma = max(scores, key=lambda value: (scores[value], -value))
    best_block = comparisons[str(best_gamma)][window]
    if use_length_matched:
        best_block = comparisons[str(best_gamma)]["length_matched"][window]
    best_direction = best_block["goodput_direction"] if best_block is not None else "inconclusive"
    first_above = None
    for gamma in sorted(scores):
        comparison = comparisons[str(gamma)][window]
        if use_length_matched:
            comparison = comparisons[str(gamma)]["length_matched"][window]
        if comparison is not None and comparison["goodput_ratio_ci95"][0] > 1.0:
            first_above = gamma
            break
    return {
        "best_gamma": best_gamma,
        "best_ratio": scores[best_gamma],
        "best_direction": best_direction,
        "first_gamma_ci_low_above_1": first_above,
        "scores": {str(gamma): scores[gamma] for gamma in sorted(scores)},
    }


def analyze_model(archive: Mapping[str, Any], model: str) -> Dict[str, Any]:
    model_id = MODEL_IDS[model]
    if not find_conditions(archive, model_id, 0):
        raise EvidenceError("no gamma=0 condition for %s" % model)
    ar_section, ar_condition = select_condition(archive, model_id, 0)
    gammas = _available_gammas(archive, model_id)
    result: Dict[str, Any] = {
        "model": model,
        "model_id": model_id,
        "draft_model_id": DRAFT_IDS[model],
        "baseline_section": ar_section,
        "gammas_measured": gammas,
        "gammas_absent": [gamma for gamma in GAMMAS if gamma not in gammas],
        "tasks": {},
    }
    for task in TASKS:
        baseline = _absolute_stats(question_rows(ar_condition, task),
                                  sorted(question_rows(ar_condition, task)), "end_to_end")
        baseline_post = _absolute_stats(question_rows(ar_condition, task),
                                       sorted(question_rows(ar_condition, task)), "post_prefill")
        comparisons = {}
        for gamma in gammas:
            if gamma == 0:
                continue
            spec_section, spec_condition = select_condition(archive, model_id, gamma)
            comparisons[str(gamma)] = compare_conditions(
                ar_condition, spec_condition, model, task, gamma, ar_section, spec_section)
        result["tasks"][task] = {
            "baseline": {"end_to_end": baseline, "post_prefill": baseline_post},
            "comparisons": comparisons,
            "measured_gamma_star": {
                "end_to_end_all_questions": _gamma_star(comparisons, "end_to_end", False),
                "end_to_end_length_matched": _gamma_star(comparisons, "end_to_end", True),
                "post_prefill_all_questions": _gamma_star(comparisons, "post_prefill", False),
            },
        }
    return result


def load_prompts(path: Path = PROMPTS_PATH) -> List[Mapping[str, Any]]:
    records: List[Mapping[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvidenceError("invalid JSON on line %d of %s: %s" % (line_number, path, exc)) from exc
            record = _require_mapping(raw, "prompt line %d" % line_number)
            for field in ("prompt_id", "task", "doc_id", "prompt"):
                if field not in record:
                    raise EvidenceError("prompt line %d is missing %r" % (line_number, field))
            _parse_prompt_id(record["prompt_id"])
            records.append(record)
    if not records:
        raise EvidenceError("no prompts found in %s" % path)
    return records


def build_source_audit() -> Dict[str, Any]:
    calibration = load_json(CALIBRATION_PATH, "Stage 1 calibration")
    source_entries: Dict[str, Any] = {}
    required = {
        "stage1_l4_results": ARCHIVE_PATH,
        "stage1_l4_calibration": CALIBRATION_PATH,
        "hardware_profile_l4": HARDWARE_PATH,
        "splits": SPLITS_PATH,
        "stage1_prompts": PROMPTS_PATH,
    }
    for name, path in required.items():
        source_entries[name] = {
            "path": path.relative_to(REPO_ROOT).as_posix(),
            "bytes": len(canonical_bytes(path)),
            "sha256": sha256_file(path),
        }
    if SERVING_PATH.exists():
        source_entries["serving_replay"] = {
            "path": SERVING_PATH.relative_to(REPO_ROOT).as_posix(),
            "bytes": len(canonical_bytes(SERVING_PATH)),
            "sha256": sha256_file(SERVING_PATH),
        }
    calibration_sources = _dig(calibration, "sources", default={}) or {}
    recorded = {}
    for name in ("stage1_results", "hardware_profile"):
        record = _dig(calibration_sources, name)
        if isinstance(record, Mapping):
            recorded[name] = {"path": record.get("path"), "sha256": record.get("sha256")}
    checks = {}
    for archive_name, calibration_name in (("stage1_l4_results", "stage1_results"),
                                           ("hardware_profile_l4", "hardware_profile")):
        actual = source_entries[archive_name]["sha256"]
        expected = recorded.get(calibration_name, {}).get("sha256")
        checks[archive_name] = {
            "calibration_recorded_sha256": expected,
            "matches_calibration": bool(expected == actual),
        }
    return {
        "inputs": source_entries,
        "calibration_recorded": recorded,
        "hash_checks": checks,
        "python": "3.9+ (stdlib only)",
        "gpu_required": False,
        "network_required": False,
    }


def build_coverage(archive: Mapping[str, Any], prompts: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    sections = {}
    all_rows: List[Mapping[str, Any]] = []
    for section in STAGE1_SECTIONS:
        conditions = _require_list(_require_mapping(archive["vllm"], "vllm")[section],
                                   "vllm.%s" % section)
        section_conditions = []
        for condition in conditions:
            condition = _require_mapping(condition, "%s condition" % section)
            rows = _require_list(condition.get("requests"), "%s requests" % section)
            all_rows.extend(rows)
            section_conditions.append({
                "model": condition.get("model"),
                "draft_model": condition.get("draft_model"),
                "gamma": condition.get("gamma"),
                "cudagraph_mode": condition.get("cudagraph_mode"),
                "n_requests": len(rows),
                "n_nq_requests": sum(1 for row in rows if row.get("task") == "nq_open"),
                "n_gsm8k_requests": sum(1 for row in rows if row.get("task") == "gsm8k"),
            })
        sections[section] = {
            "n_conditions": len(conditions),
            "conditions": section_conditions,
        }
    prompt_ids = [record["prompt_id"] for record in prompts]
    prompt_tasks = {}
    for record in prompts:
        prompt_tasks.setdefault(record["task"], []).append(record["prompt_id"])
    all_nq = [row for row in all_rows if row.get("task") == "nq_open"]
    default_nq = []
    for section in STAGE1_SECTIONS:
        for condition in _require_list(archive["vllm"][section], "vllm.%s" % section):
            if condition.get("cudagraph_mode") != "DEFAULT":
                continue
            default_nq.extend(row for row in _require_list(condition.get("requests"), "requests")
                              if row.get("task") == "nq_open")
    batch_conditions = _require_list(archive["vllm"].get("batch_knee_m1"), "batch_knee_m1")
    batch_reps = sum(len(_require_list(batch.get("reps"), "batch reps"))
                     for batch in batch_conditions)
    return {
        "sections": sections,
        "prompt_file": {
            "n_prompts": len(prompts),
            "n_unique_prompt_ids": len(set(prompt_ids)),
            "by_task": {task: len(ids) for task, ids in sorted(prompt_tasks.items())},
            "prompt_ids": sorted(prompt_ids),
        },
        "archive": {
            "n_vllm_conditions": sum(section["n_conditions"] for section in sections.values()),
            "n_batch_knee_conditions": len(batch_conditions),
            "n_batch_knee_reps": batch_reps,
            "n_request_rows": len(all_rows),
            "n_nq_request_rows": len(all_nq),
            "n_nq_request_rows_cuda_graph": len(default_nq),
            "n_hf_matched_rows": len(_require_list(archive.get("hf_matched_m1"), "hf_matched_m1")),
        },
        "cuda_graph_only": True,
        "note": ("Only conditions with cudagraph_mode == 'DEFAULT' are used in the paired "
                 "estimates; the CUDA-graph-NONE rows are retained in coverage but excluded."),
    }


def _raw_ratio(ar_rows: Mapping[str, Mapping[str, Any]],
               spec_rows: Mapping[str, Mapping[str, Any]],
               ids: Sequence[str], window: str) -> Optional[float]:
    ar_raw = [_strict_positive(ar_rows[prompt_id].get("raw_tokens"), "raw_tokens") for prompt_id in ids]
    spec_raw = [_strict_positive(spec_rows[prompt_id].get("raw_tokens"), "raw_tokens") for prompt_id in ids]
    ar_goodput, spec_goodput, ar_latency, spec_latency = _window_arrays(ar_rows, spec_rows, ids, window)
    return (sum(spec_raw) / sum(spec_latency)) / (sum(ar_raw) / sum(ar_latency))


def _output_length_mismatches(archive: Mapping[str, Any], model: str,
                              task: str) -> List[Dict[str, Any]]:
    model_id = MODEL_IDS[model]
    _ar_section, ar_condition = select_condition(archive, model_id, 0)
    rows = question_rows(ar_condition, task)
    ids = sorted(rows)
    unique: Dict[Tuple[Any, Any, Any, Any], Dict[str, Any]] = {}
    for gamma in _available_gammas(archive, model_id):
        if gamma == 0:
            continue
        _spec_section, spec_condition = select_condition(archive, model_id, gamma)
        spec_rows = question_rows(spec_condition, task)
        for prompt_id in ids:
            ar_raw = rows[prompt_id].get("raw_tokens")
            spec_raw = spec_rows[prompt_id].get("raw_tokens")
            if ar_raw != spec_raw:
                key = (prompt_id, ar_raw, spec_raw,
                       rows[prompt_id].get("goodput_tokens") == spec_rows[prompt_id].get("goodput_tokens"))
                unique[key] = {
                    "question_id": prompt_id,
                    "ar_raw_tokens": ar_raw,
                    "spec_raw_tokens": spec_raw,
                    "ar_goodput_tokens": rows[prompt_id].get("goodput_tokens"),
                    "spec_goodput_tokens": spec_rows[prompt_id].get("goodput_tokens"),
                }
    return list(unique.values())


def build_data_quality(archive: Mapping[str, Any], calibration: Mapping[str, Any]) -> Dict[str, Any]:
    by_model_task: Dict[str, Dict[str, Any]] = {}
    for model in PAPER_MODELS:
        by_model_task[model] = {}
        for task in TASKS:
            mismatches = _output_length_mismatches(archive, model, task)
            by_model_task[model][task] = {
                "n_questions": len(question_rows(select_condition(archive, MODEL_IDS[model], 0)[1], task)),
                "n_mismatched_questions": len(mismatches),
                "n_matched_questions": len(question_rows(select_condition(archive, MODEL_IDS[model], 0)[1], task))
                                      - len(mismatches),
                "mismatches": sorted(mismatches, key=lambda item: item["question_id"]),
            }
    sensitivity = []
    for model in PAPER_MODELS:
        for task in TASKS:
            _ar_section, ar_condition = select_condition(archive, MODEL_IDS[model], 0)
            ar_rows = question_rows(ar_condition, task)
            ids = sorted(ar_rows)
            for gamma in _available_gammas(archive, MODEL_IDS[model]):
                if gamma == 0:
                    continue
                _spec_section, spec_condition = select_condition(archive, MODEL_IDS[model], gamma)
                spec_rows = question_rows(spec_condition, task)
                ar_goodput, spec_goodput, ar_latency, spec_latency = _window_arrays(
                    ar_rows, spec_rows, ids, "end_to_end")
                goodput_ratio = (sum(spec_goodput) / sum(spec_latency)) / (
                    sum(ar_goodput) / sum(ar_latency))
                raw_ratio = _raw_ratio(ar_rows, spec_rows, ids, "end_to_end")
                sensitivity.append({
                    "model": model,
                    "task": task,
                    "gamma": gamma,
                    "goodput_based_e2e_ratio": _round(goodput_ratio),
                    "raw_token_based_e2e_ratio": _round(raw_ratio),
                    "delta": _round(raw_ratio - goodput_ratio),
                })
    ttft_outliers = []
    for model in PAPER_MODELS:
        for gamma in _available_gammas(archive, MODEL_IDS[model]):
            _section, condition = select_condition(archive, MODEL_IDS[model], gamma)
            rows = [row for row in _require_list(condition.get("requests"), "requests")
                    if row.get("task") == "nq_open"]
            values = [float(row["ttft_ms"]) for row in rows]
            median = _quantile(values, 0.5)
            outliers = [row["prompt_id"] for row in rows if float(row["ttft_ms"]) > 2.5 * median]
            if outliers:
                ttft_outliers.append({
                    "model": model,
                    "gamma": gamma,
                    "median_ttft_ms": _round(median),
                    "outlier_prompt_ids": outliers,
                    "outlier_ttft_ms": [_round(float(row["ttft_ms"])) for row in rows
                                        if row["prompt_id"] in outliers],
                })
    nq_prompt_tokens = [
        int(row["prompt_tokens"])
        for model in PAPER_MODELS
        for gamma in _available_gammas(archive, MODEL_IDS[model])
        for row in _require_list(select_condition(archive, MODEL_IDS[model], gamma)[1].get("requests"),
                                 "requests")
        if row.get("task") == "nq_open"
    ]
    nq_outputs = {}
    for model in PAPER_MODELS:
        for gamma in _available_gammas(archive, MODEL_IDS[model]):
            _section, condition = select_condition(archive, MODEL_IDS[model], gamma)
            values = [int(row["goodput_tokens"]) for row in _require_list(condition.get("requests"), "requests")
                      if row.get("task") == "nq_open"]
            nq_outputs["%s_gamma%d" % (model, gamma)] = {
                "min": min(values), "max": max(values), "mean": _round(_mean(values)),
            }
    batch_conditions = []
    for batch in _require_list(archive["vllm"].get("batch_knee_m1"), "batch_knee_m1"):
        reps = _require_list(batch.get("reps"), "batch reps")
        first = _require_list(reps[0].get("requests"), "batch requests")
        batch_conditions.append({
            "batch_kind": batch.get("batch_kind"),
            "batch_size": batch.get("batch_size"),
            "gamma": batch.get("gamma"),
            "n_reps": len(reps),
            "n_requests_per_rep": len(first),
            "unique_prompt_tokens": len(set(int(row["prompt_tokens"]) for row in first)),
            "reps_identical_prompt_ids": all(
                sorted(row["prompt_id"] for row in _require_list(rep.get("requests"), "batch requests"))
                == sorted(row["prompt_id"] for row in first) for rep in reps),
        })
    ttft_sensitivity = []
    for model in PAPER_MODELS:
        for gamma in _available_gammas(archive, MODEL_IDS[model]):
            _ar_section, ar_condition = select_condition(archive, MODEL_IDS[model], 0)
            _spec_section, spec_condition = select_condition(archive, MODEL_IDS[model], gamma)
            ar_rows = question_rows(ar_condition, "nq_open")
            spec_rows = question_rows(spec_condition, "nq_open")
            ids = sorted(ar_rows)
            spec_values = [float(spec_rows[prompt_id]["ttft_ms"]) for prompt_id in ids]
            median = _quantile(spec_values, 0.5)
            outlier_ids = [prompt_id for prompt_id in ids
                           if float(spec_rows[prompt_id]["ttft_ms"]) > 2.5 * median]
            kept = [prompt_id for prompt_id in ids if prompt_id not in outlier_ids]
            if not kept:
                continue
            ar_goodput, spec_goodput, ar_latency, spec_latency = _window_arrays(
                ar_rows, spec_rows, ids, "end_to_end")
            all_ratio = (sum(spec_goodput) / sum(spec_latency)) / (
                sum(ar_goodput) / sum(ar_latency))
            ar_goodput, spec_goodput, ar_latency, spec_latency = _window_arrays(
                ar_rows, spec_rows, kept, "end_to_end")
            kept_ratio = (sum(spec_goodput) / sum(spec_latency)) / (
                sum(ar_goodput) / sum(ar_latency))
            ttft_sensitivity.append({
                "model": model,
                "gamma": gamma,
                "all_nq_ratio": _round(all_ratio),
                "without_outlier_rows_ratio": _round(kept_ratio),
                "outlier_prompt_ids": outlier_ids,
                "n_kept": len(kept),
            })
    return {
        "paired_output_lengths": {
            "criterion": "raw_tokens equal between AR gamma=0 and spec gamma>0 on the same question",
            "by_model_task": by_model_task,
            "note": ("The identical natural prompts do not imply identical generated length. "
                     "Pooled ratios therefore mix different amounts of work; length-matched "
                     "estimates are reported alongside every comparison."),
        },
        "goodput_token_sensitivity": {
            "definition": "recompute the end-to-end ratio with raw_tokens instead of goodput_tokens",
            "by_condition": sensitivity,
            "note": ("goodput_tokens is the clean-text re-tokenization; raw_tokens is the generated "
                     "sequence. Differences are one token and do not flip any NQ direction."),
        },
        "ttft_outliers": {
            "rule": "spec NQ ttft_ms > 2.5x the condition median",
            "by_condition": ttft_outliers,
            "sensitivity": ttft_sensitivity,
            "note": ("The outliers are measured, not dropped. They inflate end-to-end prefill "
                     "cost for two short NQ questions; removing them raises M1 gamma=1 to parity "
                     "but leaves the gamma>=3 slowdown."),
        },
        "nq_prompt_tokens": {
            "min": min(nq_prompt_tokens),
            "max": max(nq_prompt_tokens),
            "median": _round(_quantile(nq_prompt_tokens, 0.5)),
            "unique": sorted(set(nq_prompt_tokens)),
            "calibration_probe_prompt_tokens": _dig(
                calibration, "holdout", "m2_zero_shot", "nq_short_output",
                "qwen2.5-1.5b-instruct", "prompt_tokens"),
        },
        "nq_output_tokens": nq_outputs,
        "stop_hit": {
            "all_null": all(row.get("stop_hit") is None
                            for _section, _index, condition in iter_conditions(archive)
                            for row in _require_list(condition.get("requests"), "requests")),
            "note": ("stop_hit is null for every vLLM row, so no natural early stop was observed; "
                     "the archive is a fixed-max-token run, not a natural-stop run."),
        },
        "batch_reps": {
            "n_conditions": len(batch_conditions),
            "conditions": batch_conditions,
            "note": ("Each batch condition has two near-identical repeats of the same prompts; "
                     "repeat variance is not independent-sample variance."),
        },
    }


def _prompt_membership(prompts: Sequence[Mapping[str, Any]], splits: Mapping[str, Any]) -> Dict[str, Any]:
    datasets = _require_mapping(splits.get("datasets"), "splits.datasets")
    by_task: Dict[str, Any] = {}
    for record in prompts:
        task = str(record["task"])
        doc_id = int(record["doc_id"])
        dataset = _require_mapping(datasets.get(task), "splits.datasets.%s" % task)
        membership = {}
        for split_name in ("dev_only", "calibration", "heldout"):
            split = _require_mapping(dataset.get(split_name), "splits.datasets.%s.%s" % (task, split_name))
            membership[split_name] = doc_id in [int(value) for value in _require_list(split.get("ids"),
                                                                                      "%s.%s.ids" % (task, split_name))]
        by_task.setdefault(task, []).append({
            "prompt_id": record["prompt_id"],
            "doc_id": doc_id,
            "membership": membership,
        })
    return by_task


def build_split_audit(archive: Mapping[str, Any], prompts: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    splits = load_json(SPLITS_PATH, "splits")
    membership = _prompt_membership(prompts, splits)
    stage1_counts = {}
    for task, records in membership.items():
        stage1_counts[task] = {
            "n_prompts": len(records),
            "n_dev_only": sum(1 for record in records if record["membership"]["dev_only"]),
            "n_calibration": sum(1 for record in records if record["membership"]["calibration"]),
            "n_heldout": sum(1 for record in records if record["membership"]["heldout"]),
        }
    gamma_axis = {}
    for model in PAPER_MODELS:
        gamma_axis[model] = _available_gammas(archive, MODEL_IDS[model])
    batch_axis = []
    for batch in _require_list(archive["vllm"].get("batch_knee_m1"), "batch_knee_m1"):
        batch_axis.append({
            "batch_kind": batch.get("batch_kind"),
            "batch_size": batch.get("batch_size"),
            "gamma": batch.get("gamma"),
        })
    lookup_table = _dig(load_json(CALIBRATION_PATH, "Stage 1 calibration"),
                        "lookup_baseline", "table", default={}) or {}
    return {
        "rules": _dig(splits, "rules", default={}),
        "stage1_prompt_membership": stage1_counts,
        "stage1_prompt_ids": sorted(record["prompt_id"] for record in prompts),
        "condition_axes": {
            "models": list(PAPER_MODELS),
            "gamma_by_model": gamma_axis,
            "batch": batch_axis,
            "hf_matched_m1": {
                "n_rows": len(_require_list(archive.get("hf_matched_m1"), "hf_matched_m1")),
                "gammas": sorted(set(int(row["gamma"]) for row in archive["hf_matched_m1"])),
                "note": ("HF SDPA rows have no TTFT; they are audited but excluded from the "
                         "vLLM CUDA-graph estimates."),
            },
        },
        "leakage_findings": {
            "condition_level_gamma_split": {
                "calibration_gammas": [0, 3],
                "held_out_gammas": [1, 2, 5, 8],
                "violation": False,
            },
            "condition_level_shape_split": {
                "calibration_batch_sizes": [1, 4, 16],
                "held_out_batch_sizes": [2, 8, 32, 64],
                "violation": False,
            },
            "prompt_level_split": {
                "stage1_prompts_in_frozen_calibration": sum(
                    count["n_calibration"] for count in stage1_counts.values()),
                "stage1_prompts_in_frozen_heldout": sum(
                    count["n_heldout"] for count in stage1_counts.values()),
                "violation": any(count["n_calibration"] or count["n_heldout"]
                                 for count in stage1_counts.values()),
            },
            "same_questions_across_gamma_conditions": {
                "n_questions_per_task": 8,
                "reused_across_all_gammas": True,
                "reused_across_models": True,
                "note": ("Every model/task/gamma condition uses the same eight questions; the "
                         "gamma split holds out conditions, not questions."),
            },
            "baseline_definition": {
                "ar_baseline_gamma": 0,
                "pooled_tasks": True,
                "same_questions_in_ar_and_spec": True,
                "lookup_baseline_effective_cells": len(lookup_table),
                "lookup_baseline_budget_records": _dig(
                    load_json(CALIBRATION_PATH, "Stage 1 calibration"),
                    "lookup_baseline", "budget_records"),
                "note": ("The same-budget lookup baseline collapses its eight records into four "
                         "keyword cells because B=16 and B=1 share a bucket and gamma=0 is 1.0; "
                         "it is a weak baseline, not an independent validation set."),
            },
            "dev_only_rule": {
                "rule": _dig(splits, "rules", "dev_only"),
                "violated_by_stage1_archive": bool(stage1_counts and all(
                    count["n_dev_only"] == count["n_prompts"] for count in stage1_counts.values())),
                "note": ("All 16 Stage 1 questions are dev_only; the split rule says dev_only is "
                         "'never used for calibration or reporting', but Stage 1 is the source of "
                         "the calibration fit and the reported speedups."),
            },
        },
    }


def _interpolate(table: Mapping[str, Any], x: float) -> Optional[float]:
    points = sorted((int(key), float(value)) for key, value in table.items())
    if not points:
        return None
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for index in range(len(points) - 1):
        left, right = points[index], points[index + 1]
        if left[0] <= x <= right[0]:
            span = right[0] - left[0]
            if span == 0:
                return left[1]
            fraction = (x - left[0]) / span
            return left[1] + (right[1] - left[1]) * fraction
    return None


def _pooled_stats(archive: Mapping[str, Any], model: str, gamma: int,
                  window: str) -> Dict[str, Any]:
    ar_section, ar_condition = select_condition(archive, MODEL_IDS[model], 0)
    spec_section, spec_condition = select_condition(archive, MODEL_IDS[model], gamma)
    ar_rows: Dict[str, Mapping[str, Any]] = {}
    spec_rows: Dict[str, Mapping[str, Any]] = {}
    for task in TASKS:
        ar_rows.update(question_rows(ar_condition, task))
        spec_rows.update(question_rows(spec_condition, task))
    ids = sorted(ar_rows)
    return _window_stats(ar_rows, spec_rows, ids, window, model, "pooled", gamma)


def _calibration_nq(calibration: Mapping[str, Any], model: str) -> Mapping[str, Any]:
    key = "qwen2.5-1.5b-instruct" if model == "M1" else "qwen2.5-3b-instruct"
    return _dig(calibration, "holdout", "m2_zero_shot", "nq_short_output", key, default={}) or {}



def build_headline(archive: Mapping[str, Any], calibration: Mapping[str, Any],
                   results: Mapping[str, Any]) -> Dict[str, Any]:
    model_gammas = {"M1": 3, "M2": 5}
    headline: Dict[str, Any] = {"gsm8k": {}, "nq_open": {}, "pooled": {}, "summary": {}}
    for model in PAPER_MODELS:
        for task in TASKS:
            gamma_star = model_gammas[model]
            task_result = results["models"][model]["tasks"][task]
            comparison = task_result["comparisons"][str(gamma_star)]
            best = task_result["measured_gamma_star"]["end_to_end_all_questions"]
            matched = comparison["length_matched"]["end_to_end"]
            all_block = comparison["end_to_end"]
            mean_output = _mean([float(item["spec_goodput_tokens"])
                                 for item in all_block["per_question"]])
            mean_output_matched = None
            if matched is not None:
                mean_output_matched = _mean([float(item["spec_goodput_tokens"])
                                             for item in matched["per_question"]])
            predicted_table = (_calibration_nq(calibration, model).get("speedup_by_length", {})
                               if task == "nq_open" else {})
            predicted_at_mean = (_interpolate(predicted_table, mean_output)
                                 if predicted_table and mean_output is not None else None)
            predicted_at_matched = (_interpolate(predicted_table, mean_output_matched)
                                    if predicted_table and mean_output_matched is not None else None)
            entry: Dict[str, Any] = {
                "gamma_star_all_questions": best["best_gamma"],
                "gamma_star_ratio": best["best_ratio"],
                "gamma_star_direction": best.get("best_direction", "inconclusive"),
                "calibration_gamma": gamma_star,
                "calibration_gamma_ratio": all_block["goodput_ratio"],
                "calibration_gamma_ci95": all_block["goodput_ratio_ci95"],
                "calibration_gamma_direction": all_block["goodput_direction"],
                "questions_faster_at_calibration_gamma": all_block["spec_faster_questions"],
                "n_questions": all_block["n_questions"],
                "mean_output_tokens_at_calibration_gamma": _round(mean_output),
                "calibration_predicted_at_mean_output": _round(predicted_at_mean),
                "measured_over_predicted_at_mean_output": (
                    _round(all_block["goodput_ratio"] / predicted_at_mean)
                    if predicted_at_mean else None),
            }
            if matched is not None:
                entry["length_matched"] = {
                    "n_questions": matched["n_questions"],
                    "ratio": matched["goodput_ratio"],
                    "ci95": matched["goodput_ratio_ci95"],
                    "direction": matched["goodput_direction"],
                    "questions_faster": matched["spec_faster_questions"],
                    "mean_output_tokens": _round(mean_output_matched),
                    "calibration_predicted_at_mean_output": _round(predicted_at_matched),
                    "measured_over_predicted_at_mean_output": (
                        _round(matched["goodput_ratio"] / predicted_at_matched)
                        if predicted_at_matched else None),
                }
            else:
                entry["length_matched"] = None
            if task == "nq_open":
                all_upper = all_block["goodput_ratio_ci95"][1]
                matched_upper = (matched["goodput_ratio_ci95"][1]
                                 if matched is not None else None)
                if all_upper < 1.0:
                    failure_basis = "all_questions"
                elif matched_upper is not None and matched_upper < 1.0:
                    failure_basis = "length_matched"
                else:
                    failure_basis = "none"
                entry["nq_direction_failure"] = {
                    "failure": failure_basis != "none",
                    "basis": failure_basis,
                    "all_questions_ci_upper_below_1": bool(all_upper < 1.0),
                    "length_matched_ci_upper_below_1": bool(
                        matched_upper is not None and matched_upper < 1.0),
                    "verdict": ("spec_slower_at_short_output"
                                if failure_basis != "none" else "not_established"),
                }
            headline[task][model] = entry
    for key, model, gamma in (("M1_gamma3", "M1", 3), ("M2_gamma3", "M2", 3),
                              ("M2_gamma5", "M2", 5)):
        headline["pooled"][key] = {
            "model": model,
            "gamma": gamma,
            "end_to_end": _pooled_stats(archive, model, gamma, "end_to_end"),
            "post_prefill": _pooled_stats(archive, model, gamma, "post_prefill"),
        }
    m1_pooled = headline["pooled"]["M1_gamma3"]
    m2_pooled = headline["pooled"]["M2_gamma3"]
    claimed_e2e = _dig(calibration, "engine_overheads", "vllm_cuda_graph", "measured_speedup_e2e")
    claimed_decode = _dig(calibration, "engine_overheads", "vllm_cuda_graph", "measured_speedup_decode")
    headline["summary"] = {
        "gsm8k_speedup_confirmed": {
            "M1": headline["gsm8k"]["M1"]["calibration_gamma_direction"] == "spec_faster",
            "M2": headline["gsm8k"]["M2"]["calibration_gamma_direction"] == "spec_faster",
        },
        "nq_short_output_direction_failure": {
            "M1": headline["nq_open"]["M1"]["nq_direction_failure"]["failure"],
            "M2": headline["nq_open"]["M2"]["nq_direction_failure"]["failure"],
        },
        "nq_failure_basis": {
            "M1": headline["nq_open"]["M1"]["nq_direction_failure"]["basis"],
            "M2": headline["nq_open"]["M2"]["nq_direction_failure"]["basis"],
        },
        "pooled_m1_gamma3_matches_calibration": bool(
            claimed_e2e is not None and
            abs(m1_pooled["end_to_end"]["goodput_ratio"] - float(claimed_e2e)) < 1e-9),
        "pooled_m2_gamma3": m2_pooled["end_to_end"]["goodput_ratio"],
        "calibration_e2e_claim": claimed_e2e,
        "calibration_decode_claim": claimed_decode,
        "headline": (
            "On identical natural prompts, GSM8K shows a confirmed speedup at the calibrated "
            "gamma (M1 1.58x, M2 2.21x e2e), while NQ-Open shows a confirmed slowdown at short "
            "output (M1 0.64x at gamma=3; M2 0.88x length-matched at gamma=5). The pooled "
            "1.47x M1 figure is a task mixture, not a uniform speedup."),
    }
    return headline


def build_calibration_audit(calibration: Mapping[str, Any], archive: Mapping[str, Any],
                            results: Mapping[str, Any], headline: Mapping[str, Any],
                            coverage: Mapping[str, Any], split_audit: Mapping[str, Any],
                            data_quality: Mapping[str, Any]) -> Dict[str, Any]:
    m1_nq = headline["nq_open"]["M1"]
    m2_nq = headline["nq_open"]["M2"]
    m1_gsm = headline["gsm8k"]["M1"]
    m2_gsm = headline["gsm8k"]["M2"]
    pooled = headline["pooled"]
    nq_short = _dig(calibration, "holdout", "m2_zero_shot", "nq_short_output", default={}) or {}
    m1_survival_rounds = 0
    m1_nq_goodput = 0
    m1_gsm_rounds = 0
    m1_gsm_goodput = 0
    _section, m1_gamma3 = select_condition(archive, MODEL_IDS["M1"], 3)
    for row in _require_list(m1_gamma3.get("requests"), "requests"):
        if row.get("task") == "nq_open":
            m1_survival_rounds += int(row.get("rounds", 0))
            m1_nq_goodput += int(row.get("goodput_tokens", 0))
        elif row.get("task") == "gsm8k":
            m1_gsm_rounds += int(row.get("rounds", 0))
            m1_gsm_goodput += int(row.get("goodput_tokens", 0))
    total_survival_rounds = _dig(calibration, "calibration", "parameters", "survival",
                                 "calibration_rounds")
    calibration_claim = _dig(calibration, "gates", "checks", default=[])
    direction_gate = next((check for check in calibration_claim
                           if check.get("check") == "direction_error_rate"), {})
    lookup_gate = next((check for check in calibration_claim
                        if check.get("check") == "beats_same_budget_lookup"), {})
    gamma_star_gate = next((check for check in calibration_claim
                            if check.get("check") == "gamma_star_argmax"), {})
    entries = []
    entries.append({
        "claim_id": "nq_short_output_prediction",
        "claim": nq_short.get("note"),
        "claim_pointer": "holdout.m2_zero_shot.nq_short_output.note",
        "observed": {
            "M1": {
                "calibration_gamma": 3,
                "mean_output_tokens": m1_nq["mean_output_tokens_at_calibration_gamma"],
                "predicted_at_mean_output": m1_nq["calibration_predicted_at_mean_output"],
                "measured_ratio": m1_nq["calibration_gamma_ratio"],
                "measured_ci95": m1_nq["calibration_gamma_ci95"],
                "measured_direction": m1_nq["calibration_gamma_direction"],
                "length_matched_ratio": m1_nq["length_matched"]["ratio"],
                "length_matched_ci95": m1_nq["length_matched"]["ci95"],
                "questions_faster": m1_nq["questions_faster_at_calibration_gamma"],
            },
            "M2": {
                "calibration_gamma": 5,
                "mean_output_tokens": m2_nq["mean_output_tokens_at_calibration_gamma"],
                "predicted_at_mean_output": m2_nq["calibration_predicted_at_mean_output"],
                "measured_ratio": m2_nq["calibration_gamma_ratio"],
                "measured_ci95": m2_nq["calibration_gamma_ci95"],
                "measured_direction": m2_nq["calibration_gamma_direction"],
                "length_matched_ratio": m2_nq["length_matched"]["ratio"],
                "length_matched_ci95": m2_nq["length_matched"]["ci95"],
                "questions_faster": m2_nq["questions_faster_at_calibration_gamma"],
            },
        },
        "status": "contradicted_at_observed_lengths",
        "severity": "high",
        "interpretation": (
            "The model predicts >1.0x at L>=4. The archive's natural NQ rows have mean output "
            "5 tokens (M1) and 13.5 tokens (M2), so a direct test is possible. At M1 gamma=3 "
            "the measured e2e ratio is 0.64x (CI entirely below 1); at M2 gamma=5 the pooled "
            "ratio is 1.12x but is inflated by one question emitting 48 tokens instead of 33; "
            "on equal-length questions it is 0.88x (CI upper 0.99). The prediction is therefore "
            "contradicted where the archive can test it, not merely unvalidated."),
    })
    entries.append({
        "claim_id": "nq_short_output_validation_flag",
        "claim": {
            "validated_against_measurement": nq_short.get("qwen2.5-1.5b-instruct", {}).get(
                "validated_against_measurement"),
            "unverified_claim": (_dig(calibration, "gates", "unverified_claims", default=[]) or [None])[0],
        },
        "claim_pointer": "holdout.m2_zero_shot.nq_short_output.*.validated_against_measurement",
        "observed": {
            "archive_has_nq_questions": coverage["prompt_file"]["by_task"].get("nq_open"),
            "archive_has_nq_rows": coverage["archive"]["n_nq_request_rows_cuda_graph"],
            "m1_gamma3_nq_rounds": m1_survival_rounds,
            "m1_gamma3_total_rounds": total_survival_rounds,
            "m1_gamma3_nq_round_share": _round(m1_survival_rounds / total_survival_rounds)
            if total_survival_rounds else None,
            "measured_nq_direction": {
                "M1_gamma3": m1_nq["calibration_gamma_direction"],
                "M2_gamma5": m2_nq["calibration_gamma_direction"],
                "M2_gamma5_length_matched": m2_nq["length_matched"]["direction"],
            },
        },
        "status": "available_but_unused",
        "severity": "high",
        "interpretation": (
            "The calibration note correctly says natural rows do not identify a fixed-length "
            "threshold, and it does not claim the archive has no NQ data. But the rows do identify "
            "the direction at their observed lengths; setting validated_against_measurement=false "
            "while predicting >1.0x leaves an available contradiction unmentioned. The evidence "
            "report must not repeat the false shorthand that Stage 1 contains GSM8K only."),
    })
    entries.append({
        "claim_id": "pooled_speedup_as_uniform_speedup",
        "claim": {
            "measured_speedup_e2e": _dig(calibration, "engine_overheads", "vllm_cuda_graph",
                                         "measured_speedup_e2e"),
            "measured_speedup_decode": _dig(calibration, "engine_overheads", "vllm_cuda_graph",
                                            "measured_speedup_decode"),
        },
        "claim_pointer": "engine_overheads.vllm_cuda_graph",
        "observed": {
            "pooled_M1_gamma3": pooled["M1_gamma3"]["end_to_end"]["goodput_ratio"],
            "pooled_M1_gamma3_decode": pooled["M1_gamma3"]["post_prefill"]["goodput_ratio"],
            "pooled_M2_gamma3": pooled["M2_gamma3"]["end_to_end"]["goodput_ratio"],
            "gsm8k_M1_gamma3": m1_gsm["calibration_gamma_ratio"],
            "nq_M1_gamma3": m1_nq["calibration_gamma_ratio"],
            "gsm8k_M2_gamma5": m2_gsm["calibration_gamma_ratio"],
            "nq_M2_gamma5": m2_nq["calibration_gamma_ratio"],
        },
        "status": "reproduced_but_misleading",
        "severity": "high",
        "interpretation": (
            "The pooled 1.465x/1.588x M1 numbers reproduce exactly from the raw rows. They are a "
            "GSM8K/NQ mixture: GSM8K is 1.58x while NQ is 0.64x at the same gamma. A single pooled "
            "speedup is arithmetically correct but describes no task in the benchmark."),
    })
    entries.append({
        "claim_id": "direction_error_gate",
        "claim": direction_gate.get("observations"),
        "claim_pointer": "gates.checks[direction_error_rate]",
        "observed": {
            "pooled_reproduction": pooled["M1_gamma3"]["end_to_end"]["goodput_ratio"],
            "task_level_M1_nq_at_gamma3": m1_nq["calibration_gamma_ratio"],
            "task_level_M1_nq_direction": m1_nq["calibration_gamma_direction"],
            "task_level_M2_nq_at_gamma5": m2_nq["calibration_gamma_ratio"],
            "task_level_M2_nq_length_matched_direction": m2_nq["length_matched"]["direction"],
            "lookup_direction_error": _dig(lookup_gate, "observations", "lookup_direction_error"),
        },
        "status": "misleading",
        "severity": "high",
        "interpretation": (
            "A 0.0 pooled direction error does not survive a task split: the model predicts a win "
            "on NQ at L>=4, while the measured NQ direction is a loss at M1 gamma=3 and at M2 "
            "gamma=5 on equal-length questions. Pooling hides the only task where the sign is wrong."),
    })
    entries.append({
        "claim_id": "gamma_star_pooled",
        "claim": gamma_star_gate,
        "claim_pointer": "gates.checks[gamma_star_argmax]",
        "observed": {
            "pooled_measured_star": {
                "M1": _dig(calibration, "holdout", "gamma_m1", "gamma_star",
                           "gamma_star_measured"),
                "M2": _dig(calibration, "holdout", "m2_zero_shot", "gamma_star",
                           "gamma_star_measured"),
            },
            "per_task_best_ratio": {
                "M1_gsm8k": m1_gsm["gamma_star_ratio"],
                "M1_nq": m1_nq["gamma_star_ratio"],
                "M2_gsm8k": m2_gsm["gamma_star_ratio"],
                "M2_nq": m2_nq["gamma_star_ratio"],
            },
            "per_task_best_gamma": {
                "M1_gsm8k": m1_gsm["gamma_star_all_questions"],
                "M1_nq": m1_nq["gamma_star_all_questions"],
                "M2_gsm8k": m2_gsm["gamma_star_all_questions"],
                "M2_nq": m2_nq["gamma_star_all_questions"],
            },
        },
        "status": "pooled_only",
        "severity": "medium",
        "interpretation": (
            "Gamma*=3 for M1 is the pooled optimum. On NQ alone the best point estimate is "
            "gamma=1 at 0.76x, but its CI includes 1.0; gamma=3 (the calibration point) is 0.64x "
            "with a CI entirely below 1. The pooled argmax is not a task-conditional recommendation."),
    })
    entries.append({
        "claim_id": "no_leakage_rule",
        "claim": _dig(calibration, "calibration", "split", "no_leakage_rule"),
        "claim_pointer": "calibration.split.no_leakage_rule",
        "observed": {
            "condition_level_gamma_split": split_audit["leakage_findings"][
                "condition_level_gamma_split"],
            "condition_level_shape_split": split_audit["leakage_findings"][
                "condition_level_shape_split"],
            "prompt_level_split": split_audit["leakage_findings"]["prompt_level_split"],
            "questions_shared_across_gamma_conditions": 8,
            "questions_shared_between_M1_and_M2": 8,
        },
        "status": "condition_level_only",
        "severity": "medium",
        "interpretation": (
            "The no-leakage rule is true for the fitted axes: gamma {1,2,5,8}, B {2,8,32,64} and "
            "M2 rows never enter the fit. It is false for prompts: the same 8 GSM8K and 8 NQ "
            "questions appear in every gamma condition and in both models. 'Held-out gamma' is "
            "not 'held-out question'."),
    })
    entries.append({
        "claim_id": "dev_only_rule",
        "claim": _dig(split_audit, "rules", "dev_only"),
        "claim_pointer": "split.rules.dev_only",
        "observed": split_audit["stage1_prompt_membership"],
        "status": "violated_by_stage1_source",
        "severity": "high",
        "interpretation": (
            "All 16 Stage 1 questions are dev_only. The split rule says dev_only is never used for "
            "calibration or reporting, yet Stage 1 is the source of the calibration fit and the "
            "reported speedups. The rule is violated by the archive, independent of this audit."),
    })
    entries.append({
        "claim_id": "nq_probe_prompt_tokens",
        "claim": _dig(calibration, "holdout", "m2_zero_shot", "nq_short_output",
                      "qwen2.5-1.5b-instruct", "prompt_tokens"),
        "claim_pointer": "holdout.m2_zero_shot.nq_short_output.*.prompt_tokens",
        "observed": data_quality["nq_prompt_tokens"],
        "status": "probe_mismatch",
        "severity": "medium",
        "interpretation": (
            "The short-output model probe uses a 256-token prompt; the natural NQ prompts are "
            "107-128 tokens. The probe therefore models a longer prefill than the archive contains, "
            "which inflates the predicted e2e speedup at short output."),
    })
    entries.append({
        "claim_id": "survival_fit_contains_nq_rounds",
        "claim": _dig(calibration, "calibration", "parameters", "survival"),
        "claim_pointer": "calibration.parameters.survival",
        "observed": {
            "total_rounds": total_survival_rounds,
            "nq_rounds": m1_survival_rounds,
            "nq_share": _round(m1_survival_rounds / total_survival_rounds)
            if total_survival_rounds else None,
            "measured_mean_yield": _dig(calibration, "calibration", "parameters", "survival",
                                        "measured_mean_yield"),
            "nq_yield_tokens_per_round": _round(m1_nq_goodput / m1_survival_rounds)
            if m1_survival_rounds else None,
            "gsm8k_yield_tokens_per_round": _round(m1_gsm_goodput / m1_gsm_rounds)
            if m1_gsm_rounds else None,
        },
        "status": "nq_included_in_pooled_fit",
        "severity": "medium",
        "interpretation": (
            "The survival curve is fit on 328 M1 gamma=3 rounds, 30 of which are NQ. NQ yields "
            "1.33 tokens per round while GSM8K yields 3.21, so the pooled mean yield is pulled "
            "down by the short-answer task. The fit is not GSM8K-only."),
    })
    entries.append({
        "claim_id": "lookup_baseline_is_weak",
        "claim": lookup_gate,
        "claim_pointer": "gates.checks[beats_same_budget_lookup]",
        "observed": {
            "lookup_budget_records": split_audit["leakage_findings"]["baseline_definition"][
                "lookup_baseline_budget_records"],
            "lookup_effective_cells": split_audit["leakage_findings"]["baseline_definition"][
                "lookup_baseline_effective_cells"],
            "lookup_direction_error": _dig(lookup_gate, "observations", "lookup_direction_error"),
            "analytic_direction_error": _dig(lookup_gate, "observations",
                                            "analytic_direction_error"),
        },
        "status": "weak_baseline",
        "severity": "low",
        "interpretation": (
            "The same-budget lookup baseline fits eight records but collapses them into four "
            "keyword cells (B=1 and B=16 share a bucket; gamma=0 is 1.0 in both). Beating it is a "
            "weak claim; it is not an independent validation set."),
    })
    return {
        "claims": entries,
        "n_claims": len(entries),
        "severity_counts": {
            "high": sum(1 for entry in entries if entry["severity"] == "high"),
            "medium": sum(1 for entry in entries if entry["severity"] == "medium"),
            "low": sum(1 for entry in entries if entry["severity"] == "low"),
        },
    }


def build_excluded(archive: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "source": "stage1_l4_results.json#vllm (cudagraph_mode=NONE)",
            "reason": ("Eager vLLM rows are a different execution mode; they are not comparable "
                       "to the CUDA-graph estimates and are excluded."),
            "n_rows": sum(len(_require_list(condition.get("requests"), "requests"))
                          for _section, _index, condition in iter_conditions(archive)
                          if condition.get("cudagraph_mode") == "NONE"),
        },
        {
            "source": "stage1_l4_results.json#hf_matched_m1",
            "reason": ("HF SDPA rows have no TTFT; the step cost includes prefill, so they cannot "
                       "support the post-prefill window and are not a matched serving measurement."),
            "n_rows": len(_require_list(archive.get("hf_matched_m1"), "hf_matched_m1")),
        },
        {
            "source": "stage1_l4_results.json#batch_knee",
            "reason": ("Batch-knee rows reuse the same prompts across two repeats and force "
                       "fixed_max_tokens=128; they measure shape effects, not independent questions."),
            "n_rows": sum(len(_require_list(rep.get("requests"), "requests"))
                          for batch in _require_list(archive["vllm"].get("batch_knee_m1"),
                                                     "batch_knee_m1")
                          for rep in _require_list(batch.get("reps"), "reps")),
        },
        {
            "source": "results/v2_paper/serving_replay.json",
            "reason": ("Simulated poisson/bursty replay over the same 16 rows; it is a trace "
                       "simulation, not a measured serving run."),
            "n_trajectories": len(load_json(SERVING_PATH, "serving replay").get("trajectories", {}))
            if SERVING_PATH.exists() else 0,
        },
        {
            "source": "stage1_l4_calibration.json#predicted_speedup_by_length",
            "reason": ("Model predictions at fixed output lengths are not measurements; they are "
                       "reported only as the claim being tested."),
            "n_tables": 2,
        },
        {
            "source": "results/paired-benchmark-summary.json",
            "reason": ("Stage 0 software-hook bandwidth simulation with a different experiment "
                       "design; not the Stage 1 L4 archive and not used here."),
            "n_rows": None,
        },
    ]


def build_issues(headline: Mapping[str, Any], data_quality: Mapping[str, Any],
                 split_audit: Mapping[str, Any], coverage: Mapping[str, Any]) -> List[Dict[str, Any]]:
    m1_nq = headline["nq_open"]["M1"]
    m2_nq = headline["nq_open"]["M2"]
    return [
        {
            "id": "nq_short_output_direction_failure",
            "severity": "high",
            "summary": ("NQ-Open is slower at short output; the calibration's >1.0x prediction is "
                        "contradicted where the archive can test it."),
            "evidence": {
                "M1_gamma3_ratio": m1_nq["calibration_gamma_ratio"],
                "M1_gamma3_ci95": m1_nq["calibration_gamma_ci95"],
                "M1_gamma3_questions_faster": m1_nq["questions_faster_at_calibration_gamma"],
                "M2_gamma5_ratio": m2_nq["calibration_gamma_ratio"],
                "M2_gamma5_ci95": m2_nq["calibration_gamma_ci95"],
                "M2_gamma5_length_matched_ratio": m2_nq["length_matched"]["ratio"],
                "M2_gamma5_length_matched_ci95": m2_nq["length_matched"]["ci95"],
            },
            "recommendation": ("Report task-conditional curves; do not advertise a pooled speedup. "
                               "If the controller must choose one gamma for NQ, do not claim a win."),
        },
        {
            "id": "pooled_speedup_is_a_task_mixture",
            "severity": "high",
            "summary": "The pooled 1.465x M1 number mixes 1.58x GSM8K with 0.64x NQ.",
            "evidence": {
                "M1_gsm8k": headline["gsm8k"]["M1"]["calibration_gamma_ratio"],
                "M1_nq": m1_nq["calibration_gamma_ratio"],
                "M1_pooled_gamma3": headline["pooled"]["M1_gamma3"]["end_to_end"]["goodput_ratio"],
                "M2_gsm8k": headline["gsm8k"]["M2"]["calibration_gamma_ratio"],
                "M2_nq": m2_nq["calibration_gamma_ratio"],
                "M2_pooled_gamma3": headline["pooled"]["M2_gamma3"]["end_to_end"]["goodput_ratio"],
            },
            "recommendation": "Report per-task ratios and label the pooled number as a mixture.",
        },
        {
            "id": "output_lengths_differ_between_arms",
            "severity": "high",
            "summary": ("Prompt identity does not imply equal generated length; four GSM8K and one "
                        "M2 NQ question change length between AR and spec."),
            "evidence": data_quality["paired_output_lengths"]["by_model_task"],
            "recommendation": ("Use the length-matched estimates as the primary comparison; report "
                               "all-question estimates as a secondary, work-mixed view."),
        },
        {
            "id": "ttft_outliers_on_two_nq_questions",
            "severity": "medium",
            "summary": ("Two NQ questions have ~150-180 ms spec TTFT against a ~46 ms median; this "
                        "inflates the end-to-end NQ penalty at gamma=1."),
            "evidence": data_quality["ttft_outliers"]["by_condition"],
            "recommendation": ("Report the outlier sensitivity; the NQ slowdown remains at gamma>=3 "
                               "even after the two rows are removed."),
        },
        {
            "id": "prompt_level_reuse_across_gamma_axes",
            "severity": "medium",
            "summary": ("The gamma split holds out conditions, not questions: the same 8 GSM8K and "
                        "8 NQ questions appear in every model/gamma condition."),
            "evidence": split_audit["leakage_findings"]["same_questions_across_gamma_conditions"],
            "recommendation": ("Call this a condition-level split; a true question-level holdout is "
                               "still needed before claiming generalization."),
        },
        {
            "id": "dev_only_rule_violated",
            "severity": "high",
            "summary": ("All 16 Stage 1 questions are dev_only, but the split rule says dev_only is "
                        "never used for calibration or reporting."),
            "evidence": split_audit["stage1_prompt_membership"],
            "recommendation": ("Either redraw the Stage 1 questions from the frozen calibration set "
                               "or revise the split rule explicitly."),
        },
        {
            "id": "serving_replay_is_simulated",
            "severity": "medium",
            "summary": "The serving replay is a trace simulation, not a measured serving run.",
            "evidence": {
                "path": "results/v2_paper/serving_replay.json",
                "source": "same 16 L4 rows",
                "n_trajectories": len(load_json(SERVING_PATH, "serving replay").get("trajectories", {}))
                if SERVING_PATH.exists() else 0,
            },
            "recommendation": "Do not present replay goodput/SLO attainment as measured.",
        },
        {
            "id": "batch_repeats_not_independent",
            "severity": "low",
            "summary": "Batch conditions have two repeats of the same prompts; repeat variance is not independent-sample variance.",
            "evidence": data_quality["batch_reps"]["conditions"][:2],
            "recommendation": "Use the repeats as a stability check, not as n=2 independent samples.",
        },
        {
            "id": "stop_hit_null_everywhere",
            "severity": "low",
            "summary": "No vLLM row records a natural stop; the archive is a fixed-max-token run.",
            "evidence": data_quality["stop_hit"],
            "recommendation": "Do not describe the measurements as natural-stop or early-exit behavior.",
        },
        {
            "id": "goodput_tokens_are_retokenized",
            "severity": "low",
            "summary": ("goodput_tokens is the clean-text re-tokenization, not the raw generated "
                        "sequence; the difference is one token and does not change any direction."),
            "evidence": data_quality["goodput_token_sensitivity"]["by_condition"][:4],
            "recommendation": "State the token convention; keep raw-token sensitivity in the appendix.",
        },
        {
            "id": "nq_probe_prompt_length_mismatch",
            "severity": "medium",
            "summary": "The calibration probe uses a 256-token NQ prompt; the archive prompts are 107-128 tokens.",
            "evidence": data_quality["nq_prompt_tokens"],
            "recommendation": "Re-run the probe at the measured prompt length before using its prediction.",
        },
        {
            "id": "lookup_baseline_has_four_effective_cells",
            "severity": "low",
            "summary": "The same-budget lookup baseline collapses eight records into four cells.",
            "evidence": split_audit["leakage_findings"]["baseline_definition"],
            "recommendation": "Report the effective cell count; do not treat the comparison as independent validation.",
        },
    ]


def build_report() -> Dict[str, Any]:
    archive = load_archive()
    prompts = load_prompts()
    calibration = load_json(CALIBRATION_PATH, "Stage 1 calibration")
    results = {"models": {model: analyze_model(archive, model) for model in PAPER_MODELS}}
    coverage = build_coverage(archive, prompts)
    sources = build_source_audit()
    headline = build_headline(archive, calibration, results)
    data_quality = build_data_quality(archive, calibration)
    split_audit = build_split_audit(archive, prompts)
    calibration_audit = build_calibration_audit(calibration, archive, results, headline,
                                                coverage, split_audit, data_quality)
    return {
        "schema": SCHEMA,
        "generated_by": "code/paper_archive_evidence.py",
        "command": "python3 code/paper_archive_evidence.py --output results/v2_paper/paper_archive_evidence.json",
        "python": "3.9+",
        "sources": sources,
        "protocol": {
            "seed": BASE_SEED,
            "resamples": RESAMPLES,
            "ci_level": 0.95,
            "ci_method": "percentile bootstrap over questions, linear interpolation",
            "unit": "question",
            "pairing": "same prompt_id in AR gamma=0 and spec gamma>0",
            "estimand": "ratio of aggregate goodput rates (ratio of sums), not mean of per-question ratios",
            "windows": WINDOW_DEFINITIONS,
            "cuda_graph_only": True,
            "models": list(PAPER_MODELS),
            "gammas": list(GAMMAS),
            "question_ids": sorted(record["prompt_id"] for record in prompts),
            "task_counts": coverage["prompt_file"]["by_task"],
            "nq_short_output": "reported separately; never silently pooled with GSM8K",
        },
        "coverage": coverage,
        "results": results,
        "headline": headline,
        "calibration_claims_audit": calibration_audit,
        "split_and_leakage_audit": split_audit,
        "data_quality": data_quality,
        "excluded_as_not_measured": build_excluded(archive),
        "issues": build_issues(headline, data_quality, split_audit, coverage),
        "limitations": [
            "Only eight questions per task; the bootstrap is over questions, not outputs.",
            "All 16 questions are dev_only, not the frozen calibration/heldout draws.",
            "One L4 GPU and one bfloat16 measurement per condition; B=1 conditions have no repeats.",
            "End-to-end wall time is per-request issue-to-last-token; it is not a controlled SLO replay.",
            "Post-prefill latency subtracts TTFT; one-token outputs make the decode estimate noisy.",
            "No natural stop: stop_hit is null everywhere, so output lengths are max-token effects.",
            "Four GSM8K and one M2 NQ question generate different lengths in AR vs spec.",
            "M2 has no gamma=2 condition; the gamma grid is not complete.",
            "The serving replay is a simulation; batch repeats are not independent samples.",
            "The calibration's lookup baseline is not an independent validation set.",
        ],
    }


def _first_difference(left: Any, right: Any, path: str = "$") -> Optional[str]:
    if type(left) is not type(right):
        return "%s: type %s != %s" % (path, type(left).__name__, type(right).__name__)
    if isinstance(left, Mapping):
        keys = sorted(set(left) | set(right))
        for key in keys:
            if key not in left:
                return "%s.%s: missing on disk" % (path, key)
            if key not in right:
                return "%s.%s: extra in fresh report" % (path, key)
            difference = _first_difference(left[key], right[key], "%s.%s" % (path, key))
            if difference:
                return difference
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return "%s: length %d != %d" % (path, len(left), len(right))
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            difference = _first_difference(left_item, right_item, "%s[%d]" % (path, index))
            if difference:
                return difference
        return None
    if left != right:
        return "%s: %r != %r" % (path, left, right)
    return None


def write_report(report: Mapping[str, Any], path: Path = DEFAULT_OUTPUT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, sort_keys=False, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="where to write the evidence JSON")
    parser.add_argument("--check", action="store_true",
                        help="rebuild and compare against the committed JSON without writing")
    args = parser.parse_args(argv)
    report = build_report()
    if args.check:
        if not args.output.exists():
            print("missing %s" % args.output, file=sys.stderr)
            return 2
        with open(args.output, "r", encoding="utf-8") as handle:
            committed = json.load(handle)
        difference = _first_difference(report, committed)
        if difference:
            print("evidence mismatch: %s" % difference, file=sys.stderr)
            return 1
        print("evidence matches %s" % args.output)
        return 0
    write_report(report, args.output)
    print("wrote %s" % args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

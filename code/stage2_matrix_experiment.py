"""Stage 2 L4 main matrix driver for the speculative-decoding study.

The driver is deliberately split into three layers so that a Colab L4 session
stays inside 30-40 minutes and everything except the engine call can be tested
on a CPU-only machine (0 CCU):

* **Plan layer (pure Python).** Model presets (M1/M2/M3/M4-ngram/M4-EAGLE),
  benchmark suites (Spec-Bench, NQ-Open, fixed length, long context, temperature
  check), prompt construction, time/CCU estimation and ``--dry-run`` output.
* **Preflight layer.** Every engine configuration passes through
  :func:`bench_vllm_matrix.preflight_check` before any weight is loaded, so the
  Qwen ``151936`` vs ``152064`` vocabulary trap and T4/L4 OOM are caught first.
* **Engine layer (subprocess isolated).** One OS process per ``vLLM`` engine,
  exactly like the validated :mod:`stage1_l4_experiment`; the worker calls
  ``engine_core.shutdown()`` and is reaped by the parent, so VRAM and
  ``EngineCore`` never leak between engines.

Measurement discipline: one atomically appended JSONL line per finished request
(``fsync`` included), per-round committed-token lengths, run-aware resume, and
straggler / zero-acceptance alerts that are never averaged away.

Usage
-----
Dry run (no GPU, no network)::

    python code/stage2_matrix_experiment.py --dry-run --json \
        --models M1 M4_ngram --suites spec_bench nq_open long_ctx

Preflight only (no weights)::

    python code/stage2_matrix_experiment.py --preflight-only \
        --models M1 M2 M3 M4_ngram M4_eagle --suites spec_bench --gpu l4

Real run on the L4 runtime::

    python code/stage2_matrix_experiment.py --models M1 M2 --suites spec_bench nq_open \
        --gammas 0 3 --gpu l4 --dtype bfloat16 \
        --output /content/stage2/requests.jsonl --report /content/stage2/report.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import bench_vllm_matrix as bm  # noqa: E402 - pure Python, safe without a GPU

__all__ = [
    "DEFAULT_EAGLE_MODEL",
    "FIXED_LENGTH_BASE_PROMPTS",
    "MODEL_PRESETS",
    "SUITE_KEYS",
    "EngineSpec",
    "ModelPreset",
    "Plan",
    "SuiteRun",
    "build_plan",
    "build_run_rows",
    "canonical_task_label",
    "execute_plan",
    "estimate_run_seconds",
    "invoke_worker",
    "load_plan_datasets",
    "main",
    "materialize_prompt_rows",
    "normalize_nq_open_rows",
    "normalize_spec_bench_rows",
    "plan_from_args",
    "preflight_for_engine",
    "resolve_preset_configs",
    "run_engine_job",
    "summarize_run_file",
]

#: L4 hourly rate from the plan's conservative CCU budget (section 5).
L4_CCU_PER_HOUR = 5.0
#: T4 rate, only used when ``--gpu t4`` is requested explicitly.
T4_CCU_PER_HOUR = 2.0
CCU_PER_HOUR: Dict[str, float] = {"l4": L4_CCU_PER_HOUR, "t4": T4_CCU_PER_HOUR}

#: Six Spec-Bench subtask labels that must survive the pipeline.
SPEC_BENCH_TASKS: Tuple[str, ...] = (
    "mt_bench",
    "translation",
    "summarization",
    "qa",
    "math_reasoning",
    "rag",
)
SPEC_BENCH_PER_TASK = 80
SPEC_BENCH_TOTAL = SPEC_BENCH_PER_TASK * len(SPEC_BENCH_TASKS)  # 480

SUITE_KEYS: Tuple[str, ...] = ("spec_bench", "nq_open", "fixed_len", "long_ctx", "temp_check")
DEFAULT_FIXED_LENGTHS: Tuple[int, ...] = (8, 16, 32, 64, 128, 256)
DEFAULT_LONG_CONTEXT_LENGTHS: Tuple[int, ...] = (2048, 4096, 8192)
DEFAULT_GAMMAS: Tuple[int, ...] = (0, 3)

#: Public EAGLE draft head for Qwen2.5-7B; override with ``--eagle-model``.
DEFAULT_EAGLE_MODEL = "yuhuili/EAGLE-Qwen2.5-7B-Instruct"

#: Deterministic built-in batch reused for the ``L_crit`` sweep.  Keeping it
#: local means ``fixed_len`` needs no dataset download at all.
FIXED_LENGTH_BASE_PROMPTS: Tuple[Dict[str, str], ...] = (
    {
        "prompt": "Question: What is the capital of France?\nAnswer:",
        "task": "qa",
    },
    {
        "prompt": "Translate the following English sentence into Chinese:\nThe weather is lovely today.",
        "task": "translation",
    },
    {
        "prompt": "Summarize the paragraph in one sentence:\n"
        "Speculative decoding drafts several tokens with a small model and verifies them "
        "with the target model in a single forward pass. The acceptance rate depends on how "
        "well the draft distribution matches the target distribution.",
        "task": "summarization",
    },
    {
        "prompt": "Question: A notebook costs 3 dollars and a pen costs 2 dollars. "
        "How much do two notebooks and three pens cost?\nAnswer:",
        "task": "math_reasoning",
    },
)

#: Deterministic passage padded to 2K/4K/8K tokens for the long-context suite.
LONG_CONTEXT_BASE_TEXT = (
    "Retrieval-augmented generation pipelines prepend long supporting documents to the "
    "user question. During decoding, every generated token attends over the whole prompt "
    "plus the generated prefix, so the KV cache is read once per step. With grouped-query "
    "attention the KV cache is shared across attention heads, but its size still grows "
    "linearly with the context length, the number of layers and the KV head count. At long "
    "context, the attention term competes with the weight term that dominates short-context "
    "decode, which is exactly the regime the Stage 2 long-context suite isolates. "
)

LONG_CONTEXT_QUESTION = "\n\nQuestion: Summarize the passage above in one sentence.\nAnswer:"

#: Rough throughput constants used only for ``--dry-run`` planning (documented as
#: estimates, never reported as measurements).
DECODE_TOKENS_PER_S: Dict[str, float] = {
    "M1": 55.0,
    "M2": 30.0,
    "M3": 32.0,
    "M4_ngram": 14.0,
    "M4_eagle": 14.0,
}
PREFILL_TOKENS_PER_S: Dict[str, float] = {
    "M1": 8000.0,
    "M2": 4000.0,
    "M3": 4500.0,
    "M4_ngram": 2500.0,
    "M4_eagle": 2500.0,
}
ENGINE_STARTUP_SECONDS: Dict[str, float] = {
    "M1": 70.0,
    "M2": 100.0,
    "M3": 100.0,
    "M4_ngram": 180.0,
    "M4_eagle": 220.0,
}
SPEC_SPEEDUP_ESTIMATE = 1.5


# ---------------------------------------------------------------------------
# Model presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPreset:
    """One row of the plan's verified model matrix (research-plan section 3.2)."""

    key: str
    label: str
    target: str
    draft_model: Optional[str]
    draft_mode: str
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def uses_draft_model(self) -> bool:
        return self.draft_mode in ("draft_model", "eagle")


MODEL_PRESETS: Dict[str, ModelPreset] = {
    "M1": ModelPreset(
        "M1",
        "Qwen2.5-1.5B + Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "draft_model",
        notes="core pair, vocab 151936 matches",
    ),
    "M2": ModelPreset(
        "M2",
        "Qwen2.5-3B + Qwen2.5-0.5B",
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "draft_model",
        notes="core pair, W_D/W_T = 1:6",
    ),
    "M3": ModelPreset(
        "M3",
        "Llama-3.2-3B + Llama-3.2-1B",
        "meta-llama/Llama-3.2-3B-Instruct",
        "meta-llama/Llama-3.2-1B-Instruct",
        "draft_model",
        notes="cross-family transfer, vocab 128256 matches",
    ),
    "M4_ngram": ModelPreset(
        "M4_ngram",
        "Qwen2.5-7B + N-gram prompt lookup",
        "Qwen/Qwen2.5-7B-Instruct",
        None,
        "ngram",
        notes="zero-weight draft paradigm; L4/A100 only (never T4)",
    ),
    "M4_eagle": ModelPreset(
        "M4_eagle",
        "Qwen2.5-7B + EAGLE",
        "Qwen/Qwen2.5-7B-Instruct",
        DEFAULT_EAGLE_MODEL,
        "eagle",
        notes="EAGLE head defaults to DEFAULT_EAGLE_MODEL; override with --eagle-model",
    ),
}

MODEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "all": tuple(MODEL_PRESETS),
    "M4": ("M4_ngram", "M4_eagle"),
}


def resolve_model_keys(values: Sequence[str]) -> List[str]:
    """Expand ``M4``/``all`` aliases and reject unknown presets."""

    keys: List[str] = []
    for value in _split_values(values):
        expanded = MODEL_ALIASES.get(value, MODEL_ALIASES.get(value.upper(), (value,)))
        for key in expanded:
            canonical = key if key in MODEL_PRESETS else key.upper()
            if canonical not in MODEL_PRESETS:
                raise ValueError(f"unknown model preset {key!r}; choose from {sorted(MODEL_PRESETS)}")
            if canonical not in keys:
                keys.append(canonical)
    if not keys:
        raise ValueError("at least one model preset is required")
    return keys


def resolve_presets(
    keys: Sequence[str], eagle_model: Optional[str] = None
) -> List[ModelPreset]:
    """Return presets by key, applying an explicit ``--eagle-model`` override."""

    presets: List[ModelPreset] = []
    for key in resolve_model_keys(keys):
        preset = MODEL_PRESETS[key]
        if preset.draft_mode == "eagle" and eagle_model and eagle_model != preset.draft_model:
            preset = replace(preset, draft_model=eagle_model, notes=f"EAGLE head override {eagle_model}")
        presets.append(preset)
    return presets


def _split_values(values: Iterable[str]) -> List[str]:
    """Accept both ``--models M1 M2`` and ``--models M1,M2``."""

    out: List[str] = []
    for value in values:
        for piece in str(value).split(","):
            piece = piece.strip()
            if piece and piece not in out:
                out.append(piece)
    return out


def resolve_suite_keys(values: Sequence[str]) -> List[str]:
    keys = _split_values(values)
    for key in keys:
        if key not in SUITE_KEYS:
            raise ValueError(f"unknown suite {key!r}; choose from {SUITE_KEYS}")
    if not keys:
        raise ValueError("at least one suite is required")
    return keys


def resolve_gammas(values: Sequence[Any]) -> List[int]:
    gammas: List[int] = []
    for value in _split_values([str(v) for v in values]):
        try:
            gamma = int(value)
        except ValueError as exc:
            raise ValueError(f"gamma must be an integer, got {value!r}") from exc
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if gamma not in gammas:
            gammas.append(gamma)
    if 0 not in gammas:
        gammas.insert(0, 0)  # the AR baseline is always paired
    return sorted(gammas)


# ---------------------------------------------------------------------------
# Engine and suite run specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineSpec:
    """Everything that identifies one isolated vLLM engine process."""

    preset: str
    target: str
    draft_model: Optional[str] = None
    draft_mode: str = "none"
    gamma: int = 0
    dtype: str = "auto"
    cudagraph_mode: str = "DEFAULT"
    max_model_len: int = 4096
    max_num_seqs: int = 2
    num_speculative_tokens: int = 1
    gpu_memory_utilization: float = 0.9
    prompt_lookup_max: int = 4
    prompt_lookup_min: int = 1

    @property
    def label(self) -> str:
        draft = self.draft_model or self.draft_mode
        return f"{self.preset}-g{self.gamma} ({self.target} + {draft})"

    def key(self) -> Tuple[Any, ...]:
        return (
            self.target,
            self.draft_model,
            self.draft_mode,
            self.gamma,
            self.dtype,
            self.cudagraph_mode,
            self.max_model_len,
            self.num_speculative_tokens,
        )

    def engine_id(self) -> str:
        return "|".join(str(part) for part in self.key())

    def engine_options_dict(self) -> Dict[str, Any]:
        return dict(
            model=self.target,
            draft_model=self.draft_model,
            draft_mode=self.draft_mode,
            num_speculative_tokens=max(int(self.num_speculative_tokens), 1),
            cudagraph_mode=self.cudagraph_mode,
            dtype=self.dtype,
            max_model_len=int(self.max_model_len),
            max_num_seqs=int(self.max_num_seqs),
            gpu_memory_utilization=float(self.gpu_memory_utilization),
            prompt_lookup_max=int(self.prompt_lookup_max),
            prompt_lookup_min=int(self.prompt_lookup_min),
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["label"] = self.label
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EngineSpec":
        fields = {name for name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in data.items() if key in fields})


@dataclass(frozen=True)
class SuiteRun:
    """One measured (prompt set x engine) run, materialized as JSONL rows."""

    run_id: str
    suite: str
    preset: str
    engine: EngineSpec
    prompt_source: str
    request_count: int
    max_tokens: int
    temperature: float = 0.0
    batch_size: int = 1
    fixed_output_length: Optional[int] = None
    context_tokens: Optional[int] = None
    limit: Optional[int] = None
    avg_prompt_tokens: int = 1024
    avg_output_tokens: int = 256
    est_seconds: float = 0.0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["engine"] = self.engine.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SuiteRun":
        payload = dict(data)
        engine = payload.pop("engine", None)
        if isinstance(engine, Mapping):
            payload["engine"] = EngineSpec.from_dict(engine)
        fields = {name for name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in payload.items() if key in fields})


@dataclass(frozen=True)
class EngineJob:
    """One subprocess launch: an engine plus every run it serves."""

    engine: EngineSpec
    runs: Tuple[SuiteRun, ...]

    def to_dict(self) -> Dict[str, Any]:
        return dict(engine=self.engine.to_dict(), runs=[run.to_dict() for run in self.runs])

    @property
    def request_count(self) -> int:
        return sum(run.request_count for run in self.runs)

    @property
    def run_seconds(self) -> float:
        return sum(run.est_seconds for run in self.runs)

    @property
    def startup_seconds(self) -> float:
        return ENGINE_STARTUP_SECONDS.get(self.engine.preset, 120.0)


# ---------------------------------------------------------------------------
# Prompt construction (pure, offline, unit-testable)
# ---------------------------------------------------------------------------


TASK_ALIASES: Dict[str, str] = {
    "mt_bench": "mt_bench",
    "mt-bench": "mt_bench",
    "mtbench": "mt_bench",
    "mt_bench_101": "mt_bench",
    "multi_turn": "mt_bench",
    "multi-turn": "mt_bench",
    "multi_turn_benchmark": "mt_bench",
    "translation": "translation",
    "translate": "translation",
    "summarization": "summarization",
    "summarisation": "summarization",
    "summarize": "summarization",
    "summarise": "summarization",
    "qa": "qa",
    "question_answering": "qa",
    "question-answering": "qa",
    "general_qa": "qa",
    "open_qa": "qa",
    "math": "math_reasoning",
    "math_reasoning": "math_reasoning",
    "math-reasoning": "math_reasoning",
    "reasoning": "math_reasoning",
    "gsm8k": "math_reasoning",
    "arithmetic": "math_reasoning",
    "rag": "rag",
    "retrieval": "rag",
    "retrieval_augmented": "rag",
    "long_context": "rag",
    "long-context": "rag",
}

_TASK_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("translation", ("translate", "translation", "翻译", "译为")),
    ("summarization", ("summarize", "summarise", "summary", "tl;dr", "abstract")),
    (
        "math_reasoning",
        ("math", "calculate", "how much", "how many", "equation", "gsm8k", "arithmetic", "costs"),
    ),
    ("rag", ("passage", "context:", "according to the", "document", "retrieved", "article")),
    ("mt_bench", ("multi-turn", "conversation", "assistant:", "user:")),
)


def canonical_task_label(value: Any) -> Optional[str]:
    """Map a dataset label to one of the six canonical Spec-Bench subtasks."""

    if value is None:
        return None
    text = str(value).strip().lower().replace(" ", "_")
    if not text:
        return None
    if text in TASK_ALIASES:
        return TASK_ALIASES[text]
    for task, keywords in _TASK_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return task
    return None


def infer_task_label(prompt_text: str, explicit: Any = None) -> str:
    """Deterministic subtask label: explicit dataset field first, then keywords."""

    label = canonical_task_label(explicit)
    if label is not None:
        return label
    lowered = (prompt_text or "").lower()
    for task, keywords in _TASK_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return task
    return "qa"


def flatten_prompt_text(row: Mapping[str, Any]) -> str:
    """Extract the prompt text from a Spec-Bench / NQ-Open style row."""

    for key in ("prompt", "question", "input", "text"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    turns = row.get("turns")
    if turns:
        parts: List[str] = []
        for turn in turns:
            if isinstance(turn, Mapping):
                content = turn.get("content", turn.get("value", ""))
                role = turn.get("role")
                parts.append(f"{role}: {content}" if role else str(content))
            else:
                parts.append(str(turn))
        text = "\n\n".join(part for part in parts if part)
        if text.strip():
            return text
    conversations = row.get("conversation") or row.get("messages")
    if conversations:
        parts = []
        for turn in conversations:
            if isinstance(turn, Mapping):
                role = turn.get("role", "user")
                parts.append(f"{role}: {turn.get('content', '')}")
        if parts:
            return "\n\n".join(parts)
    raise ValueError(f"row has no prompt text (keys: {sorted(row)})")


def normalize_spec_bench_rows(
    rows: Sequence[Mapping[str, Any]], limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Normalize Spec-Bench rows, keeping the six subtask labels intact."""

    normalized: List[Dict[str, Any]] = []
    selected = list(rows)[: int(limit)] if limit is not None else list(rows)
    for index, row in enumerate(selected):
        text = flatten_prompt_text(row)
        explicit = None
        for key in ("task", "category", "subtask", "dataset", "source", "origin"):
            if row.get(key) is not None:
                explicit = row.get(key)
                break
        normalized.append(
            dict(
                request_id=str(row.get("request_id") or f"spec-bench-{index:04d}"),
                prompt_id=str(row.get("item_id") or row.get("id") or index),
                prompt=text,
                task=infer_task_label(text, explicit),
                stop=list(row.get("stop") or ()),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    return normalized


def normalize_nq_open_rows(
    rows: Sequence[Mapping[str, Any]], limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """NQ-Open answers are one short entity; stop words make Goodput honest."""

    normalized: List[Dict[str, Any]] = []
    selected = list(rows)[: int(limit)] if limit is not None else list(rows)
    for index, row in enumerate(selected):
        question = row.get("question") or row.get("prompt")
        if question is None:
            raise ValueError(f"nq_open row {index} has no question")
        normalized.append(
            dict(
                request_id=str(row.get("request_id") or f"nq-open-{index:04d}"),
                prompt_id=str(row.get("id") or index),
                question=str(question),
                prompt=f"Question: {question}\nAnswer:",
                task="qa",
                stop=list(bm.NQ_OPEN_STOP_STRINGS),
                metadata={"answers": row.get("answer") or row.get("answers") or []},
            )
        )
    return normalized


def pad_text_to_tokens(text: str, target_tokens: int, chars_per_token: float = 4.0) -> str:
    """Deterministically pad/trim text to an approximate token budget."""

    target_chars = max(1, int(round(float(target_tokens) * float(chars_per_token))))
    text = text or " "
    if len(text) >= target_chars:
        return text[:target_chars]
    repeats = target_chars // max(len(text), 1) + 1
    return (text * repeats)[:target_chars]


def normalize_fixed_length_rows(
    base_rows: Sequence[Mapping[str, Any]],
    lengths: Sequence[int],
    count: int,
    chars_per_token: float = 4.0,
) -> Dict[int, List[Dict[str, Any]]]:
    """Same prompt batch forced to ``L`` tokens, used to strip ``L_crit``."""

    base = list(base_rows)[: int(count)]
    if not base:
        raise ValueError("fixed_len suite needs at least one base prompt")
    output: Dict[int, List[Dict[str, Any]]] = {}
    for length in lengths:
        rows = []
        for index, row in enumerate(base):
            text = str(row.get("prompt") or "Question: Say hello.\nAnswer:")
            rows.append(
                dict(
                    request_id=f"fixed-L{int(length)}-{index:04d}",
                    prompt_id=f"fixed-{index:04d}",
                    prompt=text,
                    task=infer_task_label(text, row.get("task")),
                    stop=[],
                    max_tokens=int(length),
                    ignore_eos=True,
                    metadata={"fixed_output_length": int(length)},
                )
            )
        output[int(length)] = rows
    return output


def normalize_long_context_rows(
    base_text: str,
    lengths: Sequence[int],
    count: int,
    chars_per_token: float = 4.0,
) -> Dict[int, List[Dict[str, Any]]]:
    """2K/4K/8K prompts that activate the ``S_KV(t)`` term."""

    if count < 1:
        raise ValueError("long_ctx suite needs at least one prompt")
    output: Dict[int, List[Dict[str, Any]]] = {}
    for length in lengths:
        body = pad_text_to_tokens(base_text, int(length), chars_per_token)
        prompt = body + LONG_CONTEXT_QUESTION
        rows = []
        for index in range(int(count)):
            rows.append(
                dict(
                    request_id=f"long-ctx{int(length)}-{index:04d}",
                    prompt_id=f"long-ctx{int(length)}-{index:04d}",
                    prompt=prompt,
                    task="rag",
                    stop=[],
                    metadata={"context_tokens": int(length)},
                )
            )
        output[int(length)] = rows
    return output


# ---------------------------------------------------------------------------
# Plan construction
# ---------------------------------------------------------------------------


SUITE_PROMPT_SOURCE: Dict[str, str] = {
    "spec_bench": "spec_bench",
    "nq_open": "nq_open",
    "fixed_len": "fixed_prompts",
    "long_ctx": "long_context",
    "temp_check": "spec_bench",
}

SUITE_AVG_PROMPT_TOKENS: Dict[str, int] = {
    "spec_bench": 1024,
    "nq_open": 48,
    "fixed_len": 64,
    "temp_check": 1024,
}


def estimate_run_seconds(
    *,
    preset: str,
    gamma: int,
    request_count: int,
    avg_prompt_tokens: int,
    avg_output_tokens: int,
) -> float:
    """Planning-only wall-clock estimate (never reported as a measurement)."""

    prefill = PREFILL_TOKENS_PER_S.get(preset, 4000.0)
    decode = DECODE_TOKENS_PER_S.get(preset, 25.0)
    speedup = SPEC_SPEEDUP_ESTIMATE if gamma > 0 else 1.0
    per_request = (
        float(avg_prompt_tokens) / prefill
        + (float(avg_output_tokens) / decode) / speedup
        + 0.15  # engine step / scheduler overhead
    )
    return max(per_request, 0.0) * max(int(request_count), 1)


@dataclass(frozen=True)
class Plan:
    """The full Stage 2 execution plan (safe to print in ``--dry-run``)."""

    models: Tuple[str, ...]
    suites: Tuple[str, ...]
    gpu: str = "l4"
    dtype: str = "auto"
    cudagraph_mode: str = "DEFAULT"
    max_model_len: int = 4096
    batch_size: int = 1
    gammas: Tuple[int, ...] = DEFAULT_GAMMAS
    fixed_lengths: Tuple[int, ...] = DEFAULT_FIXED_LENGTHS
    long_context_lengths: Tuple[int, ...] = DEFAULT_LONG_CONTEXT_LENGTHS
    spec_bench_limit: int = SPEC_BENCH_TOTAL
    nq_open_limit: int = 100
    fixed_len_prompts: int = len(FIXED_LENGTH_BASE_PROMPTS)
    long_ctx_prompts: int = 2
    temp_check_limit: int = 64
    runs: Tuple[SuiteRun, ...] = ()
    presets: Tuple[ModelPreset, ...] = ()

    # -- aggregates -------------------------------------------------------
    @property
    def total_requests(self) -> int:
        return sum(run.request_count for run in self.runs)

    @property
    def total_est_seconds(self) -> float:
        return sum(run.est_seconds for run in self.runs) + sum(
            job.startup_seconds for job in self.jobs()
        )

    @property
    def estimated_minutes(self) -> float:
        return self.total_est_seconds / 60.0

    @property
    def ccu_estimate(self) -> float:
        rate = CCU_PER_HOUR.get(self.gpu, L4_CCU_PER_HOUR)
        return self.total_est_seconds / 3600.0 * rate

    def requests_by_suite(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for run in self.runs:
            counts[run.suite] = counts.get(run.suite, 0) + run.request_count
        return counts

    def jobs(self) -> List[EngineJob]:
        """Group runs by engine key so one process serves all its suites."""

        order: List[Tuple[Any, ...]] = []
        grouped: Dict[Tuple[Any, ...], List[SuiteRun]] = {}
        for run in self.runs:
            key = run.engine.key()
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(run)
        return [EngineJob(engine=grouped[key][0].engine, runs=tuple(grouped[key])) for key in order]

    def to_dict(self) -> Dict[str, Any]:
        return dict(
            stage=2,
            dry_run=True,
            gpu=self.gpu,
            dtype=self.dtype,
            cudagraph_mode=self.cudagraph_mode,
            max_model_len=self.max_model_len,
            batch_size=self.batch_size,
            gammas=list(self.gammas),
            suites=list(self.suites),
            models=[preset.to_dict() for preset in self.presets],
            fixed_lengths=list(self.fixed_lengths),
            long_context_lengths=list(self.long_context_lengths),
            total_requests=self.total_requests,
            requests_by_suite=self.requests_by_suite(),
            total_runs=len(self.runs),
            total_engines=len(self.jobs()),
            estimated_seconds=round(self.total_est_seconds, 1),
            estimated_minutes=round(self.estimated_minutes, 2),
            ccu_estimate=round(self.ccu_estimate, 3),
            jobs=[
                dict(
                    engine=job.engine.to_dict(),
                    startup_seconds=job.startup_seconds,
                    request_count=job.request_count,
                    est_seconds=round(job.startup_seconds + job.run_seconds, 1),
                    runs=[
                        dict(
                            run_id=run.run_id,
                            suite=run.suite,
                            requests=run.request_count,
                            max_tokens=run.max_tokens,
                            temperature=run.temperature,
                            fixed_output_length=run.fixed_output_length,
                            context_tokens=run.context_tokens,
                            est_seconds=round(run.est_seconds, 1),
                        )
                        for run in job.runs
                    ],
                )
                for job in self.jobs()
            ],
            runs=[run.to_dict() for run in self.runs],
        )

    def format_text(self) -> str:
        lines = [
            "Stage 2 matrix plan (--dry-run: no GPU, no weights, no network)",
            f"gpu={self.gpu} dtype={self.dtype} cudagraph={self.cudagraph_mode} "
            f"max_model_len={self.max_model_len} batch={self.batch_size} gammas={list(self.gammas)}",
            "models: " + ", ".join(f"{p.key}={p.label}" for p in self.presets),
            "suites: " + ", ".join(self.suites),
            f"requests: {self.total_requests} in {len(self.runs)} runs / {len(self.jobs())} engine processes",
            "requests by suite: "
            + ", ".join(f"{suite}={count}" for suite, count in self.requests_by_suite().items()),
            f"estimated wall time: {self.estimated_minutes:.1f} min across "
            f"{len(self.jobs())} engine processes (startup included)",
            f"estimated cost: {self.ccu_estimate:.2f} CCU at {CCU_PER_HOUR.get(self.gpu, L4_CCU_PER_HOUR):.1f} CCU/h",
        ]
        for job in self.jobs():
            lines.append(
                f"[engine] {job.engine.label} cg={job.engine.cudagraph_mode} "
                f"ctx={job.engine.max_model_len} startup~{job.startup_seconds / 60.0:.1f} min "
                f"requests={job.request_count}"
            )
            for run in job.runs:
                extra = ""
                if run.fixed_output_length is not None:
                    extra = f" L={run.fixed_output_length}"
                if run.context_tokens is not None:
                    extra += f" ctx={run.context_tokens}"
                if run.temperature:
                    extra += f" T={run.temperature}"
                lines.append(
                    f"  - {run.run_id}: {run.request_count} req{extra} "
                    f"est {run.est_seconds / 60.0:.1f} min"
                )
        return "\n".join(lines)


def _suite_runs_for_engine(
    *,
    preset: ModelPreset,
    engine: EngineSpec,
    suites: Sequence[str],
    plan_kwargs: Mapping[str, Any],
) -> List[SuiteRun]:
    runs: List[SuiteRun] = []
    batch_size = int(plan_kwargs["batch_size"])
    for suite in suites:
        if suite == "spec_bench":
            count = int(plan_kwargs["spec_bench_limit"])
            max_tokens = 256
            runs.append(
                SuiteRun(
                    run_id=f"{preset.key}-g{engine.gamma}-spec_bench",
                    suite=suite,
                    preset=preset.key,
                    engine=engine,
                    prompt_source="spec_bench",
                    request_count=count,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    batch_size=batch_size,
                    limit=count,
                    avg_prompt_tokens=SUITE_AVG_PROMPT_TOKENS["spec_bench"],
                    avg_output_tokens=200,
                    est_seconds=estimate_run_seconds(
                        preset=preset.key,
                        gamma=engine.gamma,
                        request_count=count,
                        avg_prompt_tokens=SUITE_AVG_PROMPT_TOKENS["spec_bench"],
                        avg_output_tokens=200,
                    ),
                    notes="6 subtask labels kept; 480 questions by default",
                )
            )
        elif suite == "nq_open":
            count = int(plan_kwargs["nq_open_limit"])
            runs.append(
                SuiteRun(
                    run_id=f"{preset.key}-g{engine.gamma}-nq_open",
                    suite=suite,
                    preset=preset.key,
                    engine=engine,
                    prompt_source="nq_open",
                    request_count=count,
                    max_tokens=32,
                    temperature=0.0,
                    batch_size=batch_size,
                    limit=count,
                    avg_prompt_tokens=SUITE_AVG_PROMPT_TOKENS["nq_open"],
                    avg_output_tokens=20,
                    est_seconds=estimate_run_seconds(
                        preset=preset.key,
                        gamma=engine.gamma,
                        request_count=count,
                        avg_prompt_tokens=SUITE_AVG_PROMPT_TOKENS["nq_open"],
                        avg_output_tokens=20,
                    ),
                    notes="stop-truncated Goodput",
                )
            )
        elif suite == "fixed_len":
            count = int(plan_kwargs["fixed_len_prompts"])
            for length in plan_kwargs["fixed_lengths"]:
                runs.append(
                    SuiteRun(
                        run_id=f"{preset.key}-g{engine.gamma}-fixed-L{int(length)}",
                        suite=suite,
                        preset=preset.key,
                        engine=engine,
                        prompt_source="fixed_prompts",
                        request_count=count,
                        max_tokens=int(length),
                        temperature=0.0,
                        batch_size=batch_size,
                        fixed_output_length=int(length),
                        limit=count,
                        avg_prompt_tokens=SUITE_AVG_PROMPT_TOKENS["fixed_len"],
                        avg_output_tokens=int(length),
                        est_seconds=estimate_run_seconds(
                            preset=preset.key,
                            gamma=engine.gamma,
                            request_count=count,
                            avg_prompt_tokens=SUITE_AVG_PROMPT_TOKENS["fixed_len"],
                            avg_output_tokens=int(length),
                        ),
                        notes="identical prompt batch, ignore_eos=True",
                    )
                )
        elif suite == "long_ctx":
            count = int(plan_kwargs["long_ctx_prompts"])
            for context in plan_kwargs["long_context_lengths"]:
                runs.append(
                    SuiteRun(
                        run_id=f"{preset.key}-g{engine.gamma}-long-ctx{int(context)}",
                        suite=suite,
                        preset=preset.key,
                        engine=engine,
                        prompt_source="long_context",
                        request_count=count,
                        max_tokens=64,
                        temperature=0.0,
                        batch_size=batch_size,
                        context_tokens=int(context),
                        limit=count,
                        avg_prompt_tokens=int(context),
                        avg_output_tokens=64,
                        est_seconds=estimate_run_seconds(
                            preset=preset.key,
                            gamma=engine.gamma,
                            request_count=count,
                            avg_prompt_tokens=int(context),
                            avg_output_tokens=64,
                        ),
                        notes="activates the KV term S_KV(t)",
                    )
                )
        elif suite == "temp_check":
            count = int(plan_kwargs["temp_check_limit"])
            runs.append(
                SuiteRun(
                    run_id=f"{preset.key}-g{engine.gamma}-temp_check-T0.6",
                    suite=suite,
                    preset=preset.key,
                    engine=engine,
                    prompt_source="spec_bench",
                    request_count=count,
                    max_tokens=128,
                    temperature=0.6,
                    batch_size=batch_size,
                    limit=count,
                    avg_prompt_tokens=SUITE_AVG_PROMPT_TOKENS["temp_check"],
                    avg_output_tokens=128,
                    est_seconds=estimate_run_seconds(
                        preset=preset.key,
                        gamma=engine.gamma,
                        request_count=count,
                        avg_prompt_tokens=SUITE_AVG_PROMPT_TOKENS["temp_check"],
                        avg_output_tokens=128,
                    ),
                    notes="temperature=0.6 sampling control",
                )
            )
        else:  # pragma: no cover - resolve_suite_keys validates first
            raise ValueError(f"unknown suite {suite!r}")
    return runs


def build_plan(
    *,
    models: Sequence[str],
    suites: Sequence[str],
    gammas: Sequence[int] = DEFAULT_GAMMAS,
    gpu: str = "l4",
    dtype: str = "auto",
    cudagraph_mode: str = "DEFAULT",
    max_model_len: Optional[int] = None,
    batch_size: int = 1,
    max_num_seqs: int = 2,
    spec_bench_limit: int = SPEC_BENCH_TOTAL,
    nq_open_limit: int = 100,
    fixed_lengths: Sequence[int] = DEFAULT_FIXED_LENGTHS,
    fixed_len_prompts: int = len(FIXED_LENGTH_BASE_PROMPTS),
    long_context_lengths: Sequence[int] = DEFAULT_LONG_CONTEXT_LENGTHS,
    long_ctx_prompts: int = 2,
    temp_check_limit: int = 64,
    eagle_model: Optional[str] = None,
) -> Plan:
    """Build the full plan without touching a GPU, a network or a dataset."""

    presets = resolve_presets(models, eagle_model=eagle_model)
    suite_keys = resolve_suite_keys(suites)
    gamma_values = resolve_gammas(gammas)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if max_num_seqs < 1:
        raise ValueError("max_num_seqs must be >= 1")
    fixed = tuple(int(length) for length in fixed_lengths)
    long_contexts = tuple(int(length) for length in long_context_lengths)
    if "fixed_len" in suite_keys and not fixed:
        raise ValueError("fixed_len suite needs at least one fixed length")
    if "long_ctx" in suite_keys and not long_contexts:
        raise ValueError("long_ctx suite needs at least one context length")

    needed_context = 0
    if "long_ctx" in suite_keys:
        needed_context = max(long_contexts) + 64
    if "spec_bench" in suite_keys or "temp_check" in suite_keys:
        needed_context = max(needed_context, 1024 + 256)
    if "fixed_len" in suite_keys:
        needed_context = max(needed_context, min(max(fixed) if fixed else 0, 4096) + 1024)
    plan_max_model_len = int(max_model_len) if max_model_len else max(4096, needed_context)

    plan_kwargs = dict(
        batch_size=int(batch_size),
        spec_bench_limit=int(spec_bench_limit),
        nq_open_limit=int(nq_open_limit),
        fixed_lengths=fixed,
        fixed_len_prompts=int(fixed_len_prompts),
        long_context_lengths=long_contexts,
        long_ctx_prompts=int(long_ctx_prompts),
        temp_check_limit=int(temp_check_limit),
    )

    runs: List[SuiteRun] = []
    for preset in presets:
        for gamma in gamma_values:
            if gamma > 0:
                draft_model = preset.draft_model
                draft_mode = preset.draft_mode
            else:
                draft_model = None
                draft_mode = "none"
            engine = EngineSpec(
                preset=preset.key,
                target=preset.target,
                draft_model=draft_model,
                draft_mode=draft_mode,
                gamma=int(gamma),
                dtype=dtype,
                cudagraph_mode=cudagraph_mode,
                max_model_len=plan_max_model_len,
                max_num_seqs=max(int(max_num_seqs), int(batch_size)),
                num_speculative_tokens=max(int(gamma), 1),
            )
            runs.extend(
                _suite_runs_for_engine(
                    preset=preset, engine=engine, suites=suite_keys, plan_kwargs=plan_kwargs
                )
            )

    return Plan(
        models=tuple(preset.key for preset in presets),
        suites=tuple(suite_keys),
        gpu=gpu,
        dtype=dtype,
        cudagraph_mode=cudagraph_mode,
        max_model_len=plan_max_model_len,
        batch_size=int(batch_size),
        gammas=tuple(gamma_values),
        fixed_lengths=fixed,
        long_context_lengths=long_contexts,
        spec_bench_limit=int(spec_bench_limit),
        nq_open_limit=int(nq_open_limit),
        fixed_len_prompts=int(fixed_len_prompts),
        long_ctx_prompts=int(long_ctx_prompts),
        temp_check_limit=int(temp_check_limit),
        runs=tuple(runs),
        presets=tuple(presets),
    )


# ---------------------------------------------------------------------------
# Prompt materialization (dataset rows -> per-run JSONL rows)
# ---------------------------------------------------------------------------


def load_plan_datasets(
    plan: Plan, *, loader: Optional[Callable[[str, Optional[int]], List[Dict[str, Any]]]] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Load only the datasets the plan actually needs (lazy ``datasets`` import)."""

    loader = loader or bm.load_dataset_rows
    sources = {run.prompt_source for run in plan.runs}
    data: Dict[str, List[Dict[str, Any]]] = {}
    if "spec_bench" in sources:
        data["spec_bench"] = loader("spec_bench")
    if "nq_open" in sources:
        data["nq_open"] = loader("nq_open")
    return data


def build_run_rows(
    run: SuiteRun, datasets: Mapping[str, Sequence[Mapping[str, Any]]]
) -> List[Dict[str, Any]]:
    """Pure row builder for one run; used by ``--dry-run`` tests and workers."""

    source = run.prompt_source
    limit = run.limit if run.limit is not None else run.request_count
    if source == "spec_bench":
        rows = normalize_spec_bench_rows(datasets.get("spec_bench") or (), limit)
    elif source == "nq_open":
        rows = normalize_nq_open_rows(datasets.get("nq_open") or (), limit)
    elif source == "fixed_prompts":
        lengths = [run.fixed_output_length] if run.fixed_output_length is not None else [run.max_tokens]
        base = datasets.get("fixed_prompts") or FIXED_LENGTH_BASE_PROMPTS
        rows = normalize_fixed_length_rows(base, lengths, run.request_count)[int(lengths[0])]
    elif source == "long_context":
        context = int(run.context_tokens or run.avg_prompt_tokens or 2048)
        base_text = str(datasets.get("long_context_base") or LONG_CONTEXT_BASE_TEXT)
        rows = normalize_long_context_rows(base_text, [context], run.request_count)[context]
    else:  # pragma: no cover - plan building validates sources
        raise ValueError(f"unknown prompt source {source!r}")
    for row in rows:
        row["stop"] = list(run_stop_strings(run, row))
    return rows


def run_stop_strings(run: SuiteRun, row: Mapping[str, Any]) -> Sequence[str]:
    """NQ-Open keeps its stop words; other suites keep dataset-provided stops."""

    if run.suite == "nq_open":
        return tuple(row.get("stop") or bm.NQ_OPEN_STOP_STRINGS)
    return tuple(row.get("stop") or ())


def materialize_prompt_rows(
    plan: Plan, datasets: Mapping[str, Sequence[Mapping[str, Any]]]
) -> List[Dict[str, Any]]:
    """Flatten the plan into JSONL rows with stable per-run request ids/indices."""

    rows: List[Dict[str, Any]] = []
    for run in plan.runs:
        run_rows = build_run_rows(run, datasets)
        for index, row in enumerate(run_rows):
            record = dict(row)
            record["run_id"] = run.run_id
            record["request_index"] = index
            record["request_id"] = f"{run.run_id}#{index:04d}"
            record["suite"] = run.suite
            record["preset"] = run.preset
            record["task"] = record.get("task") or run.suite
            record["metadata"] = dict(
                record.get("metadata") or {},
                prompt_id=record.get("prompt_id"),
                task=record["task"],
            )
            record["temperature"] = run.temperature
            record["max_tokens"] = (
                int(run.fixed_output_length)
                if run.fixed_output_length is not None
                else int(run.max_tokens)
            )
            record["ignore_eos"] = bool(run.fixed_output_length is not None)
            rows.append(record)
    return rows


def write_prompt_rows(path: os.PathLike, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Atomically write the materialized prompt rows once for all workers."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def read_prompt_rows(path: os.PathLike) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Preflight (no GPU, no weights)
# ---------------------------------------------------------------------------


def resolve_preset_configs(
    engine: EngineSpec,
    *,
    allow_download: bool = True,
    target_config: Optional[os.PathLike] = None,
    draft_config: Optional[os.PathLike] = None,
) -> Tuple[bm.ModelConfig, Optional[bm.ModelConfig]]:
    """Resolve HF configs for preflight; EAGLE head config is best effort."""

    target = bm.resolve_model_config(
        engine.target, allow_download=allow_download, config_path=target_config
    )
    draft: Optional[bm.ModelConfig] = None
    if engine.draft_mode in ("draft_model", "eagle") and engine.draft_model:
        try:
            draft = bm.resolve_model_config(
                engine.draft_model,
                allow_download=allow_download,
                config_path=draft_config,
            )
        except bm.ConfigError:
            if engine.draft_mode == "draft_model":
                raise
            draft = None  # EAGLE head weights are not modelled; header stays a warning
    return target, draft


def preflight_for_engine(
    engine: EngineSpec,
    *,
    gpu: str = "l4",
    available_gib: Optional[float] = None,
    batch_size: int = 1,
    allow_download: bool = True,
    allow_vocab_mismatch: bool = False,
    target_config: Optional[os.PathLike] = None,
    draft_config: Optional[os.PathLike] = None,
) -> bm.PreflightReport:
    """Vocabulary + OOM gate that runs before any engine subprocess starts."""

    target, draft = resolve_preset_configs(
        engine,
        allow_download=allow_download,
        target_config=target_config,
        draft_config=draft_config,
    )
    options = bm.build_preflight_options(
        target,
        draft,
        draft_mode=engine.draft_mode,
        gpu=gpu,
        dtype=engine.dtype,
        batch_size=int(batch_size),
        max_model_len=int(engine.max_model_len),
        cudagraph_mode=engine.cudagraph_mode,
        available_gib=available_gib,
        gpu_memory_utilization=float(engine.gpu_memory_utilization),
        num_speculative_tokens=max(int(engine.num_speculative_tokens), 1),
        max_num_seqs=int(engine.max_num_seqs),
        allow_vocab_mismatch=allow_vocab_mismatch,
    )
    return bm.preflight_check(options)


# ---------------------------------------------------------------------------
# Worker: one isolated vLLM engine process
# ---------------------------------------------------------------------------


def _shutdown_engine(engine: Any) -> None:
    """Tear the engine down inside its own process so VRAM never leaks."""

    for attribute in ("llm_engine", "engine"):
        holder = getattr(engine, attribute, None)
        core = getattr(holder, "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            try:
                core.shutdown()
            except Exception:  # noqa: BLE001 - shutdown is best effort
                pass
    core = getattr(engine, "engine_core", None)
    if core is not None and hasattr(core, "shutdown"):
        try:
            core.shutdown()
        except Exception:  # noqa: BLE001
            pass
    try:
        engine.shutdown()
    except Exception:  # noqa: BLE001
        pass


def _release_cuda_memory() -> None:
    gc.collect()
    if "torch" in sys.modules:  # never import torch just to free memory
        torch = sys.modules["torch"]
        try:
            if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def warmup_requests(tokenizer: Any = None) -> List[bm.BenchRequest]:
    """One tiny greedy request pair that triggers CUDA-graph capture."""

    return [
        bm.BenchRequest(
            request_id="stage2-warmup",
            prompt="Question: What is 2+2?\nAnswer:",
            prompt_token_ids=None,
            max_tokens=8,
            temperature=0.0,
            ignore_eos=True,
        )
    ]


def requests_for_run(
    run: SuiteRun, rows: Sequence[Mapping[str, Any]], tokenizer: Any = None
) -> List[Tuple[int, bm.BenchRequest]]:
    """Build requests with stable original indices for resume-aware appends."""

    ordered = sorted(rows, key=lambda row: int(row.get("request_index", 0)))
    built = bm.requests_from_rows(
        ordered,
        mode="prompt_jsonl",
        tokenizer=tokenizer,
        max_tokens=int(run.max_tokens),
        temperature=run.temperature,
        fixed_output_length=run.fixed_output_length,
        request_prefix=run.run_id,
    )
    pairs: List[Tuple[int, bm.BenchRequest]] = []
    for row, request in zip(ordered, built):
        pairs.append((int(row.get("request_index", 0)), request))
    return pairs


def _controller_for(engine: EngineSpec) -> Any:
    if engine.gamma <= 0:
        return bm.StaticGammaController(0)
    return bm.StaticGammaController(int(engine.gamma), max(int(engine.num_speculative_tokens), 1))


def run_engine_job(
    job: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    output_path: os.PathLike,
    *,
    engine_factory: Optional[Callable[[bm.EngineOptions], Any]] = None,
    runner_factory: Optional[Callable[[Any, Any], bm.RequestRunner]] = None,
    clock: Callable[[], float] = time.perf_counter,
    stdout: Callable[[str], None] = lambda line: print(line, flush=True),
) -> Dict[str, Any]:
    """Execute every run of one engine inside this process, appending per request."""

    engine_spec = EngineSpec.from_dict(job["engine"])
    factory = engine_factory or bm.create_engine
    make_runner = runner_factory or (lambda engine, tokenizer: bm.RequestRunner(engine, tokenizer))
    started = clock()
    engine = factory(bm.EngineOptions(**engine_spec.engine_options_dict()))
    tokenizer = None
    getter = getattr(engine, "get_tokenizer", None)
    if callable(getter):
        try:
            tokenizer = getter()
        except Exception:  # noqa: BLE001 - tokenizer is optional
            tokenizer = None
    results: Dict[str, Any] = {}
    try:
        if job.get("warmup", True):
            requests = warmup_requests(tokenizer)
            make_runner(engine, tokenizer).run(requests)
        for payload in job.get("runs", []):
            run = SuiteRun.from_dict(payload)
            skip = {int(index) for index in (payload.get("skip_indices") or ())}
            run_rows = [row for row in rows if str(row.get("run_id")) == run.run_id]
            pairs = requests_for_run(run, run_rows, tokenizer)
            controller = _controller_for(engine_spec)
            runner = make_runner(engine, tokenizer)
            run_records: List[bm.RequestTelemetry] = []
            run_wall = 0.0
            executed = 0
            for start in range(0, len(pairs), max(run.batch_size, 1)):
                chunk = pairs[start : start + max(run.batch_size, 1)]
                pending = [(index, request) for index, request in chunk if index not in skip]
                if not pending:
                    continue
                indices = [index for index, _ in pending]
                requests = [request for _, request in pending]
                batch = runner.run(requests, gamma_controller=controller)
                run_wall += float(batch.wall_seconds)
                bm.annotate_telemetry(batch.records)
                for index, request, record in zip(indices, requests, batch.records):
                    executed += 1
                    run_records.append(record)
                    bm.append_jsonl(
                        output_path,
                        dict(
                            record_type="request",
                            run_id=run.run_id,
                            suite=run.suite,
                            preset=run.preset,
                            request_index=int(index),
                            prompt_id=request.metadata.get("prompt_id", request.request_id),
                            task=request.metadata.get("task", run.suite),
                            telemetry=record.to_dict(),
                            run=run.to_dict(),
                            engine=engine_spec.to_dict(),
                            error=record.error,
                            recorded_at=time.time(),
                        ),
                    )
                batch_summary = bm.summarize_telemetry(batch.records, batch.wall_seconds)
                bm.append_jsonl(
                    output_path,
                    dict(
                        record_type="batch_summary",
                        run_id=run.run_id,
                        suite=run.suite,
                        preset=run.preset,
                        request_indices=indices,
                        wall_seconds=float(batch.wall_seconds),
                        summary=batch_summary.to_dict(),
                        recorded_at=time.time(),
                    ),
                )
                stdout(
                    f"[stage2-worker] {run.run_id}: batch {len(requests)} "
                    f"goodput {batch_summary.goodput_tokens_per_s or 0:.2f} tok/s "
                    f"acceptance {batch_summary.acceptance if batch_summary.acceptance is None else round(batch_summary.acceptance, 3)}"
                )
            summary = bm.summarize_telemetry(run_records, run_wall)
            results[run.run_id] = dict(
                status="ok",
                executed=executed,
                skipped=len(skip),
                wall_seconds=run_wall,
                summary=summary.to_dict(),
            )
    finally:
        _shutdown_engine(engine)
        del engine
        _release_cuda_memory()
    return dict(
        status="ok",
        engine=engine_spec.to_dict(),
        runs=results,
        engine_seconds=clock() - started,
    )


def invoke_worker(
    job: Mapping[str, Any],
    prompts_path: os.PathLike,
    output_path: os.PathLike,
    tmp_out: os.PathLike,
    *,
    runner: Optional[Callable[..., Any]] = None,
    timeout: Optional[float] = None,
    stdout: Callable[[str], None] = lambda line: print(line, flush=True),
) -> Dict[str, Any]:
    """Launch one isolated engine subprocess and return its JSON payload."""

    tmp_out = Path(tmp_out)
    if tmp_out.exists():
        tmp_out.unlink()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-job",
        json.dumps(job, default=str),
        "--worker-out",
        str(tmp_out),
        "--prompts",
        str(prompts_path),
        "--output",
        str(output_path),
    ]
    stdout(f"[stage2] launching isolated engine process: {job['engine'].get('label', job['engine'])}")
    proc = (runner or subprocess.run)(cmd, capture_output=True, text=True, timeout=timeout)
    output_text = proc.stdout or ""
    if output_text:
        for line in output_text.splitlines()[-20:]:
            stdout(f"  [out] {line}")
    if proc.returncode != 0 or not tmp_out.exists():
        tail = "\n".join(((proc.stderr or output_text) or "").splitlines()[-40:])
        stdout(f"[stage2] engine worker failed rc={proc.returncode}:\n{tail}")
        return dict(
            status="error",
            error=f"rc={proc.returncode}",
            stderr_tail=tail,
            job=dict(job),
        )
    return json.loads(tmp_out.read_text())


# ---------------------------------------------------------------------------
# Resume + run summaries
# ---------------------------------------------------------------------------


def completed_index_map(path: os.PathLike) -> Dict[str, set]:
    """Read the JSONL once; failed requests never count as completed."""

    bm.repair_jsonl_tail(path)
    completed: Dict[str, set] = {}
    for record in bm.read_jsonl(path):
        if record.get("record_type") != "request" or record.get("error"):
            continue
        run_id = record.get("run_id")
        index = record.get("request_index")
        if run_id is None or index is None:
            continue
        completed.setdefault(str(run_id), set()).add(int(index))
    return completed


def summarize_run_file(
    path: os.PathLike,
    run: SuiteRun,
    *,
    thresholds: bm.AnomalyThresholds = bm.AnomalyThresholds(),
) -> Dict[str, Any]:
    """Re-annotate a whole run so stragglers across batches are still caught."""

    records: List[bm.RequestTelemetry] = []
    wall_seconds = 0.0
    for record in bm.read_jsonl(path):
        if str(record.get("run_id")) != run.run_id:
            continue
        if record.get("record_type") == "batch_summary":
            wall_seconds += float(record.get("wall_seconds") or 0.0)
        elif record.get("record_type") == "request" and record.get("telemetry"):
            if record.get("error"):
                continue
            records.append(bm.RequestTelemetry(**record["telemetry"]))
    summary = bm.summarize_telemetry(records, wall_seconds, thresholds)
    return dict(
        run_id=run.run_id,
        suite=run.suite,
        preset=run.preset,
        engine=run.engine.to_dict(),
        requests=len(records),
        wall_seconds=wall_seconds,
        summary=summary.to_dict(),
        zero_acceptance_requests=summary.zero_acceptance_requests,
        straggler_requests=summary.straggler_requests,
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def plan_from_args(args: argparse.Namespace) -> Plan:
    return build_plan(
        models=args.models,
        suites=args.suites,
        gammas=args.gammas,
        gpu=args.gpu,
        dtype=args.dtype,
        cudagraph_mode=args.cudagraph_mode,
        max_model_len=args.max_model_len,
        batch_size=args.batch_size,
        max_num_seqs=args.max_num_seqs,
        spec_bench_limit=args.spec_bench_limit,
        nq_open_limit=args.nq_open_limit,
        fixed_lengths=args.fixed_lengths,
        fixed_len_prompts=args.fixed_len_prompts,
        long_context_lengths=args.long_context_lengths,
        long_ctx_prompts=args.long_ctx_prompts,
        temp_check_limit=args.temp_check_limit,
        eagle_model=args.eagle_model,
    )


def preflight_plan(
    plan: Plan,
    *,
    allow_download: bool = True,
    available_gib: Optional[float] = None,
    allow_vocab_mismatch: bool = False,
    stdout: Callable[[str], None] = print,
    target_config: Optional[os.PathLike] = None,
    draft_config: Optional[os.PathLike] = None,
) -> Dict[str, Any]:
    """Run preflight for every engine of the plan; returns per-engine dicts."""

    reports: Dict[str, Any] = {}
    for job in plan.jobs():
        report = preflight_for_engine(
            job.engine,
            gpu=plan.gpu,
            available_gib=available_gib,
            batch_size=plan.batch_size,
            allow_download=allow_download,
            allow_vocab_mismatch=allow_vocab_mismatch,
            target_config=target_config,
            draft_config=draft_config,
        )
        reports[job.engine.engine_id()] = report
        stdout(report.format_text())
        stdout("")
    return reports


def execute_plan(
    plan: Plan,
    *,
    output_path: os.PathLike,
    prompts_path: Optional[os.PathLike] = None,
    prompt_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    report_path: Optional[os.PathLike] = None,
    resume: bool = True,
    budget_minutes: float = 0.0,
    allow_download: bool = True,
    available_gib: Optional[float] = None,
    allow_vocab_mismatch: bool = False,
    target_config: Optional[os.PathLike] = None,
    draft_config: Optional[os.PathLike] = None,
    tmp_dir: Optional[os.PathLike] = None,
    invoker: Optional[Callable[..., Dict[str, Any]]] = None,
    preflight_fn: Optional[Callable[..., bm.PreflightReport]] = None,
    clock: Callable[[], float] = time.perf_counter,
    stdout: Callable[[str], None] = lambda line: print(line, flush=True),
) -> Dict[str, Any]:
    """Run the plan engine by engine, resuming from the per-request JSONL."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tmp_dir) if tmp_dir else output_path.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    preflight_fn = preflight_fn or preflight_for_engine
    invoker = invoker or invoke_worker

    if prompt_rows is None:
        if prompts_path is None:
            raise ValueError("execute_plan needs prompt_rows or prompts_path")
        prompt_rows = read_prompt_rows(prompts_path)
    rows_by_run: Dict[str, List[Mapping[str, Any]]] = {}
    for row in prompt_rows:
        rows_by_run.setdefault(str(row.get("run_id")), []).append(row)
    if prompts_path is None:
        prompts_path = write_prompt_rows(tmp_dir / "stage2_prompts.jsonl", prompt_rows)

    started = clock()
    completed = completed_index_map(output_path) if resume else {}
    results: Dict[str, Any] = {"preflight": {}, "jobs": {}, "runs": {}, "deferred": []}

    for job in plan.jobs():
        preflight_started = clock()
        try:
            report = preflight_fn(
                job.engine,
                gpu=plan.gpu,
                available_gib=available_gib,
                batch_size=plan.batch_size,
                allow_download=allow_download,
                allow_vocab_mismatch=allow_vocab_mismatch,
                target_config=target_config,
                draft_config=draft_config,
            )
        except Exception as exc:  # noqa: BLE001 - a bad config must not kill the matrix
            stdout(f"[stage2] preflight error for {job.engine.label}: {exc!r}")
            results["preflight"][job.engine.engine_id()] = dict(ok=False, error=repr(exc))
            for run in job.runs:
                results["runs"][run.run_id] = dict(status="preflight_error", error=repr(exc))
            continue
        results["preflight"][job.engine.engine_id()] = report.to_dict()
        if not report.ok:
            stdout(report.format_text())
            stdout(f"[stage2] preflight BLOCKED {job.engine.label}; skipping {len(job.runs)} runs")
            bm.append_jsonl(
                output_path,
                dict(
                    record_type="preflight",
                    engine=job.engine.to_dict(),
                    run_ids=[run.run_id for run in job.runs],
                    report=report.to_dict(),
                    recorded_at=time.time(),
                ),
            )
            for run in job.runs:
                results["runs"][run.run_id] = dict(status="preflight_blocked")
            continue
        stdout(f"[stage2] preflight OK {job.engine.label} ({clock() - preflight_started:.1f}s)")

        pending_runs: List[Dict[str, Any]] = []
        for run in job.runs:
            done = completed.get(run.run_id, set())
            expected = len(rows_by_run.get(run.run_id, ())) or run.request_count
            skip = sorted(index for index in done if index < expected) if resume else []
            if resume and len(skip) >= expected and expected > 0:
                results["runs"][run.run_id] = dict(status="resumed", requests=expected)
                continue
            if not rows_by_run.get(run.run_id):
                results["runs"][run.run_id] = dict(status="no_prompts")
                continue
            pending_runs.append(dict(run.to_dict(), skip_indices=skip))
        if not pending_runs:
            stdout(f"[stage2] {job.engine.label}: every run already complete, engine not launched")
            continue
        if budget_minutes and (clock() - started) / 60.0 >= float(budget_minutes):
            for payload in pending_runs:
                results["deferred"].append(payload["run_id"])
                results["runs"][payload["run_id"]] = dict(status="deferred")
            stdout(f"[stage2] session budget {budget_minutes:.0f} min reached; deferring remaining runs")
            continue

        payload = dict(
            engine=job.engine.to_dict(),
            runs=pending_runs,
            warmup=True,
            gpu=plan.gpu,
            stage=2,
            output=str(output_path),
        )
        tmp_out = tmp_dir / f"stage2_worker_{abs(hash(job.engine.engine_id())) % 10 ** 8}.json"
        worker_started = clock()
        result = invoker(payload, prompts_path, output_path, tmp_out)
        job_seconds = clock() - worker_started
        results["jobs"][job.engine.engine_id()] = dict(
            status=result.get("status", "ok"),
            seconds=job_seconds,
            runs=[run.run_id for run in job.runs],
            error=result.get("error"),
            stderr_tail=result.get("stderr_tail"),
        )
        for run in job.runs:
            if run.run_id not in rows_by_run:
                continue
            if results["runs"].get(run.run_id, {}).get("status") in ("resumed", "no_prompts"):
                continue  # keep the earlier session's status, no duplicate run_summary
            summary = summarize_run_file(output_path, run)
            summary["status"] = "ok" if result.get("status", "ok") == "ok" else "worker_error"
            results["runs"][run.run_id] = summary
            bm.append_jsonl(
                output_path,
                dict(
                    record_type="run_summary",
                    run_id=run.run_id,
                    suite=run.suite,
                    preset=run.preset,
                    engine=run.engine.to_dict(),
                    summary=summary["summary"],
                    zero_acceptance_requests=summary["zero_acceptance_requests"],
                    straggler_requests=summary["straggler_requests"],
                    recorded_at=time.time(),
                ),
            )
        completed = completed_index_map(output_path) if resume else {}

    elapsed = clock() - started
    results["elapsed_seconds"] = elapsed
    results["ccu_used_estimate"] = elapsed / 3600.0 * CCU_PER_HOUR.get(plan.gpu, L4_CCU_PER_HOUR)
    results["plan"] = plan.to_dict()
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = report_path.with_suffix(report_path.suffix + ".tmp")
        tmp.write_text(json.dumps(results, indent=2, default=str))
        os.replace(tmp, report_path)
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2 L4 matrix driver (Spec-Bench, NQ-Open, L_crit, long context, temp=0.6)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--models", nargs="+", default=["M1"], help="M1 M2 M3 M4_ngram M4_eagle (or M4/all)")
    parser.add_argument("--suites", nargs="+", default=["spec_bench"], help=" ".join(SUITE_KEYS))
    parser.add_argument("--gammas", nargs="+", default=list(DEFAULT_GAMMAS), help="static gamma values; 0 = AR baseline")
    parser.add_argument("--eagle-model", default=None, help=f"EAGLE draft head (default {DEFAULT_EAGLE_MODEL})")
    parser.add_argument("--gpu", choices=sorted(bm.GPU_PROFILES), default="l4")
    parser.add_argument("--available-memory-gib", type=float, default=None)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16"])
    parser.add_argument("--cudagraph-mode", default="DEFAULT", choices=list(bm.CUDAGRAPH_MODES))
    parser.add_argument("--max-model-len", type=int, default=None, help="defaults to the plan's longest suite")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--allow-vocab-mismatch", action="store_true")
    parser.add_argument("--offline-configs", action="store_true", help="never hit the HF hub for configs")
    parser.add_argument("--target-config", default=None, help="local config.json for the target model")
    parser.add_argument("--draft-config", default=None, help="local config.json for the draft/EAGLE model")

    suites = parser.add_argument_group("suite limits")
    suites.add_argument("--spec-bench-limit", type=int, default=SPEC_BENCH_TOTAL)
    suites.add_argument("--nq-open-limit", type=int, default=100)
    suites.add_argument("--fixed-lengths", nargs="+", type=int, default=list(DEFAULT_FIXED_LENGTHS))
    suites.add_argument("--fixed-len-prompts", type=int, default=len(FIXED_LENGTH_BASE_PROMPTS))
    suites.add_argument("--long-context-lengths", nargs="+", type=int, default=list(DEFAULT_LONG_CONTEXT_LENGTHS))
    suites.add_argument("--long-ctx-prompts", type=int, default=2)
    suites.add_argument("--temp-check-limit", type=int, default=64)

    run = parser.add_argument_group("execution")
    run.add_argument("--output", default="runs/stage2/requests.jsonl")
    run.add_argument("--prompts-out", default=None, help="materialized prompt JSONL (default: next to --output)")
    run.add_argument("--report", default=None, help="final JSON report path")
    run.add_argument("--tmp-dir", default=None)
    run.add_argument("--budget-minutes", type=float, default=35.0, help="stop launching engines after N minutes (0 = unlimited)")
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--dry-run", action="store_true", help="print the full plan and exit (no GPU)")
    run.add_argument("--preflight-only", action="store_true", help="run preflight for every engine and exit")
    run.add_argument("--json", action="store_true", help="emit machine-readable JSON (with --dry-run)")
    run.add_argument("--worker-job", default=None, help=argparse.SUPPRESS)
    run.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    run.add_argument("--prompts", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    # Worker mode: runs inside its own OS process; vLLM is imported lazily.
    if args.worker_job:
        if not args.worker_out or not args.output:
            raise SystemExit("worker mode needs --worker-out and --output")
        job = json.loads(args.worker_job)
        rows = read_prompt_rows(args.prompts) if args.prompts else []
        result = run_engine_job(job, rows, args.output)
        worker_out = Path(args.worker_out)
        worker_out.parent.mkdir(parents=True, exist_ok=True)
        worker_out.write_text(json.dumps(result, default=str))
        return 0

    try:
        plan = plan_from_args(args)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    if args.dry_run:
        if args.json:
            print(json.dumps(plan.to_dict(), indent=2, default=str))
        else:
            print(plan.format_text())
        return 0

    allow_download = not args.offline_configs
    if args.preflight_only:
        reports = preflight_plan(
            plan,
            allow_download=allow_download,
            available_gib=args.available_memory_gib,
            allow_vocab_mismatch=args.allow_vocab_mismatch,
            stdout=lambda line: print(line),
            target_config=args.target_config,
            draft_config=args.draft_config,
        )
        blocked = [key for key, report in reports.items() if not report.ok]
        if blocked:
            print(f"preflight: {len(blocked)}/{len(reports)} engine configurations BLOCKED")
            return 2
        print(f"preflight: {len(reports)}/{len(reports)} engine configurations OK (0 CCU, no weights)")
        return 0

    output_path = Path(args.output)
    prompts_path = Path(args.prompts_out) if args.prompts_out else output_path.parent / "prompts.jsonl"
    datasets = load_plan_datasets(plan)
    rows = materialize_prompt_rows(plan, datasets)
    write_prompt_rows(prompts_path, rows)
    print(f"[stage2] materialized {len(rows)} prompt rows -> {prompts_path}")

    results = execute_plan(
        plan,
        output_path=output_path,
        prompts_path=prompts_path,
        prompt_rows=rows,
        report_path=Path(args.report) if args.report else output_path.parent / "report.json",
        resume=not args.no_resume,
        budget_minutes=args.budget_minutes,
        allow_download=allow_download,
        available_gib=args.available_memory_gib,
        allow_vocab_mismatch=args.allow_vocab_mismatch,
        target_config=args.target_config,
        draft_config=args.draft_config,
        tmp_dir=Path(args.tmp_dir) if args.tmp_dir else None,
    )
    finished = sum(1 for run in results["runs"].values() if run.get("status") in ("ok", "resumed"))
    print(
        f"[stage2] done: {finished}/{len(results['runs'])} runs finished, "
        f"{len(results['deferred'])} deferred, {results['elapsed_seconds'] / 60.0:.1f} min "
        f"(~{results['ccu_used_estimate']:.2f} CCU)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

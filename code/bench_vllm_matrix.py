"""Unified vLLM v2 benchmark matrix and preflight checker.

This module is the Stage 0 replacement for :mod:`bench`.  It has two layers:

* **Pure Python (importable without a GPU, vLLM or PyTorch).**  Model config
  loading, memory/vocab preflight estimation, prompt adapters, Goodput
  truncation, per-request telemetry, anomaly detection, the dynamic-gamma
  controller and the atomic JSONL store.  Everything in this layer is unit
  tested offline.
* **Engine layer.**  :func:`create_engine` and :class:`RequestRunner` lazily
  import vLLM, so ``--preflight-only`` and the offline test-suite never touch
  a GPU.

Design notes
------------
Preflight (``--preflight-only``) answers two questions in under a minute on a
free Colab runtime without loading weights:

1. Do the target and draft models share a vocabulary?  (Qwen2.5 0.5B/1.5B/3B
   use ``151936``; 7B/14B use ``152064`` and vLLM refuses such a pair.)
2. Do static weights + KV cache + graph/activation reserve fit the GPU budget?
   (e.g. 7B FP16 on a 14.75 GiB T4, or 14B + ``batch=8`` x 8192 on A100-40GB.)

The benchmark loop records one JSONL line per request, with TTFT, ITL, E2E,
Goodput (stop-truncated tokens), drafted/accepted counts, per-round committed
tokens and output hashes.  Zero-acceptance collapse and stragglers are flagged
per request instead of being silently averaged into a batch number.

Usage
-----
Preflight only (0 CCU, no weights, exit code 2 when blocked)::

    python code/bench_vllm_matrix.py --preflight-only --offline-configs \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --draft-model Qwen/Qwen2.5-0.5B-Instruct \
        --draft-mode draft_model --gpu t4 --dtype float16 --max-model-len 8192

Main matrix on a GPU runtime (needs vLLM; JSONL is written per request)::

    python code/bench_vllm_matrix.py --input spec_bench --limit 4 \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --draft-model Qwen/Qwen2.5-0.5B-Instruct --draft-mode draft_model \
        --cudagraph-mode DEFAULT --dtype bfloat16 --max-model-len 8192 \
        --batch 1 4 8 --temperature 0 0.6 --gamma 0 1 2 3 5 8 \
        --output runs/vllm-matrix/requests.jsonl

Zero-restart dynamic gamma (engine initialized with ``num_speculative_tokens=8``)::

    python code/bench_vllm_matrix.py --dynamic-gamma --num-speculative-tokens 8 \
        --draft-cost-ratio 0.5 --warmup-tokens 6 ...   # see --print-draft-hook
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "GIB",
    "GAMMA_GRID",
    "GPU_PROFILES",
    "KNOWN_MODEL_CONFIGS",
    "Alert",
    "AnomalyThresholds",
    "BatchResult",
    "BenchRequest",
    "ConfigError",
    "DynamicGammaController",
    "EarlyBreakSession",
    "EngineOptions",
    "GammaGrid",
    "JsonlStore",
    "MemoryEstimate",
    "ModelConfig",
    "PreflightOptions",
    "PreflightReport",
    "RequestRunner",
    "RequestTelemetry",
    "RoundPlan",
    "RunSpec",
    "RunSummary",
    "StaticGammaController",
    "aggregate_goodput",
    "annotate_telemetry",
    "append_jsonl",
    "build_engine_kwargs",
    "build_matrix",
    "build_preflight_options",
    "build_speculative_config",
    "create_engine",
    "detect_anomalies",
    "estimate_memory",
    "estimate_model_params",
    "execute_matrix",
    "gamma_sweep_plan",
    "goodput_tokens",
    "load_prompt_jsonl",
    "main",
    "percentile",
    "preflight_check",
    "read_jsonl",
    "repair_jsonl_tail",
    "requests_from_rows",
    "resolve_model_config",
    "resolve_stop_sequences",
    "summarize_telemetry",
]

GIB = 1024 ** 3

#: Gamma grid used by the single-engine dynamic sweep.
GAMMA_GRID: Tuple[int, ...] = (0, 1, 2, 3, 5, 8)

DTYPE_BYTES: Dict[str, int] = {
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "bfloat16": 2,
    "bf16": 2,
    "float32": 4,
    "fp32": 4,
    "float": 4,
}

DTYPE_ALIASES: Dict[str, str] = {
    "fp16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "float": "float32",
}

DRAFT_MODES: Tuple[str, ...] = ("none", "draft_model", "eagle", "ngram")
INPUT_MODES: Tuple[str, ...] = ("spec_bench", "nq_open", "prompt_jsonl", "fixed_length")
CUDAGRAPH_MODES: Tuple[str, ...] = ("DEFAULT", "NONE")

#: NQ-Open answers are one short entity; the benchmark stops on the first
#: newline/dot.  Extra drafted tokens after the stop word must not be counted.
NQ_OPEN_STOP_STRINGS: Tuple[str, ...] = ("\n", "\n\n")


# ---------------------------------------------------------------------------
# GPU profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUProfile:
    """Static description of a benchmark GPU.

    ``available_gib`` is the *usable* memory reported by the plan (T4 14.75,
    L4 22.49, A100-40GB ~39.5), not the marketing SKU number.
    ``streaming_bandwidth_gbs`` is the measured streaming bandwidth used by the
    bandwidth model, not the datasheet peak.
    """

    key: str
    label: str
    available_gib: float
    streaming_bandwidth_gbs: float
    supports_bfloat16: bool
    compute_capability: str


GPU_PROFILES: Dict[str, GPUProfile] = {
    "t4": GPUProfile("t4", "Tesla T4 (GDDR6)", 14.75, 237.0, False, "7.5"),
    "l4": GPUProfile("l4", "NVIDIA L4 (GDDR6)", 22.49, 270.0, True, "8.9"),
    "a100-40gb": GPUProfile("a100-40gb", "A100 40GB (HBM2)", 39.5, 1350.0, True, "8.0"),
    "a100-80gb": GPUProfile("a100-80gb", "A100 80GB (HBM2e)", 79.0, 2039.0, True, "8.0"),
    "custom": GPUProfile("custom", "Custom GPU", 0.0, 0.0, True, "unknown"),
}


def gpu_profile(key: str, available_gib: Optional[float] = None) -> GPUProfile:
    """Return a GPU profile, applying an explicit memory override."""

    normalized = key.strip().lower()
    if normalized not in GPU_PROFILES:
        raise ValueError(f"unknown GPU {key!r}; choose from {sorted(GPU_PROFILES)}")
    profile = GPU_PROFILES[normalized]
    if available_gib is not None:
        profile = replace(profile, available_gib=float(available_gib))
    if profile.available_gib <= 0:
        raise ValueError("available memory must be positive; pass --available-memory-gib")
    return profile


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------


class ConfigError(ValueError):
    """Raised when a HuggingFace ``config.json`` cannot be interpreted."""


def normalize_dtype(dtype: str) -> str:
    """Normalize a dtype name (``bf16`` -> ``bfloat16``)."""

    key = str(dtype).strip().lower()
    return DTYPE_ALIASES.get(key, key)


def dtype_bytes(dtype: str) -> int:
    key = normalize_dtype(dtype)
    if key not in DTYPE_BYTES:
        raise ValueError(f"unsupported dtype {dtype!r}")
    return DTYPE_BYTES[key]


@dataclass(frozen=True)
class ModelConfig:
    """The subset of a HuggingFace config needed for preflight estimation."""

    name: str
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hidden_size: int
    intermediate_size: int
    max_position_embeddings: int
    torch_dtype: str = "bfloat16"
    tie_word_embeddings: bool = False
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def kv_heads_per_attention_head(self) -> float:
        return self.num_attention_heads / max(self.num_key_value_heads, 1)

    @classmethod
    def from_hf_dict(cls, name: str, cfg: Mapping[str, Any]) -> "ModelConfig":
        """Build a config from HF field names, tolerating older aliases."""

        def pick(*keys: str) -> Any:
            for key in keys:
                if key in cfg and cfg[key] is not None:
                    return cfg[key]
            raise ConfigError(f"{name}: config.json has none of {keys}")

        hidden = int(pick("hidden_size", "n_embd", "d_model"))
        heads = int(pick("num_attention_heads", "n_head"))
        kv_heads = int(cfg.get("num_key_value_heads") or cfg.get("n_head_kv") or heads)
        head_dim = int(cfg.get("head_dim") or hidden // max(heads, 1))
        vocab = int(pick("vocab_size"))
        layers = int(pick("num_hidden_layers", "n_layer", "num_layers"))
        intermediate = int(cfg.get("intermediate_size") or 4 * hidden)
        max_pos = int(
            cfg.get("max_position_embeddings")
            or cfg.get("n_positions")
            or cfg.get("model_max_length")
            or 0
        )
        torch_dtype = normalize_dtype(
            str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16").replace("torch.", "")
        )
        if torch_dtype not in DTYPE_BYTES:
            torch_dtype = "bfloat16"
        tie = bool(cfg.get("tie_word_embeddings", False))
        if not 0 < kv_heads <= heads:
            raise ConfigError(f"{name}: invalid num_key_value_heads={kv_heads} for {heads} heads")
        if min(vocab, layers, hidden, intermediate, head_dim) <= 0:
            raise ConfigError(f"{name}: non-positive dimension in config.json")
        return cls(
            name=name,
            vocab_size=vocab,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            hidden_size=hidden,
            intermediate_size=intermediate,
            max_position_embeddings=max_pos,
            torch_dtype=torch_dtype,
            tie_word_embeddings=tie,
            raw=dict(cfg),
        )

    @classmethod
    def from_json(cls, path: os.PathLike, name: Optional[str] = None) -> "ModelConfig":
        path = Path(path)
        try:
            cfg = json.loads(path.read_text())
        except FileNotFoundError as exc:
            raise ConfigError(f"no config.json at {path}") from exc
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
        if not isinstance(cfg, Mapping):
            raise ConfigError(f"{path}: config.json must contain an object")
        return cls.from_hf_dict(name or path.parent.name, cfg)

    @classmethod
    def from_dir(cls, directory: os.PathLike, name: Optional[str] = None) -> "ModelConfig":
        directory = Path(directory)
        return cls.from_json(directory / "config.json", name or directory.name)


#: Offline fallbacks so ``--preflight-only`` works without network access.
#: Values mirror the public HF configs; re-verify them when a model is bumped.
KNOWN_MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "Qwen/Qwen2.5-0.5B-Instruct": dict(
        vocab_size=151936, hidden_size=896, intermediate_size=4864,
        num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
        head_dim=64, max_position_embeddings=32768, torch_dtype="bfloat16",
        tie_word_embeddings=True,
    ),
    "Qwen/Qwen2.5-1.5B-Instruct": dict(
        vocab_size=151936, hidden_size=1536, intermediate_size=8960,
        num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2,
        head_dim=128, max_position_embeddings=32768, torch_dtype="bfloat16",
        tie_word_embeddings=True,
    ),
    "Qwen/Qwen2.5-3B-Instruct": dict(
        vocab_size=151936, hidden_size=2048, intermediate_size=11008,
        num_hidden_layers=36, num_attention_heads=16, num_key_value_heads=2,
        head_dim=128, max_position_embeddings=32768, torch_dtype="bfloat16",
        tie_word_embeddings=True,
    ),
    "Qwen/Qwen2.5-7B-Instruct": dict(
        vocab_size=152064, hidden_size=3584, intermediate_size=18944,
        num_hidden_layers=28, num_attention_heads=28, num_key_value_heads=4,
        head_dim=128, max_position_embeddings=131072, torch_dtype="bfloat16",
        tie_word_embeddings=False,
    ),
    "Qwen/Qwen2.5-14B-Instruct": dict(
        vocab_size=152064, hidden_size=5120, intermediate_size=13824,
        num_hidden_layers=48, num_attention_heads=40, num_key_value_heads=8,
        head_dim=128, max_position_embeddings=131072, torch_dtype="bfloat16",
        tie_word_embeddings=False,
    ),
    "meta-llama/Llama-3.2-1B-Instruct": dict(
        vocab_size=128256, hidden_size=2048, intermediate_size=8192,
        num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=8,
        head_dim=64, max_position_embeddings=131072, torch_dtype="bfloat16",
        tie_word_embeddings=True,
    ),
    "meta-llama/Llama-3.2-3B-Instruct": dict(
        vocab_size=128256, hidden_size=3072, intermediate_size=8192,
        num_hidden_layers=28, num_attention_heads=24, num_key_value_heads=8,
        head_dim=128, max_position_embeddings=131072, torch_dtype="bfloat16",
        tie_word_embeddings=True,
    ),
}


def _registry_lookup(name: str, registry: Mapping[str, Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    if name in registry:
        return registry[name]
    short = name.rsplit("/", 1)[-1].lower()
    for key, cfg in registry.items():
        if key.rsplit("/", 1)[-1].lower() == short:
            return cfg
    return None


def resolve_model_config(
    name: str,
    *,
    registry: Mapping[str, Mapping[str, Any]] = KNOWN_MODEL_CONFIGS,
    allow_download: bool = True,
    config_path: Optional[os.PathLike] = None,
) -> ModelConfig:
    """Resolve a model name or local path into a :class:`ModelConfig`.

    Resolution order: explicit ``config_path``, local directory, offline
    registry, then an optional HuggingFace Hub download of ``config.json``.
    """

    if config_path is not None:
        return ModelConfig.from_json(Path(config_path), name=name)
    candidate = Path(name).expanduser()
    if candidate.is_dir():
        return ModelConfig.from_dir(candidate, name=name)
    entry = _registry_lookup(name, registry)
    if entry is not None:
        return ModelConfig.from_hf_dict(name, entry)
    if allow_download:
        try:  # pragma: no cover - network path, exercised on Colab only
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id=name, filename="config.json")
        except Exception as exc:  # noqa: BLE001 - report the real cause
            raise ConfigError(
                f"cannot resolve config for {name!r} (not a local dir, not in the "
                f"offline registry, hub download failed: {exc}); pass --target-config"
            ) from exc
        return ModelConfig.from_json(Path(path), name=name)
    raise ConfigError(
        f"cannot resolve config for {name!r} offline; pass --target-config PATH/config.json"
    )


# ---------------------------------------------------------------------------
# Memory estimation and preflight
# ---------------------------------------------------------------------------


def estimate_model_params(cfg: ModelConfig) -> int:
    """Analytic parameter count (embedding + QKV/O + gated MLP + lm_head)."""

    hidden = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    embed = cfg.vocab_size * hidden
    lm_head = 0 if cfg.tie_word_embeddings else cfg.vocab_size * hidden
    norms = 2 * hidden + 2 * cfg.head_dim  # input/post attention LN + q/k norms
    per_layer = (
        hidden * q_dim  # q_proj
        + 2 * hidden * kv_dim  # k_proj + v_proj
        + q_dim * hidden  # o_proj
        + 3 * hidden * cfg.intermediate_size  # gate/up/down
        + norms
    )
    return int(embed + lm_head + cfg.num_hidden_layers * per_layer)


def estimate_weight_bytes(cfg: ModelConfig, weight_dtype: str) -> int:
    return estimate_model_params(cfg) * dtype_bytes(weight_dtype)


def kv_bytes_per_token(cfg: ModelConfig, kv_dtype: str) -> int:
    # Two tensors (K and V) per layer, GQA-shared across attention heads.
    return (
        2
        * cfg.num_hidden_layers
        * cfg.num_key_value_heads
        * cfg.head_dim
        * dtype_bytes(kv_dtype)
    )


@dataclass(frozen=True)
class MemoryEstimate:
    weight_gib: float
    kv_cache_gib: float
    reserve_gib: float
    total_gib: float
    available_gib: float
    budget_gib: float
    tokens_in_flight: int
    kv_bytes_per_token_target: int
    kv_bytes_per_token_draft: int
    target_params: int
    draft_params: int
    weight_dtype: str
    kv_dtype: str

    @property
    def headroom_gib(self) -> float:
        return self.budget_gib - self.total_gib

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["headroom_gib"] = self.headroom_gib
        return data


def _activation_reserve_gib(batch_size: int, base_gib: float) -> float:
    """Small activation/logits reserve; grows gently with batch size."""

    return base_gib + 0.25 * math.log2(max(batch_size, 1) + 1)


def estimate_memory(
    target: ModelConfig,
    draft: Optional[ModelConfig],
    *,
    weight_dtype: str,
    kv_dtype: Optional[str] = None,
    batch_size: int = 1,
    max_model_len: int = 4096,
    available_gib: float = 14.75,
    gpu_memory_utilization: float = 0.9,
    cuda_graph_reserve_gib: Optional[float] = None,
    activation_reserve_gib: float = 0.5,
    count_draft: bool = True,
) -> MemoryEstimate:
    """Estimate static weights + KV cache + runtime reserve in GiB.

    ``available_gib`` is usable GPU memory; ``budget_gib`` additionally applies
    ``gpu_memory_utilization`` so the check fails safe (vLLM's utilization
    refers to total SKU memory, while ``available_gib`` is already usable).
    """

    weight_dtype = normalize_dtype(weight_dtype)
    kv_dtype = normalize_dtype(kv_dtype or weight_dtype)
    tokens = max(int(batch_size), 1) * max(int(max_model_len), 1)
    target_weights = estimate_weight_bytes(target, weight_dtype)
    target_kv_per_token = kv_bytes_per_token(target, kv_dtype)
    weights = target_weights
    kv = target_kv_per_token * tokens
    draft_params = 0
    draft_kv_per_token = 0
    if draft is not None and count_draft:
        draft_params = estimate_model_params(draft)
        weights += estimate_weight_bytes(draft, weight_dtype)
        draft_kv_per_token = kv_bytes_per_token(draft, kv_dtype)
        kv += draft_kv_per_token * tokens
    if cuda_graph_reserve_gib is None:
        cuda_graph_reserve_gib = 1.5
    reserve = cuda_graph_reserve_gib + _activation_reserve_gib(batch_size, activation_reserve_gib)
    budget = float(available_gib) * float(gpu_memory_utilization)
    return MemoryEstimate(
        weight_gib=weights / GIB,
        kv_cache_gib=kv / GIB,
        reserve_gib=float(reserve),
        total_gib=(weights + kv) / GIB + float(reserve),
        available_gib=float(available_gib),
        budget_gib=budget,
        tokens_in_flight=tokens,
        kv_bytes_per_token_target=target_kv_per_token,
        kv_bytes_per_token_draft=draft_kv_per_token,
        target_params=estimate_model_params(target),
        draft_params=draft_params,
        weight_dtype=weight_dtype,
        kv_dtype=kv_dtype,
    )


@dataclass(frozen=True)
class Check:
    code: str
    status: str  # pass | info | warn | fail
    message: str
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreflightOptions:
    target: ModelConfig
    draft: Optional[ModelConfig] = None
    draft_mode: str = "none"
    gpu: str = "t4"
    available_gib: Optional[float] = None
    dtype: str = "auto"
    kv_cache_dtype: Optional[str] = None
    batch_size: int = 1
    max_model_len: int = 4096
    max_num_seqs: Optional[int] = None
    cudagraph_mode: str = "DEFAULT"
    gpu_memory_utilization: float = 0.9
    num_speculative_tokens: int = 3
    allow_vocab_mismatch: bool = False


@dataclass
class PreflightReport:
    options: PreflightOptions
    gpu: GPUProfile
    weight_dtype: str
    memory: MemoryEstimate
    checks: List[Check] = field(default_factory=list)

    @property
    def failures(self) -> List[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> List[Check]:
        return [c for c in self.checks if c.status == "warn"]

    @property
    def ok(self) -> bool:
        return not self.failures

    def add(self, code: str, status: str, message: str, **detail: Any) -> None:
        self.checks.append(Check(code, status, message, detail))

    def format_text(self) -> str:
        head = (
            f"preflight {self.options.target.name}"
            + (f" + {self.options.draft.name}" if self.options.draft else "")
            + f" [{self.options.draft_mode}] on {self.gpu.label}"
        )
        lines = [head]
        m = self.memory
        fits = "<=" if m.total_gib <= m.budget_gib else ">"
        lines.append(
            "memory: weights {:.2f} + kv {:.2f} + reserve {:.2f} = {:.2f} GiB "
            "{} budget {:.2f} GiB ({:+.2f} GiB headroom, {} tokens in flight)".format(
                m.weight_gib,
                m.kv_cache_gib,
                m.reserve_gib,
                m.total_gib,
                fits,
                m.budget_gib,
                m.headroom_gib,
                m.tokens_in_flight,
            )
        )
        labels = {"pass": "PASS", "info": "INFO", "warn": "WARN", "fail": "FAIL"}
        for check in self.checks:
            lines.append(f"[{labels.get(check.status, check.status.upper())}] {check.code}: {check.message}")
        lines.append("verdict: " + ("OK" if self.ok else "BLOCKED"))
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return dict(
            ok=self.ok,
            target=self.options.target.name,
            draft=self.options.draft.name if self.options.draft else None,
            draft_mode=self.options.draft_mode,
            gpu=self.gpu.key,
            weight_dtype=self.weight_dtype,
            memory=self.memory.to_dict(),
            checks=[asdict(c) for c in self.checks],
        )


def preflight_check(options: PreflightOptions) -> PreflightReport:
    """Run vocabulary, dtype, context-length and memory checks.

    Never imports vLLM, so it is safe on a CPU-only machine.
    """

    if options.draft_mode not in DRAFT_MODES:
        raise ValueError(f"unknown draft mode {options.draft_mode!r}")
    if options.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    profile = gpu_profile(options.gpu, options.available_gib)
    weight_dtype = normalize_dtype(options.dtype)
    if weight_dtype == "auto":
        weight_dtype = normalize_dtype(options.target.torch_dtype)
    if weight_dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported dtype {options.dtype!r}")
    kv_dtype = normalize_dtype(options.kv_cache_dtype or weight_dtype)
    graph_reserve = 1.5 if options.cudagraph_mode.upper() != "NONE" else 0.5
    memory = estimate_memory(
        options.target,
        options.draft,
        weight_dtype=weight_dtype,
        kv_dtype=kv_dtype,
        batch_size=options.batch_size,
        max_model_len=options.max_model_len,
        available_gib=profile.available_gib,
        gpu_memory_utilization=options.gpu_memory_utilization,
        cuda_graph_reserve_gib=graph_reserve,
        count_draft=options.draft_mode in ("draft_model", "eagle"),
    )
    report = PreflightReport(
        options=options, gpu=profile, weight_dtype=weight_dtype, memory=memory
    )

    # 1. dtype support.
    if weight_dtype == "bfloat16" and not profile.supports_bfloat16:
        report.add(
            "dtype_unsupported",
            "fail",
            f"{profile.label} ({profile.compute_capability}) has no native bfloat16; use float16",
            dtype=weight_dtype,
        )
    else:
        report.add("dtype", "pass", f"weight dtype {weight_dtype} supported by {profile.key}")

    # 2. Vocabulary compatibility (the Qwen 151936 vs 152064 trap).
    if options.draft_mode == "draft_model":
        if options.draft is None:
            report.add("draft_model_missing", "fail", "draft_mode=draft_model needs --draft-model")
        elif options.draft.vocab_size != options.target.vocab_size:
            detail = dict(
                target=options.target.name,
                target_vocab=options.target.vocab_size,
                draft=options.draft.name,
                draft_vocab=options.draft.vocab_size,
            )
            message = (
                f"vocab_size mismatch: {options.target.name}={options.target.vocab_size} "
                f"vs {options.draft.name}={options.draft.vocab_size}; "
                "vLLM verify_equal_vocab_size_if_draft_model() rejects this pair"
            )
            report.add(
                "vocab_mismatch",
                "warn" if options.allow_vocab_mismatch else "fail",
                message,
                **detail,
            )
        else:
            report.add(
                "vocab_match",
                "pass",
                f"vocab_size {options.target.vocab_size} matches between target and draft",
            )
    elif options.draft_mode == "eagle":
        report.add("vocab", "info", "EAGLE shares the target vocabulary; no draft-model vocab check")
    else:
        report.add("vocab", "info", f"draft_mode={options.draft_mode}; no separate draft vocabulary")

    # 3. Context length.
    if options.target.max_position_embeddings and options.max_model_len > options.target.max_position_embeddings:
        report.add(
            "context_length",
            "fail",
            f"max_model_len={options.max_model_len} exceeds "
            f"max_position_embeddings={options.target.max_position_embeddings}",
            max_model_len=options.max_model_len,
            max_position_embeddings=options.target.max_position_embeddings,
        )
    else:
        report.add(
            "context_length",
            "pass",
            f"max_model_len={options.max_model_len} within model context "
            f"({options.target.max_position_embeddings or 'unbounded'})",
        )

    # 4. Static weights alone.
    if memory.weight_gib > memory.budget_gib:
        report.add(
            "weights_oom",
            "fail",
            "static weights {:.2f} GiB exceed {:.2f} GiB budget on {}".format(
                memory.weight_gib, memory.budget_gib, profile.key
            ),
            weight_gib=memory.weight_gib,
            budget_gib=memory.budget_gib,
        )
    else:
        report.add(
            "weights",
            "pass",
            "static weights {:.2f} GiB fit in {:.2f} GiB budget".format(
                memory.weight_gib, memory.budget_gib
            ),
        )

    # 5. Weights + KV + reserve.
    if memory.total_gib > memory.budget_gib:
        report.add(
            "oom",
            "fail",
            "weights {:.2f} + kv {:.2f} ({} tokens) + reserve {:.2f} = {:.2f} GiB "
            "> {:.2f} GiB budget on {}".format(
                memory.weight_gib,
                memory.kv_cache_gib,
                memory.tokens_in_flight,
                memory.reserve_gib,
                memory.total_gib,
                memory.budget_gib,
                profile.key,
            ),
            **memory.to_dict(),
        )
    else:
        report.add(
            "memory",
            "pass",
            "weights {:.2f} + kv {:.2f} + reserve {:.2f} = {:.2f} GiB "
            "<= {:.2f} GiB budget (headroom {:.2f} GiB)".format(
                memory.weight_gib,
                memory.kv_cache_gib,
                memory.reserve_gib,
                memory.total_gib,
                memory.budget_gib,
                memory.headroom_gib,
            ),
        )

    # 6. Headroom advisories.
    if memory.headroom_gib < 0.5 and memory.total_gib <= memory.budget_gib:
        report.add(
            "tight_headroom",
            "warn",
            f"only {memory.headroom_gib:.2f} GiB headroom; fragmentation may still OOM",
        )
    if options.gpu_memory_utilization < 0.5:
        report.add(
            "low_memory_utilization",
            "warn",
            f"gpu_memory_utilization={options.gpu_memory_utilization} < 0.5 shrinks KV cache",
        )

    # 7. Benchmark-design advisories.
    if options.cudagraph_mode.upper() == "NONE":
        report.add(
            "cudagraph_none",
            "warn",
            "cudagraph_mode=NONE measures eager scheduling overhead, not production throughput",
        )
    if options.draft is not None and options.draft_mode == "draft_model":
        ratio = memory.draft_params / max(memory.target_params, 1)
        if ratio > 1.0:
            report.add(
                "draft_larger_than_target",
                "warn",
                f"draft/target parameter ratio {ratio:.2f} > 1; speculative decoding will lose",
                ratio=ratio,
            )
        else:
            report.add(
                "draft_ratio",
                "info",
                "draft/target parameter ratio {:.3f} (W_D/W_T)".format(ratio),
                ratio=ratio,
            )
    if options.max_num_seqs is not None and options.max_num_seqs < options.batch_size:
        report.add(
            "max_num_seqs",
            "fail",
            f"max_num_seqs={options.max_num_seqs} < batch_size={options.batch_size}",
        )
    if options.num_speculative_tokens > options.max_model_len:
        report.add(
            "spec_tokens",
            "fail",
            f"num_speculative_tokens={options.num_speculative_tokens} exceeds max_model_len",
        )
    return report


def build_preflight_options(
    target: ModelConfig,
    draft: Optional[ModelConfig],
    *,
    draft_mode: str,
    gpu: str,
    dtype: str,
    batch_size: int,
    max_model_len: int,
    cudagraph_mode: str = "DEFAULT",
    available_gib: Optional[float] = None,
    gpu_memory_utilization: float = 0.9,
    num_speculative_tokens: int = 3,
    max_num_seqs: Optional[int] = None,
    allow_vocab_mismatch: bool = False,
) -> PreflightOptions:
    return PreflightOptions(
        target=target,
        draft=draft,
        draft_mode=draft_mode,
        gpu=gpu,
        available_gib=available_gib,
        dtype=dtype,
        batch_size=batch_size,
        max_model_len=max_model_len,
        cudagraph_mode=cudagraph_mode,
        gpu_memory_utilization=gpu_memory_utilization,
        num_speculative_tokens=num_speculative_tokens,
        max_num_seqs=max_num_seqs,
        allow_vocab_mismatch=allow_vocab_mismatch,
    )


# ---------------------------------------------------------------------------
# Prompt adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchRequest:
    """One benchmark request, independent of the engine."""

    request_id: str
    prompt: Optional[str] = None
    prompt_token_ids: Optional[Tuple[int, ...]] = None
    max_tokens: int = 256
    stop_strings: Tuple[str, ...] = ()
    stop_token_sequences: Tuple[Tuple[int, ...], ...] = ()
    temperature: float = 0.0
    ignore_eos: bool = False
    seed: Optional[int] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def prompt_tokens(self) -> int:
        return len(self.prompt_token_ids or ())

    def engine_prompt(self) -> Any:
        """vLLM accepts either a raw string or ``{"prompt_token_ids": [...]}``."""

        if self.prompt_token_ids:
            return {"prompt_token_ids": list(self.prompt_token_ids)}
        if self.prompt is None:
            raise ValueError(f"{self.request_id}: request has no prompt")
        return self.prompt

    def with_max_tokens(self, max_tokens: int, *, ignore_eos: bool = True) -> "BenchRequest":
        return replace(self, max_tokens=int(max_tokens), ignore_eos=ignore_eos)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        # Token ids are large; keep only hashes and lengths in run logs.
        if self.prompt_token_ids is not None:
            data["prompt_token_ids"] = list(self.prompt_token_ids[:8]) + (["..."] if len(self.prompt_token_ids) > 8 else [])
        return data


def resolve_stop_sequences(
    tokenizer: Any, stop_strings: Sequence[str]
) -> Tuple[Tuple[int, ...], ...]:
    """Tokenize stop strings so Goodput can truncate at the exact stop token."""

    sequences: List[Tuple[int, ...]] = []
    for stop in stop_strings:
        if not stop:
            continue
        try:
            ids = tokenizer.encode(stop, add_special_tokens=False)
        except TypeError:  # pragma: no cover - tokenizers without the kwarg
            ids = tokenizer.encode(stop)
        if ids:
            sequences.append(tuple(int(i) for i in ids))
    return tuple(sequences)


def load_prompt_jsonl(path: os.PathLike) -> List[Dict[str, Any]]:
    """Read externally tokenized prompts (JSONL: ``prompt_token_ids`` or ``prompt``)."""

    rows: List[Dict[str, Any]] = []
    for line_no, line in enumerate(Path(path).read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if "prompt_token_ids" not in row and "prompt" not in row:
            raise ValueError(f"{path}:{line_no}: need prompt_token_ids or prompt")
        rows.append(row)
    return rows


def requests_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str = "prompt_jsonl",
    tokenizer: Any = None,
    limit: Optional[int] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    fixed_output_length: Optional[int] = None,
    request_prefix: str = "req",
) -> List[BenchRequest]:
    """Normalize dataset rows into :class:`BenchRequest` objects.

    Supported modes:

    * ``prompt_jsonl``: rows already contain ``prompt``/``prompt_token_ids``;
      used for exact same-tokenized-prompt HF vs vLLM pairing.
    * ``spec_bench``: rows contain ``prompt`` (multi-turn ``turns`` flattened).
    * ``nq_open``: rows contain ``question``; answers are short and stop-word
      controlled, so stop sequences are resolved and Goodput truncation applies.
    * ``fixed_length``: dataset rows forced to ``fixed_output_length`` tokens
      with ``ignore_eos=True`` for the ``L_crit`` sweep.
    """

    if mode not in INPUT_MODES:
        raise ValueError(f"unknown input mode {mode!r}")
    requests: List[BenchRequest] = []
    selected = list(rows)[: int(limit)] if limit is not None else list(rows)
    for index, row in enumerate(selected):
        rid = str(row.get("request_id") or f"{request_prefix}-{index:04d}")
        prompt_text = row.get("prompt", row.get("question"))
        prompt_ids = row.get("prompt_token_ids")
        if prompt_ids is not None:
            prompt_ids = tuple(int(i) for i in prompt_ids)
        if mode == "spec_bench":
            turns = row.get("turns")
            if turns and not prompt_text:
                prompt_text = "\n\n".join(
                    str(t.get("content", t)) if isinstance(t, Mapping) else str(t) for t in turns
                )
        if mode == "nq_open" and not prompt_text:
            question = row.get("question")
            if question is None:
                raise ValueError(f"{rid}: nq_open row needs question")
            prompt_text = f"Question: {question}\nAnswer:"
        if prompt_text is None and prompt_ids is None:
            raise ValueError(f"{rid}: row has neither prompt nor prompt_token_ids")
        stop_strings: Tuple[str, ...] = tuple(row.get("stop") or ())
        if mode == "nq_open" and not stop_strings:
            stop_strings = NQ_OPEN_STOP_STRINGS
        stop_sequences: Tuple[Tuple[int, ...], ...] = tuple(
            tuple(int(i) for i in seq)
            for seq in (row.get("stop_token_sequences") or ())
        )
        if not stop_sequences and stop_strings and tokenizer is not None:
            stop_sequences = resolve_stop_sequences(tokenizer, stop_strings)
        row_max_tokens = int(row.get("max_tokens") or 256)
        if max_tokens is not None:
            row_max_tokens = int(max_tokens)
        ignore_eos = bool(row.get("ignore_eos", False))
        if fixed_output_length is not None:
            row_max_tokens = int(fixed_output_length)
            ignore_eos = True
        row_temperature = float(row.get("temperature", 0.0))
        if temperature is not None:
            row_temperature = float(temperature)
        requests.append(
            BenchRequest(
                request_id=rid,
                prompt=prompt_text if prompt_ids is None else None,
                prompt_token_ids=prompt_ids,
                max_tokens=row_max_tokens,
                stop_strings=stop_strings,
                stop_token_sequences=stop_sequences,
                temperature=row_temperature,
                ignore_eos=ignore_eos,
                seed=row.get("seed"),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    return requests


def load_dataset_rows(mode: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:  # pragma: no cover - needs network
    """Load Spec-Bench / NQ-Open rows from HuggingFace ``datasets`` (lazy import)."""

    from datasets import load_dataset

    if mode == "nq_open":
        dataset = load_dataset("nq_open", split="validation")
        rows = [dict(question=row["question"]) for row in dataset]
    elif mode == "spec_bench":
        last_error: Optional[Exception] = None
        for repo in ("princeton-nlp/Spec-Bench", "Spec-Bench/Spec-Bench"):
            try:
                dataset = load_dataset(repo, split="train")
                break
            except Exception as exc:  # noqa: BLE001 - try the next mirror
                last_error = exc
        else:
            raise RuntimeError(f"cannot load Spec-Bench: {last_error}")
        rows = []
        for row in dataset:
            row = dict(row)
            rows.append(
                dict(prompt=row.get("prompt") or row.get("question"), turns=row.get("turns"))
            )
    else:
        raise ValueError(f"no HuggingFace loader for input mode {mode!r}")
    return rows[: int(limit)] if limit is not None else rows


# ---------------------------------------------------------------------------
# Goodput: stop-truncated effective tokens
# ---------------------------------------------------------------------------


def first_stop_index(
    token_ids: Sequence[int], stop_sequences: Sequence[Sequence[int]]
) -> Optional[int]:
    """Index of the earliest stop sequence occurrence (inclusive)."""

    best: Optional[int] = None
    for seq in stop_sequences:
        if not seq:
            continue
        width = len(seq)
        for start in range(0, len(token_ids) - width + 1):
            if best is not None and start >= best:
                break
            if tuple(token_ids[start : start + width]) == tuple(seq):
                best = start
                break
    return best


def goodput_tokens(
    token_ids: Sequence[int],
    stop_sequences: Sequence[Sequence[int]] = (),
    *,
    tokenizer: Any = None,
    stop_strings: Sequence[str] = (),
) -> Tuple[int, bool]:
    """Return ``(valid_tokens, stop_hit)`` after truncating at the first stop.

    The plan's NQ-Open artifact counted tokens drafted *past* the stop word;
    Goodput must stop at the first stop token (or stop string in decoded text).
    """

    cut = first_stop_index(token_ids, stop_sequences)
    if cut is not None:
        return cut, True
    if tokenizer is not None and stop_strings:
        try:
            text = tokenizer.decode(list(token_ids), skip_special_tokens=True)
        except TypeError:  # pragma: no cover - minimal tokenizers
            text = tokenizer.decode(list(token_ids))
        best: Optional[int] = None
        for stop in stop_strings:
            if not stop:
                continue
            found = text.find(stop)
            if found != -1 and (best is None or found < best):
                best = found
        if best is not None:
            prefix = text[:best]
            try:
                prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            except TypeError:  # pragma: no cover
                prefix_ids = tokenizer.encode(prefix)
            return min(len(prefix_ids), len(token_ids)), True
    return len(token_ids), False


def aggregate_goodput(records: Iterable["RequestTelemetry"]) -> Dict[str, int]:
    """Sum committed vs stop-truncated tokens, exposing wasted draft tokens."""

    committed = 0
    valid = 0
    stop_hits = 0
    for record in records:
        committed += record.output_tokens
        valid += record.goodput_tokens
        stop_hits += int(record.stop_hit)
    return dict(
        output_tokens=committed,
        goodput_tokens=valid,
        stop_hits=stop_hits,
        discarded_tokens=committed - valid,
    )


# ---------------------------------------------------------------------------
# Per-request telemetry and anomaly detection
# ---------------------------------------------------------------------------


def hash_token_ids(token_ids: Sequence[int]) -> str:
    payload = json.dumps(list(int(i) for i in token_ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass
class RequestTelemetry:
    """Everything measured for one request; written as one JSONL line."""

    request_id: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    goodput_tokens: int = 0
    stop_hit: bool = False
    ttft_ms: Optional[float] = None
    # Tokens delivered by one engine step share a timestamp, so co-delivered
    # tokens contribute 0 ms (same convention as bench.py's metric sampling).
    itl_ms: List[float] = field(default_factory=list)
    e2e_ms: Optional[float] = None
    drafted: int = 0
    accepted: int = 0
    acceptance: Optional[float] = None
    rounds: int = 0
    committed_per_round: List[int] = field(default_factory=list)
    dynamic_gamma: List[int] = field(default_factory=list)
    finish_reason: Optional[str] = None
    output_hash: Optional[str] = None
    prompt_hash: Optional[str] = None
    spec_counts_source: str = "unavailable"
    zero_acceptance: bool = False
    is_straggler: bool = False
    alerts: List[str] = field(default_factory=list)
    error: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnomalyThresholds:
    zero_acceptance: bool = True
    straggler_e2e_factor: float = 3.0
    straggler_min_e2e_ms: float = 1000.0
    low_acceptance_ratio: float = 0.25
    low_acceptance_min_drafted: int = 8
    straggler_itl_factor: float = 3.0
    straggler_min_requests: int = 2


@dataclass(frozen=True)
class Alert:
    kind: str
    severity: str  # critical | warning | info
    request_id: Optional[str]
    message: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile (matches numpy's default)."""

    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(q)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def detect_anomalies(
    records: Sequence[RequestTelemetry],
    thresholds: AnomalyThresholds = AnomalyThresholds(),
) -> List[Alert]:
    """Flag zero-acceptance collapse, low-acceptance outliers and stragglers.

    The old ``bench.py`` averaged a single ``req 0`` with 0% acceptance into the
    batch number; here each such request is reported by id.
    """

    alerts: List[Alert] = []
    for record in records:
        if thresholds.zero_acceptance and record.drafted > 0 and record.accepted == 0:
            alerts.append(
                Alert(
                    "zero_acceptance",
                    "critical",
                    record.request_id,
                    f"{record.request_id}: {record.drafted} drafted / 0 accepted "
                    f"({record.rounds} rounds, e2e {record.e2e_ms or 0:.0f} ms)",
                    dict(drafted=record.drafted, rounds=record.rounds, e2e_ms=record.e2e_ms),
                )
            )
        if record.error:
            alerts.append(
                Alert("request_error", "critical", record.request_id, f"{record.request_id}: {record.error}")
            )

    e2e_values = [r.e2e_ms for r in records if r.e2e_ms is not None]
    if len(records) >= thresholds.straggler_min_requests and e2e_values:
        median_e2e = percentile(e2e_values, 0.5) or 0.0
        limit = max(median_e2e * thresholds.straggler_e2e_factor, thresholds.straggler_min_e2e_ms)
        for record in records:
            if record.e2e_ms is not None and record.e2e_ms >= limit:
                alerts.append(
                    Alert(
                        "straggler",
                        "warning",
                        record.request_id,
                        f"{record.request_id}: e2e {record.e2e_ms:.0f} ms >= {limit:.0f} ms "
                        f"(median {median_e2e:.0f} ms)",
                        dict(e2e_ms=record.e2e_ms, median_e2e_ms=median_e2e, limit_ms=limit),
                    )
                )

    itl_by_request = [(r.request_id, percentile(r.itl_ms, 0.95)) for r in records if r.itl_ms]
    itl_values = [p for _, p in itl_by_request if p is not None]
    if len(itl_values) >= thresholds.straggler_min_requests:
        median_itl = percentile(itl_values, 0.5) or 0.0
        if median_itl > 0:
            for rid, p95 in itl_by_request:
                if p95 is not None and p95 >= median_itl * thresholds.straggler_itl_factor:
                    alerts.append(
                        Alert(
                            "straggler_itl",
                            "warning",
                            rid,
                            f"{rid}: ITL p95 {p95:.1f} ms >= {thresholds.straggler_itl_factor:.1f}x "
                            f"median {median_itl:.1f} ms",
                            dict(itl_p95_ms=p95, median_itl_ms=median_itl),
                        )
                    )

    positive = [r.acceptance for r in records if r.drafted >= thresholds.low_acceptance_min_drafted and r.accepted > 0]
    if positive:
        median_acc = percentile([a for a in positive if a is not None], 0.5) or 0.0
        if median_acc > 0:
            for record in records:
                if (
                    record.drafted >= thresholds.low_acceptance_min_drafted
                    and record.accepted > 0
                    and record.acceptance is not None
                    and record.acceptance < median_acc * thresholds.low_acceptance_ratio
                ):
                    alerts.append(
                        Alert(
                            "low_acceptance",
                            "warning",
                            record.request_id,
                            f"{record.request_id}: acceptance {record.acceptance:.3f} < "
                            f"{thresholds.low_acceptance_ratio:.2f}x median {median_acc:.3f}",
                            dict(acceptance=record.acceptance, median_acceptance=median_acc),
                        )
                    )
    return alerts


def annotate_telemetry(
    records: Sequence[RequestTelemetry],
    thresholds: AnomalyThresholds = AnomalyThresholds(),
) -> List[Alert]:
    """Reset and repopulate per-record ``alerts``/``zero_acceptance`` flags."""

    alerts = detect_anomalies(records, thresholds)
    by_id = {record.request_id: record for record in records}
    for record in records:
        record.alerts = []
        record.zero_acceptance = False
        record.is_straggler = False
    for alert in alerts:
        record = by_id.get(alert.request_id or "")
        if record is None:
            continue
        record.alerts.append(alert.kind)
        if alert.kind == "zero_acceptance":
            record.zero_acceptance = True
        if alert.kind.startswith("straggler"):
            record.is_straggler = True
    return alerts


@dataclass
class BatchResult:
    records: List[RequestTelemetry]
    wall_seconds: float = 0.0

    def summary(self, thresholds: AnomalyThresholds = AnomalyThresholds()) -> "RunSummary":
        return summarize_telemetry(self.records, self.wall_seconds, thresholds)


@dataclass
class RunSummary:
    requests: int
    wall_seconds: float
    output_tokens: int
    goodput_tokens: int
    discarded_tokens: int
    stop_hits: int
    drafted: int
    accepted: int
    acceptance: Optional[float]
    acceptance_excluding_zero_acceptance: Optional[float]
    zero_acceptance_requests: List[str]
    straggler_requests: List[str]
    ttft_ms_p50: Optional[float]
    ttft_ms_p95: Optional[float]
    itl_ms_p50: Optional[float]
    itl_ms_p95: Optional[float]
    e2e_ms_p50: Optional[float]
    e2e_ms_p95: Optional[float]
    goodput_tokens_per_s: Optional[float]
    output_tokens_per_s: Optional[float]
    requests_per_s: Optional[float]
    alerts: List[Alert] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["alerts"] = [alert.to_dict() for alert in self.alerts]
        return data


def summarize_telemetry(
    records: Sequence[RequestTelemetry],
    wall_seconds: float = 0.0,
    thresholds: AnomalyThresholds = AnomalyThresholds(),
) -> RunSummary:
    """Aggregate telemetry without hiding anomalous requests."""

    alerts = annotate_telemetry(records, thresholds)
    goodput = aggregate_goodput(records)
    ttft = [r.ttft_ms for r in records if r.ttft_ms is not None]
    e2e = [r.e2e_ms for r in records if r.e2e_ms is not None]
    itl: List[float] = []
    for record in records:
        itl.extend(record.itl_ms)
    drafted = sum(r.drafted for r in records)
    accepted = sum(r.accepted for r in records)
    zero = [r.request_id for r in records if r.zero_acceptance]
    stragglers = [r.request_id for r in records if r.is_straggler]
    clean_drafted = sum(r.drafted for r in records if not r.zero_acceptance)
    clean_accepted = sum(r.accepted for r in records if not r.zero_acceptance)
    summary = RunSummary(
        requests=len(records),
        wall_seconds=float(wall_seconds),
        output_tokens=goodput["output_tokens"],
        goodput_tokens=goodput["goodput_tokens"],
        discarded_tokens=goodput["discarded_tokens"],
        stop_hits=goodput["stop_hits"],
        drafted=drafted,
        accepted=accepted,
        acceptance=(accepted / drafted) if drafted else None,
        acceptance_excluding_zero_acceptance=(clean_accepted / clean_drafted) if clean_drafted else None,
        zero_acceptance_requests=zero,
        straggler_requests=stragglers,
        ttft_ms_p50=percentile(ttft, 0.5),
        ttft_ms_p95=percentile(ttft, 0.95),
        itl_ms_p50=percentile(itl, 0.5),
        itl_ms_p95=percentile(itl, 0.95),
        e2e_ms_p50=percentile(e2e, 0.5),
        e2e_ms_p95=percentile(e2e, 0.95),
        goodput_tokens_per_s=(goodput["goodput_tokens"] / wall_seconds) if wall_seconds > 0 else None,
        output_tokens_per_s=(goodput["output_tokens"] / wall_seconds) if wall_seconds > 0 else None,
        requests_per_s=(len(records) / wall_seconds) if wall_seconds > 0 else None,
        alerts=alerts,
    )
    return summary


# ---------------------------------------------------------------------------
# Dynamic gamma controller (zero-restart early break)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RequestStateView:
    """Controller-visible state; deliberately free of labels/future tokens."""

    request_id: str
    prompt_tokens: int
    generated_tokens: int
    context_tokens: int
    batch_size: int
    round_index: int

    @property
    def total_tokens(self) -> int:
        return self.context_tokens


@dataclass(frozen=True)
class RoundPlan:
    """One decoding round: propose at most ``gamma`` draft tokens."""

    gamma: int
    max_speculative_tokens: int
    reason: str = ""

    def __post_init__(self) -> None:
        if self.gamma < 0 or self.gamma > self.max_speculative_tokens:
            raise ValueError(
                f"gamma={self.gamma} outside [0, {self.max_speculative_tokens}]"
            )

    @property
    def draft_steps(self) -> int:
        return self.gamma

    def should_break(self, step_index: int, accepted_so_far: int = 0) -> bool:
        """``step_index`` is the 0-based index of the draft token just proposed.

        ``accepted_so_far`` is unused by the positional rule but is part of the
        hook signature so confidence-threshold early break can be layered on
        without touching the vLLM patch again.
        """

        return step_index + 1 >= self.gamma


class PrefixSurvivalEstimator:
    """Position-wise prefix survival ``S_j = P(A >= j)``.

    Uses a Beta-smoothed ratio instead of a single mean acceptance rate, so the
    convex ``mu(gamma) = 1 + sum_j S_j`` is not underestimated when extending to
    ``gamma = 5, 8`` (see plan section 2.1 / Jensen bias).
    """

    def __init__(
        self,
        max_gamma: int = 8,
        *,
        prior_success: float = 0.85,
        prior_weight: float = 2.0,
    ) -> None:
        if max_gamma < 1:
            raise ValueError("max_gamma must be >= 1")
        self.max_gamma = max_gamma
        self.prior_success = float(prior_success)
        self.prior_weight = float(prior_weight)
        self._successes = [0.0] * (max_gamma + 1)
        self._attempts = [0.0] * (max_gamma + 1)
        self.rounds = 0

    def _prior(self, position: int) -> float:
        return self.prior_success ** position

    def survival(self, position: int) -> float:
        if position <= 0:
            return 1.0
        if position > self.max_gamma:
            return 0.0
        successes = self._successes[position]
        attempts = self._attempts[position]
        prior = self._prior(position)
        return (successes + self.prior_weight * prior) / (attempts + self.prior_weight)

    def expected_tokens(self, gamma: int) -> float:
        """``mu(gamma) = 1 + sum_{j=1..gamma} S_j``."""

        gamma = max(0, min(int(gamma), self.max_gamma))
        return 1.0 + sum(self.survival(j) for j in range(1, gamma + 1))

    def observe(self, drafted: int, accepted: int) -> None:
        drafted = max(0, min(int(drafted), self.max_gamma))
        accepted = max(0, min(int(accepted), drafted))
        for position in range(1, drafted + 1):
            self._attempts[position] += 1.0
            if accepted >= position:
                self._successes[position] += 1.0
        self.rounds += 1

    def snapshot(self) -> Dict[str, Any]:
        return dict(
            max_gamma=self.max_gamma,
            rounds=self.rounds,
            survival={j: self.survival(j) for j in range(1, self.max_gamma + 1)},
        )


GammaPolicy = Callable[[RequestStateView, PrefixSurvivalEstimator, "GammaGrid"], int]


@dataclass(frozen=True)
class GammaGrid:
    values: Tuple[int, ...] = GAMMA_GRID
    max_speculative_tokens: int = 8

    def __post_init__(self) -> None:
        values = tuple(sorted({int(v) for v in self.values}))
        if not values:
            raise ValueError("gamma grid must not be empty")
        if values[0] < 0 or values[-1] > self.max_speculative_tokens:
            raise ValueError(
                f"gamma grid {values} must lie in [0, {self.max_speculative_tokens}]"
            )
        object.__setattr__(self, "values", values)

    def clamp(self, gamma: int) -> int:
        return min(max(int(gamma), 0), self.max_speculative_tokens)


def bandwidth_aware_policy(
    state: RequestStateView,
    estimator: PrefixSurvivalEstimator,
    grid: GammaGrid,
    *,
    draft_cost_ratio: float = 0.5,
) -> int:
    """Maximize predicted ``mu(gamma) / (1 + r * gamma)`` over the grid.

    ``r = W_D / W_T`` (draft forward cost relative to one target verify step).
    ``gamma = 0`` is pure AR and is always the fallback when no gamma wins.
    """

    best_gamma = 0
    best_utility = 1.0  # gamma=0 delivers exactly one token at cost one step
    for gamma in grid.values:
        if gamma == 0:
            continue
        expected = estimator.expected_tokens(gamma)
        cost = 1.0 + draft_cost_ratio * gamma
        utility = expected / cost
        if utility > best_utility + 1e-9:
            best_gamma, best_utility = gamma, utility
    return grid.clamp(best_gamma)


class EarlyBreakSession:
    """Drives one request through a fixed-``gamma_max`` engine instance."""

    def __init__(self, controller: Any, request_id: str, prompt_tokens: int = 0, batch_size: int = 1) -> None:
        self.controller = controller
        self.request_id = request_id
        self.prompt_tokens = int(prompt_tokens)
        self.batch_size = int(batch_size)
        self.generated_tokens = 0
        self.round_index = 0
        self.gammas: List[int] = []
        self.finished = False

    def state(self) -> RequestStateView:
        return RequestStateView(
            request_id=self.request_id,
            prompt_tokens=self.prompt_tokens,
            generated_tokens=self.generated_tokens,
            context_tokens=self.prompt_tokens + self.generated_tokens,
            batch_size=self.batch_size,
            round_index=self.round_index,
        )

    def begin_round(self) -> RoundPlan:
        if self.finished:
            raise RuntimeError(f"{self.request_id}: session already finished")
        plan = self.controller.plan_round(self.state())
        self.gammas.append(plan.gamma)
        return plan

    def on_draft_step(self, plan: RoundPlan, step_index: int, accepted_so_far: int = 0) -> bool:
        """Engine hook: return ``True`` to stop drafting and verify immediately."""

        return plan.should_break(step_index, accepted_so_far)

    def finish_round(
        self,
        plan: RoundPlan,
        *,
        drafted: int,
        accepted: int,
        committed: int,
        step_ms: float = 0.0,
    ) -> None:
        self.controller.observe_round(plan, drafted=drafted, accepted=accepted, committed=committed, step_ms=step_ms)
        self.generated_tokens += int(committed)
        self.round_index += 1

    def finish(self) -> None:
        self.finished = True


class StaticGammaController:
    """Standard static-gamma fallback (one engine per gamma)."""

    def __init__(self, gamma: int, max_speculative_tokens: Optional[int] = None) -> None:
        self.gamma = int(gamma)
        self.max_speculative_tokens = int(max_speculative_tokens or max(self.gamma, 1))
        if self.gamma > self.max_speculative_tokens:
            raise ValueError(
                f"static gamma={self.gamma} exceeds max_speculative_tokens={self.max_speculative_tokens}"
            )
        self.restarts = 0
        self.observations: List[Dict[str, Any]] = []

    def begin_request(self, request_id: str, prompt_tokens: int = 0, batch_size: int = 1) -> EarlyBreakSession:
        return EarlyBreakSession(self, request_id, prompt_tokens, batch_size)

    def plan_round(self, state: RequestStateView) -> RoundPlan:
        return RoundPlan(self.gamma, self.max_speculative_tokens, reason="static")

    def observe_round(self, plan: RoundPlan, *, drafted: int, accepted: int, committed: int, step_ms: float = 0.0) -> None:
        self.observations.append(
            dict(gamma=plan.gamma, drafted=drafted, accepted=accepted, committed=committed, step_ms=step_ms)
        )


class DynamicGammaController:
    """Single-instance ``num_speculative_tokens=8`` controller.

    The engine is initialized once with ``max_speculative_tokens`` draft slots;
    every round the controller returns a ``gamma`` from the grid and the draft
    loop breaks after that many proposals.  ``gamma = 0`` skips drafting
    entirely (pure AR), which is what makes the whole
    ``{0, 1, 2, 3, 5, 8}`` ablation fit in one engine lifetime.  ``restarts`` is
    kept at 0 and asserted in tests.
    """

    def __init__(
        self,
        *,
        gamma_grid: Sequence[int] = GAMMA_GRID,
        max_speculative_tokens: int = 8,
        draft_cost_ratio: float = 0.5,
        warmup_tokens: int = 0,
        min_rounds_before_adapt: int = 0,
        estimator: Optional[PrefixSurvivalEstimator] = None,
        policy: Optional[GammaPolicy] = None,
        forced_gamma: Optional[int] = None,
    ) -> None:
        self.grid = GammaGrid(tuple(gamma_grid), max_speculative_tokens)
        self.max_speculative_tokens = int(max_speculative_tokens)
        self.draft_cost_ratio = float(draft_cost_ratio)
        self.warmup_tokens = int(warmup_tokens)
        self.min_rounds_before_adapt = int(min_rounds_before_adapt)
        self.estimator = estimator or PrefixSurvivalEstimator(max_gamma=self.max_speculative_tokens)
        self.policy = policy
        self.forced_gamma = None if forced_gamma is None else self.grid.clamp(forced_gamma)
        self.restarts = 0
        self.observations: List[Dict[str, Any]] = []
        self.selections: List[int] = []

    def begin_request(self, request_id: str, prompt_tokens: int = 0, batch_size: int = 1) -> EarlyBreakSession:
        return EarlyBreakSession(self, request_id, prompt_tokens, batch_size)

    def select_gamma(self, state: RequestStateView) -> Tuple[int, str]:
        if self.forced_gamma is not None:
            return self.forced_gamma, "forced"
        if state.generated_tokens < self.warmup_tokens:
            return 0, "warmup_ar"
        if state.round_index < self.min_rounds_before_adapt:
            return 1, "burn_in"
        policy = self.policy or bandwidth_aware_policy
        if policy is bandwidth_aware_policy:
            gamma = bandwidth_aware_policy(
                state, self.estimator, self.grid, draft_cost_ratio=self.draft_cost_ratio
            )
        else:
            # Custom policies get the full state (batch size, context, round)
            # but no labels or future tokens.
            gamma = policy(state, self.estimator, self.grid)
        return self.grid.clamp(int(gamma)), "policy"

    def plan_round(self, state: RequestStateView) -> RoundPlan:
        gamma, reason = self.select_gamma(state)
        self.selections.append(gamma)
        return RoundPlan(gamma, self.max_speculative_tokens, reason=reason)

    def observe_round(self, plan: RoundPlan, *, drafted: int, accepted: int, committed: int, step_ms: float = 0.0) -> None:
        drafted = int(drafted)
        accepted = int(accepted)
        if drafted > self.max_speculative_tokens:
            raise ValueError(
                f"drafted {drafted} exceeds num_speculative_tokens={self.max_speculative_tokens}"
            )
        self.estimator.observe(drafted, accepted)
        self.observations.append(
            dict(
                gamma=plan.gamma,
                drafted=drafted,
                accepted=accepted,
                committed=int(committed),
                step_ms=float(step_ms),
                reason=plan.reason,
            )
        )

    def snapshot(self) -> Dict[str, Any]:
        return dict(
            grid=list(self.grid.values),
            max_speculative_tokens=self.max_speculative_tokens,
            restarts=self.restarts,
            selections=list(self.selections),
            draft_cost_ratio=self.draft_cost_ratio,
            warmup_tokens=self.warmup_tokens,
            estimator=self.estimator.snapshot(),
        )


def gamma_sweep_plan(grid: Sequence[int] = GAMMA_GRID) -> List[Dict[str, int]]:
    """Rounds of a zero-restart gamma sweep for a driver script."""

    return [dict(gamma=int(gamma), draft_steps=int(gamma)) for gamma in GammaGrid(tuple(grid), 8).values]


VLLM_DRAFT_HOOK_NOTES = """\
vLLM >= 0.15 draft-loop integration (single engine lifetime, zero restarts):

1. Initialize ``LLM(..., speculative_config={"method": "draft_model"|"eagle",
   "num_speculative_tokens": 8})`` once.
2. In the worker draft loop (``vllm/v1/worker/gpu_model_runner.py``,
   ``propose_draft_token_ids`` / ``_propose_draft_token_ids`` and the
   ``DraftModelProposer`` equivalent), obtain the session for the current batch
   entry: ``session = controller.begin_request(request_id, prompt_tokens, B)``.
3. Call ``plan = session.begin_round()`` before drafting.  ``plan.gamma == 0``
   means skip the draft model entirely and run one target step.
4. After each draft token proposal (``step_index`` is 0-based) call
   ``if session.on_draft_step(plan, step_index): break``.
5. After the verify step call ``session.finish_round(plan, drafted=n,
   accepted=a, committed=c, step_ms=dt)`` and end with ``session.finish()``
   when the request completes.

``EarlyBreakSession``/``RoundPlan`` are pure Python so this hook can be tested
offline and patched onto vLLM without recompiling or reloading weights.
"""


# ---------------------------------------------------------------------------
# Atomic JSONL append + resume
# ---------------------------------------------------------------------------


def append_jsonl(path: os.PathLike, record: Mapping[str, Any]) -> None:
    """Append one line with a single ``os.write`` + ``fsync``.

    A crash leaves at most one partial trailing line, which
    :func:`repair_jsonl_tail` trims before the next append.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def repair_jsonl_tail(path: os.PathLike) -> int:
    """Trim a partial trailing line left by a crash; return bytes removed."""

    path = Path(path)
    if not path.exists():
        return 0
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return 0
    cut = data.rfind(b"\n") + 1
    removed = len(data) - cut
    with open(path, "r+b") as handle:
        handle.truncate(cut)
        handle.flush()
        os.fsync(handle.fileno())
    return removed


def read_jsonl(path: os.PathLike, *, tolerate_partial_tail: bool = True) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.splitlines()
    records: List[Dict[str, Any]] = []
    for index, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if tolerate_partial_tail and index == len(lines) - 1:
                break
            raise
        if isinstance(record, dict):
            records.append(record)
    return records


@dataclass
class JsonlStore:
    """Per-request append-only store with run-aware resume."""

    path: Path

    def __post_init__(self) -> None:
        self.path = Path(self.path)

    def append(self, record: Mapping[str, Any]) -> None:
        append_jsonl(self.path, record)

    def append_telemetry(
        self,
        run: "RunSpec",
        request_index: int,
        telemetry: RequestTelemetry,
        *,
        error: Optional[str] = None,
    ) -> None:
        self.append(
            dict(
                record_type="request",
                run_id=run.run_id,
                request_index=int(request_index),
                telemetry=telemetry.to_dict(),
                run=run.to_dict(),
                error=error,
                recorded_at=time.time(),
            )
        )

    def append_summary(self, run: "RunSpec", summary: RunSummary) -> None:
        self.append(
            dict(
                record_type="run_summary",
                run_id=run.run_id,
                summary=summary.to_dict(),
                run=run.to_dict(),
                recorded_at=time.time(),
            )
        )

    def records(self) -> List[Dict[str, Any]]:
        repair_jsonl_tail(self.path)
        return read_jsonl(self.path)

    def completed_indices(self, run_id: str) -> set:
        return {
            int(record["request_index"])
            for record in self.records()
            if record.get("record_type") == "request"
            and record.get("run_id") == run_id
            and record.get("request_index") is not None
            and not record.get("error")
        }

    def completed_keys(self) -> set:
        return {
            (
                record.get("run_id"),
                int(record["request_index"]),
            )
            for record in self.records()
            if record.get("record_type") == "request"
            and record.get("request_index") is not None
            and not record.get("error")
        }


# ---------------------------------------------------------------------------
# Engine layer (vLLM is imported lazily)
# ---------------------------------------------------------------------------


@dataclass
class EngineOptions:
    model: str
    draft_model: Optional[str] = None
    draft_mode: str = "none"
    num_speculative_tokens: int = 8
    cudagraph_mode: str = "DEFAULT"
    dtype: str = "auto"
    max_model_len: int = 4096
    max_num_seqs: int = 8
    gpu_memory_utilization: float = 0.9
    enable_prefix_caching: bool = False
    compilation_mode: Optional[int] = None
    prompt_lookup_max: int = 4
    prompt_lookup_min: int = 1
    seed: int = 0
    enforce_eager: bool = False
    kv_cache_dtype: Optional[str] = None
    extra: Mapping[str, Any] = field(default_factory=dict)


def build_speculative_config(options: EngineOptions) -> Optional[Dict[str, Any]]:
    mode = options.draft_mode
    if mode not in DRAFT_MODES:
        raise ValueError(f"unknown draft mode {mode!r}")
    if mode == "none":
        return None
    if mode == "ngram":
        return dict(
            method="ngram",
            num_speculative_tokens=int(options.num_speculative_tokens),
            prompt_lookup_max=int(options.prompt_lookup_max),
            prompt_lookup_min=int(options.prompt_lookup_min),
        )
    if not options.draft_model:
        raise ValueError(f"draft mode {mode!r} requires --draft-model")
    if mode == "draft_model":
        return dict(
            method="draft_model",
            model=options.draft_model,
            num_speculative_tokens=int(options.num_speculative_tokens),
        )
    return dict(
        method="eagle",
        model=options.draft_model,
        num_speculative_tokens=int(options.num_speculative_tokens),
    )


def build_compilation_config(options: EngineOptions) -> Dict[str, Any]:
    mode = options.cudagraph_mode.upper()
    if mode not in CUDAGRAPH_MODES:
        if mode not in ("FULL_AND_PIECEWISE", "PIECEWISE"):
            raise ValueError(f"unknown cudagraph_mode {options.cudagraph_mode!r}")
        return dict(cudagraph_mode=mode, mode=options.compilation_mode or 3)
    if mode == "NONE":
        return dict(cudagraph_mode="NONE", mode=int(options.compilation_mode or 0))
    return dict(
        cudagraph_mode="FULL_AND_PIECEWISE",
        mode=int(options.compilation_mode if options.compilation_mode is not None else 3),
    )


def build_engine_kwargs(options: EngineOptions) -> Dict[str, Any]:
    """Pure mapping from :class:`EngineOptions` to ``vllm.LLM`` kwargs."""

    if options.draft_mode not in DRAFT_MODES:
        raise ValueError(f"unknown draft mode {options.draft_mode!r}")
    kwargs: Dict[str, Any] = dict(
        model=options.model,
        dtype=normalize_dtype(options.dtype),
        max_model_len=int(options.max_model_len),
        max_num_seqs=int(options.max_num_seqs),
        gpu_memory_utilization=float(options.gpu_memory_utilization),
        enable_prefix_caching=bool(options.enable_prefix_caching),
        enforce_eager=bool(options.enforce_eager),
        seed=int(options.seed),
        disable_log_stats=False,
        compilation_config=build_compilation_config(options),
    )
    if kwargs["dtype"] not in DTYPE_BYTES:
        kwargs["dtype"] = "auto"
    speculative = build_speculative_config(options)
    if speculative is not None:
        kwargs["speculative_config"] = speculative
    if options.kv_cache_dtype:
        kwargs["kv_cache_dtype"] = options.kv_cache_dtype
    kwargs.update(dict(options.extra))
    return kwargs


def create_engine(options: EngineOptions) -> Any:
    """Create a vLLM engine (imports vLLM lazily; never used by preflight)."""

    from vllm import LLM  # noqa: PLC0415 - deliberate lazy import

    return LLM(**build_engine_kwargs(options))


def make_sampling_params(request: BenchRequest) -> Any:
    """Build ``vllm.SamplingParams``; single-token stops are also engine-side."""

    from vllm import SamplingParams  # noqa: PLC0415

    single_stops = [seq[0] for seq in request.stop_token_sequences if len(seq) == 1]
    return SamplingParams(
        temperature=float(request.temperature),
        max_tokens=int(request.max_tokens),
        stop=list(request.stop_strings),
        stop_token_ids=single_stops or None,
        ignore_eos=bool(request.ignore_eos),
        seed=request.seed,
    )


class SpecCounterSampler:
    """Read vLLM spec-decode counters for per-step drafted/accepted deltas."""

    COUNTERS = (
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens",
    )

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def _metrics(self) -> Optional[Sequence[Any]]:
        for candidate in (getattr(self.engine, "llm_engine", None), self.engine):
            getter = getattr(candidate, "get_metrics", None)
            if callable(getter):
                try:
                    return getter()
                except Exception:  # noqa: BLE001 - metrics are best effort
                    continue
        return None

    def snapshot(self) -> Optional[Dict[str, float]]:
        metrics = self._metrics()
        if metrics is None:
            return None
        values: Dict[str, float] = {}
        for metric in metrics:
            name = getattr(metric, "name", None)
            if name in self.COUNTERS:
                value = getattr(metric, "value", None)
                if isinstance(value, (int, float)):
                    values[name] = float(value)
        return values


@dataclass
class _Tracker:
    request: BenchRequest
    arrival: float
    token_ids: List[int] = field(default_factory=list)
    token_times: List[float] = field(default_factory=list)
    committed_per_round: List[int] = field(default_factory=list)
    drafted: int = 0
    accepted: int = 0
    spec_counts_source: str = "unavailable"
    dynamic_gamma: List[int] = field(default_factory=list)
    finish_reason: Optional[str] = None
    error: Optional[str] = None

    def acceptance(self) -> Optional[float]:
        return (self.accepted / self.drafted) if self.drafted else None


class RequestRunner:
    """Step the vLLM engine manually to capture per-request telemetry.

    The engine only needs ``add_request``/``has_unfinished_requests``/``step``,
    so a mock engine can drive the whole offline test-suite.
    """

    def __init__(
        self,
        engine: Any,
        tokenizer: Any = None,
        *,
        sampling_factory: Callable[[BenchRequest], Any] = make_sampling_params,
        clock: Callable[[], float] = time.perf_counter,
        sampler: Optional[SpecCounterSampler] = None,
    ) -> None:
        self.engine = (
            engine.llm_engine
            if hasattr(engine, "llm_engine") and not hasattr(engine, "add_request")
            else engine
        )
        self.tokenizer = tokenizer
        self.sampling_factory = sampling_factory
        self.clock = clock
        self.sampler = sampler if sampler is not None else SpecCounterSampler(engine)

    def _stop_sequences(self, request: BenchRequest) -> Tuple[Tuple[int, ...], ...]:
        if request.stop_token_sequences:
            return request.stop_token_sequences
        if request.stop_strings and self.tokenizer is not None:
            return resolve_stop_sequences(self.tokenizer, request.stop_strings)
        return ()

    def _prompt_tokens(self, request: BenchRequest) -> int:
        if request.prompt_token_ids:
            return len(request.prompt_token_ids)
        if request.prompt is None:
            return 0
        if self.tokenizer is not None:
            try:
                return len(self.tokenizer.encode(request.prompt, add_special_tokens=False))
            except TypeError:  # pragma: no cover
                return len(self.tokenizer.encode(request.prompt))
            except Exception:  # noqa: BLE001
                return 0
        return 0

    @staticmethod
    def _explicit_spec_counts(output: Any) -> Optional[Tuple[int, int]]:
        counts = getattr(output, "spec_counts", None)
        if counts is None:
            counts = getattr(getattr(output, "outputs", [None])[0], "spec_counts", None)
        if counts is None:
            return None
        try:
            drafted, accepted = counts
        except (TypeError, ValueError):
            return None
        return int(drafted), int(accepted)

    def run(
        self,
        requests: Sequence[BenchRequest],
        *,
        gamma_controller: Optional[Any] = None,
    ) -> BatchResult:
        started = self.clock()
        trackers: Dict[str, _Tracker] = {}
        order: List[str] = []
        for request in requests:
            trackers[request.request_id] = _Tracker(request=request, arrival=self.clock())
            order.append(request.request_id)
        for request in requests:
            params = self.sampling_factory(request)
            self.engine.add_request(request.request_id, request.engine_prompt(), params)
        if gamma_controller is not None:
            try:
                self.engine.gamma_controller = gamma_controller
            except Exception:  # noqa: BLE001 - mock engines may be frozen
                pass

        while self.engine.has_unfinished_requests():
            before = self.sampler.snapshot()
            outputs = self.engine.step() or []
            now = self.clock()
            after = self.sampler.snapshot()
            explicit: Dict[str, Tuple[int, int]] = {}
            committed: Dict[str, int] = {}
            finished: List[Any] = []
            for output in outputs:
                tracker = trackers.get(output.request_id)
                if tracker is None:
                    continue
                completion = output.outputs[0]
                ids = list(completion.token_ids)
                new_tokens = len(ids) - len(tracker.token_ids)
                tracker.token_ids = ids
                if new_tokens > 0:
                    tracker.committed_per_round.append(new_tokens)
                    tracker.token_times.extend([now] * new_tokens)
                    committed[output.request_id] = new_tokens
                counts = self._explicit_spec_counts(output)
                if counts is not None:
                    explicit[output.request_id] = counts
                gammas = getattr(output, "gammas", None)
                if gammas:
                    tracker.dynamic_gamma.extend(int(g) for g in gammas)
                if getattr(output, "finished", False):
                    tracker.finish_reason = getattr(completion, "finish_reason", None)
                    finished.append(output)

            if explicit:
                for rid, (drafted, accepted) in explicit.items():
                    tracker = trackers[rid]
                    tracker.drafted += drafted
                    tracker.accepted += accepted
                    tracker.spec_counts_source = "engine_per_request"
            elif before is not None and after is not None and committed:
                draft_delta = after.get(SpecCounterSampler.COUNTERS[0], 0.0) - before.get(
                    SpecCounterSampler.COUNTERS[0], 0.0
                )
                accept_delta = after.get(SpecCounterSampler.COUNTERS[1], 0.0) - before.get(
                    SpecCounterSampler.COUNTERS[1], 0.0
                )
                total_committed = sum(committed.values())
                if total_committed > 0 and (draft_delta > 0 or accept_delta > 0):
                    for rid, count in committed.items():
                        share = count / total_committed
                        trackers[rid].drafted += int(round(draft_delta * share))
                        trackers[rid].accepted += int(round(accept_delta * share))
                        trackers[rid].spec_counts_source = "engine_counters_proportional"

            for output in finished:
                trackers[output.request_id].finish_reason = getattr(
                    output.outputs[0], "finish_reason", None
                )

        wall = self.clock() - started
        records: List[RequestTelemetry] = []
        for rid in order:
            tracker = trackers[rid]
            if not tracker.token_ids and tracker.finish_reason is None:
                tracker.error = "engine produced no output for this request"
            records.append(self._finalize(tracker, tracker.arrival))
        return BatchResult(records=records, wall_seconds=wall)

    def _finalize(self, tracker: _Tracker, arrival: float) -> RequestTelemetry:
        request = tracker.request
        stop_sequences = self._stop_sequences(request)
        valid, stop_hit = goodput_tokens(
            tracker.token_ids,
            stop_sequences,
            tokenizer=self.tokenizer,
            stop_strings=request.stop_strings,
        )
        ttft_ms = (tracker.token_times[0] - arrival) * 1000.0 if tracker.token_times else None
        itl_ms = [
            (later - earlier) * 1000.0
            for earlier, later in zip(tracker.token_times, tracker.token_times[1:])
        ]
        e2e_ms = (tracker.token_times[-1] - arrival) * 1000.0 if tracker.token_times else None
        prompt_ids = list(request.prompt_token_ids or ())
        if not prompt_ids and request.prompt is not None:
            prompt_ids = [0]  # hash the text separately
        return RequestTelemetry(
            request_id=request.request_id,
            prompt_tokens=self._prompt_tokens(request),
            output_tokens=len(tracker.token_ids),
            goodput_tokens=valid,
            stop_hit=stop_hit,
            ttft_ms=ttft_ms,
            itl_ms=itl_ms,
            e2e_ms=e2e_ms,
            drafted=tracker.drafted,
            accepted=tracker.accepted,
            acceptance=tracker.acceptance(),
            rounds=len(tracker.committed_per_round),
            committed_per_round=list(tracker.committed_per_round),
            dynamic_gamma=list(tracker.dynamic_gamma),
            finish_reason=tracker.finish_reason,
            output_hash=hash_token_ids(tracker.token_ids) if tracker.token_ids else None,
            prompt_hash=hashlib.sha256(
                json.dumps(prompt_ids if request.prompt_token_ids else [request.prompt], default=str).encode()
            ).hexdigest(),
            spec_counts_source=tracker.spec_counts_source,
            error=tracker.error or None,
        )


# ---------------------------------------------------------------------------
# Matrix definition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    model: str
    draft_model: Optional[str]
    draft_mode: str
    input_mode: str
    batch_size: int
    temperature: float
    max_tokens: int
    max_model_len: int
    dtype: str
    cudagraph_mode: str
    gamma: Optional[int] = None
    dynamic_gamma: bool = False
    num_speculative_tokens: int = 8
    limit: Optional[int] = None
    fixed_output_length: Optional[int] = None

    @property
    def run_id(self) -> str:
        def slug(value: Any) -> str:
            text = str(value).rsplit("/", 1)[-1].lower()
            return re.sub(r"[^a-z0-9.]+", "-", text).strip("-")

        parts = [
            slug(self.model),
            slug(self.draft_mode),
            slug(self.draft_model or "none"),
            slug(self.input_mode),
            slug(self.dtype),
            "cg-" + slug(self.cudagraph_mode),
            f"b{self.batch_size}",
            f"t{self.temperature:g}",
            f"mt{self.max_tokens}",
            f"ctx{self.max_model_len}",
            f"g{self.gamma}" if not self.dynamic_gamma else f"gdyn{self.num_speculative_tokens}",
        ]
        return "-".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["run_id"] = self.run_id
        return data

    def engine_key(self) -> Tuple[Any, ...]:
        return (
            self.model,
            self.draft_model,
            self.draft_mode,
            self.dtype,
            self.cudagraph_mode,
            self.max_model_len,
            self.num_speculative_tokens if self.dynamic_gamma else self.gamma,
        )


@dataclass
class MatrixConfig:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    draft_model: Optional[str] = "Qwen/Qwen2.5-0.5B-Instruct"
    draft_mode: str = "draft_model"
    input_mode: str = "spec_bench"
    batches: Sequence[int] = (1,)
    temperatures: Sequence[float] = (0.0,)
    max_tokens: int = 256
    max_model_len: int = 4096
    dtypes: Sequence[str] = ("float16",)
    cudagraph_modes: Sequence[str] = ("DEFAULT",)
    gammas: Optional[Sequence[int]] = None
    dynamic_gamma: bool = False
    num_speculative_tokens: int = 8
    fixed_output_lengths: Optional[Sequence[int]] = None
    limit: Optional[int] = None


def build_matrix(config: MatrixConfig) -> List[RunSpec]:
    """Cross product of the requested axes, deduplicated and deterministic."""

    if config.draft_mode not in DRAFT_MODES:
        raise ValueError(f"unknown draft mode {config.draft_mode!r}")
    if config.input_mode not in INPUT_MODES:
        raise ValueError(f"unknown input mode {config.input_mode!r}")
    if config.draft_mode != "none" and not config.draft_model:
        raise ValueError(f"draft mode {config.draft_mode!r} requires draft_model")
    gammas: Sequence[int]
    if config.dynamic_gamma:
        gammas = (None,)  # type: ignore[assignment]
    elif config.gammas:
        gammas = tuple(int(g) for g in config.gammas)
    elif config.draft_mode == "none":
        gammas = (0,)
    else:
        gammas = (3,)
    lengths: Sequence[Optional[int]]
    if config.fixed_output_lengths:
        lengths = tuple(int(length) for length in config.fixed_output_lengths)
    elif config.input_mode == "fixed_length":
        raise ValueError("input_mode=fixed_length needs fixed_output_lengths")
    else:
        lengths = (None,)

    specs: List[RunSpec] = []
    seen = set()
    for batch in config.batches:
        if int(batch) < 1:
            raise ValueError("batch sizes must be >= 1")
        for temperature in config.temperatures:
            for dtype in config.dtypes:
                for cudagraph in config.cudagraph_modes:
                    for length in lengths:
                        for gamma in gammas:
                            spec = RunSpec(
                                model=config.model,
                                draft_model=config.draft_model if config.draft_mode != "none" else None,
                                draft_mode=config.draft_mode,
                                input_mode=config.input_mode,
                                batch_size=int(batch),
                                temperature=float(temperature),
                                max_tokens=int(length if length is not None else config.max_tokens),
                                max_model_len=int(config.max_model_len),
                                dtype=dtype,
                                cudagraph_mode=cudagraph,
                                gamma=None if config.dynamic_gamma else int(gamma or 0),
                                dynamic_gamma=bool(config.dynamic_gamma),
                                num_speculative_tokens=int(config.num_speculative_tokens),
                                limit=config.limit,
                                fixed_output_length=length,
                            )
                            if spec.run_id in seen:
                                continue
                            seen.add(spec.run_id)
                            specs.append(spec)
    return specs


# ---------------------------------------------------------------------------
# Matrix execution
# ---------------------------------------------------------------------------


def _chunks(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _resolve_inputs(
    run: RunSpec,
    *,
    tokenizer: Any,
    prompt_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[BenchRequest]:
    if run.input_mode in ("prompt_jsonl", "fixed_length"):
        rows = list(prompt_rows or ())
        if not rows:
            raise ValueError(f"{run.input_mode} needs --prompt-jsonl rows")
        base_mode = "prompt_jsonl"
    else:
        rows = list(load_dataset_rows(run.input_mode, run.limit))
        base_mode = run.input_mode
    return requests_from_rows(
        rows,
        mode=base_mode,
        tokenizer=tokenizer,
        limit=run.limit,
        max_tokens=None if run.fixed_output_length is not None else run.max_tokens,
        temperature=run.temperature,
        fixed_output_length=run.fixed_output_length,
        request_prefix=f"{run.run_id}",
    )


def _engine_options_for(run: RunSpec, args: argparse.Namespace) -> EngineOptions:
    gamma = run.num_speculative_tokens if run.dynamic_gamma else int(run.gamma or 0)
    return EngineOptions(
        model=run.model,
        draft_model=run.draft_model,
        draft_mode=run.draft_mode,
        num_speculative_tokens=max(gamma, 1),
        cudagraph_mode=run.cudagraph_mode,
        dtype=run.dtype,
        max_model_len=run.max_model_len,
        max_num_seqs=max(int(run.batch_size), int(getattr(args, "max_num_seqs", 0) or 0), 1),
        gpu_memory_utilization=float(getattr(args, "gpu_memory_utilization", 0.9)),
        enable_prefix_caching=bool(getattr(args, "enable_prefix_caching", False)),
        compilation_mode=getattr(args, "compilation_mode", None),
        prompt_lookup_max=int(getattr(args, "prompt_lookup_max", 4)),
        prompt_lookup_min=int(getattr(args, "prompt_lookup_min", 1)),
        kv_cache_dtype=getattr(args, "kv_cache_dtype", None),
    )


def _preflight_for_run(
    run: RunSpec,
    args: argparse.Namespace,
    configs: Mapping[str, ModelConfig],
) -> PreflightReport:
    draft = configs.get(run.draft_model or "") if run.draft_mode != "none" else None
    options = build_preflight_options(
        configs[run.model],
        draft,
        draft_mode=run.draft_mode,
        gpu=args.gpu,
        dtype=run.dtype,
        batch_size=run.batch_size,
        max_model_len=run.max_model_len,
        cudagraph_mode=run.cudagraph_mode,
        available_gib=getattr(args, "available_memory_gib", None),
        gpu_memory_utilization=float(getattr(args, "gpu_memory_utilization", 0.9)),
        num_speculative_tokens=run.num_speculative_tokens if run.dynamic_gamma else int(run.gamma or 0),
        max_num_seqs=None,
        allow_vocab_mismatch=bool(getattr(args, "allow_vocab_mismatch", False)),
    )
    return preflight_check(options)


def execute_matrix(
    specs: Sequence[RunSpec],
    args: argparse.Namespace,
    *,
    store: Optional[JsonlStore] = None,
    resume: bool = True,
    engine_factory: Callable[[EngineOptions], Any] = create_engine,
    runner_factory: Optional[Callable[[Any, Any], RequestRunner]] = None,
    prompt_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the matrix, appending one JSONL record per request.

    Runs sharing an engine signature reuse one engine instance, which keeps the
    ``batch`` x ``temperature`` x ``L`` sweep cheap.  Failing preflight runs are
    logged and skipped instead of crashing the whole matrix.
    """

    store = store or JsonlStore(Path(getattr(args, "output", "runs/vllm-matrix/requests.jsonl")))
    configs: Dict[str, ModelConfig] = {}
    draft_name = getattr(args, "draft_model", None)
    for name in {spec.model for spec in specs} | {spec.draft_model for spec in specs if spec.draft_model}:
        if name:
            configs[name] = resolve_model_config(
                name,
                allow_download=not bool(getattr(args, "offline_configs", False)),
                config_path=(
                    getattr(args, "draft_config", None)
                    if draft_name and name == draft_name
                    else getattr(args, "target_config", None)
                ),
            )
    results: Dict[str, Any] = {}
    engine_cache: Dict[Tuple[Any, ...], Any] = {}
    max_batch_by_key: Dict[Tuple[Any, ...], int] = {}
    for run in specs:
        key = run.engine_key()
        max_batch_by_key[key] = max(max_batch_by_key.get(key, 0), int(run.batch_size))
    for run in specs:
        report = _preflight_for_run(run, args, configs)
        if not report.ok:
            print(report.format_text(), file=sys.stderr)
            print(f"SKIP {run.run_id}: preflight blocked", file=sys.stderr)
            results[run.run_id] = dict(status="preflight_blocked", failures=[asdict(c) for c in report.failures])
            store.append(
                dict(record_type="preflight", run_id=run.run_id, run=run.to_dict(), report=report.to_dict())
            )
            continue
        completed = store.completed_indices(run.run_id) if resume else set()
        if resume and run.input_mode in ("prompt_jsonl", "fixed_length"):
            available = list(prompt_rows or ())
            total_requests = len(available[: run.limit] if run.limit is not None else available)
            if total_requests and len(completed) >= total_requests:
                results[run.run_id] = dict(status="resumed", requests=total_requests)
                continue
        key = run.engine_key()
        if key not in engine_cache:
            if engine_cache:
                # Runs are grouped by engine_key(); release prior GPU engine before loading the next.
                engine_cache.clear()
                import gc  # noqa: PLC0415

                gc.collect()
                if "torch" in sys.modules:
                    _torch = sys.modules["torch"]
                    if getattr(_torch, "cuda", None) and _torch.cuda.is_available():
                        _torch.cuda.empty_cache()
            engine_options = _engine_options_for(run, args)
            # Runs with the same signature share one engine; size its scheduler
            # for the largest batch this matrix will feed it.
            engine_options.max_num_seqs = max(
                engine_options.max_num_seqs, max_batch_by_key.get(key, run.batch_size)
            )
            engine = engine_factory(engine_options)
            tokenizer = None
            getter = getattr(engine, "get_tokenizer", None)
            if callable(getter):
                try:
                    tokenizer = getter()
                except Exception:  # noqa: BLE001 - non-fatal
                    tokenizer = None
            engine_cache[key] = (engine, tokenizer, engine_options)
        engine, tokenizer, engine_options = engine_cache[key]
        request_rows = None
        if run.input_mode in ("prompt_jsonl", "fixed_length"):
            request_rows = prompt_rows
        requests = _resolve_inputs(run, tokenizer=tokenizer, prompt_rows=request_rows)
        runner_factory = runner_factory or (lambda eng, tok: RequestRunner(eng, tok))
        runner = runner_factory(engine, tokenizer)
        controller: Optional[Any]
        if run.dynamic_gamma:
            controller = DynamicGammaController(
                max_speculative_tokens=run.num_speculative_tokens,
                warmup_tokens=int(getattr(args, "warmup_tokens", 0)),
                draft_cost_ratio=float(getattr(args, "draft_cost_ratio", 0.5)),
            )
        elif run.draft_mode == "none":
            controller = StaticGammaController(0)
        else:
            controller = StaticGammaController(int(run.gamma or 0), run.num_speculative_tokens)
        run_requests = list(requests)
        all_records: List[RequestTelemetry] = []
        wall_seconds = 0.0
        for start in range(0, len(run_requests), run.batch_size):
            indices = list(range(start, min(start + run.batch_size, len(run_requests))))
            chunk = run_requests[start : indices[-1] + 1]
            if all(index in completed for index in indices):
                continue
            batch_result = runner.run(chunk, gamma_controller=controller)
            all_records.extend(batch_result.records)
            wall_seconds += batch_result.wall_seconds
            summary = batch_result.summary()
            by_id = {record.request_id: record for record in batch_result.records}
            for index, request in zip(indices, chunk):
                record = by_id.get(request.request_id)
                if record is None or index in completed:
                    continue
                store.append_telemetry(run, index, record)
            print(
                f"{run.run_id}: batch {len(chunk)} goodput "
                f"{summary.goodput_tokens_per_s or 0:.2f} tok/s "
                f"acceptance {summary.acceptance if summary.acceptance is None else round(summary.acceptance, 3)} "
                f"alerts {[a.kind for a in summary.alerts]}",
                file=sys.stderr,
            )
        total = summarize_telemetry(all_records, wall_seconds)
        store.append_summary(run, total)
        results[run.run_id] = dict(status="ok", summary=total.to_dict())
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="vLLM v2 benchmark matrix with preflight, Goodput and dynamic gamma",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    model = parser.add_argument_group("models")
    model.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    model.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    model.add_argument("--draft-mode", choices=DRAFT_MODES, default="draft_model")
    model.add_argument("--target-config", help="local config.json for the target model")
    model.add_argument("--draft-config", help="local config.json for the draft model")
    model.add_argument("--num-speculative-tokens", type=int, default=8)
    model.add_argument("--gamma", type=int, nargs="+", help="static gamma values, e.g. 0 1 3 5 8")
    model.add_argument("--dynamic-gamma", action="store_true", help="one engine, dynamic gamma grid")
    model.add_argument("--warmup-tokens", type=int, default=0, help="Delayed Speculation Gate warmup")
    model.add_argument("--draft-cost-ratio", type=float, default=0.5, help="W_D/W_T for gamma selection")
    model.add_argument("--prompt-lookup-max", type=int, default=4)
    model.add_argument("--prompt-lookup-min", type=int, default=1)

    matrix = parser.add_argument_group("matrix")
    matrix.add_argument("--batch", type=int, nargs="+", default=[1])
    matrix.add_argument("--temperature", type=float, nargs="+", default=[0.0])
    matrix.add_argument("--max-tokens", type=int, default=256)
    matrix.add_argument("--max-model-len", type=int, default=4096)
    matrix.add_argument("--dtype", nargs="+", default=["auto"], help="bfloat16 / float16 / auto")
    matrix.add_argument("--kv-cache-dtype")
    matrix.add_argument("--cudagraph-mode", nargs="+", default=["DEFAULT"])
    matrix.add_argument("--fixed-output-lengths", type=int, nargs="+")
    matrix.add_argument("--input", dest="input_mode", choices=INPUT_MODES, default="spec_bench")
    matrix.add_argument("--prompt-jsonl", help="externally tokenized prompts (one JSON object per line)")
    matrix.add_argument("--limit", type=int, help="max prompts per run")
    matrix.add_argument("--compilation-mode", type=int)
    matrix.add_argument("--max-num-seqs", type=int)

    preflight = parser.add_argument_group("preflight / hardware")
    preflight.add_argument("--gpu", choices=sorted(GPU_PROFILES), default="t4")
    preflight.add_argument("--available-memory-gib", type=float)
    preflight.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    preflight.add_argument("--allow-vocab-mismatch", action="store_true")
    preflight.add_argument("--preflight-only", action="store_true", help="check compatibility and exit")
    preflight.add_argument("--print-matrix", action="store_true", help="print planned runs and exit")
    preflight.add_argument(
        "--print-draft-hook",
        action="store_true",
        help="print the vLLM early-break integration notes and exit",
    )
    preflight.add_argument("--offline-configs", action="store_true", help="never hit the HF hub")

    output = parser.add_argument_group("output")
    output.add_argument("--output", default="runs/vllm-matrix/requests.jsonl")
    output.add_argument("--no-resume", action="store_true")
    output.add_argument("--enable-prefix-caching", action="store_true")
    return parser.parse_args(argv)


def _matrix_config(args: argparse.Namespace) -> MatrixConfig:
    return MatrixConfig(
        model=args.model,
        draft_model=args.draft_model,
        draft_mode=args.draft_mode,
        input_mode=args.input_mode,
        batches=tuple(args.batch),
        temperatures=tuple(args.temperature),
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        dtypes=tuple(args.dtype),
        cudagraph_modes=tuple(args.cudagraph_mode),
        gammas=tuple(args.gamma) if args.gamma else None,
        dynamic_gamma=bool(args.dynamic_gamma),
        num_speculative_tokens=args.num_speculative_tokens,
        fixed_output_lengths=tuple(args.fixed_output_lengths) if args.fixed_output_lengths else None,
        limit=args.limit,
    )


def _preflight_matrix(specs: Sequence[RunSpec], args: argparse.Namespace) -> int:
    target = resolve_model_config(
        args.model,
        allow_download=not args.offline_configs,
        config_path=args.target_config,
    )
    draft = None
    if args.draft_mode != "none" and args.draft_model:
        draft = resolve_model_config(
            args.draft_model,
            allow_download=not args.offline_configs,
            config_path=args.draft_config,
        )
    configs = {args.model: target}
    if draft is not None:
        configs[args.draft_model] = draft
    seen = set()
    blocked = 0
    for run in specs:
        key = (run.dtype, run.batch_size, run.max_model_len, run.cudagraph_mode)
        if key in seen:
            continue
        seen.add(key)
        report = _preflight_for_run(run, args, configs)
        print(report.format_text())
        print()
        if not report.ok:
            blocked += 1
    if blocked:
        print(f"preflight: {blocked}/{len(seen)} configurations blocked", file=sys.stderr)
        return 2
    print(f"preflight: {len(seen)} configurations OK (0 CCU, no weights loaded)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        specs = build_matrix(_matrix_config(args))
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if args.print_draft_hook:
        print(VLLM_DRAFT_HOOK_NOTES)
        return 0
    if args.print_matrix:
        print(json.dumps([spec.to_dict() for spec in specs], indent=2))
        return 0
    if args.preflight_only:
        return _preflight_matrix(specs, args)
    prompt_rows: Optional[Sequence[Mapping[str, Any]]] = None
    if args.input_mode in ("prompt_jsonl", "fixed_length"):
        if not args.prompt_jsonl:
            raise SystemExit(f"--input {args.input_mode} requires --prompt-jsonl")
        prompt_rows = load_prompt_jsonl(args.prompt_jsonl)
    store = JsonlStore(Path(args.output))
    results = execute_matrix(
        specs,
        args,
        store=store,
        resume=not args.no_resume,
        prompt_rows=prompt_rows,
    )
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 0 hardware profiler: streaming bandwidth, skinny-GEMM F_eff(M), KV reads, tau_launch.

The analytical model in ``docs/research-plan.md`` (section 2.2) needs four
*measured* quantities per device instead of nominal peaks:

``BW_eff``
    Effective streaming memory bandwidth.  Reported twice on purpose, because
    the two conventions differ by 2x and must never be mixed up:

    * ``read_write_GB_s`` -- a ``copy_`` moves ``bytes`` in **and** ``bytes``
      out, so throughput is ``2 * bytes / s`` (this is what
      ``code/bandwidth.py`` and ``code/t4_clock_probe.py`` report);
    * ``read_only_GB_s`` -- a reduction reads ``bytes`` once and writes almost
      nothing, so throughput is ``bytes / s``.

``F_eff(M)``
    Effective compute for the skinny decode-step GEMMs ``M in {1..128}``,
    measured on the real hidden/intermediate/vocab dimensions of
    Qwen2.5-1.5B/3B/7B and Llama-3.2-3B, including Tensor-Core wave
    quantization and launch overhead.  The nominal peak is only used to report
    an efficiency ratio, never to predict the knee.

``KV read bandwidth``
    Streaming read floor of a whole-model KV cache plus the per-layer
    ``scaled_dot_product_attention`` cost for context lengths 512..8192, so
    ``T_Attn`` in section 2.2 has a measured denominator.

``tau_launch``
    Minimum kernel launch / synchronisation fixed cost of the device queue.

Backends
    ``cuda``    -- real GPU measurements (Colab T4 / L4 / A100).
    ``cpu``     -- real measurements on CPU (slow but shape-faithful; the local
                   M4 MacBook fallback used for unit tests).
    ``dry_run`` -- no measurement at all and **torch is never imported**.  The
                   emitted JSON has the identical schema with null metrics, so
                   schema/CLI tests run on any machine.

Usage (never needs a GPU for the dry run)::

    python code/profile_hardware.py --backend dry-run --json
    python code/profile_hardware.py --backend auto --out results/v2_paper/hardware_profile.json

Standard library + torch only.  No network access, no Colab VM required.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

SCHEMA_VERSION = "1.0"

M_VALUES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
CONTEXT_VALUES: tuple[int, ...] = (512, 2048, 4096, 8192)

# Real published configs (hidden / intermediate / heads / kv-heads / head_dim /
# layers / vocab).  Vocab sizes matter: Qwen2.5 0.5B-3B use 151936 while 7B/14B
# use 152064, and Llama-3.2 uses 128256.
MODEL_SHAPES: dict[str, dict[str, Any]] = {
    "qwen2.5-1.5b-instruct": {
        "family": "qwen2.5",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_hidden_layers": 28,
        "vocab_size": 151936,
    },
    "qwen2.5-3b-instruct": {
        "family": "qwen2.5",
        "hidden_size": 2048,
        "intermediate_size": 11008,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_hidden_layers": 36,
        "vocab_size": 151936,
    },
    "qwen2.5-7b-instruct": {
        "family": "qwen2.5",
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_hidden_layers": 28,
        "vocab_size": 152064,
    },
    "llama-3.2-3b-instruct": {
        "family": "llama",
        "hidden_size": 3072,
        "intermediate_size": 8192,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 28,
        "vocab_size": 128256,
    },
}

# Nominal dense tensor-core peaks in TFLOPS.  Used only for the efficiency
# ratio F_eff(M) / peak -- never to predict the compute knee.
PEAK_TFLOPS: dict[str, dict[str, float | None]] = {
    "T4": {"float16": 65.0, "bfloat16": None},
    "L4": {"float16": 121.0, "bfloat16": 121.0},
    "A100": {"float16": 312.0, "bfloat16": 312.0},
    "H100": {"float16": 989.0, "bfloat16": 989.0},
    "V100": {"float16": 125.0, "bfloat16": None},
    "CPU": {"float16": None, "bfloat16": None},
}

SKU_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("A100", ("A100",)),
    ("H100", ("H100",)),
    ("L4", ("L4",)),
    ("T4", ("T4",)),
    ("V100", ("V100",)),
)

PRECISION_ATTR = {
    "float16": "float16",
    "bfloat16": "bfloat16",
}

DEFAULT_MODELS: tuple[str, ...] = tuple(MODEL_SHAPES)
DEFAULT_PRECISIONS: tuple[str, ...] = ("float16", "bfloat16")

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


class SchemaError(ValueError):
    """Payload does not match the profiler schema."""


class UnsupportedBackend(RuntimeError):
    """Requested backend is not usable on this machine."""


# --------------------------------------------------------------------------- #
# torch is optional so that the dry-run schema path works on any interpreter.
# --------------------------------------------------------------------------- #
def _load_torch() -> Any:
    try:  # pragma: no cover - trivial
        import torch  # type: ignore
    except Exception:  # pragma: no cover - depends on environment
        return None
    return torch


torch = _load_torch()


def _now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _smi(*args: str) -> str | None:
    if not _has_executable("nvidia-smi"):
        return None
    try:
        return subprocess.check_output(
            ["nvidia-smi", *args], text=True, timeout=20, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _has_executable(name: str) -> bool:
    for path in os.environ.get("PATH", "").split(os.pathsep):
        candidate = os.path.join(path, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return True
    return False


def _detect_sku(name: str | None) -> str:
    if not name:
        return "CPU"
    upper = name.upper()
    for sku, hints in SKU_HINTS:
        if any(hint in upper for hint in hints):
            return sku
    return "UNKNOWN"


def _cpu_brand() -> str | None:
    uname = platform.machine()
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=10
            ).strip()
        except Exception:
            return uname
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            return uname
    return uname


def _system_ram_gib() -> float | None:
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return round(page * pages / _GIB, 2)
    except (ValueError, OSError, AttributeError):
        return None


# --------------------------------------------------------------------------- #
# Plan construction (pure: no torch, used by --dry-run and by the docs)
# --------------------------------------------------------------------------- #
def linear_shapes(shape: dict[str, Any]) -> tuple[tuple[str, int, int], ...]:
    """Decode-step linear GEMMs ``(label, K, N)`` for one token of one model.

    Includes ``lm_head`` explicitly: section 2.2 warns that ignoring it favours
    small draft models (it is ~27.6% of Qwen2.5-0.5B weights).
    """

    hidden = shape["hidden_size"]
    inter = shape["intermediate_size"]
    vocab = shape["vocab_size"]
    qkv_out = (
        shape["num_attention_heads"] + 2 * shape["num_key_value_heads"]
    ) * shape["head_dim"]
    attn_out = shape["num_attention_heads"] * shape["head_dim"]
    return (
        ("qkv_proj", hidden, qkv_out),
        ("o_proj", attn_out, hidden),
        ("gate_up_proj", hidden, 2 * inter),
        ("down_proj", inter, hidden),
        ("lm_head", hidden, vocab),
    )


def kv_cache_bytes(shape: dict[str, Any], context: int, element_size: int) -> int:
    """Full-model KV cache traffic for one decode step at ``context`` tokens."""

    elems = 2 * shape["num_key_value_heads"] * shape["head_dim"] * context
    return elems * shape["num_hidden_layers"] * element_size


def build_plan(
    models: Sequence[str] = DEFAULT_MODELS,
    precisions: Sequence[str] = DEFAULT_PRECISIONS,
    m_values: Sequence[int] = M_VALUES,
    contexts: Sequence[int] = CONTEXT_VALUES,
    element_bytes: int = 2,
) -> dict[str, Any]:
    """Everything the profiler intends to measure, with FLOP/byte budgets."""

    plan: dict[str, Any] = {
        "M_values": [int(m) for m in m_values],
        "contexts": [int(t) for t in contexts],
        "precisions": list(precisions),
        "element_bytes": element_bytes,
        "models": {},
    }
    for name in models:
        shape = _require_model(name)
        shapes = {
            label: {"K": int(k), "N": int(n)}
            for label, k, n in linear_shapes(shape)
        }
        plan["models"][name] = {
            "shape": dict(shape),
            "linear_shapes": shapes,
            "gemm_flops": {
                str(m): {
                    label: 2 * int(m) * spec["K"] * spec["N"]
                    for label, spec in shapes.items()
                }
                for m in m_values
            },
            "kv_cache_mib": {
                str(t): round(kv_cache_bytes(shape, int(t), element_bytes) / _MIB, 3)
                for t in contexts
            },
        }
    return plan


def _require_model(name: str) -> dict[str, Any]:
    key = name.strip().lower()
    if key not in MODEL_SHAPES:
        raise KeyError(
            f"unknown model shape {name!r}; known: {', '.join(sorted(MODEL_SHAPES))}"
        )
    return MODEL_SHAPES[key]


# --------------------------------------------------------------------------- #
# Timing helpers
# --------------------------------------------------------------------------- #
class Timer:
    """CUDA-event timer on GPU, ``perf_counter`` on CPU."""

    def __init__(self, backend: str) -> None:
        self.backend = backend
        self._events: list[Any] = []

    def start(self) -> None:
        if self.backend == "cuda":
            torch.cuda.synchronize()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            self._events = [begin, end]
        else:
            self._t0 = time.perf_counter()

    def stop(self) -> float:
        if self.backend == "cuda":
            begin, end = self._events
            end.record()
            end.synchronize()
            return begin.elapsed_time(end) / 1000.0
        return time.perf_counter() - self._t0


def _bench(fn: Callable[[], Any], timer: Timer, trials: int, inner: int,
           warmup: int = 1) -> float:
    """Best-of-``trials`` seconds per call.  ``inner`` amortises launch cost."""

    for _ in range(max(0, warmup)):
        fn()
    if timer.backend == "cuda":
        torch.cuda.synchronize()
    best = math.inf
    trials = max(1, int(trials))
    inner = max(1, int(inner))
    for _ in range(trials):
        timer.start()
        for _ in range(inner):
            fn()
        elapsed = timer.stop()
        if elapsed > 0:
            best = min(best, elapsed / inner)
    return best if best < math.inf else float("nan")


def _gbs(num_bytes: int, seconds: float) -> float | None:
    if not seconds or seconds <= 0 or math.isnan(seconds):
        return None
    return round(num_bytes / seconds / 1e9, 3)


def _round(value: float | None, digits: int = 3) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def environment(backend: str, device: str | None) -> dict[str, Any]:
    env: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "backend": backend,
        "device": device,
        "torch_version": None,
        "cuda_version": None,
        "cudnn_version": None,
        "gpu": None,
        "cpu": {
            "brand": _cpu_brand(),
            "logical_cores": os.cpu_count(),
            "system_ram_gib": _system_ram_gib(),
        },
    }
    if backend == "dry_run" or torch is None:
        return env

    env["torch_version"] = getattr(torch.__version__, "strip", lambda: None)()
    cuda_version = getattr(torch.version, "cuda", None)
    env["cuda_version"] = cuda_version
    cudnn_version = getattr(torch.backends.cudnn, "version", lambda: None)()
    env["cudnn_version"] = cudnn_version

    if backend == "cuda":
        index = 0
        if device and ":" in device:
            index = int(device.split(":", 1)[1])
        props = torch.cuda.get_device_properties(index)
        name = torch.cuda.get_device_name(index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        driver = _smi("--query-gpu=driver_version", "--format=csv,noheader")
        clocks = _smi(
            "--query-gpu=clocks.mem,clocks.sm", "--format=csv,noheader,nounits"
        )
        mem_mhz = sm_mhz = None
        if clocks:
            parts = [p.strip() for p in clocks.split(",")]
            if len(parts) >= 2:
                mem_mhz = _to_float(parts[0])
                sm_mhz = _to_float(parts[1])
        bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        env["gpu"] = {
            "name": name,
            "sku": _detect_sku(name),
            "total_vram_mib": round(total_bytes / _MIB, 1),
            "available_vram_mib": round(free_bytes / _MIB, 1),
            "driver_version": driver,
            "torch_reports_cuda_version": cuda_version,
            "multi_processor_count": props.multi_processor_count,
            "bf16_supported": bf16,
            "fp16_supported": True,
            "clock_mem_mhz": mem_mhz,
            "clock_sm_mhz": sm_mhz,
        }
    return env


def _to_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _peak_tflops(env: dict[str, Any], precision: str) -> float | None:
    gpu = env.get("gpu") or {}
    sku = gpu.get("sku") or ("CPU" if env["backend"] == "cpu" else "UNKNOWN")
    return (PEAK_TFLOPS.get(sku) or {}).get(precision)


# --------------------------------------------------------------------------- #
# Measurement 1: streaming bandwidth
# --------------------------------------------------------------------------- #
def measure_streaming_bandwidth(
    backend: str,
    dtype: Any,
    element_size: int,
    buffer_mib: Sequence[int],
    trials: int,
    inner: int,
    timer: Timer,
    device: str,
) -> dict[str, Any]:
    """``BW_eff`` with the read+write and one-direction conventions separated."""

    samples: list[dict[str, Any]] = []
    best_rw = best_read = best_write = None
    for mib in buffer_mib:
        numel = int(mib * _MIB // element_size)
        if numel <= 0:
            continue
        source = torch.ones(numel, dtype=dtype, device=device)
        target = torch.empty_like(source)
        copy_fn = functools.partial(target.copy_, source)
        read_fn = functools.partial(source.sum, dtype=torch.float32)
        write_fn = functools.partial(target.fill_, 0.5)
        copy_s = _bench(copy_fn, timer, trials, inner)
        read_s = _bench(read_fn, timer, trials, inner)
        write_s = _bench(write_fn, timer, trials, inner)
        payload = numel * element_size
        sample = {
            "buffer_mib": int(mib),
            "elements": numel,
            "payload_mib": round(payload / _MIB, 1),
            "copy_rw_GB_s": _gbs(2 * payload, copy_s),
            "copy_read_only_GB_s": _gbs(payload, copy_s),
            "read_only_GB_s": _gbs(payload, read_s),
            "write_only_GB_s": _gbs(payload, write_s),
        }
        samples.append(sample)
        best_rw = _max(best_rw, sample["copy_rw_GB_s"])
        best_read = _max(best_read, sample["read_only_GB_s"])
        best_write = _max(best_write, sample["write_only_GB_s"])
        del source, target
        _release(backend)

    return {
        "definition": {
            "read_write_GB_s": (
                "copy_ throughput as 2*bytes/time: bytes read from DRAM plus "
                "bytes written back. Same convention as code/bandwidth.py."
            ),
            "read_only_GB_s": (
                "unidirectional read throughput as bytes/time: reduction over "
                "an in-place tensor. Do not compare against read_write_GB_s."
            ),
            "bw_eff_GB_s": (
                "effective streaming bandwidth used by the roofline model; "
                "equals read_write_GB_s (weight-streaming decode reads each "
                "weight once and writes only activations)."
            ),
        },
        "dtype": str(dtype),
        "samples": samples,
        "read_write_GB_s": best_rw,
        "read_only_GB_s": best_read,
        "write_only_GB_s": best_write,
        "bw_eff_GB_s": best_rw,
        # Alias kept so downstream code can use the plan's rw_GB_s naming.
        "rw_GB_s": best_rw,
        "note": (
            "Use copy_read_only_GB_s when a single-direction figure is needed."
            if backend == "cuda"
            else (
                "cpu backend: half-precision reductions are not vectorised, so "
                "read_only_GB_s underestimates DRAM read bandwidth; prefer the "
                "memcpy-derived copy_read_only_GB_s."
            )
        ),
    }


def _max(current: float | None, candidate: float | None) -> float | None:
    if candidate is None:
        return current
    if current is None:
        return candidate
    return max(current, candidate)


def _release(backend: str) -> None:
    if backend == "cuda" and torch is not None:
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Measurement 2: skinny-GEMM F_eff(M)
# --------------------------------------------------------------------------- #
def measure_gemm_curve(
    backend: str,
    precision: str,
    models: Sequence[str],
    m_values: Sequence[int],
    trials: int,
    inner: int,
    flop_budget: float | None,
    errors: list[str],
    device: str,
) -> dict[str, Any]:
    dtype = getattr(torch, PRECISION_ATTR[precision])
    element_size = torch.tensor([], dtype=dtype).element_size()
    result: dict[str, Any] = {"dtype": str(dtype), "models": {}}
    for name in models:
        shape = _require_model(name)
        models_out: dict[str, Any] = {
            "hidden_size": shape["hidden_size"],
            "intermediate_size": shape["intermediate_size"],
            "vocab_size": shape["vocab_size"],
            "per_shape": {},
            "F_eff_tflops": {},
            "unmeasured": {},
        }
        for m in m_values:
            per_token: dict[str, Any] = {}
            total_flops = 0.0
            total_seconds = 0.0
            skip_reason: str | None = None
            for label, k, n in linear_shapes(shape):
                flops = 2 * m * k * n
                entry: dict[str, Any] = {"K": k, "N": n, "flops": flops}
                if flop_budget is not None and flops > flop_budget:
                    entry["skipped"] = "flop_budget"
                    skip_reason = "flop_budget"
                    per_token[label] = entry
                    continue
                try:
                    sec = _measure_single_gemm(
                        m, k, n, dtype, element_size, trials, inner, device, timer_for(backend)
                    )
                except Exception as exc:  # e.g. CUDA OOM on a 40GB-limited shape
                    entry["skipped"] = f"error:{type(exc).__name__}"
                    skip_reason = "error"
                    errors.append(f"gemm {name} {precision} M={m} {label}: {exc}")
                    per_token[label] = entry
                    _release(backend)
                    continue
                total_flops += flops
                total_seconds += sec
                entry["seconds"] = sec
                entry["tflops"] = _round(flops / sec / 1e12) if sec > 0 else None
                per_token[label] = entry
            models_out["per_shape"][str(m)] = per_token
            if total_seconds > 0 and total_flops > 0:
                models_out["F_eff_tflops"][str(m)] = _round(total_flops / total_seconds / 1e12)
            else:
                models_out["F_eff_tflops"][str(m)] = None
                models_out["unmeasured"][str(m)] = skip_reason or "no_measurement"
            _release(backend)
        result["models"][name] = models_out
    return result


_timers: dict[str, Timer] = {}


def timer_for(backend: str) -> Timer:
    if backend not in _timers:
        _timers[backend] = Timer(backend)
    return _timers[backend]


def _measure_single_gemm(
    m: int,
    k: int,
    n: int,
    dtype: Any,
    element_size: int,
    trials: int,
    inner: int,
    device: str,
    timer: Timer,
) -> float:
    activations = torch.randn(m, k, dtype=dtype, device=device)
    weight = torch.randn(k, n, dtype=dtype, device=device)
    try:
        return _bench(functools.partial(torch.matmul, activations, weight),
                      timer, trials, inner)
    finally:
        del activations, weight


#: The four decoder *block* GEMMs.  ``lm_head`` is deliberately excluded: the
#: calibrated cost model times it from its own measured wall clock, so applying a
#: curve that already contains ``lm_head`` seconds to *every* block would charge
#: the head once per layer.
BLOCK_OPERATORS: tuple[str, ...] = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


def block_only_f_eff(entry: dict[str, Any]) -> dict[str, Any]:
    """``F_eff`` recomputed from the raw per-operator timings, blocks only.

    ``entry["F_eff_tflops"]["M"]`` is ``sum(flops) / sum(seconds)`` over the four
    block GEMMs *and* ``lm_head`` in one serial pass, which is exactly what
    :func:`linear_shapes` measures.  On the L4 at ``M = 1`` that aggregate is
    ~0.249 TFLOPS while the four blocks alone sustain ~0.315 TFLOPS, because the
    vocab projection is one long skinny GEMM that dominates the timing.

    Both numbers are legitimate but not interchangeable, so this recomputes the
    block-only value (and the head's share of the aggregate time) from
    ``per_shape`` for every model and every measured ``M``, and reports the
    ratio.  Nothing is guessed from ``F_eff_tflops`` itself.
    """
    out: dict[str, Any] = {}
    for name, model in entry.get("models", {}).items():
        blocks: dict[str, Any] = {}
        for m_key, per_op in (model.get("per_shape") or {}).items():
            block_flops = 0.0
            block_seconds = 0.0
            head_seconds = 0.0
            head_flops = 0.0
            complete = True
            for label in BLOCK_OPERATORS:
                op = per_op.get(label) or {}
                if op.get("seconds") is None:
                    complete = False
                    continue
                block_flops += float(op.get("flops") or 0.0)
                block_seconds += float(op["seconds"])
            head = per_op.get("lm_head") or {}
            if head.get("seconds") is not None:
                head_seconds = float(head["seconds"])
                head_flops = float(head.get("flops") or 0.0)
            else:
                complete = False
            aggregate = model.get("F_eff_tflops", {}).get(m_key)
            if not complete or block_seconds <= 0.0:
                blocks[m_key] = {
                    "block_seconds": block_seconds or None,
                    "measured": False,
                    "reason": "one or more operators skipped (flop_budget/error)",
                    "aggregate_F_eff_tflops": aggregate,
                }
                continue
            total_seconds = block_seconds + head_seconds
            blocks[m_key] = {
                "measured": True,
                "block_seconds": block_seconds,
                "lm_head_seconds": head_seconds,
                "lm_head_share_of_aggregate_time": (
                    head_seconds / total_seconds if total_seconds else None),
                "block_F_eff_tflops": _round(block_flops / block_seconds / 1e12),
                "aggregate_F_eff_tflops": aggregate,
                "block_over_aggregate": (
                    _round(block_seconds / total_seconds, 4)
                    if total_seconds else None),
                "block_over_head": (
                    _round(block_seconds / head_seconds, 3) if head_seconds else None),
            }
        out[name] = blocks
    return {
        "definition": {
            "aggregate_F_eff_tflops": (
                "sum(qkv,o,gate_up,down,lm_head) FLOPs / sum(seconds): the "
                "profiled quantity, i.e. one full block pass + one lm_head"),
            "block_F_eff_tflops": (
                "sum(qkv,o,gate_up,down) FLOPs / sum(seconds): the efficiency the "
                "calibrated cost model applies to every transformer block"),
        },
        "applied_by_cost_model": (
            "block_F_eff is the correct denominator for T_linear when lm_head is "
            "timed separately; aggregate_F_eff is what validate_payload checks"),
        "note": (
            "The two differ because lm_head is a single tall-skinny GEMM whose "
            "serial seconds dominate the aggregate at small M; using the aggregate "
            "for the blocks would make the whole depth, not just the head, pay the "
            "head's inefficiency."),
        "models": out,
    }


def add_efficiency(
    gemm: dict[str, Any], env: dict[str, Any]
) -> dict[str, Any]:
    peak = _peak_tflops(env, gemm["precision"])
    gemm["peak_tflops"] = peak
    for entry in gemm["models"].values():
        entry["efficiency"] = {
            key: (_round(value / peak, 4) if value is not None and peak else None)
            for key, value in entry["F_eff_tflops"].items()
        }
    # Recomputed once, from the raw per-operator timings that this call just
    # populated, so the reported block-only efficiency cannot drift from them.
    gemm["block_only_f_eff"] = block_only_f_eff(gemm)
    return gemm


# --------------------------------------------------------------------------- #
# Measurement 3: attention KV reads
# --------------------------------------------------------------------------- #
def measure_attention_kv(
    backend: str,
    precision: str,
    models: Sequence[str],
    contexts: Sequence[int],
    trials: int,
    inner: int,
    kv_budget_bytes: int,
    errors: list[str],
    device: str,
) -> dict[str, Any]:
    dtype = getattr(torch, PRECISION_ATTR[precision])
    element_size = torch.tensor([], dtype=dtype).element_size()
    out: dict[str, Any] = {"dtype": str(dtype), "contexts": [int(t) for t in contexts],
                           "models": {}}
    for name in models:
        shape = _require_model(name)
        heads = shape["num_attention_heads"]
        kv_heads = shape["num_key_value_heads"]
        head_dim = shape["head_dim"]
        group = max(1, heads // kv_heads)
        points: dict[str, Any] = {}
        for t in contexts:
            model_bytes = kv_cache_bytes(shape, t, element_size)
            one_layer_bytes = 2 * kv_heads * head_dim * t * element_size
            point: dict[str, Any] = {
                "kv_cache_mib": round(model_bytes / _MIB, 1),
                "kv_cache_one_layer_kib": round(one_layer_bytes / 1024, 1),
                "kv_read_GB_s": None,
                "attn_ms_per_layer": None,
                "attn_kv_GB_s": None,
                "attn_ms_full_cache_extrapolated": None,
                "gqa_mode": None,
                "skipped": None,
            }
            if model_bytes > kv_budget_bytes:
                point["skipped"] = "kv_budget"
                points[str(t)] = point
                continue
            timer = timer_for(backend)
            # (a) streaming read floor over a whole-model KV cache
            try:
                flat = torch.ones(model_bytes // element_size, dtype=dtype, device=device)
                read_fn = functools.partial(torch.sum, flat, dtype=torch.float32)
                read_s = _bench(read_fn, timer, trials, inner)
                point["kv_read_GB_s"] = _gbs(model_bytes, read_s)
                del flat
                _release(backend)
            except Exception as exc:
                errors.append(f"kv read {name} {precision} t={t}: {exc}")
                _release(backend)
            # (b) real per-layer decode attention (q_len = 1) with GQA
            try:
                query = torch.randn(1, heads, 1, head_dim, dtype=dtype, device=device)
                key = torch.randn(1, kv_heads, t, head_dim, dtype=dtype, device=device)
                value = torch.randn(1, kv_heads, t, head_dim, dtype=dtype, device=device)
                fn, mode = _sdpa_fn(query, key, value, group, dtype, device)
                attn_s = _bench(fn, timer, trials, inner)
                point["gqa_mode"] = mode
                point["attn_ms_per_layer"] = _round(attn_s * 1e3)
                point["attn_kv_GB_s"] = _gbs(one_layer_bytes, attn_s)
                point["attn_ms_full_cache_extrapolated"] = _round(
                    attn_s * 1e3 * shape["num_hidden_layers"]
                )
                del query, key, value
                _release(backend)
            except Exception as exc:
                errors.append(f"attn {name} {precision} t={t}: {exc}")
                _release(backend)
            points[str(t)] = point
        out["models"][name] = {
            "num_hidden_layers": shape["num_hidden_layers"],
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "points": points,
        }
    return out


def _sdpa_fn(query: Any, key: Any, value: Any, group: int, dtype: Any,
             device: str) -> tuple[Callable[[], Any], str]:
    """Prefer native GQA; fall back to expanded KV heads when unavailable."""

    functional = torch.nn.functional
    try:
        functional.scaled_dot_product_attention(query, key, value, enable_gqa=True)
        return (lambda: functional.scaled_dot_product_attention(
            query, key, value, enable_gqa=True)), "enable_gqa"
    except (TypeError, RuntimeError):
        pass
    expanded_k = key.repeat_interleave(group, dim=1)
    expanded_v = value.repeat_interleave(group, dim=1)
    return (lambda: functional.scaled_dot_product_attention(
        query, expanded_k, expanded_v)), "repeat_kv"


# --------------------------------------------------------------------------- #
# Measurement 4: launch overhead
# --------------------------------------------------------------------------- #
def measure_launch_overhead(
    backend: str, precision: str, trials: int, launches: int
) -> dict[str, Any]:
    dtype = getattr(torch, PRECISION_ATTR[precision])
    device = "cuda" if backend == "cuda" else "cpu"
    tiny = torch.zeros(64, dtype=dtype, device=device)
    timer = Timer(backend)
    queue_s = _bench(functools.partial(tiny.add_, 1), timer, trials, launches,
                     warmup=launches)
    out: dict[str, Any] = {
        "tau_launch_us": None if math.isnan(queue_s) else _round(queue_s * 1e6, 2),
        "sync_us": None,
        "launch_plus_sync_us": None,
        "launches_per_measure": int(launches),
        "backend": backend,
        "note": (
            "tau_launch_us is the queue-side per-kernel dispatch cost measured "
            "with inner-loop amortisation; launch_plus_sync_us is the "
            "launch+wait round trip that dominates serial decode loops."
        ),
    }
    if backend == "cuda":
        def sync_only() -> None:
            torch.cuda.synchronize()

        sync_s = _bench(sync_only, Timer("cpu"), trials, launches, warmup=1)

        def launch_and_sync() -> None:
            tiny.add_(1)
            torch.cuda.synchronize()

        round_s = _bench(launch_and_sync, Timer("cpu"), trials, max(1, launches // 4),
                         warmup=1)
        out["sync_us"] = _round(sync_s * 1e6, 2)
        out["launch_plus_sync_us"] = _round(round_s * 1e6, 2)
    else:
        def launch_and_sync() -> None:
            tiny.add_(1)
            _ = tiny[0].item()

        round_s = _bench(launch_and_sync, Timer("cpu"), trials, max(1, launches // 4),
                         warmup=4)
        out["launch_plus_sync_us"] = _round(round_s * 1e6, 2)
        out["note"] = (
            "CPU backend: tau_launch_us is interpreter/opcode dispatch cost per "
            "elementwise call, not a GPU queue cost."
        )
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def resolve_backend(requested: str) -> str:
    requested = (requested or "auto").strip().lower().replace("-", "_")
    if requested == "dry_run":
        return "dry_run"
    if requested == "cuda":
        if torch is None or not torch.cuda.is_available():
            raise UnsupportedBackend("--backend cuda requested but CUDA is unavailable")
        return "cuda"
    if requested == "cpu":
        if torch is None:
            raise UnsupportedBackend("--backend cpu requested but torch is not installed")
        return "cpu"
    if requested != "auto":
        raise UnsupportedBackend(f"unknown backend {requested!r}")
    if torch is None:
        return "dry_run"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def available_precisions(backend: str) -> tuple[str, ...]:
    if backend == "dry_run" or torch is None:
        return ("float16",)
    precisions: list[str] = ["float16"]
    if backend == "cuda":
        if getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            precisions.append("bfloat16")
    elif hasattr(torch, "bfloat16"):
        precisions.append("bfloat16")
    return tuple(precisions)


def profile(
    backend: str = "auto",
    models: Sequence[str] = DEFAULT_MODELS,
    precisions: Sequence[str] | None = None,
    m_values: Sequence[int] = M_VALUES,
    contexts: Sequence[int] = CONTEXT_VALUES,
    buffer_mib: Sequence[int] = (64, 256),
    trials: int | None = None,
    inner: int | None = None,
    flop_budget: float | None = None,
    kv_budget_bytes: int | None = None,
    launches: int = 200,
    tag: str | None = None,
    device: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the full Stage 0 profile and return the JSON-ready payload."""

    resolved = resolve_backend(backend)
    say = progress or (lambda _msg: None)
    models = tuple(models)
    for name in models:
        _require_model(name)
    m_values = tuple(sorted({int(m) for m in m_values}))
    contexts = tuple(sorted({int(t) for t in contexts}))

    if precisions is None:
        precisions = available_precisions(resolved)
    precisions = tuple(precisions)
    for precision in precisions:
        if precision not in PRECISION_ATTR:
            raise UnsupportedBackend(
                f"unknown precision {precision!r}; use float16 or bfloat16"
            )
    if resolved == "cuda" and "bfloat16" in precisions and not getattr(
        torch.cuda, "is_bf16_supported", lambda: False
    )():
        raise UnsupportedBackend(
            "bfloat16 requested but this GPU does not support it (T4 is FP16-only); "
            "drop it from --precisions"
        )

    if resolved == "cuda" and device is None:
        device = "cuda:0"
    elif resolved == "cpu":
        device = "cpu"

    if trials is None:
        trials = 5 if resolved == "cuda" else 2
    if inner is None:
        inner = 3 if resolved == "cuda" else 1
    if flop_budget is None and resolved == "cpu":
        flop_budget = 2e9
    if kv_budget_bytes is None:
        kv_budget_bytes = 512 * _MIB if resolved == "cpu" else 2 * _GIB

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": _now_utc(),
        "backend": resolved,
        "measured": resolved != "dry_run",
        "device": device if resolved != "dry_run" else None,
        "tag": tag,
        "knobs": {
            "models": list(models),
            "precisions": list(precisions),
            "M_values": list(m_values),
            "contexts": list(contexts),
            "buffer_mib": [int(b) for b in buffer_mib],
            "trials": int(trials),
            "inner": int(inner),
            "flop_budget": flop_budget,
            "kv_budget_bytes": int(kv_budget_bytes),
            "launches": int(launches),
        },
        "plan": build_plan(models, precisions, m_values, contexts),
        "environment": environment(resolved, device),
        "streaming_bandwidth": None,
        "gemm": None,
        "attention_kv": None,
        "launch_overhead": None,
        "peak_allocated_mib": None,
        "errors": [],
        "notes": [],
    }
    errors: list[str] = payload["errors"]

    if resolved == "dry_run":
        payload["streaming_bandwidth"] = _null_streaming()
        payload["gemm"] = {
            "M_values": list(m_values),
            "precisions": [_null_gemm(p, models, m_values) for p in precisions],
            "note": "dry_run: shapes and FLOP budgets only, no kernels executed.",
        }
        payload["attention_kv"] = _null_attention(models, contexts)
        payload["launch_overhead"] = {
            "tau_launch_us": None,
            "sync_us": None,
            "launch_plus_sync_us": None,
            "launches_per_measure": int(launches),
            "backend": resolved,
            "note": "dry_run: not measured.",
        }
        payload["notes"].append(
            "dry_run backend: torch is never imported; all metrics are null by design."
        )
        return payload

    payload["plan"]["element_bytes"] = torch.tensor(
        [], dtype=getattr(torch, PRECISION_ATTR[precisions[0]])
    ).element_size()

    primary = getattr(torch, PRECISION_ATTR[precisions[0]])
    element_size = torch.tensor([], dtype=primary).element_size()
    say(f"[profile] backend={resolved} device={device} precisions={precisions}")
    say("[profile] streaming bandwidth ...")
    payload["streaming_bandwidth"] = measure_streaming_bandwidth(
        resolved, primary, element_size, buffer_mib, trials, inner,
        timer_for(resolved), device,
    )

    gemm_entries: list[dict[str, Any]] = []
    for precision in precisions:
        say(f"[profile] F_eff(M) for {precision} ...")
        entry = measure_gemm_curve(
            resolved, precision, models, m_values, trials, inner, flop_budget,
            errors, device,
        )
        entry = add_efficiency(dict(entry, precision=precision), payload["environment"])
        gemm_entries.append(entry)
    payload["gemm"] = {
        "M_values": list(m_values),
        "precisions": gemm_entries,
        "note": (
            "F_eff(M) is the FLOPs-weighted effective throughput of the "
            "decode-step linear GEMMs (qkv/o/gate_up/down/lm_head) executed "
            "serially; it already contains wave quantization and launch cost. "
            "peak_tflops is nominal and only used for the efficiency ratio."
        ),
    }

    say("[profile] attention KV reads ...")
    payload["attention_kv"] = measure_attention_kv(
        resolved, precisions[0], models, contexts, trials, inner,
        int(kv_budget_bytes), errors, device,
    )

    say("[profile] launch overhead ...")
    payload["launch_overhead"] = measure_launch_overhead(
        resolved, precisions[0], trials, launches
    )

    if resolved == "cuda" and torch is not None:
        payload["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / _MIB, 1)

    payload["notes"].append(
        "bw_eff_GB_s uses the read+write (copy) convention; compare T_Linear "
        "denominators against bw_eff_GB_s, never against read_only_GB_s."
    )
    return payload


def _null_streaming() -> dict[str, Any]:
    return {
        "definition": {
            "read_write_GB_s": "dry_run placeholder",
            "read_only_GB_s": "dry_run placeholder",
            "bw_eff_GB_s": "dry_run placeholder",
            "rw_GB_s": "alias of read_write_GB_s (dry_run placeholder)",
        },
        "dtype": None,
        "samples": [],
        "read_write_GB_s": None,
        "read_only_GB_s": None,
        "write_only_GB_s": None,
        "bw_eff_GB_s": None,
        "rw_GB_s": None,
    }


def _null_gemm(precision: str, models: Iterable[str], m_values: Sequence[int]) -> dict[str, Any]:
    models_out: dict[str, Any] = {}
    for name in models:
        shape = _require_model(name)
        models_out[name] = {
            "hidden_size": shape["hidden_size"],
            "intermediate_size": shape["intermediate_size"],
            "vocab_size": shape["vocab_size"],
            "peak_tflops": None,
            "efficiency": {str(m): None for m in m_values},
            "per_shape": {str(m): {} for m in m_values},
            "F_eff_tflops": {str(m): None for m in m_values},
        }
    return {
        "precision": precision,
        "dtype": None,
        "peak_tflops": None,
        "models": models_out,
    }


def _null_attention(models: Iterable[str], contexts: Sequence[int]) -> dict[str, Any]:
    models_out: dict[str, Any] = {}
    for name in models:
        shape = _require_model(name)
        models_out[name] = {
            "num_hidden_layers": shape["num_hidden_layers"],
            "num_attention_heads": shape["num_attention_heads"],
            "num_key_value_heads": shape["num_key_value_heads"],
            "head_dim": shape["head_dim"],
            "points": {
                str(t): {
                    "kv_cache_mib": round(
                        kv_cache_bytes(shape, t, 2) / _MIB, 1
                    ),
                    "kv_cache_one_layer_kib": None,
                    "kv_read_GB_s": None,
                    "attn_ms_per_layer": None,
                    "attn_kv_GB_s": None,
                    "attn_ms_full_cache_extrapolated": None,
                    "gqa_mode": None,
                    "skipped": "dry_run",
                }
                for t in contexts
            },
        }
    return {"dtype": None, "contexts": [int(t) for t in contexts], "models": models_out}


# --------------------------------------------------------------------------- #
# Schema validation (also used by tests and by downstream consumers)
# --------------------------------------------------------------------------- #
_TOP_LEVEL = (
    "schema_version",
    "generated_utc",
    "backend",
    "measured",
    "environment",
    "streaming_bandwidth",
    "gemm",
    "attention_kv",
    "launch_overhead",
    "errors",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SchemaError(message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_positive(value: Any) -> bool:
    return _is_number(value) and value > 0


def validate_payload(payload: dict[str, Any], require_measurements: bool = False) -> None:
    """Raise :class:`SchemaError` when ``payload`` violates the profiler schema."""

    _require(isinstance(payload, dict), "payload must be a dict")
    for key in _TOP_LEVEL:
        _require(key in payload, f"missing top-level key {key!r}")
    _require(payload["schema_version"] == SCHEMA_VERSION,
             f"schema_version must be {SCHEMA_VERSION!r}")
    _require(payload["backend"] in {"cuda", "cpu", "dry_run"},
             f"bad backend {payload['backend']!r}")
    _require(isinstance(payload["measured"], bool), "measured must be a bool")
    _require(payload["measured"] is (payload["backend"] != "dry_run"),
             "measured must be False for dry_run and True otherwise")
    _require(isinstance(payload["errors"], list), "errors must be a list")

    env = payload["environment"]
    _require(isinstance(env, dict), "environment must be a dict")
    for key in ("hostname", "platform", "python", "backend"):
        _require(isinstance(env.get(key), str) and env[key], f"environment.{key} must be str")
    if payload["backend"] == "cuda":
        gpu = env.get("gpu")
        _require(isinstance(gpu, dict), "environment.gpu must be a dict on cuda")
        for key in ("name", "sku", "total_vram_mib", "available_vram_mib",
                    "driver_version", "bf16_supported"):
            _require(key in gpu, f"environment.gpu.{key} missing")
        _require(isinstance(gpu["bf16_supported"], bool), "gpu.bf16_supported must be bool")
        _require(_is_positive(gpu["total_vram_mib"]), "gpu.total_vram_mib must be positive")
        _require(_is_positive(gpu["available_vram_mib"]), "gpu.available_vram_mib must be positive")

    bw = payload["streaming_bandwidth"]
    _require(isinstance(bw, dict), "streaming_bandwidth must be a dict")
    _require(isinstance(bw.get("definition"), dict), "streaming_bandwidth.definition missing")
    for key in ("read_write_GB_s", "read_only_GB_s", "bw_eff_GB_s"):
        _require(key in bw["definition"], f"streaming_bandwidth.definition.{key} missing")
    for key in ("read_write_GB_s", "read_only_GB_s", "bw_eff_GB_s", "rw_GB_s"):
        _require(bw.get(key) is None or _is_positive(bw[key]),
                 f"streaming_bandwidth.{key} must be null or positive")
    _require(bw["rw_GB_s"] == bw["read_write_GB_s"],
             "streaming_bandwidth.rw_GB_s must alias read_write_GB_s")
    _require(isinstance(bw.get("samples"), list), "streaming_bandwidth.samples must be list")

    gemm = payload["gemm"]
    _require(isinstance(gemm, dict), "gemm must be a dict")
    _require(isinstance(gemm.get("M_values"), list) and gemm["M_values"],
             "gemm.M_values must be a non-empty list")
    _require(isinstance(gemm.get("precisions"), list) and gemm["precisions"],
             "gemm.precisions must be a non-empty list")
    m_keys = {str(int(m)) for m in gemm["M_values"]}
    for entry in gemm["precisions"]:
        _require(isinstance(entry, dict), "gemm.precisions entries must be dicts")
        _require(isinstance(entry.get("precision"), str), "gemm precision missing")
        models = entry.get("models")
        _require(isinstance(models, dict) and models, "gemm precision models must be non-empty")
        for name, model in models.items():
            curve = model.get("F_eff_tflops")
            _require(isinstance(curve, dict), f"gemm F_eff_tflops missing for {name}")
            _require(set(curve) == m_keys,
                     f"gemm F_eff_tflops keys {sorted(curve)} != {sorted(m_keys)} for {name}")
            for m_key, value in curve.items():
                _require(value is None or _is_positive(value),
                         f"gemm F_eff_tflops[{m_key}] for {name} must be null or positive")
            _require(isinstance(model.get("per_shape"), dict) and set(model["per_shape"]) == m_keys,
                     f"gemm per_shape keys mismatch for {name}")

    attn = payload["attention_kv"]
    _require(isinstance(attn, dict), "attention_kv must be a dict")
    _require(isinstance(attn.get("contexts"), list) and attn["contexts"],
             "attention_kv.contexts must be a non-empty list")
    ctx_keys = {str(int(t)) for t in attn["contexts"]}
    _require(isinstance(attn.get("models"), dict) and attn["models"],
             "attention_kv.models must be non-empty")
    for name, model in attn["models"].items():
        _require(set(model.get("points", {})) == ctx_keys,
                 f"attention_kv points keys mismatch for {name}")
        for t_key, point in model["points"].items():
            _require(point.get("kv_read_GB_s") is None or _is_positive(point["kv_read_GB_s"]),
                     f"attention_kv[{name}][{t_key}].kv_read_GB_s invalid")
            _require(point.get("attn_ms_per_layer") is None
                     or _is_positive(point["attn_ms_per_layer"]),
                     f"attention_kv[{name}][{t_key}].attn_ms_per_layer invalid")

    launch = payload["launch_overhead"]
    _require(isinstance(launch, dict), "launch_overhead must be a dict")
    for key in ("tau_launch_us", "sync_us", "launch_plus_sync_us"):
        _require(key in launch, f"launch_overhead.{key} missing")
        _require(launch[key] is None or _is_positive(launch[key]),
                 f"launch_overhead.{key} must be null or positive")

    if require_measurements:
        _require(payload["measured"], "require_measurements needs a measured payload")
        _require(_is_positive(bw["read_write_GB_s"]), "read_write_GB_s not measured")
        _require(_is_positive(bw["read_only_GB_s"]), "read_only_GB_s not measured")
        _require(_is_positive(bw["bw_eff_GB_s"]), "bw_eff_GB_s not measured")
        _require(bw["rw_GB_s"] == bw["read_write_GB_s"], "rw_GB_s must alias read_write_GB_s")
        _require(_is_positive(launch["tau_launch_us"]), "tau_launch_us not measured")
        primary = gemm["precisions"][0]["models"]
        _require(any(value is not None for model in primary.values()
                     for value in model["F_eff_tflops"].values()),
                 "no F_eff(M) measured at all")
        _require(any(point["kv_read_GB_s"] is not None
                     for model in attn["models"].values()
                     for point in model["points"].values()),
                 "no KV read bandwidth measured at all")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _default_out_path(env: dict[str, Any], backend: str) -> str:
    gpu = env.get("gpu") or {}
    sku = (gpu.get("sku") or backend).lower()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return os.path.join("results", "v2_paper", f"hardware_profile_{sku}_{stamp}.json")


def write_payload(payload: dict[str, Any], path: str) -> str:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 0 hardware profiler (BW_eff, F_eff(M), KV reads, tau_launch).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backend", default="auto",
                        choices=("auto", "cuda", "cpu", "dry-run", "dry_run"))
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="comma separated model shape keys")
    parser.add_argument("--precisions", default="",
                        help="comma separated (float16,bfloat16); default: all supported")
    parser.add_argument("--m-values", default=",".join(str(m) for m in M_VALUES))
    parser.add_argument("--contexts", default=",".join(str(t) for t in CONTEXT_VALUES))
    parser.add_argument("--buffer-mib", default="64,256")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--inner", type=int, default=None)
    parser.add_argument("--flop-budget", type=float, default=None,
                        help="skip a single GEMM above this FLOP count (per call)")
    parser.add_argument("--kv-budget-mib", type=float, default=None)
    parser.add_argument("--launches", type=int, default=200)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--out", default=None,
                        help="output JSON path (default: results/v2_paper/hardware_profile_<sku>_<utc>.json)")
    parser.add_argument("--json", action="store_true",
                        help="print the payload to stdout (streams stay clean for colab run)")
    parser.add_argument("--quiet", action="store_true")
    return parser


def _split(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    progress = None if args.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))
    try:
        payload = profile(
            backend=args.backend,
            models=_split(args.models) or list(DEFAULT_MODELS),
            precisions=_split(args.precisions) or None,
            m_values=[int(m) for m in _split(args.m_values)],
            contexts=[int(t) for t in _split(args.contexts)],
            buffer_mib=[int(b) for b in _split(args.buffer_mib)],
            trials=args.trials,
            inner=args.inner,
            flop_budget=args.flop_budget,
            kv_budget_bytes=(
                int(args.kv_budget_mib * _MIB) if args.kv_budget_mib else None
            ),
            launches=args.launches,
            tag=args.tag,
            progress=progress,
        )
    except UnsupportedBackend as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    validate_payload(payload)

    out = args.out or _default_out_path(payload["environment"], payload["backend"])
    write_payload(payload, out)
    if progress:
        progress(f"[profile] wrote {out}")
    if args.json:
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

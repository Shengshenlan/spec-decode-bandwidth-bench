#!/usr/bin/env python3
"""Cross-hardware pure-bandwidth benchmark built on a single llama.cpp engine.

This is the Stage 0 entry point for axis A in ``docs/research-plan.md`` §3.1:
the *same* C++ engine and the *same* F16 GGUF weights are measured on a local
Apple Silicon machine (CPU 1/2/4/8 threads + Metal, ~25-150 GB/s, 0 CCU) and on
Colab GPUs (T4 / L4 / A100-40GB, CUDA, 237-1350 GB/s).  Keeping the engine
fixed removes Python-vs-C++ collinearity from the hardware bandwidth axis.

The script wraps three llama.cpp binaries:

* ``llama-cli``          -- plain autoregressive (AR) baseline, ``gamma = 0``
* ``llama-speculative``  -- draft-model speculative decoding, ``gamma > 0``
* ``llama-bench``        -- optional pure pp/tg bandwidth anchor

Every request is appended to a JSONL file as one atomic ``O_APPEND`` write.
Re-running with the same arguments skips completed
``(backend, threads, model, gamma, max_tokens, prompt_id)`` tuples, so a run
can be interrupted (or a Colab VM can die) without losing or duplicating data.

Install
-------
macOS (CPU + Metal)::

    brew install llama.cpp

Linux / Colab (CUDA; prebuilt archives are also published in llama.cpp
GitHub releases)::

    git clone https://github.com/ggml-org/llama.cpp
    cmake -B llama.cpp/build -S llama.cpp -DGGML_CUDA=ON \
          -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_CURL=OFF
    cmake --build llama.cpp/build --config Release -j --target llama-cli \
          llama-speculative llama-bench

F16 GGUF weights are *not* downloaded automatically.  For example::

    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct-GGUF \
        qwen2.5-1.5b-instruct-fp16.gguf --local-dir models
    huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF \
        qwen2.5-0.5b-instruct-fp16.gguf --local-dir models

Usage
-----
::

    python code/bench_llama_cpp.py --check-env
    python code/bench_llama_cpp.py --dry-run --preset M1 --prompts prompts.jsonl
    python code/bench_llama_cpp.py --preset M1 --prompts prompts.jsonl \
        --backends cpu,metal --gammas 0,1,2,3,5,8 --lengths 16,64,128,256

Prompt JSONL rows accept ``id``/``prompt_id``, ``prompt``/``text`` and an
optional ``stop``/``stops`` list.  A bare JSON string per line is also accepted.

The parser reads both the modern ``llama_perf_context_print:`` and old
``llama_print_timings:`` formats, plus ``llama-speculative`` draft/accept stats.
TTFT is the reported prompt-eval time (the one-shot CLI pays model load before
the request).  ITL/P95 are only trusted when llama.cpp actually streamed more
than one stdout chunk; otherwise the mean from the perf line is reported and
``itl_source`` says so.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1

GAMMAS = (0, 1, 2, 3, 5, 8)
MAX_TOKENS = (16, 64, 128, 256)
CPU_THREADS = (1, 2, 4, 8)
BACKENDS = ("cpu", "metal", "cuda")

BINARY_NAMES = {
    "cli": "llama-cli",
    "speculative": "llama-speculative",
    "bench": "llama-bench",
}

# Conventional F16 GGUF filenames for the model pairs in §3.2.
PRESETS = {
    "M1": (
        "qwen2.5-1.5b-instruct-fp16.gguf",
        "qwen2.5-0.5b-instruct-fp16.gguf",
    ),
    "M2": (
        # Qwen2.5-3B F16 is published as two split GGUF shards; llama.cpp
        # loads both when given the first shard.
        "qwen2.5-3b-instruct-fp16-00001-of-00002.gguf",
        "qwen2.5-0.5b-instruct-fp16.gguf",
    ),
    "M3": (
        "Llama-3.2-3B-Instruct-f16.gguf",
        "Llama-3.2-1B-Instruct-f16.gguf",
    ),
}

PRESET_DOWNLOADS = {
    "M1": [
        "huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct-GGUF "
        "qwen2.5-1.5b-instruct-fp16.gguf --local-dir models",
        "huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF "
        "qwen2.5-0.5b-instruct-fp16.gguf --local-dir models",
    ],
    "M2": [
        "huggingface-cli download Qwen/Qwen2.5-3B-Instruct-GGUF "
        "qwen2.5-3b-instruct-fp16-00001-of-00002.gguf "
        "qwen2.5-3b-instruct-fp16-00002-of-00002.gguf --local-dir models",
        "huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF "
        "qwen2.5-0.5b-instruct-fp16.gguf --local-dir models",
    ],
    "M3": [
        "huggingface-cli download bartowski/Llama-3.2-3B-Instruct-GGUF "
        "Llama-3.2-3B-Instruct-f16.gguf --local-dir models",
        "huggingface-cli download bartowski/Llama-3.2-1B-Instruct-GGUF "
        "Llama-3.2-1B-Instruct-f16.gguf --local-dir models",
    ],
}

# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_LOG_PREFIX_RE = re.compile(
    r"^\s*(?:llama[_\w]*|ggml[_\w]*|gguf[_\w]*|common[_\w]*|main|sampling|"
    r"generate|graph|print_info|load|clip[_\w]*|mtmd[_\w]*|srv[_\w]*)\s*:\s*"
)
_PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*[=:]\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens?"
)
_DECODE_RE = re.compile(
    r"(?<!prompt )\beval time\s*[=:]\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:runs?|tokens?)"
)
_TOTAL_RE = re.compile(r"\btotal time\s*[=:]\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens?")
_LOAD_RE = re.compile(r"\bload time\s*[=:]\s*([\d.]+)\s*ms")

_DRAFTED_TOTAL_RE = re.compile(r"\bn_drafted\b\s*[:=]?\s*(\d+)", re.IGNORECASE)
_DRAFTED_RE = re.compile(
    r"\b(?:drafted|draft_tokens|draft tokens)\b\s*[:=]?\s*(\d+)",
    re.IGNORECASE,
)
_DRAFT_LENGTH_RE = re.compile(r"\bn_draft\b\s*[:=]?\s*(\d+)", re.IGNORECASE)
_ACCEPTED_RE = re.compile(
    r"\b(?:n_accept(?:ed)?|accepted|accept_tokens|accepted tokens)\b"
    r"\s*[:=]?\s*(\d+)",
    re.IGNORECASE,
)
_ACCEPT_PAIR_RE = re.compile(
    r"\baccept(?:ed)?\b\s*[:=]?\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE
)
_ROUNDS_RE = re.compile(r"\b(?:n_rounds|rounds?)\b\s*[:=]\s*(\d+)", re.IGNORECASE)

_LOG_LINE_MARKERS = (
    "llama_perf_",
    "llama_print_timings",
    "llama_model_loader:",
    "llama_new_context",
    "llama_context:",
    "load_backend:",
    "print_info:",
    "tokens per second",
    "eval time =",
    "total time =",
    "load time =",
    "sampling time =",
    "graph_reserve",
    "ggml_",
)
_LOG_LINE_PREFIXES = (
    "llama ",
    "llama_",
    "ggml_",
    "gguf_",
    "main:",
    "sampling:",
    "generate:",
    "print_info:",
    "load:",
    "build:",
    "system_info:",
)


def strip_ansi(text: str) -> str:
    """Remove terminal colour/control sequences emitted by llama.cpp."""
    return _ANSI_RE.sub("", text)


def _clean_log_line(line: str) -> str:
    line = strip_ansi(line).replace("\r", "")
    previous = None
    while previous != line:
        previous = line
        line = _LOG_PREFIX_RE.sub("", line, count=1)
    return line.strip()


def _is_log_line(line: str) -> bool:
    raw = line.strip()
    if not raw:
        return False
    lowered = raw.lower()
    if any(marker in lowered for marker in _LOG_LINE_MARKERS):
        return True
    return raw.startswith(_LOG_LINE_PREFIXES)


@dataclass
class LlamaLog:
    """Metrics recovered from llama.cpp stdout/stderr."""

    load_ms: Optional[float] = None
    prompt_eval_ms: Optional[float] = None
    prompt_eval_tokens: Optional[int] = None
    prompt_eval_tokens_per_s: Optional[float] = None
    decode_ms: Optional[float] = None
    decode_tokens: Optional[int] = None
    decode_tokens_per_s: Optional[float] = None
    total_ms: Optional[float] = None
    total_tokens: Optional[int] = None
    drafted: Optional[int] = None
    accepted: Optional[int] = None
    rounds: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "load_ms": self.load_ms,
            "prompt_eval_ms": self.prompt_eval_ms,
            "prompt_eval_tokens": self.prompt_eval_tokens,
            "prompt_eval_tokens_per_s": self.prompt_eval_tokens_per_s,
            "decode_ms": self.decode_ms,
            "decode_tokens": self.decode_tokens,
            "decode_tokens_per_s": self.decode_tokens_per_s,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "rounds": self.rounds,
        }


def _rate(tokens: Optional[int], ms: Optional[float]) -> Optional[float]:
    if tokens is None or not ms or ms <= 0:
        return None
    return tokens * 1000.0 / ms


def _merge_stats_line(log: LlamaLog, line: str) -> None:
    if not line:
        return
    match = _DRAFTED_TOTAL_RE.search(line)
    if match:
        log.drafted = int(match.group(1))
    elif log.drafted is None:
        match = _DRAFTED_RE.search(line)
        if match:
            log.drafted = int(match.group(1))
        else:
            match = _DRAFT_LENGTH_RE.search(line)
            if match:
                log.drafted = int(match.group(1))
    if log.accepted is None:
        match = _ACCEPTED_RE.search(line)
        if match:
            log.accepted = int(match.group(1))
        else:
            pair = _ACCEPT_PAIR_RE.search(line)
            if pair:
                log.accepted = int(pair.group(1))
                if log.drafted is None:
                    log.drafted = int(pair.group(2))
    if log.drafted is None:
        pair = _ACCEPT_PAIR_RE.search(line)
        if pair:
            log.drafted = int(pair.group(2))
    if log.rounds is None:
        match = _ROUNDS_RE.search(line)
        if match:
            log.rounds = int(match.group(1))


def parse_llama_log(
    text: str, gamma: int = 0, stats_text: Optional[str] = None
) -> LlamaLog:
    """Parse llama-cli / llama-speculative logs.

    Handles both ``llama_perf_context_print:`` and ``llama_print_timings:``
    prefixes and several historical speculative-stats spellings.  When
    ``stats_text`` is supplied (normally stderr), draft/accept counters are
    read from it instead of from generated text, so a model that literally
    prints ``drafted 12, accepted 7`` cannot corrupt the metrics.
    """
    log = LlamaLog()
    text = strip_ansi(text)
    for raw_line in text.splitlines():
        line = _clean_log_line(raw_line)
        if not line:
            continue

        match = _PROMPT_EVAL_RE.search(line)
        if match:
            log.prompt_eval_ms = float(match.group(1))
            log.prompt_eval_tokens = int(match.group(2))
            continue

        match = _DECODE_RE.search(line)
        if match:
            log.decode_ms = float(match.group(1))
            log.decode_tokens = int(match.group(2))
            continue

        match = _TOTAL_RE.search(line)
        if match:
            log.total_ms = float(match.group(1))
            log.total_tokens = int(match.group(2))
            continue

        match = _LOAD_RE.search(line)
        if match and log.load_ms is None:
            log.load_ms = float(match.group(1))

    stat_source = text if stats_text is None else strip_ansi(stats_text)
    for raw_line in stat_source.splitlines():
        _merge_stats_line(log, _clean_log_line(raw_line))

    # Some builds log counters through stdout; only accept log-looking lines.
    if stats_text is not None and (
        log.drafted is None or log.accepted is None
    ):
        for raw_line in text.splitlines():
            if _is_log_line(raw_line):
                _merge_stats_line(log, _clean_log_line(raw_line))

    log.prompt_eval_tokens_per_s = _rate(
        log.prompt_eval_tokens, log.prompt_eval_ms
    )
    log.decode_tokens_per_s = _rate(log.decode_tokens, log.decode_ms)

    if (
        log.rounds is None
        and gamma > 0
        and log.drafted is not None
        and log.drafted > 0
        and log.drafted % gamma == 0
    ):
        log.rounds = log.drafted // gamma
    return log


def extract_output_text(stdout: str, prompt_text: str = "") -> str:
    """Return generated text only, dropping log lines and a prompt echo."""
    clean = strip_ansi(stdout).replace("\r\n", "\n").replace("\r", "\n")
    kept = [line for line in clean.split("\n") if not _is_log_line(line)]
    text = "\n".join(kept)

    if prompt_text:
        leading = len(text) - len(text.lstrip("\n"))
        candidate = text[leading:]
        if candidate.startswith(prompt_text):
            text = candidate[len(prompt_text) :]
        elif text.startswith(prompt_text):
            text = text[len(prompt_text) :]
    if text.endswith("\n"):
        text = text[:-1]
    return text


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StopTruncation:
    text: str
    stop_word: Optional[str]
    removed_chars: int
    index: Optional[int]

    @property
    def truncated(self) -> bool:
        return self.stop_word is not None


def truncate_at_stop(text: str, stops: Sequence[str]) -> StopTruncation:
    """Cut generated text at the earliest stop string (stop excluded)."""
    best_index: Optional[int] = None
    best_stop: Optional[str] = None
    for stop in stops:
        if not stop:
            continue
        index = text.find(stop)
        if index < 0:
            continue
        if best_index is None or index < best_index:
            best_index = index
            best_stop = stop
    if best_index is None:
        return StopTruncation(text=text, stop_word=None, removed_chars=0, index=None)
    return StopTruncation(
        text=text[:best_index],
        stop_word=best_stop,
        removed_chars=len(text) - best_index,
        index=best_index,
    )


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile; ``q`` is 0..100."""
    if not values:
        return None
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100.0
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


# ---------------------------------------------------------------------------
# Prompt input
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptCase:
    prompt_id: str
    text: str
    stops: Tuple[str, ...] = ()
    source_index: int = 0

    @property
    def sha256(self) -> str:
        return sha256_text(self.text)


def _normalise_stops(value: Any, context: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return tuple(value)
    raise ValueError(f"{context}: 'stop' must be a string or a list of strings")


def load_prompt_cases(path: os.PathLike) -> List[PromptCase]:
    """Load the external prompt JSONL shared by all engines."""
    cases: List[PromptCase] = []
    seen: Dict[str, int] = {}
    prompt_path = Path(path)
    if not prompt_path.exists():
        raise FileNotFoundError(f"prompt file not found: {prompt_path}")

    for lineno, raw in enumerate(prompt_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{prompt_path}:{lineno}: invalid JSON ({exc})") from exc

        if isinstance(obj, str):
            obj = {"prompt": obj}
        if not isinstance(obj, dict):
            raise ValueError(f"{prompt_path}:{lineno}: expected a JSON object or string")

        text = obj.get("prompt", obj.get("text", obj.get("content")))
        if not isinstance(text, str):
            raise ValueError(f"{prompt_path}:{lineno}: missing string 'prompt'/'text'")
        prompt_id = obj.get("id", obj.get("prompt_id", obj.get("name")))
        if prompt_id is None:
            prompt_id = f"p{len(cases) + 1:04d}"
        prompt_id = str(prompt_id)
        if prompt_id in seen:
            raise ValueError(
                f"{prompt_path}:{lineno}: duplicate prompt id {prompt_id!r} "
                f"(first seen on line {seen[prompt_id]})"
            )
        seen[prompt_id] = lineno
        stops = _normalise_stops(
            obj.get("stop", obj.get("stops", obj.get("stop_sequences"))),
            f"{prompt_path}:{lineno}",
        )
        cases.append(
            PromptCase(
                prompt_id=prompt_id,
                text=text,
                stops=stops,
                source_index=len(cases),
            )
        )

    if not cases:
        raise ValueError(f"{prompt_path}: no prompts found")
    return cases


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------


@dataclass
class RunSpec:
    backend: str
    threads: int  # 0 for Metal/CUDA (thread count not part of the GPU axis)
    gamma: int
    max_tokens: int
    prompt: PromptCase
    target_model: Path
    draft_model: Optional[Path]
    ctx_size: int = 2048
    seed: int = 42
    repeat: int = 0
    extra_args: Tuple[str, ...] = ()

    @property
    def is_speculative(self) -> bool:
        return self.gamma > 0

    @property
    def engine(self) -> str:
        return "llama-speculative" if self.is_speculative else "llama-cli"

    @property
    def gpu_layers(self) -> int:
        return 0 if self.backend == "cpu" else 99

    @property
    def model(self) -> str:
        return os.path.normpath(str(self.target_model))

    def resume_key(self, include_repeat: bool = False) -> Tuple[Any, ...]:
        """Key required by Issue #3, optionally extended with the repeat index."""
        key: Tuple[Any, ...] = (
            self.backend,
            int(self.threads or 0),
            self.model,
            int(self.gamma),
            int(self.max_tokens),
            self.prompt.prompt_id,
        )
        if include_repeat:
            key = key + (int(self.repeat),)
        return key


def estimate_ctx_size(prompt_chars: int, max_tokens: int) -> int:
    """Conservative context size without a tokenizer (CJK can be ~1 char/token)."""
    estimated_prompt_tokens = max(1, int(math.ceil(prompt_chars / 2.0)))
    return min(32768, max(2048, estimated_prompt_tokens + max_tokens + 64))


def backend_flags(backend: str, threads: int) -> List[str]:
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")
    if backend == "cpu":
        if threads <= 0:
            raise ValueError("cpu backend requires --threads > 0")
        return ["-t", str(threads), "-ngl", "0"]
    return ["-ngl", "99"]


def build_command(
    spec: RunSpec,
    binaries: Optional[Dict[str, Optional[str]]] = None,
    prompt_via_file: bool = False,
    prompt_file: Optional[os.PathLike] = None,
) -> List[str]:
    """Build the llama-cli / llama-speculative argv for one request."""
    names = binaries or {}
    binary = names.get("speculative" if spec.is_speculative else "cli")
    binary = binary or spec.engine

    argv = [binary, "-m", str(spec.target_model)]
    if spec.is_speculative:
        if spec.draft_model is None:
            raise ValueError(f"gamma={spec.gamma} requires a draft model")
        argv += ["-md", str(spec.draft_model)]

    if prompt_via_file:
        if prompt_file is None:
            raise ValueError("prompt_file is required when prompt_via_file=True")
        argv += ["-f", str(prompt_file)]
    else:
        argv += ["-p", spec.prompt.text]

    argv += [
        "-n",
        str(spec.max_tokens),
        "-c",
        str(spec.ctx_size),
        "--temp",
        "0",
        "--top-k",
        "1",
        "--seed",
        str(spec.seed),
        "--ignore-eos",
        "--no-display-prompt",
    ]
    argv += backend_flags(spec.backend, spec.threads)

    if spec.is_speculative:
        # min == max pins the drafted length to gamma, avoiding random drafts.
        argv += ["--draft-max", str(spec.gamma), "--draft-min", str(spec.gamma)]
    argv += list(spec.extra_args)
    return argv


def build_bench_command(
    model: os.PathLike,
    backend: str,
    threads: int,
    n_prompt: int = 512,
    n_gen: int = 128,
    reps: int = 3,
    binary: Optional[str] = None,
    extra_args: Sequence[str] = (),
) -> List[str]:
    argv = [
        binary or BINARY_NAMES["bench"],
        "-m",
        str(model),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    argv += backend_flags(backend, threads)
    argv += list(extra_args)
    return argv


# ---------------------------------------------------------------------------
# Process execution
# ---------------------------------------------------------------------------


@dataclass
class RawRun:
    argv: List[str]
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    wall_s: float = 0.0
    timed_out: bool = False
    chunk_times: List[float] = field(default_factory=list)
    spawn_error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.spawn_error


def run_process(
    argv: Sequence[str],
    timeout_s: Optional[float] = None,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[os.PathLike] = None,
) -> RawRun:
    """Run argv, capturing stdout/stderr and chunk arrival times for ITL."""
    started = time.perf_counter()
    argv_list = list(argv)
    try:
        proc = subprocess.Popen(
            argv_list,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            bufsize=0,
        )
    except OSError as exc:
        return RawRun(
            argv=argv_list,
            returncode=127,
            wall_s=time.perf_counter() - started,
            spawn_error=str(exc),
        )

    stdout_chunks: List[bytes] = []
    chunk_times: List[float] = []
    stderr_chunks: List[bytes] = []
    lock = threading.Lock()

    def read_stdout() -> None:
        stream = proc.stdout
        assert stream is not None
        while True:
            try:
                data = stream.read1(65536)  # type: ignore[attr-defined]
            except (AttributeError, ValueError, OSError):
                try:
                    data = stream.read(4096)
                except (ValueError, OSError):
                    break
            if not data:
                break
            with lock:
                chunk_times.append(time.perf_counter() - started)
                stdout_chunks.append(data)

    def read_stderr() -> None:
        stream = proc.stderr
        assert stream is not None
        while True:
            try:
                line = stream.readline()
            except (ValueError, OSError):
                break
            if not line:
                break
            stderr_chunks.append(line)

    out_thread = threading.Thread(target=read_stdout, daemon=True)
    err_thread = threading.Thread(target=read_stderr, daemon=True)
    out_thread.start()
    err_thread.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        proc.wait()
        if timeout_s is not None:
            stderr_chunks.append(
                f"\n[bench] killed after {timeout_s:.1f}s timeout\n".encode("utf-8")
            )
    finally:
        out_thread.join(timeout=10)
        err_thread.join(timeout=10)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    return RawRun(
        argv=argv_list,
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout=b"".join(stdout_chunks).decode("utf-8", errors="replace"),
        stderr=b"".join(stderr_chunks).decode("utf-8", errors="replace"),
        wall_s=time.perf_counter() - started,
        timed_out=timed_out,
        chunk_times=chunk_times,
    )


# ---------------------------------------------------------------------------
# Hardware / binary environment
# ---------------------------------------------------------------------------


def _quick_run(argv: Sequence[str], timeout_s: float = 3.0) -> Optional[str]:
    try:
        result = subprocess.run(
            list(argv),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.decode("utf-8", errors="replace").strip()


def _read_text(path: os.PathLike) -> Optional[str]:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _first_cpu_model() -> Optional[str]:
    content = _read_text("/proc/cpuinfo")
    if not content:
        return None
    for line in content.splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return None


def _linux_memory_bytes() -> Optional[int]:
    content = _read_text("/proc/meminfo")
    if not content:
        return None
    for line in content.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def _sysctl(name: str) -> Optional[str]:
    return _quick_run(["sysctl", "-n", name])


def _mac_gpu_info() -> List[Dict[str, Any]]:
    raw = _quick_run(
        ["system_profiler", "SPDisplaysDataType", "-json"], timeout_s=10.0
    )
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    gpus: List[Dict[str, Any]] = []
    for item in payload.get("SPDisplaysDataType", []) or []:
        if not isinstance(item, dict):
            continue
        name = (
            item.get("sppci_model")
            or item.get("chipset_model")
            or item.get("_name")
            or item.get("model")
        )
        gpus.append(
            {
                "name": name,
                "cores": item.get("sppci_cores"),
                "vendor": item.get("spdisplays_vendor"),
                "vram": item.get("spdisplays_vram")
                or item.get("spdisplays_vram_shared"),
            }
        )
    return gpus


def _linux_physical_cpu_count() -> Optional[int]:
    raw = _quick_run(["lscpu", "-p=Core,Socket"], timeout_s=3.0)
    if not raw:
        return None
    cores = set()
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) >= 2:
            cores.add((parts[0].strip(), parts[1].strip()))
    return len(cores) or None


def _nvidia_smi_info() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if shutil.which("nvidia-smi") is None:
        return [], None
    raw = _quick_run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        timeout_s=5.0,
    )
    if not raw:
        return [], None
    gpus: List[Dict[str, Any]] = []
    driver = None
    for line in raw.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        memory = None
        if parts[1].isdigit():
            memory = int(parts[1])
        driver = parts[2] or driver
        gpus.append(
            {
                "name": parts[0],
                "memory_mib": memory,
                "driver": parts[2],
                "compute_cap": parts[3] if len(parts) > 3 else None,
            }
        )
    return gpus, driver


def collect_hardware(probe_gpu: bool = True) -> Dict[str, Any]:
    """Collect reproducible host/GPU metadata; never fails a benchmark run."""
    system = platform.system()
    info: Dict[str, Any] = {
        "system": system,
        "release": platform.release(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_brand": platform.processor() or None,
        "physical_cpu_count": None,
        "memory_bytes": None,
        "mac_ver": None,
        "gpu": [],
        "nvidia_driver": None,
        "cuda_available": None,
    }
    try:
        if system == "Darwin":
            info["mac_ver"] = platform.mac_ver()[0] or None
            brand = _sysctl("machdep.cpu.brand_string")
            if brand:
                info["cpu_brand"] = brand
            physical = _sysctl("hw.physicalcpu")
            if physical and physical.isdigit():
                info["physical_cpu_count"] = int(physical)
            memory = _sysctl("hw.memsize")
            if memory and memory.isdigit():
                info["memory_bytes"] = int(memory)
            if probe_gpu:
                info["gpu"] = _mac_gpu_info()
                info["cuda_available"] = False
        elif system == "Linux":
            info["cpu_brand"] = _first_cpu_model() or info["cpu_brand"]
            info["memory_bytes"] = _linux_memory_bytes()
            info["physical_cpu_count"] = _linux_physical_cpu_count()
            if probe_gpu:
                gpus, driver = _nvidia_smi_info()
                info["gpu"] = gpus
                info["nvidia_driver"] = driver
                info["cuda_available"] = bool(gpus)
        else:
            info["cuda_available"] = False
    except Exception as exc:  # metadata must never abort measurements
        info["probe_error"] = f"{type(exc).__name__}: {exc}"
    return info


def find_binaries(binaries_dir: Optional[os.PathLike] = None) -> Dict[str, Optional[str]]:
    """Locate llama-cli, llama-speculative and llama-bench.

    ``--binaries-dir`` is searched before ``PATH`` so a local llama.cpp build
    can be used without touching the system environment.
    """
    search_path = os.environ.get("PATH", "")
    if binaries_dir:
        binary_root = str(binaries_dir)
        search_path = binary_root + os.pathsep + search_path
    found: Dict[str, Optional[str]] = {}
    for key, name in BINARY_NAMES.items():
        direct = None
        if binaries_dir:
            candidate = Path(binaries_dir) / name
            if candidate.exists() and os.access(str(candidate), os.X_OK):
                direct = str(candidate)
        found[key] = direct or shutil.which(name, path=search_path)
    return found


def binary_version(path: Optional[str], timeout_s: float = 10.0) -> Optional[str]:
    if not path:
        return None
    try:
        result = subprocess.run(
            [path, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = result.stdout.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    first_line = text.splitlines()[0].strip()
    return first_line[:160]


def install_hints(
    system: Optional[str] = None, cuda_available: Optional[bool] = None
) -> List[str]:
    system = system or platform.system()
    if system == "Darwin":
        return [
            "brew install llama.cpp",
            "brew install llama.cpp --HEAD  # optional: newest build",
        ]
    hints = [
        "Prebuilt binaries: https://github.com/ggml-org/llama.cpp/releases",
        "git clone https://github.com/ggml-org/llama.cpp && "
        "cmake -B llama.cpp/build -S llama.cpp -DCMAKE_CUDA_ARCHITECTURES=native "
        "-DLLAMA_CURL=OFF -DGGML_CUDA=ON && "
        "cmake --build llama.cpp/build --config Release -j",
    ]
    if cuda_available is False:
        hints.append(
            "CPU-only build: replace -DGGML_CUDA=ON with -DGGML_CUDA=OFF "
            "(or install a distro llama.cpp package)"
        )
    return hints


def check_env(
    binaries_dir: Optional[os.PathLike] = None,
    required: Sequence[str] = ("cli", "speculative"),
    probe_gpu: bool = True,
) -> Dict[str, Any]:
    binaries = find_binaries(binaries_dir)
    report_binaries: Dict[str, Any] = {}
    missing: List[str] = []
    for key, name in BINARY_NAMES.items():
        path = binaries.get(key)
        report_binaries[key] = {
            "name": name,
            "path": path,
            "version": binary_version(path) if path else None,
            "available": bool(path),
        }
        if key in required and not path:
            missing.append(name)
    hardware = collect_hardware(probe_gpu=probe_gpu)
    report = {
        "ready": not missing,
        "required": list(required),
        "missing": missing,
        "binaries": report_binaries,
        "install_hints": install_hints(
            hardware.get("system"), hardware.get("cuda_available")
        ),
        "hardware": hardware,
        "python_executable": sys.executable,
    }
    return report


# ---------------------------------------------------------------------------
# Model metadata and atomic JSONL
# ---------------------------------------------------------------------------


def _iso_from_timestamp(timestamp: Optional[float]) -> Optional[str]:
    if timestamp is None:
        return None
    return (
        _dt.datetime.fromtimestamp(timestamp, tz=_dt.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def file_fingerprint(
    path: os.PathLike, include_sha256: bool = False
) -> Dict[str, Any]:
    model_path = Path(path)
    info: Dict[str, Any] = {
        "path": os.path.normpath(str(model_path)),
        "size_bytes": None,
        "mtime": None,
        "sha256": None,
    }
    try:
        stat = model_path.stat()
        info["size_bytes"] = stat.st_size
        info["mtime"] = _iso_from_timestamp(stat.st_mtime)
    except OSError:
        return info
    if include_sha256:
        digest = hashlib.sha256()
        try:
            with model_path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            info["sha256"] = digest.hexdigest()
        except OSError:
            info["sha256"] = None
    return info


def append_jsonl(
    path: os.PathLike, record: Dict[str, Any], fsync: bool = True
) -> None:
    """Append one JSON line with a single ``O_APPEND`` write.

    A single ``write(2)`` on an ``O_APPEND`` file descriptor keeps records from
    interleaving even if several processes share the output file (lines are
    far below the usual PIPE_BUF atomicity threshold for regular files on
    current Linux/macOS kernels).  ``fsync`` makes crash-resume safe.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")
    fd = os.open(str(output), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        offset = 0
        while offset < len(payload):
            offset += os.write(fd, payload[offset:])
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


def request_resume_key(
    record: Dict[str, Any], include_repeat: bool = False
) -> Optional[Tuple[Any, ...]]:
    if record.get("record_type") != "request":
        return None
    try:
        key: Tuple[Any, ...] = (
            str(record["backend"]),
            int(record.get("threads") or 0),
            str(record["model"]),
            int(record["gamma"]),
            int(record["max_tokens"]),
            str(record["prompt_id"]),
        )
    except (KeyError, TypeError, ValueError):
        return None
    if include_repeat:
        key = key + (int(record.get("repeat") or 0),)
    return key


def bench_resume_key(record: Dict[str, Any]) -> Optional[Tuple[Any, ...]]:
    if record.get("record_type") != "bandwidth":
        return None
    try:
        return (
            "bench",
            str(record["backend"]),
            int(record.get("threads") or 0),
            str(record["model"]),
            int(record["n_prompt"]),
            int(record["n_gen"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def load_completed_keys(
    path: os.PathLike,
    include_repeat: bool = False,
    include_failed: bool = False,
) -> set:
    """Keys already present; failed runs are retried unless ``include_failed``."""
    completed = set()
    output = Path(path)
    if not output.exists():
        return completed
    with output.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("record_type") == "bandwidth":
                key = bench_resume_key(record)
            else:
                key = request_resume_key(record, include_repeat=include_repeat)
            if key is None:
                continue
            if include_failed or record.get("status", "ok") == "ok":
                completed.add(key)
    return completed


# ---------------------------------------------------------------------------
# Record assembly
# ---------------------------------------------------------------------------


def _round(value: Optional[float], digits: int = 3) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _estimate_tokens_from_chars(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text) / 4.0)))


def build_record(
    spec: RunSpec,
    run: RawRun,
    *,
    hardware: Optional[Dict[str, Any]] = None,
    target_info: Optional[Dict[str, Any]] = None,
    draft_info: Optional[Dict[str, Any]] = None,
    engine_version: Optional[str] = None,
    run_id: str = "local",
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Turn one process result into the standard per-request JSONL record."""
    combined_log = run.stdout + "\n" + run.stderr
    parsed = parse_llama_log(
        combined_log, gamma=spec.gamma, stats_text=run.stderr
    )
    output_text = extract_output_text(run.stdout, spec.prompt.text)
    truncation = truncate_at_stop(output_text, spec.prompt.stops)

    raw_tokens = parsed.decode_tokens
    if truncation.truncated:
        if raw_tokens is not None and output_text:
            effective_tokens = int(
                round(raw_tokens * len(truncation.text) / len(output_text))
            )
            if truncation.text:
                effective_tokens = max(1, effective_tokens)
            token_method = "char_ratio_estimate"
        else:
            effective_tokens = _estimate_tokens_from_chars(truncation.text)
            token_method = "char_heuristic"
    elif raw_tokens is not None:
        effective_tokens = raw_tokens
        token_method = "decode_count"
    else:
        effective_tokens = _estimate_tokens_from_chars(output_text)
        token_method = "char_heuristic"

    wall_s = run.wall_s if run.wall_s > 0 else 0.0
    decode_s = parsed.decode_ms / 1000.0 if parsed.decode_ms else None

    itl_values: List[float] = []
    for previous, current in zip(run.chunk_times, run.chunk_times[1:]):
        gap_ms = (current - previous) * 1000.0
        if gap_ms > 0:
            itl_values.append(gap_ms)
    if len(itl_values) >= 2:
        itl_mean = sum(itl_values) / len(itl_values)
        itl_p95 = percentile(itl_values, 95.0)
        itl_source = "stdout_chunk_gaps"
    else:
        itl_mean = (
            parsed.decode_ms / raw_tokens
            if parsed.decode_ms is not None and raw_tokens
            else None
        )
        itl_p95 = None
        itl_source = "mean_fallback" if itl_mean is not None else "unavailable"

    first_output_ms = (
        run.chunk_times[0] * 1000.0 if run.chunk_times else None
    )
    ttft_ms = (
        parsed.prompt_eval_ms
        if parsed.prompt_eval_ms is not None
        else first_output_ms
    )

    acceptance_rate = None
    if parsed.drafted:
        acceptance_rate = (parsed.accepted or 0) / parsed.drafted

    tokens_per_round = None
    if parsed.rounds and raw_tokens is not None:
        tokens_per_round = raw_tokens / parsed.rounds

    errors = []
    if run.spawn_error:
        errors.append(run.spawn_error)
    if run.timed_out:
        errors.append("process timed out")
    if run.returncode != 0:
        errors.append(f"exit code {run.returncode}")
    status = "ok" if not errors else "error"

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "request",
        "status": status,
        "run_id": run_id,
        "timestamp": timestamp
        or _dt.datetime.now(tz=_dt.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "backend": spec.backend,
        "threads": int(spec.threads or 0),
        "gpu_layers": spec.gpu_layers,
        "engine": spec.engine,
        "gamma": spec.gamma,
        "max_tokens": spec.max_tokens,
        "repeat": spec.repeat,
        "prompt_id": spec.prompt.prompt_id,
        "prompt_sha256": spec.prompt.sha256,
        "prompt_chars": len(spec.prompt.text),
        "stops": list(spec.prompt.stops),
        "model": spec.model,
        "draft_model": (
            os.path.normpath(str(spec.draft_model))
            if spec.draft_model is not None
            else None
        ),
        "target": target_info or {},
        "draft": draft_info or {},
        "ctx_size": spec.ctx_size,
        "seed": spec.seed,
        "command": list(run.argv),
        "returncode": run.returncode,
        "timed_out": run.timed_out,
        "wall_ms": _round(wall_s * 1000.0),
        "e2e_ms": _round(wall_s * 1000.0),
        "load_ms": _round(parsed.load_ms),
        "prompt_eval_ms": _round(parsed.prompt_eval_ms),
        "prompt_tokens": parsed.prompt_eval_tokens,
        "prompt_tokens_per_s": _round(parsed.prompt_eval_tokens_per_s),
        "decode_ms": _round(parsed.decode_ms),
        "decode_tokens": parsed.decode_tokens,
        "decode_tokens_per_s": _round(parsed.decode_tokens_per_s),
        "decode_ms_per_token": _round(
            parsed.decode_ms / parsed.decode_tokens
            if parsed.decode_ms is not None and parsed.decode_tokens
            else None
        ),
        "decode_ms_per_round": _round(
            parsed.decode_ms / parsed.rounds
            if parsed.decode_ms is not None and parsed.rounds
            else None
        ),
        "total_ms": _round(parsed.total_ms),
        "total_tokens": parsed.total_tokens,
        "ttft_ms": _round(ttft_ms),
        "ttft_definition": "prompt_eval_time",
        "first_output_ms": _round(first_output_ms),
        "itl_ms_mean": _round(itl_mean),
        "itl_ms_p95": _round(itl_p95),
        "itl_samples": len(itl_values),
        "itl_source": itl_source,
        "drafted": parsed.drafted,
        "accepted": parsed.accepted,
        "acceptance_rate": _round(acceptance_rate, 6),
        "rounds": parsed.rounds,
        "tokens_per_round": _round(tokens_per_round),
        "output_text": output_text,
        "output_chars": len(output_text),
        "output_sha256": sha256_text(output_text),
        "stop_truncated": truncation.truncated,
        "stop_word": truncation.stop_word,
        "effective_text": truncation.text,
        "effective_chars": len(truncation.text),
        "effective_sha256": sha256_text(truncation.text),
        "goodput": {
            "tokens": effective_tokens,
            "tokens_per_decode_s": _round(
                effective_tokens / decode_s if decode_s else None
            ),
            "tokens_per_e2e_s": _round(
                effective_tokens / wall_s if wall_s > 0 else None
            ),
            "req_per_s": _round(1.0 / wall_s if wall_s > 0 else None, 6),
            "token_count_method": token_method,
            "stop_truncated": truncation.truncated,
        },
        "hardware": hardware or {},
        "engine_version": engine_version,
    }
    if errors:
        record["error"] = "; ".join(errors)
        record["stderr_tail"] = run.stderr[-4000:]
    return record


def load_records(path: os.PathLike) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    output = Path(path)
    if not output.exists():
        return records
    with output.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def summarize_records(
    records: Iterable[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Aggregate per-request records into configuration-level P50/P95 metrics."""
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for record in records:
        if record.get("record_type") != "request":
            continue
        if record.get("status", "ok") != "ok":
            continue
        key = (
            record.get("backend"),
            int(record.get("threads") or 0),
            record.get("model"),
            record.get("gamma"),
            record.get("max_tokens"),
        )
        groups.setdefault(key, []).append(record)

    summary: List[Dict[str, Any]] = []
    for key in sorted(groups, key=lambda item: tuple(str(part) for part in item)):
        rows = groups[key]
        ttft = [row["ttft_ms"] for row in rows if row.get("ttft_ms") is not None]
        e2e = [row["wall_ms"] for row in rows if row.get("wall_ms") is not None]
        itl_means = [
            row["itl_ms_mean"]
            for row in rows
            if row.get("itl_ms_mean") is not None
        ]
        itl_p95s = [
            row["itl_ms_p95"]
            for row in rows
            if row.get("itl_ms_p95") is not None
        ]
        decode_ts = [
            row["decode_tokens_per_s"]
            for row in rows
            if row.get("decode_tokens_per_s") is not None
        ]
        goodput_ts = [
            row["goodput"]["tokens_per_decode_s"]
            for row in rows
            if row.get("goodput")
            and row["goodput"].get("tokens_per_decode_s") is not None
        ]
        req_s = [
            row["goodput"]["req_per_s"]
            for row in rows
            if row.get("goodput") and row["goodput"].get("req_per_s") is not None
        ]
        acceptance = [
            row["acceptance_rate"]
            for row in rows
            if row.get("acceptance_rate") is not None
        ]
        summary.append(
            {
                "backend": key[0],
                "threads": key[1],
                "model": key[2],
                "gamma": key[3],
                "max_tokens": key[4],
                "n_requests": len(rows),
                "ttft_ms_p50": _round(percentile(ttft, 50.0)),
                "ttft_ms_p95": _round(percentile(ttft, 95.0)),
                "e2e_ms_p50": _round(percentile(e2e, 50.0)),
                "e2e_ms_p95": _round(percentile(e2e, 95.0)),
                "itl_ms_mean_p50": _round(percentile(itl_means, 50.0)),
                "itl_ms_p95_across_requests": _round(percentile(itl_p95s, 95.0)),
                "decode_tokens_per_s_mean": _round(_mean(decode_ts)),
                "goodput_tokens_per_decode_s_mean": _round(_mean(goodput_ts)),
                "req_per_s_mean": _round(_mean(req_s), 6),
                "acceptance_rate_mean": _round(_mean(acceptance), 6),
            }
        )
    return summary


def parse_llama_bench_json(stdout: str) -> List[Dict[str, Any]]:
    """Return the llama-bench JSON array (it may be preceded by log lines)."""
    decoder = json.JSONDecoder()
    starts = [match.start() for match in re.finditer(r"\[", stdout)]
    for start in reversed(starts):
        try:
            payload, _ = decoder.raw_decode(stdout[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            return payload
    raise ValueError("no llama-bench JSON array found in output")


def build_bench_record(
    *,
    model: os.PathLike,
    backend: str,
    threads: int,
    n_prompt: int,
    n_gen: int,
    reps: int,
    run: RawRun,
    target_info: Optional[Dict[str, Any]] = None,
    hardware: Optional[Dict[str, Any]] = None,
    engine_version: Optional[str] = None,
    run_id: str = "local",
) -> Dict[str, Any]:
    tests: List[Dict[str, Any]] = []
    parse_error = None
    try:
        payload = parse_llama_bench_json(run.stdout)
    except ValueError as exc:
        payload = []
        parse_error = str(exc)
    for entry in payload:
        tests.append(
            {
                "test": entry.get("test"),
                "n_prompt": entry.get("n_prompt"),
                "n_gen": entry.get("n_gen"),
                "avg_ts": _round(entry.get("avg_ts")),
                "stddev_ts": _round(entry.get("stddev_ts")),
                "avg_ns": entry.get("avg_ns"),
                "stddev_ns": entry.get("stddev_ns"),
            }
        )

    prefill_ts = None
    decode_ts = None
    for entry in tests:
        if entry["test"] == f"pp{n_prompt}" or (
            entry["n_prompt"] and not entry["n_gen"]
        ):
            prefill_ts = entry["avg_ts"]
        if entry["test"] == f"tg{n_gen}" or entry["n_gen"]:
            decode_ts = entry["avg_ts"]

    model_size = (target_info or {}).get("size_bytes")
    decode_weight_gbps = None
    if model_size and decode_ts:
        decode_weight_gbps = model_size * decode_ts / 1e9

    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "bandwidth",
        "status": "ok" if run.ok and not parse_error else "error",
        "run_id": run_id,
        "timestamp": _dt.datetime.now(tz=_dt.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "backend": backend,
        "threads": int(threads or 0),
        "gpu_layers": 0 if backend == "cpu" else 99,
        "model": os.path.normpath(str(model)),
        "target": target_info or {},
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "reps": reps,
        "tests": tests,
        "prefill_tokens_per_s": prefill_ts,
        "decode_tokens_per_s": decode_ts,
        "decode_weight_gbps": _round(decode_weight_gbps),
        "wall_ms": _round(run.wall_s * 1000.0),
        "command": list(run.argv),
        "returncode": run.returncode,
        "timed_out": run.timed_out,
        "hardware": hardware or {},
        "engine_version": engine_version,
        "error": parse_error or ("; ".join(
            part
            for part in (
                run.spawn_error,
                "process timed out" if run.timed_out else None,
                f"exit code {run.returncode}" if run.returncode != 0 else None,
            )
            if part
        ) or None),
    }


# ---------------------------------------------------------------------------
# Matrix enumeration
# ---------------------------------------------------------------------------


def auto_backends() -> List[str]:
    if platform.system() == "Darwin":
        return ["cpu", "metal"]
    if platform.system() == "Linux" and shutil.which("nvidia-smi"):
        return ["cuda"]
    return ["cpu"]


def enumerate_specs(
    *,
    prompts: Sequence[PromptCase],
    backends: Sequence[str],
    threads: Sequence[int],
    gammas: Sequence[int],
    lengths: Sequence[int],
    target_model: os.PathLike,
    draft_model: Optional[os.PathLike],
    ctx_size: Optional[int] = None,
    seed: int = 42,
    repeats: int = 1,
    extra_args: Sequence[str] = (),
    max_runs: Optional[int] = None,
) -> Iterator[RunSpec]:
    executed = 0
    for backend in backends:
        backend_threads = list(threads) if backend == "cpu" else [0]
        for thread_count in backend_threads:
            for gamma in gammas:
                if gamma > 0 and draft_model is None:
                    raise ValueError(
                        f"gamma={gamma} requires a draft model; pass --draft-model "
                        "or use a preset"
                    )
                for length in lengths:
                    for prompt in prompts:
                        for repeat in range(repeats):
                            if max_runs is not None and executed >= max_runs:
                                return
                            spec = RunSpec(
                                backend=backend,
                                threads=int(thread_count),
                                gamma=int(gamma),
                                max_tokens=int(length),
                                prompt=prompt,
                                target_model=Path(target_model),
                                draft_model=(
                                    Path(draft_model)
                                    if draft_model is not None
                                    else None
                                ),
                                ctx_size=ctx_size
                                or estimate_ctx_size(len(prompt.text), length),
                                seed=seed,
                                repeat=repeat,
                                extra_args=tuple(extra_args),
                            )
                            executed += 1
                            yield spec


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_int_csv(value: str) -> List[int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected at least one integer")
    try:
        numbers = [int(part) for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer list: {value!r}")
    return numbers


def _parse_backend_csv(value: str) -> List[str]:
    parts = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected at least one backend")
    unknown = [part for part in parts if part not in BACKENDS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown backend(s): {', '.join(unknown)}")
    return parts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Same-engine llama.cpp pure-bandwidth benchmark across Mac CPU/Metal "
            "and Colab T4/L4/A100 CUDA (docs/research-plan.md §3.1)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--check-env", action="store_true", help="report binaries, versions, hardware and install hints")
    parser.add_argument("--summary", action="store_true", help="aggregate --out into configuration-level P50/P95 JSON and exit")
    parser.add_argument("--dry-run", action="store_true", help="print planned commands without executing")
    parser.add_argument("--prompts", help="external prompt JSONL")
    parser.add_argument("--out", default="results/llama-cpp-bench.jsonl", help="append-only JSONL output")
    parser.add_argument("--target-model", help="F16 GGUF target model")
    parser.add_argument("--draft-model", help="F16 GGUF draft model (required for gamma>0)")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="model pair preset resolved under --models-dir")
    parser.add_argument("--models-dir", default="models", help="directory for --preset GGUF files")
    parser.add_argument("--backends", type=_parse_backend_csv, default=None, help="comma list: cpu,metal,cuda (default: auto)")
    parser.add_argument("--threads", type=_parse_int_csv, default=list(CPU_THREADS), help="CPU thread counts (cpu backend only)")
    parser.add_argument("--gammas", type=_parse_int_csv, default=list(GAMMAS), help="draft lengths; 0 is the AR baseline")
    parser.add_argument("--lengths", type=_parse_int_csv, default=list(MAX_TOKENS), help="fixed generated token counts")
    parser.add_argument("--repeats", type=int, default=1, help="independent repeats per configuration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ctx-size", type=int, default=None, help="fixed context size (default: prompt estimate)")
    parser.add_argument("--timeout-s", type=float, default=900.0, help="per-request timeout")
    parser.add_argument("--binaries-dir", help="directory prepended to PATH for llama.cpp binaries")
    parser.add_argument("--max-runs", type=int, default=None, help="cap executed requests (smoke tests)")
    parser.add_argument("--limit-prompts", type=int, default=None, help="use only the first N prompts")
    parser.add_argument("--llama-arg", action="append", default=[], help="extra argv passed to llama.cpp (repeatable)")
    parser.add_argument("--hash-models", action="store_true", help="full SHA-256 of GGUF files (slow)")
    parser.add_argument("--no-gpu-probe", action="store_true", help="skip system_profiler/nvidia-smi")
    parser.add_argument("--retry-errors", action=argparse.BooleanOptionalAction, default=True, help="retry failed records on resume")
    parser.add_argument("--fsync", action=argparse.BooleanOptionalAction, default=True, help="fsync each JSONL append")
    parser.add_argument("--bench", action="store_true", help="also run llama-bench pp/tg anchors")
    parser.add_argument("--bench-only", action="store_true", help="only run llama-bench anchors")
    parser.add_argument("--bench-reps", type=int, default=3)
    parser.add_argument("--quiet", action="store_true", help="suppress per-request progress")
    return parser


def _resolve_models(args: argparse.Namespace) -> Tuple[Path, Optional[Path]]:
    if args.preset and args.target_model:
        raise SystemExit("--preset and --target-model are mutually exclusive")
    if args.preset:
        target_name, draft_name = PRESETS[args.preset]
        target = Path(args.models_dir) / target_name
        draft = Path(args.models_dir) / draft_name
    else:
        if not args.target_model:
            raise SystemExit("--target-model or --preset is required")
        target = Path(args.target_model)
        draft = Path(args.draft_model) if args.draft_model else None
    return target, draft


def _missing_model_message(path: Path, args: argparse.Namespace) -> str:
    lines = [f"model not found: {path}"]
    if args.preset and args.preset in PRESET_DOWNLOADS:
        lines.append("download it with:")
        lines.extend(f"  {command}" for command in PRESET_DOWNLOADS[args.preset])
    return "\n".join(lines)


def _print_progress(message: str, quiet: bool) -> None:
    if not quiet:
        print(message, file=sys.stderr, flush=True)


def diagnose_interrupted_line(path: os.PathLike) -> Optional[int]:
    """Return the byte length of a clean JSONL prefix, or None if the tail is bad.

    Used by callers that want to repair a process killed mid-append.  The
    benchmark itself never truncates data.
    """
    output = Path(path)
    if not output.exists():
        return None
    data = output.read_bytes()
    if not data or data.endswith(b"\n"):
        return None
    last_newline = data.rfind(b"\n")
    return last_newline + 1 if last_newline >= 0 else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_env:
        report = check_env(
            binaries_dir=args.binaries_dir,
            required=("cli", "speculative", "bench"),
            probe_gpu=not args.no_gpu_probe,
        )
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if report["ready"] else 1

    if args.summary:
        if not Path(args.out).exists():
            print(f"error: no records at {args.out}", file=sys.stderr)
            return 2
        records = load_records(args.out)
        print(
            json.dumps(
                {
                    "output": os.path.normpath(args.out),
                    "request_groups": summarize_records(records),
                    "bench_records": sum(
                        1 for record in records if record.get("record_type") == "bandwidth"
                    ),
                },
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        return 0

    if not args.prompts:
        if not args.bench_only:
            parser.error(
                "--prompts is required (except with --check-env/--bench-only)"
            )
        prompts: List[PromptCase] = []
    else:
        try:
            prompts = load_prompt_cases(args.prompts)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.limit_prompts is not None:
            prompts = prompts[: max(0, args.limit_prompts)]
        if not prompts:
            parser.error("no prompts selected")

    try:
        target, draft = _resolve_models(args)
        backends = args.backends or auto_backends()
        if args.max_runs is not None and args.max_runs <= 0:
            parser.error("--max-runs must be positive")
        if args.repeats <= 0:
            parser.error("--repeats must be positive")
        if args.timeout_s <= 0:
            parser.error("--timeout-s must be positive")
        if args.bench_reps <= 0:
            parser.error("--bench-reps must be positive")
        if args.ctx_size is not None and args.ctx_size <= 0:
            parser.error("--ctx-size must be positive")
        if any(thread <= 0 for thread in args.threads):
            parser.error("--threads must be positive")
        if args.bench_only:
            specs: List[RunSpec] = []
        else:
            if any(gamma > 0 for gamma in args.gammas) and draft is None:
                parser.error(
                    "--gammas contains gamma>0 but no --draft-model/--preset was given"
                )
            if any(gamma < 0 for gamma in args.gammas):
                parser.error("--gammas must be non-negative")
            if any(length <= 0 for length in args.lengths):
                parser.error("--lengths must be positive")
            specs = list(
                enumerate_specs(
                    prompts=prompts,
                    backends=backends,
                    threads=args.threads,
                    gammas=args.gammas,
                    lengths=args.lengths,
                    target_model=target,
                    draft_model=draft,
                    ctx_size=args.ctx_size,
                    seed=args.seed,
                    repeats=max(1, args.repeats),
                    extra_args=args.llama_arg,
                    max_runs=args.max_runs,
                )
            )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    binaries = find_binaries(args.binaries_dir)
    include_repeat = max(1, args.repeats) > 1
    completed = load_completed_keys(
        args.out,
        include_repeat=include_repeat,
        include_failed=not args.retry_errors,
    )

    if args.dry_run:
        planned = 0
        skipped = 0
        for spec in specs:
            key = spec.resume_key(include_repeat=include_repeat)
            skip = key in completed
            skipped += int(skip)
            planned += int(not skip)
            print(
                json.dumps(
                    {
                        "backend": spec.backend,
                        "threads": spec.threads,
                        "gamma": spec.gamma,
                        "max_tokens": spec.max_tokens,
                        "prompt_id": spec.prompt.prompt_id,
                        "engine": spec.engine,
                        "resume_skip": skip,
                        "argv": build_command(spec, binaries=binaries),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        if args.bench or args.bench_only:
            bench_binary = binaries.get("bench") or BINARY_NAMES["bench"]
            for backend in backends:
                thread_values = list(args.threads) if backend == "cpu" else [0]
                for thread_count in thread_values:
                    bench_key = (
                        "bench",
                        backend,
                        int(thread_count),
                        os.path.normpath(str(target)),
                        512,
                        128,
                    )
                    skip = bench_key in completed
                    skipped += int(skip)
                    planned += int(not skip)
                    argv = build_bench_command(
                        target,
                        backend,
                        thread_count,
                        reps=args.bench_reps,
                        binary=bench_binary,
                        extra_args=args.llama_arg,
                    )
                    print(
                        json.dumps(
                            {
                                "backend": backend,
                                "threads": thread_count,
                                "record_type": "bandwidth",
                                "resume_skip": skip,
                                "argv": argv,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    )
        print(
            f"dry-run: {planned} request(s) to run, {skipped} already complete, "
            f"output={args.out}",
            file=sys.stderr,
        )
        return 0

    needed_models = [target] + (
        [draft]
        if not args.bench_only
        and any(gamma > 0 for gamma in args.gammas)
        and draft
        else []
    )
    for model_path in needed_models:
        if not Path(model_path).exists():
            print(_missing_model_message(Path(model_path), args), file=sys.stderr)
            return 2
    if not args.bench_only:
        required_keys = set()
        if any(not spec.is_speculative for spec in specs):
            required_keys.add("cli")
        if any(spec.is_speculative for spec in specs):
            required_keys.add("speculative")
        missing = [
            BINARY_NAMES[key]
            for key in sorted(required_keys)
            if not binaries.get(key)
        ]
        if missing:
            print(
                "missing binaries: " + ", ".join(missing) + "\ninstall with:\n  "
                + "\n  ".join(install_hints()),
                file=sys.stderr,
            )
            return 2
    if (args.bench or args.bench_only) and not binaries.get("bench"):
        print(
            "llama-bench not found; install with:\n  "
            + "\n  ".join(install_hints()),
            file=sys.stderr,
        )
        return 2

    run_id = uuid.uuid4().hex[:12]
    hardware = collect_hardware(probe_gpu=not args.no_gpu_probe)
    target_info = file_fingerprint(target, include_sha256=args.hash_models)
    draft_info = (
        file_fingerprint(draft, include_sha256=args.hash_models)
        if draft is not None
        else None
    )
    versions = {
        key: binary_version(path) for key, path in binaries.items() if path
    }

    append_jsonl(
        args.out,
        {
            "schema_version": SCHEMA_VERSION,
            "record_type": "run",
            "run_id": run_id,
            "timestamp": _dt.datetime.now(tz=_dt.timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "argv": list(sys.argv if argv is None else [sys.argv[0], *argv]),
            "target": target_info,
            "draft": draft_info,
            "hardware": hardware,
            "engine_versions": versions,
            "prompt_count": len(prompts),
            "backends": backends,
            "gammas": args.gammas,
            "lengths": args.lengths,
        },
        fsync=args.fsync,
    )

    failures = 0
    executed = 0
    skipped = 0
    if not args.bench_only:
        for spec in specs:
            key = spec.resume_key(include_repeat=include_repeat)
            if key in completed:
                skipped += 1
                continue
            command = build_command(spec, binaries=binaries)
            _print_progress(
                f"[{executed + 1}/{len(specs)}] backend={spec.backend} "
                f"threads={spec.threads} gamma={spec.gamma} "
                f"L={spec.max_tokens} prompt={spec.prompt.prompt_id}",
                args.quiet,
            )
            run = run_process(command, timeout_s=args.timeout_s)
            record = build_record(
                spec,
                run,
                hardware=hardware,
                target_info=target_info,
                draft_info=draft_info,
                engine_version=versions.get(
                    "speculative" if spec.is_speculative else "cli"
                ),
                run_id=run_id,
            )
            append_jsonl(args.out, record, fsync=args.fsync)
            completed.add(key)
            executed += 1
            if record["status"] != "ok":
                failures += 1
                _print_progress(
                    f"  -> ERROR rc={record['returncode']} {record.get('error', '')}",
                    args.quiet,
                )
            else:
                goodput = record["goodput"]
                _print_progress(
                    f"  -> {record['decode_tokens_per_s']} tok/s, "
                    f"goodput={goodput.get('tokens_per_decode_s')} tok/s, "
                    f"accept={record['acceptance_rate']}",
                    args.quiet,
                )

    if args.bench or args.bench_only:
        bench_completed = {
            key
            for key in completed
            if isinstance(key, tuple) and key and key[0] == "bench"
        }
        for backend in backends:
            thread_values = list(args.threads) if backend == "cpu" else [0]
            for thread_count in thread_values:
                bench_key = (
                    "bench",
                    backend,
                    int(thread_count),
                    os.path.normpath(str(target)),
                    512,
                    128,
                )
                if bench_key in bench_completed:
                    skipped += 1
                    continue
                command = build_bench_command(
                    target,
                    backend,
                    thread_count,
                    reps=args.bench_reps,
                    binary=binaries.get("bench"),
                    extra_args=args.llama_arg,
                )
                _print_progress(
                    f"[bench] backend={backend} threads={thread_count} "
                    f"pp512/tg128 reps={args.bench_reps}",
                    args.quiet,
                )
                run = run_process(command, timeout_s=args.timeout_s)
                record = build_bench_record(
                    model=target,
                    backend=backend,
                    threads=thread_count,
                    n_prompt=512,
                    n_gen=128,
                    reps=args.bench_reps,
                    run=run,
                    target_info=target_info,
                    hardware=hardware,
                    engine_version=versions.get("bench"),
                    run_id=run_id,
                )
                append_jsonl(args.out, record, fsync=args.fsync)
                executed += 1
                if record["status"] != "ok":
                    failures += 1

    print(
        f"done: executed={executed} skipped={skipped} failures={failures} "
        f"output={args.out}",
        file=sys.stderr,
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

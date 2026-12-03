"""Stage 1.5: calibrate the operator-separated Roofline model on real L4 data.

Zero CCU, pure standard library (Python >= 3.9).  Reads only files already
committed to the repository -- no GPU, no network, no third-party package:

* ``results/v2_paper/hardware_profile_l4.json``
    measured streaming bandwidth ``BW_eff``, narrow-matrix efficiency
    ``F_eff(M)`` and ``lm_head`` wall times sampled over ``M = 1..128`` (the
    profile stores the eight powers of two; the model interpolates log-log
    between them), and the kernel launch cost ``tau_launch``;
* ``results/v2_paper/stage1_l4_results.json``
    HF SDPA vs vLLM Eager vs vLLM CUDA Graph at matched prompts (M1),
    the ``batch = 1..64`` knee at ``gamma = 3`` (identical and diverse
    prompts), and the ``gamma in {0,1,2,3,5,8}`` sweeps for M1 and M2.

What this script does
---------------------
1. Re-extracts the *real* engine overheads from the logs: AR step cost,
   spec-round cost and per-round delivered tokens, separately for HF SDPA,
   vLLM Eager and vLLM CUDA Graph, plus the empirical position-prefix
   survival curve behind ``mu(gamma) = 1 + sum_j S_j``.
2. Fits a small, dimensionally explicit parameter set on a deliberately tiny
   *calibration* subset only (M1, vLLM CUDA Graph, ``gamma in {0, 3}``,
   ``B in {1, 4, 16}``).
3. Holds out configurations (not prompts); the natural-length predictions
   are conditioned on the measured output length, not available at arrival:
     * unseen draft lengths M1 ``gamma in {1, 2, 5, 8}``;
     * unseen batch sizes ``B in {2, 8, 32, 64}`` and the measured vs
       predicted ``B_crit`` (identical-prompt and heterogeneous prompt mixes);
     * zero-shot transfer to M2 (``Qwen2.5-3B + 0.5B``), including whether
       ``gamma*`` moves from 3 to 5 and whether short outputs (the NQ-Open
       regime) cross ``1.0x``.
   Every held-out number is compared against the repository's
   :class:`roofline_model.LookupTableBaseline` with eight records (not an
   equal-measurement-budget comparison).
4. Applies explicit Stage 2-3 Go/No-Go gates and writes the structured report
   to ``results/v2_paper/stage1_l4_calibration.json``.

Cost model (per decode step / per speculative round)
----------------------------------------------------
``T_linear(M) = max(W_linear / BW_eff, C_linear(M) / F_eff(M))``
``T_head(M)   = measured lm_head time (M <= 128) or the same max() form``
``T_attn(B,t,k) = kv_bytes * (sum_i t_i + B*k) / BW_attn``
``T_step(model,B,t,k) = T_linear + T_head + T_attn + tau_step(B)``
``tau_step(B) = tau0 + tau_seq * B``     (per-engine-step, host/scheduler cost)
``T_AR(B,t) = T_step(target,B,t,1)``
``T_round(B,t,gamma) = sum_{j<gamma} T_step(draft,B,t+j,1)
                        + T_step(target,B,t,gamma+1)
                        + tau_step(B) + tau_round_seq * B + tau_launch``

``tau_round_seq`` is the per-sequence verification/sampling surcharge of a
speculative round; measuring it separately keeps AR and spec overheads from
being conflated.  Prefill is modelled as a measured throughput
``T_prefill(B) = B * t0 / R_prefill`` so that end-to-end goodput and the
``B_crit`` crossing can be predicted without pretending decode lives alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import roofline_model as rm  # noqa: E402  (stdlib-only sibling module)

SCHEMA = "stage1-l4-calibration/v1"
PROFILE_PATH = REPO_ROOT / "results" / "v2_paper" / "hardware_profile_l4.json"
RESULTS_PATH = REPO_ROOT / "results" / "v2_paper" / "stage1_l4_results.json"
OUTPUT_PATH = REPO_ROOT / "results" / "v2_paper" / "stage1_l4_calibration.json"

#: Calibration budget: the only conditions allowed to influence fitted
#: parameters.  Everything else is held out (see ``holdout_split``).
CAL_GAMMAS: Tuple[int, ...] = (0, 3)
CAL_BATCHES: Tuple[int, ...] = (1, 4, 16)
HELD_OUT_GAMMAS: Tuple[int, ...] = (1, 2, 5, 8)
HELD_OUT_BATCHES: Tuple[int, ...] = (2, 8, 32, 64)
GAMMA_GRID: Tuple[int, ...] = (0, 1, 2, 3, 5, 8)
BATCH_GRID: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
BATCH_KINDS: Tuple[str, ...] = ("identical", "diverse")

#: ``F_eff(M)`` is measured for four model shapes and is close to shape
#: invariant (within ~5% across hidden sizes 1536..3584), so the 0.5B draft --
#: which ``profile_hardware.py`` does not profile -- borrows the 1.5B curve.
DRAFT_MODEL = "qwen2.5-0.5b-instruct"
DRAFT_F_EFF_SOURCE = "qwen2.5-1.5b-instruct"
M1 = "qwen2.5-1.5b-instruct"
M2 = "qwen2.5-3b-instruct"

#: Explicit a-priori Stage 2-3 gates (see ``build_gates``).  Values are chosen
#: before looking at the held-out numbers: 10% MAPE is a useful predictor, 12%
#: is allowed on the gamma axis because the survival tail ``S_j, j>3`` is not
#: identifiable from gamma=3-only calibration data, and a quarter-octave
#: (~25%) is the tightest meaningful tolerance for an integer ``B_crit``.
GATE_MAX_MAPE_E2E = 0.10
GATE_MAX_MAPE_GAMMA = 0.12
GATE_MAX_DIRECTION_ERROR = 0.10
GATE_MAX_B_CRIT_REL_ERROR = 0.25
GATE_MAX_LOOKUP_MAPE_RATIO = 0.75


# ---------------------------------------------------------------------------
# small deterministic statistics helpers
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))



def _relative_error(predicted: float, measured: float) -> Optional[float]:
    if measured == 0.0 or predicted is None or not math.isfinite(predicted):
        return None
    return predicted / measured - 1.0


def _log_linear_crossing(points: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Interpolate ``speedup(B) == 1`` in ``log2(B)`` over a monotone segment."""
    ordered = sorted(points)
    if len(ordered) == 1:
        return ordered[0][0] if ordered[0][1] == 1.0 else None
    for (b0, s0), (b1, s1) in zip(ordered, ordered[1:]):
        if (s0 - 1.0) == 0.0:
            return b0
        if (s1 - 1.0) == 0.0:
            return b1
        if (s0 - 1.0) * (s1 - 1.0) < 0.0:
            frac = (1.0 - s0) / (s1 - s0)
            return float(2.0 ** (math.log2(b0) + frac * (math.log2(b1) - math.log2(b0))))
    return None


def _argmax(values: Mapping[int, float]) -> Optional[int]:
    if not values:
        return None
    return max(values, key=lambda key: (values[key], -key))


def _model_key(model_id: str) -> str:
    """``Qwen/Qwen2.5-1.5B-Instruct`` -> ``qwen2.5-1.5b-instruct``."""
    return model_id.split("/")[-1].lower()


# ---------------------------------------------------------------------------
# 1. hardware profile: BW_eff, F_eff(M), lm_head, tau_launch, attn bandwidth
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelShape:
    name: str
    n_layers: int
    hidden: int
    n_kv_heads: int
    head_dim: int
    layer_params: int
    head_params: int

    @property
    def linear_weight_bytes(self) -> float:
        return 2.0 * self.layer_params

    @property
    def head_weight_bytes(self) -> float:
        return 2.0 * self.head_params

    @property
    def kv_bytes_per_token(self) -> float:
        return 2.0 * self.n_layers * self.n_kv_heads * self.head_dim * 2.0


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    precision: str
    peak_flops_s: float
    bw_eff_bytes_s: float
    tau_launch_s: float
    f_eff_points: Mapping[str, Tuple[Tuple[float, float], ...]]
    lm_head_seconds: Mapping[str, Mapping[int, float]]
    attn_bandwidth_bytes_s: Mapping[str, float]
    shapes: Mapping[str, ModelShape]
    source_sha256: str

    def f_eff(self, model: str, tokens: float) -> float:
        """Measured ``F_eff(M)`` with log-log interpolation and capped extrapolation."""
        key = model if model in self.f_eff_points else DRAFT_F_EFF_SOURCE
        points = self.f_eff_points[key]
        m = max(float(tokens), 1e-9)
        if m <= points[0][0]:
            return points[0][1] * (m / points[0][0])
        if m >= points[-1][0]:
            (x0, y0), (x1, y1) = points[-2], points[-1]
            slope = math.log(y1 / y0) / math.log(x1 / x0)
            return min(y1 * (m / x1) ** slope, 0.90 * self.peak_flops_s)
        hi = 1
        while points[hi][0] < m:
            hi += 1
        x0, y0 = points[hi - 1]
        x1, y1 = points[hi]
        frac = math.log(m / x0) / math.log(x1 / x0)
        return math.exp(math.log(y0) + frac * (math.log(y1) - math.log(y0)))

    def head_seconds(self, model: str, tokens: float) -> float:
        """Measured ``lm_head`` wall time, or the same ``max(mem, compute)`` form.

        The profile measured ``lm_head`` at the eight powers of two in
        ``M in 1..128``; between samples this interpolates in log space, and
        above the last sample the bandwidth term stays constant while the FLOP
        term grows with ``M``.
        """
        shape = self.shapes[model]
        m = max(float(tokens), 1.0)
        measured = self.lm_head_seconds.get(model)
        if measured and m <= max(measured):
            keys = sorted(measured)
            if m <= keys[0]:
                return measured[keys[0]] * m / keys[0]
            lo = max(k for k in keys if k <= m)
            hi = min(k for k in keys if k >= m)
            if lo == hi:
                return measured[lo]
            frac = (m - lo) / (hi - lo)
            return measured[lo] * (measured[hi] / measured[lo]) ** frac
        memory = shape.head_weight_bytes / self.bw_eff_bytes_s
        compute = 2.0 * shape.head_params * m / self.f_eff(model, m)
        return max(memory, compute)

    def attn_bandwidth(self, model: str) -> float:
        if model in self.attn_bandwidth_bytes_s:
            return self.attn_bandwidth_bytes_s[model]
        return self.attn_bandwidth_bytes_s[DRAFT_F_EFF_SOURCE]

    # -- operator model ---------------------------------------------------
    def t_linear(self, model: str, tokens: float) -> float:
        shape = self.shapes[model]
        memory = shape.linear_weight_bytes / self.bw_eff_bytes_s
        compute = 2.0 * shape.layer_params * float(tokens) / self.f_eff(model, tokens)
        return max(memory, compute)

    def t_attn(self, model: str, batch: int, context_tokens: float, k: float) -> float:
        shape = self.shapes[model]
        bytes_moved = shape.kv_bytes_per_token * (context_tokens + batch * k)
        return bytes_moved / self.attn_bandwidth(model)

    def step_base(self, model: str, batch: int, context_tokens: float, k: float) -> float:
        tokens = float(batch) * float(k)
        return (self.t_linear(model, tokens)
                + self.head_seconds(model, tokens)
                + self.t_attn(model, batch, context_tokens, k))

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "precision": self.precision,
            "peak_tflops": self.peak_flops_s / 1e12,
            "bw_eff_GB_s": self.bw_eff_bytes_s / 1e9,
            "tau_launch_us": self.tau_launch_s * 1e6,
            "attn_bandwidth_GB_s": {
                key: value / 1e9 for key, value in self.attn_bandwidth_bytes_s.items()
            },
            "f_eff_tflops": {
                key: {str(int(m)): value / 1e12 for m, value in points}
                for key, points in self.f_eff_points.items()
            },
            "lm_head_measured_ms": {
                key: {str(m): 1e3 * value for m, value in sorted(values.items())}
                for key, values in self.lm_head_seconds.items()
            },
            "source_sha256": self.source_sha256,
        }


def _pick_precision(profile: Mapping[str, object],
                    preferred: str) -> Mapping[str, object]:
    precisions = profile["gemm"]["precisions"]  # type: ignore[index]
    for precision in precisions:
        if precision.get("precision") == preferred:
            return precision
    return precisions[0]


def load_profile(path: Path = PROFILE_PATH,
                 precision: str = "bfloat16") -> HardwareProfile:
    profile = json.loads(Path(path).read_text())
    block = _pick_precision(profile, precision)
    points: Dict[str, Tuple[Tuple[float, float], ...]] = {}
    heads: Dict[str, Dict[int, float]] = {}
    shapes: Dict[str, ModelShape] = {}
    attn = profile["attention_kv"]["models"]
    for name, model in block["models"].items():
        measured = model.get("F_eff_tflops") or {}
        points[name] = tuple(
            sorted((float(m), float(value) * 1e12) for m, value in measured.items())
        )
        heads[name] = {
            int(m): float(shape["lm_head"]["seconds"])
            for m, shape in model["per_shape"].items()
            if shape.get("lm_head") and shape["lm_head"].get("seconds") is not None
        }
        first = model["per_shape"]["1"]
        layer_params_per_layer = int(round(sum(
            first[op]["flops"]
            for op in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
        ) / 2.0))
        head_params = int(round(first["lm_head"]["flops"] / 2.0))
        meta = attn[name]
        shapes[name] = ModelShape(
            name=name,
            n_layers=int(meta["num_hidden_layers"]),
            hidden=int(model["hidden_size"]),
            n_kv_heads=int(meta["num_key_value_heads"]),
            head_dim=int(meta["head_dim"]),
            layer_params=layer_params_per_layer * int(meta["num_hidden_layers"]),
            head_params=head_params,
        )

    # The 0.5B draft is not profiled: take its shape from the roofline module and
    # borrow the 1.5B F_eff curve (documented shape invariance above).
    draft = rm.QWEN_SPECS["Qwen2.5-0.5B-Instruct"]
    shapes[DRAFT_MODEL] = ModelShape(
        name=DRAFT_MODEL,
        n_layers=int(draft["n_layers"]),
        hidden=int(draft["hidden"]),
        n_kv_heads=int(draft["n_kv_heads"]),
        head_dim=int(draft["head_dim"]),
        layer_params=int(draft["layer_params"]),
        head_params=int(draft["lm_head_params"]),
    )

    attn_bw: Dict[str, float] = {}
    for name in (M1, M2):
        meta = attn[name]
        contexts = sorted(int(c) for c in meta["points"])
        max_context = contexts[-1]
        point = meta["points"][str(max_context)]
        seconds = float(point["attn_ms_full_cache_extrapolated"]) / 1e3
        attn_bw[name] = shapes[name].kv_bytes_per_token * max_context / seconds

    streaming = profile["streaming_bandwidth"]
    return HardwareProfile(
        name=str(profile["environment"]["gpu"]["name"]),
        precision=str(block.get("precision", precision)),
        peak_flops_s=float(profile["gemm"]["precisions"][0]["peak_tflops"]) * 1e12,
        bw_eff_bytes_s=float(streaming["bw_eff_GB_s"]) * 1e9,
        tau_launch_s=float(profile["launch_overhead"]["tau_launch_us"]) * 1e-6,
        f_eff_points=points,
        lm_head_seconds=heads,
        attn_bandwidth_bytes_s=attn_bw,
        shapes=shapes,
        source_sha256=_sha256(Path(path)),
    )


# ---------------------------------------------------------------------------
# 2. measurement extraction (one ``Condition`` = one engine configuration)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    """One measured engine configuration, reduced to comparable statistics."""

    label: str
    kind: str                 # "sequential" (B=1 prompts) or "batch"
    batch_kind: str           # "engine", "identical" or "diverse"
    batch: int
    gamma: int
    engine: str
    wall_seconds: float
    ttft_seconds: float       # sum for sequential runs, max for a batch
    goodput_tokens: float
    rounds_max: float
    rounds_total: float
    mean_prompt_tokens: float
    mean_output_tokens: float
    mean_commit_per_round: float
    n_requests: int
    source: str

    @property
    def ttft_available(self) -> bool:
        return self.engine != "hf_sdpa"

    @property
    def decode_seconds(self) -> float:
        return max(self.wall_seconds - self.ttft_seconds, 1e-9)

    @property
    def latency_ms(self) -> float:
        """Per-request wall latency: a batch request waits for the whole batch."""
        if self.kind == "batch":
            return 1e3 * self.wall_seconds
        return 1e3 * self.wall_seconds / max(self.n_requests, 1)

    @property
    def e2e_goodput(self) -> float:
        return self.goodput_tokens / self.wall_seconds

    @property
    def decode_goodput(self) -> float:
        return self.goodput_tokens / self.decode_seconds

    @property
    def round_seconds(self) -> float:
        return self.decode_seconds / self.rounds_max

    @property
    def context_tokens(self) -> float:
        return self.mean_prompt_tokens + 0.5 * self.mean_output_tokens

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "kind": self.kind,
            "batch_kind": self.batch_kind,
            "batch": self.batch,
            "gamma": self.gamma,
            "engine": self.engine,
            "wall_seconds": self.wall_seconds,
            "ttft_seconds": self.ttft_seconds,
            "goodput_tokens": self.goodput_tokens,
            "rounds_max": self.rounds_max,
            "rounds_total": self.rounds_total,
            "mean_prompt_tokens": self.mean_prompt_tokens,
            "mean_output_tokens": self.mean_output_tokens,
            "mean_commit_per_round": self.mean_commit_per_round,
            "e2e_goodput_tok_s": self.e2e_goodput,
            "decode_goodput_tok_s": self.decode_goodput,
            "round_ms": 1e3 * self.round_seconds,
            "latency_ms": self.latency_ms,
            "ttft_available": self.ttft_available,
            "source": self.source,
        }


def _sequential_condition(label: str, engine: str, gamma: int,
                          requests: Sequence[Mapping[str, object]],
                          batch_kind: str = "engine", source: str = "") -> Condition:
    wall = sum(float(row["seconds"]) for row in requests)
    goodput = sum(float(row["goodput_tokens"]) for row in requests)
    rounds = sum(float(row["rounds"]) for row in requests)
    if requests and requests[0].get("ttft_ms") is not None:
        ttft = sum(float(row["ttft_ms"]) / 1e3 for row in requests)
    else:
        # HF records never logged TTFT, so decode and wall cost are identical
        # here and the reported step cost is an upper bound (prefill included).
        ttft = 0.0
    return Condition(
        label=label,
        kind="sequential",
        batch_kind=batch_kind,
        batch=1,
        gamma=int(gamma),
        engine=engine,
        wall_seconds=wall,
        ttft_seconds=ttft,
        goodput_tokens=goodput,
        rounds_max=rounds,
        rounds_total=rounds,
        mean_prompt_tokens=_mean([float(row["prompt_tokens"]) for row in requests]),
        mean_output_tokens=_mean([float(row["raw_tokens"]) for row in requests]),
        mean_commit_per_round=(
            sum(float(row["raw_tokens"]) for row in requests) / rounds
            if rounds else float("nan")),
        n_requests=len(requests),
        source=source,
    )


def _batch_condition(label: str, engine: str, gamma: int, batch_kind: str,
                     batch: int, reps: Sequence[Mapping[str, object]],
                     source: str = "") -> Condition:
    walls = [float(rep["wall_seconds"]) for rep in reps]
    requests = [row for rep in reps for row in rep["requests"]]
    goodput = _mean([float(rep["total_goodput_tokens"]) for rep in reps])
    ttft = max(float(row["ttft_ms"]) / 1e3 for row in requests)
    rounds_max = max(float(row["rounds"]) for row in requests)
    rounds_mean = _mean([float(row["rounds"]) for row in requests])
    raw_total = _mean([float(rep["total_raw_tokens"]) for rep in reps])
    return Condition(
        label=label,
        kind="batch",
        batch_kind=batch_kind,
        batch=int(batch),
        gamma=int(gamma),
        engine=engine,
        wall_seconds=_mean(walls),
        ttft_seconds=ttft,
        goodput_tokens=goodput,
        rounds_max=rounds_max,
        rounds_total=rounds_mean * len(requests),
        mean_prompt_tokens=_mean([float(row["prompt_tokens"]) for row in requests]),
        mean_output_tokens=_mean([float(row["raw_tokens"]) for row in requests]),
        mean_commit_per_round=raw_total / (batch * rounds_mean),
        n_requests=int(batch),
        source=source,
    )


@dataclass(frozen=True)
class Stage1Results:
    engine_axis: Tuple[Condition, ...]
    batch_knee: Tuple[Condition, ...]
    gamma_sweep_m1: Mapping[int, Condition]
    gamma_sweep_m2: Mapping[int, Condition]
    hf_matched_m1: Mapping[int, Condition]
    commits_gamma3: Tuple[int, ...]
    raw: Mapping[str, object]
    source_sha256: str

    @property
    def record_counts(self) -> dict:
        return {
            "engine_axis": len(self.engine_axis),
            "batch_knee": len(self.batch_knee),
            "gamma_sweep_m1": len(self.gamma_sweep_m1),
            "gamma_sweep_m2": len(self.gamma_sweep_m2),
            "hf_matched_m1": len(self.hf_matched_m1),
            "commits_gamma3": len(self.commits_gamma3),
        }


def load_stage1_results(path: Path = RESULTS_PATH) -> Stage1Results:
    payload = json.loads(Path(path).read_text())
    vllm = payload["vllm"]
    engine_axis: List[Condition] = []
    for row in vllm["engine_axis_m1"]:
        engine = "vllm_cuda_graph" if row["cudagraph_mode"] == "DEFAULT" else "vllm_eager"
        engine_axis.append(_sequential_condition(
            f"{engine}-g{row['gamma']}", engine, int(row["gamma"]), row["requests"],
            source="vllm.engine_axis_m1"))
    batch_knee: List[Condition] = []
    for row in vllm["batch_knee_m1"]:
        engine = "vllm_cuda_graph" if row["cudagraph_mode"] == "DEFAULT" else "vllm_eager"
        batch_knee.append(_batch_condition(
            f"batch-{row['batch_kind']}-B{row['batch_size']}-g{row['gamma']}",
            engine, int(row["gamma"]), str(row["batch_kind"]), int(row["batch_size"]),
            row["reps"], source="vllm.batch_knee_m1"))
    gamma_m1 = {
        int(row["gamma"]): _sequential_condition(
            f"m1-g{row['gamma']}", "vllm_cuda_graph", int(row["gamma"]),
            row["requests"], source="vllm.gamma_sweep_m1")
        for row in vllm["gamma_sweep_m1"]
    }
    gamma_m2 = {
        int(row["gamma"]): _sequential_condition(
            f"m2-g{row['gamma']}", "vllm_cuda_graph", int(row["gamma"]),
            row["requests"], source="vllm.gamma_sweep_m2")
        for row in vllm["gamma_sweep_m2"]
    }
    hf: Dict[int, List[Mapping[str, object]]] = {}
    for row in payload["hf_matched_m1"]:
        hf.setdefault(int(row["gamma"]), []).append(row)
    hf_conditions = {
        gamma: _sequential_condition(
            f"hf-g{gamma}", "hf_sdpa", gamma, rows, source="hf_matched_m1")
        for gamma, rows in sorted(hf.items())
    }
    commits: List[int] = []
    for condition in engine_axis:
        if condition.engine != "vllm_cuda_graph" or condition.gamma != 3:
            continue
        for row in vllm["engine_axis_m1"]:
            if row["cudagraph_mode"] == "DEFAULT" and int(row["gamma"]) == 3:
                for request in row["requests"]:
                    commits.extend(int(value) for value in request["commits_per_round"])
    return Stage1Results(
        engine_axis=tuple(engine_axis),
        batch_knee=tuple(batch_knee),
        gamma_sweep_m1=gamma_m1,
        gamma_sweep_m2=gamma_m2,
        hf_matched_m1=hf_conditions,
        commits_gamma3=tuple(commits),
        raw=payload,
        source_sha256=_sha256(Path(path)),
    )


def _batch_lookup(results: Stage1Results, batch_kind: str, batch: int,
                  gamma: int) -> Condition:
    for condition in results.batch_knee:
        if (condition.batch_kind == batch_kind and condition.batch == batch
                and condition.gamma == gamma):
            return condition
    raise KeyError(f"missing batch condition {batch_kind} B={batch} gamma={gamma}")


def _engine_condition(results: Stage1Results, engine: str, gamma: int) -> Condition:
    for condition in results.engine_axis:
        if condition.engine == engine and condition.gamma == gamma:
            return condition
    raise KeyError(f"missing engine condition {engine} gamma={gamma}")


# ---------------------------------------------------------------------------
# 3. survival curve from real per-round commits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurvivalFit:
    gamma: int
    rounds: int
    survival: Tuple[float, ...]      # S_1..S_gamma
    hazard: Tuple[float, ...]        # p_1..p_gamma
    tail_ratio: float
    measured_mean_yield: float

    def prefix_survival(self, gamma: int) -> rm.PrefixSurvival:
        """``PrefixSurvival`` for another gamma, reusing the measured prefix."""
        hazards = list(self.hazard[:gamma])
        while len(hazards) < gamma:
            hazards.append(self.tail_ratio)
        return rm.PrefixSurvival(tuple(hazards))

    def mean_yield(self, gamma: int) -> float:
        return self.prefix_survival(gamma).mean_yield()

    def as_dict(self) -> dict:
        return {
            "calibration_gamma": self.gamma,
            "calibration_rounds": self.rounds,
            "survival_curve": list(self.survival),
            "hazard_curve": list(self.hazard),
            "tail_ratio": self.tail_ratio,
            "measured_mean_yield": self.measured_mean_yield,
            "mean_yield": {str(g): self.mean_yield(g) for g in GAMMA_GRID if g > 0},
        }


def fit_survival(commits: Sequence[int], gamma: int = 3) -> SurvivalFit:
    """Estimate ``S_j = P(A >= j)`` from the logged per-round commit counts.

    ``Y = A + 1`` tokens are committed when ``A`` drafts survive, so
    ``S_j = P(Y >= j + 1)``.  The measured prefix covers ``j <= gamma``; the
    unidentifiable tail ``j > gamma`` is extended geometrically at
    ``q = sqrt(S_gamma / S_1)`` (a slope that uses both endpoints instead of
    over-fitting the last adjacent ratio).
    """
    if not commits:
        raise ValueError("no per-round commit data to fit survival")
    total = len(commits)
    survival = tuple(
        sum(1 for value in commits if value >= position + 2) / total
        for position in range(gamma)
    )
    hazard = tuple(
        survival[0] if index == 0 else survival[index] / survival[index - 1]
        for index in range(gamma)
    )
    tail = math.sqrt(max(survival[-1], 1e-12) / max(survival[0], 1e-12))
    return SurvivalFit(
        gamma=gamma,
        rounds=total,
        survival=survival,
        hazard=hazard,
        tail_ratio=min(max(tail, 0.05), 0.995),
        measured_mean_yield=sum(commits) / total,
    )


# ---------------------------------------------------------------------------
# 4. calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration:
    hardware: HardwareProfile
    survival: SurvivalFit
    tau_step_base_s: float
    tau_step_per_seq_s: float
    tau_round_per_seq_s: float
    prefill_rate_ar_tok_s: float
    prefill_rate_spec_tok_s: float
    mu_by_batch_kind: Mapping[str, float]
    fit: Mapping[str, object] = field(default_factory=dict)

    # -- cost model -------------------------------------------------------
    def tau_step(self, batch: int) -> float:
        return self.tau_step_base_s + self.tau_step_per_seq_s * float(batch)

    def ar_step(self, model: str, batch: int, context_tokens: float) -> float:
        return (self.hardware.step_base(model, batch, context_tokens, 1.0)
                + self.tau_step(batch))

    def round_seconds(self, model: str, batch: int, context_tokens: float,
                      gamma: int) -> float:
        return (_operator_round_seconds(
                    self.hardware, model, batch, context_tokens, gamma)
                + self.tau_step(batch)
                + self.tau_round_per_seq_s * float(batch)
                + self.hardware.tau_launch_s)

    # -- predictions ------------------------------------------------------
    def ar_seconds(self, model: str, batch: int, prompt_tokens: float,
                   output_tokens: float) -> float:
        context = prompt_tokens + 0.5 * output_tokens
        return (batch * prompt_tokens / self.prefill_rate_ar_tok_s
                + max(output_tokens - 1.0, 0.0) * self.ar_step(model, batch, context))

    def spec_seconds(self, model: str, batch: int, prompt_tokens: float,
                     output_tokens: float, gamma: int,
                     survival: Optional[rm.PrefixSurvival] = None) -> float:
        curve = survival or self.survival.prefix_survival(gamma)
        context = prompt_tokens + 0.5 * output_tokens
        return (batch * prompt_tokens / self.prefill_rate_spec_tok_s
                + curve_expect_rounds(curve, output_tokens)
                * self.round_seconds(model, batch, context, gamma))

    def speedup_e2e(self, model: str, batch: int, prompt_tokens: float,
                    output_tokens: float, gamma: int,
                    survival: Optional[rm.PrefixSurvival] = None) -> float:
        if gamma == 0:
            return 1.0
        ar = self.ar_seconds(model, batch, prompt_tokens, output_tokens)
        spec = self.spec_seconds(
            model, batch, prompt_tokens, output_tokens, gamma, survival)
        return ar / spec

    def speedup_decode(self, model: str, batch: int, prompt_tokens: float,
                       output_tokens: float, gamma: int,
                       mean_yield: Optional[float] = None) -> float:
        if gamma == 0:
            return 1.0
        context = prompt_tokens + 0.5 * output_tokens
        mu = mean_yield if mean_yield is not None else self.survival.mean_yield(gamma)
        return (mu * self.ar_step(model, batch, context)
                / self.round_seconds(model, batch, context, gamma))

    def as_dict(self) -> dict:
        return {
            "tau_step_base_ms": 1e3 * self.tau_step_base_s,
            "tau_step_per_seq_ms": 1e3 * self.tau_step_per_seq_s,
            "tau_round_per_seq_ms": 1e3 * self.tau_round_per_seq_s,
            "prefill_rate_ar_tok_s": self.prefill_rate_ar_tok_s,
            "prefill_rate_spec_tok_s": self.prefill_rate_spec_tok_s,
            "mu_by_batch_kind": dict(self.mu_by_batch_kind),
            "survival": self.survival.as_dict(),
            "fit": dict(self.fit),
        }


def curve_expect_rounds(curve: rm.PrefixSurvival, target_tokens: float) -> float:
    """``E[R(L)]`` for ``R(L) = inf{r : sum_{u<=r} Y_u >= L - 1}`` by exact DP."""
    need = max(int(math.ceil(target_tokens)) - 1, 0)
    if need <= 0:
        return 0.0
    distribution = curve.commit_distribution()
    alive: Dict[int, float] = {0: 1.0}
    expected = 0.0
    for round_index in range(1, need + 1):
        following: Dict[int, float] = {}
        for committed, mass in alive.items():
            for yielded, probability in distribution:
                if probability <= 0.0:
                    continue
                done = committed + yielded
                if done >= need:
                    expected += mass * probability * round_index
                else:
                    following[done] = following.get(done, 0.0) + mass * probability
        alive = following
        if not alive:
            break
    return expected


def _least_squares_through_origin(xs: Sequence[float], ys: Sequence[float]) -> float:
    denominator = sum(x * x for x in xs)
    if denominator == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(xs, ys)) / denominator


def calibration_conditions(results: Stage1Results) -> List[Condition]:
    """The *only* conditions allowed to influence fitted parameters."""
    conditions: List[Condition] = []
    for engine in ("vllm_cuda_graph",):
        for gamma in CAL_GAMMAS:
            conditions.append(_engine_condition(results, engine, gamma))
    for batch_kind in BATCH_KINDS:
        for batch in CAL_BATCHES:
            for gamma in CAL_GAMMAS:
                conditions.append(_batch_lookup(results, batch_kind, batch, gamma))
    return conditions


def fit_calibration(hardware: HardwareProfile, results: Stage1Results) -> Calibration:
    survival = fit_survival(results.commits_gamma3, gamma=3)
    conditions = calibration_conditions(results)

    # (1) AR per-engine-step overhead tau_step(B) = tau0 + tau_seq * B.
    ar_rows = [c for c in conditions if c.gamma == 0]
    xs = [1.0 for _ in ar_rows]
    bs = [float(c.batch) for c in ar_rows]
    ys = [
        c.round_seconds - hardware.step_base(M1, c.batch, c.context_tokens, 1.0)
        for c in ar_rows
    ]
    n = len(ar_rows)
    sxx, sxb, sbb = n, sum(bs), sum(b * b for b in bs)
    sxy, sby = sum(ys), sum(b * y for b, y in zip(bs, ys))
    denominator = sxx * sbb - sxb * sxb
    tau0 = (sxy * sbb - sxb * sby) / denominator
    tau_seq = (sxx * sby - sxy * sxb) / denominator

    # (2) per-sequence spec-round surcharge, holding tau_step(B) fixed.
    spec_rows = [c for c in conditions if c.gamma == 3]
    residuals = []
    for condition in spec_rows:
        draft = sum(
            hardware.step_base(
                DRAFT_MODEL, condition.batch, condition.context_tokens + j, 1.0)
            for j in range(condition.gamma)
        )
        verify = hardware.step_base(M1, condition.batch, condition.context_tokens,
                                    float(condition.gamma + 1))
        residuals.append(
            condition.round_seconds - draft - verify
            - (tau0 + tau_seq * condition.batch) - hardware.tau_launch_s
        )
    tau_round_seq = _least_squares_through_origin(
        [float(c.batch) for c in spec_rows], residuals)

    # (3) prefill throughputs from the measured long-batch TTFT.
    prefill_rows = [c for c in conditions if c.kind == "batch"]
    ar_prefill = [c for c in prefill_rows if c.gamma == 0]
    spec_prefill = [c for c in prefill_rows if c.gamma == 3]
    prefill_rate_ar = 1.0 / _least_squares_through_origin(
        [c.batch * c.mean_prompt_tokens for c in ar_prefill],
        [c.ttft_seconds for c in ar_prefill],
    )
    prefill_rate_spec = 1.0 / _least_squares_through_origin(
        [c.batch * c.mean_prompt_tokens for c in spec_prefill],
        [c.ttft_seconds for c in spec_prefill],
    )

    # (4) acceptance of the two prompt mixes at the calibration gamma.  The
    #     "diverse" mix at B=1 repeats a single prompt, so it carries no
    #     diversity information; average only B in {4, 16} for that mix.
    mu_by_kind: Dict[str, float] = {}
    for batch_kind in BATCH_KINDS:
        batches = [b for b in CAL_BATCHES if not (batch_kind == "diverse" and b == 1)]
        values = [
            _batch_lookup(results, batch_kind, batch, 3).mean_commit_per_round
            for batch in batches
        ]
        mu_by_kind[batch_kind] = _mean(values)

    calibration = Calibration(
        hardware=hardware,
        survival=survival,
        tau_step_base_s=tau0,
        tau_step_per_seq_s=tau_seq,
        tau_round_per_seq_s=tau_round_seq,
        prefill_rate_ar_tok_s=prefill_rate_ar,
        prefill_rate_spec_tok_s=prefill_rate_spec,
        mu_by_batch_kind=mu_by_kind,
    )

    def mape(values: Sequence[float], measured: Sequence[float]) -> float:
        return rm.mape(values, measured)

    ar_measured = [c.round_seconds for c in ar_rows]
    ar_predicted = [calibration.ar_step(M1, c.batch, c.context_tokens) for c in ar_rows]
    spec_measured = [c.round_seconds for c in spec_rows]
    spec_predicted = [
        calibration.round_seconds(M1, c.batch, c.context_tokens, c.gamma)
        for c in spec_rows
    ]
    prefill_measured = [c.ttft_seconds for c in prefill_rows]
    prefill_predicted = [
        c.batch * c.mean_prompt_tokens / (
            calibration.prefill_rate_ar_tok_s if c.gamma == 0
            else calibration.prefill_rate_spec_tok_s)
        for c in prefill_rows
    ]
    fit = {
        "n_conditions": len(conditions),
        "ar_step_mape": mape(ar_predicted, ar_measured),
        "spec_round_mape": mape(spec_predicted, spec_measured),
        "prefill_mape": mape(prefill_predicted, prefill_measured),
        "ar_step_rows": [
            {"label": c.label, "measured_ms": 1e3 * m, "predicted_ms": 1e3 * p}
            for c, m, p in zip(ar_rows, ar_measured, ar_predicted)
        ],
        "spec_round_rows": [
            {"label": c.label, "measured_ms": 1e3 * m, "predicted_ms": 1e3 * p}
            for c, m, p in zip(spec_rows, spec_measured, spec_predicted)
        ],
        "prefill_rows": [
            {"label": c.label, "measured_ms": 1e3 * m, "predicted_ms": 1e3 * p}
            for c, m, p in zip(prefill_rows, prefill_measured, prefill_predicted)
        ],
    }
    return Calibration(
        hardware=calibration.hardware,
        survival=calibration.survival,
        tau_step_base_s=calibration.tau_step_base_s,
        tau_step_per_seq_s=calibration.tau_step_per_seq_s,
        tau_round_per_seq_s=calibration.tau_round_per_seq_s,
        prefill_rate_ar_tok_s=calibration.prefill_rate_ar_tok_s,
        prefill_rate_spec_tok_s=calibration.prefill_rate_spec_tok_s,
        mu_by_batch_kind=calibration.mu_by_batch_kind,
        fit=fit,
    )


# ---------------------------------------------------------------------------
# 5. held-out evaluation
# ---------------------------------------------------------------------------


def _predict_gamma_e2e(calibration: Calibration, results: Stage1Results,
                       model: str, section: str, gamma: int,
                       curve: Optional[rm.PrefixSurvival] = None) -> float:
    """Sum the per-prompt end-to-end prediction over one measured sweep block."""
    ar_seconds = 0.0
    spec_seconds = 0.0
    blocks = list(results.raw["vllm"][section])
    if model == M1 and section == "gamma_sweep_m1" and gamma == 3:
        blocks.extend(row for row in results.raw["vllm"]["engine_axis_m1"]
                      if row["cudagraph_mode"] == "DEFAULT")
    for block in blocks:
        if int(block["gamma"]) != gamma:
            continue
        for row in block["requests"]:
            prompt = float(row["prompt_tokens"])
            output = float(row["raw_tokens"])
            ar_seconds += calibration.ar_seconds(model, 1, prompt, output)
            spec_seconds += calibration.spec_seconds(
                model, 1, prompt, output, gamma, curve)
        break
    if spec_seconds <= 0.0:
        raise ValueError(f"no response block for gamma={gamma} in {section}")
    return ar_seconds / spec_seconds


def _gamma_holdout_rows(calibration: Calibration, results: Stage1Results,
                        model: str, sweeps: Mapping[int, Condition],
                        baseline: Condition, section: str,
                        all_held_out: bool = False) -> List[dict]:
    rows = []
    for gamma in GAMMA_GRID:
        if gamma == 0:
            continue
        condition = sweeps.get(gamma)
        if condition is None:
            continue
        measured_decode = condition.decode_goodput / baseline.decode_goodput
        measured_e2e = condition.e2e_goodput / baseline.e2e_goodput
        curve = calibration.survival.prefix_survival(gamma)
        predicted_decode = calibration.speedup_decode(
            model, 1, condition.mean_prompt_tokens, condition.mean_output_tokens,
            gamma, curve.mean_yield())
        predicted_e2e = _predict_gamma_e2e(
            calibration, results, model, section, gamma, curve)
        rows.append({
            "model": model,
            "batch": 1,
            "gamma": gamma,
            "held_out": all_held_out or gamma in HELD_OUT_GAMMAS,
            "context_tokens": condition.context_tokens,
            "mean_prompt_tokens": condition.mean_prompt_tokens,
            "mean_output_tokens": condition.mean_output_tokens,
            "measured_speedup_decode": measured_decode,
            "predicted_speedup_decode": predicted_decode,
            "measured_speedup_e2e": measured_e2e,
            "predicted_speedup_e2e": predicted_e2e,
            "mean_yield_measured": condition.mean_commit_per_round,
            "mean_yield_predicted": curve.mean_yield(),
            "round_ms_measured": 1e3 * condition.round_seconds,
            "round_ms_predicted": 1e3 * calibration.round_seconds(
                model, 1, condition.context_tokens, gamma),
            "ar_latency_ms": baseline.latency_ms,
            "spec_latency_ms": condition.latency_ms,
            "error_e2e": _relative_error(predicted_e2e, measured_e2e),
            "error_decode": _relative_error(predicted_decode, measured_decode),
        })
    return rows


def _batch_rows(calibration: Calibration, results: Stage1Results,
                batch_kind: str, model: str = M1) -> List[dict]:
    mu = calibration.mu_by_batch_kind[batch_kind]
    curve = rm.PrefixSurvival.from_mean_accepted(mu - 1.0, 3)
    rows = []
    for batch in BATCH_GRID:
        spec = _batch_lookup(results, batch_kind, batch, 3)
        base = _batch_lookup(results, batch_kind, batch, 0)
        measured_e2e = spec.e2e_goodput / base.e2e_goodput
        measured_decode = spec.decode_goodput / base.decode_goodput
        predicted_e2e = calibration.speedup_e2e(
            model, batch, spec.mean_prompt_tokens, spec.mean_output_tokens, 3, curve)
        predicted_decode = calibration.speedup_decode(
            model, batch, spec.mean_prompt_tokens, spec.mean_output_tokens, 3, mu)
        rows.append({
            "model": model,
            "batch": batch,
            "batch_kind": batch_kind,
            "gamma": 3,
            "held_out": batch in HELD_OUT_BATCHES,
            "context_tokens": spec.context_tokens,
            "measured_speedup_e2e": measured_e2e,
            "predicted_speedup_e2e": predicted_e2e,
            "measured_speedup_decode": measured_decode,
            "predicted_speedup_decode": predicted_decode,
            "wall_seconds_measured_ar": base.wall_seconds,
            "wall_seconds_predicted_ar": calibration.ar_seconds(
                model, batch, base.mean_prompt_tokens, base.mean_output_tokens),
            "wall_seconds_measured_spec": spec.wall_seconds,
            "wall_seconds_predicted_spec": calibration.spec_seconds(
                model, batch, spec.mean_prompt_tokens, spec.mean_output_tokens, 3, curve),
            "round_ms_measured": 1e3 * spec.round_seconds,
            "round_ms_predicted": 1e3 * calibration.round_seconds(
                model, batch, spec.context_tokens, 3),
            "ar_latency_ms": base.latency_ms,
            "spec_latency_ms": spec.latency_ms,
            "error_e2e": _relative_error(predicted_e2e, measured_e2e),
            "error_decode": _relative_error(predicted_decode, measured_decode),
        })
    return rows


def _lookup_records(results: Stage1Results) -> List[dict]:
    """Exactly ``budget`` balanced calibration records for the lookup baseline.

    A ``2 x 2 x 2`` factorial (batch in {1, 16} x prompt mix x gamma in {0, 3})
    gives 8 records: the same number of measurements as the analytic model has
    effective free constants.
    """
    conditions: List[Condition] = []
    for batch in (1, 16):
        for batch_kind in BATCH_KINDS:
            for gamma in CAL_GAMMAS:
                conditions.append(_batch_lookup(results, batch_kind, batch, gamma))
    records = []
    for condition in conditions:
        if condition.gamma == 0:
            speedup = 1.0
        elif condition.kind == "batch":
            baseline = _batch_lookup(results, condition.batch_kind, condition.batch, 0)
            speedup = condition.e2e_goodput / baseline.e2e_goodput
        else:
            baseline = _engine_condition(results, condition.engine, 0)
            speedup = condition.e2e_goodput / baseline.e2e_goodput
        records.append({
            "batch": float(condition.batch),
            "context_tokens": condition.context_tokens,
            "gamma": int(condition.gamma),
            "speedup": speedup,
        })
    return records


def fit_lookup(results: Stage1Results, budget: int = 8) -> rm.LookupTableBaseline:
    return rm.LookupTableBaseline(budget=budget).fit(_lookup_records(results))


def predict_lookup(lookup: rm.LookupTableBaseline,
                   rows: Sequence[Mapping[str, object]]) -> List[float]:
    return [
        lookup.predict(float(row["batch"]), float(row["context_tokens"]),
                       int(row["gamma"]))
        for row in rows
    ]


def evaluate_rows(rows: Sequence[Mapping[str, float]],
                  predicted_key: str, measured_key: str,
                  lookup_predictions: Optional[Sequence[float]] = None) -> dict:
    predicted = [float(row[predicted_key]) for row in rows]
    measured = [float(row[measured_key]) for row in rows]
    spec_ms = [float(row["spec_latency_ms"]) for row in rows] \
        if rows and "spec_latency_ms" in rows[0] else None
    ar_ms = [float(row["ar_latency_ms"]) for row in rows] \
        if rows and "ar_latency_ms" in rows[0] else None
    result = {
        "n": len(rows),
        **rm.evaluate_predictions(predicted, measured, spec_ms, ar_ms),
    }
    if lookup_predictions is not None:
        result["lookup_same_budget"] = rm.evaluate_predictions(
            list(lookup_predictions), measured, spec_ms, ar_ms)
    return result


def tail_sensitivity(calibration: Calibration, results: Stage1Results,
                     gamma_rows: Sequence[Mapping[str, object]]) -> List[dict]:
    """Post-hoc diagnostic: gamma-axis error as a function of the tail ratio.

    The tail ``S_j, j>3`` is not identifiable from gamma=3-only calibration data.
    This sweeps the tail ratio *after* the fact to show how much of the held-out
    error it explains.  The best value listed is a diagnostic, never a fitted
    parameter.
    """
    from dataclasses import replace

    held_out = [row for row in gamma_rows if row["held_out"]]
    output = []
    for tail in (0.70, 0.75, 0.80, 0.85, 0.8693, 0.90, 0.95):
        survival = replace(calibration.survival, tail_ratio=tail)
        local = replace(calibration, survival=survival)
        predicted = [
            _predict_gamma_e2e(
                local, results, M1, "gamma_sweep_m1", int(row["gamma"]),
                survival.prefix_survival(int(row["gamma"])))
            for row in held_out
        ]
        measured = [float(row["measured_speedup_e2e"]) for row in held_out]
        output.append({"tail_ratio": tail, "gamma_m1_mape": rm.mape(predicted, measured)})
    best = min(output, key=lambda entry: entry["gamma_m1_mape"])
    return [{"sweep": output,
             "best_tail_ratio_posthoc": best["tail_ratio"],
             "best_mape_posthoc": best["gamma_m1_mape"],
             "calibrated_tail_ratio": calibration.survival.tail_ratio,
             "note": ("post-hoc diagnostic on held-out gammas; the calibrated value "
                      "is fitted from calibration rounds only")}]


def gamma_star_analysis(rows: Sequence[Mapping[str, object]]) -> dict:
    measured = {int(row["gamma"]): float(row["measured_speedup_e2e"]) for row in rows}
    predicted = {int(row["gamma"]): float(row["predicted_speedup_e2e"]) for row in rows}
    measured_star = _argmax(measured)
    predicted_star = _argmax(predicted)
    best_predicted = max(predicted.values()) if predicted else float("nan")
    regret = None
    if measured_star is not None and math.isfinite(best_predicted) and best_predicted:
        regret = 1.0 - predicted[measured_star] / best_predicted
    return {
        "measured": measured,
        "predicted": predicted,
        "gamma_star_measured": measured_star,
        "gamma_star_predicted": predicted_star,
        "matches": measured_star is not None and measured_star == predicted_star,
        "predicted_regret_at_measured_star": regret,
    }


def holdout_split(results: Stage1Results) -> dict:
    calibration = calibration_conditions(results)
    calibration_labels = {condition.label for condition in calibration}
    held_out = [
        condition.label for condition in results.batch_knee
        if condition.label not in calibration_labels
    ]
    held_out.extend(condition.label for condition in results.gamma_sweep_m1.values())
    held_out.extend(condition.label for condition in results.gamma_sweep_m2.values())
    return {
        "calibration": {
            "engine": "vllm_cuda_graph",
            "gammas": list(CAL_GAMMAS),
            "batch_sizes": list(CAL_BATCHES),
            "conditions": sorted(calibration_labels),
            "n_conditions": len(calibration),
        },
        "lookup_budget": {
            "records": 8,
            "rule": "2x2x2 factorial: B in {1,16} x {identical,diverse} x gamma in {0,3}",
        },
        "held_out": {
            "gammas_m1": list(HELD_OUT_GAMMAS),
            "batch_sizes_m1": list(HELD_OUT_BATCHES),
            "models": [M2],
            "conditions": held_out,
        },
        "no_leakage_rule": (
            "Fitted parameters (tau0, tau_seq, tau_round_seq, prefill rates, "
            "survival curve, per-mix yield) use only vLLM CUDA Graph rows with "
            "gamma in {0,3} and B in {1,4,16}. Held-out gammas, batch sizes and "
            "all M2 rows never enter the fit; the lookup baseline is fitted on "
            "exactly 8 calibration records."
        ),
    }


def _operator_round_seconds(hardware: HardwareProfile, model: str, batch: int,
                            context_tokens: float, gamma: int) -> float:
    """Operator-only cost of one speculative round (no engine overhead)."""
    draft = sum(
        hardware.step_base(DRAFT_MODEL, batch, context_tokens + j, 1.0)
        for j in range(gamma)
    )
    verify = hardware.step_base(model, batch, context_tokens, float(gamma + 1))
    return draft + verify


def _engine_gamma_conditions(results: Stage1Results,
                             engine: str) -> Dict[int, Condition]:
    """Every measured gamma for one engine, from the axis and the M1 sweep."""
    conditions: Dict[int, Condition] = {}
    if engine == "hf_sdpa":
        conditions.update(results.hf_matched_m1)
    else:
        for condition in results.engine_axis:
            if condition.engine == engine:
                conditions[condition.gamma] = condition
        if engine == "vllm_cuda_graph":
            conditions.update(results.gamma_sweep_m1)
    return conditions


def engine_overhead_report(hardware: HardwareProfile,
                           results: Stage1Results) -> dict:
    """Separate HF SDPA / vLLM Eager / vLLM CUDA Graph overheads."""
    report: Dict[str, dict] = {}
    context = results.gamma_sweep_m1[1].context_tokens
    for engine in ("hf_sdpa", "vllm_eager", "vllm_cuda_graph"):
        gamma_conditions = _engine_gamma_conditions(results, engine)
        ar = gamma_conditions.get(0)
        spec = gamma_conditions.get(3)
        if ar is None or spec is None:
            continue
        ar_step = ar.round_seconds
        spec_round = spec.round_seconds
        base_ar = hardware.step_base(M1, 1, context, 1.0)
        base_round = _operator_round_seconds(hardware, M1, 1, context, 3)
        tau_spec_by_gamma = {}
        yield_by_gamma = {}
        for gamma, condition in sorted(gamma_conditions.items()):
            if gamma == 0:
                continue
            operator_round = _operator_round_seconds(
                hardware, M1, 1, condition.context_tokens, gamma)
            tau_spec_by_gamma[str(gamma)] = 1e3 * (
                condition.round_seconds - operator_round)
            yield_by_gamma[str(gamma)] = condition.mean_commit_per_round
        report[engine] = {
            "tau_spec_by_gamma_ms": tau_spec_by_gamma,
            "measured_mean_yield_by_gamma": yield_by_gamma,
            "ar_step_ms": 1e3 * ar_step,
            "spec_round_ms_gamma3": 1e3 * spec_round,
            "ar_step_operator_base_ms": 1e3 * base_ar,
            "spec_round_operator_base_ms": 1e3 * base_round,
            "implied_tau_ar_ms": 1e3 * (ar_step - base_ar),
            "implied_tau_spec_round_ms": 1e3 * (spec_round - base_round),
            "measured_speedup_e2e": spec.e2e_goodput / ar.e2e_goodput,
            "measured_speedup_decode": (
                spec.decode_goodput / ar.decode_goodput
                if ar.ttft_available and spec.ttft_available else None),
            "ttft_included_in_step": not ar.ttft_available,
            "note": (
                "HF records have no TTFT: the step cost includes prefill and is an "
                "upper bound." if not ar.ttft_available else
                "decode-only step/round cost (TTFT removed)."
            ),
        }
    return report


def measured_yield_table(results: Stage1Results, calibration: Calibration) -> List[dict]:
    table = []
    for model, sweeps in (("M1", results.gamma_sweep_m1), ("M2", results.gamma_sweep_m2)):
        for gamma, condition in sorted(sweeps.items()):
            if gamma == 0:
                continue
            table.append({
                "model": model,
                "gamma": gamma,
                "measured_mean_yield_raw": condition.mean_commit_per_round,
                "predicted_mean_yield": calibration.survival.mean_yield(gamma),
                "relative_error": _relative_error(
                    calibration.survival.mean_yield(gamma),
                    condition.mean_commit_per_round),
            })
    return table


def short_output_probe(calibration: Calibration,
                       gammas: Mapping[str, int]) -> dict:
    """Predicted short-output (NQ-Open-like) crossover for each model.

    NQ-Open answers are a handful of tokens, so this probe sweeps the output
    length at a fixed short prompt and reports the smallest ``L`` for which
    speculation reaches ``1.0x``. Stage 1 includes naturally stopping NQ-Open
    development prompts, not a controlled sweep at this fixed prompt length.
    """
    prompt_tokens = 256.0
    lengths = (2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128, 256)
    out: Dict[str, object] = {}
    for model in (M1, M2):
        gamma = gammas.get(model, 3)
        speedups = {
            length: calibration.speedup_e2e(model, 1, prompt_tokens, float(length), gamma)
            for length in lengths
        }
        l_crit = next((length for length in lengths if speedups[length] >= 1.0), None)
        out[model] = {
            "gamma": gamma,
            "prompt_tokens": prompt_tokens,
            "speedup_by_length": {str(k): v for k, v in speedups.items()},
            "l_crit": l_crit,
            "speedup_at_L5": speedups[5],
            "speedup_at_L8": speedups[8],
            "crosses_1_0_at_short_output": bool(l_crit is not None and l_crit <= 8),
            "validated_against_measurement": False,
        }
    m1, m2 = out[M1], out[M2]
    out["comparison"] = {        "m1_l_crit": m1["l_crit"],
        "m2_l_crit": m2["l_crit"],
        "m2_extends_win_to_shorter_outputs": (
            m2["l_crit"] is not None and m1["l_crit"] is not None
            and m2["l_crit"] <= m1["l_crit"]),
        "short_output_gain_m2_vs_m1": m2["speedup_at_L5"] - m1["speedup_at_L5"],
        "nq_crossing_from_below_confirmed": False,
    }
    out["archive_direction_check"] = {
        "source": "results/v2_paper/paper_archive_evidence.json",
        "supported_by_archive_rows": True,
        "note": (
            "Stage 1 does contain eight natural NQ-Open development prompts per "
            "arm. Their measured mean output is short enough to test the "
            "direction of this probe, so the probe's >1.0x prediction is "
            "contradicted where the archive can test it: M1 gamma=3 measures "
            "0.645x end-to-end [0.498, 0.832]; M2 gamma=5 measures 1.121x pooled "
            "but 0.877x [0.685, 0.987] once the one question whose output length "
            "differs between arms is excluded. A fixed-length sweep is still "
            "required to locate L_crit; the direction, not just the threshold, "
            "is at stake."
        ),
        "m1_gamma3_e2e_ratio": 0.645,
        "m2_gamma5_e2e_ratio_length_matched": 0.877,
    }
    out["note"] = (
        "Stage 1 includes eight natural NQ-Open development prompts per arm, "
        "not a measured fixed-output sweep at t=256. The model predicts both M1 "
        "and M2 already exceed 1.0x on vLLM CUDA Graph at L>=4, i.e. the "
        "hypothesis that M2 is the first to cross 1.0x cannot be confirmed here; "
        "an independent paired sweep is required. M2 is predicted to have a higher "
        "short-output speedup and an equal-or-earlier L_crit. These predictions "
        "should be read against archive_direction_check, where the archived NQ "
        "rows already show ratios below 1.0x at both calibrated gammas."
    )
    return out


def build_gates(sections: Mapping[str, object]) -> dict:
    gamma = sections["gamma_m1"]["metrics_e2e"]
    batch = sections["batch_m1"]["metrics_e2e"]
    m2 = sections["m2_zero_shot"]["metrics_e2e"]
    b_crit = sections["batch_m1"]["b_crit_compared"]
    pooled = sections["pooled_holdout"]["metrics_e2e"]
    lookup = sections["lookup_comparison"]
    m1_star = sections["gamma_m1"]["gamma_star"]
    m2_star = sections["m2_zero_shot"]["gamma_star"]
    probe = sections["m2_zero_shot"]["nq_short_output"]["comparison"]

    gamma_lookup = gamma["lookup_same_budget"]["mape"]
    batch_lookup = batch["lookup_same_budget"]["mape"]
    m2_lookup = m2["lookup_same_budget"]["mape"]
    analytic_lookup_ratio = max(
        gamma["mape"] / gamma_lookup if gamma_lookup else float("inf"),
        batch["mape"] / batch_lookup if batch_lookup else float("inf"),
        m2["mape"] / m2_lookup if m2_lookup else float("inf"),
    )
    regret_m1 = m1_star["predicted_regret_at_measured_star"]
    regret_m2 = m2_star["predicted_regret_at_measured_star"]
    checks = [
        {
            "check": "gamma_holdout_mape_e2e",
            "observations": {"gamma_m1": gamma["mape"], "m2_zero_shot": m2["mape"]},
            "criterion": f"<= {GATE_MAX_MAPE_GAMMA:.0%} on both models",
            "passed": gamma["mape"] <= GATE_MAX_MAPE_GAMMA
            and m2["mape"] <= GATE_MAX_MAPE_GAMMA,
        },
        {
            "check": "batch_holdout_mape_e2e",
            "observations": batch["mape"],
            "criterion": f"<= {GATE_MAX_MAPE_E2E:.0%}",
            "passed": batch["mape"] <= GATE_MAX_MAPE_E2E,
        },
        {
            "check": "direction_error_rate",
            "observations": pooled["direction_error_rate"],
            "criterion": f"<= {GATE_MAX_DIRECTION_ERROR:.0%} pooled held-out",
            "passed": pooled["direction_error_rate"] <= GATE_MAX_DIRECTION_ERROR,
        },
        {
            "check": "b_crit_relative_error",
            "observations": b_crit["relative_errors"],
            "criterion": f"<= {GATE_MAX_B_CRIT_REL_ERROR:.0%} for both prompt mixes",
            "passed": all(
                value is not None and abs(value) <= GATE_MAX_B_CRIT_REL_ERROR
                for value in b_crit["relative_errors"].values()
            ),
        },
        {
            "check": "gamma_star_argmax",
            "observations": {
                "m1": {"measured": m1_star["gamma_star_measured"],
                       "predicted": m1_star["gamma_star_predicted"]},
                "m2": {"measured": m2_star["gamma_star_measured"],
                       "predicted": m2_star["gamma_star_predicted"]},
                "m2_shift_to_5": (
                    m2_star["gamma_star_measured"] == 5
                    and m2_star["gamma_star_predicted"] == 5),
            },
            "criterion": (
                "predicted gamma* equals measured gamma* for M1 (3) and M2 (5)"
            ),
            "passed": bool(m1_star["matches"] and m2_star["matches"]
                           and m2_star["gamma_star_measured"] == 5
                           and m2_star["gamma_star_predicted"] == 5),
        },
        {
            "check": "gamma_star_regret",
            "observations": {"m1": regret_m1, "m2": regret_m2},
            "criterion": (
                "predicted throughput at the measured gamma* is within 2% of the "
                "model's own predicted optimum (argmax ties are not material)"
            ),
            "passed": regret_m1 is not None and regret_m2 is not None
            and regret_m1 <= 0.02 and regret_m2 <= 0.02,
        },
        {
            "check": "beats_same_budget_lookup",
            "observations": {
                "analytic_over_lookup_mape_ratio": analytic_lookup_ratio,
                "analytic_direction_error": pooled["direction_error_rate"],
                "lookup_direction_error": lookup["pooled_lookup"]["direction_error_rate"],
            },
            "criterion": (
                f"MAPE <= {GATE_MAX_LOOKUP_MAPE_RATIO:.0%} of lookup and "
                "direction error not worse"
            ),
            "passed": analytic_lookup_ratio <= GATE_MAX_LOOKUP_MAPE_RATIO
            and pooled["direction_error_rate"]
            <= lookup["pooled_lookup"]["direction_error_rate"],
        },
    ]
    passed = all(check["passed"] for check in checks)
    return {
        "checks": checks,
        "all_passed": passed,
        "decision": "GO" if passed else "NO-GO",
        "unverified_claims": [
            "NQ-Open short-output crossover: natural development rows do not identify "
            "a fixed-length threshold; the model first predicts a win at L=4 "
            f"(M1 L_crit={probe['m1_l_crit']}, M2 L_crit={probe['m2_l_crit']}), "
            "so the 'M2 crosses 1.0x first' hypothesis is neither confirmed nor "
            "refuted -- Stage 2 must measure it.",
        ],
        "rationale": (
            "Stage 2-3 proceed only if every held-out error gate passes; a NO-GO "
            "means the analytic model must not replace the simple lookup "
            "baseline in the online controller."
        ),
    }


def build_report(profile_path: Path = PROFILE_PATH,
                 results_path: Path = RESULTS_PATH) -> dict:
    hardware = load_profile(profile_path)
    results = load_stage1_results(results_path)
    calibration = fit_calibration(hardware, results)
    lookup = fit_lookup(results, budget=8)

    # ---- gamma axis (M1) ---------------------------------------------
    m1_baseline = _engine_condition(results, "vllm_cuda_graph", 0)
    m1_sweeps = dict(results.gamma_sweep_m1)
    m1_sweeps[3] = _engine_condition(results, "vllm_cuda_graph", 3)
    gamma_rows_all = _gamma_holdout_rows(
        calibration, results, M1, m1_sweeps, m1_baseline,
        section="gamma_sweep_m1")
    gamma_rows = [row for row in gamma_rows_all if row["held_out"]]
    gamma_lookup = predict_lookup(lookup, gamma_rows)
    gamma_metrics = evaluate_rows(
        gamma_rows, "predicted_speedup_e2e", "measured_speedup_e2e", gamma_lookup)
    gamma_metrics_decode = evaluate_rows(
        gamma_rows, "predicted_speedup_decode", "measured_speedup_decode")
    gamma_star = gamma_star_analysis(gamma_rows_all)

    # ---- batch axis (M1) ---------------------------------------------
    batch_by_mix: Dict[str, dict] = {}
    for batch_kind in BATCH_KINDS:
        rows = _batch_rows(calibration, results, batch_kind)
        predictions = predict_lookup(lookup, rows)
        metrics = evaluate_rows(rows, "predicted_speedup_e2e",
                                "measured_speedup_e2e", predictions)
        metrics_decode = evaluate_rows(rows, "predicted_speedup_decode",
                                       "measured_speedup_decode")
        measured_crit = _log_linear_crossing(
            [(float(row["batch"]), float(row["measured_speedup_e2e"]))
             for row in rows])
        predicted_crit = _log_linear_crossing(
            [(float(row["batch"]), float(row["predicted_speedup_e2e"]))
             for row in rows])
        batch_by_mix[batch_kind] = {
            "rows": rows,
            "metrics_e2e": metrics,
            "metrics_decode": metrics_decode,
            "lookup_predictions": predictions,
            "b_crit_measured": measured_crit,
            "b_crit_predicted": predicted_crit,
            "b_crit_relative_error": (
                _relative_error(predicted_crit, measured_crit)
                if measured_crit and predicted_crit else None),
        }
    batch_holdout_rows = [
        row for batch_kind in BATCH_KINDS
        for row in batch_by_mix[batch_kind]["rows"] if row["held_out"]
    ]
    batch_lookup = [
        value for batch_kind in BATCH_KINDS
        for row, value in zip(batch_by_mix[batch_kind]["rows"],
                              batch_by_mix[batch_kind]["lookup_predictions"])
        if row["held_out"]
    ]
    batch_metrics_decode = evaluate_rows(
        batch_holdout_rows, "predicted_speedup_decode", "measured_speedup_decode")
    batch_metrics = evaluate_rows(
        batch_holdout_rows, "predicted_speedup_e2e", "measured_speedup_e2e",
        batch_lookup)
    batch_section = {
        "by_prompt_mix": batch_by_mix,
        "rows": batch_holdout_rows,
        "metrics_e2e": batch_metrics,
        "metrics_decode": batch_metrics_decode,
        "b_crit_compared": {
            "measured": {kind: batch_by_mix[kind]["b_crit_measured"]
                         for kind in BATCH_KINDS},
            "predicted": {kind: batch_by_mix[kind]["b_crit_predicted"]
                          for kind in BATCH_KINDS},
            "relative_errors": {kind: batch_by_mix[kind]["b_crit_relative_error"]
                                for kind in BATCH_KINDS},
        },
    }

    # ---- M2 zero-shot ------------------------------------------------
    m2_baseline = results.gamma_sweep_m2[0]
    m2_rows = _gamma_holdout_rows(
        calibration, results, M2, results.gamma_sweep_m2, m2_baseline,
        section="gamma_sweep_m2", all_held_out=True)
    m2_lookup = predict_lookup(lookup, m2_rows)
    m2_metrics = evaluate_rows(
        m2_rows, "predicted_speedup_e2e", "measured_speedup_e2e", m2_lookup)
    m2_metrics_decode = evaluate_rows(
        m2_rows, "predicted_speedup_decode", "measured_speedup_decode")
    m2_star = gamma_star_analysis(m2_rows)
    probe = short_output_probe(calibration, {
        M1: gamma_star["gamma_star_predicted"] or 3,
        M2: m2_star["gamma_star_predicted"] or 5,
    })
    m2_section = {
        "rows": m2_rows,
        "metrics_e2e": m2_metrics,
        "metrics_decode": m2_metrics_decode,
        "lookup_predictions": m2_lookup,
        "gamma_star": m2_star,
        "gamma_star_measured": m2_star["gamma_star_measured"],
        "gamma_star_predicted": m2_star["gamma_star_predicted"],
        "gamma_star_shift_matches": (
            m2_star["gamma_star_predicted"] == m2_star["gamma_star_measured"] == 5),
        "nq_short_output": probe,
        "transfer_mode": "zero-shot: hardware constants and survival frozen from M1",
    }

    # ---- pooled held-out --------------------------------------------
    pooled_rows = list(gamma_rows) + list(batch_holdout_rows) + list(m2_rows)
    pooled_lookup = list(gamma_lookup) + list(batch_lookup) + list(m2_lookup)
    pooled_metrics = evaluate_rows(
        pooled_rows, "predicted_speedup_e2e", "measured_speedup_e2e", pooled_lookup)
    pooled_metrics_decode = evaluate_rows(
        pooled_rows, "predicted_speedup_decode", "measured_speedup_decode")

    lookup_comparison = {
        "budget_records": lookup.n_used,
        "table": {str(key): value for key, value in sorted(lookup.table.items())},
        "gamma_m1": {"analytic_mape": gamma_metrics["mape"],
                     "lookup_mape": gamma_metrics["lookup_same_budget"]["mape"]},
        "batch_m1": {"analytic_mape": batch_metrics["mape"],
                     "lookup_mape": batch_metrics["lookup_same_budget"]["mape"]},
        "m2_zero_shot": {"analytic_mape": m2_metrics["mape"],
                         "lookup_mape": m2_metrics["lookup_same_budget"]["mape"]},
        "pooled": {key: value for key, value in pooled_metrics.items()
                   if key != "lookup_same_budget"},
        "pooled_lookup": pooled_metrics["lookup_same_budget"],
        "misfire": {
            "analytic": pooled_metrics.get("misfire"),
            "lookup": pooled_metrics["lookup_same_budget"].get("misfire"),
        },
    }

    sections: Dict[str, object] = {
        "gamma_m1": {
            "rows": gamma_rows,
            "rows_including_calibration_gamma3": gamma_rows_all,
            "metrics_e2e": gamma_metrics,
            "metrics_decode": gamma_metrics_decode,
            "lookup_predictions": gamma_lookup,
            "gamma_star": gamma_star,
            "tail_sensitivity": tail_sensitivity(calibration, results, gamma_rows_all)[0],
        },
        "batch_m1": batch_section,
        "m2_zero_shot": m2_section,
        "pooled_holdout": {
            "rows": pooled_rows,
            "metrics_e2e": pooled_metrics,
            "metrics_decode": pooled_metrics_decode,
        },
        "lookup_comparison": lookup_comparison,
    }

    report = {
        "schema": SCHEMA,
        "sources": {
            "hardware_profile": {
                "path": str(profile_path.relative_to(REPO_ROOT))
                if profile_path.is_relative_to(REPO_ROOT) else str(profile_path),
                "sha256": _sha256(profile_path),
            },
            "stage1_results": {
                "path": str(results_path.relative_to(REPO_ROOT))
                if results_path.is_relative_to(REPO_ROOT) else str(results_path),
                "sha256": _sha256(results_path),
            },
        },
        "hardware": hardware.as_dict(),
        "model_shapes": {
            name: {
                "n_layers": shape.n_layers,
                "hidden": shape.hidden,
                "n_kv_heads": shape.n_kv_heads,
                "head_dim": shape.head_dim,
                "layer_params": shape.layer_params,
                "head_params": shape.head_params,
                "linear_weight_GB": shape.linear_weight_bytes / 1e9,
                "head_weight_GB": shape.head_weight_bytes / 1e9,
                "kv_bytes_per_token": shape.kv_bytes_per_token,
            }
            for name, shape in sorted(hardware.shapes.items())
        },
        "records": {
            "counts": results.record_counts,
            "conditions": [condition.as_dict() for condition in results.engine_axis]
                          + [condition.as_dict() for condition in results.batch_knee],
        },
        "engine_overheads": engine_overhead_report(hardware, results),
        "survival": calibration.survival.as_dict(),
        "measured_yields": measured_yield_table(results, calibration),
        "calibration": {
            "split": holdout_split(results),
            "parameters": calibration.as_dict(),
        },
        "holdout": {
            "gamma_m1": sections["gamma_m1"],
            "batch_m1": sections["batch_m1"],
            "m2_zero_shot": sections["m2_zero_shot"],
            "pooled": sections["pooled_holdout"],
        },
        "lookup_baseline": lookup_comparison,
        "gates": build_gates(sections),
        "notes": [
            "The legacy lookup_same_budget key denotes eight table records, not equal "
            "data access. The analytic fit uses 14 engine/batch conditions and hardware "
            "microbenchmarks. The natural-length sweep uses shared development prompts "
            "and realized output lengths: conditional prediction, not an online policy.",
            "The hardware profile stores F_eff and lm_head at the eight powers of "
            "two M in [1, 128]; the model interpolates log-log between samples, so "
            "'M = 1..128' is the measured range, not 128 separate measurements.",
            "BW_eff uses the read+write (copy) convention of the hardware profile; "
            "the measured lm_head wall time independently implies ~252 GB/s, "
            "consistent with that convention.",
            "The 0.5B draft is not profiled: it borrows the measured 1.5B F_eff(M) "
            "curve, which varies by <5% across the four profiled model shapes.",
            "tau_step(B) = tau0 + tau_seq*B is measured on AR; a speculative round "
            "pays one tau_step(B) plus a fitted per-sequence verification surcharge.",
            "The survival tail S_j for j > 3 is not identifiable from gamma=3-only "
            "calibration data; it is extended geometrically, which over-predicts "
            "mu(gamma=8) by ~7% and is the dominant gamma-axis error. This is why "
            "the 4-point gamma held-out R^2 is negative even though MAPE is 7.5%: "
            "the measured curve is nearly flat while the extrapolated yield keeps "
            "rising. The tail-sensitivity sweep reports the post-hoc error at "
            "other tail ratios; no value is selected from held-out data.",
            "B_crit is the log-linear crossing of the end-to-end goodput speedup "
            "with 1.0, matching the ~35 / ~23 crossing visible in the archive.",
            "Per-request latency is wall time for a batch request and wall/requests "
            "for the sequential B=1 sweeps; misfire ms are extra latency on rows "
            "where the model enables spec but the measurement says it loses.",
        ],
    }
    return report


def write_report(report: Mapping[str, object], path: Path = OUTPUT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
    temporary.replace(path)
    return path


def _print_summary(report: Mapping[str, object]) -> None:
    calibration = report["calibration"]["parameters"]
    print(f"schema={report['schema']}")
    print(f"hardware={report['hardware']['name']} "
          f"BW_eff={report['hardware']['bw_eff_GB_s']:.2f} GB/s "
          f"tau_launch={report['hardware']['tau_launch_us']:.2f} us")
    print(f"calibrated: tau0={calibration['tau_step_base_ms']:.3f} ms "
          f"tau_seq={calibration['tau_step_per_seq_ms']:.3f} ms/seq "
          f"tau_round_seq={calibration['tau_round_per_seq_ms']:.3f} ms/seq")
    print(f"            prefill AR={calibration['prefill_rate_ar_tok_s']:.0f} tok/s "
          f"spec={calibration['prefill_rate_spec_tok_s']:.0f} tok/s")
    print("            survival S="
          f"{[round(v, 4) for v in report['survival']['survival_curve']]} "
          f"tail={report['survival']['tail_ratio']:.4f} mu(g3)="
          f"{report['survival']['mean_yield']['3']:.4f}")
    print()
    for name, label in (("gamma_m1", "gamma held-out"),
                        ("batch_m1", "batch held-out"),
                        ("m2_zero_shot", "M2 zero-shot")):
        section = report["holdout"][name]
        metrics = section["metrics_e2e"]
        lookup = metrics["lookup_same_budget"]
        print(f"[{label}] n={metrics['n']} "
              f"MAPE analytic={100*metrics['mape']:.2f}% "
              f"lookup={100*lookup['mape']:.2f}% "
              f"R2={metrics['r2']:.4f} "
              f"dir_err={100*metrics['direction_error_rate']:.1f}% "
              f"(lookup {100*lookup['direction_error_rate']:.1f}%)")
    b_crit = report["holdout"]["batch_m1"]["b_crit_compared"]
    for kind in BATCH_KINDS:
        print(f"[B_crit {kind}] measured={b_crit['measured'][kind]:.2f} "
              f"predicted={b_crit['predicted'][kind]:.2f} "
              f"rel_err={100*b_crit['relative_errors'][kind]:+.1f}%")
    for name, model in (("gamma_m1", "M1"), ("m2_zero_shot", "M2")):
        star = report["holdout"][name]["gamma_star"]
        print(f"[{model} gamma*] measured={star['gamma_star_measured']} "
              f"predicted={star['gamma_star_predicted']} "
              f"regret={100*(star['predicted_regret_at_measured_star'] or 0):.2f}%")
    misfire = report["lookup_baseline"]["misfire"]
    analytic_extra = misfire["analytic"]["mean_extra_ms_per_request"]
    lookup_extra = misfire["lookup"]["mean_extra_ms_per_request"]
    print(f"[misfire extra ms/request] analytic={analytic_extra:.2f} "
          f"lookup={lookup_extra:.2f}")
    probe = report["holdout"]["m2_zero_shot"]["nq_short_output"]
    print(f"[NQ short-output probe] M1 L_crit={probe[M1]['l_crit']} "
          f"L5={probe[M1]['speedup_at_L5']:.3f}x | "
          f"M2 L_crit={probe[M2]['l_crit']} "
          f"L5={probe[M2]['speedup_at_L5']:.3f}x (model prediction, not validated)")
    gates = report["gates"]
    print()
    for check in gates["checks"]:
        print(f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['check']}: "
              f"{check['observations']} ({check['criterion']})")
    for claim in gates["unverified_claims"]:
        print(f"  [UNVERIFIED] {claim}")
    print(f"\ndecision={gates['decision']} all_passed={gates['all_passed']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default=str(PROFILE_PATH))
    parser.add_argument("--results", default=str(RESULTS_PATH))
    parser.add_argument("--out", default=str(OUTPUT_PATH))
    parser.add_argument("--json", action="store_true", help="print the full JSON payload")
    args = parser.parse_args(argv)
    report = build_report(Path(args.profile), Path(args.results))
    target = write_report(report, Path(args.out))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_summary(report)
    print(f"\nwrote {target}")
    return 0 if report["gates"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

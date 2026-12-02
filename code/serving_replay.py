"""Fixed-arrival serving replay for the Delayed Speculation Gate (Stage 4).

This module is the zero-CCU half of Stage 4.  It has three layers, matching the
plan's separation of concerns:

* **Pure standard library replay.**  A discrete-event, batched service
  simulator, a no-prior-leakage ``DelayedSpeculationGate`` controller and the
  six strong baselines from ``docs/research-plan.md`` §4.3.  No GPU, no
  network, no third-party dependency is needed for this layer.
* **Measured L4 workload.**  ``load_stage1_l4_workload`` reads
  ``results/v2_paper/stage1_l4_results.json`` and turns the 16 real per-question
  measurements into per-request timing/acceptance distributions, plus a
  measured batch-scaling curve from the ``B=1..64`` knee run.
* **Optional vLLM online adapter.**  ``VLLMOnlineBackend`` imports vLLM only
  when it is instantiated; importing this module never touches CUDA.

Why the gate cannot cheat
-------------------------
The decision interface is :class:`GateObservation`.  It contains only values
that are visible *at the arrival of the decision*: prompt length, current active
batch size, current KV occupancy, generated steps, and a sliding-window estimate
of position-wise prefix survival built from already observed rounds.  It has no
``task``, ``output_length``, future queue, or ground-truth acceptance field.
The hidden labels and the true acceptance curve live only on
:class:`ReplayRequest`, which the simulator and the explicitly marked
:class:`OracleController` may read.  ``tests/test_serving_replay.py`` asserts
that changing a hidden ``task`` label cannot change any gate decision.

CLI
---
Zero-CCU smoke replay on the real L4 16-question mixed flow (low and near
saturation load, Poisson and bursty arrivals)::

    python code/serving_replay.py smoke \
        --stage1-results results/v2_paper/stage1_l4_results.json \
        --out results/v2_paper/serving_replay_smoke.json

The command writes a deterministic summary JSON and prints one row per policy.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import sys
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

try:  # The roofline module is standard-library only; keep a soft dependency.
    import roofline_model as _roofline
except Exception:  # pragma: no cover - only hit when run out of tree
    _roofline = None


SCHEMA = "serving-replay/v1"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STAGE1_RESULTS = REPO_ROOT / "results" / "v2_paper" / "stage1_l4_results.json"

#: The plan's zero-restart ablation grid.
GAMMA_GRID: Tuple[int, ...] = (0, 1, 2, 3, 5, 8)
STATIC_GAMMAS: Tuple[int, ...] = (1, 3, 5, 8)

#: Offline calibration default: the gate runs pure AR for the first
#: ``k_warmup`` generated tokens.  The plan derives this from ``L_crit`` and
#: fixes the practical default in 6..8; 8 covers the short NQ-Open tail.
DEFAULT_WARMUP_TOKENS = 8
MIN_WARMUP_TOKENS = 6
MAX_WARMUP_TOKENS = 8

#: Weight ratio ``W_D / W_T`` for Qwen2.5-0.5B over 1.5B, used only as the
#: gate's prior draft cost until a measured L4 calibration says otherwise.
DEFAULT_DRAFT_COST_RATIO = 1.0 / 3.0


# ---------------------------------------------------------------------------
# Small statistics helpers (stdlib only)
# ---------------------------------------------------------------------------


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, matching the rest of the repo."""

    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    rank = (len(ordered) - 1) * max(0.0, min(1.0, q))
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def _interpolate(points: Mapping[int, float], x: float) -> float:
    """Piecewise-linear interpolation over measured integer coordinates."""

    if not points:
        return 1.0
    xs = sorted(int(k) for k in points)
    if x <= xs[0]:
        return float(points[xs[0]])
    if x >= xs[-1]:
        return float(points[xs[-1]])
    hi = next(i for i, v in enumerate(xs) if v >= x)
    x0, x1 = xs[hi - 1], xs[hi]
    y0, y1 = float(points[x0]), float(points[x1])
    if x1 == x0:
        return y1
    frac = (x - x0) / (x1 - x0)
    return y0 + (y1 - y0) * frac


def derive_warmup_tokens(
    lcrit_tokens: float = 6.5,
    *,
    safety_margin: float = 1.0,
    min_tokens: int = MIN_WARMUP_TOKENS,
    max_tokens: int = MAX_WARMUP_TOKENS,
) -> int:
    """Turn the analytic ``L_crit`` into the gate's AR-only warm-up length.

    ``L_crit`` is already in output tokens (the first token is supplied by
    prefill), so no token-count conversion is needed.  The result is clipped to
    the plan's practical 6..8 band; callers may pass an explicit ``--warmup``.
    """

    value = int(math.ceil(max(0.0, float(lcrit_tokens)) * max(0.0, safety_margin)))
    return max(int(min_tokens), min(int(max_tokens), value))


# ---------------------------------------------------------------------------
# Prefix survival / hidden acceptance distribution
# ---------------------------------------------------------------------------


def _solve_constant_alpha(mean_accepted: float, gamma: int) -> float:
    if gamma <= 0:
        return 0.0
    target = max(0.0, min(float(mean_accepted), float(gamma)))
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if sum(mid ** j for j in range(1, gamma + 1)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class AcceptanceProfile:
    """Hidden per-position conditional acceptance ``p_1..p_max_gamma``."""

    alphas: Tuple[float, ...]

    def __post_init__(self) -> None:
        for alpha in self.alphas:
            if not 0.0 <= float(alpha) <= 1.0:
                raise ValueError("acceptance probabilities must lie in [0, 1]")

    @property
    def max_gamma(self) -> int:
        return len(self.alphas)

    @classmethod
    def constant(cls, alpha: float, max_gamma: int = 8) -> "AcceptanceProfile":
        return cls(tuple(float(alpha) for _ in range(max(1, int(max_gamma)))))

    @classmethod
    def from_mean_accepted(cls, mean_accepted: float, gamma: int,
                           max_gamma: int = 8) -> "AcceptanceProfile":
        alpha = _solve_constant_alpha(mean_accepted, gamma)
        return cls.constant(alpha, max_gamma)

    def survival(self) -> Tuple[float, ...]:
        out: List[float] = [1.0]
        for alpha in self.alphas:
            out.append(out[-1] * float(alpha))
        return tuple(out)

    def mean_yield(self, gamma: int) -> float:
        gamma = max(0, min(int(gamma), self.max_gamma))
        return 1.0 + sum(self.survival()[1:gamma + 1])

    def commit_distribution(self, gamma: int) -> Tuple[Tuple[int, float], ...]:
        gamma = max(0, min(int(gamma), self.max_gamma))
        curve = self.survival()
        out: List[Tuple[int, float]] = []
        for accepted in range(gamma):
            prob = curve[accepted] - curve[accepted + 1]
            if prob > 0.0:
                out.append((accepted + 1, prob))
        if curve[gamma] > 0.0:
            out.append((gamma + 1, curve[gamma]))
        return tuple(out)

    def sample_committed(self, gamma: int, rng: random.Random) -> int:
        """Sample ``Y = accepted + 1`` for one full verification round."""

        if gamma <= 0:
            return 1
        draw = rng.random()
        cumulative = 0.0
        for committed, prob in self.commit_distribution(gamma):
            cumulative += prob
            if draw <= cumulative:
                return int(committed)
        return int(gamma + 1)


class PositionSurvivalWindow:
    """Sliding-window ``S_j = P(A >= j)`` built only from observed rounds.

    A Beta-style prior ``0.85**j`` keeps the gate from overreacting before the
    first few rounds.  Only ``(drafted, accepted)`` pairs enter the window; no
    label, no true length and no post-hoc acceptance rate is ever read.
    """

    def __init__(
        self,
        max_gamma: int = 8,
        *,
        window: int = 32,
        prior_success: float = 0.85,
        prior_weight: float = 2.0,
    ) -> None:
        self.max_gamma = max(1, int(max_gamma))
        self.window = max(1, int(window))
        self.prior_success = float(prior_success)
        self.prior_weight = float(prior_weight)
        self._events: Deque[Tuple[int, int]] = deque(maxlen=self.window)
        self.observed_rounds = 0

    def observe(self, drafted: int, accepted: int) -> None:
        drafted = max(0, min(int(drafted), self.max_gamma))
        accepted = max(0, min(int(accepted), drafted))
        self._events.append((drafted, accepted))
        self.observed_rounds += 1

    def survival_at(self, position: int) -> float:
        if position <= 0:
            return 1.0
        if position > self.max_gamma:
            return 0.0
        attempts = sum(1 for drafted, _ in self._events if drafted >= position)
        successes = sum(1 for drafted, accepted in self._events
                        if drafted >= position and accepted >= position)
        prior = self.prior_success ** position
        return (successes + self.prior_weight * prior) / (attempts + self.prior_weight)

    def survival(self) -> Tuple[float, ...]:
        return tuple(self.survival_at(j) for j in range(1, self.max_gamma + 1))

    def confidence(self) -> float:
        """How much observed mass backs the window, in [0, 1]."""

        return min(1.0, self.observed_rounds / max(4.0, float(self.window) / 4.0))


# ---------------------------------------------------------------------------
# The no-leakage decision interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateObservation:
    """Everything a controller may see when choosing the next round's gamma.

    Deliberately *absent*: ``task``, ``gold``, ``output_length``, future queue
    state, post-hoc acceptance rate and the simulator's hidden acceptance curve.
    """

    request_id: str
    prompt_tokens: int
    active_batch: int
    active_kv_tokens: int
    generated_tokens: int
    round_index: int
    survival: Tuple[float, ...]
    survival_rounds: int = 0

    @property
    def context_tokens(self) -> int:
        return int(self.prompt_tokens + self.generated_tokens)

    def as_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "prompt_tokens": self.prompt_tokens,
            "active_batch": self.active_batch,
            "active_kv_tokens": self.active_kv_tokens,
            "generated_tokens": self.generated_tokens,
            "round_index": self.round_index,
            "survival": list(self.survival),
            "survival_rounds": self.survival_rounds,
        }


@dataclass(frozen=True)
class RoundDecision:
    gamma: int
    reason: str
    predicted_yield: float = 1.0
    predicted_cost: float = 1.0
    predicted_utility: float = 1.0

    def as_dict(self) -> dict:
        return {
            "gamma": self.gamma,
            "reason": self.reason,
            "predicted_yield": self.predicted_yield,
            "predicted_cost": self.predicted_cost,
            "predicted_utility": self.predicted_utility,
        }


def mean_yield_from_survival(survival: Sequence[float], gamma: int) -> float:
    gamma = max(0, min(int(gamma), len(survival)))
    return 1.0 + sum(float(s) for s in survival[:gamma])


class Controller:
    """Base controller.  All policies go through the same narrow interface."""

    name = "controller"
    uses_oracle = False

    def begin_request(self, request_id: str, prompt_tokens: int) -> None:
        _ = (request_id, prompt_tokens)

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        raise NotImplementedError

    def observe_round(
        self,
        observation: GateObservation,
        decision: RoundDecision,
        *,
        drafted: int,
        accepted: int,
        committed: int,
    ) -> None:
        _ = (observation, decision, drafted, accepted, committed)

    def end_request(self, request_id: str, generated_tokens: int) -> None:
        _ = (request_id, generated_tokens)

    def snapshot(self) -> dict:
        return {"name": self.name, "uses_oracle": self.uses_oracle}


class AlwaysARController(Controller):
    name = "always_ar"

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        return RoundDecision(0, "always_ar")


class StaticGammaController(Controller):
    def __init__(self, gamma: int, name: Optional[str] = None) -> None:
        self.gamma = int(gamma)
        if self.gamma not in GAMMA_GRID:
            raise ValueError(f"gamma={self.gamma} is not in {GAMMA_GRID}")
        self.name = name or f"static_k_{self.gamma}"

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        return RoundDecision(self.gamma, "static_gamma")


class DelayedSpeculationGate(Controller):
    """Warm-up with pure AR, then a Roofline-predicted per-step gamma.

    The gate is the only controller that combines:

    1. a hard ``k_warmup`` AR-only prefix, so short requests never pay a draft
       prefill (and therefore never suffer the negative speculative gain);
    2. a per-round expected-yield / expected-cost comparison over
       ``{0,1,2,3,5,8}`` using the plan's ``mu(gamma) = 1 + sum_j S_j``;
    3. batch-aware cost: at large active batches a verify step costs more, so
       the gate falls back to a smaller gamma or pure AR instead of blindly
       spending the same draft budget.

    ``draft_cost_ratio`` is ``W_D / W_T`` in the weight-dominated Roofline
    limit.  The L4 loader replaces the prior with the median measured ratio.
    """

    name = "delayed_spec_gate"

    def __init__(
        self,
        *,
        k_warmup: int = DEFAULT_WARMUP_TOKENS,
        gamma_grid: Sequence[int] = GAMMA_GRID,
        draft_cost_ratio: float = DEFAULT_DRAFT_COST_RATIO,
        batch_penalty: float = 0.012,
        max_gamma: int = 8,
    ) -> None:
        self.k_warmup = int(k_warmup)
        if self.k_warmup < 0:
            raise ValueError("k_warmup must be >= 0")
        self.gamma_grid = tuple(sorted({int(g) for g in gamma_grid}))
        if not self.gamma_grid or self.gamma_grid[0] < 0 or self.gamma_grid[-1] > max_gamma:
            raise ValueError(f"gamma grid {self.gamma_grid} must lie in [0, {max_gamma}]")
        self.max_gamma = int(max_gamma)
        self.draft_cost_ratio = float(draft_cost_ratio)
        self.batch_penalty = float(batch_penalty)
        self.selections: List[int] = []
        self.warmup_rounds = 0
        self.spec_rounds = 0

    @classmethod
    def from_lcrit(cls, lcrit_tokens: float = 6.5, **kwargs: Any) -> "DelayedSpeculationGate":
        kwargs.setdefault("k_warmup", derive_warmup_tokens(lcrit_tokens))
        return cls(**kwargs)

    def _cost(self, gamma: int, observation: GateObservation) -> float:
        # Roofline weight-dominated round cost, normalised by one AR step:
        # 1 verify step + gamma draft forwards + measured batch pressure.
        batch_pressure = 1.0 + self.batch_penalty * max(0, int(observation.active_batch) - 1) * gamma
        return 1.0 + self.draft_cost_ratio * gamma * batch_pressure

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        if observation.generated_tokens < self.k_warmup:
            self.warmup_rounds += 1
            self.selections.append(0)
            return RoundDecision(0, "warmup_ar", 1.0, 1.0, 1.0)

        best_gamma = 0
        best_utility = 1.0
        best_yield = 1.0
        best_cost = 1.0
        for gamma in self.gamma_grid:
            if gamma == 0:
                continue
            expected = mean_yield_from_survival(observation.survival, gamma)
            cost = self._cost(gamma, observation)
            utility = expected / cost if cost > 0.0 else 0.0
            if utility > best_utility + 1e-9:
                best_gamma, best_utility = gamma, utility
                best_yield, best_cost = expected, cost
        if best_gamma > 0:
            self.spec_rounds += 1
        self.selections.append(best_gamma)
        reason = "roofline_gate" if best_gamma > 0 else "roofline_gate_ar"
        return RoundDecision(best_gamma, reason, best_yield, best_cost, best_utility)


class HFHeuristicController(Controller):
    """HF assisted-decoding style dynamic up/down heuristic (no warm-up gate)."""

    name = "hf_heuristic"
    _ORDER = (1, 2, 3, 5, 8)

    def __init__(self, start_gamma: int = 3, threshold_up: float = 0.8,
                 threshold_down: float = 0.5) -> None:
        self.start_gamma = int(start_gamma)
        self.threshold_up = float(threshold_up)
        self.threshold_down = float(threshold_down)
        self._gamma: Dict[str, int] = {}

    def begin_request(self, request_id: str, prompt_tokens: int) -> None:
        _ = prompt_tokens
        self._gamma[request_id] = self.start_gamma

    def _step(self, gamma: int, direction: int) -> int:
        if gamma not in self._ORDER:
            return self.start_gamma
        index = self._ORDER.index(gamma) + direction
        return self._ORDER[max(0, min(len(self._ORDER) - 1, index))]

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        gamma = self._gamma.get(observation.request_id, self.start_gamma)
        return RoundDecision(gamma, "hf_heuristic")

    def observe_round(
        self,
        observation: GateObservation,
        decision: RoundDecision,
        *,
        drafted: int,
        accepted: int,
        committed: int,
    ) -> None:
        _ = committed
        if drafted <= 0:
            return
        ratio = accepted / drafted
        gamma = decision.gamma
        if ratio >= self.threshold_up:
            gamma = self._step(gamma, +1)
        elif ratio <= self.threshold_down:
            gamma = self._step(gamma, -1)
        self._gamma[observation.request_id] = gamma


class ConfidenceThresholdController(Controller):
    """Confidence-threshold early stop over the sliding survival curve."""

    name = "confidence_threshold"

    def __init__(self, threshold: float = 0.55, gamma_grid: Sequence[int] = GAMMA_GRID,
                 min_confidence: float = 0.25) -> None:
        self.threshold = float(threshold)
        self.gamma_grid = tuple(sorted({int(g) for g in gamma_grid if int(g) > 0}))
        self.min_confidence = float(min_confidence)

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        if not observation.survival or observation.survival_rounds == 0:
            # Before any observation the prior is the only honest signal.
            pass
        candidates = [0]
        for gamma in self.gamma_grid:
            if gamma > len(observation.survival):
                continue
            if min(float(s) for s in observation.survival[:gamma]) >= self.threshold:
                candidates.append(gamma)
        gamma = max(candidates)
        confidence = min(1.0, observation.survival_rounds / 8.0)
        if gamma > 0 and confidence < self.min_confidence:
            gamma = self.gamma_grid[0] if self.gamma_grid else 0
        return RoundDecision(gamma, "confidence_threshold")


class SmartSpecStyleController(Controller):
    """Batch-size + historical-yield controller with an explicit 0 fallback."""

    name = "smartspec_style"

    def __init__(self, warmup_hint: int = DEFAULT_WARMUP_TOKENS,
                 draft_cost_ratio: float = DEFAULT_DRAFT_COST_RATIO) -> None:
        self.warmup_hint = int(warmup_hint)
        self.draft_cost_ratio = float(draft_cost_ratio)
        self._recent_commits: Deque[float] = deque(maxlen=32)
        self._completed_outputs: Deque[int] = deque(maxlen=32)

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        historical_yield = mean(list(self._recent_commits)) if self._recent_commits else 2.0
        historical_output = mean(list(self._completed_outputs)) if self._completed_outputs else float(
            self.warmup_hint * 2
        )
        batch = max(1, int(observation.active_batch))
        if batch >= 16:
            base = 1
        elif batch >= 8:
            base = 2
        elif batch >= 4:
            base = 3
        else:
            base = 5
        if historical_output <= self.warmup_hint:
            base = 0
        elif historical_yield < 1.35:
            base = max(0, base - 2)
        elif historical_yield < 1.8:
            base = max(0, base - 1)
        elif historical_yield > 3.0 and batch <= 2:
            base = min(8, base + 1)
        gamma = min(GAMMA_GRID, key=lambda g: (abs(g - base), g))
        if gamma > 0:
            expected = mean_yield_from_survival(observation.survival, gamma)
            cost = 1.0 + self.draft_cost_ratio * gamma
            if expected / cost <= 1.0:
                gamma = 0
        return RoundDecision(gamma, "smartspec_style")

    def observe_round(
        self,
        observation: GateObservation,
        decision: RoundDecision,
        *,
        drafted: int,
        accepted: int,
        committed: int,
    ) -> None:
        _ = (observation, decision, drafted, accepted)
        self._recent_commits.append(float(committed))

    def end_request(self, request_id: str, generated_tokens: int) -> None:
        _ = request_id
        self._completed_outputs.append(int(generated_tokens))


class LookupTableController(Controller):
    """Same-calibration-budget bucketed lookup over (batch, context, gamma)."""

    name = "lookup_table"

    def __init__(self, table: Any, gamma_grid: Sequence[int] = GAMMA_GRID) -> None:
        self.table = table
        self.gamma_grid = tuple(sorted({int(g) for g in gamma_grid}))

    @classmethod
    def from_records(
        cls,
        records: Sequence[Mapping[str, float]],
        *,
        budget: int = 8,
        gamma_grid: Sequence[int] = GAMMA_GRID,
    ) -> "LookupTableController":
        if _roofline is not None:
            table = _roofline.LookupTableBaseline(budget=budget)
            table.fit(records)
        else:  # pragma: no cover - repo always ships roofline_model.py
            table = _MiniLookupTable(budget=budget).fit(records)
        return cls(table, gamma_grid=gamma_grid)

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        best_gamma = 0
        best_speedup = 1.0
        for gamma in self.gamma_grid:
            if gamma == 0:
                continue
            speedup = float(self.table.predict(
                observation.active_batch,
                observation.context_tokens,
                gamma,
            ))
            if speedup > best_speedup + 1e-9:
                best_gamma, best_speedup = gamma, speedup
        return RoundDecision(best_gamma, "lookup_table", best_speedup, 1.0, best_speedup)


class _MiniLookupTable:
    """Fallback implementation mirroring ``roofline_model.LookupTableBaseline``."""

    def __init__(self, budget: Optional[int] = 8,
                 context_edges: Sequence[float] = (512.0, 2048.0, 8192.0),
                 batch_edges: Sequence[float] = (1.0, 2.0, 4.0, 8.0)) -> None:
        self.budget = budget
        self.context_edges = tuple(context_edges)
        self.batch_edges = tuple(batch_edges)
        self.table: Dict[Tuple[int, int, int], float] = {}

    def _bucket(self, value: float, edges: Sequence[float]) -> int:
        return sum(1 for edge in edges if value > edge)

    def key(self, batch: float, context_tokens: float, gamma: int) -> Tuple[int, int, int]:
        return (
            self._bucket(float(batch), self.batch_edges),
            self._bucket(float(context_tokens), self.context_edges),
            int(gamma),
        )

    def fit(self, records: Sequence[Mapping[str, float]]) -> "_MiniLookupTable":
        buckets: Dict[Tuple[int, int, int], List[float]] = {}
        used = 0
        for record in records:
            if self.budget is not None and used >= self.budget:
                break
            key = self.key(record["batch"], record["context_tokens"], record["gamma"])
            buckets.setdefault(key, []).append(float(record["speedup"]))
            used += 1
        self.table = {key: mean(values) for key, values in buckets.items()}
        return self

    def predict(self, batch: float, context_tokens: float, gamma: int) -> float:
        key = self.key(batch, context_tokens, gamma)
        if key in self.table:
            return self.table[key]
        if not self.table:
            return 1.0
        best = min(
            self.table,
            key=lambda candidate: sum(
                abs(candidate[i] - key[i]) for i in range(3)
            ),
        )
        return self.table[best]


class OracleController(Controller):
    """Upper bound that *does* read future output length and true acceptance.

    It is explicitly marked ``uses_oracle = True`` and never compared as a
    deployable policy; the report labels it as an upper bound only.
    """

    name = "oracle"
    uses_oracle = True

    def __init__(self, gamma_grid: Sequence[int] = GAMMA_GRID,
                 draft_cost_ratio: float = DEFAULT_DRAFT_COST_RATIO) -> None:
        self.gamma_grid = tuple(sorted({int(g) for g in gamma_grid}))
        self.draft_cost_ratio = float(draft_cost_ratio)
        self._hidden: Dict[str, Tuple[int, AcceptanceProfile, Mapping[int, float]]] = {}

    def register_hidden(
        self,
        request_id: str,
        output_length: int,
        profile: AcceptanceProfile,
        round_scale: Optional[Mapping[int, float]] = None,
    ) -> None:
        self._hidden[request_id] = (int(output_length), profile, dict(round_scale or {}))

    def plan_round(self, observation: GateObservation) -> RoundDecision:
        hidden = self._hidden.get(observation.request_id)
        if hidden is None:
            return RoundDecision(0, "oracle_missing_hint")
        output_length, profile, round_scale = hidden
        remaining = max(1, int(output_length) - int(observation.generated_tokens))
        best_gamma = 0
        best_utility = 1.0
        best_yield = 1.0
        best_cost = 1.0
        for gamma in self.gamma_grid:
            if gamma == 0:
                continue
            expected = min(profile.mean_yield(gamma), float(remaining))
            cost = float(round_scale.get(gamma, 1.0 + self.draft_cost_ratio * gamma))
            utility = expected / cost if cost > 0.0 else 0.0
            if utility > best_utility + 1e-9:
                best_gamma, best_utility = gamma, utility
                best_yield, best_cost = expected, cost
        return RoundDecision(best_gamma, "oracle_future_length_and_survival",
                             best_yield, best_cost, best_utility)


# ---------------------------------------------------------------------------
# Measured L4 workload
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayRequest:
    """One request template.  ``task``/``output_length``/``acceptance`` are hidden.

    ``round_scale`` and ``draft_ratio`` are measured timing calibration values;
    the controller never receives this object, only ``GateObservation``.
    """

    request_id: str
    prompt_tokens: int
    output_length: int
    task: str = "unknown"
    arrival_s: float = 0.0
    ttft_s: float = 0.05
    ar_step_s: float = 0.015
    acceptance: AcceptanceProfile = field(
        default_factory=lambda: AcceptanceProfile.constant(0.8, 8)
    )
    round_scale: Mapping[int, float] = field(default_factory=dict)
    measured_seconds: Mapping[int, float] = field(default_factory=dict)

    @property
    def prefill_s(self) -> float:
        return max(1e-6, float(self.ttft_s))

    def round_scale_for(self, gamma: int) -> float:
        if gamma <= 0:
            return 1.0
        if gamma in self.round_scale:
            return max(0.05, float(self.round_scale[gamma]))
        draft_ratio = 0.35
        ratios = [
            (float(g), (float(scale) - 1.0) / float(g))
            for g, scale in self.round_scale.items() if int(g) > 0
        ]
        if ratios:
            draft_ratio = statistics.median(v for _, v in ratios)
        return max(0.05, 1.0 + draft_ratio * gamma)


@dataclass(frozen=True)
class BatchScaleModel:
    """Measured per-request latency scaling from the L4 ``B=1..64`` knee run."""

    ar_points: Mapping[int, float] = field(default_factory=lambda: {1: 1.0})
    spec_points: Mapping[int, float] = field(default_factory=lambda: {1: 1.0})

    def factor(self, batch: int, gamma: int) -> float:
        batch = max(1, int(batch))
        ar = _interpolate(self.ar_points, batch)
        spec = _interpolate(self.spec_points, batch)
        if gamma <= 0:
            return max(0.05, ar)
        weight = min(1.0, float(gamma) / 3.0)
        return max(0.05, ar * (1.0 - weight) + spec * weight)

    def as_dict(self) -> dict:
        return {
            "ar_points": {str(k): v for k, v in sorted(self.ar_points.items())},
            "spec_points": {str(k): v for k, v in sorted(self.spec_points.items())},
        }


@dataclass(frozen=True)
class ServiceTimingModel:
    """Wall-clock model anchored on the real L4 per-question measurements."""

    batch_scale: BatchScaleModel = field(default_factory=BatchScaleModel)
    context_exponent: float = 0.5

    def context_factor(self, request: ReplayRequest, generated_tokens: int) -> float:
        ref = request.prompt_tokens + max(0, request.output_length - 1) / 2.0 + 64.0
        cur = request.prompt_tokens + max(0, generated_tokens) + 64.0
        return max(0.5, (cur / ref) ** float(self.context_exponent))

    def round_seconds(
        self,
        request: ReplayRequest,
        gamma: int,
        active_batch: int,
        generated_tokens: int,
    ) -> float:
        base = request.ar_step_s * request.round_scale_for(gamma)
        return max(
            1e-6,
            base
            * self.batch_scale.factor(active_batch, gamma)
            * self.context_factor(request, generated_tokens),
        )

    def ar_only_seconds(self, request: ReplayRequest) -> float:
        steps = max(0, int(request.output_length) - 1)
        total = request.prefill_s
        for step in range(steps):
            total += request.ar_step_s * self.context_factor(request, 1 + step)
        return total


@dataclass
class MeasuredWorkload:
    requests: List[ReplayRequest]
    timing: ServiceTimingModel
    calibration_records: List[dict]
    metadata: dict = field(default_factory=dict)

    def median_draft_ratio(self) -> float:
        ratios: List[float] = []
        for request in self.requests:
            for gamma, scale in request.round_scale.items():
                if int(gamma) > 0:
                    ratios.append(max(0.0, (float(scale) - 1.0) / float(gamma)))
        return statistics.median(ratios) if ratios else DEFAULT_DRAFT_COST_RATIO

    def lcrit_hint(self) -> float:
        short = [r.output_length for r in self.requests if r.output_length <= 16]
        return percentile(short, 0.9) if short else 6.5


def _find_run(runs: Sequence[Mapping[str, Any]], **criteria: Any) -> Optional[Mapping[str, Any]]:
    for run in runs:
        if all(run.get(key) == value for key, value in criteria.items()):
            return run
    return None


def _round_seconds(record: Mapping[str, Any]) -> float:
    rounds = max(1, int(record.get("rounds") or 1))
    return max(1e-6, (float(record["seconds"]) - float(record.get("ttft_ms", 0.0)) / 1000.0) / rounds)


def _build_batch_scale(data: Mapping[str, Any]) -> BatchScaleModel:
    knee = (data.get("vllm") or {}).get("batch_knee_m1") or []
    ar_raw: Dict[int, float] = {}
    spec_raw: Dict[int, float] = {}
    for run in knee:
        if run.get("batch_kind") != "diverse" or not run.get("reps"):
            continue
        rep = run["reps"][0]
        requests = rep.get("requests") or []
        if not requests:
            continue
        rounds = max(int(r.get("rounds") or 1) for r in requests)
        round_s = float(rep["wall_seconds"]) / max(1, rounds)
        batch = int(run["batch_size"])
        if int(run.get("gamma", 0)) == 0:
            ar_raw[batch] = round_s
        elif int(run.get("gamma", 0)) == 3:
            spec_raw[batch] = round_s
    if 1 not in ar_raw:
        return BatchScaleModel()
    ar_base = ar_raw[1]
    spec_base = spec_raw.get(1, ar_base)
    return BatchScaleModel(
        ar_points={batch: value / ar_base for batch, value in ar_raw.items()},
        spec_points={batch: value / spec_base for batch, value in spec_raw.items()}
        or {1: 1.0},
    )


def load_stage1_l4_workload(path: Union[Path, str] = DEFAULT_STAGE1_RESULTS) -> MeasuredWorkload:
    """Load the real 16-question L4 mixed flow and calibrate the replay.

    The workload is the intersection of the AR engine-axis run and the
    ``gamma_sweep_m1`` run, i.e. exactly the 16 questions measured in Stage 1.
    The first eight question ids (sorted) form the lookup table's calibration
    split; all 16 are replayed, so the lookup baseline cannot calibrate on its
    own evaluation request.
    """

    source = Path(path)
    data = json.loads(source.read_text())
    vllm = data.get("vllm") or {}
    engine_runs = vllm.get("engine_axis_m1") or []
    gamma_runs = vllm.get("gamma_sweep_m1") or []

    ar_run = _find_run(engine_runs, engine="vllm_cg_default", gamma=0)
    if ar_run is None:
        ar_run = _find_run(engine_runs, gamma=0)
    gamma3_run = _find_run(engine_runs, engine="vllm_cg_default", gamma=3)
    if gamma3_run is None:
        gamma3_run = _find_run(engine_runs, gamma=3)
    if ar_run is None or gamma3_run is None:
        raise ValueError("stage1 results lack the AR / gamma=3 engine-axis runs")

    by_gamma: Dict[int, Mapping[str, Any]] = {3: gamma3_run}
    for run in gamma_runs:
        by_gamma[int(run["gamma"])] = run
    if 0 not in by_gamma:
        by_gamma[0] = ar_run

    prompt_ids = sorted({
        record["prompt_id"] for record in ar_run["requests"]
    } & {
        record["prompt_id"] for record in gamma3_run["requests"]
    })
    if not prompt_ids:
        raise ValueError("stage1 results have no shared prompts")

    def record_for(run: Mapping[str, Any], prompt_id: str) -> Mapping[str, Any]:
        for record in run["requests"]:
            if record["prompt_id"] == prompt_id:
                return record
        raise KeyError(f"{prompt_id} missing from run gamma={run.get('gamma')}")

    requests: List[ReplayRequest] = []
    calibration_records: List[dict] = []
    for prompt_id in prompt_ids:
        ar_record = record_for(ar_run, prompt_id)
        ar_step = _round_seconds(ar_record)
        output_length = max(1, int(ar_record["goodput_tokens"]))
        prompt_tokens = int(ar_record["prompt_tokens"])

        g3_record = record_for(gamma3_run, prompt_id)
        rounds = max(1, int(g3_record.get("rounds") or 1))
        accepted = int(g3_record.get("accepted") or 0)
        mean_accepted = min(3.0, max(0.0, accepted / rounds))
        profile = AcceptanceProfile.from_mean_accepted(mean_accepted, 3, max_gamma=8)

        round_scale: Dict[int, float] = {0: 1.0}
        measured: Dict[int, float] = {}
        for gamma, run in sorted(by_gamma.items()):
            record = record_for(run, prompt_id)
            measured[int(gamma)] = float(record["seconds"])
            if int(gamma) == 0:
                round_scale[0] = 1.0
                continue
            scale = _round_seconds(record) / ar_step if ar_step > 0 else 1.0
            round_scale[int(gamma)] = max(0.2, min(20.0, scale))
            speedup = float(ar_record["seconds"]) / max(1e-9, float(record["seconds"]))
            calibration_records.append({
                "batch": 1,
                "context_tokens": prompt_tokens,
                "gamma": int(gamma),
                "speedup": speedup,
                "prompt_id": prompt_id,
            })

        requests.append(ReplayRequest(
            request_id=prompt_id,
            prompt_tokens=prompt_tokens,
            output_length=output_length,
            task=str(ar_record.get("task") or "unknown"),
            ttft_s=float(ar_record.get("ttft_ms", 50.0)) / 1000.0,
            ar_step_s=max(1e-5, ar_step),
            acceptance=profile,
            round_scale=round_scale,
            measured_seconds=measured,
        ))

    # Same-budget calibration split: the first eight sorted ids only.
    calibration_ids = set(prompt_ids[: max(1, len(prompt_ids) // 2)])
    calibration_records = sorted(
        (record for record in calibration_records
         if record["prompt_id"] in calibration_ids),
        key=lambda record: (record["prompt_id"], record["gamma"]),
    )

    timing = ServiceTimingModel(batch_scale=_build_batch_scale(data))
    return MeasuredWorkload(
        requests=requests,
        timing=timing,
        calibration_records=calibration_records,
        metadata={
            "source": str(source),
            "gpu_name": data.get("gpu_name"),
            "dtype": data.get("dtype"),
            "num_prompts": len(requests),
            "gammas": sorted(by_gamma),
            "calibration_prompt_ids": sorted(calibration_ids),
        },
    )


# ---------------------------------------------------------------------------
# Fixed arrival trajectories
# ---------------------------------------------------------------------------


@dataclass
class ArrivalTrajectory:
    name: str
    pattern: str
    target_load: float
    seed: int
    requests: List[ReplayRequest]

    def summary(self) -> dict:
        arrivals = [r.arrival_s for r in self.requests]
        return {
            "name": self.name,
            "pattern": self.pattern,
            "target_load": self.target_load,
            "seed": self.seed,
            "requests": len(self.requests),
            "first_arrival_s": min(arrivals) if arrivals else None,
            "last_arrival_s": max(arrivals) if arrivals else None,
            "short_requests": sum(1 for r in self.requests if r.output_length <= DEFAULT_WARMUP_TOKENS),
            "mean_output_tokens": mean([float(r.output_length) for r in self.requests]),
        }


def baseline_service_rate(workload: MeasuredWorkload) -> float:
    """Requests/s of a serial AR server, used to normalise the target load."""

    total = sum(workload.timing.ar_only_seconds(request) for request in workload.requests)
    return len(workload.requests) / total if total > 0 else 1.0


def make_trajectory(
    workload: MeasuredWorkload,
    *,
    pattern: str = "poisson",
    target_load: float = 0.6,
    seed: int = 20260301,
    name: Optional[str] = None,
) -> ArrivalTrajectory:
    """Create a reproducible Poisson or bursty arrival trace at a target load."""

    if pattern not in ("poisson", "bursty"):
        raise ValueError("pattern must be 'poisson' or 'bursty'")
    if target_load <= 0.0:
        raise ValueError("target_load must be positive")
    rng = random.Random(int(seed))
    rate = baseline_service_rate(workload) * float(target_load)
    rate = max(1e-6, rate)
    templates = list(workload.requests)
    rng.shuffle(templates)
    times: List[float] = []
    t = 0.0
    burst_remaining = 0
    cluster_size = rng.randint(2, 4)
    for index in range(len(templates)):
        if index == 0:
            times.append(0.0)
            continue
        if pattern == "poisson":
            gap = rng.expovariate(rate)
        else:
            if burst_remaining <= 0:
                gap = rng.expovariate(rate) * cluster_size
                burst_remaining = rng.randint(2, 4)
            else:
                gap = rng.uniform(0.005, 0.04)
            burst_remaining -= 1
        t += max(0.0, gap)
        times.append(t)
    requests = [
        replace(template, arrival_s=float(arrival))
        for template, arrival in zip(templates, times)
    ]
    requests.sort(key=lambda request: (request.arrival_s, request.request_id))
    return ArrivalTrajectory(
        name=name or f"{pattern}-load{target_load:g}",
        pattern=pattern,
        target_load=float(target_load),
        seed=int(seed),
        requests=requests,
    )


# ---------------------------------------------------------------------------
# Discrete-event batched replay
# ---------------------------------------------------------------------------


@dataclass
class ReplayConfig:
    max_batch: int = 8
    slo_ttft_ms: float = 500.0
    slo_itl_ms: float = 120.0
    slo_e2e_ms: float = 5000.0
    short_request_cutoff: int = DEFAULT_WARMUP_TOKENS
    include_per_request: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class RequestOutcome:
    request_id: str
    task: str
    prompt_tokens: int
    output_length: int
    arrival_ms: float
    start_ms: float
    first_token_ms: float
    finish_ms: float
    ttft_ms: float
    e2e_ms: float
    itl_ms: List[float]
    generated_tokens: int
    drafted_tokens: int
    accepted_tokens: int
    rounds: int
    spec_rounds: int
    gammas: List[int]
    reasons: List[str]
    ar_only_ms: float
    wrong_spec: bool
    wrong_spec_overhead_ms: float

    def as_dict(self) -> dict:
        payload = asdict(self)
        return payload


@dataclass
class _ActiveRequest:
    request: ReplayRequest
    generated: int = 0
    round_index: int = 0
    start_s: float = 0.0
    first_token_s: float = 0.0
    drafted: int = 0
    accepted: int = 0
    spec_rounds: int = 0
    itl: List[float] = field(default_factory=list)
    gammas: List[int] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


def _request_rng(request_id: str, round_index: int, seed: int) -> random.Random:
    # Stable across processes: Python's built-in hash() is salted.
    payload = f"{seed}:{request_id}:{round_index}".encode("utf-8")
    import hashlib

    digest = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def run_replay(
    trajectory: ArrivalTrajectory,
    controller: Controller,
    timing: ServiceTimingModel,
    config: Optional[ReplayConfig] = None,
) -> List[RequestOutcome]:
    """Run one fixed arrival trace through the batched service simulator."""

    config = config or ReplayConfig()
    pending = sorted(trajectory.requests, key=lambda request: (request.arrival_s, request.request_id))
    index = 0
    now = 0.0
    waiting: List[ReplayRequest] = []
    active: List[_ActiveRequest] = []
    outcomes: List[RequestOutcome] = []
    survival_window = PositionSurvivalWindow(max_gamma=8)
    seed = int(trajectory.seed)

    if controller.uses_oracle and not hasattr(controller, "register_hidden"):
        raise TypeError("oracle controller must expose register_hidden()")

    while index < len(pending) or waiting or active:
        while index < len(pending) and pending[index].arrival_s <= now + 1e-12:
            waiting.append(pending[index])
            index += 1

        if not active and not waiting:
            now = max(now, pending[index].arrival_s)
            continue

        batch_start = now
        new_actives: List[_ActiveRequest] = []
        while waiting and len(active) + len(new_actives) < max(1, int(config.max_batch)):
            request = waiting.pop(0)
            active_request = _ActiveRequest(request=request, start_s=batch_start)
            controller.begin_request(request.request_id, request.prompt_tokens)
            if controller.uses_oracle:
                controller.register_hidden(  # type: ignore[attr-defined]
                    request.request_id,
                    request.output_length,
                    request.acceptance,
                    request.round_scale,
                )
            new_actives.append(active_request)
            active.append(active_request)

        prefill_s = max((item.request.prefill_s for item in new_actives), default=0.0)
        first_token_s = batch_start + prefill_s
        for item in new_actives:
            item.generated = 1
            item.first_token_s = first_token_s

        # A one-token answer is already complete after prefill.
        completed_after_prefill = [
            item for item in active if item.generated >= item.request.output_length
        ]
        for item in completed_after_prefill:
            active.remove(item)
            outcomes.append(_finish_outcome(item, controller, timing, config, first_token_s))
        if not active:
            now = first_token_s
            continue

        survival = survival_window.survival()
        survival_rounds = survival_window.observed_rounds
        batch_size = len(active)
        kv_tokens = sum(item.request.prompt_tokens + item.generated for item in active)

        decisions: Dict[str, RoundDecision] = {}
        observations: Dict[str, GateObservation] = {}
        round_times: Dict[str, float] = {}
        for item in active:
            observation = GateObservation(
                request_id=item.request.request_id,
                prompt_tokens=item.request.prompt_tokens,
                active_batch=batch_size,
                active_kv_tokens=kv_tokens,
                generated_tokens=item.generated,
                round_index=item.round_index,
                survival=survival,
                survival_rounds=survival_rounds,
            )
            decision = controller.plan_round(observation)
            if decision.gamma < 0 or decision.gamma > 8:
                raise ValueError(f"controller returned gamma={decision.gamma}")
            observations[item.request.request_id] = observation
            decisions[item.request.request_id] = decision
            round_times[item.request.request_id] = timing.round_seconds(
                item.request, decision.gamma, batch_size, item.generated
            )

        decode_s = max(round_times.values(), default=0.0)
        round_s = prefill_s + decode_s
        finish_time = batch_start + round_s

        for item in list(active):
            request = item.request
            decision = decisions[request.request_id]
            observation = observations[request.request_id]
            gamma = int(decision.gamma)
            remaining = max(0, int(request.output_length) - item.generated)
            if remaining <= 0:
                continue
            if gamma == 0:
                committed = 1
            else:
                committed = request.acceptance.sample_committed(
                    gamma, _request_rng(request.request_id, item.round_index, seed)
                )
            committed = max(1, min(int(committed), remaining))
            accepted = min(gamma, max(0, committed - 1)) if gamma > 0 else 0
            drafted = gamma if gamma > 0 else 0

            item.drafted += drafted
            item.accepted += accepted
            if gamma > 0:
                item.spec_rounds += 1
            item.gammas.append(gamma)
            item.reasons.append(decision.reason)
            item.round_index += 1
            item.generated += committed

            per_token = decode_s / max(1, committed)
            item.itl.extend([per_token] * committed)

            survival_window.observe(drafted, accepted)
            controller.observe_round(
                observation,
                decision,
                drafted=drafted,
                accepted=accepted,
                committed=committed,
            )

            if item.generated >= request.output_length:
                active.remove(item)
                item.first_token_s = item.first_token_s or finish_time
                outcomes.append(_finish_outcome(item, controller, timing, config, finish_time))

        now = finish_time

    outcomes.sort(key=lambda outcome: (outcome.arrival_ms, outcome.request_id))
    return outcomes


def _finish_outcome(
    item: _ActiveRequest,
    controller: Controller,
    timing: ServiceTimingModel,
    config: ReplayConfig,
    finish_s: float,
) -> RequestOutcome:
    request = item.request
    controller.end_request(request.request_id, item.generated)
    arrival_ms = request.arrival_s * 1000.0
    start_ms = item.start_s * 1000.0
    first_token_ms = max(item.first_token_s, item.start_s + request.prefill_s) * 1000.0
    finish_ms = max(finish_s, first_token_ms / 1000.0) * 1000.0
    e2e_ms = max(0.0, finish_ms - arrival_ms)
    ttft_ms = max(0.0, first_token_ms - arrival_ms)
    ar_only_ms = timing.ar_only_seconds(request) * 1000.0
    wrong_spec = bool(
        int(request.output_length) <= int(config.short_request_cutoff)
        and item.spec_rounds > 0
    )
    overhead = max(0.0, e2e_ms - ar_only_ms) if wrong_spec else 0.0
    return RequestOutcome(
        request_id=request.request_id,
        task=request.task,
        prompt_tokens=request.prompt_tokens,
        output_length=request.output_length,
        arrival_ms=arrival_ms,
        start_ms=start_ms,
        first_token_ms=first_token_ms,
        finish_ms=finish_ms,
        ttft_ms=ttft_ms,
        e2e_ms=e2e_ms,
        itl_ms=list(value * 1000.0 for value in item.itl),
        generated_tokens=item.generated,
        drafted_tokens=item.drafted,
        accepted_tokens=item.accepted,
        rounds=item.round_index,
        spec_rounds=item.spec_rounds,
        gammas=list(item.gammas),
        reasons=list(item.reasons),
        ar_only_ms=ar_only_ms,
        wrong_spec=wrong_spec,
        wrong_spec_overhead_ms=overhead,
    )


# ---------------------------------------------------------------------------
# Metrics and policy suite
# ---------------------------------------------------------------------------


def summarize_outcomes(
    policy: str,
    outcomes: Sequence[RequestOutcome],
    config: ReplayConfig,
    *,
    selected_gamma: Optional[int] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Aggregate Goodput, TTFT/ITL/E2E P95, SLO rate and misfire cost."""

    if not outcomes:
        return {
            "policy": policy,
            "requests": 0,
            "selected_gamma": selected_gamma,
            "goodput_tokens_per_s": 0.0,
            "goodput_reqs_per_s": 0.0,
            "ttft_p95_ms": 0.0,
            "itl_p95_ms": 0.0,
            "e2e_p95_ms": 0.0,
            "slo_attainment": 0.0,
            "wrong_spec_requests": 0,
            "wrong_spec_overhead_mean_ms": 0.0,
            "wrong_spec_overhead_p95_ms": 0.0,
            "per_request": [],
            **(dict(extra or {})),
        }

    itls = [value for outcome in outcomes for value in outcome.itl_ms]
    arrivals = [outcome.arrival_ms for outcome in outcomes]
    finishes = [outcome.finish_ms for outcome in outcomes]
    span_ms = max(1e-6, max(finishes) - min(arrivals))
    total_tokens = sum(outcome.generated_tokens for outcome in outcomes)
    slo_hits = sum(
        1
        for outcome in outcomes
        if outcome.ttft_ms <= config.slo_ttft_ms
        and percentile(outcome.itl_ms, 0.95) <= config.slo_itl_ms
        and outcome.e2e_ms <= config.slo_e2e_ms
    )
    wrong = [outcome for outcome in outcomes if outcome.wrong_spec]
    spec_loss = [
        outcome for outcome in outcomes
        if outcome.spec_rounds > 0 and outcome.e2e_ms > outcome.ar_only_ms
    ]
    spec_loss_overhead = [
        outcome.e2e_ms - outcome.ar_only_ms for outcome in spec_loss
    ]
    drafted = sum(outcome.drafted_tokens for outcome in outcomes)
    accepted = sum(outcome.accepted_tokens for outcome in outcomes)
    gamma_histogram: Dict[str, int] = {}
    for outcome in outcomes:
        for gamma in outcome.gammas:
            key = str(int(gamma))
            gamma_histogram[key] = gamma_histogram.get(key, 0) + 1
    payload: Dict[str, Any] = {
        "policy": policy,
        "selected_gamma": selected_gamma,
        "requests": len(outcomes),
        "goodput_tokens_per_s": 1000.0 * total_tokens / span_ms,
        "goodput_reqs_per_s": 1000.0 * len(outcomes) / span_ms,
        "ttft_p50_ms": percentile([outcome.ttft_ms for outcome in outcomes], 0.50),
        "ttft_p95_ms": percentile([outcome.ttft_ms for outcome in outcomes], 0.95),
        "itl_p50_ms": percentile(itls, 0.50),
        "itl_p95_ms": percentile(itls, 0.95),
        "e2e_p50_ms": percentile([outcome.e2e_ms for outcome in outcomes], 0.50),
        "e2e_p95_ms": percentile([outcome.e2e_ms for outcome in outcomes], 0.95),
        "slo_attainment": slo_hits / len(outcomes),
        "total_goodput_tokens": total_tokens,
        "makespan_ms": span_ms,
        "spec_rounds": sum(outcome.spec_rounds for outcome in outcomes),
        "gamma0_rounds": sum(outcome.gammas.count(0) for outcome in outcomes),
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
        "acceptance_ratio": (accepted / drafted) if drafted else 0.0,
        "gamma_histogram": dict(sorted(gamma_histogram.items(), key=lambda kv: int(kv[0]))),
        "short_requests": sum(
            1 for outcome in outcomes
            if outcome.output_length <= int(config.short_request_cutoff)
        ),
        "wrong_spec_requests": len(wrong),
        "wrong_spec_overhead_mean_ms": mean([outcome.wrong_spec_overhead_ms for outcome in wrong]),
        "wrong_spec_overhead_p95_ms": percentile(
            [outcome.wrong_spec_overhead_ms for outcome in wrong], 0.95
        ),
        "net_spec_loss_requests": len(spec_loss),
        "net_spec_loss_overhead_mean_ms": mean(spec_loss_overhead),
        "net_spec_loss_overhead_p95_ms": percentile(spec_loss_overhead, 0.95),
        "spec_extra_mean_ms": mean([
            max(0.0, outcome.e2e_ms - outcome.ar_only_ms)
            for outcome in outcomes if outcome.spec_rounds > 0
        ]),
    }
    if config.include_per_request:
        payload["per_request"] = [outcome.as_dict() for outcome in outcomes]
    payload.update(dict(extra or {}))
    return payload


def run_policy_suite(
    trajectory: ArrivalTrajectory,
    timing: ServiceTimingModel,
    calibration_records: Sequence[Mapping[str, float]],
    *,
    config: Optional[ReplayConfig] = None,
    warmup_tokens: int = DEFAULT_WARMUP_TOKENS,
    draft_cost_ratio: float = DEFAULT_DRAFT_COST_RATIO,
    lookup_budget: int = 8,
) -> Dict[str, dict]:
    """Evaluate the seven deployable strategies plus the marked oracle bound."""

    config = config or ReplayConfig()
    results: Dict[str, dict] = {}

    def evaluate(controller: Controller, selected_gamma: Optional[int] = None,
                 extra: Optional[Mapping[str, Any]] = None) -> dict:
        outcomes = run_replay(trajectory, controller, timing, config)
        return summarize_outcomes(
            controller.name,
            outcomes,
            config,
            selected_gamma=selected_gamma,
            extra=extra,
        )

    results["always_ar"] = evaluate(AlwaysARController())

    static_results: Dict[int, dict] = {}
    for gamma in STATIC_GAMMAS:
        static_results[gamma] = evaluate(StaticGammaController(gamma))
        results[f"static_k_{gamma}"] = static_results[gamma]
    best_gamma = max(
        STATIC_GAMMAS,
        key=lambda gamma: (
            static_results[gamma]["goodput_tokens_per_s"],
            -static_results[gamma]["e2e_p95_ms"],
            -gamma,
        ),
    )
    best = copy.deepcopy(static_results[best_gamma])
    best["policy"] = "best_static_k"
    best["selected_gamma"] = best_gamma
    best["note"] = f"post-hoc best of static k in {STATIC_GAMMAS}; selected k={best_gamma}"
    results["best_static_k"] = best

    lookup = LookupTableController.from_records(
        calibration_records, budget=lookup_budget
    )
    results["lookup_table"] = evaluate(lookup)
    results["lookup_table"]["calibration_budget"] = int(lookup_budget)

    results["hf_heuristic"] = evaluate(HFHeuristicController())
    results["confidence_threshold"] = evaluate(ConfidenceThresholdController())
    results["smartspec_style"] = evaluate(
        SmartSpecStyleController(warmup_hint=warmup_tokens,
                                 draft_cost_ratio=draft_cost_ratio)
    )

    gate = DelayedSpeculationGate(
        k_warmup=warmup_tokens,
        draft_cost_ratio=draft_cost_ratio,
    )
    results["delayed_spec_gate"] = evaluate(gate, extra={
        "k_warmup": int(warmup_tokens),
        "draft_cost_ratio": float(draft_cost_ratio),
        "note": "no task/output-length/future-acceptance input; warmup AR then Roofline gate",
    })

    oracle = OracleController(draft_cost_ratio=draft_cost_ratio)
    results["oracle"] = evaluate(oracle, extra={
        "note": "UPPER BOUND ONLY: reads hidden output length and true acceptance",
        "uses_oracle": True,
    })
    return results


# ---------------------------------------------------------------------------
# Zero-CCU smoke comparison
# ---------------------------------------------------------------------------


CORE_POLICIES: Tuple[str, ...] = (
    "always_ar",
    "best_static_k",
    "lookup_table",
    "hf_heuristic",
    "confidence_threshold",
    "smartspec_style",
    "delayed_spec_gate",
)


def run_smoke(
    stage1_results: Union[Path, str] = DEFAULT_STAGE1_RESULTS,
    *,
    loads: Sequence[float] = (0.5, 0.95),
    patterns: Sequence[str] = ("poisson", "bursty"),
    seed: int = 20260301,
    warmup_tokens: Optional[int] = None,
    max_batch: int = 8,
    lookup_budget: int = 8,
    include_per_request: bool = False,
) -> dict:
    """Run the deterministic Stage 4 smoke comparison on real L4 data."""

    workload = load_stage1_l4_workload(stage1_results)
    if warmup_tokens is None:
        warmup_tokens = derive_warmup_tokens(workload.lcrit_hint())
    config = ReplayConfig(
        max_batch=int(max_batch),
        short_request_cutoff=int(warmup_tokens),
        include_per_request=bool(include_per_request),
    )
    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "source": workload.metadata,
        "warmup_tokens": int(warmup_tokens),
        "draft_cost_ratio": float(workload.median_draft_ratio()),
        "config": config.as_dict(),
        "trajectories": {},
    }
    for pattern in patterns:
        for load in loads:
            trajectory = make_trajectory(
                workload,
                pattern=pattern,
                target_load=float(load),
                seed=int(seed),
                name=f"{pattern}-load{float(load):g}",
            )
            policies = run_policy_suite(
                trajectory,
                workload.timing,
                workload.calibration_records,
                config=config,
                warmup_tokens=int(warmup_tokens),
                draft_cost_ratio=workload.median_draft_ratio(),
                lookup_budget=int(lookup_budget),
            )
            report["trajectories"][trajectory.name] = {
                "trajectory": trajectory.summary(),
                "policies": policies,
            }
    return report


def _print_smoke_table(report: Mapping[str, Any]) -> None:
    print(f"serving replay smoke: {report.get('schema')}")
    print(
        f"source={report.get('source', {}).get('source')} "
        f"warmup={report.get('warmup_tokens')} "
        f"draft_cost_ratio={report.get('draft_cost_ratio'):.4f}"
    )
    for name, block in report.get("trajectories", {}).items():
        print()
        print(f"[{name}] requests={block['trajectory']['requests']} "
              f"pattern={block['trajectory']['pattern']} "
              f"target_load={block['trajectory']['target_load']}")
        header = (
            f"{'policy':22s} {'tok/s':>9s} {'req/s':>8s} {'TTFTp95':>9s} "
            f"{'ITLp95':>8s} {'E2Ep95':>9s} {'SLO':>6s} {'wrong':>6s} {'ms':>8s}"
        )
        print(header)
        print("-" * len(header))
        policies = block["policies"]
        ordered = list(CORE_POLICIES) + ["oracle"]
        for policy in ordered:
            metrics = policies.get(policy)
            if metrics is None:
                continue
            print(
                f"{policy:22s} "
                f"{metrics['goodput_tokens_per_s']:9.2f} "
                f"{metrics['goodput_reqs_per_s']:8.3f} "
                f"{metrics['ttft_p95_ms']:9.1f} "
                f"{metrics['itl_p95_ms']:8.1f} "
                f"{metrics['e2e_p95_ms']:9.1f} "
                f"{100.0 * metrics['slo_attainment']:5.1f}% "
                f"{metrics['wrong_spec_requests']:6d} "
                f"{metrics['wrong_spec_overhead_mean_ms']:8.1f}"
            )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    temporary.replace(path)


# ---------------------------------------------------------------------------
# Optional real-vLLM online replay adapter (lazy import, 0 CCU safe)
# ---------------------------------------------------------------------------


class VLLMOnlineBackend:
    """Thin lazy vLLM adapter for fixed-arrival online replay.

    Importing :mod:`serving_replay` never imports vLLM.  Constructing this
    class does, so it must only run on a CUDA runtime.  The adapter drives
    ``vllm.LLM.generate`` per arrival batch and records real TTFT / ITL /
    Goodput; the zero-restart per-round gamma hook itself lives in the patched
    draft loop described by ``bench_vllm_matrix.VLLM_DRAFT_HOOK_NOTES``.
    """

    def __init__(
        self,
        model: str,
        *,
        draft_model: Optional[str] = None,
        num_speculative_tokens: int = 8,
        dtype: str = "bfloat16",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.85,
        dynamic_gamma_hook: Any = None,
    ) -> None:
        import vllm  # noqa: F401  (deliberately lazy)

        self._vllm = vllm
        speculative_config = None
        if draft_model:
            speculative_config = {
                "method": "draft_model",
                "model": draft_model,
                "num_speculative_tokens": int(num_speculative_tokens),
            }
        self.dynamic_gamma_hook = dynamic_gamma_hook
        self.engine = vllm.LLM(
            model=model,
            speculative_config=speculative_config,
            dtype=dtype,
            max_model_len=int(max_model_len),
            gpu_memory_utilization=float(gpu_memory_utilization),
            disable_log_stats=True,
        )

    def generate(self, prompts: Sequence[str], max_tokens: Sequence[int],
                 gamma: Optional[int] = None) -> List[dict]:
        """Run one batch through the real engine and return per-request records."""

        params = [
            self._vllm.SamplingParams(
                temperature=0.0,
                max_tokens=int(limit),
                # vLLM exposes the draft budget at engine construction; a
                # per-round dynamic gamma needs the patched draft loop hook.
            )
            for limit in max_tokens
        ]
        _ = gamma
        import time

        start = time.perf_counter()
        outputs = self.engine.generate(list(prompts), params)
        wall = time.perf_counter() - start
        records: List[dict] = []
        for output in outputs:
            token_ids = list(getattr(output.outputs[0], "token_ids", []) or [])
            records.append({
                "request_id": str(getattr(output, "request_id", "")),
                "tokens": len(token_ids),
                "seconds": wall / max(1, len(outputs)),
            })
        return records


def run_online_replay(
    trajectory: ArrivalTrajectory,
    backend: VLLMOnlineBackend,
    *,
    batch_size: int = 8,
) -> List[dict]:
    """Replay a fixed arrival trace against a real vLLM backend.

    This function only touches the backend that was explicitly constructed;
    the zero-CCU path never reaches it.  It is intentionally thin so a patched
    vLLM draft-loop adapter can drop in without changing the offline simulator.
    """

    import time

    pending = sorted(trajectory.requests, key=lambda request: (request.arrival_s, request.request_id))
    records: List[dict] = []
    index = 0
    epoch = time.perf_counter()
    while index < len(pending):
        batch = pending[index:index + max(1, int(batch_size))]
        target = batch[0].arrival_s
        delay = target - (time.perf_counter() - epoch)
        if delay > 0:
            time.sleep(delay)
        prompts = [
            f"<prompt placeholder tokens={request.prompt_tokens}>" for request in batch
        ]
        outputs = backend.generate(prompts, [request.output_length for request in batch])
        for request, output in zip(batch, outputs):
            records.append({
                "request_id": request.request_id,
                "arrival_s": request.arrival_s,
                "hidden_output_length": request.output_length,
                **output,
            })
        index += len(batch)
    return records



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 4 delayed-speculation serving replay (0 CCU offline by default)"
    )
    sub = parser.add_subparsers(dest="command")

    smoke = sub.add_parser("smoke", help="real L4 16-question mixed-flow smoke comparison")
    smoke.add_argument("--stage1-results", default=str(DEFAULT_STAGE1_RESULTS))
    smoke.add_argument("--out", default=str(REPO_ROOT / "results" / "v2_paper" / "serving_replay_smoke.json"))
    smoke.add_argument("--load", dest="loads", nargs="+", type=float, default=[0.5, 0.95])
    smoke.add_argument("--pattern", dest="patterns", nargs="+", choices=("poisson", "bursty"),
                       default=["poisson", "bursty"])
    smoke.add_argument("--seed", type=int, default=20260301)
    smoke.add_argument("--warmup", type=int, default=None,
                       help="override the L_crit-derived AR-only warmup (default 6..8)")
    smoke.add_argument("--max-batch", type=int, default=8)
    smoke.add_argument("--lookup-budget", type=int, default=8,
                       help="same calibration budget as the Roofline constants")
    smoke.add_argument("--per-request", action="store_true",
                       help="embed full per-request telemetry (large JSON)")
    smoke.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command in (None, "smoke"):
        if args.command is None:
            args = _parse_args(["smoke"])
        report = run_smoke(
            args.stage1_results,
            loads=tuple(args.loads),
            patterns=tuple(args.patterns),
            seed=int(args.seed),
            warmup_tokens=args.warmup,
            max_batch=int(args.max_batch),
            lookup_budget=int(args.lookup_budget),
            include_per_request=bool(args.per_request),
        )
        out = Path(args.out)
        _write_json(out, report)
        if not args.quiet:
            _print_smoke_table(report)
            print()
            print(f"wrote {out}")
        return 0
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

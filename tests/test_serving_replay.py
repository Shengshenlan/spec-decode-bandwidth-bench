"""Tests for ``code/serving_replay.py`` (stdlib ``unittest``; also runs under pytest).

Run with either::

    python3 -m unittest tests.test_serving_replay -v
    python3 -m pytest tests/test_serving_replay.py -q
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import serving_replay as sr  # noqa: E402

STAGE1 = ROOT / "results" / "v2_paper" / "stage1_l4_results.json"
requires_stage1 = unittest.skipUnless(STAGE1.exists(), "stage1_l4_results.json not available")


CALIBRATION_RECORDS = [
    {"batch": 1, "context_tokens": 1000, "gamma": gamma, "speedup": speedup}
    for gamma, speedup in ((1, 1.15), (2, 1.35), (3, 1.45), (5, 1.30), (8, 1.10))
] + [
    {"batch": 1, "context_tokens": 1000, "gamma": gamma, "speedup": speedup}
    for gamma, speedup in ((1, 1.20), (2, 1.32), (3, 1.50))
]


def synthetic_workload(
    *,
    lengths=(4, 6, 8, 40, 64, 96, 12, 24),
    tasks=None,
) -> sr.MeasuredWorkload:
    tasks = tasks or ["synthetic"] * len(lengths)
    requests = []
    for index, (length, task) in enumerate(zip(lengths, tasks)):
        requests.append(sr.ReplayRequest(
            request_id=f"req-{index:02d}",
            prompt_tokens=700 + 17 * index,
            output_length=int(length),
            task=task,
            ttft_s=0.030 + 0.002 * index,
            ar_step_s=0.012 + 0.001 * (index % 3),
            acceptance=sr.AcceptanceProfile.constant(0.72, 8),
            round_scale={0: 1.0, 1: 1.20, 2: 1.45, 3: 1.65, 5: 2.25, 8: 3.10},
        ))
    return sr.MeasuredWorkload(
        requests=requests,
        timing=sr.ServiceTimingModel(
            batch_scale=sr.BatchScaleModel(
                ar_points={1: 1.0, 2: 1.06, 4: 1.16, 8: 1.31},
                spec_points={1: 1.0, 2: 1.07, 4: 1.21, 8: 1.54},
            )
        ),
        calibration_records=CALIBRATION_RECORDS,
        metadata={"source": "synthetic"},
    )


class ObservationLeakageTest(unittest.TestCase):
    def test_observation_fields_exclude_hidden_inputs(self) -> None:
        names = {item.name for item in fields(sr.GateObservation)}
        self.assertEqual(
            names,
            {
                "request_id",
                "prompt_tokens",
                "active_batch",
                "active_kv_tokens",
                "generated_tokens",
                "round_index",
                "survival",
                "survival_rounds",
            },
        )
        for forbidden in ("task", "output_length", "target_length", "acceptance", "gold"):
            self.assertNotIn(forbidden, names)

    def test_changing_hidden_task_label_does_not_change_gate(self) -> None:
        workload_a = synthetic_workload()
        workload_b = synthetic_workload(
            tasks=["nq_open"] * len(workload_a.requests)
        )
        # Every hidden semantic field except the reporting label is identical.
        for left, right in zip(workload_a.requests, workload_b.requests):
            self.assertEqual(left.request_id, right.request_id)
            self.assertEqual(left.output_length, right.output_length)
            self.assertEqual(left.acceptance, right.acceptance)
            self.assertNotEqual(left.task, right.task)

        trajectory_a = sr.make_trajectory(
            workload_a, pattern="poisson", target_load=2.0, seed=99, name="a"
        )
        trajectory_b = sr.make_trajectory(
            workload_b, pattern="poisson", target_load=2.0, seed=99, name="b"
        )
        # Strip the hidden label from the trajectory comparison as well: the
        # simulator may carry it for reporting only.
        trajectory_b = sr.ArrivalTrajectory(
            name=trajectory_b.name,
            pattern=trajectory_b.pattern,
            target_load=trajectory_b.target_load,
            seed=trajectory_b.seed,
            requests=[
                replace(request, task="nq_open") for request in trajectory_a.requests
            ],
        )
        config = sr.ReplayConfig(include_per_request=False)
        gate_a = sr.DelayedSpeculationGate(k_warmup=8, draft_cost_ratio=0.33)
        gate_b = sr.DelayedSpeculationGate(k_warmup=8, draft_cost_ratio=0.33)
        out_a = sr.run_replay(trajectory_a, gate_a, workload_a.timing, config)
        out_b = sr.run_replay(trajectory_b, gate_b, workload_b.timing, config)

        self.assertEqual(gate_a.selections, gate_b.selections)
        self.assertEqual(
            [(item.request_id, item.gammas, item.finish_ms) for item in out_a],
            [(item.request_id, item.gammas, item.finish_ms) for item in out_b],
        )


class WarmupGateTest(unittest.TestCase):
    def test_short_request_never_pays_draft_cost(self) -> None:
        workload = synthetic_workload(lengths=(4,))
        trajectory = sr.make_trajectory(workload, pattern="poisson", target_load=0.5, seed=3)
        gate = sr.DelayedSpeculationGate(k_warmup=8)
        outcomes = sr.run_replay(trajectory, gate, workload.timing, sr.ReplayConfig())
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0].gammas, [0, 0, 0])
        self.assertEqual(outcomes[0].drafted_tokens, 0)
        self.assertEqual(outcomes[0].spec_rounds, 0)
        self.assertGreater(sr.percentile(outcomes[0].itl_ms, 0.95), 0.0)
        self.assertGreater(outcomes[0].ttft_ms, 0.0)

    def test_long_request_activates_spec_only_after_warmup(self) -> None:
        workload = synthetic_workload(lengths=(64,))
        trajectory = sr.make_trajectory(workload, pattern="poisson", target_load=0.5, seed=4)
        gate = sr.DelayedSpeculationGate(k_warmup=8, draft_cost_ratio=0.2)
        outcomes = sr.run_replay(trajectory, gate, workload.timing, sr.ReplayConfig())
        outcome = outcomes[0]
        self.assertEqual(outcome.gammas[:7], [0] * 7)
        self.assertTrue(any(gamma > 0 for gamma in outcome.gammas[7:]))
        self.assertGreater(outcome.drafted_tokens, 0)
        self.assertGreater(outcome.spec_rounds, 0)

    def test_warmup_is_derived_from_lcrit_and_clipped(self) -> None:
        self.assertEqual(sr.derive_warmup_tokens(1.0), 6)
        self.assertEqual(sr.derive_warmup_tokens(6.5), 7)
        self.assertEqual(sr.derive_warmup_tokens(20.0), 8)
        gate = sr.DelayedSpeculationGate.from_lcrit(6.2)
        self.assertEqual(gate.k_warmup, 7)


class PolicySuiteTest(unittest.TestCase):
    def test_seven_strategies_reproduce_complete_metrics(self) -> None:
        workload = synthetic_workload()
        trajectory = sr.make_trajectory(
            workload, pattern="bursty", target_load=2.0, seed=11
        )
        config = sr.ReplayConfig(include_per_request=False)
        first = sr.run_policy_suite(
            trajectory,
            workload.timing,
            workload.calibration_records,
            config=config,
            warmup_tokens=8,
            draft_cost_ratio=0.33,
        )
        second = sr.run_policy_suite(
            trajectory,
            workload.timing,
            workload.calibration_records,
            config=config,
            warmup_tokens=8,
            draft_cost_ratio=0.33,
        )
        self.assertEqual(
            json.dumps(first, sort_keys=True),
            json.dumps(second, sort_keys=True),
        )
        for name in sr.CORE_POLICIES:
            self.assertIn(name, first)
            metrics = first[name]
            for key in (
                "goodput_tokens_per_s",
                "goodput_reqs_per_s",
                "ttft_p95_ms",
                "itl_p95_ms",
                "e2e_p95_ms",
                "slo_attainment",
                "wrong_spec_requests",
                "wrong_spec_overhead_mean_ms",
            ):
                self.assertIn(key, metrics)
                self.assertTrue(math.isfinite(float(metrics[key])), f"{name}.{key}")
            self.assertGreater(metrics["goodput_tokens_per_s"], 0.0)
            self.assertGreater(metrics["itl_p95_ms"], 0.0)
            self.assertGreaterEqual(metrics["slo_attainment"], 0.0)
            self.assertLessEqual(metrics["slo_attainment"], 1.0)
        self.assertIn("oracle", first)
        self.assertTrue(first["oracle"]["uses_oracle"])
        self.assertIn("selected_gamma", first["best_static_k"])
        self.assertIn(first["best_static_k"]["selected_gamma"], sr.STATIC_GAMMAS)
        for gamma in sr.STATIC_GAMMAS:
            self.assertIn(f"static_k_{gamma}", first)
        # The delayed gate's warm-up keeps every short request draft-free.
        self.assertEqual(first["delayed_spec_gate"]["wrong_spec_requests"], 0)

    @requires_stage1
    def test_real_stage1_l4_end_to_end_smoke(self) -> None:
        workload = sr.load_stage1_l4_workload(STAGE1)
        self.assertEqual(len(workload.requests), 16)
        self.assertEqual({request.task for request in workload.requests}, {"gsm8k", "nq_open"})
        report = sr.run_smoke(
            STAGE1,
            loads=(0.95,),
            patterns=("poisson",),
            seed=20260301,
            warmup_tokens=None,
            max_batch=8,
            lookup_budget=8,
            include_per_request=True,
        )
        self.assertEqual(report["schema"], sr.SCHEMA)
        self.assertEqual(report["source"]["num_prompts"], 16)
        block = report["trajectories"]["poisson-load0.95"]
        self.assertEqual(block["trajectory"]["requests"], 16)
        for name in sr.CORE_POLICIES + ("oracle",):
            metrics = block["policies"][name]
            self.assertEqual(metrics["requests"], 16)
            self.assertGreater(metrics["goodput_tokens_per_s"], 0.0)
            self.assertGreater(metrics["itl_p95_ms"], 0.0)
            self.assertGreater(metrics["e2e_p95_ms"], 0.0)
            self.assertEqual(len(metrics["per_request"]), 16)
        self.assertEqual(block["policies"]["delayed_spec_gate"]["wrong_spec_requests"], 0)
        # Every short request must have zero drafted tokens under the gate.
        for outcome in block["policies"]["delayed_spec_gate"]["per_request"]:
            if outcome["output_length"] <= report["warmup_tokens"]:
                self.assertEqual(outcome["drafted_tokens"], 0)
        self.assertGreater(
            block["policies"]["delayed_spec_gate"]["goodput_tokens_per_s"], 0.0
        )
        # JSON round-trip proves the CLI payload is serialisable.
        json.loads(json.dumps(report))


if __name__ == "__main__":
    unittest.main()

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


class ShortRequestSpeculationWinsTest(unittest.TestCase):
    """Issue #17 regression: a *fast* speculated short request is not a loss.

    Under the v1 metric a short request that speculated was automatically
    flagged as ``wrong_spec`` and its ``e2e - ar_only`` gap (queueing included)
    was charged as speculative overhead.  This test builds one short request
    that speculates and finishes sooner than the Always-AR replay, and asserts
    that every new counterfactual surface reports it as a win, never a loss.
    """

    def _workload(self) -> sr.MeasuredWorkload:
        # One 7-token request, gamma=1 is cheap (1.06x) and acceptance is high,
        # so a single speculative round commits several tokens at once.
        request = sr.ReplayRequest(
            request_id="short-win",
            prompt_tokens=128,
            output_length=7,
            task="nq_open",
            ttft_s=0.02,
            ar_step_s=0.010,
            acceptance=sr.AcceptanceProfile.constant(0.95, 8),
            round_scale={0: 1.0, 1: 1.02, 3: 1.05},
        )
        return sr.MeasuredWorkload(
            requests=[request],
            timing=sr.ServiceTimingModel(),
            calibration_records=[],
            metadata={"source": "synthetic"},
        )

    def test_short_request_that_speeds_up_is_a_win_not_a_wrong_spec_loss(self) -> None:
        workload = self._workload()
        trajectory = sr.ArrivalTrajectory(
            name="solo", pattern="poisson", target_load=0.5, seed=7,
            requests=workload.requests,
        )
        config = sr.ReplayConfig(short_request_cutoff=8)
        # Speculate from round 0 so the short request does trigger (otherwise
        # the warm-up gate makes the trigger count trivially zero).
        class _Early(sr.Controller):
            name = "early"

            def plan_round(self, observation: sr.GateObservation) -> sr.RoundDecision:
                return sr.RoundDecision(1, "early")

        outcomes = sr.run_replay(trajectory, _Early(), workload.timing, config)
        ar_outcomes = sr.run_replay(trajectory, sr.AlwaysARController(),
                                    workload.timing, config)
        self.assertEqual(len(outcomes), 1)
        outcome = outcomes[0]
        self.assertTrue(outcome.wrong_spec, "the short request did speculate")
        self.assertGreater(outcome.spec_rounds, 0)

        summary = sr.summarize_outcomes(
            "early", outcomes, config,
            always_ar_outcomes=ar_outcomes, warmup_tokens=8,
        )
        counter = summary["counterfactual"]
        # It really did get faster than Always-AR on the same trace.
        delta = outcome.e2e_ms - ar_outcomes[0].e2e_ms
        self.assertLess(delta, 0.0)
        self.assertEqual(counter["same_trace"]["losses"], 0)
        self.assertEqual(counter["same_trace"]["wins"], 1)
        self.assertEqual(counter["same_trace"]["net_loss"], -1)
        self.assertEqual(counter["short_requests"]["losses"], 0)
        self.assertEqual(counter["short_requests"]["wins"], 1)
        # The v1 trigger flag still counts it (it *is* a trigger), but the
        # trigger count is explicitly documented as not a loss count.
        self.assertEqual(summary["wrong_spec_requests"], 1)
        self.assertEqual(counter["short_request_trigger"][
            "definition_a_output_length_trigger"], 1)
        self.assertIn("trigger, not a loss", counter["short_request_trigger"]["note"]
                      .replace("*", ""))

    def test_warmup_band_trigger_catches_activation_definition_a_misses(self) -> None:
        """Definition B sees activation inside the warm-up band.

        A 20-token request with cutoff 8 is not "short" under definition A, so
        speculating at round 2 (still inside the 8-token warm-up) is invisible
        to definition A but visible to definition B.
        """

        request = sr.ReplayRequest(
            request_id="mid",
            prompt_tokens=128,
            output_length=20,
            ttft_s=0.02,
            ar_step_s=0.010,
            acceptance=sr.AcceptanceProfile.constant(0.8, 8),
            round_scale={0: 1.0, 3: 2.0},
        )
        workload = sr.MeasuredWorkload(
            requests=[request], timing=sr.ServiceTimingModel(),
            calibration_records=[], metadata={},
        )
        trajectory = sr.ArrivalTrajectory(
            name="t", pattern="poisson", target_load=0.5, seed=1,
            requests=workload.requests,
        )

        class _Late(sr.Controller):
            name = "late"

            def plan_round(self, observation: sr.GateObservation) -> sr.RoundDecision:
                return sr.RoundDecision(3 if observation.round_index >= 2 else 0, "late")

        config = sr.ReplayConfig(short_request_cutoff=8)
        outcomes = sr.run_replay(trajectory, _Late(), workload.timing, config)
        ar_outcomes = sr.run_replay(trajectory, sr.AlwaysARController(),
                                    workload.timing, config)
        self.assertGreater(outcomes[0].spec_rounds, 0)
        counter = sr.build_counterfactual(outcomes, ar_outcomes, config, warmup_tokens=8)
        trigger = counter["short_request_trigger"]
        self.assertEqual(trigger["definition_a_output_length_trigger"], 0)
        self.assertEqual(trigger["definition_b_warmup_band_trigger"], 1)

        # With a cutoff that makes the request short, both definitions fire.
        wide = sr.ReplayConfig(short_request_cutoff=20)
        wide_counter = sr.build_counterfactual([], [], wide, warmup_tokens=8)
        self.assertEqual(wide_counter["short_request_trigger"][
            "definition_a_output_length_trigger"], 0)
        wide_counter = sr.build_counterfactual(outcomes, ar_outcomes, wide, warmup_tokens=8)
        self.assertEqual(wide_counter["short_request_trigger"][
            "definition_a_output_length_trigger"], 1)
        self.assertEqual(wide_counter["short_request_trigger"][
            "definition_b_warmup_band_trigger"], 1)


class QueueingIsNotSpeculationCostTest(unittest.TestCase):
    """Issue #17 regression: queueing-only slowdown is not a speculative loss.

    Two requests arrive together.  The policy is pure Always-AR, so no request
    ever speculates and no drafting cost exists.  The second request is slower
    than its *isolated* AR service time purely because it waited behind the
    first.  The v1 ``service_time`` delta is positive (a phantom loss); the
    same-trace delta against an Always-AR replay is exactly zero.
    """

    def _workload(self) -> sr.MeasuredWorkload:
        def make(request_id: str) -> sr.ReplayRequest:
            return sr.ReplayRequest(
                request_id=request_id,
                prompt_tokens=512,
                output_length=32,
                ttft_s=0.05,
                ar_step_s=0.012,
                acceptance=sr.AcceptanceProfile.constant(0.8, 8),
                round_scale={0: 1.0, 3: 2.0},
            )

        return sr.MeasuredWorkload(
            requests=[make("a"), make("b")],
            timing=sr.ServiceTimingModel(),
            calibration_records=[],
            metadata={},
        )

    def test_queueing_only_slowdown_has_zero_same_trace_delta(self) -> None:
        workload = self._workload()
        # Both arrive at t=0, so one must wait, and max_batch=1 forbids sharing
        # a round: the wait is pure queueing.
        trajectory = sr.ArrivalTrajectory(
            name="together", pattern="poisson", target_load=1.0, seed=5,
            requests=[replace(request, arrival_s=0.0) for request in workload.requests],
        )
        config = sr.ReplayConfig(max_batch=1, short_request_cutoff=8)
        outcomes = sr.run_replay(trajectory, sr.AlwaysARController(),
                                 workload.timing, config)
        by_id = {outcome.request_id: outcome for outcome in outcomes}

        # The second request waited: E2E is far above its isolated AR time.
        self.assertGreater(by_id["b"].service_delta_ms, 100.0)
        self.assertGreater(by_id["b"].e2e_ms, by_id["a"].e2e_ms)

        counter = sr.build_counterfactual(outcomes, outcomes, config, warmup_tokens=8)
        # Same-trace: nothing changed, so zero wins, zero losses, no net loss.
        self.assertEqual(counter["same_trace"]["wins"], 0)
        self.assertEqual(counter["same_trace"]["losses"], 0)
        self.assertEqual(counter["same_trace"]["net_loss"], 0)
        self.assertEqual(counter["same_trace"]["total_ms"], 0.0)
        # Service-time: both requests look slow, and the queue-dominated one is
        # counted as a loss.  This is exactly the contamination Issue #17 fixes.
        self.assertEqual(counter["service_time"]["losses"], 1)
        self.assertGreater(counter["service_time"]["net_loss"], 0)
        for row in counter["per_request"]:
            self.assertAlmostEqual(row["same_trace_delta_ms"], 0.0)
            self.assertGreaterEqual(row["service_time_delta_ms"], 0.0)
            # The phantom part of the service-time delta is the queue wait the
            # Always-AR arm pays anyway.
            self.assertGreaterEqual(row["always_ar_queue_ms"], 0.0)
            self.assertAlmostEqual(
                row["service_time_delta_ms"], row["same_trace_delta_ms"] + row["always_ar_queue_ms"]
            )
        # The request served first has no queue, so no phantom loss.
        where = {row["request_id"]: row for row in counter["per_request"]}
        self.assertAlmostEqual(where["a"]["service_time_delta_ms"], 0.0)

    def test_service_time_and_same_trace_disagree_for_a_speculating_policy(self) -> None:
        """A policy that truly speeds up can still look slow vs isolated AR."""

        workload = self._workload()
        trajectory = sr.ArrivalTrajectory(
            name="together", pattern="poisson", target_load=1.0, seed=5,
            requests=[replace(request, arrival_s=0.0) for request in workload.requests],
        )
        config = sr.ReplayConfig(max_batch=1, short_request_cutoff=8)
        gate = sr.DelayedSpeculationGate(k_warmup=1, draft_cost_ratio=0.05)
        outcomes = sr.run_replay(trajectory, gate, workload.timing, config)
        ar_outcomes = sr.run_replay(trajectory, sr.AlwaysARController(),
                                    workload.timing, config)
        self.assertTrue(all(outcome.spec_rounds > 0 for outcome in outcomes))
        counter = sr.build_counterfactual(outcomes, ar_outcomes, config, warmup_tokens=1)
        # Speculation genuinely helped on this trace...
        self.assertGreater(counter["same_trace"]["wins"], 0)
        self.assertLess(counter["same_trace"]["total_ms"], 0.0)
        # ...yet both requests are still "slow" versus the isolated AR time,
        # because they shared the server with each other.
        self.assertEqual(counter["service_time"]["losses"], 2)


class CounterfactualContractTest(unittest.TestCase):
    """Structural guarantees of the counterfactual block."""

    def test_pairing_requires_the_identical_request_population(self) -> None:
        workload = synthetic_workload()
        trajectory = sr.make_trajectory(workload, pattern="poisson",
                                        target_load=0.9, seed=13)
        config = sr.ReplayConfig(include_per_request=False)
        outcomes = sr.run_replay(trajectory, sr.AlwaysARController(),
                                 workload.timing, config)
        # A policy replay from a *different* request population shares no ids
        # with the reference; pairing must refuse rather than silently compare
        # different requests.
        other_workload = sr.MeasuredWorkload(
            requests=[replace(request, request_id=f"other-{request.request_id}")
                      for request in workload.requests],
            timing=workload.timing,
            calibration_records=workload.calibration_records,
            metadata=workload.metadata,
        )
        foreign_trajectory = sr.ArrivalTrajectory(
            name="foreign", pattern=trajectory.pattern,
            target_load=trajectory.target_load, seed=trajectory.seed,
            requests=other_workload.requests,
        )
        foreign_outcomes = sr.run_replay(foreign_trajectory, sr.AlwaysARController(),
                                         other_workload.timing, config)
        with self.assertRaises(ValueError) as caught:
            sr.build_counterfactual(foreign_outcomes, outcomes, config)
        self.assertIn("not the same trace", str(caught.exception))

    def test_arrival_mismatch_is_rejected(self) -> None:
        workload = synthetic_workload()
        trajectory = sr.make_trajectory(workload, pattern="poisson",
                                        target_load=0.9, seed=13)
        config = sr.ReplayConfig(include_per_request=False)
        outcomes = sr.run_replay(trajectory, sr.AlwaysARController(),
                                 workload.timing, config)
        shifted = [replace(outcome, arrival_ms=outcome.arrival_ms + 5.0)
                   for outcome in outcomes]
        with self.assertRaises(ValueError) as caught:
            sr.build_counterfactual(shifted, outcomes, config)
        self.assertIn("arrival differs", str(caught.exception))

    def test_v1_keys_are_unchanged_when_no_reference_is_passed(self) -> None:
        workload = synthetic_workload()
        trajectory = sr.make_trajectory(workload, pattern="poisson",
                                        target_load=0.9, seed=13)
        config = sr.ReplayConfig(include_per_request=False)
        outcomes = sr.run_replay(trajectory, sr.StaticGammaController(3),
                                 workload.timing, config)
        legacy = sr.summarize_outcomes("static_k_3", outcomes, config)
        self.assertNotIn("counterfactual", legacy)
        for key in ("wrong_spec_requests", "net_spec_loss_requests",
                    "net_spec_loss_overhead_mean_ms", "wrong_spec_overhead_mean_ms"):
            self.assertIn(key, legacy)
        enriched = sr.summarize_outcomes("static_k_3", outcomes, config,
                                         always_ar_outcomes=outcomes)
        for key in ("wrong_spec_requests", "net_spec_loss_requests",
                    "net_spec_loss_overhead_mean_ms", "wrong_spec_overhead_mean_ms"):
            self.assertEqual(legacy[key], enriched[key], key)
        self.assertIn("counterfactual", enriched)

    def test_always_ar_is_its_own_zero_delta_reference(self) -> None:
        workload = synthetic_workload()
        for pattern in ("poisson", "bursty"):
            trajectory = sr.make_trajectory(workload, pattern=pattern,
                                            target_load=2.0, seed=17)
            policies = sr.run_policy_suite(
                trajectory, workload.timing, workload.calibration_records,
                config=sr.ReplayConfig(include_per_request=False),
                warmup_tokens=8, draft_cost_ratio=0.33,
            )
            counter = policies["always_ar"]["counterfactual"]
            self.assertEqual(counter["same_trace"]["net_loss"], 0)
            self.assertEqual(counter["same_trace"]["wins"], 0)
            self.assertEqual(counter["same_trace"]["losses"], 0)
            for name in sr.CORE_POLICIES + ("oracle",):
                block = policies[name]["counterfactual"]
                self.assertEqual(block["reference_policy"], "always_ar")
                self.assertEqual(block["same_trace"]["requests"],
                                 policies[name]["requests"])
                self.assertEqual(len(block["per_request"]), policies[name]["requests"])

    def test_net_loss_is_losses_minus_wins(self) -> None:
        workload = synthetic_workload()
        trajectory = sr.make_trajectory(workload, pattern="bursty",
                                        target_load=2.0, seed=19)
        config = sr.ReplayConfig(include_per_request=False)
        outcomes = sr.run_replay(trajectory, sr.StaticGammaController(5),
                                 workload.timing, config)
        ar_outcomes = sr.run_replay(trajectory, sr.AlwaysARController(),
                                    workload.timing, config)
        counter = sr.build_counterfactual(outcomes, ar_outcomes, config)
        for key in ("same_trace", "service_time"):
            block = counter[key]
            self.assertEqual(block["net_loss"], block["losses"] - block["wins"])
            self.assertEqual(block["wins"] + block["losses"] + block["ties"],
                             block["requests"])
            self.assertAlmostEqual(
                block["total_ms"], block["total_loss_ms"] - block["total_gain_ms"]
            )

    def test_degenerate_summary_keeps_the_schema(self) -> None:
        config = sr.ReplayConfig()
        payload = sr.summarize_outcomes("empty", [], config, always_ar_outcomes=[])
        self.assertEqual(payload["requests"], 0)
        self.assertIn("counterfactual", payload)
        self.assertEqual(payload["counterfactual"]["same_trace"]["net_loss"], 0)


class ModelingDisclosureTest(unittest.TestCase):
    """Issue #17 deliverable 3: the assumptions are machine-readable."""

    def test_report_carries_modeling_notes_and_definitions(self) -> None:
        workload = synthetic_workload()
        trajectory = sr.make_trajectory(workload, pattern="poisson",
                                        target_load=0.5, seed=3)
        policies = sr.run_policy_suite(
            trajectory, workload.timing, workload.calibration_records,
            config=sr.ReplayConfig(include_per_request=False),
            warmup_tokens=8, draft_cost_ratio=0.33,
        )
        for name in ("oracle",):
            self.assertFalse(policies[name]["is_global_upper_bound"])
            self.assertEqual(policies[name]["optimizes"],
                             "per-round expected yield per unit round cost")
            self.assertTrue(policies[name]["uses_oracle"])
        for name in sr.CORE_POLICIES + ("oracle",):
            self.assertIn("draft_kv_debt_ms", policies[name])

    def test_module_notes_state_the_three_assumptions(self) -> None:
        notes = sr.MODELING_NOTES
        self.assertIn("ar_ttft_shared_across_policies", notes)
        self.assertIn("draft_kv_build_cost", notes)
        self.assertIn("oracle_scope", notes)
        self.assertIn("not a proven global", notes["oracle_scope"]["statement"])
        self.assertIn("common-mode",
                      notes["ar_ttft_shared_across_policies"]["implication"])
        self.assertIn("NOT charged", notes["draft_kv_build_cost"]["statement"])
        # The docstring states the same three things.
        docstring = sr.__doc__ or ""
        for needle in ("AR TTFT is shared across policies",
                       "Draft-KV build cost",
                       "not a proven global end-to-end goodput upper bound"):
            self.assertIn(needle, docstring)

    def test_draft_kv_debt_prices_only_the_warmup_segment(self) -> None:
        request = sr.ReplayRequest(
            request_id="r", prompt_tokens=4096, output_length=64,
            ttft_s=0.05, ar_step_s=0.010,
            round_scale={0: 1.0, 3: 1.9},
        )
        short_prompt = replace(request, prompt_tokens=16)
        # The estimate must depend on the warm-up length, never on prompt size:
        # a large prompt would otherwise fabricate seconds of phantom debt.
        self.assertAlmostEqual(
            sr.draft_kv_build_cost_seconds(request, 3, 8),
            sr.draft_kv_build_cost_seconds(short_prompt, 3, 8),
        )
        per_token = (1.9 - 1.0) / 3.0
        self.assertAlmostEqual(sr.draft_kv_build_cost_seconds(request, 3, 8),
                               per_token * 9 * 0.010)
        self.assertEqual(sr.draft_kv_build_cost_seconds(request, 0, 8), 0.0)
        self.assertEqual(sr.draft_kv_build_cost_seconds(request, 3, 0), 1 * per_token * 0.010)

    def test_oracle_is_not_labelled_an_upper_bound(self) -> None:
        controller = sr.OracleController()
        self.assertTrue(controller.uses_oracle)
        # The class docstring must withdraw the global-upper-bound claim by
        # marking it explicitly as disproven.
        docstring = (controller.__doc__ or "").lower()
        self.assertIn("not a proven upper bound", docstring.replace("**", ""))
        self.assertIn("per-round expected yield", docstring)


class PaperClaimRecomputeTest(unittest.TestCase):
    """Issue #17 item 2c: the paper's two numeric claims, recomputed exactly.

    The manuscript's RQ4 and counterexample bullets say the gate "eliminates all
    six wrongly speculated short requests" ("六个误判") and "reduces net
    speculative losses from 6--8 to 1--3" ("6–8 降至 1–3").  Those were computed
    with the v1 metric, where "wrong spec" is a *trigger* count and "net loss"
    is measured against the isolated AR service time.  This test pins both the
    old readings (so the sentence stays reproducible) and the corrected
    same-trace readings (so the manuscript sync pass has exact numbers).

    It is skipped when the committed Stage 1 archive is unavailable.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.report = sr.run_smoke(
            STAGE1,
            loads=(0.5, 0.95),
            patterns=("poisson", "bursty"),
            warmup_tokens=None,
            include_per_request=False,
        )

    def test_six_wrongly_speculated_short_requests(self) -> None:
        claims = self.report["paper_claim_recompute"]["aggregate"][
            "claim_six_wrongly_speculated_short_requests"]
        self.assertEqual(claims["text_zh"], "六个误判")
        # Old reading: every static gamma speculates on all short requests.
        self.assertEqual(claims["v1_reading"]["baseline_wrong_spec_requests_range"], "6")
        # Corrected: the same trigger count, with the gate structurally at 0.
        self.assertEqual(
            claims["corrected_reading"]["short_request_triggers_definition_a_range"],
            "6",
        )
        self.assertEqual(
            claims["corrected_reading"]["gate_short_request_triggers_definition_a_range"],
            "0",
        )
        # The gate's zero is structural, not measured: warmup == cutoff.
        policies = self.report["trajectories"]["poisson-load0.95"]["policies"]
        trigger = policies["delayed_spec_gate"]["counterfactual"]["short_request_trigger"]
        self.assertEqual(trigger["cutoff_tokens"], 8)
        self.assertEqual(trigger["warmup_tokens"], 8)
        self.assertIn("0 by construction",
                      trigger["output_length_trigger_invariant"])

    def test_net_loss_six_to_eight_becoming_one_to_three(self) -> None:
        claims = self.report["paper_claim_recompute"]["aggregate"][
            "claim_net_loss_6_8_to_1_3"]
        self.assertEqual(claims["text_zh"], "6–8 降至 1–3")
        self.assertEqual(claims["v1_reading"]["baseline_net_spec_loss_range"], "6..8")
        self.assertEqual(claims["v1_reading"]["gate_net_spec_loss_range"], "1..3")
        # Corrected same-trace reading: the baseline range is *negative* (static
        # speculation wins net) and so is the gate's, which reverses the paper's
        # qualitative story on this metric.
        self.assertEqual(
            claims["corrected_reading"]["baseline_same_trace_net_loss_range"],
            "-11..2",
        )
        self.assertEqual(
            claims["corrected_reading"]["gate_same_trace_net_loss_range"],
            "-9..-2",
        )

    def test_per_trajectory_numbers_are_pinned(self) -> None:
        per = self.report["paper_claim_recompute"]["per_trajectory"]
        expected = {
            # trajectory: (static_k_3 v1 net, static_k_3 same-trace net,
            #              gate v1 net, gate same-trace net)
            "poisson-load0.5": (7, -5, 1, -7),
            "poisson-load0.95": (6, -6, 3, -2),
            "bursty-load0.5": (7, -3, 1, -9),
            "bursty-load0.95": (7, -6, 1, -9),
        }
        for name, (k3_v1, k3_trace, gate_v1, gate_trace) in expected.items():
            row = per[name]
            self.assertEqual(row["baselines"]["static_k_3"]["net_spec_loss_requests_v1"],
                             k3_v1, name)
            self.assertEqual(row["baselines"]["static_k_3"]["same_trace_net_loss"],
                             k3_trace, name)
            self.assertEqual(row["delayed_spec_gate"]["net_spec_loss_requests_v1"],
                             gate_v1, name)
            self.assertEqual(row["delayed_spec_gate"]["same_trace_net_loss"],
                             gate_trace, name)
            # The gate never triggers a short-request speculation on any trace.
            self.assertEqual(row["delayed_spec_gate"]["short_request_triggers_definition_a"], 0)

    def test_short_requests_split_between_wins_and_losses(self) -> None:
        """The gate *does* lose short requests under the same-trace metric.

        This is the finding the old metric could not express: because the v1
        "wrong spec" flag is a trigger count that the gate never trips, the
        paper reported zero short-request harm, while the same-trace
        counterfactual shows the gate does slow some short requests down.
        """

        policies = self.report["trajectories"]["poisson-load0.95"]["policies"]
        gate_short = policies["delayed_spec_gate"]["counterfactual"]["short_requests"]
        static_short = policies["static_k_3"]["counterfactual"]["short_requests"]
        self.assertEqual(policies["delayed_spec_gate"]["wrong_spec_requests"], 0)
        # The gate trips no short-request trigger, yet the same-trace
        # counterfactual still finds short requests that it slows down (queueing
        # behind the longer requests it accelerates) as well as ones it speeds
        # up.  The v1 metric reported the harm as exactly zero.
        self.assertEqual(gate_short["wins"] + gate_short["losses"], 7)
        self.assertGreater(gate_short["losses"], 0)
        self.assertGreater(gate_short["wins"], 0)
        # The gate's short-request harm is not smaller than static gamma=3's in
        # this trace: the safety benefit the paper claims is a *trigger*
        # property, not a same-trace latency property.
        self.assertGreaterEqual(gate_short["losses"], static_short["losses"])

    def test_report_metadata_documents_the_assumptions(self) -> None:
        modeling = self.report["modeling"]
        self.assertIn("ar_ttft_shared_across_policies", modeling)
        self.assertIn("draft_kv_build_cost", modeling)
        self.assertIn("oracle_scope", modeling)
        self.assertEqual(self.report["counterfactual_schema"],
                         sr.COUNTERFACTUAL_SCHEMA)
        self.assertIn("same_trace", self.report["counterfactual_definitions"])
        self.assertIn("service_time", self.report["counterfactual_definitions"])


if __name__ == "__main__":
    unittest.main()

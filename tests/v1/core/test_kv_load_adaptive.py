# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the adaptive KV-load policy.

Two groups: the estimator/policy state machine (synthetic fits), and the
passive observation pipeline (real record/observe calls). None of them claims
to prove that production traffic produces a covered domain.
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from vllm.config.kv_load_adaptive import (
    KVAdaptivePolicyConfig,
    validate_adaptive_window_config,
)
from vllm.config.kv_transfer import KVLoadPolicyConfig
from vllm.v1.core.kv_load_adaptive import (
    LOAD,
    RECOMPUTE,
    AdaptiveThresholdWindowPolicy,
    decide_adaptive,
    observe_adaptive_first_token,
    record_adaptive_decision,
)
from vllm.v1.core.kv_load_estimator import OnlineTauEstimator
from vllm.v1.core.kv_load_policy import StaticThresholdWindowPolicy


def adaptive_config(**overrides):
    values = dict(
        min_tau2=256,
        max_tau2=262144,
        min_samples_per_arm=5,
        max_consecutive_failures=100,
        min_r2=0.1,
        hysteresis=0.0,
        eval_every=1000000,
        sample_history=64,
        rls_forgetting_factor=1.0,
    )
    values.update(overrides)
    return KVAdaptivePolicyConfig(**values)


def policy_config(**overrides):
    values = dict(
        mode="adaptive_threshold_window",
        tau1=128,
        tau2=20000,
        adaptive=adaptive_config(),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class EstimatorStateMachineTest(unittest.TestCase):
    """Synthetic fits; these exercise the update state machine only."""

    def make_estimator(self, **overrides):
        values = dict(
            static_tau1=128,
            static_tau2=20000,
            min_tau2=256,
            max_tau2=262144,
            min_samples=5,
            min_h_span=512,
            max_sample_gap=1024,
            min_r2=0.1,
            hysteresis=0.0,
            max_failures=100,
            eval_every=1000000,
            lam=1.0,
            sample_history=64,
        )
        values.update(overrides)
        return OnlineTauEstimator(**values)

    def test_supported_single_crossing_updates_tau2(self):
        est = self.make_estimator()
        for h in range(1000, 20000, 1000):
            est.add("load", h, 100.0)
            est.add("recompute", h, 0.01 * h)
        event = est.evaluate()
        self.assertTrue(event["updated"])
        self.assertEqual(est.tau2_eff, 10000)
        self.assertEqual(est.tau1_eff, 128)

    def test_dual_window_records_but_does_not_apply_tau1(self):
        est = self.make_estimator()
        for h in range(100, 12100, 250):
            est.add("load", h, 0.002 * h)
            est.add("recompute", h, 1.0 + 2e-7 * h * h)
        event = est.evaluate()
        self.assertTrue(event["updated"])
        self.assertEqual(event["gates"]["shape"], "window")
        self.assertIsNotNone(est.tau1_candidate)
        self.assertTrue(math.isclose(est.tau2_eff, 9472, abs_tol=100))
        self.assertEqual(est.tau1_eff, 128)

    def test_non_overlapping_arms_hold_static(self):
        est = self.make_estimator()
        for h in range(1000, 6000, 1000):
            est.add("load", h, 100.0)
        for h in range(10000, 15000, 1000):
            est.add("recompute", h, 100.0)
        self.assertEqual(est.evaluate()["status"], "keep:insufficient")
        self.assertEqual(est.tau2_eff, 20000)

    def test_sample_history_is_bounded(self):
        est = self.make_estimator(sample_history=8, min_samples=4)
        for h in range(1000, 20000, 1000):
            est.add("load", h, 100.0)
        self.assertEqual(len(est.samples["load"]), 8)

    def _synthetic_estimator(self, candidate, **overrides):
        values = dict(
            max_tau2=262144,
            hysteresis=0.0,
            min_samples=5,
            min_h_span=512,
            max_failures=100,
        )
        values.update(overrides)
        est = self.make_estimator(**values)
        est.covered_segments = lambda: [
            {"lo": 1000.0, "hi": 300000.0, "n_load": 64, "n_recompute": 64}
        ]
        est._quality_and_monotonicity = lambda lo, hi: (True, True)
        est._predicted_regret = lambda tau2, segments=None: 0.0
        est._roots = lambda lo, hi: [
            (1000.0, "low_to_high"),
            (float(candidate), "high_to_low"),
        ]
        return est

    def test_tau2_33280_and_80000_are_supported_with_default_bound(self):
        for candidate in (33280, 80000):
            with self.subTest(candidate=candidate):
                est = self._synthetic_estimator(candidate)
                event = est.evaluate()
                self.assertTrue(event["updated"])
                self.assertEqual(est.tau2_eff, candidate)
                self.assertEqual(event["tau2_root"], float(candidate))
                self.assertEqual(event["tau2_candidate_aligned"], candidate)

    def test_explicit_tau2_max_rejects_out_of_bounds_candidate(self):
        est = self._synthetic_estimator(80000, max_tau2=65536)
        event = est.evaluate()
        self.assertFalse(event["updated"])
        self.assertEqual(event["status"], "keep:tau2_out_of_bounds")
        self.assertEqual(est.tau2_eff, 20000)
        self.assertEqual(event["tau2_candidate"], None)
        self.assertEqual(event["tau2_candidate_aligned"], 80000)
        self.assertEqual(event["tau2_root"], 80000.0)
        self.assertEqual(event["tau2_min"], 256)
        self.assertEqual(event["tau2_max"], 65536)
        self.assertEqual(event["gates"]["tau2_out_of_bounds"], True)

    def test_out_of_bounds_preserves_best_eff_and_current_tau2(self):
        est = self._synthetic_estimator(19000, max_tau2=65536)
        first = est.evaluate()
        self.assertTrue(first["updated"])
        self.assertEqual(est.tau2_eff, 19000)
        self.assertEqual(est.best_eff, 19000)
        est._roots = lambda lo, hi: [
            (1000.0, "low_to_high"),
            (80000.0, "high_to_low"),
        ]
        second = est.evaluate()
        self.assertEqual(second["status"], "keep:tau2_out_of_bounds")
        self.assertEqual(est.tau2_eff, 19000)
        self.assertEqual(est.best_eff, 19000)

    def test_insufficient_domain_clears_stale_candidates(self):
        # A valid candidate in one round must not leak into a later
        # insufficient/gates round.
        est = self._synthetic_estimator(19000)
        first = est.evaluate()
        self.assertIsNotNone(first["tau2_candidate"])
        est.covered_segments = lambda: []
        second = est.evaluate()
        self.assertEqual(second["status"], "keep:insufficient")
        self.assertIsNone(second["tau2_candidate"])
        self.assertIsNone(second["tau1_candidate"])
        self.assertIsNone(est.current_candidate)
        self.assertIsNone(est.tau1_candidate)

    def test_sample_hole_is_not_covered(self):
        # Global min/max overlap, but a hole wider than max_sample_gap splits
        # the load support, so nothing may be fitted across it.
        est = self.make_estimator(min_samples=4, min_h_span=512, max_sample_gap=512)
        for h in (1000, 1300, 1600, 1900, 2200):
            est.add("recompute", h, 100.0)
            est.add("load", h, 110.0)
        for h in (6000, 6300, 6600, 6900, 7200):
            est.add("recompute", h, 100.0 + 0.001 * h)
            est.add("load", h, 110.0)
        est.covered_segments = lambda: OnlineTauEstimator.covered_segments(est)
        segments = est.covered_segments()
        self.assertEqual(len(segments), 2, segments)
        for seg in segments:
            self.assertLessEqual(seg["hi"] - seg["lo"], 1224)
        # No segment may span the 2000..6000 hole.
        self.assertFalse(any(seg["lo"] <= 3000 <= seg["hi"] for seg in segments))

    def test_window_without_internal_load_samples_is_not_updated(self):
        # Passive data where LOAD only happens below tau1 and above tau2: the
        # window interior has no load samples, so the two arms do not share a
        # dense covered segment there and tau2 must stay put.
        est = self.make_estimator(min_samples=4, min_h_span=512, max_sample_gap=1024)
        for h in (500, 800, 1200, 1600):
            est.add("load", h, 110.0)
        for h in (2400, 3200, 4000, 4800, 5600, 6400):
            est.add("recompute", h, 100.0)
        for h in (9000, 9500, 10000, 10500):
            est.add("load", h, 150.0)
        event = est.evaluate()
        self.assertEqual(event["status"], "keep:insufficient")
        self.assertEqual(est.tau2_eff, est.static_tau2)

    def test_dual_window_still_works_on_a_dense_shared_segment(self):
        # Pure state-machine coverage check: dense samples of both arms in one
        # continuous segment. Shows the algorithm, not that passive traffic
        # produces such a segment.
        est = self.make_estimator(min_samples=4, min_h_span=512, max_sample_gap=1024)
        for h in range(1000, 12001, 1000):
            est.add("load", h, 0.002 * h)
            est.add("recompute", h, 1.0 + 2e-7 * h * h)
        event = est.evaluate()
        self.assertEqual(event["gates"]["segments"][0]["n_load"], 12)
        self.assertIn(event["status"], ("update", "keep:hysteresis"))

    def test_small_step_hysteresis_after_three_same_side_evals(self):
        # Deviations >= 20% update immediately; three small deviations on the
        # same side move halfway. Patch fitting inputs to exercise the
        # hysteresis state machine deterministically.
        est = self.make_estimator(
            hysteresis=0.2, max_failures=100, min_samples=5, min_h_span=512
        )
        est.covered_segments = lambda: [
            {"lo": 1000.0, "hi": 30000.0, "n_load": 64, "n_recompute": 64}
        ]
        est._quality_and_monotonicity = lambda lo, hi: (True, True)
        est._predicted_regret = lambda tau2, segments=None: 0.0
        events = []
        for candidate in (19000, 18800, 18000):
            est._roots = lambda lo, hi, c=candidate: [
                (1000.0, "low_to_high"),
                (float(c), "high_to_low"),
            ]
            events.append(est.evaluate())
        self.assertEqual(events[0]["status"], "keep:hysteresis")
        self.assertEqual(events[1]["status"], "keep:hysteresis")
        self.assertEqual(events[2]["status"], "update:small_step")
        self.assertEqual(est.tau2_eff, 19000)  # 20000 + 0.5*(18000-20000)
        self.assertFalse(events[2]["updated"] is False)
        # tau1 is recorded as candidate but intentionally immutable online.
        self.assertEqual(est.tau1_candidate, 1000.0)
        self.assertEqual(est.tau1_eff, 128)


class ConfigTest(unittest.TestCase):
    def test_static_mode_rejects_adaptive_settings(self):
        cfg = policy_config(mode="static_threshold_window", tau2=None)
        with self.assertRaises(ValueError):
            validate_adaptive_window_config(cfg)

    def test_adaptive_requires_static_seed_and_nested_config(self):
        with self.assertRaises(ValueError):
            validate_adaptive_window_config(policy_config(tau2=None))
        with self.assertRaises(ValueError):
            validate_adaptive_window_config(policy_config(adaptive=None))

    def test_invalid_bounds_fail_closed(self):
        with self.assertRaises(ValueError):
            validate_adaptive_window_config(
                policy_config(adaptive=adaptive_config(min_tau2=128))
            )

    def test_unknown_nested_field_fails_closed(self):
        with self.assertRaises(ValueError):
            KVAdaptivePolicyConfig(unknown_field=1)

    def test_alignment_and_min_window_config_validation(self):
        for alignment in (0, -256):
            with self.subTest(alignment=alignment), self.assertRaises(ValueError):
                KVAdaptivePolicyConfig(alignment_tokens=alignment)
        # min_tau2 defaults to tau1 + alignment_tokens and must not be smaller.
        cfg = policy_config(
            adaptive=adaptive_config(alignment_tokens=256, min_tau2=None)
        )
        validate_adaptive_window_config(cfg)
        bad_min = policy_config(
            adaptive=adaptive_config(alignment_tokens=256, min_tau2=383)
        )
        with self.assertRaises(ValueError):
            validate_adaptive_window_config(bad_min)
        bad_max = policy_config(adaptive=adaptive_config(min_tau2=256, max_tau2=255))
        with self.assertRaises(ValueError):
            validate_adaptive_window_config(bad_max)


class GridRootTest(unittest.TestCase):
    """`_roots` must not miss a crossing that lands on a grid point."""

    @staticmethod
    def estimator(load_fn, rec_fn):
        est = OnlineTauEstimator(
            static_tau1=128,
            static_tau2=20000,
            min_tau2=256,
            max_tau2=262144,
            min_samples=4,
            min_h_span=1,
            max_sample_gap=10**9,
        )
        est.load.predict = load_fn
        est.rec.predict = rec_fn
        est._both_sides_measured = lambda root, lo, hi: True
        return est

    def test_exact_zero_midpoint_detected_once(self):
        # delta = 8000 - h: zero exactly on the middle grid point.
        est = self.estimator(lambda h: 8000.0, lambda h: h)
        roots = est._roots(0.0, 16000.0)
        self.assertIsNotNone(roots)
        self.assertEqual(len(roots), 1)
        self.assertEqual(roots[0][1], "high_to_low")
        self.assertAlmostEqual(roots[0][0], 8000.0, places=6)

    def test_low_to_high_zero_is_rejected_as_single_crossing(self):
        # A single low_to_high crossing needs tau1 adaptation, so it must not
        # be accepted as a tau2 update even though the root is found.
        est = self.estimator(lambda h: h, lambda h: 8000.0)
        self.assertIsNone(est._roots(0.0, 16000.0))

    def test_root_at_lo_boundary(self):
        est = self.estimator(lambda h: 8000.0, lambda h: h)
        roots = est._roots(8000.0, 16000.0)
        self.assertIsNotNone(roots)
        self.assertAlmostEqual(roots[0][0], 8000.0, places=6)

    def test_root_at_hi_boundary(self):
        est = self.estimator(lambda h: 8000.0, lambda h: h)
        roots = est._roots(0.0, 8000.0)
        self.assertIsNotNone(roots)
        self.assertAlmostEqual(roots[0][0], 8000.0, places=6)

    def test_shared_zero_between_segments_counted_once(self):
        est = self.estimator(lambda h: 8000.0, lambda h: h)
        roots = est._roots(0.0, 16000.0)
        self.assertEqual(len(roots), 1)

    def test_flat_zero_delta_returns_none(self):
        est = self.estimator(lambda h: 5.0, lambda h: 5.0)
        self.assertIsNone(est._roots(0.0, 16000.0))

    def test_off_grid_root_matches_on_grid_root(self):
        on_grid = self.estimator(lambda h: 8000.0, lambda h: h)
        off_grid = self.estimator(lambda h: 8003.0, lambda h: h)
        a = on_grid._roots(0.0, 16000.0)
        b = off_grid._roots(0.0, 16000.0)
        self.assertEqual(len(a), 1)
        self.assertEqual(len(b), 1)
        self.assertEqual(a[0][1], b[0][1])
        self.assertAlmostEqual(a[0][0], b[0][0], delta=50.0)


def _policy(**overrides):
    values = dict(
        min_tau2=256,
        max_tau2=262144,
        min_samples_per_arm=4,
        max_consecutive_failures=100,
        min_r2=0.0,
        hysteresis=0.0,
        eval_every=1,
        sample_history=256,
        max_sample_gap=4096,
        min_h_span=256,
        alignment_tokens=1,
        exploration_rate=1.0,
        exploration_h_span=8192,
        exploration_max_per_step=8,
        exploration_max_recompute_tokens_per_step=1 << 20,
        exploration_max_consecutive_failures=3,
        exploration_cooldown_decisions=5,
        require_zero_local_hit=True,
    )
    values.update(overrides)
    cfg = SimpleNamespace(
        mode="adaptive_threshold_window",
        tau1=128,
        tau2=8000,
        adaptive=KVAdaptivePolicyConfig(**values),
    )
    return AdaptiveThresholdWindowPolicy(cfg, max_model_len=65536)


def _request(request_id="r1", arrival=100.0, preemptions=0, skip=False, outputs=0):
    return SimpleNamespace(
        request_id=request_id,
        arrival_time=arrival,
        num_preemptions=preemptions,
        num_output_tokens=outputs,
        has_failed_kv_load=False,
        skip_reading_external_kv=skip,
    )


def _request_id_with_sample(policy, *, sampled: bool, prefix: str) -> str:
    """Return a request id whose deterministic exploration draw is `sampled`."""
    index = 0
    while True:
        request_id = f"{prefix}-{index}"
        if policy._sampled(request_id) is sampled:
            return request_id
        index += 1


class ExplorationDecisionTest(unittest.TestCase):
    def test_static_mode_is_unaffected(self):
        cfg = KVLoadPolicyConfig(tau1=1024, tau2=8000)
        policy = StaticThresholdWindowPolicy(cfg)
        self.assertTrue(policy.should_load(matched_tokens=500))
        self.assertFalse(policy.should_load(matched_tokens=4000))
        self.assertTrue(policy.should_load(matched_tokens=9000))

    def test_exploration_flips_the_default_path(self):
        policy = _policy()
        decision = policy.decide(
            request_id="a",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        self.assertEqual(decision.default_path, RECOMPUTE)
        self.assertEqual(decision.actual_path, LOAD)
        self.assertTrue(decision.explored)
        self.assertTrue(decision.should_load)

    def test_out_of_band_is_not_explored(self):
        policy = _policy(exploration_h_span=100)
        decision = policy.decide(
            request_id="a",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        self.assertFalse(decision.explored)
        self.assertEqual(decision.actual_path, decision.default_path)

    def test_skip_local_hit_preemption_ineligible(self):
        for kwargs in (
            {"skip_reading": True},
            {"local_hit": 128},
            {"preemptions": 1},
        ):
            policy = _policy()
            decision = policy.decide(
                request_id="a",
                matched_tokens=4000,
                local_hit_tokens=kwargs.get("local_hit", 0),
                num_preemptions=kwargs.get("preemptions", 0),
                skip_reading=kwargs.get("skip_reading", False),
                step_id=0,
            )
            self.assertFalse(decision.explored, kwargs)

    def test_rate_zero_disables_exploration(self):
        policy = _policy(exploration_rate=0.0)
        decision = policy.decide(
            request_id="a",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        self.assertFalse(decision.explored)
        self.assertFalse(policy.describe()["exploration_enabled"])

    def test_zero_or_negative_h_returns_none(self):
        policy = _policy()
        for value in (0, None, -10):
            self.assertIsNone(
                policy.decide(
                    request_id="a",
                    matched_tokens=value,
                    local_hit_tokens=0,
                    num_preemptions=0,
                    skip_reading=False,
                    step_id=0,
                )
            )

    def test_per_step_budget_limits_exploration(self):
        """Same step, both requests sampled: the second is budget-denied.

        ``exploration_max_per_step=1`` caps a single step; it does not permit
        two explorations, and the budget only returns on the next step.
        """
        policy = _policy(exploration_max_per_step=1)
        first = policy.decide(
            request_id="a",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=7,
        )
        second = policy.decide(
            request_id="b",
            matched_tokens=4100,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=7,
        )
        self.assertTrue(first.explored)
        self.assertFalse(second.explored)
        self.assertEqual(policy.n_explore_skipped_budget, 1)

    def test_unsampled_request_is_not_counted_as_budget_skip(self):
        # The per-step request budget is only known to be exhausted after the
        # draw; an unsampled request must not be reported as skipped on budget.
        policy = _policy(exploration_rate=0.5, exploration_max_per_step=1)
        chosen = _request_id_with_sample(policy, sampled=True, prefix="chosen")
        skipped = _request_id_with_sample(policy, sampled=False, prefix="skipped")
        first = policy.decide(
            request_id=chosen,
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=3,
        )
        self.assertTrue(first.explored)
        self.assertEqual(policy.n_explore_skipped_budget, 0)
        second = policy.decide(
            request_id=skipped,
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=3,
        )
        self.assertFalse(second.explored)
        self.assertEqual(policy.n_explore_skipped_budget, 0)

    def test_next_step_resets_budget(self):
        policy = _policy(exploration_max_per_step=1)
        policy.decide(
            request_id="a",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=7,
        )
        same = policy.decide(
            request_id="b",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=7,
        )
        nxt = policy.decide(
            request_id="c",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=8,
        )
        self.assertFalse(same.explored)
        self.assertTrue(nxt.explored)

    def test_recompute_token_budget_falls_back_to_default(self):
        policy = _policy(
            exploration_max_per_step=8,
            exploration_max_recompute_tokens_per_step=2048,
        )
        decision = policy.decide(
            request_id="a",
            matched_tokens=9000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        self.assertFalse(decision.explored)
        self.assertEqual(decision.default_path, LOAD)
        self.assertEqual(decision.actual_path, decision.default_path)
        self.assertEqual(policy.n_explore_skipped_budget, 1)


class ObservationLifecycleTest(unittest.TestCase):
    def test_training_label_is_the_executed_path(self):
        policy = _policy(exploration_rate=0.0)
        request = _request()
        decision = policy.decide(
            request_id=request.request_id,
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        policy.record_decision(
            request_id=request.request_id,
            decision=decision,
            local_hit_tokens=0,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        self.assertTrue(
            policy.finalize_decision(request_id="r1", final_external_tokens=0)
        )
        policy.observe_first_token(
            request_id="r1",
            observed_at_s=100.2,
            num_preemptions=0,
            has_failed_kv_load=False,
        )
        self.assertEqual(policy.estimator.n_rec, 1)
        self.assertEqual(policy.n_policy_recompute, 1)

    def test_explored_load_counts_separately(self):
        policy = _policy()
        decision = policy.decide(
            request_id="r1",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        self.assertTrue(decision.explored)
        policy.record_decision(
            request_id="r1",
            decision=decision,
            local_hit_tokens=0,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        policy.finalize_decision(request_id="r1", final_external_tokens=4000)
        policy.observe_first_token(
            request_id="r1",
            observed_at_s=100.2,
            num_preemptions=0,
            has_failed_kv_load=False,
        )
        self.assertEqual(policy.n_explore_load, 1)
        self.assertEqual(policy.n_policy_load, 0)

    def test_exploration_failure_opens_circuit_and_cools_down(self):
        policy = _policy(
            exploration_max_consecutive_failures=1,
            exploration_cooldown_decisions=2,
        )
        for i in range(1):
            decision = policy.decide(
                request_id=f"r{i}",
                matched_tokens=4000,
                local_hit_tokens=0,
                num_preemptions=0,
                skip_reading=False,
                step_id=i,
            )
            policy.record_decision(
                request_id=f"r{i}",
                decision=decision,
                local_hit_tokens=0,
                arrival_time_s=100.0,
                num_preemptions=0,
            )
            policy.observe_first_token(
                request_id=f"r{i}",
                observed_at_s=100.2,
                num_preemptions=0,
                has_failed_kv_load=True,
            )
        self.assertEqual(policy.describe()["exploration_cooldown_remaining"], 2)
        cooling = policy.decide(
            request_id="r9",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=9,
        )
        self.assertFalse(cooling.explored)
        self.assertEqual(cooling.actual_path, cooling.default_path)

    def test_policy_failure_does_not_open_exploration_circuit(self):
        policy = _policy(exploration_rate=0.0, exploration_max_consecutive_failures=1)
        decision = policy.decide(
            request_id="r1",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        policy.record_decision(
            request_id="r1",
            decision=decision,
            local_hit_tokens=0,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        policy.observe_first_token(
            request_id="r1",
            observed_at_s=100.2,
            num_preemptions=0,
            has_failed_kv_load=True,
        )
        self.assertEqual(policy.describe()["exploration_cooldown_remaining"], 0)

    def test_abort_discards_pending(self):
        policy = _policy(exploration_rate=0.0)
        decision = policy.decide(
            request_id="r1",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        policy.record_decision(
            request_id="r1",
            decision=decision,
            local_hit_tokens=0,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        self.assertEqual(len(policy._pending), 1)
        policy.discard_request("r1")
        self.assertEqual(len(policy._pending), 0)

    def test_nonzero_local_hit_never_becomes_training_data(self):
        policy = _policy(exploration_rate=0.0)
        decision = policy.decide(
            request_id="r1",
            matched_tokens=4000,
            local_hit_tokens=128,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        policy.record_decision(
            request_id="r1",
            decision=decision,
            local_hit_tokens=128,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        self.assertEqual(len(policy._pending), 0)
        policy.observe_first_token(
            request_id="r1",
            observed_at_s=100.2,
            num_preemptions=0,
            has_failed_kv_load=False,
        )
        self.assertEqual(policy.estimator.n_load, 0)
        self.assertEqual(policy.estimator.n_rec, 0)
        self.assertEqual(policy.n_policy_load + policy.n_policy_recompute, 0)
        self.assertEqual(policy.n_explore_load + policy.n_explore_recompute, 0)
        self.assertEqual(policy.estimator.drop_reasons["nonzero_local_hit"], 1)

    def test_invalid_observation_does_not_count_as_sample(self):
        policy = _policy(exploration_rate=0.0)
        decision = policy.decide(
            request_id="r1",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        policy.record_decision(
            request_id="r1",
            decision=decision,
            local_hit_tokens=0,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        # Zero TTFT is rejected by the estimator.
        policy.observe_first_token(
            request_id="r1",
            observed_at_s=100.0,
            num_preemptions=0,
            has_failed_kv_load=False,
        )
        self.assertEqual(policy.estimator.n_rec, 0)
        self.assertEqual(policy.n_policy_recompute, 0)
        self.assertEqual(policy.estimator.drop_reasons["invalid_observation"], 1)

    def test_failure_then_success_then_failure_does_not_trip_breaker(self):
        policy = _policy(
            exploration_rate=1.0,
            exploration_max_consecutive_failures=2,
            exploration_cooldown_decisions=5,
        )

        def run(token, failed):
            decision = policy.decide(
                request_id=token,
                matched_tokens=4000,
                local_hit_tokens=0,
                num_preemptions=0,
                skip_reading=False,
                step_id=1,
            )
            policy.record_decision(
                request_id=token,
                decision=decision,
                local_hit_tokens=0,
                arrival_time_s=100.0,
                num_preemptions=0,
            )
            if failed:
                policy.fail_observation(request_id=token, reason="kv_load_failure")
            else:
                final = decision.decision_h_tokens if decision.should_load else 0
                policy.finalize_decision(request_id=token, final_external_tokens=final)
                policy.observe_first_token(
                    request_id=token,
                    observed_at_s=100.3,
                    num_preemptions=0,
                    has_failed_kv_load=False,
                )

        run("a", True)
        run("b", False)  # success resets the consecutive counter
        run("c", True)
        self.assertEqual(policy.describe()["exploration_cooldown_remaining"], 0)

        run("d", True)
        self.assertGreater(policy.describe()["exploration_cooldown_remaining"], 0)

    def test_non_exploration_failure_does_not_trip_breaker(self):
        policy = _policy(exploration_rate=0.0, exploration_max_consecutive_failures=1)
        decision = policy.decide(
            request_id="r1",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        policy.record_decision(
            request_id="r1",
            decision=decision,
            local_hit_tokens=0,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        policy.fail_observation(request_id="r1", reason="kv_load_failure")
        self.assertEqual(policy.describe()["exploration_cooldown_remaining"], 0)

    def test_default_budget_reaches_the_high_side(self):
        cfg = SimpleNamespace(
            mode="adaptive_threshold_window",
            tau1=1024,
            tau2=23296,
            adaptive=KVAdaptivePolicyConfig(exploration_rate=1.0),
        )
        policy = AdaptiveThresholdWindowPolicy(cfg, max_model_len=131072)
        self.assertTrue(policy.exploration_high_side_reachable())
        decision = policy.decide(
            request_id="high",
            matched_tokens=24000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        self.assertEqual(decision.default_path, LOAD)
        self.assertEqual(decision.actual_path, RECOMPUTE)
        self.assertTrue(decision.explored)

    def test_tight_budget_reports_high_side_unreachable(self):
        cfg = SimpleNamespace(
            mode="adaptive_threshold_window",
            tau1=1024,
            tau2=23296,
            adaptive=KVAdaptivePolicyConfig(
                exploration_rate=1.0,
                exploration_max_recompute_tokens_per_step=8192,
            ),
        )
        policy = AdaptiveThresholdWindowPolicy(cfg, max_model_len=131072)
        self.assertFalse(policy.exploration_high_side_reachable())
        decision = policy.decide(
            request_id="high",
            matched_tokens=24000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        self.assertFalse(decision.explored)
        self.assertEqual(policy.n_explore_skipped_budget, 1)

    def test_pending_capacity_is_bounded(self):
        policy = _policy(exploration_rate=0.0, max_pending=2)
        for i in range(4):
            decision = policy.decide(
                request_id=f"r{i}",
                matched_tokens=4000,
                local_hit_tokens=0,
                num_preemptions=0,
                skip_reading=False,
                step_id=0,
            )
            policy.record_decision(
                request_id=f"r{i}",
                decision=decision,
                local_hit_tokens=0,
                arrival_time_s=100.0,
                num_preemptions=0,
            )
        self.assertLessEqual(len(policy._pending), 2)

    def test_invalid_inputs_are_dropped(self):
        policy = _policy(exploration_rate=0.0)
        decision = policy.decide(
            request_id="r1",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        policy.record_decision(
            request_id="r1",
            decision=decision,
            local_hit_tokens=0,
            arrival_time_s=0.0,
            num_preemptions=0,
        )
        self.assertEqual(len(policy._pending), 0)
        self.assertEqual(policy.estimator.drop_reasons["invalid_arrival_time"], 1)

    def test_first_token_observed_once(self):
        policy = _policy(exploration_rate=0.0)
        request = _request()
        decision = policy.decide(
            request_id="r1",
            matched_tokens=4000,
            local_hit_tokens=0,
            num_preemptions=0,
            skip_reading=False,
            step_id=0,
        )
        policy.record_decision(
            request_id="r1",
            decision=decision,
            local_hit_tokens=0,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        policy.finalize_decision(request_id="r1", final_external_tokens=0)
        for _ in range(2):
            observe_adaptive_first_token(
                policy,
                request=request,
                num_new_tokens=1,
                observed_at_s=100.5,
            )
            request.num_output_tokens += 1
        self.assertEqual(policy.estimator.n_rec, 1)

    def test_skip_request_never_records(self):
        policy = _policy()
        request = _request(skip=True)
        decision = decide_adaptive(
            policy,
            request=request,
            matched_tokens=4000,
            local_hit_tokens=0,
            step_id=0,
        )
        self.assertFalse(decision.explored)
        record_adaptive_decision(
            policy,
            request=request,
            decision=decision,
            local_hit_tokens=0,
        )
        self.assertEqual(len(policy._pending), 1)  # decided, not skipped here


class OnlineLearningTest(unittest.TestCase):
    """Real decide -> record -> finalize -> observe -> evaluate -> tau2 path.

    No patched ``_roots`` or ``covered_segments``: samples come from the same
    calls the scheduler makes, and both arms appear because exploration mixes
    them at the same H values.
    """

    TRUE_LOAD_PER_TOKEN_MS = 0.002
    TRUE_RECOMPUTE_CONST_MS = 1.0
    TRUE_RECOMPUTE_QUAD = 2e-7

    def _cost(self, path, h):
        if path == RECOMPUTE:
            return self.TRUE_RECOMPUTE_CONST_MS + self.TRUE_RECOMPUTE_QUAD * h * h
        return self.TRUE_LOAD_PER_TOKEN_MS * h

    def _policy(self):
        return _policy(
            exploration_rate=0.5,
            exploration_h_span=100_000,
            exploration_max_per_step=1000,
            exploration_max_recompute_tokens_per_step=1 << 30,
            min_samples_per_arm=4,
            min_h_span=512,
            max_sample_gap=2048,
            eval_every=1,
            min_r2=0.0,
            hysteresis=0.0,
            max_consecutive_failures=10_000,
        )

    def test_cold_start_exploration_updates_tau2(self):
        policy = self._policy()
        static_tau2 = policy.tau2
        for step, h in enumerate(range(6000, 16001, 500)):
            for token in (f"a{h}", f"b{h}", f"c{h}", f"d{h}"):
                decision = decide_adaptive(
                    policy,
                    request=_request(request_id=token),
                    matched_tokens=h,
                    local_hit_tokens=0,
                    step_id=step,
                )
                if decision is None:
                    continue
                record_adaptive_decision(
                    policy,
                    request=_request(request_id=token),
                    decision=decision,
                    local_hit_tokens=0,
                )
                final = h if decision.should_load else 0
                policy.finalize_decision(request_id=token, final_external_tokens=final)
                policy.observe_first_token(
                    request_id=token,
                    observed_at_s=100.0 + self._cost(decision.actual_path, h) / 1000.0,
                    num_preemptions=0,
                    has_failed_kv_load=False,
                )

        self.assertGreater(
            policy.n_explore_load + policy.n_explore_recompute, 0, "no exploration"
        )
        segments = policy.estimator.covered_segments()
        self.assertTrue(segments, "cold-start data produced no covered segment")
        self.assertTrue(
            any(seg["n_load"] >= 4 and seg["n_recompute"] >= 4 for seg in segments)
        )
        self.assertTrue(
            any(event["updated"] for event in policy.estimator.evaluations),
            "tau2 never updated from real observation samples",
        )
        self.assertNotEqual(policy.tau2, static_tau2)
        # The next decision must use the updated window.
        nxt = decide_adaptive(
            policy,
            request=_request(request_id="after"),
            matched_tokens=policy.tau2,
            local_hit_tokens=0,
            step_id=step,
        )
        self.assertTrue(nxt.should_load)  # H == tau2 loads

    def test_no_exploration_keeps_static_without_cross_arm_coverage(self):
        policy = _policy(exploration_rate=0.0, eval_every=1)
        static_tau2 = policy.tau2
        for step, h in enumerate(range(2000, 7001, 500)):
            token = f"p{h}"
            decision = decide_adaptive(
                policy,
                request=_request(request_id=token),
                matched_tokens=h,
                local_hit_tokens=0,
                step_id=step,
            )
            record_adaptive_decision(
                policy,
                request=_request(request_id=token),
                decision=decision,
                local_hit_tokens=0,
            )
            final = h if decision.should_load else 0
            policy.finalize_decision(request_id=token, final_external_tokens=final)
            policy.observe_first_token(
                request_id=token,
                observed_at_s=100.0 + self._cost(decision.actual_path, h) / 1000.0,
                num_preemptions=0,
                has_failed_kv_load=False,
            )
        self.assertEqual(policy.estimator.n_load, 0)
        self.assertGreater(policy.estimator.n_rec, 0)
        self.assertFalse(policy.estimator.covered_segments())
        self.assertEqual(policy.tau2, static_tau2)

# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the adaptive KV-load policy.

Two groups: the estimator/policy state machine (synthetic fits), and the
passive observation pipeline (real record/observe calls). None of them claims
to prove that production traffic produces a covered domain.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

from vllm.config.kv_load_adaptive import (
    KVAdaptivePolicyConfig,
    validate_adaptive_window_config,
)
from vllm.v1.core.kv_load_adaptive import (
    AdaptiveThresholdWindowPolicy,
    finalize_adaptive_decision,
    observe_adaptive_first_token,
    record_adaptive_decision,
)
from vllm.v1.core.kv_load_estimator import OnlineTauEstimator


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
        est._predicted_regret = lambda tau2: 0.0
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
        self.assertFalse(
            any(seg["lo"] <= 3000 <= seg["hi"] for seg in segments)
        )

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
        # v3.1: >=20% deviation updates immediately; same-side >=3 small
        # deviations move half-way. Patch the fitting inputs so the hysteresis
        # state machine itself is exercised deterministically.
        est = self.make_estimator(hysteresis=0.2, max_failures=100,
                                  min_samples=5, min_h_span=512)
        est.covered_segments = lambda: [
            {"lo": 1000.0, "hi": 30000.0, "n_load": 64, "n_recompute": 64}
        ]
        est._quality_and_monotonicity = lambda lo, hi: (True, True)
        est._predicted_regret = lambda tau2: 0.0
        events = []
        for candidate in (19000, 18800, 18000):
            est._roots = lambda lo, hi, c=candidate: [
                (1000.0, "low_to_high"), (float(c), "high_to_low")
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
        bad_max = policy_config(
            adaptive=adaptive_config(min_tau2=256, max_tau2=255)
        )
        with self.assertRaises(ValueError):
            validate_adaptive_window_config(bad_max)


class AdaptiveObservationTest(unittest.TestCase):
    def setUp(self):
        self.policy = AdaptiveThresholdWindowPolicy(policy_config(), max_model_len=262144)

    @staticmethod
    def request():
        return SimpleNamespace(
            request_id="r1",
            arrival_time=100.0,
            num_preemptions=0,
            num_output_tokens=0,
            has_failed_kv_load=False,
        )

    def test_load_observation_is_completed_once(self):
        kwargs = dict(
            request_id="r1",
            matched_tokens=4096,
            local_hit_tokens=0,
            should_load=True,
            arrival_time_s=100.0,
            num_preemptions=0,
        )
        self.policy.record_decision(**kwargs)
        self.policy.record_decision(**kwargs)
        self.policy.finalize_decision(request_id="r1", final_external_tokens=4096)
        self.policy.observe_first_token(
            request_id="r1", observed_at_s=100.2, num_preemptions=0,
            has_failed_kv_load=False,
        )
        self.assertEqual(self.policy.estimator.n_load, 1)
        self.assertEqual(len(self.policy._pending), 0)

    def test_replay_zeroed_load_is_dropped(self):
        self.policy.record_decision(
            request_id="r1", matched_tokens=4096, local_hit_tokens=0,
            should_load=True, arrival_time_s=100.0, num_preemptions=0,
        )
        self.assertFalse(
            self.policy.finalize_decision(request_id="r1", final_external_tokens=0)
        )
        self.assertEqual(len(self.policy._pending), 0)
        self.assertEqual(self.policy.estimator.drop_reasons["load_declined"], 1)
        self.policy.observe_first_token(
            request_id="r1", observed_at_s=100.2, num_preemptions=0,
            has_failed_kv_load=False,
        )
        self.assertEqual(self.policy.estimator.n_load, 0)
        self.assertEqual(self.policy.estimator.n_rec, 0)

    def test_shortened_load_is_dropped(self):
        self.policy.record_decision(
            request_id="r1", matched_tokens=4096, local_hit_tokens=0,
            should_load=True, arrival_time_s=100.0, num_preemptions=0,
        )
        self.assertFalse(
            self.policy.finalize_decision(request_id="r1", final_external_tokens=2048)
        )
        self.assertEqual(
            self.policy.estimator.drop_reasons["load_length_changed"], 1
        )

    def test_policy_recompute_stays_a_valid_sample(self):
        self.policy.record_decision(
            request_id="r1", matched_tokens=4096, local_hit_tokens=0,
            should_load=False, arrival_time_s=100.0, num_preemptions=0,
        )
        self.assertTrue(
            self.policy.finalize_decision(request_id="r1", final_external_tokens=0)
        )
        self.policy.observe_first_token(
            request_id="r1", observed_at_s=100.2, num_preemptions=0,
            has_failed_kv_load=False,
        )
        self.assertEqual(self.policy.estimator.n_rec, 1)

    def test_recompute_that_loaded_external_is_dropped(self):
        self.policy.record_decision(
            request_id="r1", matched_tokens=4096, local_hit_tokens=0,
            should_load=False, arrival_time_s=100.0, num_preemptions=0,
        )
        self.assertFalse(
            self.policy.finalize_decision(request_id="r1", final_external_tokens=4096)
        )
        self.assertEqual(
            self.policy.estimator.drop_reasons["recompute_loaded_external"], 1
        )

    def test_newer_decision_replaces_a_failed_attempt(self):
        self.policy.record_decision(
            request_id="r1", matched_tokens=4096, local_hit_tokens=0,
            should_load=True, arrival_time_s=100.0, num_preemptions=0,
        )
        self.policy.discard_request("r1")
        self.policy.record_decision(
            request_id="r1", matched_tokens=8192, local_hit_tokens=0,
            should_load=True, arrival_time_s=100.5, num_preemptions=0,
        )
        self.assertEqual(
            self.policy._pending["r1"].decision_h_tokens, 8192
        )
        self.policy.finalize_decision(request_id="r1", final_external_tokens=8192)
        self.policy.observe_first_token(
            request_id="r1", observed_at_s=101.0, num_preemptions=0,
            has_failed_kv_load=False,
        )
        self.assertEqual(self.policy.estimator.n_load, 1)

    def test_policy_requires_static_tau2_inside_bounds(self):
        with self.assertRaises(ValueError):
            AdaptiveThresholdWindowPolicy(
                policy_config(tau2=100), max_model_len=262144
            )

    def test_nonzero_local_hit_is_dropped(self):
        self.policy.record_decision(
            request_id="r1", matched_tokens=4096, local_hit_tokens=512,
            should_load=True, arrival_time_s=100.0, num_preemptions=0,
        )
        self.assertEqual(len(self.policy._pending), 0)
        self.assertEqual(self.policy.estimator.drop_reasons["nonzero_local_hit"], 1)

    def test_preemption_and_load_failure_are_not_fitted(self):
        for request_id, failed in (("r1", False), ("r2", True)):
            self.policy.record_decision(
                request_id=request_id, matched_tokens=4096, local_hit_tokens=0,
                should_load=False, arrival_time_s=100.0, num_preemptions=0,
            )
            self.policy.observe_first_token(
                request_id=request_id, observed_at_s=100.2,
                num_preemptions=0 if failed else 1, has_failed_kv_load=failed,
            )
        self.assertEqual(self.policy.estimator.n_rec, 0)
        self.assertEqual(self.policy.estimator.n_dropped, 2)

    def test_helper_ignores_later_decode_output(self):
        request = self.request()
        request.num_output_tokens = 2
        observe_adaptive_first_token(
            self.policy, request=request, num_new_tokens=1, observed_at_s=100.1
        )
        self.assertEqual(self.policy.estimator.n_load, 0)

    def test_discard_clears_pending(self):
        self.policy.record_decision(
            request_id="r1", matched_tokens=4096, local_hit_tokens=0,
            should_load=True, arrival_time_s=100.0, num_preemptions=0,
        )
        self.assertEqual(len(self.policy._pending), 1)
        self.policy.discard_request("r1")
        self.assertEqual(len(self.policy._pending), 0)

    def test_request_without_optional_failure_field_is_observed(self):
        request = SimpleNamespace(
            request_id="r1", arrival_time=100.0, num_preemptions=0,
            num_output_tokens=0,
        )
        self.policy.record_decision(
            request_id="r1", matched_tokens=4096, local_hit_tokens=0,
            should_load=True, arrival_time_s=100.0, num_preemptions=0,
        )
        observe_adaptive_first_token(
            self.policy, request=request, num_new_tokens=1, observed_at_s=100.2
        )
        self.assertEqual(self.policy.estimator.n_load, 1)

    def test_request_level_skip_is_not_recorded_as_policy_sample(self):
        request = self.request()
        request.skip_reading_external_kv = True
        record_adaptive_decision(
            self.policy, request=request, matched_tokens=4096,
            local_hit_tokens=0, should_load=False,
        )
        self.assertEqual(len(self.policy._pending), 0)
        self.assertEqual(self.policy.estimator.n_rec, 0)

    def test_policy_min_tau2_defaults_to_tau1_plus_alignment(self):
        cfg = policy_config(
            adaptive=adaptive_config(alignment_tokens=256, min_tau2=None)
        )
        policy = AdaptiveThresholdWindowPolicy(cfg, max_model_len=262144)
        self.assertEqual(policy.estimator.min_tau2, 128 + 256)

    def test_default_upper_bound_is_max_model_len(self):
        cfg = policy_config(adaptive=adaptive_config(max_tau2=None))
        policy = AdaptiveThresholdWindowPolicy(cfg, max_model_len=65536)
        est = policy.estimator
        self.assertEqual(est.max_tau2, 65536)
        est.covered_segments = lambda: [
            {"lo": 1000.0, "hi": 300000.0, "n_load": 64, "n_recompute": 64}
        ]
        est._quality_and_monotonicity = lambda lo, hi: (True, True)
        est._predicted_regret = lambda tau2: 0.0
        est._roots = lambda lo, hi: [
            (1000.0, "low_to_high"),
            (80000.0, "high_to_low"),
        ]
        event = est.evaluate()
        policy._sync_tau2(event)
        self.assertEqual(event["status"], "keep:tau2_out_of_bounds")
        self.assertEqual(policy.tau2, 20000)
        # With the true old tau2=20000, H=30000 loads; a bad clamp to 65536
        # would have made it recompute.
        self.assertTrue(policy.should_load(matched_tokens=30000))

    def test_tau2_update_changes_next_should_load(self):
        cfg = policy_config(adaptive=adaptive_config(max_tau2=None))
        policy = AdaptiveThresholdWindowPolicy(cfg, max_model_len=262144)
        est = policy.estimator
        est.covered_segments = lambda: [
            {"lo": 1000.0, "hi": 300000.0, "n_load": 64, "n_recompute": 64}
        ]
        est._quality_and_monotonicity = lambda lo, hi: (True, True)
        est._predicted_regret = lambda tau2: 0.0
        est._roots = lambda lo, hi: [
            (1000.0, "low_to_high"),
            (80000.0, "high_to_low"),
        ]
        event = est.evaluate()
        policy._sync_tau2(event)
        self.assertEqual(policy.tau2, 80000)
        self.assertFalse(policy.should_load(matched_tokens=70000))
        self.assertTrue(policy.should_load(matched_tokens=80000))


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive dual-threshold window with bounded online exploration.

The static ``should_load`` decision stays authoritative. This policy adds:

* a passive estimator that fits load and recompute costs separately and may
  move ``tau2`` when both arms were observed on a shared, hole-free interval;
* bounded *exploration*: for a small fraction of eligible requests, the
  opposite arm of the default window decision is executed once, so the
  estimator can obtain samples on the other side of the boundary.

Exploration is opt-in (``adaptive.exploration_rate > 0``), capped per step and
per step by a recompute-token budget, disabled by a circuit breaker after
consecutive exploration load failures, and reproducible for a given request id
through a stable SHA-256 based sample.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.kv_load_estimator import KVLoadObservation, OnlineTauEstimator
from vllm.v1.core.kv_load_policy import StaticThresholdWindowPolicy

logger = init_logger(__name__)

LOAD = "load"
RECOMPUTE = "recompute"

_SAMPLE_SALT = b"vllm-kv-load-exploration-v1"


@dataclass(frozen=True)
class AdaptiveDecision:
    """One decision for one external lookup.

    ``default_path`` is what the static window would do; ``actual_path`` is
    what the scheduler must execute after exploration. Only ``actual_path``
    may be recorded as an observation.
    """

    decision_h_tokens: int
    default_path: str
    actual_path: str
    explored: bool

    @property
    def should_load(self) -> bool:
        return self.actual_path == LOAD


class AdaptiveThresholdWindowPolicy(StaticThresholdWindowPolicy):
    """Static window decisions plus bounded online ``tau2`` adaptation."""

    def __init__(self, cfg: Any, *, max_model_len: int | None = None) -> None:
        super().__init__(cfg)
        if self.tau2 is None:
            raise ValueError("adaptive mode requires a finite static tau2")
        adaptive = cfg.adaptive
        align = adaptive.alignment_tokens
        if align < 1:
            raise ValueError("adaptive.alignment_tokens must be >= 1")
        min_tau2 = adaptive.min_tau2
        if min_tau2 is None:
            min_tau2 = self.tau1 + align
        if min_tau2 < self.tau1 + align:
            raise ValueError("adaptive.min_tau2 must be >= tau1 + alignment_tokens")
        # Default upper bound is the model's context length. An explicit
        # adaptive.max_tau2 is the user's chosen limit and is not replaced.
        max_tau2 = adaptive.max_tau2
        if max_tau2 is None:
            max_tau2 = max_model_len
        if max_tau2 is None:
            raise ValueError(
                "adaptive mode requires adaptive.max_tau2 or max_model_len"
            )
        if max_tau2 < min_tau2:
            raise ValueError("adaptive.max_tau2 must be >= min_tau2")
        if not min_tau2 <= self.tau2 <= max_tau2:
            raise ValueError(
                "adaptive mode requires min_tau2 <= static tau2 <= max_tau2"
            )
        self.max_model_len = max_model_len
        self.estimator = OnlineTauEstimator(
            self.tau1,
            self.tau2,
            min_tau2=min_tau2,
            max_tau2=max_tau2,
            lam=adaptive.rls_forgetting_factor,
            hysteresis=adaptive.hysteresis,
            min_samples=adaptive.min_samples_per_arm,
            min_h_span=adaptive.min_h_span,
            max_sample_gap=adaptive.max_sample_gap,
            max_failures=adaptive.max_consecutive_failures,
            min_r2=adaptive.min_r2,
            eval_every=adaptive.eval_every,
            alignment_tokens=adaptive.alignment_tokens,
            sample_history=adaptive.sample_history,
        )
        self._pending: dict[str, KVLoadObservation] = {}
        self.max_pending = adaptive.max_pending
        self.require_zero_local_hit = adaptive.require_zero_local_hit

        # Exploration configuration (exploration_rate == 0 disables it).
        self.exploration_rate = adaptive.exploration_rate
        self.exploration_h_span = adaptive.exploration_h_span
        self.exploration_max_per_step = adaptive.exploration_max_per_step
        self.exploration_max_recompute_tokens_per_step = (
            adaptive.exploration_max_recompute_tokens_per_step
        )
        self.exploration_max_consecutive_failures = (
            adaptive.exploration_max_consecutive_failures
        )
        self.exploration_cooldown_decisions = adaptive.exploration_cooldown_decisions

        self._step_id = -1
        self._explore_requests_used = 0
        self._explore_recompute_tokens_used = 0
        self._exploration_failures = 0
        self._cooldown_remaining = 0

        self.n_policy_load = 0
        self.n_policy_recompute = 0
        self.n_explore_load = 0
        self.n_explore_recompute = 0
        self.n_explore_skipped_budget = 0
        self.n_explore_cooldown = 0

        if self.exploration_rate <= 0.0:
            logger.info(
                "kv_load_policy adaptive: exploration is disabled; cold-start "
                "passive traffic may keep tau2 static indefinitely"
            )
        elif not self.exploration_high_side_reachable():
            logger.warning(
                "kv_load_policy adaptive: exploration_max_recompute_tokens_per_step"
                "=%d is below tau2=%s, so exploring recompute above tau2 is "
                "unreachable; only downward tau2 adaptation is possible",
                self.exploration_max_recompute_tokens_per_step,
                self.tau2,
            )

    def exploration_high_side_reachable(self) -> bool:
        """True when an above-tau2 H can still be explored within budget."""
        bounds = self._exploration_bounds()
        if bounds is None or self.tau2 is None:
            return False
        lo, hi = bounds
        # The high side is strictly above tau2, so its cheapest candidate is
        # tau2 + 1 token, not tau2 itself.
        high_min = max(lo, self.tau2 + 1)
        if high_min > hi:
            return False
        return high_min <= self.exploration_max_recompute_tokens_per_step

    # ------------------------------------------------------------------ decide
    def decide(
        self,
        *,
        request_id: str,
        matched_tokens: int | None,
        local_hit_tokens: int,
        num_preemptions: int,
        skip_reading: bool,
        step_id: int,
    ) -> AdaptiveDecision | None:
        """Return the default and executed path for one external lookup."""
        if matched_tokens is None or matched_tokens <= 0:
            return None
        default_path = (
            LOAD if super().should_load(matched_tokens=matched_tokens) else RECOMPUTE
        )
        actual_path = default_path
        explored = False

        if self._eligible(
            matched_tokens=matched_tokens,
            local_hit_tokens=local_hit_tokens,
            num_preemptions=num_preemptions,
            skip_reading=skip_reading,
            step_id=step_id,
        ) and self._sampled(request_id):
            candidate = RECOMPUTE if default_path == LOAD else LOAD
            if self._budget_allows(candidate, matched_tokens):
                actual_path, explored = candidate, True
                self._explore_requests_used += 1
                if candidate == RECOMPUTE:
                    self._explore_recompute_tokens_used += matched_tokens
            else:
                self.n_explore_skipped_budget += 1

        return AdaptiveDecision(
            decision_h_tokens=matched_tokens,
            default_path=default_path,
            actual_path=actual_path,
            explored=explored,
        )

    def _roll_step(self, step_id: int) -> None:
        if step_id == self._step_id:
            return
        self._step_id = step_id
        self._explore_requests_used = 0
        self._explore_recompute_tokens_used = 0

    def _eligible(
        self,
        *,
        matched_tokens: int,
        local_hit_tokens: int,
        num_preemptions: int,
        skip_reading: bool,
        step_id: int,
    ) -> bool:
        if self.exploration_rate <= 0.0:
            return False
        if num_preemptions or skip_reading:
            return False
        if self.require_zero_local_hit and local_hit_tokens != 0:
            return False
        if matched_tokens <= 0 or not self._in_band(matched_tokens):
            return False
        self._roll_step(step_id)
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            self.n_explore_cooldown += 1
            return False
        if self._explore_requests_used >= self.exploration_max_per_step:
            self.n_explore_skipped_budget += 1
            return False
        return True

    def _in_band(self, matched_tokens: int) -> bool:
        bounds = self._exploration_bounds()
        if bounds is None:
            return False
        lo, hi = bounds
        return lo <= matched_tokens <= hi

    def _exploration_bounds(self) -> tuple[int, int] | None:
        tau2 = self.tau2
        if tau2 is None:
            return None
        lo = max(1, tau2 - self.exploration_h_span)
        hi = tau2 + self.exploration_h_span
        if self.max_model_len is not None:
            hi = min(self.max_model_len - 1, hi)
        if lo > hi:
            return None
        return lo, hi

    def _budget_allows(self, candidate: str, matched_tokens: int) -> bool:
        if self._explore_requests_used >= self.exploration_max_per_step:
            return False
        if candidate == RECOMPUTE:
            return (
                self._explore_recompute_tokens_used + matched_tokens
                <= self.exploration_max_recompute_tokens_per_step
            )
        return True

    def _sampled(self, request_id: str) -> bool:
        digest = hashlib.sha256(_SAMPLE_SALT + request_id.encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return value < self.exploration_rate

    # --------------------------------------------------------------- recording
    def record_decision(
        self,
        *,
        request_id: str,
        decision: AdaptiveDecision,
        local_hit_tokens: int,
        arrival_time_s: float,
        num_preemptions: int,
    ) -> None:
        """Store the observation of a decision that may still be corrected."""
        if num_preemptions:
            self.estimator.drop("preempted_before_decision")
            return
        if self.require_zero_local_hit and local_hit_tokens != 0:
            # Local prefix hits would mix prefill-only cost into the incremental
            # external H sample, so such requests are never training data.
            self.estimator.drop("nonzero_local_hit")
            return
        if arrival_time_s <= 0.0:
            self.estimator.drop("invalid_arrival_time")
            return
        if len(self._pending) >= self.max_pending:
            oldest = next(iter(self._pending))
            del self._pending[oldest]
            self.estimator.drop("pending_capacity")
        self._pending[request_id] = KVLoadObservation(
            request_id=request_id,
            decision_h_tokens=decision.decision_h_tokens,
            path=decision.actual_path,  # type: ignore[arg-type]
            arrival_time_s=arrival_time_s,
            local_hit_tokens=local_hit_tokens,
            default_path=decision.default_path,  # type: ignore[arg-type]
            explored=decision.explored,
        )

    def finalize_decision(self, *, request_id: str, final_external_tokens: int) -> bool:
        """Keep the observation only if it matches the executed path."""
        observation = self._pending.get(request_id)
        if observation is None:
            return False
        if observation.path == RECOMPUTE:
            if final_external_tokens == 0:
                return True
            del self._pending[request_id]
            self.estimator.drop("recompute_loaded_external")
            return False
        if final_external_tokens == observation.decision_h_tokens:
            return True
        del self._pending[request_id]
        if final_external_tokens == 0:
            self.estimator.drop("load_declined")
        else:
            self.estimator.drop("load_length_changed")
        return False

    def observe_first_token(
        self,
        *,
        request_id: str,
        observed_at_s: float,
        num_preemptions: int,
        has_failed_kv_load: bool,
    ) -> dict[str, Any] | None:
        observation = self._pending.pop(request_id, None)
        if observation is None:
            return None
        if num_preemptions:
            self.estimator.drop("preempted_before_first_token")
            return None
        if has_failed_kv_load:
            self.estimator.drop("kv_load_failure")
            if observation.explored:
                self._record_exploration_failure()
            return None
        ttft_ms = (observed_at_s - observation.arrival_time_s) * 1000.0
        before_load, before_rec = self.estimator.n_load, self.estimator.n_rec
        event = self.estimator.add(
            observation.path, observation.decision_h_tokens, ttft_ms
        )
        accepted = (
            self.estimator.n_load > before_load
            or self.estimator.n_rec > before_rec
        )
        if accepted:
            self._count_sample(observation)
        self._sync_tau2(event)
        return event

    def _count_sample(self, observation: KVLoadObservation) -> None:
        if observation.explored:
            if observation.path == LOAD:
                self.n_explore_load += 1
            else:
                self.n_explore_recompute += 1
            # A completed exploration sample breaks the consecutive-failure run.
            self._exploration_failures = 0
            return
        if observation.path == LOAD:
            self.n_policy_load += 1
        else:
            self.n_policy_recompute += 1

    def fail_observation(self, *, request_id: str, reason: str) -> None:
        """Atomically finish a pending observation as a failure.

        Only an explored load that failed counts towards the exploration
        circuit breaker; policy-path failures and plain aborts do not.
        """
        observation = self._pending.pop(request_id, None)
        if observation is None:
            return
        self.estimator.drop(reason)
        if reason == "kv_load_failure" and observation.explored:
            self._record_exploration_failure()

    def _record_exploration_failure(self) -> None:
        self._exploration_failures += 1
        if self._exploration_failures < self.exploration_max_consecutive_failures:
            return
        self._exploration_failures = 0
        self._cooldown_remaining = self.exploration_cooldown_decisions
        logger.warning(
            "kv_load_policy adaptive: exploration paused after %d consecutive "
            "load failures; resuming after %d eligible decisions",
            self.exploration_max_consecutive_failures,
            self.exploration_cooldown_decisions,
        )

    def discard_request(self, request_id: str) -> None:
        self._pending.pop(request_id, None)

    # ------------------------------------------------------------------ output
    def _sync_tau2(self, event: dict[str, Any] | None) -> None:
        if event is None:
            return
        old_tau2 = self.tau2
        self.tau2 = self.estimator.tau2_eff
        if not event.get("updated") and self.tau2 == old_tau2:
            return
        snapshot = self.estimator.snapshot()
        logger.info(
            "kv_load_policy adaptive tau2 %s -> %s (status=%s, n_load=%d, "
            "n_recompute=%d, segments=%s, r2=%s, candidate=%s, root=%s, drops=%s)",
            old_tau2,
            self.tau2,
            event.get("status"),
            event.get("n_load", 0),
            event.get("n_recompute", 0),
            snapshot["covered_segments"],
            {
                arm: round(details["r2"], 4)
                for arm, details in snapshot["coefficients"].items()
            },
            event.get("tau2_candidate"),
            event.get("tau2_root"),
            snapshot["drop_reasons"],
        )

    def describe(self) -> dict[str, Any]:
        snapshot = self.estimator.snapshot()
        return {
            "mode": "adaptive_threshold_window",
            "tau1": self.tau1,
            "tau2": self.tau2,
            "pending_observations": len(self._pending),
            "max_sample_gap": self.estimator.max_sample_gap,
            "covered_segments": snapshot["covered_segments"],
            "last_status": (
                self.estimator.evaluations[-1]["status"]
                if self.estimator.evaluations
                else None
            ),
            "exploration_enabled": self.exploration_rate > 0.0,
            "exploration_high_side_reachable": (
                self.exploration_high_side_reachable()
            ),
            "exploration_cooldown_remaining": self._cooldown_remaining,
            "exploration_consecutive_failures": self._exploration_failures,
            "exploration_samples": {
                "load": self.n_explore_load,
                "recompute": self.n_explore_recompute,
            },
            "policy_samples": {
                "load": self.n_policy_load,
                "recompute": self.n_policy_recompute,
            },
            "n_explore_skipped_budget": self.n_explore_skipped_budget,
            "n_explore_cooldown": self.n_explore_cooldown,
            "estimator": snapshot,
        }


def build_adaptive_policy(
    cfg: Any, *, max_model_len: int | None = None
) -> AdaptiveThresholdWindowPolicy | None:
    """Return None for static mode so the static policy stays in charge."""
    if cfg.mode != "adaptive_threshold_window":
        return None
    return AdaptiveThresholdWindowPolicy(cfg, max_model_len=max_model_len)


def decide_adaptive(
    policy: StaticThresholdWindowPolicy | None,
    *,
    request: Any,
    matched_tokens: int | None,
    local_hit_tokens: int,
    step_id: int,
) -> AdaptiveDecision | None:
    """Single decision entry point; ``None`` means "no adaptive decision"."""
    if not isinstance(policy, AdaptiveThresholdWindowPolicy):
        return None
    return policy.decide(
        request_id=request.request_id,
        matched_tokens=matched_tokens,
        local_hit_tokens=local_hit_tokens,
        num_preemptions=getattr(request, "num_preemptions", 0),
        skip_reading=bool(getattr(request, "skip_reading_external_kv", False)),
        step_id=step_id,
    )


def record_adaptive_decision(
    policy: StaticThresholdWindowPolicy | None,
    *,
    request: Any,
    decision: AdaptiveDecision,
    local_hit_tokens: int,
) -> None:
    """Record the executed path of a decision for later completion."""
    if not isinstance(policy, AdaptiveThresholdWindowPolicy):
        return
    policy.record_decision(
        request_id=request.request_id,
        decision=decision,
        local_hit_tokens=local_hit_tokens,
        arrival_time_s=request.arrival_time,
        num_preemptions=getattr(request, "num_preemptions", 0),
    )


def finalize_adaptive_decision(
    policy: StaticThresholdWindowPolicy | None,
    *,
    request: Any,
    num_external_tokens: int,
) -> bool:
    """Keep the pending observation only if it matches the executed path."""
    if not isinstance(policy, AdaptiveThresholdWindowPolicy):
        return False
    return policy.finalize_decision(
        request_id=request.request_id,
        final_external_tokens=num_external_tokens,
    )


def observe_adaptive_first_token(
    policy: StaticThresholdWindowPolicy | None,
    *,
    request: Any,
    num_new_tokens: int,
    observed_at_s: float,
) -> dict[str, Any] | None:
    """Complete the pending observation once the first token is sampled."""
    if (
        not isinstance(policy, AdaptiveThresholdWindowPolicy)
        or num_new_tokens <= 0
        or request.num_output_tokens != 0
    ):
        return None
    return policy.observe_first_token(
        request_id=request.request_id,
        observed_at_s=observed_at_s,
        num_preemptions=getattr(request, "num_preemptions", 0),
        has_failed_kv_load=getattr(request, "has_failed_kv_load", False),
    )


def fail_adaptive_observation(
    policy: StaticThresholdWindowPolicy | None,
    *,
    request_id: str,
    reason: str = "kv_load_failure",
) -> None:
    """Complete a pending observation as failed (drops it and feeds the breaker)."""
    if isinstance(policy, AdaptiveThresholdWindowPolicy):
        policy.fail_observation(request_id=request_id, reason=reason)


def discard_adaptive_observation(
    policy: StaticThresholdWindowPolicy | None, *, request_id: str
) -> None:
    if isinstance(policy, AdaptiveThresholdWindowPolicy):
        policy.discard_request(request_id)

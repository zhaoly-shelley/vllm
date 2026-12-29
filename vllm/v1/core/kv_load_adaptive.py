# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online tau2 adaptation layered on ``StaticThresholdWindowPolicy``.

The static policy answers load/recompute from the configured window. This
module adds passive observation collection and bounded tau2 adaptation; the
decision itself still comes from the static ``should_load`` implementation.
"""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.kv_load_estimator import KVLoadObservation, OnlineTauEstimator
from vllm.v1.core.kv_load_policy import StaticThresholdWindowPolicy

logger = init_logger(__name__)


class AdaptiveThresholdWindowPolicy(StaticThresholdWindowPolicy):
    """Reuse PR static should_load(); add bounded passive tau2 estimation."""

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
        # adaptive.max_tau2 is the user's chosen limit (not clipped/replaced).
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
            snapshot.get("covered_segments"),
            {
                arm: round(details["r2"], 4)
                for arm, details in snapshot.get("coefficients", {}).items()
            },
            event.get("tau2_candidate"),
            event.get("tau2_root"),
            snapshot.get("drop_reasons"),
        )

    def record_decision(
        self,
        *,
        request_id: str,
        matched_tokens: int | None,
        local_hit_tokens: int,
        should_load: bool,
        arrival_time_s: float,
        num_preemptions: int,
    ) -> None:
        """Record the raw external hit at decision time.

        The observation is provisional: ``finalize_decision`` keeps it only if
        the request really executes that path, so later hit corrections
        (replay, partial tail, aux cap) cannot be mistaken for policy samples.
        A newer decision for the same request replaces the pending one.
        """
        if matched_tokens is None or matched_tokens <= 0:
            return
        if num_preemptions:
            self.estimator.drop("preempted_before_decision")
            return
        if self.require_zero_local_hit and local_hit_tokens != 0:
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
            decision_h_tokens=matched_tokens,
            path="load" if should_load else "recompute",
            arrival_time_s=arrival_time_s,
            local_hit_tokens=local_hit_tokens,
        )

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
            return None
        ttft_ms = (observed_at_s - observation.arrival_time_s) * 1000.0
        event = self.estimator.add(
            observation.path, observation.decision_h_tokens, ttft_ms
        )
        self._sync_tau2(event)
        return event

    def finalize_decision(self, *, request_id: str, final_external_tokens: int) -> bool:
        """Keep or drop the pending observation once the executed path is known.

        Returns True when the observation still matches what will actually run.
        """
        observation = self._pending.get(request_id)
        if observation is None:
            return False
        if observation.path == "recompute":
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

    def discard_request(self, request_id: str) -> None:
        self._pending.pop(request_id, None)

    def describe(self) -> dict[str, Any]:
        return {
            "mode": "adaptive_threshold_window",
            "tau1": self.tau1,
            "tau2": self.tau2,
            "pending_observations": len(self._pending),
            "max_sample_gap": self.estimator.max_sample_gap,
            "last_status": (
                self.estimator.evaluations[-1]["status"]
                if self.estimator.evaluations
                else None
            ),
            "covered_segments": self.estimator.snapshot()["covered_segments"],
            "estimator": self.estimator.snapshot(),
        }


def build_adaptive_policy(
    cfg: Any, *, max_model_len: int | None = None
) -> AdaptiveThresholdWindowPolicy | None:
    """Return None for static mode so the static policy stays in charge."""
    if cfg.mode != "adaptive_threshold_window":
        return None
    return AdaptiveThresholdWindowPolicy(cfg, max_model_len=max_model_len)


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


def record_adaptive_decision(
    policy: StaticThresholdWindowPolicy | None,
    *,
    request: Any,
    matched_tokens: int | None,
    local_hit_tokens: int,
    should_load: bool,
) -> None:
    """No-op for static mode; the PR's existing scheduling branch is unchanged."""
    if not isinstance(policy, AdaptiveThresholdWindowPolicy):
        return
    if getattr(request, "skip_reading_external_kv", False):
        # Request-level hard constraint (e.g. SWA) wins; it is not a policy
        # recompute observation and must not train the estimator.
        return
    policy.record_decision(
        request_id=request.request_id,
        matched_tokens=matched_tokens,
        local_hit_tokens=local_hit_tokens,
        should_load=should_load,
        arrival_time_s=request.arrival_time,
        num_preemptions=request.num_preemptions,
    )


def observe_adaptive_first_token(
    policy: StaticThresholdWindowPolicy | None,
    *,
    request: Any,
    num_new_tokens: int,
    observed_at_s: float,
) -> dict[str, Any] | None:
    """Call before appending the first sampled token in update_from_output()."""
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


def discard_adaptive_observation(
    policy: StaticThresholdWindowPolicy | None, *, request_id: str
) -> None:
    if isinstance(policy, AdaptiveThresholdWindowPolicy):
        policy.discard_request(request_id)

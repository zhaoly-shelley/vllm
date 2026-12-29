# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive settings for KVLoadPolicyConfig.

``KVLoadPolicyConfig`` owns mode/tau1/tau2 and the static window. This module
adds the nested ``adaptive`` options plus their cross-field validation.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class KVAdaptivePolicyConfig(BaseModel):
    """Online tau2 adaptation settings; inactive unless adaptive mode is set.

    The policy observes its own decisions passively, and optionally executes
    the opposite arm for a small fraction of eligible requests so that both
    arms can be measured near the current threshold. Exploration changes the
    executed path of those requests, is bounded per scheduler step and by a
    recompute-token budget, and is paused after consecutive exploration
    failures. ``exploration_rate=0`` disables it entirely.
    """

    min_tau2: int | None = None
    max_tau2: int | None = None  # None -> model_config.max_model_len
    alignment_tokens: int = Field(default=1, ge=1)
    rls_forgetting_factor: float = Field(default=0.99, gt=0.0, le=1.0)
    hysteresis: float = Field(default=0.20, ge=0.0, lt=1.0)
    min_samples_per_arm: int = Field(default=30, ge=4)
    min_h_span: int = Field(default=512, ge=1)
    max_sample_gap: int | None = Field(default=None, ge=1)
    """Largest gap between adjacent H samples of one arm that still counts as
    continuous support. ``None`` uses ``min_h_span``. This is a sampling
    property, unrelated to block/chunk sizes or ``alignment_tokens``."""
    max_consecutive_failures: int = Field(default=8, ge=1)
    min_r2: float = Field(default=0.30, ge=0.0, le=1.0)
    eval_every: int = Field(default=50, ge=1)
    sample_history: int = Field(default=4096, ge=4)
    max_pending: int = Field(default=8192, ge=1)
    require_zero_local_hit: bool = True
    exploration_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    exploration_h_span: int = Field(default=4096, ge=1)
    exploration_max_per_step: int = Field(default=1, ge=1)
    exploration_max_recompute_tokens_per_step: int = Field(default=32768, ge=1)
    exploration_max_consecutive_failures: int = Field(default=3, ge=1)
    exploration_cooldown_decisions: int = Field(default=1000, ge=1)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_sampling(self) -> "KVAdaptivePolicyConfig":
        if self.sample_history < self.min_samples_per_arm:
            raise ValueError("sample_history must be >= min_samples_per_arm")
        return self


def validate_adaptive_window_config(cfg: Any) -> None:
    """Validate the adaptive block of an adaptive_threshold_window policy."""
    mode = cfg.mode
    adaptive = cfg.adaptive
    if mode == "static_threshold_window":
        if adaptive is not None:
            raise ValueError("adaptive settings require adaptive_threshold_window mode")
        return
    if mode != "adaptive_threshold_window":
        raise ValueError(f"unknown kv_load_policy mode: {mode}")
    if cfg.tau2 is None:
        raise ValueError("adaptive mode requires a finite static tau2")
    if adaptive is None:
        raise ValueError("adaptive mode requires an adaptive config object")
    align = adaptive.alignment_tokens
    if align < 1:
        raise ValueError("adaptive.alignment_tokens must be >= 1")
    min_tau2 = (
        adaptive.min_tau2
        if adaptive.min_tau2 is not None
        else cfg.tau1 + align
    )
    if min_tau2 < cfg.tau1 + align:
        raise ValueError("adaptive.min_tau2 must be >= tau1 + alignment_tokens")
    if adaptive.max_tau2 is not None and adaptive.max_tau2 < min_tau2:
        raise ValueError("adaptive.max_tau2 must be >= min_tau2")
    if adaptive.max_sample_gap is not None and adaptive.max_sample_gap < 1:
        raise ValueError("adaptive.max_sample_gap must be >= 1")
    max_tau2 = adaptive.max_tau2
    if max_tau2 is not None and not min_tau2 <= cfg.tau2 <= max_tau2:
        raise ValueError("adaptive mode requires min_tau2 <= tau2 <= max_tau2")

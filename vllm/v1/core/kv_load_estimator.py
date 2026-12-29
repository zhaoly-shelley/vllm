# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Passive two-arm RLS estimator for adaptive KV load/recompute windows.

PR #69843 owns static-window semantics and should_load(). This module contains
only the new v3/v3.1 estimation logic. Inputs are the incremental external-hit
length at the scheduler decision point and server-side TTFT in milliseconds.
Only tau2 is adapted; tau1 remains the static PR-configured value.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

Arm = Literal["load", "recompute"]

DEFAULT_LAMBDA = 0.99
DEFAULT_HYSTERESIS = 0.20
DEFAULT_MIN_SAMPLES = 30
DEFAULT_MIN_H_SPAN = 512
DEFAULT_MAX_FAILURES = 8
DEFAULT_MIN_R2 = 0.30
DEFAULT_EVAL_EVERY = 50
DEFAULT_EVALUATION_HISTORY = 128
EVAL_GRID_STEPS = 64
SCALE = 1000.0


def _design(h_tokens: float, deg: int) -> list[float]:
    k = h_tokens / SCALE
    return [1.0, k] if deg == 1 else [1.0, k, k * k]


class RLS:
    """Recursive least squares in k=H/1000, with exponential forgetting."""

    def __init__(self, deg: int, lam: float = DEFAULT_LAMBDA, alpha: float = 1e3):
        if not 0.0 < lam <= 1.0:
            raise ValueError("lam must be in (0, 1]")
        self.deg = deg
        self.lam = lam
        n = deg + 1
        self.p = [[alpha if i == j else 0.0 for j in range(n)] for i in range(n)]
        self.w = [0.0] * n
        self.n_weighted = 0.0
        self.n_total = 0
        self.sum_y = 0.0
        self.sum_y2 = 0.0
        self.sse = 0.0

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return math.fsum(x * y for x, y in zip(a, b))

    def update(self, h_tokens: float, y: float) -> None:
        x = _design(h_tokens, self.deg)
        px = [self._dot(row, x) for row in self.p]
        denom = self.lam + self._dot(x, px)
        if not math.isfinite(denom) or abs(denom) < 1e-12:
            raise ValueError("non-finite or singular RLS update")
        err = y - self._dot(x, self.w)
        n = len(self.w)
        for i in range(n):
            for j in range(n):
                self.p[i][j] = (
                    self.p[i][j] - px[i] * px[j] / denom
                ) / self.lam
        for i in range(n):
            self.w[i] += px[i] * err / denom
        self.n_weighted = self.lam * self.n_weighted + 1.0
        self.sum_y = self.lam * self.sum_y + y
        self.sum_y2 = self.lam * self.sum_y2 + y * y
        self.sse = self.lam * self.sse + err * err
        self.n_total += 1

    def predict(self, h_tokens: float) -> float:
        return self._dot(self.w, _design(h_tokens, self.deg))

    def coefficients(self) -> list[float]:
        if self.deg == 1:
            return [self.w[0], self.w[1] / SCALE]
        return [self.w[0], self.w[1] / SCALE, self.w[2] / (SCALE * SCALE)]

    def r2(self) -> float:
        """One-step-ahead weighted R²; exact-constant fits return 1."""
        if self.n_weighted < self.deg + 2:
            return 0.0
        ss_tot = self.sum_y2 - self.sum_y * self.sum_y / self.n_weighted
        if ss_tot <= 1e-12:
            return 1.0
        return max(0.0, 1.0 - self.sse / ss_tot)

    def slope_at(self, h_tokens: float) -> float:
        c = self.coefficients()
        if self.deg == 1:
            return c[1]
        return c[1] + 2.0 * c[2] * h_tokens


@dataclass(slots=True, frozen=True)
class KVLoadObservation:
    """State joining one scheduling decision to its first sampled token."""

    request_id: str
    decision_h_tokens: int
    path: Arm
    arrival_time_s: float
    local_hit_tokens: int
    default_path: Arm = "load"
    explored: bool = False


class OnlineTauEstimator:
    """Two-arm RLS with support, shape and quality gates.

    A single crossing is accepted only when delta=LOAD-RECOMPUTE changes from
    positive to negative. The opposite shape means recompute-all above the root
    and cannot be represented by a finite dual-threshold window with tau1 fixed.
    """

    def __init__(
        self,
        static_tau1: int,
        static_tau2: int,
        *,
        min_tau2: int | None = None,
        max_tau2: int | None = None,
        lam: float = DEFAULT_LAMBDA,
        hysteresis: float = DEFAULT_HYSTERESIS,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        min_h_span: int = DEFAULT_MIN_H_SPAN,
        max_sample_gap: int | None = None,
        max_failures: int = DEFAULT_MAX_FAILURES,
        min_r2: float = DEFAULT_MIN_R2,
        eval_every: int = DEFAULT_EVAL_EVERY,
        alignment_tokens: int = 1,
        sample_history: int = 4096,
        evaluation_history: int = DEFAULT_EVALUATION_HISTORY,
    ) -> None:
        if static_tau1 < 0 or static_tau2 <= static_tau1:
            raise ValueError("require 0 <= tau1 < tau2")
        if alignment_tokens < 1:
            raise ValueError("alignment_tokens must be >= 1")
        if min_tau2 is None:
            min_tau2 = static_tau1 + alignment_tokens
        if min_tau2 < static_tau1 + alignment_tokens:
            raise ValueError("min_tau2 must be >= tau1 + alignment_tokens")
        if max_tau2 is None:
            raise ValueError("max_tau2 must be finite for online adaptation")
        if max_tau2 < min_tau2:
            raise ValueError("max_tau2 must be >= min_tau2")
        if min_samples < 4 or min_h_span < 1 or eval_every < 1:
            raise ValueError("invalid sampling/evaluation configuration")
        if max_failures < 1 or sample_history < min_samples:
            raise ValueError("invalid failure/sample-history configuration")
        if evaluation_history < 1:
            raise ValueError("invalid history configuration")
        if not 0.0 <= hysteresis < 1.0 or not 0.0 <= min_r2 <= 1.0:
            raise ValueError("invalid hysteresis/min_r2 configuration")

        self.static_tau1 = static_tau1
        self.static_tau2 = static_tau2
        self.tau1_eff = static_tau1  # Deliberately immutable online.
        self.tau2_eff = static_tau2
        self.min_tau2 = min_tau2
        self.max_tau2 = max_tau2
        self.alignment_tokens = alignment_tokens
        self.load = RLS(1, lam)
        self.rec = RLS(2, lam)
        self.hysteresis = hysteresis
        self.min_samples = min_samples
        self.min_h_span = min_h_span
        if max_sample_gap is None:
            max_sample_gap = min_h_span
        if max_sample_gap < 1:
            raise ValueError("max_sample_gap must be >= 1")
        self.max_sample_gap = max_sample_gap
        self.max_failures = max_failures
        self.min_r2 = min_r2
        self.eval_every = eval_every
        self.samples: dict[Arm, deque[float]] = {
            "load": deque(maxlen=sample_history),
            "recompute": deque(maxlen=sample_history),
        }
        self.evaluations: deque[dict[str, Any]] = deque(maxlen=evaluation_history)
        self.n_load = 0
        self.n_rec = 0
        self.n_dropped = 0
        self.drop_reasons: dict[str, int] = {}
        self.same_side_count = 0
        self.last_side = 0
        self.consecutive_failures = 0
        self.current_candidate: float | None = None
        self.tau1_candidate: float | None = None
        self.best_eff: int | None = None
        self.best_regret = float("inf")

    def drop(self, reason: str) -> None:
        self.n_dropped += 1
        self.drop_reasons[reason] = self.drop_reasons.get(reason, 0) + 1

    def add(self, arm: Arm, h_tokens: int, ttft_ms: float) -> dict[str, Any] | None:
        if arm not in ("load", "recompute"):
            self.drop("unknown_arm")
            return None
        if h_tokens <= 0 or not math.isfinite(ttft_ms) or ttft_ms <= 0.0:
            self.drop("invalid_observation")
            return None
        try:
            getattr(self, "load" if arm == "load" else "rec").update(
                float(h_tokens), float(ttft_ms)
            )
        except ValueError:
            self.drop("numerical_error")
            return None
        self.samples[arm].append(float(h_tokens))
        if arm == "load":
            self.n_load += 1
        else:
            self.n_rec += 1
        if (self.n_load + self.n_rec) % self.eval_every == 0:
            return self.evaluate()
        return None

    @staticmethod
    def _domain(samples: deque[float]) -> tuple[float, float] | None:
        if not samples:
            return None
        return min(samples), max(samples)

    def _support_segments(self, arm: Arm) -> list[tuple[float, float, int]]:
        """Continuous support intervals of one arm, split at sample holes."""
        ordered = sorted(self.samples[arm])
        if not ordered:
            return []
        segments: list[tuple[float, float, int]] = []
        lo = prev = ordered[0]
        count = 1
        for h in ordered[1:]:
            if h - prev > self.max_sample_gap:
                segments.append((lo, prev, count))
                lo, count = h, 0
            prev = h
            count += 1
        segments.append((lo, prev, count))
        return segments

    def _segment_samples(self, arm: Arm, lo: float, hi: float) -> list[float]:
        return [h for h in self.samples[arm] if lo <= h <= hi]

    def covered_segments(self) -> list[dict[str, float]]:
        """Segments where both arms have real, dense-enough samples.

        A segment is usable only when it is wide enough, holds at least
        ``min_samples`` samples of *each* arm, and both arms actually span it.
        Samples outside such a segment are never used for roots or regret.
        """
        load_segments = self._support_segments("load")
        rec_segments = self._support_segments("recompute")
        covered: list[dict[str, float]] = []
        for lo_a, hi_a, _ in load_segments:
            for lo_b, hi_b, _ in rec_segments:
                lo, hi = max(lo_a, lo_b), min(hi_a, hi_b)
                if hi - lo < self.min_h_span:
                    continue
                n_load = len(self._segment_samples("load", lo, hi))
                n_rec = len(self._segment_samples("recompute", lo, hi))
                if n_load < self.min_samples or n_rec < self.min_samples:
                    continue
                covered.append(
                    {"lo": lo, "hi": hi, "n_load": n_load, "n_recompute": n_rec}
                )
        covered.sort(key=lambda seg: (seg["hi"] - seg["lo"]), reverse=True)
        return covered

    def _covered(self) -> tuple[float, float] | None:
        """Widest usable segment (kept for callers that need one interval)."""
        segments = self.covered_segments()
        if not segments:
            return None
        return segments[0]["lo"], segments[0]["hi"]

    def _both_sides_measured(
        self, root: float, lo: float, hi: float
    ) -> bool:
        """Both arms have measured samples strictly on each side of ``root``,
        within the same covered segment."""
        return all(
            any(lo <= h < root for h in self.samples[arm])
            and any(root < h <= hi for h in self.samples[arm])
            for arm in ("load", "recompute")
        )

    def _roots(
        self, lo: float, hi: float
    ) -> list[tuple[float, str]] | None:
        step = (hi - lo) / EVAL_GRID_STEPS
        # One extra sample outside each end lets a root that sits exactly on
        # lo or hi still get a direction from a neighbouring sign.
        xs = [lo - step + step * i for i in range(EVAL_GRID_STEPS + 3)]
        vals = [self.load.predict(x) - self.rec.predict(x) for x in xs]

        # Sign of each sample, treating exact zeros as "no sign" so that a root
        # sitting on a grid point is detected once, from the surrounding signs.
        signs: list[int] = []
        for value in vals:
            if value > 0.0:
                signs.append(1)
            elif value < 0.0:
                signs.append(-1)
            else:
                signs.append(0)
        if all(sign == 0 for sign in signs):
            # delta is identically zero: there is no usable crossing.
            return None

        changes: list[tuple[float, str]] = []
        last_root: float | None = None

        def _push(root: float, kind: str) -> None:
            nonlocal last_root
            if root < lo - 1e-9 or root > hi + 1e-9:
                # The extra samples outside the segment only supply direction.
                return
            if last_root is not None and abs(root - last_root) <= 1e-9 * max(
                1.0, abs(root)
            ):
                return
            changes.append((root, kind))
            last_root = root

        for i in range(len(xs) - 1):
            left, right = signs[i], signs[i + 1]
            if left == 0 and right == 0:
                continue
            if left == 0:
                prev = next(
                    (signs[j] for j in range(i - 1, -1, -1) if signs[j] != 0), 0
                )
                if prev and right and prev != right:
                    _push(xs[i], "low_to_high" if prev < 0 < right else "high_to_low")
                continue
            if right == 0:
                nxt = next(
                    (signs[j] for j in range(i + 2, len(signs)) if signs[j] != 0), 0
                )
                if left and nxt and left != nxt:
                    _push(
                        xs[i + 1],
                        "low_to_high" if left < 0 < nxt else "high_to_low",
                    )
                continue
            if left * right < 0.0:
                t = vals[i] / (vals[i] - vals[i + 1])
                root = xs[i] + t * (xs[i + 1] - xs[i])
                _push(root, "low_to_high" if right > 0 else "high_to_low")

        if len(changes) == 1:
            root, kind = changes[0]
            # A low-to-high single crossing would need tau1 adaptation; only a
            # single high-to-low crossing is representable with tau1 fixed.
            if kind != "high_to_low" or not self._both_sides_measured(root, lo, hi):
                return None
            return changes
        if len(changes) != 2:
            return None
        (r1, k1), (r2, k2) = changes
        if k1 != "low_to_high" or k2 != "high_to_low" or r1 >= r2:
            return None
        if not self._both_sides_measured(r1, lo, hi) or not self._both_sides_measured(
            r2, lo, hi
        ):
            return None
        return changes

    def _quality_and_monotonicity(self, lo: float, hi: float) -> tuple[bool, bool]:
        quality = self.load.r2() >= self.min_r2 and self.rec.r2() >= self.min_r2
        monotone = self.rec.slope_at(lo) > 0.0 and self.rec.slope_at(hi) > 0.0
        return quality, monotone

    def _align_tau2(self, candidate: float) -> int:
        """Align a candidate to the threshold grid without clamping it."""
        return int(round(candidate / self.alignment_tokens)) * self.alignment_tokens

    def _tau2_in_bounds(self, tau2: int) -> bool:
        return tau2 >= self.min_tau2 and tau2 <= self.max_tau2

    def _predicted_regret(
        self, tau2: float, segments: list[dict[str, float]] | None = None
    ) -> float | None:
        if segments is None:
            segments = self.covered_segments()
        if not segments:
            return None
        total = 0.0
        weight = 0.0
        for seg in segments:
            lo, hi = seg["lo"], seg["hi"]
            width = hi - lo
            if width <= 0:
                continue
            seg_total = 0.0
            for i in range(EVAL_GRID_STEPS + 1):
                h = lo + width * i / EVAL_GRID_STEPS
                lp, rp = self.load.predict(h), self.rec.predict(h)
                selected = rp if self.static_tau1 < h < tau2 else lp
                seg_total += selected - min(lp, rp)
            total += width * (seg_total / (EVAL_GRID_STEPS + 1))
            weight += width
        if weight <= 0.0:
            return None
        return total / weight

    def evaluate(self) -> dict[str, Any]:
        gates: dict[str, Any] = {"mode": "adaptive_threshold_window"}
        status = "keep"
        updated = False
        valid_fit = False
        raw_tau2_root: float | None = None
        aligned_tau2: int | None = None
        # Candidates describe this evaluation only; never carry a stale one.
        self.current_candidate = None
        self.tau1_candidate = None
        segments = self.covered_segments()
        if not segments:
            gates.update(
                sufficient_domain=False,
                reason="no covered segment with dense samples of both arms",
                segments=[],
                max_sample_gap=self.max_sample_gap,
            )
            status = "keep:insufficient"
        else:
            chosen: dict[str, float] | None = None
            roots: list[tuple[float, str]] | None = None
            for seg in segments:
                seg_roots = self._roots(seg["lo"], seg["hi"])
                if seg_roots is not None:
                    chosen, roots = seg, seg_roots
                    break
            if chosen is None:
                chosen = segments[0]
            lo, hi = chosen["lo"], chosen["hi"]
            quality, monotone = self._quality_and_monotonicity(lo, hi)
            self.tau1_candidate = roots[0][0] if roots and len(roots) == 2 else None
            gates.update(
                sufficient_domain=True,
                domain=[round(lo, 1), round(hi, 1)],
                segments=[
                    {
                        "lo": round(seg["lo"], 1),
                        "hi": round(seg["hi"], 1),
                        "n_load": seg["n_load"],
                        "n_recompute": seg["n_recompute"],
                    }
                    for seg in segments
                ],
                max_sample_gap=self.max_sample_gap,
                window_shape=roots is not None,
                shape=(
                    "window"
                    if roots and len(roots) == 2
                    else ("single_high_to_low" if roots else None)
                ),
                tau1_candidate=(
                    round(self.tau1_candidate, 1)
                    if self.tau1_candidate is not None
                    else None
                ),
                recompute_monotone=monotone,
                fit_quality=quality,
                n_load_window=chosen["n_load"],
                n_recompute_window=chosen["n_recompute"],
                tau2_min=self.min_tau2,
                tau2_max=self.max_tau2,
            )
            if roots is None or not monotone or not quality:
                status = "keep:gates"
            else:
                raw_tau2_root = float(roots[-1][0])
                aligned_tau2 = self._align_tau2(raw_tau2_root)
                in_bounds = self._tau2_in_bounds(aligned_tau2)
                gates.update(
                    tau2_root=raw_tau2_root,
                    tau2_candidate_aligned=aligned_tau2,
                    tau2_out_of_bounds=not in_bounds,
                )
                if not in_bounds:
                    # Reject out-of-range candidates instead of silently
                    # clamping them into a threshold that was never observed.
                    self.current_candidate = None
                    status = "keep:tau2_out_of_bounds"
                else:
                    valid_fit = True
                    candidate = aligned_tau2
                    self.current_candidate = float(candidate)
                    gates.update(tau2_candidate=candidate)
                    deviation = abs(candidate - self.tau2_eff) / max(self.tau2_eff, 1)
                    if deviation >= self.hysteresis:
                        if candidate != self.tau2_eff:
                            self.tau2_eff = candidate
                            updated = True
                            status = "update"
                        self.same_side_count = 0
                        self.last_side = 0
                    else:
                        side = 1 if candidate > self.tau2_eff else -1
                        if side == self.last_side:
                            self.same_side_count += 1
                        else:
                            self.last_side = side
                            self.same_side_count = 1
                        if self.same_side_count >= 3:
                            new_value = self._align_tau2(
                                self.tau2_eff + 0.5 * (candidate - self.tau2_eff)
                            )
                            if (
                                self._tau2_in_bounds(new_value)
                                and new_value != self.tau2_eff
                            ):
                                self.tau2_eff = new_value
                                updated = True
                                status = "update:small_step"
                            else:
                                status = "keep:hysteresis"
                        else:
                            status = "keep:hysteresis"

        if valid_fit:
            # Re-score both choices under the current fit. Comparing a new
            # regret with a historical value from different RLS weights would
            # make best_eff stale and non-comparable.
            choices = {self.tau2_eff}
            if self.best_eff is not None:
                choices.add(self.best_eff)
            scored = [
                (regret, candidate)
                for candidate in choices
                if (regret := self._predicted_regret(candidate, segments)) is not None
            ]
            if scored:
                self.best_regret, self.best_eff = min(scored)
            self.consecutive_failures = 0
        else:
            # Hysteresis is normal operation, not a failed fit.
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.max_failures:
                fallback = self.best_eff
                fallback_status = "fallback_to_best"
                if fallback is None:
                    fallback = self.static_tau2
                    fallback_status = "fallback_to_static"
                if fallback != self.tau2_eff:
                    self.tau2_eff = fallback
                    updated = True
                status += f":{fallback_status}"
                self.consecutive_failures = 0
                self.same_side_count = 0
                self.last_side = 0

        event = {
            "n": self.n_load + self.n_rec,
            "n_load": self.n_load,
            "n_recompute": self.n_rec,
            "tau2_candidate": self.current_candidate,
            "tau2_root": raw_tau2_root,
            "tau2_candidate_aligned": aligned_tau2,
            "tau2_min": self.min_tau2,
            "tau2_max": self.max_tau2,
            "tau1_candidate": self.tau1_candidate,
            "tau2_effective": self.tau2_eff,
            "tau1_effective": self.static_tau1,
            "best_eff": self.best_eff,
            "best_regret": (
                round(self.best_regret, 6)
                if math.isfinite(self.best_regret)
                else None
            ),
            "updated": updated,
            "status": status,
            "gates": gates,
        }
        self.evaluations.append(event)
        return event

    def coefficients(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, model in (("load", self.load), ("recompute", self.rec)):
            domain = self._domain(self.samples[name])  # type: ignore[index]
            result[name] = {
                "deg": model.deg,
                "coefficients": model.coefficients(),
                "r2": model.r2(),
                "domain": list(domain) if domain is not None else None,
                "n_total": model.n_total,
            }
        return result

    def snapshot(
        self, segments: list[dict[str, float]] | None = None
    ) -> dict[str, Any]:
        if segments is None:
            segments = self.covered_segments()
        return {
            "static_tau1": self.static_tau1,
            "static_tau2": self.static_tau2,
            "tau1_effective": self.static_tau1,
            "tau2_effective": self.tau2_eff,
            "tau2_min": self.min_tau2,
            "tau2_max": self.max_tau2,
            "min_h_span": self.min_h_span,
            "max_sample_gap": self.max_sample_gap,
            "covered_segments": [
                {
                    "lo": round(seg["lo"], 1),
                    "hi": round(seg["hi"], 1),
                    "n_load": seg["n_load"],
                    "n_recompute": seg["n_recompute"],
                }
                for seg in segments
            ],
            "tau1_candidate_last": self.tau1_candidate,
            "best_eff": self.best_eff,
            "n_load": self.n_load,
            "n_recompute": self.n_rec,
            "n_dropped": self.n_dropped,
            "drop_reasons": dict(self.drop_reasons),
            "coefficients": self.coefficients(),
            "n_evaluations": len(self.evaluations),
            "last_status": self.evaluations[-1]["status"] if self.evaluations else None,
        }

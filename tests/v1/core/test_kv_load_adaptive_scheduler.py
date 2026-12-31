# SPDX-License-Identifier: Apache-2.0
"""Scheduler hook integration tests for the adaptive KV-load policy.

Uses the real Scheduler plus the existing MockKVConnector test helper: no model
execution and no GPU.
"""

from __future__ import annotations

import os

import pytest

from tests.v1.core.utils import create_requests, create_scheduler, mock_kv
from vllm.config.kv_load_adaptive import KVAdaptivePolicyConfig
from vllm.config.kv_transfer import KVLoadPolicyConfig
from vllm.v1.core.kv_load_adaptive import AdaptiveThresholdWindowPolicy
from vllm.v1.core.kv_load_policy import StaticThresholdWindowPolicy
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

# The scheduler only needs a model config, not weights. Point this at a local
# config when the test host has no HF cache.
MODEL = os.environ.get("VLLM_ADAPTIVE_TEST_MODEL", "facebook/opt-125m")


def adaptive_policy(**overrides):
    values = dict(
        min_tau2=256,
        max_tau2=None,
        # Scheduler-level tests assert the default window path; exploration is
        # covered separately by the policy tests.
        exploration_rate=0.0,
        alignment_tokens=1,
        min_samples_per_arm=5,
        max_consecutive_failures=100,
        min_r2=0.1,
        hysteresis=0.0,
        eval_every=1,
        sample_history=64,
        rls_forgetting_factor=1.0,
    )
    values.update(overrides)
    return KVLoadPolicyConfig(
        mode="adaptive_threshold_window",
        tau1=128,
        tau2=20000,
        adaptive=KVAdaptivePolicyConfig(**values),
    )


def make_scheduler(
    policy,
    *,
    matched_tokens=2048,
    max_model_len=65536,
    is_async=False,
    kv_load_failure_policy="fail",
):
    return create_scheduler(
        model=MODEL,
        max_model_len=max_model_len,
        max_num_batched_tokens=4096,
        num_blocks=10000,
        block_size=16,
        enable_prefix_caching=False,
        use_kv_connector=mock_kv(matched_tokens, is_async),
        kv_load_policy=policy,
        kv_load_failure_policy=kv_load_failure_policy,
        skip_tokenizer_init=True,
    )


def make_scheduler_without_connector(*, max_model_len=8192):
    return create_scheduler(
        model=MODEL,
        max_model_len=max_model_len,
        max_num_batched_tokens=4096,
        num_blocks=10000,
        block_size=16,
        enable_prefix_caching=False,
        use_kv_connector=None,
        skip_tokenizer_init=True,
    )


def make_request(request_id="req", num_tokens=4096):
    [request] = create_requests(
        num_requests=1,
        num_tokens=num_tokens,
        max_tokens=4,
        req_ids=[request_id],
    )
    return request


def update_first_token(scheduler, scheduler_output, request):
    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def record_external_allocs(scheduler):
    calls = []
    original = scheduler.connector.update_state_after_alloc

    def wrapper(request, blocks, num_external_tokens):
        calls.append(num_external_tokens)
        return original(request, blocks, num_external_tokens)

    scheduler.connector.update_state_after_alloc = wrapper
    return calls


def test_adaptive_init_observer_is_the_policy():
    scheduler = make_scheduler(adaptive_policy())
    assert scheduler.kv_load_observer is scheduler.kv_load_policy
    assert isinstance(scheduler.kv_load_policy, AdaptiveThresholdWindowPolicy)


def test_plain_scheduler_without_connector_runs_full_request_lifecycle():
    """No KV connector: the observation hooks must be inert, not AttributeError."""
    scheduler = make_scheduler_without_connector()
    assert scheduler.connector is None
    assert scheduler.kv_load_policy is None
    assert scheduler.kv_load_observer is None

    request = make_request(num_tokens=256)
    scheduler.add_request(request)
    output = scheduler.schedule()
    update_first_token(scheduler, output, request)
    assert request.num_output_tokens == 1
    # Freeing the request hits _free_request(), the second hook that used to
    # dereference the missing observer.
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.requests.get(request.request_id) is None


def test_static_init_keeps_observer_none_and_zeroes_recompute_hit():
    scheduler = make_scheduler(KVLoadPolicyConfig(tau1=128, tau2=20000))
    assert scheduler.kv_load_observer is None
    assert isinstance(scheduler.kv_load_policy, StaticThresholdWindowPolicy)
    calls = record_external_allocs(scheduler)
    request = make_request()
    scheduler.add_request(request)
    scheduler.schedule()
    assert calls and calls[0] == 0
    assert request.num_computed_tokens > 0


def test_skip_request_creates_no_observation_or_rec_sample():
    scheduler = make_scheduler(adaptive_policy())
    request = make_request()
    # non-None prefix_cache_hit_limit makes skip_reading_external_kv True.
    request.prefix_cache_hit_limit = 4096
    scheduler.add_request(request)
    output = scheduler.schedule()
    policy = scheduler.kv_load_policy
    assert len(policy._pending) == 0
    assert policy.estimator.n_rec == 0
    update_first_token(scheduler, output, request)
    assert policy.estimator.n_rec == 0


def test_recompute_records_raw_external_h_before_zeroing():
    scheduler = make_scheduler(adaptive_policy())
    calls = record_external_allocs(scheduler)
    request = make_request()
    scheduler.add_request(request)
    scheduler.schedule()
    policy = scheduler.kv_load_policy
    assert calls and calls[0] == 0
    observation = policy._pending[request.request_id]
    assert observation.decision_h_tokens == 2048
    assert observation.path == "recompute"


def test_first_token_creates_one_sample_then_decode_is_ignored():
    scheduler = make_scheduler(adaptive_policy())
    request = make_request()
    scheduler.add_request(request)
    output = scheduler.schedule()
    policy = scheduler.kv_load_policy
    update_first_token(scheduler, output, request)
    assert policy.estimator.n_rec == 1
    assert not policy._pending
    # A later decode step must not produce another observation.
    decode_output = scheduler.schedule()
    update_first_token(scheduler, decode_output, request)
    assert policy.estimator.n_rec == 1


def test_abort_discards_pending_observation():
    scheduler = make_scheduler(adaptive_policy())
    request = make_request()
    scheduler.add_request(request)
    scheduler.schedule()
    policy = scheduler.kv_load_policy
    assert request.request_id in policy._pending
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in policy._pending
    # A plain abort is not a KV load failure: no drop, no breaker.
    assert policy.estimator.drop_reasons.get("kv_load_failure", 0) == 0
    assert policy.describe()["exploration_cooldown_remaining"] == 0


def test_tau2_update_is_visible_to_next_should_load():
    scheduler = make_scheduler(adaptive_policy(max_tau2=262144))
    policy = scheduler.kv_load_policy
    estimator = policy.estimator
    request = make_request()
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert policy.tau2 == 20000
    # Deterministic root so this integration test does not depend on fitting
    # enough real samples; the scheduler still drives observe/evaluate/sync.
    estimator.covered_segments = lambda: [
        {
            "lo": 1000.0,
            "hi": 300000.0,
            "n_load": 64,
            "n_recompute": 64,
        }
    ]
    estimator._quality_and_monotonicity = lambda lo, hi: (True, True)
    estimator._predicted_regret = lambda tau2, segments=None: 0.0
    estimator._roots = lambda lo, hi: [
        (1000.0, "low_to_high"),
        (80000.0, "high_to_low"),
    ]
    update_first_token(scheduler, output, request)
    assert policy.tau2 == 80000
    assert policy.should_load(matched_tokens=70000) is False
    assert policy.should_load(matched_tokens=80000) is True


def test_explored_recompute_zeroes_external_tokens():
    """An explored recompute must reach the connector as 0 external tokens."""
    scheduler = make_scheduler(
        adaptive_policy(exploration_rate=1.0),
        matched_tokens=20000,
    )
    calls = record_external_allocs(scheduler)
    request = make_request()
    scheduler.add_request(request)
    scheduler.schedule()

    policy = scheduler.kv_load_policy
    observation = policy._pending[request.request_id]
    assert observation.explored is True
    assert observation.path == "recompute"
    assert calls and calls[0] == 0


def test_kv_load_failure_completes_observation_and_feeds_breaker():
    """A failed KV load must fail the observation, not just drop it."""
    scheduler = make_scheduler(
        adaptive_policy(
            exploration_rate=1.0,
            exploration_h_span=30000,
            exploration_max_consecutive_failures=1,
        )
    )
    policy = scheduler.kv_load_policy
    request = make_request()
    scheduler.add_request(request)

    scheduler_output = scheduler.schedule()
    observation = policy._pending[request.request_id]
    assert observation.explored is True
    assert observation.path == "load"

    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            kv_connector_output=KVConnectorOutput(
                failed_sync_recving={request.request_id}
            ),
        ),
    )
    assert request.request_id not in policy._pending
    assert policy.describe()["exploration_cooldown_remaining"] > 0


def test_per_step_budget_resets_without_deferred_frees():
    """The per-step budget must not depend on the deferred-free step fence.

    ``sched_step_seq`` only advances when block frees are deferred (async
    scheduling or pipeline parallelism). With synchronous scheduling the policy
    must still see a new step, otherwise exploration stops after the first
    request for the whole lifetime of the engine.
    """
    scheduler = make_scheduler(
        adaptive_policy(
            exploration_rate=1.0,
            exploration_h_span=30000,
            exploration_max_per_step=1,
        ),
        matched_tokens=2048,
    )
    policy = scheduler.kv_load_policy
    first = make_request("r0")
    scheduler.add_request(first)
    output = scheduler.schedule()
    # Synchronous scheduling: the deferred-free fence never moves here.
    assert scheduler.sched_step_seq == 0
    assert policy._pending[first.request_id].explored is True

    update_first_token(scheduler, output, first)
    assert policy.n_explore_skipped_budget == 0

    second = make_request("r1")
    scheduler.add_request(second)
    scheduler.schedule()
    assert policy._pending[second.request_id].explored is True
    assert policy.n_explore_skipped_budget == 0


def test_second_sampled_request_in_same_step_is_denied_then_next_step_recovers():
    """``exploration_max_per_step`` caps one step; it never means two per step.

    Two sampled requests decided inside the *same* scheduling step may not both
    explore: the first consumes the step's budget and the second is recorded as
    a budget skip. The budget is restored only when the next scheduling step
    starts.
    """
    scheduler = make_scheduler(
        adaptive_policy(
            exploration_rate=1.0,
            exploration_h_span=30000,
            exploration_max_per_step=1,
        ),
        matched_tokens=2048,
    )
    policy = scheduler.kv_load_policy
    calls = record_external_allocs(scheduler)

    first = make_request("r0")
    second = make_request("r1")
    scheduler.add_request(first)
    scheduler.add_request(second)
    output = scheduler.schedule()

    # Both requests are decided inside this single scheduling step.
    assert sorted(output.num_scheduled_tokens) == ["r0", "r1"]
    step_after_first = scheduler.kv_load_step_seq
    assert sorted(obs.explored for obs in policy._pending.values()) == [False, True]
    assert policy.n_explore_skipped_budget == 1
    # Only the explored request received external KV; the denied one recomputed.
    assert sorted(calls) == [0, 2048]

    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=["r0", "r1"],
            sampled_token_ids=[[0], [0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    third = make_request("r2")
    scheduler.add_request(third)
    scheduler.schedule()
    # A new step means a fresh budget, so this request may explore again.
    assert scheduler.kv_load_step_seq == step_after_first + 1
    assert policy._pending["r2"].explored is True
    assert policy.n_explore_skipped_budget == 1


def _async_failed_recving_output(request_id):
    return ModelRunnerOutput(
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=KVConnectorOutput(failed_recving={request_id}),
    )


def _async_explored_load_failure(failure_policy):
    """Schedule an explored LOAD that is parked on an async KV load, then fail it."""
    scheduler = make_scheduler(
        adaptive_policy(
            exploration_rate=1.0,
            exploration_h_span=30000,
            exploration_max_consecutive_failures=1,
        ),
        is_async=True,
        kv_load_failure_policy=failure_policy,
    )
    policy = scheduler.kv_load_policy
    request = make_request()
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()

    # The explored LOAD parked the request instead of running it, so the
    # num_scheduled_tokens loop in update_from_output never sees this id.
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.request_id not in scheduler_output.num_scheduled_tokens
    observation = policy._pending[request.request_id]
    assert observation.explored is True
    assert observation.path == "load"
    scheduler.update_from_output(
        scheduler_output, _async_failed_recving_output(request.request_id)
    )
    return scheduler, policy, request


def test_async_explored_load_failure_completes_observation_fail_policy():
    """failure_policy=fail frees the request; the observation must already be
    failed, otherwise the free path silently discards it."""
    scheduler, policy, request = _async_explored_load_failure("fail")
    assert request.request_id not in policy._pending
    assert policy.estimator.drop_reasons["kv_load_failure"] == 1
    assert policy.describe()["exploration_cooldown_remaining"] > 0
    assert request.is_finished()


def test_async_explored_load_failure_completes_observation_recompute_policy():
    """failure_policy=recompute reschedules the request; the observation must
    still be failed, not carried over into the recompute attempt."""
    scheduler, policy, request = _async_explored_load_failure("recompute")
    assert request.request_id not in policy._pending
    assert policy.estimator.drop_reasons["kv_load_failure"] == 1
    assert policy.describe()["exploration_cooldown_remaining"] > 0
    assert not request.is_finished()
    assert request.has_failed_kv_load
    assert request.num_computed_tokens == 0


def test_async_policy_load_failure_does_not_trip_breaker():
    """A policy-path (non-explored) async load failure completes the
    observation but does not feed the exploration circuit breaker."""
    scheduler = make_scheduler(
        adaptive_policy(),
        matched_tokens=64,
        is_async=True,
    )
    policy = scheduler.kv_load_policy
    request = make_request()
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()

    # 64 <= tau1: the policy path itself is LOAD, with no exploration.
    observation = policy._pending[request.request_id]
    assert observation.explored is False
    assert observation.path == "load"
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    scheduler.update_from_output(
        scheduler_output, _async_failed_recving_output(request.request_id)
    )
    assert request.request_id not in policy._pending
    assert policy.estimator.drop_reasons["kv_load_failure"] == 1
    assert policy.describe()["exploration_cooldown_remaining"] == 0
    assert request.is_finished()


def test_async_invalid_block_failure_completes_observation():
    """Async requests resolved inside _handle_invalid_blocks are not returned
    to the caller; their observations must complete there as well."""
    scheduler = make_scheduler(
        adaptive_policy(
            exploration_rate=1.0,
            exploration_h_span=30000,
            exploration_max_consecutive_failures=1,
        ),
        is_async=True,
        kv_load_failure_policy="fail",
    )
    policy = scheduler.kv_load_policy
    request = make_request()
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert policy._pending[request.request_id].explored is True

    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[],
            sampled_token_ids=[],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            kv_connector_output=KVConnectorOutput(invalid_block_ids={block_ids[0]}),
        ),
    )
    assert request.request_id not in policy._pending
    assert policy.estimator.drop_reasons["kv_load_failure"] == 1
    assert policy.describe()["exploration_cooldown_remaining"] > 0
    assert request.is_finished()


pytestmark = pytest.mark.cpu_test

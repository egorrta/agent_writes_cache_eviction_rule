"""Small traces that make the eviction decision and FIFO service times observable."""

import numpy as np
import pytest

from replay import POLICIES, replay


def run(stream, *, policy="lru", budget=128, arrival=None, kv=None, cacheable=None, cold=None, decode=None):
    n = len(stream)
    return replay(
        stream=list(stream),
        arrival_s=[0] * n if arrival is None else arrival,
        kv_tokens=[64] * n if kv is None else kv,
        cacheable=[0] * n if cacheable is None else cacheable,
        warm_s=[1] * n,
        cold_s=[5] * n if cold is None else cold,
        decode_s=[0] * n if decode is None else decode,
        budget_tokens=budget,
        policy=policy,
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_no_pressure_service_times_and_idle_interval(policy):
    r = run("ABAA", policy=policy, arrival=[0, 1, 2, 20], cacheable=[0, 0, 64, 64], decode=[1] * 4)
    assert r["start_s"].tolist() == [0, 6, 12, 20]
    assert r["finish_s"].tolist() == [6, 12, 14, 22]
    assert r["hit_tokens"].tolist() == [0, 0, 64, 64]
    assert (r["finish_s"] - r["start_s"]).sum() == 16
    assert r["evictions"].sum() == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_growing_active_stream_replaces_previous_footprint_and_remains_pinned(policy):
    r = run("ABAAB", policy=policy, budget=192, kv=[64, 64, 192, 192, 64], cacheable=[0, 0, 64, 192, 64])
    assert r["resident_tokens"].tolist() == [64, 128, 192, 192, 64]
    assert r["hit_tokens"].tolist() == [0, 0, 64, 192, 0]
    assert r["evictions"].tolist() == [0, 0, 1, 0, 1]


def test_largest_and_lru_choose_different_contexts():
    # A is the largest context and has just been used when C arrives.
    trace = dict(budget=256, kv=[192, 64, 192, 64, 192], cacheable=[0, 0, 128, 0, 128])
    assert run("ABACA", policy="lru", **trace)["hit_tokens"][-1] == 128
    assert run("ABACA", policy="largest", **trace)["hit_tokens"][-1] == 0


def test_greedydual_updates_inflation():
    # B then C are discarded. D enters with priority 128 and ties the older A.
    # When B returns the tie evicts A. Using size alone would keep A here.
    r = run("ABCDBA", policy="gds", budget=192, kv=[128, 64, 64, 64, 64, 128], cacheable=[0, 0, 0, 0, 64, 128])
    assert r["evictions"].tolist() == [0, 0, 1, 1, 1, 1]
    assert r["hit_tokens"][-1] == 0


def test_cost_age_protects_older_expensive_rebuild():
    trace = dict(cacheable=[0, 0, 0, 64], cold=[80, 2, 2, 80])
    assert run("ABCA", policy="cost_age", **trace)["hit_tokens"][-1] == 64
    assert run("ABCA", policy="lru", **trace)["hit_tokens"][-1] == 0


def test_foresight_ignores_future_hits_after_a_reset():
    # Evict A for C. A's next call replaces its context with zero overlap,
    # whereas B will reuse its current context even though it comes later.
    r = run("ABCAAB", policy="foresight", cacheable=[0, 0, 0, 0, 64, 64])
    assert r["hit_tokens"].tolist() == [0, 0, 0, 0, 64, 64]


@pytest.mark.parametrize(("second_start", "expected_hit"), [(304.999, 64), (305, 0)])
def test_expiry_starts_at_completion(second_start, expected_hit):
    r = run("AA", policy="ttl_lru", arrival=[0, second_start], cacheable=[0, 64])
    assert r["hit_tokens"][1] == expected_hit
    assert r["expirations"][1] == int(expected_hit == 0)


def test_timer_expires_while_another_call_is_served():
    r = run("ABA", policy="ttl_lru", arrival=[0, 1, 2], cold=[5, 400, 5], cacheable=[0, 0, 64])
    assert r["start_s"].tolist() == [0, 5, 405]
    assert r["expirations"].tolist() == [0, 1, 0]
    assert r["hit_tokens"].tolist() == [0, 0, 0]
    assert r["resident_tokens"].tolist() == [64, 64, 128]


@pytest.mark.parametrize("policy", [p for p in POLICIES if p != "foresight"])
def test_online_decisions_do_not_change_with_later_requests(policy):
    prefix = run("ABC", policy=policy)
    for later in ("AA", "BB"):
        extended = run("ABC" + later, policy=policy, cacheable=[0, 0, 0, 64, 64])
        for key in prefix:
            np.testing.assert_array_equal(prefix[key], extended[key][:3])


def test_unlimited_capacity_control_and_unservable_call():
    r = run("ABCA", budget=np.inf, cacheable=[0, 0, 0, 64])
    assert r["hit_tokens"][-1] == 64
    assert r["evictions"].sum() == 0
    with pytest.raises(ValueError, match="individually fit"):
        run("A", budget=64, kv=[128])

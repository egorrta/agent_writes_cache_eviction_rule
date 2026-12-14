"""Policy code must see only completed stream history and share the fixed-policy replay."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from replay import PolicyFeatures, replay


def serve(streams, policy, *, arrivals=None, kv=None, prefix=None, subagent=None, budget=128):
    n = len(streams)
    return replay(
        stream=list(streams), arrival_s=[0] * n if arrivals is None else arrivals,
        kv_tokens=[64] * n if kv is None else kv,
        cacheable=[0] * n if prefix is None else prefix,
        warm_s=[1] * n, cold_s=[2] * n, decode_s=[1] * n,
        budget_tokens=budget, policy=policy, is_subagent=subagent,
    )


def test_observations_follow_completion_and_survive_eviction():
    observed = []

    def keep_priority(features):
        observed.append(features)
        return 1.0

    r = serve("ABACBD", keep_priority, arrivals=[0, 1, 12, 13, 25, 30],
              prefix=[0, 0, 32, 0, 32, 0], subagent=[False, True, False, False, True, False])
    assert r["start_s"].tolist() == [0, 3, 12, 14, 25, 30]
    assert r["hit_tokens"].tolist() == [0, 0, 32, 0, 0, 0]
    # B has only its first completion; A last returned nine seconds after its first completion.
    assert observed[:2] == [
        PolicyFeatures(64, 8, 2, 1, 0, 0, 0.0, True),
        PolicyFeatures(64, 0, 1, 2, 9, 2, 0.5, False),
    ]
    # B's second call missed after eviction. Its past gap and potential overlap are still known.
    assert observed[-1] == PolicyFeatures(64, 2, 1, 2, 19, 3, 0.5, True)
    with pytest.raises(FrozenInstanceError):
        observed[0].tokens = 0


@pytest.mark.parametrize(("scorer", "baseline"), [
    (lambda f: 0, "lru"),                 # equal scores always evict the oldest completion
    (lambda f: -f.age_calls, "lru"),
    (lambda f: -f.tokens, "largest"),
])
def test_custom_rules_match_baselines_and_respect_capacity(scorer, baseline):
    sizes = [64, 128, 64, 64, 192, 128, 128, 64, 64]
    trace = dict(kv=sizes, prefix=[0, 0, 0, 64, 0, 64, 64, 0, 64], budget=256)
    custom = serve("ABCADBACB", scorer, **trace)
    fixed = serve("ABCADBACB", baseline, **trace)
    assert np.any(custom["evictions"] > 1)
    assert custom["resident_tokens"].max() <= 256
    for key in fixed:
        np.testing.assert_array_equal(custom[key], fixed[key])


def test_common_past_is_independent_of_future_requests():
    def observe(streams):
        observed = []

        def keep_priority(f):
            observed.append(f)
            return f.reuse_fraction * f.calls - f.age_calls

        return serve(streams, keep_priority), observed

    short, past = observe("ABACD")
    assert past and all(f.is_subagent is False for f in past)
    for suffix in ("AAA", "CBDDD"):
        long, extended = observe("ABACD" + suffix)
        assert past == extended[:len(past)]
        for key in short:
            np.testing.assert_array_equal(short[key], long[key][:5])


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf, None, "0", True, 2j])
def test_invalid_priority_fails_at_the_eviction_decision(score):
    with pytest.raises(ValueError, match="finite real keep priority"):
        serve("ABC", lambda _: score)


@pytest.mark.parametrize("flags", [[True], [0, 1, 2]])
def test_role_vector_must_match_calls_and_contain_boolean_flags(flags):
    with pytest.raises(ValueError, match="is_subagent"):
        serve("ABC", lambda f: f.calls, subagent=flags)

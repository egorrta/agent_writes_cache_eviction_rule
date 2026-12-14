"""One-chip FIFO replay with whole-stream KV eviction and a pinned active call.

LRU evicts the oldest access, largest evicts the biggest context, and GDS uses
the design study's size-based GreedyDual priority. The fixed five-minute timer
uses LRU when memory fills. The cost-and-age rule evicts the least valuable
resident according to its previous call's cold prefill seconds per occupied
token, divided by (1 + idle seconds). Ties go to the oldest access.

The offline reference evicts the context whose next useful request is farthest
away. Differing context sizes and rebuild times make this a heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite
from numbers import Real

import numpy as np


POLICIES = ("lru", "largest", "gds", "ttl_lru", "cost_age", "foresight")
TTL_SECONDS = 300


@dataclass(slots=True)
class Context:
    tokens: int
    completed_s: float
    cold_s: float
    priority: float
    next_use: float


@dataclass(frozen=True, slots=True)
class PolicyFeatures:
    """Online information about one idle resident, observed at the current admission."""

    tokens: int
    age_s: float
    age_calls: int
    calls: int
    previous_gap_s: float
    previous_gap_calls: int
    reuse_fraction: float
    is_subagent: bool


@dataclass(slots=True)
class _StreamHistory:
    ordinal: int
    completed_s: float
    calls: int
    previous_gap_s: float
    previous_gap_calls: int
    reuse_fraction: float
    is_subagent: bool


def _policy_victim(resident, policy, history, now, ordinal):
    def score(stream):
        last = history[stream]
        features = PolicyFeatures(
            tokens=resident[stream].tokens, age_s=now - last.completed_s,
            age_calls=ordinal - last.ordinal, calls=last.calls,
            previous_gap_s=last.previous_gap_s, previous_gap_calls=last.previous_gap_calls,
            reuse_fraction=last.reuse_fraction, is_subagent=last.is_subagent,
        )
        priority = policy(features)
        if isinstance(priority, bool) or not isinstance(priority, Real) or not isfinite(priority):
            raise ValueError("the policy must return a finite real keep priority")
        return priority

    # Completion order in this dict breaks equal scores in favor of the oldest victim.
    return min(resident, key=score)


def _future_reuse(streams, cacheable):
    """Next request ordinal that can use this exact snapshot, or infinity."""
    next_use = np.full(len(streams), inf)
    next_request = {}
    for i in range(len(streams) - 1, -1, -1):
        s = streams[i]
        next_use[i] = next_request.get(s, inf)
        # A zero-overlap call replaces the old context even if a later call reuses its own.
        next_request[s] = i if cacheable[i] else inf
    return next_use


def _victim(resident, policy, now):
    # Reinsertion after each call keeps dict order oldest first, including ties in the score.
    if policy in ("lru", "ttl_lru"):
        return next(iter(resident))
    if policy == "largest":
        return max(resident, key=lambda s: resident[s].tokens)
    if policy == "gds":
        return min(resident, key=lambda s: resident[s].priority)
    if policy == "foresight":
        return max(resident, key=lambda s: resident[s].next_use)

    def cost_age(s):
        ctx = resident[s]
        idle_s = now - ctx.completed_s
        return ctx.cold_s / (ctx.tokens * (1.0 + idle_s))

    return min(resident, key=cost_age)


def _expire(resident, now):
    """Drain elapsed timers in completion order. The active call is outside the dictionary."""
    removed = count = 0
    while resident:
        key = next(iter(resident))
        if now - resident[key].completed_s < TTL_SECONDS:
            break
        removed += resident.pop(key).tokens
        count += 1
    return removed, count


def replay(*, stream, arrival_s, kv_tokens, cacheable, warm_s, cold_s, decode_s, budget_tokens,
           policy, is_subagent=None):
    """Serve a fixed, arrival-ordered workload on one accelerator, starting with an empty cache.

    Times are seconds. All rules reserve the call's final block-rounded input-plus-output
    footprint at admission. This assumes an exact reservation for the active call and
    models peak demand without simulating incremental KV growth during decoding.
    The active stream is pinned during service. A resident previous snapshot supplies the
    reusable prefix specified by `cacheable`; an absent snapshot requires cold prefill.
    At completion the new snapshot replaces the old one. All policies receive the same sizes,
    warm/cold prefill costs and decode costs. Only `foresight` looks at later requests.
    Idle time for eviction scores and expiry starts at the snapshot's simulated completion.

    A callable policy receives PolicyFeatures for each idle resident and returns a finite
    numeric keep priority. The smallest score is evicted, with oldest completion first on
    ties. The gap fields describe the last completed call's start relative to the previous
    call on its stream (zero on first use). Ordinal differences count all served calls.
    Reuse fraction is that last call's identifiable prefix divided by its rounded footprint.
    Stream history survives eviction. The optional per-call is_subagent flag defaults to False.

    `evictions` and `expirations` count whole contexts per call, and `resident_tokens` is
    occupancy at completion. Use `policy="lru", budget_tokens=np.inf` for an unlimited control.
    """
    custom_policy = callable(policy)
    if not custom_policy and policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    streams = np.asarray(stream)
    subagent = None if is_subagent is None else np.asarray(is_subagent)
    if subagent is not None:
        if subagent.shape != streams.shape or not np.isin(subagent, (False, True)).all():
            raise ValueError("is_subagent must contain one boolean flag per call")
    kv, reusable = (np.asarray(v) for v in (kv_tokens, cacheable))
    arrival, warm, cold, decode = (np.asarray(v, dtype=float) for v in (arrival_s, warm_s, cold_s, decode_s))
    for values in (streams, kv, reusable, arrival, warm, cold, decode):
        if values.ndim != 1 or values.shape != streams.shape:
            raise ValueError("each input must be a vector with one entry per call")
    for counts in (kv, reusable):
        if not np.isfinite(counts).all() or np.any(counts != np.floor(counts)):
            raise ValueError("token counts must be finite integers")
    if budget_tokens != inf and (not np.isfinite(budget_tokens) or int(budget_tokens) != budget_tokens):
        raise ValueError("the budget must be an integer number of tokens or infinity")
    if budget_tokens < 0 or np.any(kv <= 0) or np.any(kv > budget_tokens):
        raise ValueError("every active context must individually fit in the KV budget")
    if np.any(reusable < 0) or np.any(reusable > kv):
        raise ValueError("invalid reusable prefix length")
    for times in (arrival, warm, cold, decode):
        if not np.isfinite(times).all() or np.any(times < 0):
            raise ValueError("arrival and service times must be finite and nonnegative")
    if np.any(np.diff(arrival) < 0):
        raise ValueError("requests must be in nondecreasing arrival order")

    n = len(streams)
    result = {key: np.zeros(n) for key in ("start_s", "finish_s", "prefill_s")}
    result.update({key: np.zeros(n, dtype=np.int64) for key in
                   ("hit_tokens", "evictions", "expirations", "resident_tokens")})
    future = _future_reuse(streams, reusable) if policy == "foresight" else None
    resident = {}
    history = {} if custom_policy else None
    used = 0
    free_s = inflation = 0.0
    for i, s in enumerate(streams):
        start = max(free_s, arrival[i])
        expired = 0
        if policy == "ttl_lru":
            removed, expired = _expire(resident, start)
            used -= removed

        previous = resident.pop(s, None)
        hit = 0
        if previous is not None:
            used -= previous.tokens
            hit = int(reusable[i])
            if hit > previous.tokens:
                raise ValueError("reusable prefix exceeds its previous context")
        prefill = warm[i] if hit else cold[i]
        free_s = start + prefill + decode[i]
        size = int(kv[i])
        # The GDS insertion priority uses inflation before this call's evictions, as in dse.replay.
        priority = inflation + size
        evictions = 0
        while used + size > budget_tokens:
            key = (_policy_victim(resident, policy, history, start, i) if custom_policy
                   else _victim(resident, policy, start))
            victim = resident.pop(key)
            used -= victim.tokens
            if policy == "gds":
                inflation = victim.priority
            evictions += 1
        if policy == "ttl_lru":
            removed, elapsed = _expire(resident, free_s)
            used -= removed
            expired += elapsed
        resident[s] = Context(size, free_s, cold[i], priority, future[i] if future is not None else inf)
        if custom_policy:
            last = history.get(s)
            history[s] = _StreamHistory(
                ordinal=i, completed_s=free_s, calls=last.calls + 1 if last else 1,
                previous_gap_s=start - last.completed_s if last else 0.0,
                previous_gap_calls=i - last.ordinal if last else 0,
                reuse_fraction=int(reusable[i]) / size,
                is_subagent=bool(subagent[i]) if subagent is not None else False,
            )
        used += size

        result["start_s"][i] = start
        result["finish_s"][i] = free_s
        result["prefill_s"][i] = prefill
        result["hit_tokens"][i] = hit
        result["evictions"][i] = evictions
        result["expirations"][i] = expired
        result["resident_tokens"][i] = used
    return result

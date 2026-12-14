def keep_priority(f):
    # Gap-predicted proximity, with subagent residents discounted because delegated
    # agents tend to finish and not return.
    tokens = max(float(f["tokens"]), 64.0)
    reuse = float(f["reuse_fraction"])
    calls = float(f["calls"])
    age = float(f["age_calls"])
    gap = float(f["previous_gap_calls"])
    expected_gap = gap if gap > 0 else 16.0
    overdue = max(0.0, age - expected_gap)
    proximity = 1.0 / (1.0 + overdue / 4.0)
    subagent = 0.5 if f["is_subagent"] else 1.0
    return subagent * reuse * proximity * (1.0 + math_log1p(calls)) / tokens


def math_log1p(x):
    import math
    return math.log1p(x)

import math


def keep_priority(f):
    # Value of keeping: expected reuse likelihood (decays with age relative to the
    # stream's own typical gap) times recompute cost, per token of space.
    gap = max(f.previous_gap_s, 1.0)
    likelihood = math.exp(-f.age_s / (3.0 * gap + 5.0))
    likelihood *= 1.0 + 0.2 * math.log1p(f.calls)
    cost = f.tokens * (0.5 + f.reuse_fraction)
    return likelihood * cost / (f.tokens + 2048.0)

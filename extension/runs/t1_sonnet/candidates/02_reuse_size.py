import math


def keep_priority(f):
    value = f.reuse_fraction * f.tokens
    decay = math.log1p(f.age_calls)
    return math.log1p(value) - 1.0 * decay + 0.2 * math.log1p(f.calls)

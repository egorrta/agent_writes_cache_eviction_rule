import math


def keep_priority(f):
    # 03 plus: streams whose last call reused much prefix, and subagents' gaps,
    # age more slowly.
    scale = (1.0 + math.log1p(f.tokens / 4096.0)) / (1.0 + 0.5 * f.reuse_fraction)
    return -f.age_s / scale

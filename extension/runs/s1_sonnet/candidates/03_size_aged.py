import math


def keep_priority(f):
    # Recency, with large footprints aging more slowly (costlier to rebuild:
    # attention prefill is superlinear in context length).
    return -f.age_s / (1.0 + math.log1p(f.tokens / 4096.0))

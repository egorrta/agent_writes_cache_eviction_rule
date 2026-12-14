import math


def keep_priority(f):
    # Recency in service order, with streams that returned often aging slowly.
    return -f.age_calls / (1.0 + 0.3 * math.log1p(f.calls))

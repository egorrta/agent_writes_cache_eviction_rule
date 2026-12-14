import math


def keep_priority(f):
    # Combine 05 (size-slowed aging) and 04 (call-count-slowed aging in service order).
    scale = (0.25 + f.tokens / 4096.0) ** 0.5 * (1.0 + 0.3 * math.log1p(f.calls))
    return -f.age_calls / scale

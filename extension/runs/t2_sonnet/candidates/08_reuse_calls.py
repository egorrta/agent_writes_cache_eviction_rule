def keep_priority(f):
    return -f.age_calls * (1.5 - f.reuse_fraction) / (1.0 + 0.05 * f.calls)

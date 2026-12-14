def keep_priority(f):
    return -f.age_calls * (1.5 - f.reuse_fraction)

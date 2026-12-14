def keep_priority(f):
    return -f.age_calls * (1.1 - f.reuse_fraction)

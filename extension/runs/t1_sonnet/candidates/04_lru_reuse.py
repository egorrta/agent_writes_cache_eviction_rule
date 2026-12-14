def keep_priority(f):
    return -f.age_s * (1.3 - 0.3 * f.reuse_fraction)

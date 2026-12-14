def keep_priority(f):
    return -f.age_s * (1.6 - 0.6 * f.reuse_fraction) * (0.85 if f.is_subagent else 1.0)

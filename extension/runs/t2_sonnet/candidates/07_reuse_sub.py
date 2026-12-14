def keep_priority(f):
    s = -f.age_calls * (1.5 - f.reuse_fraction)
    return s * (1.3 if f.is_subagent else 1.0)

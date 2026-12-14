def keep_priority(f):
    return -f.age_s * (0.6 if f.is_subagent else 1.0)

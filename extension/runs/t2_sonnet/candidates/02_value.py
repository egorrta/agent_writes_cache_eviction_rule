def keep_priority(f):
    return f.reuse_fraction * f.tokens / (1.0 + f.age_calls)

def keep_priority(f):
    # Baseline: plain LRU by global service position. Older residents score lower.
    age_calls = f["age_calls"] if isinstance(f, dict) else f.age_calls
    return -float(age_calls)

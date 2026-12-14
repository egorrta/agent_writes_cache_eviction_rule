def keep_priority(f):
    # Baseline: plain LRU over global service positions.
    # Older (more positions since last call) -> lower score -> evicted first.
    return -float(f["age_calls"])

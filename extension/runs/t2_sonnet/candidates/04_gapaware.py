def keep_priority(f):
    # expected return time ~ previous gap; evict those overdue relative to their gap
    g = f.previous_gap_calls if f.calls > 1 else 50.0
    return -f.age_calls / (10.0 + g)

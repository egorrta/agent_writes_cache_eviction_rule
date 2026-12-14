def keep_priority(f):
    return -f.age_s / (1.0 + 0.1 * f.previous_gap_s) if f.previous_gap_s > 0 else -f.age_s

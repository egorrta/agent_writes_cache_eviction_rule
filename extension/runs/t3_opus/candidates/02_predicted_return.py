def keep_priority(f):
    # Belady-style estimate of the positions until this stream's next call,
    # turned into a per-token keep density (reusable fraction per position held).
    age = float(f.age_calls)
    gap = float(f.previous_gap_calls)
    if gap <= 0.0:
        gap = 24.0  # first call: no history, assume roughly one round of the other sessions
    # Expected remaining wait: predicted gap minus elapsed, but once overdue
    # assume a heavy tail where the remaining wait grows with the age.
    remaining = max(gap - age, 0.5 * age, 1.0)
    return float(f.reuse_fraction) / remaining

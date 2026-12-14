def keep_priority(f):
    # Positional Belady estimate without reuse_fraction weighting.
    # Agent contexts are append-only, so the next call should reuse the whole
    # resident regardless of how much the *last* call reused (first calls have
    # reuse_fraction ~0 but are fully reusable next time).
    age = float(f.age_calls)
    gap = float(f.previous_gap_calls)
    if gap <= 0.0:
        gap = 24.0
    if age < gap:
        remaining = gap - age + 1.0
    else:
        # Overdue: likely finished or waiting on something long; penalise
        # growth beyond the expected return point.
        remaining = 1.0 + 2.0 * (age - gap)
    return 1.0 / remaining

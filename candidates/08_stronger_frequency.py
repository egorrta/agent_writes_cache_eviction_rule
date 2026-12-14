def keep_priority(f):
    previous_gap = f.previous_gap_calls if f.calls > 1 else 24.0
    return f.tokens ** 0.5 / ((6.0 + previous_gap) * (4.0 + f.age_calls))

def keep_priority(f):
    gap_calls = f.previous_gap_calls if f.calls > 1 else 24.0
    gap_seconds = f.previous_gap_s if f.calls > 1 else 120.0
    frequency = ((6.0 + gap_calls) * (30.0 + gap_seconds)) ** -0.25
    age = ((4.0 + f.age_calls) * (20.0 + f.age_s)) ** 0.5
    return f.tokens ** 0.5 * frequency / age

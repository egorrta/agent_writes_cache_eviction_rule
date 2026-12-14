def keep_priority(f):
    # Stronger size effect: age divided by footprint^0.5 (in 4k-token units).
    return -f.age_s / (0.25 + f.tokens / 4096.0) ** 0.5

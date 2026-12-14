def keep_priority(f):
    return f.tokens ** 0.5 / (4.0 + f.age_calls)

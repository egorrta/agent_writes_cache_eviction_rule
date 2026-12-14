def keep_priority(f):
    # Reuse value per token, discounted by how many global positions have passed since the last call.
    tokens = max(float(f["tokens"]), 64.0)
    reuse = float(f["reuse_fraction"])
    calls = float(f["calls"])
    age = float(f["age_calls"])
    return reuse * calls / (tokens * (1.0 + age / 8.0))

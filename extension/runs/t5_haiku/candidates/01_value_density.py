def keep_priority(f):
    # Reuse value per resident token, weighted by how often the stream has called.
    tokens = max(float(f["tokens"]), 64.0)
    reuse = float(f["reuse_fraction"])
    calls = float(f["calls"])
    return reuse * calls / tokens

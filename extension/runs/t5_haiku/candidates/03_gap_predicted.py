def keep_priority(f):
    # Predict the next reuse distance from the stream's last inter-call gap, then
    # keep streams whose predicted reuse is near and whose cache is reusable per token.
    tokens = max(float(f["tokens"]), 64.0)
    reuse = float(f["reuse_fraction"])
    calls = float(f["calls"])
    age = float(f["age_calls"])
    gap = float(f["previous_gap_calls"])
    expected_gap = gap if gap > 0 else 16.0
    overdue = max(0.0, age - expected_gap)
    proximity = 1.0 / (1.0 + overdue / 4.0)
    return reuse * proximity * (1.0 + calls) / tokens

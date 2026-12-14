def keep_priority(f):
    # Value density: P(stream returns) * prefill saved per held token / expected wait.
    def g(name):
        return f[name] if isinstance(f, dict) else getattr(f, name)

    tokens = max(float(g("tokens")), 64.0)
    a = max(float(g("age_calls")), 0.0)
    n = float(g("calls"))
    gap = float(g("previous_gap_calls"))
    reuse = float(g("reuse_fraction"))
    sub = 1.0 if g("is_subagent") else 0.0

    # Reuse prior: first calls have no history but agent streams almost always append.
    if n <= 1.0:
        reuse = max(reuse, 0.75)
    reuse = 0.1 + 0.9 * min(max(reuse, 0.0), 1.0)

    # Per-token prefill cost grows with context length (attention term).
    cost = reuse * (1.0 + tokens / 32768.0)

    # Gap scale: last observed gap, or a prior for first calls.
    scale = gap if gap > 0.0 else 20.0
    scale = max(scale, 1.0)

    # Heavy-tailed (Lomax shape 2) inter-call gaps: survival and mean residual wait.
    surv = 1.0 / ((1.0 + a / scale) ** 2)
    p_end = 0.12 if sub > 0.5 else 0.03
    p_alive = (1.0 - p_end) * surv / ((1.0 - p_end) * surv + p_end)
    wait = scale + a + 1.0

    return p_alive * cost / wait

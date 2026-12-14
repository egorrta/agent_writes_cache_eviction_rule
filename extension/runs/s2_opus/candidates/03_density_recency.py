def keep_priority(f):
    # Cost density over plain recency; no gap/hazard model. Stronger size weight than 02.
    def g(name):
        return f[name] if isinstance(f, dict) else getattr(f, name)

    tokens = max(float(g("tokens")), 64.0)
    a = max(float(g("age_calls")), 0.0)
    n = float(g("calls"))
    reuse = float(g("reuse_fraction"))

    if n <= 1.0:
        reuse = max(reuse, 0.75)
    reuse = 0.1 + 0.9 * min(max(reuse, 0.0), 1.0)

    cost = reuse * (1.0 + tokens / 8192.0)
    return cost / (a + 1.0)

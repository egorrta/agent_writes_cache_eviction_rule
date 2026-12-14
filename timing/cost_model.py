"""Chip time of a model call, from NeuSim.

NeuSim takes about 8 ms per operator list, and the experiment has 97,516 calls, each with a warm
and a cold input-processing time. This module evaluates NeuSim once on a grid of shapes and then
costs any number of calls with numpy.

It rests on two properties of NeuSim's model (see op_analysis_lib.py in NeuSim):

  * an operator's compute time and its bytes moved do not depend on the HBM bandwidth;
  * its execution time is max(compute time, bytes / bandwidth, latency floor).

So per operator we tabulate (compute time, bytes) against the shape and apply any bandwidth
afterwards. Three tables per chip:

  decode     every operator of one decode iteration, against the context length
  prefill    every operator of a prefill except attention, against the number of new tokens
  attention  FlashAttention with P new tokens over a context of K tokens: NeuSim's formulas,
             written out here in numpy (npusim_lib.py, the *_for_flash_attention functions)

Prefill is chunked. A prefill of P new tokens is served as pieces of at most PREFILL_CHUNK tokens,
each attending to everything before it, as serving systems do. One monolithic FlashAttention over
P tokens would be charged for all P x P token pairs; a causal model needs half of them, and the
chunked sum approaches that half. For a 131K-token context NeuSim gives 9.4 s in one piece and
5.6 s in ten.

`validate()` compares the result with NeuSim itself on a sample of calls. Times are for the whole
model (all layers), in seconds. Bandwidth is decimal GB/s.
"""
from __future__ import annotations

import numpy as np

from neusim_backend import GIB, NeuSim

PREFILL_CHUNK = 8192


def _grid(lo: int, hi: int, dense_to: int, n_log: int, step: int = 64) -> np.ndarray:
    """Multiples of `step`: every one up to `dense_to`, then log-spaced up to `hi`."""
    dense = np.arange(lo, dense_to + 1, step)
    log = np.unique((np.geomspace(dense_to, hi, n_log) / step).round().astype(np.int64) * step)
    return np.unique(np.concatenate([dense, log]))


class CostModel:
    def __init__(self, ns: NeuSim, chip: dict, max_tokens: int = 1_100_000):
        self.ns, self.chip_dict = ns, dict(chip)
        cfg = ns.chip(chip)
        self.layers = ns.num_layers
        self.latency_ns = float(cfg.hbm_latency_ns)
        g = ns._generator(64, 1)
        self.heads, self.kv_heads, self.d_head = int(g.num_heads), int(g.num_kv_heads), int(g.d_head)
        self.sa_dim, self.num_sa, self.num_vu = int(cfg.sa_dim), int(cfg.num_sa), int(cfg.num_vu)
        self.freq, self.vmem_MB = float(cfg.freq_GHz), float(cfg.vmem_size_MB)
        self.dtype_bytes = 2
        self.kv_bytes_per_token = 2 * self.layers * self.kv_heads * self.d_head * self.dtype_bytes
        self.weight_bytes = int(ns._gen.mem_footprint_lib.get_llm_inference_weight_mem_requirement(g.config))
        self.native_bandwidth_GBps = float(cfg.hbm_bw_GBps) * GIB / 1e9

        # decode: one iteration, against the context length
        self.dec_L = _grid(64, max_tokens, 4096, 90)
        comp, byts = [], []
        for L in self.dec_L:
            ops = ns.evaluate(ns.decode_ops(int(L), 1), cfg)["operators"]
            comp.append([max(o["sa_ns"], o["vu_ns"]) for o in ops])
            byts.append([o["traffic_bytes"] for o in ops])
        self.dec_comp, self.dec_bytes = np.array(comp, float).T, np.array(byts, float).T      # [operator, L]

        # prefill without attention, against the number of new tokens
        self.pre_P = _grid(64, max_tokens, 8192, 110)
        comp, byts = [], []
        for P in self.pre_P:
            ops = [o for o in ns.evaluate(ns.prefill_ops(int(P), 0), cfg)["operators"] if o["kind"] != "FLASH_ATTENTION"]
            comp.append([max(o["sa_ns"], o["vu_ns"]) for o in ops])
            byts.append([o["traffic_bytes"] for o in ops])
        self.pre_comp, self.pre_bytes = np.array(comp, float).T, np.array(byts, float).T      # [operator, P]

    # ------------------------------------------------------------------ pieces
    def _exe(self, comp, byts, bw):
        mem = np.where(byts > 0, np.maximum(np.ceil(byts / bw), self.latency_ns), 0.0)
        return np.maximum(comp, mem)

    def _table(self, grid, comp, byts, x, bw):
        x = np.clip(np.asarray(x, float), grid[0], grid[-1])
        t = np.zeros_like(x)
        mem_bound = np.zeros_like(x)
        for c, b in zip(comp, byts):
            ci, bi = np.interp(x, grid, c), np.interp(x, grid, b)
            e = self._exe(ci, bi, bw)
            t += e
            mem_bound += np.where(e > ci, e, 0.0)
        return t, mem_bound

    def attention_parts(self, P, K):
        """(compute ns, bytes) of FlashAttention, P query tokens over K key and value tokens, one layer."""
        P, K = np.asarray(P, float), np.asarray(K, float)
        sa, h, kvh, d, dt = self.sa_dim, self.heads, self.kv_heads, self.d_head, self.dtype_bytes
        tiles = h * np.ceil(K / sa) * np.ceil(P / sa) * np.ceil(d / sa)
        mxu_one = np.maximum(np.ceil((sa / 128 * 100) / self.freq), np.maximum(np.ceil((tiles + 2) * sa / self.num_sa / self.freq), 1))
        mult = np.ceil(sa / 128 * 8 * 2)
        vpu_acc = np.maximum(1, np.floor(np.ceil(tiles * mult / self.num_vu) / self.freq))
        vpu_soft = np.maximum(1, np.floor(np.ceil(np.ceil(4 * h * P * K / 128 / 8) / self.num_vu) / self.freq))
        compute = np.maximum(2 * mxu_one, 2 * vpu_acc + vpu_soft)
        whole = (2 * P * h * d + 2 * K * kvh * d + K * P * h) * dt            # Q, output, K, V and the scores
        vmem_bytes = self.vmem_MB * 1024 * 1024
        vmem_el = np.floor(vmem_bytes / dt)
        Bc = np.maximum(sa, np.minimum(K, np.floor((vmem_el - sa * d) / (2 * (sa + d)))))
        tiled = (kvh * 2 * K * d + h * 2 * np.ceil(K / Bc) * P * d) * dt     # K and V once, Q and output per K/V tile
        return compute, np.where(whole <= vmem_bytes, whole, tiled)

    # ------------------------------------------------------------------ calls
    def decode_step_s(self, context, bw):
        """One decode iteration at this context length, whole model, seconds."""
        t, _ = self._table(self.dec_L, self.dec_comp, self.dec_bytes, context, bw)
        return t * self.layers * 1e-9

    def decode_s(self, input_tokens, output_tokens, bw, with_share: bool = False):
        """All decode iterations of a call: output_tokens - 1 iterations, costed at the middle one."""
        n = np.maximum(np.asarray(output_tokens, float) - 1, 0)
        mid = np.asarray(input_tokens, float) + n / 2
        t, mb = self._table(self.dec_L, self.dec_comp, self.dec_bytes, mid, bw)
        if with_share:
            return t * n * self.layers * 1e-9, mb * n * self.layers * 1e-9
        return t * n * self.layers * 1e-9

    def prefill_s(self, new_tokens, cached_tokens, bw, with_share: bool = False, chunk: int = PREFILL_CHUNK):
        """Prefill of new_tokens over cached_tokens of resident context, whole model, seconds.
        Served in pieces of at most `chunk` tokens; chunk=None gives one monolithic prefill."""
        P = np.atleast_1d(np.maximum(np.asarray(new_tokens, float), 1))
        C = np.broadcast_to(np.asarray(cached_tokens, float), P.shape).astype(float)
        if P.size == 0:
            return (P, P.copy()) if with_share else P
        if chunk is None:
            full, rem = np.zeros_like(P), P
        else:
            full = np.floor(P / chunk)
            rem = P - full * chunk
        t, mb = np.zeros_like(P), np.zeros_like(P)
        has_rem = rem > 0
        if has_rem.any():                                   # the last, shorter piece sees the whole context
            tt, mm = self._table(self.pre_P, self.pre_comp, self.pre_bytes, rem[has_rem], bw)
            ac, ab = self.attention_parts(rem[has_rem], C[has_rem] + P[has_rem])
            ae = self._exe(ac, ab, bw)
            t[has_rem] += tt + ae
            mb[has_rem] += mm + np.where(ae > ac, ae, 0.0)
        if chunk is not None and full.max() > 0:
            one_t, one_mb = self._table(self.pre_P, self.pre_comp, self.pre_bytes, np.array([float(chunk)]), bw)
            t += full * one_t[0]
            mb += full * one_mb[0]
            for j in range(int(full.max())):                # full piece j attends to cached + (j + 1) x chunk tokens
                sel = full > j
                ac, ab = self.attention_parts(np.full(int(sel.sum()), float(chunk)), C[sel] + (j + 1) * chunk)
                ae = self._exe(ac, ab, bw)
                t[sel] += ae
                mb[sel] += np.where(ae > ac, ae, 0.0)
        t, mb = t * self.layers * 1e-9, mb * self.layers * 1e-9
        if np.ndim(new_tokens) == 0:
            t, mb = t[0], mb[0]
        return (t, mb) if with_share else t

    def kv_bytes(self, tokens):
        return np.asarray(tokens, float) * self.kv_bytes_per_token

    # ------------------------------------------------------------------ validation against NeuSim
    def validate(self, calls, bandwidths) -> dict:
        """`calls` is a list of (new tokens, cached tokens, output tokens). Returns relative errors
        of this model against NeuSim.request, per phase."""
        rows = []
        for bw in bandwidths:
            cfg = self.ns.chip(self.chip_dict, bw)
            for (p, c, o) in calls:
                ref_pre, done = 0.0, 0
                while done < p:                              # NeuSim, piece by piece
                    piece = min(PREFILL_CHUNK, p - done) if (p - done) % PREFILL_CHUNK == 0 or p - done > PREFILL_CHUNK else p - done
                    ref_pre += self.ns.prefill(int(piece), int(c + done), cfg)["time_ns"] / 1e3
                    done += piece
                ref_dec = self.ns.decode(int(p + c), int(o) - 1, cfg)["time_ns"] / 1e3
                pre = float(self.prefill_s(p, c, bw)) / self.layers * 1e6
                dec = float(self.decode_s(p + c, o, bw)) / self.layers * 1e6
                rows.append((bw, p, c, o, pre / ref_pre - 1, (dec / ref_dec - 1) if ref_dec else 0.0, (pre + dec) / (ref_pre + ref_dec) - 1))
        a = np.array(rows, float)
        out = {"n": int(len(a))}
        for name, col in (("prefill", 4), ("decode", 5), ("total", 6)):
            e = np.abs(a[:, col])
            out[name] = {"median": float(np.median(e)), "p95": float(np.quantile(e, 0.95)), "max": float(e.max())}
        out["worst_total"] = dict(zip(("bandwidth", "new", "cached", "output", "prefill_err", "decode_err", "total_err"), a[np.abs(a[:, 6]).argmax()].tolist()))
        return out

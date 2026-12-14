"""NeuSim backend: time and memory traffic of one model request on one accelerator.

NeuSim (github.com/platformxlab/NeuSim, Apache-2.0) is an analytical, operator-level model of
TPU-like accelerators. For every operator it reports a compute time on the systolic arrays and
vector units, the bytes moved to and from HBM, and

    execution time = max(compute time, bytes / HBM bandwidth, ...)

This module describes one request as (new input tokens, cached tokens, output tokens) and returns
the prefill and decode time of one decoder block and the bytes moved.

How a request maps to NeuSim operators
  prefill     NeuSim's prefill operator list for the new tokens. If a cached prefix exists, the
              FlashAttention operator is rebuilt with the new tokens as queries and the whole
              context (cached + new) as keys and values, through NeuSim's own
              create_multi_head_flash_attention_block. Projections and FFN run on the new tokens
              only. The cache is read, not recomputed.
  decode      NeuSim's decode operator list, one token per iteration. Iteration i attends to the
              request's input (prefix) plus the i tokens generated so far. A request with O output
              tokens has O - 1 decode iterations, because the first token comes out of prefill.

Units. NeuSim's `hbm_bw_GBps` is used by NeuSim as GiB/s. Bandwidth is stated here in decimal
GB/s, so `chip()` converts. Times are reported in nanoseconds of one decoder block.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
from pathlib import Path

GIB = 2**30
EXACT_DECODE_ITERATIONS = 64      # above this, decode iterations are sampled and integrated
DECODE_SAMPLES = 17


class NeuSim:
    def __init__(self, neusim_home: Path | str, model: dict):
        home = str(Path(neusim_home).resolve())
        if home not in sys.path:
            sys.path.insert(0, home)
        from neusim.configs.chips.ChipConfig import ChipConfig
        from neusim.configs.models.LLMConfig import LLMConfig
        import neusim.npusim.frontend.llm_ops_generator as gen
        import neusim.npusim.frontend.llm_ops_lib as ops_lib
        import neusim.npusim.frontend.op_analysis_lib as analysis_lib
        from neusim.npusim.frontend.Operator import FlashAttentionOperator
        self._ChipConfig, self._LLMConfig = ChipConfig, LLMConfig
        self._gen, self._ops_lib, self._analysis = gen, ops_lib, analysis_lib
        self._Flash = FlashAttentionOperator
        self.home = Path(home)
        self.model = dict(model)
        self.num_layers = int(model["num_layers"])
        self._cache: dict = {}

    # ------------------------------------------------------------------ configuration
    def chip(self, chip: dict, bandwidth_GBps: float | None = None):
        """ChipConfig from a chip dictionary. `bandwidth_GBps` is decimal GB/s and overrides the file."""
        c = dict(chip)
        if bandwidth_GBps is not None:
            c["hbm_bw_GBps"] = float(bandwidth_GBps) * 1e9 / GIB
        return self._ChipConfig.model_validate(c)

    @staticmethod
    def chip_bandwidth_GBps(chip_cfg) -> float:
        """Decimal GB/s of a ChipConfig."""
        return float(chip_cfg.hbm_bw_GBps) * GIB / 1e9

    def _generator(self, input_seqlen: int, output_seqlen: int):
        m = copy.deepcopy(self.model)
        m.update(input_seqlen=int(input_seqlen), output_seqlen=int(output_seqlen), decode_width=1, global_batch_size=1)
        return self._gen.LLMOpsGenerator(self._LLMConfig.model_validate(m))

    # ------------------------------------------------------------------ operator lists
    def prefill_ops(self, new_tokens: int, cached_tokens: int = 0, rebuild_attention: bool | None = None):
        """Operators of one prefill. `rebuild_attention` forces the FlashAttention operator to be
        rebuilt even without a cache (used by the tests)."""
        assert new_tokens >= 1 and cached_tokens >= 0
        g = self._generator(new_tokens, 1)
        with contextlib.redirect_stdout(io.StringIO()):
            ops = g.generate_prefill_ops()
        if cached_tokens > 0 or rebuild_attention:
            idx = [i for i, o in enumerate(ops) if isinstance(o, self._Flash)]
            assert len(idx) == 1, f"expected one FlashAttention operator in the prefill list, found {len(idx)}"
            old = ops[idx[0]]
            new = self._ops_lib.create_multi_head_flash_attention_block(
                batch_size=g.batch_size, q_seqlen=new_tokens, kv_seqlen=cached_tokens + new_tokens,
                num_heads=g.num_heads, d_head=g.d_head, num_layers=g.num_layers,
                fusion_id_start=old.fusion_id, num_kv_heads=g.num_kv_heads)
            ops[idx[0]: idx[0] + 1] = new
        return ops

    def decode_ops(self, prefix_tokens: int, generated_tokens: int):
        """Operators of one decode iteration: one token attending to `prefix_tokens` cached input
        tokens and `generated_tokens` generated tokens."""
        assert prefix_tokens >= 1 and generated_tokens >= 1
        g = self._generator(prefix_tokens, generated_tokens)
        with contextlib.redirect_stdout(io.StringIO()):
            return g.generate_decode_ops()

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, ops, chip_cfg, steps: int = 1) -> dict:
        """Run NeuSim's analysis over an operator list and reduce it to one decoder block.

        `steps` is the multiplicity NeuSim put into the operator counts besides the layer count
        (the number of generated tokens in a decode list)."""
        with contextlib.redirect_stdout(io.StringIO()):
            done = self._analysis.fill_operators_execution_info(ops, chip_cfg, analyze_energy=False)
        recs = []
        for o in done:
            s = o.stats
            assert s.count == self.num_layers * steps, \
                f"operator {o.description!r} has count {s.count}, expected {self.num_layers} layers x {steps}"
            recs.append({"operator": o.description, "kind": str(o.opcode_type).split(".")[-1],
                         "exe_ns": int(s.execution_time_ns), "sa_ns": int(s.sa_time_ns), "vu_ns": int(s.vu_time_ns),
                         "memory_ns": int(s.memory_time_ns), "traffic_bytes": int(s.memory_traffic_bytes),
                         "bound": str(s.bounded_by)})
        t = sum(r["exe_ns"] for r in recs)
        return {"time_ns": t, "traffic_bytes": sum(r["traffic_bytes"] for r in recs),
                "memory_bound_ns": sum(r["exe_ns"] for r in recs if r["bound"] == "Memory"),
                "compute_ns": sum(max(r["sa_ns"], r["vu_ns"]) for r in recs),
                "operators": recs}

    def _key(self, chip_cfg):
        return json.dumps(chip_cfg.model_dump(), sort_keys=True, default=str)

    def prefill(self, new_tokens: int, cached_tokens: int, chip_cfg) -> dict:
        k = ("prefill", new_tokens, cached_tokens, self._key(chip_cfg))
        if k not in self._cache:
            self._cache[k] = self.evaluate(self.prefill_ops(new_tokens, cached_tokens), chip_cfg)
        return self._cache[k]

    def decode_step(self, prefix_tokens: int, generated_tokens: int, chip_cfg) -> dict:
        k = ("decode", prefix_tokens, generated_tokens, self._key(chip_cfg))
        if k not in self._cache:
            self._cache[k] = self.evaluate(self.decode_ops(prefix_tokens, generated_tokens), chip_cfg, steps=generated_tokens)
        return self._cache[k]

    def decode(self, prefix_tokens: int, iterations: int, chip_cfg) -> dict:
        """All decode iterations of a request. Exact up to EXACT_DECODE_ITERATIONS iterations;
        beyond that DECODE_SAMPLES iterations are evaluated and integrated (trapezoid rule)."""
        out = {"iterations": iterations, "time_ns": 0.0, "traffic_bytes": 0.0, "memory_bound_ns": 0.0, "compute_ns": 0.0,
               "method": "none", "first": None, "last": None}
        if iterations <= 0:
            return out
        fields = ("time_ns", "traffic_bytes", "memory_bound_ns", "compute_ns")
        if iterations <= EXACT_DECODE_ITERATIONS:
            steps = [self.decode_step(prefix_tokens, i, chip_cfg) for i in range(1, iterations + 1)]
            for f in fields:
                out[f] = float(sum(s[f] for s in steps))
            out.update(method="exact", first=steps[0], last=steps[-1])
            return out
        pts = sorted({1 + round(j * (iterations - 1) / (DECODE_SAMPLES - 1)) for j in range(DECODE_SAMPLES)})
        steps = [self.decode_step(prefix_tokens, i, chip_cfg) for i in pts]
        for f in fields:
            total = float(steps[0][f])                     # iteration 1 itself
            for (a, sa), (b, sb) in zip(zip(pts, steps), zip(pts[1:], steps[1:])):
                total += (sa[f] + sb[f]) / 2.0 * (b - a)   # iterations a+1 .. b, linear between samples
            out[f] = total
        out.update(method=f"sampled({len(pts)})", first=steps[0], last=steps[-1])
        return out


def model_from_neusim(neusim_home: Path | str, name: str = "llama3-8b") -> dict:
    return json.load(open(Path(neusim_home) / "configs" / "models" / f"{name}.json"))

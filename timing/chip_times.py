"""Recompute the chip times in data/calls.csv.gz from NeuSim and compare them with the file.

    git clone https://github.com/platformxlab/NeuSim && git -C NeuSim checkout 72056f1e173538a64ff36fa987c1eb1112a670d7
    pip install -r NeuSim/requirements.txt        # or the packages NeuSim's README lists
    python3 timing/chip_times.py --neusim NeuSim

The experiment itself does not need NeuSim: the times are stored in the data file. This script
shows where they come from and checks them.

For every call the file holds three times on NeuSim's TPU v6p preset with a Llama-3 8B model:

    warm_s    process only the new input tokens; the reusable prefix is read from the cache
    cold_s    process the whole input, because the cache was dropped
    decode_s  generate the output tokens

and kv_tokens, the size of the call's cache, input plus output rounded up to blocks of 64 tokens.
The memory left for caches is the chip's HBM minus the model weights minus 8 GiB of workspace.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cost_model import CostModel                                    # noqa: E402
from neusim_backend import GIB, NeuSim, model_from_neusim           # noqa: E402

NEUSIM_COMMIT = "72056f1e173538a64ff36fa987c1eb1112a670d7"
MODEL = "llama3-8b"
CHIP = "configs/chips/tpuv6p.json"
BLOCK = 64
WORKSPACE = 8 * GIB
SEED = 20261129


def chip_times(calls, neusim_home):
    """Times and cache sizes of `calls` (a frame with the three token columns), and the chip facts."""
    chip = json.loads((neusim_home / CHIP).read_text())
    cm = CostModel(NeuSim(neusim_home, model_from_neusim(neusim_home, MODEL)), chip)
    bw = cm.native_bandwidth_GBps
    hbm = chip["hbm_size_GB"] * GIB
    budget = (hbm - cm.weight_bytes - WORKSPACE) // (BLOCK * cm.kv_bytes_per_token) * BLOCK
    inp, out, prefix = (calls[c].to_numpy(dtype=np.int64) for c in
                        ("input_tokens", "output_tokens", "potential_cached_tokens"))
    if (prefix > inp).any() or (prefix < 0).any() or (out < 0).any():
        raise ValueError("invalid prefix or output length")
    new = np.maximum(inp - prefix, 1)
    times = pd.DataFrame({
        "kv_tokens": ((inp + out + BLOCK - 1) // BLOCK) * BLOCK,
        "warm_s": cm.prefill_s(new, inp - new, bw),
        "cold_s": cm.prefill_s(inp, np.zeros_like(inp), bw),
        "decode_s": cm.decode_s(inp, out, bw),
    }, index=calls.index)
    # the table-based model against NeuSim itself, on 12 calls served warm and the same 12 served cold
    samples = np.random.default_rng(SEED).choice(len(calls), 12, replace=False)
    shapes = [(int(new[i]), int(inp[i] - new[i]), max(1, int(out[i]))) for i in samples]
    shapes += [(int(inp[i]), 0, max(1, int(out[i]))) for i in samples]
    hardware = {"preset": "NeuSim TPU v6p", "model": MODEL, "hbm_GiB": hbm / GIB,
                "weights_GiB": cm.weight_bytes / GIB, "workspace_GiB": WORKSPACE / GIB,
                "kv_GiB": budget * cm.kv_bytes_per_token / GIB, "kv_budget_tokens": int(budget),
                "kv_bytes_per_token": cm.kv_bytes_per_token, "bandwidth_GBps": bw, "block_tokens": BLOCK}
    return times, hardware, cm.validate(shapes, [bw])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--neusim", type=Path, required=True, help="a NeuSim checkout at the pinned commit")
    a = ap.parse_args()
    home = a.neusim.resolve()
    commit = subprocess.check_output(["git", "-C", str(home), "rev-parse", "HEAD"], text=True).strip()
    if commit != NEUSIM_COMMIT:
        raise SystemExit(f"expected NeuSim at {NEUSIM_COMMIT}, found {commit}")
    data = HERE.parent / "data"
    calls = pd.read_csv(data / "calls.csv.gz", float_precision="round_trip")
    print(f"Timing {len(calls):,} calls on NeuSim's TPU v6p preset", flush=True)
    worst = 0.0
    recorded_chip = json.loads((data / "chip.json").read_text())
    for split, part in calls.groupby("split", sort=True):       # the file was built one split at a time
        times, hardware, check = chip_times(part, home)
        if hardware != recorded_chip:
            raise SystemExit("the chip facts differ from data/chip.json")
        for column in times:
            scale = np.maximum(np.abs(part[column].to_numpy(dtype=float)), 1e-12)
            error = float(np.max(np.abs(times[column].to_numpy(dtype=float) - part[column].to_numpy(dtype=float)) / scale))
            worst = max(worst, error)
            print(f"{split:12s} {column:10s} largest relative difference from the file: {error:.2e}")
        print(f"{split:12s} against NeuSim itself on {check['n']} sampled calls: "
              f"median {100 * check['total']['median']:.2f} %, largest {100 * check['total']['max']:.2f} % of the call's time")
    print(json.dumps(recorded_chip, indent=2))
    if worst > 1e-9:
        raise SystemExit("the recomputed times differ from data/calls.csv.gz")
    print("data/calls.csv.gz and data/chip.json reproduce.")


if __name__ == "__main__":
    main()

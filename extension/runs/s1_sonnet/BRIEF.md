# Eviction policy author brief

Write a deterministic Python function `keep_priority(f)` that scores one idle stream's KV cache when the accelerator needs space. The replay evicts the lowest score, breaking ties by oldest access, until the active call fits. Your objective is to minimize the mean accelerator seconds per call (prefill plus decode, as simulated) across eight development groups. Each group runs 24 complete coding-agent sessions on the same chip. The cache starts empty. The server processes calls one at a time in FIFO order and pins the active call.

The replay supplies these observations for the candidate resident.

| Field | What the server knows when choosing a victim |
|---|---|
| `tokens` | Resident KV footprint, rounded up to 64 tokens |
| `age_s` | Seconds since the last call on this stream completed |
| `age_calls` | Number of positions since the stream's last call in the global service order |
| `calls` | Completed calls on this stream, including its latest call |
| `previous_gap_s` | At its last call, elapsed seconds from the preceding completion to service start, or zero for a first call |
| `previous_gap_calls` | At its last call, difference in global service positions from its preceding call, or zero for a first call |
| `reuse_fraction` | The last call's potential reusable prefix divided by its block-rounded footprint |
| `is_subagent` | Whether the resident belongs to a delegated agent |

Use up to eight distinct candidate submissions. Save each source once as `extension/runs/s1_sonnet/candidates/NN_name.py`. Each should return a finite number using just the fields above, numeric constants and ordinary Python arithmetic or math. Keep the function pure. Submit each to the development replay with `python3 extension/timed.py --run-dir extension/runs/s1_sonnet try extension/runs/s1_sonnet/candidates/NN_name.py`. Use only this brief and the command's development feedback. Keep notes on why you changed each version in `extension/runs/s1_sonnet/AUTHOR_NOTES.md`. The evaluator freezes the submitted source with the lowest development seconds per call, breaking ties by filename. A separate evaluator later measures this frozen program on disjoint session groups.

Do not read, list or search any other file in the repository, including the tool's source code and any results, and do not run any other command. Work on your own; do not ask questions. When you are done, reply with one line: the file name of the candidate you consider best and its development score.

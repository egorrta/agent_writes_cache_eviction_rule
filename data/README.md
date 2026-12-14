# Data

## calls.csv.gz

One row per model call: 97,516 calls of 384 recorded coding-agent sessions (192 development, 192 held-out).
Rows are in replay order within each group.

| Column | Meaning |
|---|---|
| `split`, `group`, `slot` | `development` or `heldout`; the group of 24 sessions that share a chip; the session's place in the group |
| `root_id` | The session: one recorded run of a coding agent, with all its sub-agents |
| `stream_id`, `stream` | The stream inside the session (`main` or one sub-agent run) and a number for it. One cache per stream |
| `request_id`, `trace_row` | The call's id and its row in the normalized trace (used only to order simultaneous calls) |
| `arrival_s` | When the call was sent, in seconds from the first call of its session |
| `input_tokens`, `output_tokens` | Tokens the call reads and writes |
| `potential_cached_tokens` | The reusable prefix: input tokens that the previous call of the same stream had already sent |
| `is_subagent` | Whether the stream belongs to a sub-agent |
| `kv_tokens` | Size of the call's cache: input plus output, rounded up to blocks of 64 tokens |
| `warm_s` | Chip seconds to process the input when the cache is in memory (only the new tokens are processed) |
| `cold_s` | Chip seconds to process the input when the cache was dropped (the whole input is processed) |
| `decode_s` | Chip seconds to write the output |

Stream ids, arrival times, token counts and the sub-agent flag come from the trace. The last four columns are computed for one chip and one model;
`timing/chip_times.py` recomputes them from NeuSim and checks them against this file.

The reusable prefix is read from the trace itself. The trace gives every call the hash ids of its input, one id per block
of 64 tokens. The prefix is 64 times the number of leading ids that the call shares with the previous finished call
of the same stream and model. For 34 calls with a prefix of a few hundred tokens, `warm_s` is up to 0.15 % above `cold_s`,
because the input is processed in pieces of 8,192 tokens and the pieces fall differently.

## sessions.csv

All 393 sessions of the trace (98,827 calls): their split, group and slot, their number of calls,
streams and sub-agent calls, and `anchored_in_development`.

The 69 anchored sessions had been looked at one by one in earlier analyses of this trace (as examples in figures and as
the workload of a chip study), so they were placed in development. The other sessions were assigned by a salted SHA-256
hash of their id: `workload.partition` rebuilds the assignment from this file, and the tests compare it with the
digest recorded when the rule was frozen. Nine sessions are unused, so that every group has exactly 24.

## chip.json

The chip as the replay sees it: 171 GiB (1,400,832 tokens) for caches on NeuSim's TPU v6p preset with a Llama-3 8B model.

## Source and license

Derived from [semianalysisai/cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126),
revision `23f152f6f0f9399a85901b89a6458def0ef16729`, published by SemiAnalysis under the Apache License 2.0.
Changes made: the trace was reduced to the per-call fields above (no prompt content or hash ids are included),
the reusable prefix, the split and the chip times were added, and the 1,311 calls of the nine unused sessions were left out.

# An agent writes the eviction policy

On **192 held-out coding sessions** (39,804 calls in 8 groups), the frozen rule recomputed **780,259,648 prefix tokens**. Against the best of LRU, largest-first and GreedyDual-Size (Least recently used), the agent **recomputed 31,101,888 fewer tokens (3.83% fewer)**.

All policies shared the same NeuSim TPU v6p configuration, with 171.0 GiB available for KV state (1,400,832 tokens). Sessions in a group start together, retain their recorded call offsets, and share one chip that serves calls in arrival order. A recomputed token is part of a prefix the trace identifies as reusable, lost because the stream's saved state was evicted or expired.

## Held-out results

| Policy | Recomputed tokens | Share of reusable tokens lost | Calls losing reuse | Mean prefill (ms/call) | Mean service (ms/call) |
|---|---:|---:|---:|---:|---:|
| Agent-written rule | 780,259,648 | 8.35% | 3,293 | 3,190.2 | 11,780.2 |
| Least recently used | 811,361,536 | 8.68% | 3,069 | 3,378.4 | 11,968.4 |
| Largest context first | 3,102,366,272 | 33.18% | 11,064 | 9,351.2 | 17,941.2 |
| GreedyDual-Size | 853,695,360 | 9.13% | 4,465 | 3,150.6 | 11,740.6 |
| 5-minute expiry + LRU | 1,063,405,504 | 11.37% | 3,660 | 4,361.0 | 12,951.0 |
| Rebuild cost and age | 826,296,384 | 8.84% | 3,544 | 3,330.5 | 11,920.5 |
| Farthest next reuse | 536,400,960 | 5.74% | 1,811 | 2,705.9 | 11,295.9 |

**GreedyDual-Size** had the lowest mean modeled service time among the online rules (11.741 s per call). The agent averaged 11.780 s and LRU averaged 11.968 s.

The agent rebuilt an average of 236,945 prefix tokens per affected call, compared with 264,373 under LRU. The number of misses alone gives each lost prefix equal weight.

Totals pool all held-out calls. Mean prefill divides total simulated input-processing seconds by the number of calls. Mean service includes output generation as well. Actual user wait also depends on queueing, tool execution and other unmodeled overhead. Farthest next reuse sees future requests. With variable snapshot sizes and rebuild costs, it can miss the minimum possible recomputation.

![Held-out token totals and paired group differences](heldout_recomputation.png)

## Variation across session groups

Compared with Least recently used, the agent recomputed fewer tokens in **5** of 8 groups, tied in **0**, and recomputed more in **3**. Per 1,000 input tokens, its median saving across groups was **2.57** (range -1.35 to 16.58). Negative savings mean the agent rebuilt more. The median weights each group equally. The headline counts every token.

## One held-out request

Request `68309c98b493f2ec4584da82f72709bc4f4e:32` in `heldout_03` contained 146,944 input tokens, including 137,984 reusable tokens. LRU reused 137,984 tokens and spent 0.719 s on prefill. The agent's rule reused 0 tokens and spent 6.739 s. Its modeled prefill was **6.021 s longer**. This call was closest to the median absolute prefill difference among held-out calls with different hits.

## Policy and data

The frozen candidate was `04_recent_frequency.py`, with 835,486,784 recomputed tokens in development. The split assigned 192 roots to development and 192 to evaluation, with 9 unused. The frozen policy's SHA-256 digest is `1bab7a42bfbad6171b6a2e1f295430afa0be2cb5b3b0b15600725617bab5fcb0`. [Frozen Python source](../frozen/policy.py) · [Session assignments](../data/sessions.csv)

The score table contains one row per group and policy. To reproduce the headline, filter to `split == heldout`, sum `recomputed_tokens` by policy, and compare the agent with the smallest of the LRU, largest-first and GreedyDual-Size totals. [Group scores](scores.csv) · [Run metadata](run.json)

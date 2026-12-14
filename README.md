# An Agent Writes the Cache Eviction Rule

A coding agent was given one Python function to write, one score to look at, and eight submissions.
The function decides whose cache is dropped when the memory of a chip that serves coding agents is full.
The best submission was frozen and tested once on 192 recorded sessions the agent had never seen.

On those sessions the agent's rule recomputes 3.8 % fewer tokens than least recently used (LRU).

![Tokens recomputed by each rule on the held-out sessions](figures/heldout.png)

## How it works

- **Replay.** 24 recorded coding-agent sessions share one simulated chip. Each agent's cache stays in memory until
  it is dropped. A call whose cache was dropped has to process its whole input again.
- **Rule.** `keep_priority(f)` gives an idle cache a score from what a server can see: its size, its age and how
  often its agent has been calling. When memory is full, the cache with the lowest score is dropped.
- **Protocol.** `try` replays a submitted rule on 192 development sessions and returns the recomputed tokens.
  After up to eight submissions, `freeze` picks the best one and `score` replays it, next to six known rules,
  on 192 held-out sessions.

The rule the agent arrived at:

```python
def keep_priority(f):
    recent_gap = f.previous_gap_calls if f.calls > 1 else 24.0
    frequency = 1.0 / (6.0 + recent_gap) ** 0.5
    return f.tokens ** 0.5 * frequency / (4.0 + f.age_calls)
```

## Run it

Python 3.10 or newer.

```sh
pip install -r requirements.txt
python3 experiment.py verify     # replays the agent's eight submissions
python3 experiment.py score      # the held-out test, writes results/
python3 -m pytest -q tests
```

## Layout

| Path | Content |
|---|---|
| `replay.py` | The one-chip replay and the known rules |
| `experiment.py`, `workload.py` | The protocol and the split into development and held-out sessions |
| `AUTHOR_BRIEF.md`, `candidates/`, `trials/`, `frozen/` | What the agent was told, its submissions and scores, the frozen rule |
| `results/` | The held-out test |
| `extension/` | Repeats: 50 regroupings of the sessions, and the rule written again by other agents |
| `data/`, `timing/` | The recorded calls with their chip times, and how the times were computed |

## Credits

Final project of Egor Glukhov for [ECE 6950, AI Agents for Systems Engineering](https://abdelfattah-class.github.io/ece6950_adrs/) (Cornell University, fall 2026).
The sessions come from the public trace [semianalysisai/cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) (Apache-2.0),
and the chip times from the [NeuSim](https://github.com/platformxlab/NeuSim) simulator (Apache-2.0).

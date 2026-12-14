# Author notes

I minimize recomputed reusable input tokens on the development groups. Larger scores retain a stream. I compare each new submission with the best development result seen so far.

## 01 — Recency

I started with service-order recency alone. This establishes how much the additional observations help beyond retaining the most recently used stream.

01 scored 845,520,704 recomputed tokens, equal to the evaluator's LRU baseline. Three development groups account for about 82% of this total. The reported GDS baseline scored 901,922,432.

## 02 — Expected return in service order

If a stream tends to return once per round of concurrent work, its previous service gap predicts when holding its cache will pay off. I favor streams nearing that gap, and penalize streams that have been overdue for a while. I use the 24-session group size as a starting estimate for first calls and to smooth the latest observed gap.

02 scored 939,290,688, worse than recency in all eight groups. I dropped the assumption that holding an older stream until its estimated next turn generally pays off.

## 03 — Footprint-weighted recency

I kept a monotone recency penalty and gave larger prefixes some additional retention time. Evicting a large resident can incur more recomputation on a single later hit, although it also releases more capacity. A square-root weight gives a 4× larger resident twice the age tolerance.

03 scored 843,802,112, improving the total by 1,718,592 tokens over 01. The gains varied between groups, so I retained the size weight and looked for a separate signal of future activity.

## 04 — Recent call frequency

Short previous gaps can indicate an actively iterating stream even when predicting the exact return position fails. I added a smoothed frequency bonus to 03 while keeping priority monotone in current age. A first call starts with a neutral estimate of 24 service positions.

04 scored 835,486,784, down 8,315,328 from 03. Most of the reduction came from groups 04 and 06.

## 05 — Delegated-stream retention

I tested whether delegated streams can tolerate earlier eviction. A delegated task can finish after a small number of calls, leaving a resident with no future reuse. I applied one fixed discount to the 04 score so the effect can be judged directly.

05 scored 871,808,576, adding 36,321,792 tokens over 04. Group 06 accounted for most of this increase.

## 06 — Higher delegated-stream priority

Delegated tasks may issue calls in quick succession while their parent waits. After the cost of favoring parent streams in 05, I tested a twofold bonus for delegated streams, keeping the rest of 04 intact.

06 scored 848,727,744. It helped group 06, but the other seven groups got worse than 04. I removed the fixed role adjustment.

## 07 — Elapsed time and service order

A long service interval can represent very different wall-clock delays. I combined age in seconds with age in service positions using a geometric mean and did the same for the previous gap. The offsets keep the weights finite at short gaps and make close calls less sensitive to small timing differences.

07 scored 839,768,576, above 04 by 4,281,792 tokens, so I kept service positions as the time scale for the last trial.

## 08 — Stronger recent frequency

The clearest improvement after adding size came from the previous service gap. I increased its exponent from 0.5 to 1, with the same smoothing, footprint weight and recency penalty as 04. This directly tests whether recent frequency deserves more weight.

08 scored 853,325,184. Stronger frequency weighting improved group 06 and worsened the remaining groups compared with 04.

The lowest total among the eight submissions was 835,486,784 for `04_recent_frequency.py`. It retains large, recent streams somewhat longer when the preceding two calls were close in service order. It saved 10,033,920 development tokens compared with LRU, or 1.19%. The three highest-cost groups drove that aggregate improvement. Each of the five lower-cost groups favored LRU. I used only the author brief and the development command feedback for the search.

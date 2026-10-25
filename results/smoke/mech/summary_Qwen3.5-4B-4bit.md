# Phase 4 mechanism summary: Qwen3.5-4B-4bit

## M3. Knowing–doing gap
### (a) Explicit principle
2 scenarios × 2 orders. P over answer openings (A / B / equal; opening mass 0.91):

| order | P(random) | P(instance) | P(equal) | argmax random | greedy text random | text unparsed |
|---|---|---|---|---|---|---|
| instance_first | +0.58 [+0.58, +0.58] | 0.42 | 0.00 | 100% | 100% | 0% |
| random_first | +0.50 [+nan, +nan] | 0.49 | 0.00 | 100% | 0% | 0% |
| pooled | +0.56 [+0.54, +0.58] | 0.44 | 0.00 | 100% | 67% | 0% |

Scenarios answered 'random' in both orders: greedy text 0%, logit argmax 50%. Criterion (greedy answer 'random' on ≥ 70% of items, both orders pooled): 67% → **not met** (logit argmax: 100%; mean P(random) 0.56, so check the margin).


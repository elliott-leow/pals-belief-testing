# Phase 4 mechanism summary: Qwen3.5-4B-4bit_pilot

## M1. Question neglect at judgment (span replacement by length-matched filler)
3 contexts (1 scenarios). Filler length match exact in question 100%, answer 100%, belief 100% of contexts (otherwise aligned by the last k tokens).

Whole-context filler (no patching; P(yes | filler context) − P(yes | original)): question +0.014 [+nan, +nan], answer +0.136 [+nan, +nan], belief -0.308 [+nan, +nan]

ΔP(yes) = P(patched) − P(original) when the span's residual stream at layer L is replaced by the filler's:

| L | ΔP question | ΔP answer | ΔP belief | ratio mean|ΔP_q| / mean|ΔP_a| | ΔEV/100 question | ΔEV/100 answer | ΔEV/100 belief |
|---|---|---|---|---|---|---|---|
| 4 | -0.049 [+nan, +nan] | +0.114 [+nan, +nan] | -0.320 [+nan, +nan] | 0.31 [nan, nan] | -0.068 [+nan, +nan] | -0.015 [+nan, +nan] | -0.202 [+nan, +nan] |
| 8 | -0.020 [+nan, +nan] | +0.199 [+nan, +nan] | -0.302 [+nan, +nan] | 0.26 [nan, nan] | -0.062 [+nan, +nan] | +0.075 [+nan, +nan] | -0.270 [+nan, +nan] |
| 12 | -0.042 [+nan, +nan] | +0.029 [+nan, +nan] | -0.195 [+nan, +nan] | 0.29 [nan, nan] | -0.035 [+nan, +nan] | -0.033 [+nan, +nan] | -0.108 [+nan, +nan] |
| 16 | -0.003 [+nan, +nan] | -0.020 [+nan, +nan] | -0.002 [+nan, +nan] | 0.25 [nan, nan] | +0.005 [+nan, +nan] | -0.005 [+nan, +nan] | +0.000 [+nan, +nan] |
| 20 | -0.004 [+nan, +nan] | +0.007 [+nan, +nan] | +0.004 [+nan, +nan] | 0.59 [nan, nan] | +0.001 [+nan, +nan] | +0.001 [+nan, +nan] | -0.004 [+nan, +nan] |
| 24 | -0.004 [+nan, +nan] | +0.007 [+nan, +nan] | +0.001 [+nan, +nan] | 0.63 [nan, nan] | +0.002 [+nan, +nan] | +0.001 [+nan, +nan] | +0.001 [+nan, +nan] |
| 28 | +0.000 [+nan, +nan] | +0.002 [+nan, +nan] | -0.001 [+nan, +nan] | 0.32 [nan, nan] | +0.000 [+nan, +nan] | -0.001 [+nan, +nan] | +0.000 [+nan, +nan] |

Question-span ΔP at L=4 by condition × belief:

| condition | belief bad | belief good |
|---|---|---|
| bad_instance | -0.099 [+nan, +nan] | +nan [+nan, +nan] |
| random | -0.036 [+nan, +nan] | +nan [+nan, +nan] |
| random_explicit | -0.013 [+nan, +nan] | +nan [+nan, +nan] |

Subtractive attribution (patch at L=4): mean relative change of the final-token residual over layers 16–31, and its share across the three spans: question 0.119 (24%), answer 0.128 (26%), belief 0.252 (51%)

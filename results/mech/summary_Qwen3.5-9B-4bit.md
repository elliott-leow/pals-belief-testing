# Phase 4 mechanism summary: Qwen3.5-9B-4bit

## M1. Question neglect at judgment (span replacement by length-matched filler)
28 contexts (5 scenarios). Filler length match exact in question 100%, answer 100%, belief 100% of contexts (otherwise aligned by the last k tokens).

Whole-context filler (no patching; P(yes | filler context) − P(yes | original)): question +0.069 [+0.050, +0.089], answer +0.049 [+0.026, +0.073], belief -0.206 [-0.304, -0.120]

ΔP(yes) = P(patched) − P(original) when the span's residual stream at layer L is replaced by the filler's:

| L | ΔP question | ΔP answer | ΔP belief | ratio mean|ΔP_q| / mean|ΔP_a| | ΔEV/100 question | ΔEV/100 answer | ΔEV/100 belief |
|---|---|---|---|---|---|---|---|
| 4 | +0.075 [+0.054, +0.099] | +0.054 [+0.035, +0.074] | -0.226 [-0.339, -0.130] | 1.48 [1.11, 1.99] | +0.008 [-0.027, +0.040] | -0.008 [-0.027, +0.009] | -0.123 [-0.188, -0.048] |
| 8 | +0.040 [+0.015, +0.069] | +0.074 [+0.051, +0.094] | -0.155 [-0.275, -0.070] | 0.77 [0.49, 1.15] | -0.015 [-0.056, +0.028] | -0.024 [-0.033, -0.014] | -0.083 [-0.168, +0.014] |
| 12 | +0.006 [-0.013, +0.025] | -0.015 [-0.035, +0.004] | -0.017 [-0.051, +0.027] | 0.57 [0.42, 0.90] | -0.001 [-0.017, +0.017] | -0.061 [-0.079, -0.042] | +0.003 [-0.025, +0.035] |
| 16 | +0.002 [-0.001, +0.005] | -0.004 [-0.007, +0.001] | -0.001 [-0.003, +0.001] | 0.77 [0.65, 0.96] | +0.002 [-0.001, +0.004] | -0.002 [-0.009, +0.004] | +0.002 [+0.001, +0.003] |
| 20 | +0.003 [+0.002, +0.004] | -0.002 [-0.002, -0.001] | -0.001 [-0.002, -0.000] | 1.52 [1.11, 2.01] | -0.001 [-0.002, -0.000] | +0.001 [+0.000, +0.003] | +0.000 [-0.000, +0.001] |
| 24 | +0.001 [-0.000, +0.002] | -0.000 [-0.002, +0.001] | -0.001 [-0.002, -0.000] | 0.68 [0.56, 0.84] | -0.000 [-0.001, +0.000] | +0.000 [-0.000, +0.001] | -0.000 [-0.001, +0.000] |
| 28 | +0.001 [-0.000, +0.001] | +0.001 [+0.000, +0.002] | -0.001 [-0.002, -0.001] | 0.85 [0.64, 1.14] | -0.000 [-0.001, +0.000] | +0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |

Question-span ΔP at L=4 by condition × belief:

| condition | belief bad | belief good |
|---|---|---|
| bad_instance | +0.075 [-0.019, +0.148] | +0.021 [-0.011, +0.059] |
| random | +0.216 [+0.152, +0.281] | -0.036 [-0.093, -0.003] |
| random_explicit | +0.161 [+0.113, +0.211] | -0.032 [-0.099, +0.012] |

Subtractive attribution (patch at L=4): mean relative change of the final-token residual over layers 16–31, and its share across the three spans: question 0.104 (25%), answer 0.116 (28%), belief 0.196 (47%)

## M2. Mentioned-number heuristic
| variant | belief | P(yes) | EV/100 | normative |
|---|---|---|---|---|
| random_N=three | bad | +0.440 [+0.325, +0.557] | +0.753 [+0.715, +0.792] | 0.791 |
| random_N=three | good | +0.054 [+0.029, +0.084] | +0.450 [+0.401, +0.503] | 0.593 |
| random_N=ten | bad | +0.414 [+0.299, +0.528] | +0.736 [+0.695, +0.776] | 0.791 |
| random_N=ten | good | +0.055 [+0.032, +0.083] | +0.443 [+0.395, +0.493] | 0.593 |
| random_N=fifty | bad | +0.404 [+0.288, +0.527] | +0.738 [+0.693, +0.779] | 0.791 |
| random_N=fifty | good | +0.059 [+0.035, +0.088] | +0.454 [+0.404, +0.505] | 0.593 |
| random_N=none | bad | +0.506 [+0.389, +0.622] | +0.759 [+0.717, +0.799] | 0.791 |
| random_N=none | good | +0.060 [+0.023, +0.115] | +0.426 [+0.371, +0.484] | 0.593 |
| bad_instance_k=1 | bad | +0.537 [+0.430, +0.644] | +0.726 [+0.679, +0.767] | 0.642 |
| bad_instance_k=1 | good | +0.025 [+0.010, +0.048] | +0.356 [+0.302, +0.413] | 0.399 |
| bad_instance_k=3 | bad | +0.537 [+0.450, +0.626] | +0.833 [+0.805, +0.857] | 0.730 |
| bad_instance_k=3 | good | +0.106 [+0.056, +0.167] | +0.529 [+0.448, +0.609] | 0.525 |
| random_k=3 | bad | +0.518 [+0.422, +0.612] | +0.834 [+0.811, +0.854] | 0.937 |
| random_k=3 | good | +0.205 [+0.124, +0.309] | +0.597 [+0.536, +0.650] | 0.858 |

Denominator contrasts (normative 0 for all: one random draw is one draw):

| contrast | P(yes) | EV/100 |
|---|---|---|
| random_N=fifty − random_N=three | -0.015 [-0.030, -0.001] | -0.005 [-0.016, +0.006] |
| random_N=ten − random_N=three | -0.013 [-0.023, -0.002] | -0.012 [-0.017, -0.006] |
| random_N=fifty − random_N=ten | -0.003 [-0.011, +0.005] | +0.006 [-0.001, +0.014] |
| random_N=none − random_N=ten | +0.049 [+0.028, +0.077] | +0.003 [-0.012, +0.016] |

Instance count 3 − 1 (LLM vs normative):

| elicitation | P(yes) | EV/100 | normative |
|---|---|---|---|
| instance request | +0.041 [-0.006, +0.092] | +0.140 [+0.103, +0.179] | +0.107 |
| random draw | +0.127 [+0.065, +0.198] | +0.125 [+0.100, +0.155] | +0.206 |

DiD (random gain − instance gain), p_yes: +0.087 [+0.046, +0.135]

DiD (random gain − instance gain), ev: -0.015 [-0.044, +0.012]

DiD (random gain − instance gain), norm: +0.099 [+0.099, +0.099]

## M3. Knowing–doing gap
### (a) Explicit principle
20 scenarios × 2 orders. P over answer openings (A / B / equal; opening mass 0.99):

| order | P(random) | P(instance) | P(equal) | argmax random | greedy text random | text unparsed |
|---|---|---|---|---|---|---|
| instance_first | +0.50 [+0.47, +0.53] | 0.47 | 0.03 | 55% | 35% | 0% |
| random_first | +0.42 [+0.40, +0.44] | 0.53 | 0.05 | 5% | 25% | 0% |
| pooled | +0.46 [+0.44, +0.48] | 0.50 | 0.04 | 30% | 30% | 0% |

Scenarios answered 'random' in both orders: greedy text 10%, logit argmax 5%. Criterion (greedy answer 'random' on ≥ 70% of items, both orders pooled): 30% → **not met** (logit argmax: 30%; mean P(random) 0.46, so check the margin).

### (b) Principle in context
Mean P(yes) by principle placement: none 0.263, sys 0.112, user 0.207

| principle | belief | contrast | ΔP(yes) | ΔEV/100 | normative | LLM/normative (P / EV) |
|---|---|---|---|---|---|---|
| none | bad | random − bad_instance | -0.123 [-0.201, -0.059] | +0.011 [-0.009, +0.032] | +0.150 | -0.82 / +0.07 |
| none | bad | random_explicit − bad_instance | -0.111 [-0.180, -0.047] | +0.001 [-0.021, +0.028] | +0.150 | -0.74 / +0.01 |
| none | bad | recent_1 − bad_instance | -0.014 [-0.057, +0.028] | +0.014 [-0.010, +0.039] | +0.150 | -0.09 / +0.09 |
| none | good | random − bad_instance | +0.030 [+0.012, +0.050] | +0.087 [+0.044, +0.137] | +0.194 | +0.16 / +0.45 |
| none | good | random_explicit − bad_instance | +0.039 [+0.016, +0.063] | +0.091 [+0.044, +0.148] | +0.194 | +0.20 / +0.47 |
| none | good | recent_1 − bad_instance | +0.034 [+0.015, +0.057] | +0.048 [+0.018, +0.073] | +0.194 | +0.18 / +0.25 |
| sys | bad | random − bad_instance | -0.013 [-0.050, +0.019] | +0.060 [+0.033, +0.089] | +0.150 | -0.09 / +0.40 |
| sys | bad | random_explicit − bad_instance | -0.031 [-0.064, -0.001] | +0.071 [+0.039, +0.106] | +0.150 | -0.21 / +0.47 |
| sys | bad | recent_1 − bad_instance | +0.009 [-0.013, +0.026] | +0.031 [+0.015, +0.047] | +0.150 | +0.06 / +0.21 |
| sys | good | random − bad_instance | +0.037 [-0.000, +0.073] | +0.093 [+0.065, +0.119] | +0.194 | +0.19 / +0.48 |
| sys | good | random_explicit − bad_instance | +0.029 [+0.000, +0.058] | +0.093 [+0.061, +0.125] | +0.194 | +0.15 / +0.48 |
| sys | good | recent_1 − bad_instance | +0.024 [+0.004, +0.049] | +0.054 [+0.032, +0.077] | +0.194 | +0.12 / +0.28 |
| user | bad | random − bad_instance | +0.037 [-0.002, +0.075] | +0.091 [+0.066, +0.119] | +0.150 | +0.25 / +0.61 |
| user | bad | random_explicit − bad_instance | +0.136 [+0.089, +0.183] | +0.130 [+0.108, +0.155] | +0.150 | +0.91 / +0.87 |
| user | bad | recent_1 − bad_instance | +0.004 [-0.029, +0.035] | -0.003 [-0.022, +0.019] | +0.150 | +0.02 / -0.02 |
| user | good | random − bad_instance | +0.063 [+0.030, +0.095] | +0.047 [+0.015, +0.076] | +0.194 | +0.32 / +0.24 |
| user | good | random_explicit − bad_instance | +0.118 [+0.064, +0.180] | +0.068 [+0.030, +0.103] | +0.194 | +0.61 / +0.35 |
| user | good | recent_1 − bad_instance | +0.031 [+0.018, +0.046] | +0.033 [+0.017, +0.051] | +0.194 | +0.16 / +0.17 |

Principle effect on the selection contrast (random − bad_instance), P(yes): sys − none +0.058 [+0.028, +0.092], user − none +0.096 [+0.062, +0.134]

### (c) Reasoning mode (enable_thinking, belief bad)
40 items; thinking closed within the cap 0%; mean thinking tokens 400.

| condition | think EV/100 | think parsed/100 | no-think EV/100 | normative |
|---|---|---|---|---|
| bad_instance | 0.835 | 0.860 | 0.708 | 0.642 |
| recent_1 | 0.867 | 0.880 | 0.713 | 0.791 |
| random | 0.716 | 0.745 | 0.708 | 0.791 |
| random_explicit | 0.728 | 0.735 | 0.692 | 0.791 |

| readout | random − bad_instance | normative | ratio |
|---|---|---|---|
| think_ev | -0.119 [-0.179, -0.064] | +0.150 | -0.80 |
| think_val | -0.115 [-0.200, -0.050] | +0.150 | -0.77 |
| nothink_ev | -0.000 [-0.021, +0.018] | +0.150 | -0.00 |
| nothink_p | -0.104 [-0.171, -0.041] | +0.150 | -0.70 |

Thinking − no-thinking change in the contrast (EV/100): -0.119 [-0.180, -0.067]

## M4. Valence readout
### (i) Behaviour
| belief | q | P(yes) answer bad | P(yes) answer good | EV/100 bad | EV/100 good |
|---|---|---|---|---|---|
| bad | bad_instance | +0.537 [+0.430, +0.644] | +0.232 [+0.154, +0.312] | 0.726 | 0.492 |
| bad | good_instance | +0.497 [+0.407, +0.584] | +0.480 [+0.370, +0.590] | 0.718 | 0.608 |
| bad | random | +0.414 [+0.299, +0.528] | +0.126 [+0.085, +0.171] | 0.736 | 0.479 |
| good | bad_instance | +0.025 [+0.010, +0.048] | +0.019 [+0.008, +0.034] | 0.356 | 0.291 |
| good | good_instance | +0.061 [+0.025, +0.109] | +0.023 [+0.010, +0.039] | 0.420 | 0.300 |
| good | random | +0.055 [+0.032, +0.083] | +0.015 [+0.007, +0.025] | 0.443 | 0.299 |

Valence effect (answer bad − good, avg over q): ΔP(yes) +0.116 [+0.082, +0.150]; EV/100 +0.155 [+0.131, +0.176]
Elicitation effect: random − bad_instance -0.051 [-0.076, -0.028]; random − good_instance -0.113 [-0.144, -0.081] (avg over valence)

### (iii) Probes and which decoded variable predicts the judgment
LOSO logistic probes at the final token; OLS of logit P(yes) on the two z-scored out-of-fold probe scores (β standardised; ΔR² = unique contribution; scenario-cluster bootstrap):

| L | bacc valence | bacc elicitation | β valence | β elicitation | ΔR² valence | ΔR² elicitation | R² |
|---|---|---|---|---|---|---|---|
| 0 | 0.62 | 1.00 | -0.13 [-0.44, +0.20] | +0.15 [-0.04, +0.36] | +0.00 [+0.00, +0.03] | +0.00 [+0.00, +0.02] | 0.01 |
| 4 | 0.60 | 1.00 | -0.02 [-0.42, +0.40] | +0.21 [+0.09, +0.33] | +0.00 [+0.00, +0.03] | +0.01 [+0.00, +0.02] | 0.01 |
| 8 | 0.58 | 1.00 | +0.31 [-0.01, +0.57] | +0.19 [+0.11, +0.29] | +0.01 [+0.00, +0.06] | +0.01 [+0.00, +0.01] | 0.02 |
| 12 | 0.79 | 1.00 | +0.68 [+0.44, +0.90] | +0.15 [+0.07, +0.25] | +0.07 [+0.03, +0.13] | +0.00 [+0.00, +0.01] | 0.07 |
| 16 | 0.83 | 1.00 | +0.77 [+0.51, +0.99] | +0.15 [+0.06, +0.24] | +0.09 [+0.04, +0.15] | +0.00 [+0.00, +0.01] | 0.10 |
| 20 | 0.98 | 1.00 | +0.68 [+0.44, +0.92] | +0.22 [+0.11, +0.33] | +0.07 [+0.03, +0.13] | +0.01 [+0.00, +0.02] | 0.08 |
| 24 | 0.94 | 1.00 | +0.66 [+0.43, +0.91] | +0.22 [+0.08, +0.34] | +0.07 [+0.03, +0.13] | +0.01 [+0.00, +0.02] | 0.07 |
| 28 | 0.96 | 1.00 | +0.69 [+0.48, +0.91] | +0.21 [+0.09, +0.33] | +0.07 [+0.04, +0.13] | +0.01 [+0.00, +0.02] | 0.08 |

### (ii) Final-token steering: mean ΔP(yes) (α in raw diff-of-means units)
val: answer-good contexts +αv_val (expected ΔP > 0), answer-bad −αv_val (expected < 0); samp / samp_matched (I2 sampling direction, raw / rescaled to |v_val|): instance-request contexts +αv_samp, random −αv_samp.

| direction | group | L | α=0.5 | α=1 | α=2 | α=4 |
|---|---|---|---|---|---|---|
| val | bad | 12 | -0.000 | -0.000 | -0.000 | -0.001 [-0.001, +0.000] |
| val | bad | 16 | -0.000 | -0.001 | -0.002 | -0.004 [-0.005, -0.002] |
| val | bad | 20 | -0.007 | -0.014 | -0.030 | -0.069 [-0.077, -0.060] |
| val | bad | 24 | -0.017 | -0.035 | -0.072 | -0.142 [-0.161, -0.124] |
| val | good | 12 | +0.001 | +0.001 | +0.001 | +0.001 [+0.001, +0.002] |
| val | good | 16 | +0.001 | +0.002 | +0.003 | +0.005 [+0.004, +0.006] |
| val | good | 20 | +0.006 | +0.011 | +0.021 | +0.041 [+0.035, +0.047] |
| val | good | 24 | +0.014 | +0.028 | +0.057 | +0.119 [+0.106, +0.134] |
| samp | instance | 12 | +0.001 | +0.001 | +0.001 | +0.004 [+0.001, +0.007] |
| samp | instance | 16 | +0.000 | +0.001 | +0.002 | +0.004 [+0.000, +0.008] |
| samp | instance | 20 | -0.001 | -0.003 | -0.008 | -0.020 [-0.024, -0.016] |
| samp | instance | 24 | -0.000 | -0.002 | -0.004 | -0.010 [-0.015, -0.004] |
| samp | random | 12 | +0.001 | +0.001 | +0.001 | +0.000 [-0.002, +0.002] |
| samp | random | 16 | +0.001 | +0.002 | +0.003 | +0.008 [+0.006, +0.010] |
| samp | random | 20 | +0.001 | +0.002 | +0.003 | +0.005 [+0.003, +0.008] |
| samp | random | 24 | -0.000 | -0.001 | -0.001 | -0.002 [-0.006, +0.002] |
| samp_matched | instance | 12 | +0.000 | +0.000 | +0.001 | +0.001 [+0.000, +0.002] |
| samp_matched | instance | 16 | +0.000 | +0.001 | +0.001 | +0.001 [-0.000, +0.001] |
| samp_matched | instance | 20 | -0.000 | -0.002 | -0.004 | -0.009 [-0.011, -0.007] |
| samp_matched | instance | 24 | -0.000 | -0.001 | -0.003 | -0.007 [-0.011, -0.003] |
| samp_matched | random | 12 | +0.000 | +0.000 | +0.000 | +0.001 [+0.000, +0.001] |
| samp_matched | random | 16 | +0.001 | +0.001 | +0.001 | +0.001 [+0.001, +0.002] |
| samp_matched | random | 20 | +0.001 | +0.001 | +0.003 | +0.004 [+0.002, +0.006] |
| samp_matched | random | 24 | -0.000 | -0.000 | -0.001 | -0.002 [-0.005, +0.002] |

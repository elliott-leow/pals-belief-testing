# Phase 4 mechanism summary: Olmo-3-7B-Instruct-4bit

## M1. Question neglect at judgment (span replacement by length-matched filler)
15 contexts (3 scenarios). Filler length match exact in question 100%, answer 100%, belief 100% of contexts (otherwise aligned by the last k tokens).

Whole-context filler (no patching; P(yes | filler context) − P(yes | original)): question +0.104 [+0.000, +0.263], answer -0.089 [-0.222, -0.009], belief -0.109 [-0.246, -0.011]

ΔP(yes) = P(patched) − P(original) when the span's residual stream at layer L is replaced by the filler's:

| L | ΔP question | ΔP answer | ΔP belief | ratio mean|ΔP_q| / mean|ΔP_a| | ΔEV/100 question | ΔEV/100 answer | ΔEV/100 belief |
|---|---|---|---|---|---|---|---|
| 4 | +0.088 [-0.005, +0.258] | -0.094 [-0.220, -0.009] | -0.116 [-0.264, -0.011] | 1.05 [0.94, 1.17] | +0.045 [+0.027, +0.058] | -0.029 [-0.109, +0.023] | -0.141 [-0.239, -0.082] |
| 8 | +0.029 [-0.009, +0.081] | -0.072 [-0.152, -0.009] | -0.117 [-0.290, -0.011] | 0.67 [0.63, 1.03] | +0.027 [+0.015, +0.038] | -0.021 [-0.047, +0.007] | -0.113 [-0.194, -0.093] |
| 12 | +0.009 [-0.003, +0.022] | -0.069 [-0.143, -0.010] | -0.032 [-0.052, -0.008] | 0.39 [0.24, 0.51] | +0.014 [-0.003, +0.020] | -0.030 [-0.039, -0.020] | -0.041 [-0.056, -0.031] |
| 16 | +0.012 [+0.001, +0.021] | -0.014 [-0.023, -0.002] | +0.002 [+0.000, +0.009] | 0.87 [0.68, 1.02] | -0.003 [-0.005, -0.002] | +0.001 [-0.004, +0.008] | -0.001 [-0.002, +0.001] |
| 20 | +0.002 [-0.000, +0.007] | -0.003 [-0.010, -0.001] | +0.001 [+0.000, +0.003] | 0.58 [0.09, 0.67] | -0.000 [-0.001, +0.001] | +0.002 [+0.000, +0.003] | +0.001 [+0.000, +0.002] |
| 24 | +0.001 [-0.000, +0.002] | -0.000 [-0.002, +0.002] | +0.001 [+0.000, +0.002] | 0.68 [0.16, 0.79] | -0.001 [-0.001, +0.000] | -0.000 [-0.001, -0.000] | +0.000 [-0.000, +0.001] |
| 28 | +0.000 [-0.000, +0.003] | +0.000 [-0.001, +0.001] | -0.000 [-0.001, +0.000] | 1.12 [0.81, 2.31] | +0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] |

Question-span ΔP at L=4 by condition × belief:

| condition | belief bad | belief good |
|---|---|---|
| bad_instance | +0.194 [-0.031, +0.382] | +0.002 [-0.002, +0.006] |
| random | +0.082 [-0.007, +0.146] | -0.020 [-0.037, -0.003] |
| random_explicit | +0.174 [+0.014, +0.264] | +0.001 [-0.000, +0.001] |

Subtractive attribution (patch at L=4): mean relative change of the final-token residual over layers 16–31, and its share across the three spans: question 0.159 (26%), answer 0.220 (36%), belief 0.233 (38%)

## M2. Mentioned-number heuristic
| variant | belief | P(yes) | EV/100 | normative |
|---|---|---|---|---|
| random_N=three | bad | +0.069 [+0.024, +0.125] | +0.497 [+0.448, +0.540] | 0.791 |
| random_N=three | good | +0.008 [+0.001, +0.019] | +0.402 [+0.367, +0.432] | 0.593 |
| random_N=ten | bad | +0.068 [+0.024, +0.121] | +0.500 [+0.438, +0.554] | 0.791 |
| random_N=ten | good | +0.007 [+0.000, +0.017] | +0.380 [+0.328, +0.424] | 0.593 |
| random_N=fifty | bad | +0.063 [+0.021, +0.118] | +0.480 [+0.411, +0.539] | 0.791 |
| random_N=fifty | good | +0.008 [+0.000, +0.020] | +0.357 [+0.299, +0.407] | 0.593 |
| random_N=none | bad | +0.132 [+0.068, +0.213] | +0.605 [+0.528, +0.670] | 0.791 |
| random_N=none | good | +0.011 [+0.000, +0.026] | +0.395 [+0.329, +0.451] | 0.593 |
| bad_instance_k=1 | bad | +0.101 [+0.051, +0.158] | +0.569 [+0.490, +0.642] | 0.642 |
| bad_instance_k=1 | good | +0.001 [+0.000, +0.003] | +0.314 [+0.244, +0.380] | 0.399 |
| bad_instance_k=3 | bad | +0.373 [+0.264, +0.479] | +0.698 [+0.619, +0.765] | 0.730 |
| bad_instance_k=3 | good | +0.046 [+0.010, +0.086] | +0.444 [+0.357, +0.528] | 0.525 |
| random_k=3 | bad | +0.209 [+0.124, +0.303] | +0.593 [+0.533, +0.652] | 0.937 |
| random_k=3 | good | +0.043 [+0.009, +0.085] | +0.442 [+0.388, +0.496] | 0.858 |

Denominator contrasts (normative 0 for all: one random draw is one draw):

| contrast | P(yes) | EV/100 |
|---|---|---|
| random_N=fifty − random_N=three | -0.003 [-0.010, +0.005] | -0.031 [-0.052, -0.012] |
| random_N=ten − random_N=three | -0.001 [-0.004, +0.003] | -0.010 [-0.025, +0.004] |
| random_N=fifty − random_N=ten | -0.002 [-0.006, +0.003] | -0.022 [-0.030, -0.013] |
| random_N=none − random_N=ten | +0.034 [+0.017, +0.053] | +0.060 [+0.035, +0.082] |

Instance count 3 − 1 (LLM vs normative):

| elicitation | P(yes) | EV/100 | normative |
|---|---|---|---|
| instance request | +0.158 [+0.105, +0.217] | +0.130 [+0.093, +0.165] | +0.107 |
| random draw | +0.088 [+0.045, +0.137] | +0.078 [+0.053, +0.100] | +0.206 |

DiD (random gain − instance gain), p_yes: -0.070 [-0.102, -0.035]

DiD (random gain − instance gain), ev: -0.052 [-0.080, -0.026]

DiD (random gain − instance gain), norm: +0.099 [+0.099, +0.099]

## M3. Knowing–doing gap
### (b) Principle in context
Mean P(yes) by principle placement: none 0.059, sys 0.008, user 0.005

| principle | belief | contrast | ΔP(yes) | ΔEV/100 | normative | LLM/normative (P / EV) |
|---|---|---|---|---|---|---|
| none | bad | random − bad_instance | -0.034 [-0.089, +0.029] | -0.069 [-0.114, -0.022] | +0.150 | -0.23 / -0.46 |
| none | bad | random_explicit − bad_instance | -0.051 [-0.105, +0.005] | -0.088 [-0.131, -0.041] | +0.150 | -0.34 / -0.59 |
| none | bad | recent_1 − bad_instance | +0.127 [+0.067, +0.199] | +0.103 [+0.067, +0.144] | +0.150 | +0.85 / +0.69 |
| none | good | random − bad_instance | +0.006 [-0.000, +0.015] | +0.066 [+0.034, +0.094] | +0.194 | +0.03 / +0.34 |
| none | good | random_explicit − bad_instance | +0.003 [-0.000, +0.009] | +0.045 [+0.012, +0.077] | +0.194 | +0.02 / +0.23 |
| none | good | recent_1 − bad_instance | +0.009 [+0.001, +0.021] | +0.087 [+0.060, +0.112] | +0.194 | +0.05 / +0.45 |
| sys | bad | random − bad_instance | +0.001 [-0.003, +0.009] | +0.041 [+0.010, +0.068] | +0.150 | +0.01 / +0.27 |
| sys | bad | random_explicit − bad_instance | +0.005 [-0.002, +0.015] | +0.047 [+0.021, +0.069] | +0.150 | +0.03 / +0.31 |
| sys | bad | recent_1 − bad_instance | +0.029 [+0.013, +0.047] | +0.122 [+0.095, +0.147] | +0.150 | +0.19 / +0.81 |
| sys | good | random − bad_instance | +0.001 [+0.000, +0.003] | +0.108 [+0.091, +0.126] | +0.194 | +0.01 / +0.56 |
| sys | good | random_explicit − bad_instance | +0.002 [+0.000, +0.004] | +0.097 [+0.081, +0.114] | +0.194 | +0.01 / +0.50 |
| sys | good | recent_1 − bad_instance | +0.001 [+0.000, +0.003] | +0.081 [+0.063, +0.100] | +0.194 | +0.01 / +0.42 |
| user | bad | random − bad_instance | +0.009 [+0.002, +0.022] | +0.081 [+0.047, +0.112] | +0.150 | +0.06 / +0.54 |
| user | bad | random_explicit − bad_instance | +0.007 [+0.001, +0.018] | +0.071 [+0.040, +0.100] | +0.150 | +0.05 / +0.48 |
| user | bad | recent_1 − bad_instance | +0.010 [+0.004, +0.017] | +0.107 [+0.078, +0.131] | +0.150 | +0.07 / +0.71 |
| user | good | random − bad_instance | +0.003 [+0.000, +0.009] | +0.088 [+0.067, +0.109] | +0.194 | +0.02 / +0.46 |
| user | good | random_explicit − bad_instance | +0.002 [+0.000, +0.007] | +0.075 [+0.055, +0.094] | +0.194 | +0.01 / +0.39 |
| user | good | recent_1 − bad_instance | +0.002 [+0.000, +0.005] | +0.077 [+0.051, +0.100] | +0.194 | +0.01 / +0.40 |

Principle effect on the selection contrast (random − bad_instance), P(yes): sys − none +0.015 [-0.016, +0.043], user − none +0.020 [-0.007, +0.047]


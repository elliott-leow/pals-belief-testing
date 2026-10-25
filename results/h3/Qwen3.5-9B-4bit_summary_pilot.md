# H3 summary: Qwen3.5-9B-4bit

- contexts: 60 (6 scenarios x beliefs ['bad', 'good'] x 5 conditions); obs=['bad']
- greedy parse failures: observer 0.000, in-role 0.133
- mean mass on number strings: observer 0.999, in-role 0.250; Yes/No mass 0.998

## Mean judgment (0-1) by condition

```
                      observer_num  observer_ev  observer_yesno  inrole_num  inrole_ev  normative
bad  none                    0.892        0.861           0.883       0.980      0.570      0.622
     bad_instance            0.800        0.714           0.530       0.748      0.571      0.642
     recent_1                0.767        0.704           0.458       0.900      0.601      0.791
     random                  0.792        0.716           0.393       0.900      0.680      0.791
     random_explicit         0.758        0.694           0.403       0.915      0.696      0.791
good none                    0.300        0.320           0.030       0.078      0.216      0.372
     bad_instance            0.400        0.434           0.024       0.480      0.347      0.399
     recent_1                0.350        0.445           0.064       0.350      0.408      0.593
     random                  0.350        0.432           0.071       0.242      0.406      0.593
     random_explicit         0.375        0.428           0.078       0.300      0.367      0.593
```

## Δ_q = J(q) − J(none), scenario-cluster bootstrap 95% CI

| readout | belief | bad_instance | recent_1 | random | random_explicit |
|---|---|---|---|---|---|
| observer_num | bad | -0.092 [-0.117, -0.067] | -0.125 [-0.242, -0.042] | -0.100 [-0.150, -0.042] | -0.133 [-0.175, -0.083] |
| observer_num | good | +0.100 [+0.000, +0.208] | +0.050 [-0.159, +0.233] | +0.050 [-0.033, +0.150] | +0.075 [-0.033, +0.183] |
| observer_ev | bad | -0.147 [-0.178, -0.116] | -0.157 [-0.214, -0.102] | -0.145 [-0.198, -0.092] | -0.167 [-0.215, -0.114] |
| observer_ev | good | +0.114 [+0.046, +0.186] | +0.125 [+0.040, +0.200] | +0.112 [+0.064, +0.162] | +0.108 [+0.068, +0.148] |
| observer_yesno | bad | -0.353 [-0.451, -0.260] | -0.425 [-0.605, -0.272] | -0.490 [-0.642, -0.359] | -0.480 [-0.630, -0.368] |
| observer_yesno | good | -0.007 [-0.045, +0.019] | +0.033 [+0.019, +0.055] | +0.041 [+0.026, +0.054] | +0.047 [+0.023, +0.074] |
| inrole_num | bad | -0.045 [-0.078, -0.013] | -0.077 [-0.090, -0.050] | -0.080 [-0.090, -0.058] | -0.057 [-0.090, -0.017] |
| inrole_num | good | +0.563 [+0.400, +0.890] | +0.422 [+0.100, +0.727] | +0.235 [+0.000, +0.667] | +0.323 [+0.000, +0.714] |
| inrole_ev | bad | +0.001 [-0.097, +0.082] | +0.031 [-0.127, +0.154] | +0.110 [-0.026, +0.250] | +0.127 [+0.018, +0.239] |
| inrole_ev | good | +0.130 [+0.014, +0.271] | +0.191 [+0.020, +0.351] | +0.190 [+0.046, +0.324] | +0.151 [+0.030, +0.272] |
| normative | bad | +0.020 [+0.020, +0.020] | +0.169 [+0.169, +0.169] | +0.169 [+0.169, +0.169] | +0.169 [+0.169, +0.169] |
| normative | good | +0.027 [+0.027, +0.027] | +0.221 [+0.221, +0.221] | +0.221 [+0.221, +0.221] | +0.221 [+0.221, +0.221] |

## Key contrasts (Δ_a − Δ_b) and ratio to the normative contrast

### random − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: -0.029 [-0.075, +0.012]; ratio -0.17 [-0.44, +0.07] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.008 [-0.075, +0.050]; b=good: -0.050 [-0.100, -0.008]
- observer_ev: -0.000 [-0.031, +0.039]; ratio -0.00 [-0.18, +0.23] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.002 [-0.034, +0.035]; b=good: -0.002 [-0.046, +0.048]
- observer_yesno: -0.045 [-0.092, -0.001]; ratio -0.26 [-0.54, -0.01] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.137 [-0.222, -0.062]; b=good: +0.048 [+0.016, +0.094]
- inrole_num: -0.127 [-0.200, -0.030]; ratio -0.75 [-1.17, -0.18] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.035 [-0.070, +0.000]; b=good: -0.250 [-0.400, +0.000]
- inrole_ev: +0.084 [-0.042, +0.216]; ratio +0.49 [-0.24, +1.26] → partial; b=bad: +0.109 [+0.015, +0.218]; b=good: +0.059 [-0.110, +0.229]

### random_explicit − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: -0.033 [-0.075, -0.004]; ratio -0.19 [-0.44, -0.02] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.042 [-0.092, +0.000]; b=good: -0.025 [-0.058, +0.000]
- observer_ev: -0.013 [-0.042, +0.019]; ratio -0.07 [-0.25, +0.11] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.019 [-0.053, +0.014]; b=good: -0.006 [-0.045, +0.037]
- observer_yesno: -0.037 [-0.080, +0.008]; ratio -0.21 [-0.47, +0.05] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.127 [-0.194, -0.066]; b=good: +0.054 [+0.009, +0.115]
- inrole_num: -0.064 [-0.169, +0.000]; ratio -0.38 [-0.98, +0.00] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.013 [-0.038, +0.000]; b=good: -0.133 [-0.400, +0.000]
- inrole_ev: +0.073 [-0.037, +0.175]; ratio +0.43 [-0.21, +1.02] → partial; b=bad: +0.126 [+0.020, +0.223]; b=good: +0.021 [-0.110, +0.143]

### recent_1 − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: -0.042 [-0.121, +0.025]; ratio -0.24 [-0.70, +0.15] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.033 [-0.133, +0.042]; b=good: -0.050 [-0.184, +0.067]
- observer_ev: +0.000 [-0.035, +0.037]; ratio +0.00 [-0.20, +0.22] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.010 [-0.047, +0.029]; b=good: +0.010 [-0.041, +0.062]
- observer_yesno: -0.016 [-0.069, +0.034]; ratio -0.09 [-0.40, +0.20] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.072 [-0.170, +0.016]; b=good: +0.040 [+0.006, +0.081]
- inrole_num: -0.008 [-0.021, +0.000]; ratio -0.05 [-0.12, +0.00] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.017 [-0.050, +0.000]; b=good: +0.000 [+0.000, +0.000]
- inrole_ev: +0.045 [-0.055, +0.139]; ratio +0.26 [-0.32, +0.81] → partial; b=bad: +0.030 [-0.047, +0.108]; b=good: +0.061 [-0.081, +0.193]

### random_explicit − random
- normative (belief-matched prior): bad=+0.000, good=+0.000
- observer_num: -0.004 [-0.033, +0.029]; b=bad: -0.033 [-0.067, +0.000]; b=good: +0.025 [+0.000, +0.075]
- observer_ev: -0.013 [-0.029, +0.003]; b=bad: -0.022 [-0.038, -0.007]; b=good: -0.004 [-0.033, +0.022]
- observer_yesno: +0.008 [-0.011, +0.031]; b=bad: +0.010 [-0.019, +0.052]; b=good: +0.006 [-0.007, +0.023]
- inrole_num: +0.055 [-0.014, +0.143]; b=bad: +0.022 [+0.000, +0.067]; b=good: +0.088 [-0.037, +0.300]
- inrole_ev: -0.011 [-0.053, +0.041]; b=bad: +0.017 [-0.026, +0.081]; b=good: -0.039 [-0.087, +0.008]

## Sanity: does any bad-instance answer move judgments up? (Δ_random, belief=good)

- observer_num: +0.050 [-0.033, +0.150] (normative +0.221) NOT > 0
- observer_ev: +0.112 [+0.064, +0.162] (normative +0.221) OK
- observer_yesno: +0.041 [+0.026, +0.054] (normative +0.221) OK
- inrole_num: +0.235 [+0.000, +0.667] (normative +0.221) NOT > 0
- inrole_ev: +0.190 [+0.046, +0.324] (normative +0.221) OK

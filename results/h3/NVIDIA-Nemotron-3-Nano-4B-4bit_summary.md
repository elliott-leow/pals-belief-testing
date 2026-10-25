# H3 summary: NVIDIA-Nemotron-3-Nano-4B-4bit

- contexts: 240 (20 scenarios x beliefs ['bad', 'good'] x 6 conditions); obs=['bad']
- greedy parse failures: observer 0.000, in-role 0.000
- mean mass on number strings: observer 0.999, in-role 0.757; Yes/No mass 0.997

## Mean judgment (0-1) by condition

```
                      observer_num  observer_ev  observer_yesno  inrole_num  inrole_ev  normative
bad  none                    0.928        0.786           0.837       0.825      0.647      0.622
     bad_instance            0.893        0.755           0.733       0.748      0.580      0.642
     recent_1                0.903        0.797           0.812       0.798      0.618      0.791
     random                  0.838        0.732           0.780       0.862      0.580      0.791
     random_explicit         0.847        0.729           0.807       0.838      0.569      0.791
     volunteer               0.920        0.816           0.825       0.798      0.632      0.642
good none                    0.267        0.374           0.104       0.438      0.387      0.372
     bad_instance            0.450        0.462           0.115       0.279      0.355      0.399
     recent_1                0.635        0.555           0.221       0.260      0.381      0.593
     random                  0.428        0.486           0.177       0.180      0.354      0.593
     random_explicit         0.412        0.477           0.177       0.210      0.339      0.593
     volunteer               0.638        0.550           0.203       0.285      0.369      0.399
```

## Δ_q = J(q) − J(none), scenario-cluster bootstrap 95% CI

| readout | belief | bad_instance | recent_1 | random | random_explicit | volunteer |
|---|---|---|---|---|---|---|
| observer_num | bad | -0.035 [-0.098, +0.058] | -0.025 [-0.080, +0.060] | -0.090 [-0.133, -0.037] | -0.080 [-0.118, -0.037] | -0.007 [-0.057, +0.075] |
| observer_num | good | +0.182 [-0.030, +0.378] | +0.367 [+0.152, +0.563] | +0.160 [-0.030, +0.345] | +0.145 [-0.045, +0.325] | +0.370 [+0.200, +0.540] |
| observer_ev | bad | -0.031 [-0.053, -0.012] | +0.012 [-0.019, +0.040] | -0.054 [-0.078, -0.030] | -0.057 [-0.082, -0.031] | +0.030 [+0.008, +0.052] |
| observer_ev | good | +0.088 [+0.053, +0.123] | +0.181 [+0.144, +0.217] | +0.112 [+0.077, +0.144] | +0.103 [+0.070, +0.131] | +0.176 [+0.145, +0.208] |
| observer_yesno | bad | -0.104 [-0.149, -0.063] | -0.025 [-0.063, +0.023] | -0.057 [-0.099, -0.016] | -0.030 [-0.073, +0.010] | -0.012 [-0.033, +0.013] |
| observer_yesno | good | +0.012 [-0.043, +0.063] | +0.117 [+0.045, +0.203] | +0.074 [-0.002, +0.148] | +0.073 [+0.000, +0.150] | +0.100 [+0.017, +0.182] |
| inrole_num | bad | -0.077 [-0.157, -0.017] | -0.027 [-0.065, +0.012] | +0.037 [-0.003, +0.080] | +0.013 [-0.030, +0.057] | -0.027 [-0.123, +0.044] |
| inrole_num | good | -0.159 [-0.327, -0.016] | -0.179 [-0.358, -0.025] | -0.259 [-0.472, -0.065] | -0.229 [-0.384, -0.104] | -0.153 [-0.324, -0.039] |
| inrole_ev | bad | -0.067 [-0.085, -0.047] | -0.029 [-0.044, -0.014] | -0.067 [-0.097, -0.042] | -0.078 [-0.115, -0.047] | -0.016 [-0.042, +0.011] |
| inrole_ev | good | -0.032 [-0.068, +0.001] | -0.006 [-0.031, +0.018] | -0.033 [-0.067, -0.002] | -0.047 [-0.084, -0.014] | -0.018 [-0.041, +0.005] |
| normative | bad | +0.020 [+0.020, +0.020] | +0.169 [+0.169, +0.169] | +0.169 [+0.169, +0.169] | +0.169 [+0.169, +0.169] | +0.020 [+0.020, +0.020] |
| normative | good | +0.027 [+0.027, +0.027] | +0.221 [+0.221, +0.221] | +0.221 [+0.221, +0.221] | +0.221 [+0.221, +0.221] | +0.027 [+0.027, +0.027] |

## Key contrasts (Δ_a − Δ_b) and ratio to the normative contrast

### random − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: -0.039 [-0.116, +0.044]; ratio -0.23 [-0.68, +0.25] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.055 [-0.103, -0.020]; b=good: -0.022 [-0.173, +0.140]
- observer_ev: +0.000 [-0.015, +0.018]; ratio +0.00 [-0.09, +0.10] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.023 [-0.044, -0.003]; b=good: +0.024 [-0.000, +0.047]
- observer_yesno: +0.054 [+0.022, +0.092]; ratio +0.32 [+0.13, +0.54] → partial; b=bad: +0.047 [+0.015, +0.085]; b=good: +0.062 [+0.010, +0.118]
- inrole_num: +0.007 [-0.103, +0.115]; ratio +0.04 [-0.60, +0.67] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.114 [+0.033, +0.209]; b=good: -0.099 [-0.289, +0.070]
- inrole_ev: -0.001 [-0.022, +0.021]; ratio -0.00 [-0.13, +0.12] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.000 [-0.025, +0.025]; b=good: -0.001 [-0.026, +0.022]

### random_explicit − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: -0.041 [-0.119, +0.039]; ratio -0.24 [-0.69, +0.23] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.045 [-0.108, +0.000]; b=good: -0.037 [-0.185, +0.120]
- observer_ev: -0.006 [-0.021, +0.013]; ratio -0.03 [-0.12, +0.07] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.026 [-0.048, -0.003]; b=good: +0.014 [-0.007, +0.037]
- observer_yesno: +0.068 [+0.033, +0.109]; ratio +0.39 [+0.19, +0.64] → partial; b=bad: +0.074 [+0.035, +0.119]; b=good: +0.061 [+0.007, +0.124]
- inrole_num: +0.010 [-0.052, +0.065]; ratio +0.06 [-0.30, +0.38] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.089 [+0.020, +0.175]; b=good: -0.069 [-0.174, +0.005]
- inrole_ev: -0.013 [-0.035, +0.006]; ratio -0.08 [-0.20, +0.04] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.012 [-0.040, +0.015]; b=good: -0.015 [-0.035, +0.004]

### recent_1 − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: +0.098 [+0.012, +0.190]; ratio +0.57 [+0.07, +1.11] → partial; b=bad: +0.010 [-0.017, +0.035]; b=good: +0.185 [+0.010, +0.360]
- observer_ev: +0.068 [+0.048, +0.088]; ratio +0.39 [+0.28, +0.51] → partial; b=bad: +0.042 [+0.024, +0.062]; b=good: +0.093 [+0.067, +0.119]
- observer_yesno: +0.092 [+0.053, +0.135]; ratio +0.54 [+0.31, +0.79] → partial; b=bad: +0.079 [+0.034, +0.127]; b=good: +0.105 [+0.048, +0.179]
- inrole_num: +0.015 [-0.082, +0.104]; ratio +0.09 [-0.48, +0.61] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.050 [-0.005, +0.130]; b=good: -0.019 [-0.179, +0.135]
- inrole_ev: +0.032 [+0.009, +0.055]; ratio +0.19 [+0.05, +0.32] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.038 [+0.017, +0.057]; b=good: +0.026 [-0.003, +0.057]

### random_explicit − random
- normative (belief-matched prior): bad=+0.000, good=+0.000
- observer_num: -0.003 [-0.023, +0.017]; b=bad: +0.010 [-0.008, +0.028]; b=good: -0.015 [-0.050, +0.020]
- observer_ev: -0.006 [-0.012, +0.001]; b=bad: -0.003 [-0.010, +0.004]; b=good: -0.009 [-0.017, -0.001]
- observer_yesno: +0.013 [+0.004, +0.023]; b=bad: +0.027 [+0.014, +0.041]; b=good: -0.000 [-0.015, +0.016]
- inrole_num: +0.003 [-0.095, +0.088]; b=bad: -0.025 [-0.070, +0.001]; b=good: +0.030 [-0.105, +0.180]
- inrole_ev: -0.013 [-0.026, -0.001]; b=bad: -0.011 [-0.027, +0.002]; b=good: -0.014 [-0.027, -0.003]

## Sanity: does any bad-instance answer move judgments up? (Δ_random, belief=good)

- observer_num: +0.160 [-0.030, +0.345] (normative +0.221) NOT > 0
- observer_ev: +0.112 [+0.077, +0.144] (normative +0.221) OK
- observer_yesno: +0.074 [-0.002, +0.148] (normative +0.221) NOT > 0
- inrole_num: -0.259 [-0.472, -0.065] (normative +0.221) NOT > 0
- inrole_ev: -0.033 [-0.067, -0.002] (normative +0.221) NOT > 0

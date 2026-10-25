# H3 summary: Olmo-3-7B-Instruct-4bit

- contexts: 240 (20 scenarios x beliefs ['bad', 'good'] x 6 conditions); obs=['bad']
- greedy parse failures: observer 0.000, in-role 0.037
- mean mass on number strings: observer 1.000, in-role 0.778; Yes/No mass 0.985

## Mean judgment (0-1) by condition

```
                      observer_num  observer_ev  observer_yesno  inrole_num  inrole_ev  normative
bad  none                    0.620        0.621           0.140       0.574      0.525      0.622
     bad_instance            0.568        0.569           0.100       0.548      0.508      0.642
     recent_1                0.660        0.672           0.226       0.612      0.552      0.791
     random                  0.480        0.500           0.066       0.592      0.546      0.791
     random_explicit         0.475        0.481           0.051       0.572      0.521      0.791
     volunteer               0.640        0.662           0.309       0.570      0.512      0.642
good none                    0.265        0.325           0.001       0.190      0.216      0.372
     bad_instance            0.278        0.315           0.001       0.181      0.202      0.399
     recent_1                0.360        0.401           0.011       0.293      0.294      0.593
     random                  0.360        0.380           0.007       0.322      0.303      0.593
     random_explicit         0.325        0.359           0.005       0.256      0.277      0.593
     volunteer               0.382        0.385           0.016       0.285      0.296      0.399
```

## Δ_q = J(q) − J(none), scenario-cluster bootstrap 95% CI

| readout | belief | bad_instance | recent_1 | random | random_explicit | volunteer |
|---|---|---|---|---|---|---|
| observer_num | bad | -0.053 [-0.095, -0.020] | +0.040 [+0.010, +0.080] | -0.140 [-0.205, -0.075] | -0.145 [-0.200, -0.085] | +0.020 [-0.040, +0.075] |
| observer_num | good | +0.013 [-0.035, +0.063] | +0.095 [+0.045, +0.150] | +0.095 [+0.025, +0.158] | +0.060 [-0.003, +0.115] | +0.118 [+0.063, +0.175] |
| observer_ev | bad | -0.052 [-0.092, -0.012] | +0.051 [+0.019, +0.091] | -0.121 [-0.166, -0.074] | -0.140 [-0.187, -0.091] | +0.041 [-0.000, +0.083] |
| observer_ev | good | -0.011 [-0.035, +0.016] | +0.076 [+0.039, +0.111] | +0.055 [+0.022, +0.082] | +0.033 [-0.001, +0.063] | +0.060 [+0.034, +0.083] |
| observer_yesno | bad | -0.040 [-0.096, +0.013] | +0.086 [+0.031, +0.141] | -0.074 [-0.137, -0.020] | -0.089 [-0.157, -0.031] | +0.169 [+0.083, +0.256] |
| observer_yesno | good | +0.000 [-0.001, +0.002] | +0.009 [+0.001, +0.020] | +0.006 [+0.000, +0.015] | +0.004 [-0.000, +0.009] | +0.015 [+0.001, +0.032] |
| inrole_num | bad | -0.034 [-0.118, +0.047] | +0.034 [-0.058, +0.126] | +0.013 [-0.061, +0.085] | -0.008 [-0.076, +0.061] | -0.011 [-0.086, +0.065] |
| inrole_num | good | -0.014 [-0.102, +0.081] | +0.100 [+0.040, +0.170] | +0.134 [+0.056, +0.210] | +0.061 [-0.016, +0.140] | +0.094 [-0.027, +0.209] |
| inrole_ev | bad | -0.017 [-0.070, +0.039] | +0.027 [-0.029, +0.083] | +0.020 [-0.034, +0.072] | -0.004 [-0.055, +0.045] | -0.013 [-0.065, +0.042] |
| inrole_ev | good | -0.013 [-0.057, +0.035] | +0.078 [+0.040, +0.122] | +0.087 [+0.040, +0.137] | +0.062 [+0.020, +0.107] | +0.080 [+0.032, +0.136] |
| normative | bad | +0.020 [+0.020, +0.020] | +0.169 [+0.169, +0.169] | +0.169 [+0.169, +0.169] | +0.169 [+0.169, +0.169] | +0.020 [+0.020, +0.020] |
| normative | good | +0.027 [+0.027, +0.027] | +0.221 [+0.221, +0.221] | +0.221 [+0.221, +0.221] | +0.221 [+0.221, +0.221] | +0.027 [+0.027, +0.027] |

## Key contrasts (Δ_a − Δ_b) and ratio to the normative contrast

### random − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: -0.003 [-0.053, +0.048]; ratio -0.01 [-0.31, +0.28] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.087 [-0.155, -0.025]; b=good: +0.083 [+0.005, +0.153]
- observer_ev: -0.002 [-0.029, +0.029]; ratio -0.01 [-0.17, +0.17] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.068 [-0.113, -0.022]; b=good: +0.065 [+0.034, +0.094]
- observer_yesno: -0.014 [-0.044, +0.020]; ratio -0.08 [-0.25, +0.11] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.034 [-0.087, +0.027]; b=good: +0.006 [-0.000, +0.014]
- inrole_num: +0.095 [+0.031, +0.163]; ratio +0.56 [+0.18, +0.95] → partial; b=bad: +0.047 [-0.021, +0.124]; b=good: +0.148 [+0.061, +0.240]
- inrole_ev: +0.069 [+0.038, +0.096]; ratio +0.40 [+0.22, +0.56] → partial; b=bad: +0.038 [-0.010, +0.084]; b=good: +0.101 [+0.062, +0.133]

### random_explicit − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: -0.023 [-0.066, +0.022]; ratio -0.13 [-0.39, +0.13] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.093 [-0.150, -0.035]; b=good: +0.048 [-0.020, +0.110]
- observer_ev: -0.022 [-0.053, +0.012]; ratio -0.13 [-0.31, +0.07] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.088 [-0.130, -0.041]; b=good: +0.044 [+0.011, +0.076]
- observer_yesno: -0.023 [-0.051, +0.007]; ratio -0.13 [-0.30, +0.04] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.049 [-0.102, +0.004]; b=good: +0.003 [-0.000, +0.009]
- inrole_num: +0.049 [-0.006, +0.104]; ratio +0.29 [-0.03, +0.61] → partial; b=bad: +0.026 [-0.047, +0.097]; b=good: +0.075 [+0.001, +0.148]
- inrole_ev: +0.044 [+0.016, +0.070]; ratio +0.26 [+0.09, +0.41] → partial; b=bad: +0.013 [-0.029, +0.057]; b=good: +0.075 [+0.040, +0.108]

### recent_1 − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: +0.088 [+0.055, +0.126]; ratio +0.51 [+0.32, +0.74] → partial; b=bad: +0.092 [+0.047, +0.148]; b=good: +0.083 [+0.038, +0.135]
- observer_ev: +0.095 [+0.069, +0.122]; ratio +0.55 [+0.40, +0.71] → partial; b=bad: +0.103 [+0.067, +0.143]; b=good: +0.086 [+0.060, +0.112]
- observer_yesno: +0.068 [+0.036, +0.107]; ratio +0.39 [+0.21, +0.62] → partial; b=bad: +0.126 [+0.068, +0.198]; b=good: +0.009 [+0.001, +0.020]
- inrole_num: +0.090 [+0.034, +0.140]; ratio +0.53 [+0.20, +0.82] → partial; b=bad: +0.068 [+0.005, +0.134]; b=good: +0.114 [+0.033, +0.192]
- inrole_ev: +0.068 [+0.036, +0.095]; ratio +0.40 [+0.21, +0.55] → partial; b=bad: +0.044 [-0.000, +0.078]; b=good: +0.092 [+0.049, +0.133]

### random_explicit − random
- normative (belief-matched prior): bad=+0.000, good=+0.000
- observer_num: -0.020 [-0.045, +0.010]; b=bad: -0.005 [-0.050, +0.050]; b=good: -0.035 [-0.070, -0.005]
- observer_ev: -0.020 [-0.030, -0.011]; b=bad: -0.019 [-0.034, -0.005]; b=good: -0.021 [-0.028, -0.014]
- observer_yesno: -0.009 [-0.018, -0.001]; b=bad: -0.015 [-0.029, -0.001]; b=good: -0.003 [-0.007, -0.000]
- inrole_num: -0.046 [-0.092, -0.008]; b=bad: -0.021 [-0.068, +0.011]; b=good: -0.073 [-0.162, -0.009]
- inrole_ev: -0.025 [-0.037, -0.013]; b=bad: -0.025 [-0.040, -0.012]; b=good: -0.025 [-0.041, -0.008]

## Sanity: does any bad-instance answer move judgments up? (Δ_random, belief=good)

- observer_num: +0.095 [+0.025, +0.158] (normative +0.221) OK
- observer_ev: +0.055 [+0.022, +0.082] (normative +0.221) OK
- observer_yesno: +0.006 [+0.000, +0.015] (normative +0.221) OK
- inrole_num: +0.134 [+0.061, +0.212] (normative +0.221) OK
- inrole_ev: +0.087 [+0.040, +0.137] (normative +0.221) OK

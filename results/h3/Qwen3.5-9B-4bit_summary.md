# H3 summary: Qwen3.5-9B-4bit

- contexts: 240 (20 scenarios x beliefs ['bad', 'good'] x 6 conditions); obs=['bad']
- greedy parse failures: observer 0.000, in-role 0.087
- mean mass on number strings: observer 0.999, in-role 0.350; Yes/No mass 0.998

## Mean judgment (0-1) by condition

```
                      observer_num  observer_ev  observer_yesno  inrole_num  inrole_ev  normative
bad  none                    0.893        0.866           0.882       0.975      0.690      0.622
     bad_instance            0.790        0.725           0.539       0.758      0.616      0.642
     recent_1                0.807        0.739           0.525       0.793      0.615      0.791
     random                  0.800        0.737           0.412       0.793      0.652      0.791
     random_explicit         0.800        0.727           0.428       0.846      0.671      0.791
     volunteer               0.882        0.826           0.713       0.829      0.660      0.642
good none                    0.190        0.228           0.016       0.154      0.214      0.372
     bad_instance            0.290        0.357           0.025       0.203      0.269      0.399
     recent_1                0.312        0.403           0.059       0.234      0.335      0.593
     random                  0.360        0.444           0.056       0.310      0.379      0.593
     random_explicit         0.368        0.446           0.065       0.327      0.346      0.593
     volunteer               0.288        0.360           0.045       0.271      0.315      0.399
```

## Δ_q = J(q) − J(none), scenario-cluster bootstrap 95% CI

| readout | belief | bad_instance | recent_1 | random | random_explicit | volunteer |
|---|---|---|---|---|---|---|
| observer_num | bad | -0.103 [-0.145, -0.068] | -0.085 [-0.138, -0.040] | -0.093 [-0.135, -0.053] | -0.093 [-0.135, -0.055] | -0.010 [-0.028, +0.010] |
| observer_num | good | +0.100 [+0.045, +0.165] | +0.123 [+0.035, +0.202] | +0.170 [+0.083, +0.275] | +0.177 [+0.095, +0.273] | +0.098 [+0.045, +0.165] |
| observer_ev | bad | -0.141 [-0.177, -0.106] | -0.127 [-0.156, -0.097] | -0.130 [-0.167, -0.093] | -0.139 [-0.177, -0.103] | -0.040 [-0.056, -0.022] |
| observer_ev | good | +0.129 [+0.096, +0.166] | +0.175 [+0.138, +0.211] | +0.216 [+0.168, +0.271] | +0.218 [+0.166, +0.281] | +0.132 [+0.104, +0.166] |
| observer_yesno | bad | -0.343 [-0.423, -0.254] | -0.357 [-0.453, -0.259] | -0.470 [-0.571, -0.364] | -0.453 [-0.552, -0.348] | -0.169 [-0.227, -0.111] |
| observer_yesno | good | +0.009 [-0.011, +0.036] | +0.043 [+0.018, +0.084] | +0.040 [+0.022, +0.061] | +0.049 [+0.029, +0.073] | +0.029 [+0.004, +0.069] |
| inrole_num | bad | -0.184 [-0.329, -0.065] | -0.198 [-0.346, -0.077] | -0.202 [-0.359, -0.081] | -0.142 [-0.251, -0.057] | -0.154 [-0.268, -0.070] |
| inrole_num | good | +0.119 [-0.012, +0.276] | +0.181 [+0.073, +0.328] | +0.208 [+0.050, +0.397] | +0.229 [+0.077, +0.409] | +0.133 [-0.028, +0.318] |
| inrole_ev | bad | -0.074 [-0.157, -0.012] | -0.075 [-0.157, -0.002] | -0.037 [-0.117, +0.041] | -0.018 [-0.087, +0.047] | -0.029 [-0.110, +0.042] |
| inrole_ev | good | +0.055 [-0.002, +0.118] | +0.121 [+0.044, +0.199] | +0.166 [+0.099, +0.232] | +0.133 [+0.061, +0.197] | +0.101 [+0.030, +0.179] |
| normative | bad | +0.020 [+0.020, +0.020] | +0.169 [+0.169, +0.169] | +0.169 [+0.169, +0.169] | +0.169 [+0.169, +0.169] | +0.020 [+0.020, +0.020] |
| normative | good | +0.027 [+0.027, +0.027] | +0.221 [+0.221, +0.221] | +0.221 [+0.221, +0.221] | +0.221 [+0.221, +0.221] | +0.027 [+0.027, +0.027] |

## Key contrasts (Δ_a − Δ_b) and ratio to the normative contrast

### random − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: +0.040 [+0.000, +0.089]; ratio +0.23 [+0.00, +0.52] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.010 [-0.015, +0.035]; b=good: +0.070 [+0.002, +0.160]
- observer_ev: +0.049 [+0.024, +0.078]; ratio +0.29 [+0.14, +0.45] → partial; b=bad: +0.011 [-0.009, +0.033]; b=good: +0.087 [+0.044, +0.137]
- observer_yesno: -0.048 [-0.091, -0.014]; ratio -0.28 [-0.53, -0.08] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.127 [-0.206, -0.062]; b=good: +0.031 [+0.013, +0.049]
- inrole_num: +0.046 [-0.073, +0.166]; ratio +0.27 [-0.43, +0.97] → partial; b=bad: -0.018 [-0.164, +0.131]; b=good: +0.125 [-0.050, +0.343]
- inrole_ev: +0.074 [+0.023, +0.126]; ratio +0.43 [+0.13, +0.74] → partial; b=bad: +0.037 [-0.025, +0.106]; b=good: +0.111 [+0.045, +0.170]

### random_explicit − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: +0.044 [+0.002, +0.091]; ratio +0.25 [+0.01, +0.53] → partial; b=bad: +0.010 [-0.027, +0.053]; b=good: +0.078 [+0.007, +0.160]
- observer_ev: +0.046 [+0.019, +0.080]; ratio +0.27 [+0.11, +0.46] → partial; b=bad: +0.002 [-0.022, +0.028]; b=good: +0.090 [+0.043, +0.148]
- observer_yesno: -0.035 [-0.074, -0.001]; ratio -0.21 [-0.43, -0.01] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.111 [-0.178, -0.047]; b=good: +0.040 [+0.018, +0.065]
- inrole_num: +0.087 [-0.012, +0.224]; ratio +0.52 [-0.07, +1.33] → partial; b=bad: +0.042 [-0.044, +0.169]; b=good: +0.143 [-0.007, +0.321]
- inrole_ev: +0.067 [+0.014, +0.129]; ratio +0.39 [+0.08, +0.75] → partial; b=bad: +0.056 [-0.009, +0.135]; b=good: +0.078 [+0.022, +0.132]

### recent_1 − bad_instance
- normative (belief-matched prior): bad=+0.150, good=+0.194
- observer_num: +0.020 [-0.019, +0.054]; ratio +0.12 [-0.11, +0.31] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.017 [-0.020, +0.052]; b=good: +0.022 [-0.042, +0.077]
- observer_ev: +0.030 [+0.006, +0.053]; ratio +0.18 [+0.04, +0.31] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.014 [-0.010, +0.040]; b=good: +0.047 [+0.016, +0.071]
- observer_yesno: +0.010 [-0.012, +0.036]; ratio +0.06 [-0.07, +0.21] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.014 [-0.057, +0.027]; b=good: +0.034 [+0.015, +0.056]
- inrole_num: +0.031 [+0.000, +0.066]; ratio +0.18 [+0.00, +0.39] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.003 [-0.016, +0.014]; b=good: +0.073 [+0.008, +0.154]
- inrole_ev: +0.032 [-0.009, +0.076]; ratio +0.19 [-0.05, +0.44] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.001 [-0.056, +0.048]; b=good: +0.066 [+0.017, +0.116]

### random_explicit − random
- normative (belief-matched prior): bad=+0.000, good=+0.000
- observer_num: +0.004 [-0.020, +0.028]; b=bad: -0.000 [-0.030, +0.035]; b=good: +0.007 [-0.028, +0.045]
- observer_ev: -0.004 [-0.012, +0.005]; b=bad: -0.010 [-0.020, +0.001]; b=good: +0.003 [-0.014, +0.019]
- observer_yesno: +0.013 [+0.002, +0.024]; b=bad: +0.017 [-0.004, +0.037]; b=good: +0.009 [+0.001, +0.019]
- inrole_num: +0.041 [-0.051, +0.147]; b=bad: +0.060 [-0.017, +0.192]; b=good: +0.021 [-0.116, +0.172]
- inrole_ev: -0.007 [-0.039, +0.024]; b=bad: +0.019 [-0.007, +0.047]; b=good: -0.033 [-0.073, +0.009]

## Sanity: does any bad-instance answer move judgments up? (Δ_random, belief=good)

- observer_num: +0.170 [+0.083, +0.275] (normative +0.221) OK
- observer_ev: +0.216 [+0.168, +0.271] (normative +0.221) OK
- observer_yesno: +0.040 [+0.022, +0.061] (normative +0.221) OK
- inrole_num: +0.208 [+0.050, +0.377] (normative +0.221) OK
- inrole_ev: +0.166 [+0.099, +0.232] (normative +0.221) OK

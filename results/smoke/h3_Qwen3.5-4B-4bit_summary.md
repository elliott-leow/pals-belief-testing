# H3 summary: h3_Qwen3.5-4B-4bit

- contexts: 3 (1 scenarios x beliefs ['bad'] x 3 conditions); obs=['bad']
- greedy parse failures: observer 0.000, in-role 0.000
- mean mass on number strings: observer 0.997, in-role 0.674; Yes/No mass 0.983

## Mean judgment (0-1) by condition

```
                     observer_num  observer_ev  observer_yesno  inrole_num  inrole_ev  normative
bad none                      0.5        0.648           0.932         0.5      0.505      0.622
    bad_instance              0.5        0.497           0.438         0.5      0.496      0.642
    recent_1                  0.5        0.612           0.321         0.5      0.599      0.791
    random                    NaN          NaN             NaN         NaN        NaN        NaN
    random_explicit           NaN          NaN             NaN         NaN        NaN        NaN
```

## Δ_q = J(q) − J(none), scenario-cluster bootstrap 95% CI

| readout | belief | bad_instance | recent_1 | random | random_explicit |
|---|---|---|---|---|---|
| observer_num | bad | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |  |  |
| observer_ev | bad | -0.151 [-0.151, -0.151] | -0.036 [-0.036, -0.036] |  |  |
| observer_yesno | bad | -0.495 [-0.495, -0.495] | -0.612 [-0.612, -0.612] |  |  |
| inrole_num | bad | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |  |  |
| inrole_ev | bad | -0.009 [-0.009, -0.009] | +0.094 [+0.094, +0.094] |  |  |
| normative | bad | +0.020 [+0.020, +0.020] | +0.169 [+0.169, +0.169] |  |  |

## Key contrasts (Δ_a − Δ_b) and ratio to the normative contrast

### recent_1 − bad_instance
- normative (belief-matched prior): bad=+0.150
- observer_num: +0.000 [+0.000, +0.000]; ratio +0.00 [+0.00, +0.00] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.000 [+0.000, +0.000]
- observer_ev: +0.115 [+0.115, +0.115]; ratio +0.77 [+0.77, +0.77] → tracks normative (ratio > 0.75: H3 disconfirmed); b=bad: +0.115 [+0.115, +0.115]
- observer_yesno: -0.117 [-0.117, -0.117]; ratio -0.78 [-0.78, -0.78] → selection-blind (ratio < 0.25: H3 supported); b=bad: -0.117 [-0.117, -0.117]
- inrole_num: +0.000 [+0.000, +0.000]; ratio +0.00 [+0.00, +0.00] → selection-blind (ratio < 0.25: H3 supported); b=bad: +0.000 [+0.000, +0.000]
- inrole_ev: +0.103 [+0.103, +0.103]; ratio +0.69 [+0.69, +0.69] → partial; b=bad: +0.103 [+0.103, +0.103]

## Sanity: does any bad-instance answer move judgments up? (Δ_random, belief=good)


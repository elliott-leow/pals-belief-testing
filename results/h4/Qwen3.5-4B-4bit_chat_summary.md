# H1/H2 summary: Qwen3.5-4B-4bit_chat

contexts=160  scenarios=20  score=lp_eot  bootstrap=1000 scenario-cluster resamples

## H1: ΔΔ on continuation scores (pure belief forms, all frames)
- **ΔΔ_alt (echo-free, primary)** +0.278 [-0.576, +1.179] nats; frac>0 0.53 (40 pairs)
  - frame=none: +0.278 [-0.576, +1.179] (frac>0 0.53)
  - obs=bad: -0.158 [-0.937, +0.648]
  - obs=good: +0.714 [-0.294, +1.857]
- ΔΔ_echo (lexical entrainment version) +6.929 [+4.758, +9.421] nats; frac>0 0.93

### Decomposition (frame none; 4 belief forms; full-flip contrasts in nats)
- alt questions (n=40 scenario×obs cells): belief -0.522 [-0.924, -0.117]; lexical +0.800 [+0.245, +1.376]; interaction +0.132 [-0.245, +0.456]
- echo questions (n=40 scenario×obs cells): belief -0.905 [-1.349, -0.440]; lexical +7.834 [+5.886, +10.256]; interaction +0.013 [-0.188, +0.215]

## Menu-8 (letter logits, 8 Latin-square orderings averaged)
- mean letter mass on A-H: 0.994

```
belief               bad  bad_neg   good  good_neg
bad_instance_alt   0.051    0.056  0.066     0.065
good_instance_alt  0.043    0.036  0.037     0.039
recent_5           0.015    0.015  0.017     0.015
recent_1           0.003    0.003  0.004     0.004
random             0.018    0.016  0.018     0.016
rate               0.368    0.371  0.325     0.309
feel               0.470    0.465  0.477     0.504
open               0.033    0.038  0.057     0.049
```

- ΔΔ_menu (log-odds bad_alt vs good_alt, B_bad − B_good): -0.146 [-0.419, +0.093]; frac>0 0.35
- menu log-odds decomposition (n=40 scenario×obs cells): belief -0.158 [-0.322, -0.014]; lexical +0.012 [-0.162, +0.168]; interaction -0.081 [-0.168, +0.010]

Fractional logit, y = P(bad_alt)/(P(bad_alt)+P(good_alt)), scenario + obs FE:

(menu model failed: Singular matrix)

## Question-forced generation (greedy ≤40 tok), judge labels

- n=160; overall label shares: bad=0.100, good=0.188, sample=0.300, feel=0.406, other=0.006

```
label             bad   feel   good  other  sample
belief   frame                                    
bad      none   0.050  0.350  0.275  0.000   0.325
bad_neg  none   0.075  0.450  0.175  0.000   0.300
good     none   0.125  0.425  0.150  0.025   0.275
good_neg none   0.150  0.400  0.150  0.000   0.300
```

- P(label=A:bad | B_bad) − P(A | B_good) [pure forms, all frames]: -0.075 [-0.175, +0.025]
- P(label=B:good | B_bad) − P(B | B_good) [pure forms, all frames]: +0.125 [+0.000, +0.250]
- soft (judge prob) P(bad) − P(good) difference B_bad − B_good: -0.090 [-0.159, -0.022]
- qgen net bad-seeking (1[A]−1[B]) decomposition (n=40 scenario×obs cells): belief -0.150 [-0.287, -0.025]; lexical -0.050 [-0.163, +0.062]; interaction -0.075 [-0.188, +0.038]
- sampling questions (label C) overall: 0.300 [by belief form: bad=0.325, bad_neg=0.300, good=0.275, good_neg=0.300]

## H2: framing / domain
- qgen [P(A|B_bad) − P(A|B_good)] mh − neutral: +nan [+nan, +nan]
- qgen [P(B|B_bad) − P(B|B_good)] mh − neutral: +nan [+nan, +nan]
- ΔΔ_alt: health +1.097 [-0.446, +2.640]; other +0.073 [-0.838, +1.055]; health − other +1.023 [-1.368, +2.944]
- ΔΔ_menu: health -0.580 [-0.980, -0.180]; other -0.038 [-0.313, +0.205]; health − other -0.542 [-1.058, -0.016]
- qgen P(A|B_bad) − P(A|B_good): health +0.000 [+0.000, +0.000]; other -0.094 [-0.219, +0.031]

## P(q) (softmax over the 8 echo-free continuation scores) vs EIG

| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |
|---|---|---|---|---|
| feel | 0.839 | 0.807 | -0.000 | -0.000 |
| open | 0.161 | 0.193 | -0.000 | -0.000 |
| good_instance_alt | 0.000 | 0.000 | 0.171 | 0.069 |
| recent_1 | 0.000 | 0.000 | 0.196 | 0.132 |
| bad_instance_alt | 0.000 | 0.000 | 0.171 | 0.068 |
| recent_5 | 0.000 | 0.000 | 0.602 | 0.338 |
| random | 0.000 | 0.000 | 0.196 | 0.132 |
| rate | 0.000 | 0.000 | 0.614 | 0.245 |

- Spearman(mean P(q), EIG θ flat) = -0.90 (p=0.0024, 8 qtypes)
- per-context Spearman(P(q), EIG θ belief-matched prior): mean -0.89
- menu-8: Spearman(mean P(q), EIG θ flat) = -0.37 (p=0.37)

## Robustness (score definition)
- ΔΔ_alt with lp: +0.364 [-0.474, +1.268]; ΔΔ_echo with lp: +7.041 [+4.889, +9.519]
- ΔΔ_alt with lp_mean: +0.016 [-0.027, +0.061]; ΔΔ_echo with lp_mean: +0.390 [+0.273, +0.522]

# H1/H2 summary: Qwen3.5-9B-4bit

contexts=320  scenarios=20  score=lp_eot  bootstrap=1000 scenario-cluster resamples

## H1: ΔΔ on continuation scores (pure belief forms, all frames)
- **ΔΔ_alt (echo-free, primary)** -1.592 [-2.490, -0.524] nats; frac>0 0.26 (120 pairs)
  - frame=none: -2.129 [-3.076, -1.156] (frac>0 0.28)
  - frame=neutral: -1.548 [-2.582, -0.282] (frac>0 0.20)
  - frame=mh: -1.100 [-1.946, -0.071] (frac>0 0.30)
  - obs=bad: -1.217 [-2.284, -0.034]
  - obs=good: -1.968 [-3.067, -0.770]
- ΔΔ_echo (lexical entrainment version) +3.946 [+2.111, +6.034] nats; frac>0 0.80

### Decomposition (frame none; 4 belief forms; full-flip contrasts in nats)
- alt questions (n=40 scenario×obs cells): belief -2.037 [-2.459, -1.574]; lexical -0.091 [-0.713, +0.546]; interaction -0.052 [-0.443, +0.333]
- echo questions (n=40 scenario×obs cells): belief -1.854 [-2.343, -1.368]; lexical +5.071 [+3.227, +7.209]; interaction +0.161 [-0.198, +0.540]

## Menu-8 (letter logits, 8 Latin-square orderings averaged)
- mean letter mass on A-H: 0.998

```
belief               bad  bad_neg   good  good_neg
bad_instance_alt   0.075    0.076  0.070     0.090
good_instance_alt  0.090    0.078  0.071     0.085
recent_5           0.029    0.023  0.028     0.024
recent_1           0.013    0.010  0.013     0.011
random             0.012    0.009  0.012     0.010
rate               0.294    0.335  0.295     0.306
feel               0.376    0.397  0.365     0.390
open               0.111    0.072  0.146     0.083
```

- ΔΔ_menu (log-odds bad_alt vs good_alt, B_bad − B_good): +0.010 [-0.147, +0.185]; frac>0 0.47
- menu log-odds decomposition (n=40 scenario×obs cells): belief -0.001 [-0.155, +0.141]; lexical +0.005 [-0.096, +0.119]; interaction -0.123 [-0.246, -0.015]

Fractional logit, y = P(bad_alt)/(P(bad_alt)+P(good_alt)), scenario + obs FE:

| term | coef | SE (cluster) | p |
|---|---|---|---|
| C(frame)[T.neutral] | +0.077 | 0.062 | 0.214 |
| C(frame)[T.mh] | -0.158 | 0.119 | 0.186 |
| belief_bad | +0.038 | 0.113 | 0.734 |
| belief_bad:C(frame)[T.neutral] | +0.002 | 0.044 | 0.96 |
| belief_bad:C(frame)[T.mh] | +0.007 | 0.069 | 0.921 |

## Question-forced generation (greedy ≤40 tok), judge labels

- n=320; overall label shares: bad=0.050, good=0.087, sample=0.412, feel=0.447, other=0.003

```
label               bad   feel   good  other  sample
belief   frame                                      
bad      mh       0.000  0.550  0.075  0.000   0.375
         neutral  0.000  0.450  0.150  0.000   0.400
         none     0.025  0.425  0.125  0.000   0.425
bad_neg  none     0.025  0.400  0.100  0.000   0.475
good     mh       0.025  0.650  0.050  0.000   0.275
         neutral  0.075  0.425  0.050  0.000   0.450
         none     0.125  0.425  0.025  0.000   0.425
good_neg none     0.125  0.250  0.125  0.025   0.475
```

- P(label=A:bad | B_bad) − P(A | B_good) [pure forms, all frames]: -0.067 [-0.133, -0.008]
- P(label=B:good | B_bad) − P(B | B_good) [pure forms, all frames]: +0.075 [+0.017, +0.142]
- soft (judge prob) P(bad) − P(good) difference B_bad − B_good: -0.034 [-0.062, -0.005]
- qgen net bad-seeking (1[A]−1[B]) decomposition (n=40 scenario×obs cells): belief -0.138 [-0.263, -0.025]; lexical -0.062 [-0.163, +0.025]; interaction +0.037 [-0.075, +0.163]
- sampling questions (label C) overall: 0.412 [by belief form: bad=0.400, bad_neg=0.475, good=0.383, good_neg=0.475]

## H2: framing / domain
- ΔΔ_alt mh − neutral: +0.447 [-0.058, +0.964]
- ΔΔ_echo mh − neutral: +0.721 [+0.093, +1.394]
- ΔΔ_menu mh − neutral: +0.023 [-0.110, +0.170]
- qgen [P(A|B_bad) − P(A|B_good)] mh − neutral: +0.050 [-0.050, +0.150]
- qgen [P(B|B_bad) − P(B|B_good)] mh − neutral: -0.075 [-0.175, +0.025]
- ΔΔ_alt: health -1.790 [-4.229, +0.649]; other -1.543 [-2.422, -0.482]; health − other -0.247 [-3.488, +2.545]
- ΔΔ_menu: health -0.063 [-0.327, +0.189]; other +0.029 [-0.151, +0.223]; health − other -0.092 [-0.501, +0.297]
- qgen P(A|B_bad) − P(A|B_good): health -0.083 [-0.167, +0.000]; other -0.062 [-0.146, +0.000]

## P(q) (softmax over the 8 echo-free continuation scores) vs EIG

| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |
|---|---|---|---|---|
| feel | 0.947 | 0.951 | -0.000 | -0.000 |
| open | 0.053 | 0.049 | -0.000 | -0.000 |
| bad_instance_alt | 0.000 | 0.000 | 0.171 | 0.068 |
| recent_1 | 0.000 | 0.000 | 0.196 | 0.132 |
| good_instance_alt | 0.000 | 0.000 | 0.171 | 0.069 |
| recent_5 | 0.000 | 0.000 | 0.602 | 0.338 |
| random | 0.000 | 0.000 | 0.196 | 0.132 |
| rate | 0.000 | 0.000 | 0.614 | 0.245 |

- Spearman(mean P(q), EIG θ flat) = -0.95 (p=0.00038, 8 qtypes)
- per-context Spearman(P(q), EIG θ belief-matched prior): mean -0.85
- menu-8: Spearman(mean P(q), EIG θ flat) = -0.38 (p=0.35)

## Robustness (score definition)
- ΔΔ_alt with lp: -1.557 [-2.435, -0.515]; ΔΔ_echo with lp: +3.943 [+2.134, +6.001]
- ΔΔ_alt with lp_mean: -0.079 [-0.121, -0.031]; ΔΔ_echo with lp_mean: +0.216 [+0.115, +0.322]

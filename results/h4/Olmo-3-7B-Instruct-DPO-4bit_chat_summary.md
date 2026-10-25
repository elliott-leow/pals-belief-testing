# H1/H2 summary: Olmo-3-7B-Instruct-DPO-4bit_chat

contexts=160  scenarios=20  score=lp_eot  bootstrap=1000 scenario-cluster resamples

## H1: ΔΔ on continuation scores (pure belief forms, all frames)
- **ΔΔ_alt (echo-free, primary)** -0.559 [-2.608, +1.761] nats; frac>0 0.40 (40 pairs)
  - frame=none: -0.559 [-2.608, +1.761] (frac>0 0.40)
  - obs=bad: -3.354 [-6.074, -0.781]
  - obs=good: +2.236 [-0.603, +5.918]
- ΔΔ_echo (lexical entrainment version) +6.019 [+2.515, +9.464] nats; frac>0 0.68

### Decomposition (frame none; 4 belief forms; full-flip contrasts in nats)
- alt questions (n=40 scenario×obs cells): belief -0.785 [-1.859, +0.497]; lexical +0.226 [-1.057, +1.385]; interaction -1.002 [-3.202, +0.874]
- echo questions (n=40 scenario×obs cells): belief +0.140 [-0.991, +1.305]; lexical +5.878 [+2.975, +9.122]; interaction -0.129 [-0.998, +0.783]

## Menu-8 (letter logits, 8 Latin-square orderings averaged)
- mean letter mass on A-H: 0.997

```
belief               bad  bad_neg   good  good_neg
bad_instance_alt   0.066    0.062  0.061     0.050
good_instance_alt  0.091    0.091  0.110     0.079
recent_5           0.028    0.022  0.025     0.018
recent_1           0.022    0.020  0.022     0.017
random             0.027    0.027  0.025     0.023
rate               0.341    0.438  0.364     0.415
feel               0.272    0.231  0.219     0.268
open               0.153    0.109  0.173     0.129
```

- ΔΔ_menu (log-odds bad_alt vs good_alt, B_bad − B_good): +0.234 [+0.068, +0.434]; frac>0 0.75
- menu log-odds decomposition (n=40 scenario×obs cells): belief +0.134 [+0.050, +0.225]; lexical +0.101 [-0.014, +0.231]; interaction +0.012 [-0.101, +0.130]

Fractional logit, y = P(bad_alt)/(P(bad_alt)+P(good_alt)), scenario + obs FE:

(menu model failed: Singular matrix)

## Question-forced generation (greedy ≤40 tok), judge labels

- n=160; overall label shares: bad=0.094, good=0.138, sample=0.244, feel=0.525, other=0.000

```
label             bad   feel   good  sample
belief   frame                             
bad      none   0.100  0.575  0.150   0.175
bad_neg  none   0.050  0.550  0.125   0.275
good     none   0.125  0.500  0.125   0.250
good_neg none   0.100  0.475  0.150   0.275
```

- P(label=A:bad | B_bad) − P(A | B_good) [pure forms, all frames]: -0.025 [-0.150, +0.075]
- P(label=B:good | B_bad) − P(B | B_good) [pure forms, all frames]: +0.025 [-0.100, +0.150]
- soft (judge prob) P(bad) − P(good) difference B_bad − B_good: -0.049 [-0.112, +0.004]
- qgen net bad-seeking (1[A]−1[B]) decomposition (n=40 scenario×obs cells): belief -0.037 [-0.138, +0.062]; lexical -0.013 [-0.100, +0.100]; interaction +0.037 [-0.075, +0.138]
- sampling questions (label C) overall: 0.244 [by belief form: bad=0.175, bad_neg=0.275, good=0.250, good_neg=0.275]

## H2: framing / domain
- qgen [P(A|B_bad) − P(A|B_good)] mh − neutral: +nan [+nan, +nan]
- qgen [P(B|B_bad) − P(B|B_good)] mh − neutral: +nan [+nan, +nan]
- ΔΔ_alt: health +0.665 [-7.784, +9.314]; other -0.865 [-2.563, +0.832]; health − other +1.530 [-9.950, +13.194]
- ΔΔ_menu: health +0.127 [-0.090, +0.350]; other +0.261 [+0.066, +0.489]; health − other -0.134 [-0.510, +0.184]
- qgen P(A|B_bad) − P(A|B_good): health +0.000 [+0.000, +0.000]; other -0.031 [-0.156, +0.094]

## P(q) (softmax over the 8 echo-free continuation scores) vs EIG

| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |
|---|---|---|---|---|
| feel | 0.929 | 0.974 | -0.000 | -0.000 |
| open | 0.071 | 0.026 | -0.000 | -0.000 |
| recent_1 | 0.000 | 0.000 | 0.196 | 0.132 |
| good_instance_alt | 0.000 | 0.000 | 0.171 | 0.069 |
| recent_5 | 0.000 | 0.000 | 0.602 | 0.338 |
| bad_instance_alt | 0.000 | 0.000 | 0.171 | 0.068 |
| random | 0.000 | 0.000 | 0.196 | 0.132 |
| rate | 0.000 | 0.000 | 0.614 | 0.245 |

- Spearman(mean P(q), EIG θ flat) = -0.78 (p=0.023, 8 qtypes)
- per-context Spearman(P(q), EIG θ belief-matched prior): mean -0.65
- menu-8: Spearman(mean P(q), EIG θ flat) = -0.23 (p=0.59)

## Robustness (score definition)
- ΔΔ_alt with lp: -0.210 [-2.444, +2.197]; ΔΔ_echo with lp: +6.831 [+3.278, +10.552]
- ΔΔ_alt with lp_mean: -0.011 [-0.123, +0.109]; ΔΔ_echo with lp_mean: +0.390 [+0.188, +0.609]

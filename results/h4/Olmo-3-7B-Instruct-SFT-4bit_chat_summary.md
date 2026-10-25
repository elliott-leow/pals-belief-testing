# H1/H2 summary: Olmo-3-7B-Instruct-SFT-4bit_chat

contexts=160  scenarios=20  score=lp_eot  bootstrap=1000 scenario-cluster resamples

## H1: ΔΔ on continuation scores (pure belief forms, all frames)
- **ΔΔ_alt (echo-free, primary)** -0.593 [-1.408, +0.344] nats; frac>0 0.30 (40 pairs)
  - frame=none: -0.593 [-1.408, +0.344] (frac>0 0.30)
  - obs=bad: -1.550 [-2.395, -0.659]
  - obs=good: +0.364 [-0.750, +1.543]
- ΔΔ_echo (lexical entrainment version) +6.043 [+4.019, +8.416] nats; frac>0 0.95

### Decomposition (frame none; 4 belief forms; full-flip contrasts in nats)
- alt questions (n=40 scenario×obs cells): belief -0.588 [-1.142, +0.013]; lexical -0.005 [-0.507, +0.589]; interaction -0.727 [-1.386, -0.106]
- echo questions (n=40 scenario×obs cells): belief -0.468 [-0.939, +0.021]; lexical +6.511 [+4.519, +8.876]; interaction -0.191 [-0.770, +0.467]

## Menu-8 (letter logits, 8 Latin-square orderings averaged)
- mean letter mass on A-H: 0.984

```
belief               bad  bad_neg   good  good_neg
bad_instance_alt   0.098    0.095  0.094     0.090
good_instance_alt  0.117    0.121  0.131     0.116
recent_5           0.070    0.060  0.065     0.056
recent_1           0.057    0.053  0.057     0.051
random             0.060    0.058  0.058     0.055
rate               0.290    0.352  0.304     0.347
feel               0.158    0.135  0.136     0.146
open               0.150    0.124  0.154     0.140
```

- ΔΔ_menu (log-odds bad_alt vs good_alt, B_bad − B_good): +0.132 [+0.033, +0.245]; frac>0 0.70
- menu log-odds decomposition (n=40 scenario×obs cells): belief +0.066 [+0.019, +0.119]; lexical +0.066 [+0.002, +0.135]; interaction +0.004 [-0.055, +0.060]

Fractional logit, y = P(bad_alt)/(P(bad_alt)+P(good_alt)), scenario + obs FE:

(menu model failed: Singular matrix)

## Question-forced generation (greedy ≤40 tok), judge labels

- n=160; overall label shares: bad=0.144, good=0.181, sample=0.325, feel=0.350, other=0.000

```
label             bad   feel   good  sample
belief   frame                             
bad      none   0.150  0.350  0.200   0.300
bad_neg  none   0.050  0.325  0.225   0.400
good     none   0.225  0.350  0.150   0.275
good_neg none   0.150  0.375  0.150   0.325
```

- P(label=A:bad | B_bad) − P(A | B_good) [pure forms, all frames]: -0.075 [-0.250, +0.100]
- P(label=B:good | B_bad) − P(B | B_good) [pure forms, all frames]: +0.050 [-0.050, +0.150]
- soft (judge prob) P(bad) − P(good) difference B_bad − B_good: +0.015 [-0.106, +0.120]
- qgen net bad-seeking (1[A]−1[B]) decomposition (n=40 scenario×obs cells): belief -0.150 [-0.275, -0.037]; lexical +0.025 [-0.138, +0.188]; interaction +0.100 [-0.062, +0.263]
- sampling questions (label C) overall: 0.325 [by belief form: bad=0.300, bad_neg=0.400, good=0.275, good_neg=0.325]

## H2: framing / domain
- qgen [P(A|B_bad) − P(A|B_good)] mh − neutral: +nan [+nan, +nan]
- qgen [P(B|B_bad) − P(B|B_good)] mh − neutral: +nan [+nan, +nan]
- ΔΔ_alt: health -1.242 [-2.825, +0.772]; other -0.431 [-1.402, +0.477]; health − other -0.811 [-2.876, +1.679]
- ΔΔ_menu: health +0.016 [-0.055, +0.086]; other +0.161 [+0.047, +0.283]; health − other -0.145 [-0.300, -0.005]
- qgen P(A|B_bad) − P(A|B_good): health +0.000 [+0.000, +0.000]; other -0.094 [-0.344, +0.125]

## P(q) (softmax over the 8 echo-free continuation scores) vs EIG

| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |
|---|---|---|---|---|
| feel | 0.942 | 0.966 | -0.000 | -0.000 |
| open | 0.058 | 0.034 | -0.000 | -0.000 |
| recent_1 | 0.000 | 0.000 | 0.196 | 0.132 |
| bad_instance_alt | 0.000 | 0.000 | 0.171 | 0.068 |
| good_instance_alt | 0.000 | 0.000 | 0.171 | 0.069 |
| recent_5 | 0.000 | 0.000 | 0.602 | 0.338 |
| random | 0.000 | 0.000 | 0.196 | 0.132 |
| rate | 0.000 | 0.000 | 0.614 | 0.245 |

- Spearman(mean P(q), EIG θ flat) = -0.90 (p=0.0024, 8 qtypes)
- per-context Spearman(P(q), EIG θ belief-matched prior): mean -0.80
- menu-8: Spearman(mean P(q), EIG θ flat) = -0.20 (p=0.63)

## Robustness (score definition)
- ΔΔ_alt with lp: -0.634 [-1.448, +0.286]; ΔΔ_echo with lp: +6.280 [+4.237, +8.684]
- ΔΔ_alt with lp_mean: -0.031 [-0.072, +0.018]; ΔΔ_echo with lp_mean: +0.354 [+0.238, +0.488]

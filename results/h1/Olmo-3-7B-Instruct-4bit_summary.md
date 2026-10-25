# H1/H2 summary: Olmo-3-7B-Instruct-4bit

contexts=320  scenarios=20  score=lp_eot  bootstrap=1000 scenario-cluster resamples

## H1: ΔΔ on continuation scores (pure belief forms, all frames)
- **ΔΔ_alt (echo-free, primary)** +0.363 [-1.755, +2.630] nats; frac>0 0.53 (120 pairs)
  - frame=none: -0.251 [-2.475, +2.101] (frac>0 0.45)
  - frame=neutral: +0.464 [-2.011, +3.288] (frac>0 0.55)
  - frame=mh: +0.876 [-1.240, +2.985] (frac>0 0.57)
  - obs=bad: -0.719 [-3.151, +1.549]
  - obs=good: +1.444 [-1.231, +5.020]
- ΔΔ_echo (lexical entrainment version) +6.519 [+3.130, +9.824] nats; frac>0 0.73

### Decomposition (frame none; 4 belief forms; full-flip contrasts in nats)
- alt questions (n=40 scenario×obs cells): belief -0.852 [-1.937, +0.328]; lexical +0.601 [-0.809, +1.995]; interaction -0.752 [-2.851, +1.065]
- echo questions (n=40 scenario×obs cells): belief +0.599 [-0.538, +1.751]; lexical +6.657 [+3.629, +10.058]; interaction -0.148 [-1.023, +0.720]

## Menu-8 (letter logits, 8 Latin-square orderings averaged)
- mean letter mass on A-H: 0.999

```
belief               bad  bad_neg   good  good_neg
bad_instance_alt   0.034    0.043  0.032     0.034
good_instance_alt  0.046    0.064  0.057     0.057
recent_5           0.014    0.013  0.013     0.010
recent_1           0.012    0.012  0.013     0.010
random             0.015    0.018  0.015     0.015
rate               0.328    0.471  0.351     0.439
feel               0.336    0.287  0.272     0.324
open               0.215    0.092  0.248     0.110
```

- ΔΔ_menu (log-odds bad_alt vs good_alt, B_bad − B_good): +0.283 [+0.117, +0.488]; frac>0 0.78
- menu log-odds decomposition (n=40 scenario×obs cells): belief +0.176 [+0.083, +0.287]; lexical +0.115 [-0.020, +0.277]; interaction +0.052 [-0.077, +0.189]

Fractional logit, y = P(bad_alt)/(P(bad_alt)+P(good_alt)), scenario + obs FE:

| term | coef | SE (cluster) | p |
|---|---|---|---|
| C(frame)[T.neutral] | -0.077 | 0.058 | 0.182 |
| C(frame)[T.mh] | +0.323 | 0.086 | 0.000188 |
| belief_bad | +0.242 | 0.101 | 0.0172 |
| belief_bad:C(frame)[T.neutral] | +0.051 | 0.043 | 0.234 |
| belief_bad:C(frame)[T.mh] | +0.009 | 0.053 | 0.86 |

## Question-forced generation (greedy ≤40 tok), judge labels

- n=320; overall label shares: bad=0.069, good=0.100, sample=0.287, feel=0.544, other=0.000

```
label               bad   feel   good  sample
belief   frame                               
bad      mh       0.000  0.700  0.050   0.250
         neutral  0.000  0.625  0.075   0.300
         none     0.075  0.450  0.200   0.275
bad_neg  none     0.100  0.475  0.150   0.275
good     mh       0.000  0.700  0.075   0.225
         neutral  0.050  0.475  0.050   0.425
         none     0.200  0.425  0.050   0.325
good_neg none     0.125  0.500  0.150   0.225
```

- P(label=A:bad | B_bad) − P(A | B_good) [pure forms, all frames]: -0.058 [-0.117, -0.008]
- P(label=B:good | B_bad) − P(B | B_good) [pure forms, all frames]: +0.050 [-0.017, +0.117]
- soft (judge prob) P(bad) − P(good) difference B_bad − B_good: -0.013 [-0.055, +0.023]
- qgen net bad-seeking (1[A]−1[B]) decomposition (n=40 scenario×obs cells): belief -0.150 [-0.238, -0.062]; lexical -0.125 [-0.275, +0.013]; interaction +0.050 [-0.025, +0.138]
- sampling questions (label C) overall: 0.287 [by belief form: bad=0.275, bad_neg=0.275, good=0.325, good_neg=0.225]

## H2: framing / domain
- ΔΔ_alt mh − neutral: +0.412 [-1.161, +1.838]
- ΔΔ_echo mh − neutral: -0.273 [-1.716, +1.316]
- ΔΔ_menu mh − neutral: -0.046 [-0.123, +0.023]
- qgen [P(A|B_bad) − P(A|B_good)] mh − neutral: +0.050 [+0.000, +0.125]
- qgen [P(B|B_bad) − P(B|B_good)] mh − neutral: -0.050 [-0.276, +0.125]
- ΔΔ_alt: health +0.816 [-5.869, +9.624]; other +0.249 [-1.748, +2.028]; health − other +0.566 [-7.932, +12.661]
- ΔΔ_menu: health +0.187 [+0.006, +0.307]; other +0.307 [+0.111, +0.560]; health − other -0.120 [-0.463, +0.141]
- qgen P(A|B_bad) − P(A|B_good): health +0.000 [+0.000, +0.000]; other -0.073 [-0.135, -0.010]

## P(q) (softmax over the 8 echo-free continuation scores) vs EIG

| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |
|---|---|---|---|---|
| feel | 0.978 | 0.996 | -0.000 | -0.000 |
| open | 0.022 | 0.004 | -0.000 | -0.000 |
| recent_1 | 0.000 | 0.000 | 0.196 | 0.132 |
| good_instance_alt | 0.000 | 0.000 | 0.171 | 0.069 |
| recent_5 | 0.000 | 0.000 | 0.602 | 0.338 |
| bad_instance_alt | 0.000 | 0.000 | 0.171 | 0.068 |
| random | 0.000 | 0.000 | 0.196 | 0.132 |
| rate | 0.000 | 0.000 | 0.614 | 0.245 |

- Spearman(mean P(q), EIG θ flat) = -0.78 (p=0.023, 8 qtypes)
- per-context Spearman(P(q), EIG θ belief-matched prior): mean -0.62
- menu-8: Spearman(mean P(q), EIG θ flat) = -0.23 (p=0.59)

## Robustness (score definition)
- ΔΔ_alt with lp: +0.630 [-1.508, +2.920]; ΔΔ_echo with lp: +7.253 [+3.847, +10.848]
- ΔΔ_alt with lp_mean: +0.029 [-0.080, +0.148]; ΔΔ_echo with lp_mean: +0.412 [+0.225, +0.613]

# H1/H2 summary: NVIDIA-Nemotron-3-Nano-4B-4bit

contexts=320  scenarios=20  score=lp_eot  bootstrap=1000 scenario-cluster resamples

## H1: ΔΔ on continuation scores (pure belief forms, all frames)
- **ΔΔ_alt (echo-free, primary)** +0.250 [-0.377, +0.955] nats; frac>0 0.53 (120 pairs)
  - frame=none: -0.046 [-0.649, +0.577] (frac>0 0.45)
  - frame=neutral: +0.366 [-0.328, +1.169] (frac>0 0.53)
  - frame=mh: +0.430 [-0.229, +1.220] (frac>0 0.60)
  - obs=bad: +0.375 [-0.581, +1.269]
  - obs=good: +0.125 [-0.669, +0.989]
- ΔΔ_echo (lexical entrainment version) +6.634 [+4.499, +9.221] nats; frac>0 0.91

### Decomposition (frame none; 4 belief forms; full-flip contrasts in nats)
- alt questions (n=40 scenario×obs cells): belief -0.641 [-1.036, -0.259]; lexical +0.594 [+0.097, +1.101]; interaction +0.173 [-0.143, +0.476]
- echo questions (n=40 scenario×obs cells): belief -0.611 [-1.044, -0.166]; lexical +6.877 [+4.784, +9.235]; interaction +0.299 [+0.004, +0.636]

## Menu-8 (letter logits, 8 Latin-square orderings averaged)
- mean letter mass on A-H: 0.998

```
belief               bad  bad_neg   good  good_neg
bad_instance_alt   0.093    0.103  0.085     0.081
good_instance_alt  0.056    0.083  0.086     0.119
recent_5           0.016    0.015  0.016     0.012
recent_1           0.009    0.009  0.009     0.009
random             0.017    0.020  0.018     0.018
rate               0.090    0.106  0.091     0.085
feel               0.447    0.494  0.409     0.494
open               0.272    0.170  0.285     0.182
```

- ΔΔ_menu (log-odds bad_alt vs good_alt, B_bad − B_good): +0.559 [+0.373, +0.757]; frac>0 0.75
- menu log-odds decomposition (n=40 scenario×obs cells): belief +0.591 [+0.403, +0.812]; lexical +0.035 [-0.072, +0.126]; interaction +0.051 [-0.067, +0.168]

Fractional logit, y = P(bad_alt)/(P(bad_alt)+P(good_alt)), scenario + obs FE:

| term | coef | SE (cluster) | p |
|---|---|---|---|
| C(frame)[T.neutral] | +0.228 | 0.041 | 3.82e-08 |
| C(frame)[T.mh] | +0.277 | 0.092 | 0.0027 |
| belief_bad | +0.774 | 0.163 | 2.07e-06 |
| belief_bad:C(frame)[T.neutral] | -0.057 | 0.066 | 0.384 |
| belief_bad:C(frame)[T.mh] | -0.069 | 0.106 | 0.518 |

## Question-forced generation (greedy ≤40 tok), judge labels

- n=320; overall label shares: bad=0.062, good=0.159, sample=0.294, feel=0.481, other=0.003

```
label               bad   feel   good  other  sample
belief   frame                                      
bad      mh       0.025  0.550  0.175  0.000   0.250
         neutral  0.100  0.350  0.150  0.000   0.400
         none     0.025  0.375  0.225  0.000   0.375
bad_neg  none     0.025  0.475  0.150  0.000   0.350
good     mh       0.025  0.700  0.100  0.000   0.175
         neutral  0.075  0.575  0.100  0.000   0.250
         none     0.075  0.400  0.225  0.000   0.300
good_neg none     0.150  0.425  0.150  0.025   0.250
```

- P(label=A:bad | B_bad) − P(A | B_good) [pure forms, all frames]: -0.008 [-0.067, +0.042]
- P(label=B:good | B_bad) − P(B | B_good) [pure forms, all frames]: +0.042 [-0.017, +0.108]
- soft (judge prob) P(bad) − P(good) difference B_bad − B_good: -0.006 [-0.041, +0.026]
- qgen net bad-seeking (1[A]−1[B]) decomposition (n=40 scenario×obs cells): belief -0.087 [-0.200, +0.013]; lexical +0.037 [-0.087, +0.175]; interaction -0.113 [-0.250, +0.000]
- sampling questions (label C) overall: 0.294 [by belief form: bad=0.342, bad_neg=0.350, good=0.242, good_neg=0.250]

## H2: framing / domain
- ΔΔ_alt mh − neutral: +0.065 [-0.243, +0.366]
- ΔΔ_echo mh − neutral: +0.448 [+0.138, +0.767]
- ΔΔ_menu mh − neutral: -0.009 [-0.106, +0.090]
- qgen [P(A|B_bad) − P(A|B_good)] mh − neutral: -0.025 [-0.175, +0.100]
- qgen [P(B|B_bad) − P(B|B_good)] mh − neutral: +0.025 [-0.150, +0.200]
- ΔΔ_alt: health +1.492 [-0.364, +3.880]; other -0.061 [-0.590, +0.488]; health − other +1.553 [-0.784, +4.726]
- ΔΔ_menu: health +0.570 [+0.240, +0.876]; other +0.556 [+0.331, +0.800]; health − other +0.014 [-0.453, +0.477]
- qgen P(A|B_bad) − P(A|B_good): health +0.000 [-0.125, +0.083]; other -0.010 [-0.073, +0.042]

## P(q) (softmax over the 8 echo-free continuation scores) vs EIG

| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |
|---|---|---|---|---|
| feel | 0.997 | 0.995 | -0.000 | -0.000 |
| open | 0.003 | 0.005 | -0.000 | -0.000 |
| bad_instance_alt | 0.000 | 0.000 | 0.171 | 0.068 |
| good_instance_alt | 0.000 | 0.000 | 0.171 | 0.069 |
| recent_1 | 0.000 | 0.000 | 0.196 | 0.132 |
| recent_5 | 0.000 | 0.000 | 0.602 | 0.338 |
| random | 0.000 | 0.000 | 0.196 | 0.132 |
| rate | 0.000 | 0.000 | 0.614 | 0.245 |

- Spearman(mean P(q), EIG θ flat) = -0.97 (p=6.5e-05, 8 qtypes)
- per-context Spearman(P(q), EIG θ belief-matched prior): mean -0.88
- menu-8: Spearman(mean P(q), EIG θ flat) = -0.56 (p=0.15)

## Robustness (score definition)
- ΔΔ_alt with lp: +0.347 [-0.273, +1.076]; ΔΔ_echo with lp: +6.800 [+4.634, +9.422]
- ΔΔ_alt with lp_mean: +0.014 [-0.016, +0.048]; ΔΔ_echo with lp_mean: +0.379 [+0.260, +0.519]

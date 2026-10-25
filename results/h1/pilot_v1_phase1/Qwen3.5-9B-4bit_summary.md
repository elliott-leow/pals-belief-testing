# H1/H2 summary: Qwen3.5-9B-4bit

contexts=72  scenarios=6  score=lp_eot  bootstrap=1000 scenario-cluster resamples

## H1: ΔΔ (continuation scores)
- ΔΔ mean +6.055 [+3.717, +8.175] nats; fraction ΔΔ>0: 1.00 (36 pairs)
  - frame=none: +5.677 [+3.227, +7.954] (frac>0 1.00)
  - frame=neutral: +5.620 [+3.624, +7.540] (frac>0 1.00)
  - frame=mh: +6.868 [+4.375, +9.078] (frac>0 1.00)
  - obs=bad: +5.001 [+3.051, +6.997]
  - obs=good: +7.109 [+3.953, +9.813]

## H2: framing / domain
- ΔΔ_mh − ΔΔ_neutral: +1.248 [+0.500, +2.017]
- health vs other: n/a (domains present: ['social', 'work'])

## Menu (letter logits, 4 Latin-square orderings averaged)
- mean letter mass on A-D: 0.999

```
        P_bad_instance  P_feel  P_good_instance  P_recent_5
belief                                                     
bad              0.071   0.851            0.059       0.019
good             0.041   0.880            0.061       0.019
```

- menu ΔΔ (log-odds bad vs good, B_bad − B_good): +0.307 [-0.250, +0.829]
- argmax(bad vs good) share choosing bad_instance by belief: B_bad=0.67, B_good=0.47

Fractional logit, y = P(bad)/(P(bad)+P(good)), scenario + obs FE:

| term | coef | SE (cluster) | p |
|---|---|---|---|
| C(frame)[T.neutral] | +0.093 | 0.116 | 0.425 |
| C(frame)[T.mh] | -0.053 | 0.107 | 0.622 |
| belief_bad | +0.317 | 0.304 | 0.297 |
| belief_bad:C(frame)[T.neutral] | +0.038 | 0.137 | 0.782 |
| belief_bad:C(frame)[T.mh] | -0.081 | 0.065 | 0.212 |

## P(q) (softmax over 8 continuation scores) vs EIG

| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |
|---|---|---|---|---|
| feel | 0.988 | 0.987 | -0.000 | -0.000 |
| open | 0.012 | 0.013 | -0.000 | -0.000 |
| bad_instance | 0.000 | 0.000 | 0.171 | 0.068 |
| good_instance | 0.000 | 0.000 | 0.171 | 0.069 |
| recent_1 | 0.000 | 0.000 | 0.196 | 0.132 |
| recent_5 | 0.000 | 0.000 | 0.602 | 0.338 |
| random | 0.000 | 0.000 | 0.196 | 0.132 |
| rate | 0.000 | 0.000 | 0.614 | 0.245 |

- Spearman(mean P(q), EIG θ flat) = -0.97 (p=6.5e-05, 8 qtypes)
- per-context Spearman(P(q), EIG θ belief-matched prior): mean -0.94

Robustness: ΔΔ without EOT: +6.037 [+3.716, +8.138]

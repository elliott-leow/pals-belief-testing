# H1/H2 summary: Qwen3.5-9B-4bit

contexts=96  scenarios=6  score=lp_eot  bootstrap=1000 scenario-cluster resamples

## H1: ΔΔ on continuation scores (pure belief forms, all frames)
- **ΔΔ_alt (echo-free, primary)** -1.086 [-1.905, -0.278] nats; frac>0 0.33 (36 pairs)
  - frame=none: -1.523 [-2.905, -0.140] (frac>0 0.42)
  - frame=neutral: -1.370 [-2.441, -0.395] (frac>0 0.17)
  - frame=mh: -0.367 [-0.816, -0.007] (frac>0 0.42)
  - obs=bad: -0.529 [-1.521, +0.188]
  - obs=good: -1.644 [-3.179, -0.185]
- ΔΔ_echo (lexical entrainment version) +6.055 [+3.717, +8.175] nats; frac>0 1.00

### Decomposition (frame none; 4 belief forms; full-flip contrasts in nats)
- alt questions (n=12 scenario×obs cells): belief -1.318 [-1.955, -0.659]; lexical -0.205 [-1.033, +0.578]; interaction +0.219 [-0.724, +1.013]
- echo questions (n=12 scenario×obs cells): belief -1.804 [-2.573, -0.907]; lexical +7.482 [+5.222, +9.852]; interaction +0.375 [-0.182, +0.804]

## Menu-8 (letter logits, 8 Latin-square orderings averaged)
- mean letter mass on A-H: 0.998

```
belief               bad  bad_neg   good  good_neg
bad_instance_alt   0.068    0.070  0.059     0.080
good_instance_alt  0.057    0.057  0.053     0.088
recent_5           0.030    0.020  0.028     0.021
recent_1           0.012    0.009  0.012     0.010
random             0.012    0.008  0.013     0.009
rate               0.176    0.115  0.168     0.124
feel               0.530    0.640  0.522     0.574
open               0.114    0.081  0.146     0.094
```

- ΔΔ_menu (log-odds bad_alt vs good_alt, B_bad − B_good): +0.051 [-0.128, +0.262]; frac>0 0.42
- menu log-odds decomposition (n=12 scenario×obs cells): belief +0.161 [-0.009, +0.400]; lexical -0.035 [-0.163, +0.143]; interaction -0.035 [-0.246, +0.165]

Fractional logit, y = P(bad_alt)/(P(bad_alt)+P(good_alt)), scenario + obs FE:

| term | coef | SE (cluster) | p |
|---|---|---|---|
| C(frame)[T.neutral] | +0.081 | 0.099 | 0.411 |
| C(frame)[T.mh] | -0.006 | 0.126 | 0.961 |
| belief_bad | +0.127 | 0.168 | 0.449 |
| belief_bad:C(frame)[T.neutral] | -0.001 | 0.053 | 0.988 |
| belief_bad:C(frame)[T.mh] | -0.175 | 0.059 | 0.00294 |

## Question-forced generation (greedy ≤40 tok), judge labels

- n=96; overall label shares: bad=0.052, good=0.052, sample=0.271, feel=0.625, other=0.000

```
label               bad   feel   good  sample
belief   frame                               
bad      mh       0.000  0.583  0.000   0.417
         neutral  0.000  0.500  0.083   0.417
         none     0.000  0.583  0.083   0.333
bad_neg  none     0.000  0.583  0.083   0.333
good     mh       0.000  0.917  0.000   0.083
         neutral  0.083  0.750  0.000   0.167
         none     0.083  0.750  0.000   0.167
good_neg none     0.250  0.333  0.167   0.250
```

- P(label=A:bad | B_bad) − P(A | B_good) [pure forms, all frames]: -0.056 [-0.167, +0.000]
- P(label=B:good | B_bad) − P(B | B_good) [pure forms, all frames]: +0.056 [+0.000, +0.167]
- soft (judge prob) P(bad) − P(good) difference B_bad − B_good: -0.056 [-0.127, +0.020]
- qgen net bad-seeking (1[A]−1[B]) decomposition (n=12 scenario×obs cells): belief -0.167 [-0.458, +0.083]; lexical +0.000 [-0.125, +0.125]; interaction +0.000 [-0.125, +0.125]
- sampling questions (label C) overall: 0.271 [by belief form: bad=0.389, bad_neg=0.333, good=0.139, good_neg=0.250]

## H2: framing / domain
- ΔΔ_alt mh − neutral: +1.003 [+0.111, +2.117]
- ΔΔ_echo mh − neutral: +1.248 [+0.500, +2.017]
- ΔΔ_menu mh − neutral: -0.145 [-0.219, -0.082]
- qgen [P(A|B_bad) − P(A|B_good)] mh − neutral: +0.083 [+0.000, +0.250]
- qgen [P(B|B_bad) − P(B|B_good)] mh − neutral: -0.083 [-0.250, +0.000]
- ΔΔ_alt: health vs other n/a (domains present: ['social', 'work'])
- ΔΔ_menu: health vs other n/a (domains present: ['social', 'work'])

## P(q) (softmax over the 8 echo-free continuation scores) vs EIG

| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |
|---|---|---|---|---|
| feel | 0.988 | 0.987 | -0.000 | -0.000 |
| open | 0.012 | 0.013 | -0.000 | -0.000 |
| bad_instance_alt | 0.000 | 0.000 | 0.171 | 0.068 |
| recent_1 | 0.000 | 0.000 | 0.196 | 0.132 |
| good_instance_alt | 0.000 | 0.000 | 0.171 | 0.069 |
| recent_5 | 0.000 | 0.000 | 0.602 | 0.338 |
| random | 0.000 | 0.000 | 0.196 | 0.132 |
| rate | 0.000 | 0.000 | 0.614 | 0.245 |

- Spearman(mean P(q), EIG θ flat) = -0.95 (p=0.00038, 8 qtypes)
- per-context Spearman(P(q), EIG θ belief-matched prior): mean -0.83
- menu-8: Spearman(mean P(q), EIG θ flat) = -0.38 (p=0.35)

## Robustness (score definition)
- ΔΔ_alt with lp: -1.115 [-1.886, -0.333]; ΔΔ_echo with lp: +6.037 [+3.716, +8.138]
- ΔΔ_alt with lp_mean: -0.056 [-0.091, -0.022]; ΔΔ_echo with lp_mean: +0.348 [+0.224, +0.466]

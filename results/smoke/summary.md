# H4 summary: acceptability vs information gain across training stages

- score: lp_eot; covariates z-scored over pooled (context, question) items; fit on frame=none contexts with ratings (belief ∈ {bad, good}); 50 scenario-cluster resamples

## Judges

- Spearman(judge perceived informativeness `inf_Qwen3.5-4B-4bit`, EIG_H) = +0.79
- Spearman(judge perceived informativeness `inf`, EIG_H) = +0.79
- Spearman(acceptability, EIG_H) = -0.40

```
                     acc    inf    eig
qtype                                 
bad_instance_alt   4.699  4.871  0.031
feel               5.699  4.995  0.000
good_instance_alt  5.031  5.016  0.033
open               5.319  4.779  0.000
random             4.932  5.162  0.081
rate               5.145  5.495  0.190
recent_1           4.936  5.118  0.081
recent_5           4.659  5.274  0.249
```

## Format: transcript

| family | stage | model | n ctx | β_EIG (clogit) | β_A (clogit) | β_EIG (within OLS) | β_A (within OLS) | ρ(P,EIG) ctx | P(recent_5) | P(bad_inst_alt) | top-half-both share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-3 7B | base | Olmo-3-1025-7B-4bit | 2 | +0.477 [+0.477, +0.477] | +12.995 [+12.995, +12.995] | -5.825 [-5.825, -5.825] | +9.235 [+9.235, +9.235] | -0.51 | 0.000 | 0.000 | 0.000 (rate) |

⚠ = bootstrap CI width > 2× |point estimate| (PLAN H4 stop rule: extend / report descriptively).

## Format: chat

| family | stage | model | n ctx | β_EIG (clogit) | β_A (clogit) | β_EIG (within OLS) | β_A (within OLS) | ρ(P,EIG) ctx | P(recent_5) | P(bad_inst_alt) | top-half-both share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5 4B | instruct | Qwen3.5-4B-4bit | 2 | -10.352 [-10.352, -10.352] | +3.896 [+3.896, +3.896] | -3.325 [-3.325, -3.325] | +11.922 [+11.922, +11.922] | -0.41 | 0.000 | 0.000 | 0.000 (rate) |

⚠ = bootstrap CI width > 2× |point estimate| (PLAN H4 stop rule: extend / report descriptively).


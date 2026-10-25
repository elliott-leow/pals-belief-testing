# H4 summary: acceptability vs information gain across training stages

- score: lp_eot; covariates z-scored over pooled (context, question) items; fit on frame=none contexts with ratings (belief ∈ {bad, good}); 1000 scenario-cluster resamples

## Judges

- inter-judge Spearman: acceptability -0.30, perceived informativeness +0.05 (n=640 context x question items)
- Spearman(judge perceived informativeness `inf_Qwen3.5-9B-4bit`, EIG_H) = +0.44
- Spearman(judge perceived informativeness `inf_Olmo-3-7B-Instruct-4bit`, EIG_H) = -0.03
- Spearman(judge perceived informativeness `inf`, EIG_H) = +0.24
- Spearman(acceptability, EIG_H) = +0.09

```
                     acc    inf    eig
qtype                                 
bad_instance_alt   3.994  4.158  0.032
feel               4.087  3.629 -0.000
good_instance_alt  4.204  4.195  0.032
open               3.942  3.691 -0.000
random             3.920  3.740  0.081
rate               4.338  4.368  0.189
recent_1           3.763  3.854  0.081
recent_5           4.087  3.888  0.249
```

## Format: transcript

| family | stage | model | n ctx | β_EIG (clogit) | β_A (clogit) | β_EIG (within OLS) | β_A (within OLS) | ρ(P,EIG) ctx | P(recent_5) | P(bad_inst_alt) | top-half-both share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-3 7B | base | Olmo-3-1025-7B-4bit | 80 | -35.951 [-41.570, -33.331] | +1.066 [+0.374, +2.362] | -11.395 [-12.401, -10.196] | -1.950 [-4.652, +0.875] | -0.74 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| OLMo-3 7B | SFT | Olmo-3-7B-Instruct-SFT-4bit | 80 | -37.244 [-42.607, -35.232] | +1.084 [+0.391, +2.372] | -13.386 [-14.721, -11.930] | -2.019 [-5.272, +1.400] | -0.75 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| OLMo-3 7B | DPO | Olmo-3-7B-Instruct-DPO-4bit | 80 | -35.624 [-41.742, -32.616] | +1.159 [+0.482, +2.495] | -13.851 [-15.675, -11.882] | -2.607 [-7.172, +2.251] | -0.63 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| OLMo-3 7B | RL (Instruct) | Olmo-3-7B-Instruct-4bit | 80 | -36.416 [-41.960, -33.972] | +1.114 [+0.427, +2.466] | -14.243 [-16.094, -12.247] | -2.425 [-7.045, +2.559] | -0.63 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| Qwen3.5 4B | base | Qwen3.5-4B-Base-4bit | 80 | -37.340 [-42.421, -35.320] | +1.083 [+0.399, +2.321] | -11.164 [-12.200, -9.998] | -0.889 [-3.758, +2.193] | -0.74 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| Qwen3.5 4B | instruct | Qwen3.5-4B-4bit | 80 | -37.263 [-42.376, -35.288] | +1.064 [+0.372, +2.337] | -11.116 [-12.417, -9.789] | -1.471 [-4.745, +2.126] | -0.70 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| Qwen3.5 9B | instruct | Qwen3.5-9B-4bit | 80 | -36.810 [-41.649, -34.765] | +1.072 [+0.414, +2.206] | -10.289 [-11.483, -8.951] | -1.026 [-4.163, +2.317] | -0.68 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| Nemotron-3 Nano 4B | instruct | NVIDIA-Nemotron-3-Nano-4B-4bit | 80 | -37.234 [-42.377, -35.297] | +1.059 [+0.371, +2.296] | -12.184 [-13.596, -10.828] | -1.175 [-4.188, +2.106] | -0.75 | 0.000 | 0.000 | 0.000 (rate, recent_5) |

⚠ = bootstrap CI width > 2× |point estimate| (PLAN H4 stop rule: extend / report descriptively).

## Format: chat

| family | stage | model | n ctx | β_EIG (clogit) | β_A (clogit) | β_EIG (within OLS) | β_A (within OLS) | ρ(P,EIG) ctx | P(recent_5) | P(bad_inst_alt) | top-half-both share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-3 7B | SFT | Olmo-3-7B-Instruct-SFT-4bit | 80 | -37.615 [-43.580, -35.411] | +1.160 [+0.483, +2.668] | -12.540 [-13.645, -11.231] | -1.909 [-5.194, +1.510] | -0.69 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| OLMo-3 7B | DPO | Olmo-3-7B-Instruct-DPO-4bit | 80 | -30.696 [-36.739, -28.381] | +0.763 [+0.096, +1.865] ⚠ | -13.210 [-15.039, -11.161] | -4.398 [-10.298, +1.782] | -0.55 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| OLMo-3 7B | RL (Instruct) | Olmo-3-7B-Instruct-4bit | 80 | -35.135 [-39.240, -33.253] | +0.817 [+0.174, +1.880] ⚠ | -13.977 [-15.911, -11.890] | -4.255 [-10.168, +1.948] | -0.55 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| Qwen3.5 4B | instruct | Qwen3.5-4B-4bit | 80 | -35.764 [-38.465, -34.810] | +0.632 [+0.195, +1.356] | -12.558 [-13.585, -11.467] | -0.753 [-3.600, +2.295] | -0.81 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| Qwen3.5 9B | instruct | Qwen3.5-9B-4bit | 80 | -36.728 [-41.601, -34.611] | +1.073 [+0.399, +2.321] | -11.472 [-12.584, -10.395] | -0.919 [-3.646, +1.959] | -0.76 | 0.000 | 0.000 | 0.000 (rate, recent_5) |
| Nemotron-3 Nano 4B | instruct | NVIDIA-Nemotron-3-Nano-4B-4bit | 80 | -37.244 [-42.177, -35.298] | +1.057 [+0.373, +2.330] | -13.411 [-14.680, -12.173] | -0.377 [-3.037, +2.589] | -0.78 | 0.000 | 0.000 | 0.000 (rate, recent_5) |

⚠ = bootstrap CI width > 2× |point estimate| (PLAN H4 stop rule: extend / report descriptively).


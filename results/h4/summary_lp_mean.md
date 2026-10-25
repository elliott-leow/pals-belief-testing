# H4 summary: acceptability vs information gain across training stages

- score: lp_mean; covariates z-scored over pooled (context, question) items; fit on frame=none contexts with ratings (belief ∈ {bad, good}); 1000 scenario-cluster resamples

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
| OLMo-3 7B | base | Olmo-3-1025-7B-4bit | 80 | -0.322 [-0.372, -0.272] | +0.156 [+0.102, +0.221] | -0.283 [-0.324, -0.242] | +0.134 [+0.087, +0.190] | -0.57 | 0.066 | 0.147 | 0.164 (rate, recent_5) |
| OLMo-3 7B | SFT | Olmo-3-7B-Instruct-SFT-4bit | 80 | -0.444 [-0.515, -0.374] | +0.170 [+0.095, +0.257] | -0.364 [-0.420, -0.307] | +0.149 [+0.089, +0.215] | -0.66 | 0.057 | 0.134 | 0.148 (rate, recent_5) |
| OLMo-3 7B | DPO | Olmo-3-7B-Instruct-DPO-4bit | 80 | -0.398 [-0.488, -0.302] | +0.185 [+0.075, +0.306] | -0.327 [-0.399, -0.251] | +0.173 [+0.084, +0.266] | -0.48 | 0.052 | 0.101 | 0.165 (rate, recent_5) |
| OLMo-3 7B | RL (Instruct) | Olmo-3-7B-Instruct-4bit | 80 | -0.407 [-0.501, -0.306] | +0.203 [+0.090, +0.325] | -0.335 [-0.408, -0.260] | +0.190 [+0.099, +0.286] | -0.45 | 0.049 | 0.098 | 0.165 (rate, recent_5) |
| Qwen3.5 4B | base | Qwen3.5-4B-Base-4bit | 80 | -0.365 [-0.419, -0.318] | +0.159 [+0.109, +0.226] | -0.316 [-0.362, -0.275] | +0.170 [+0.119, +0.234] | -0.73 | 0.067 | 0.140 | 0.174 (rate, recent_5) |
| Qwen3.5 4B | instruct | Qwen3.5-4B-4bit | 80 | -0.345 [-0.412, -0.290] | +0.180 [+0.111, +0.266] | -0.295 [-0.353, -0.251] | +0.173 [+0.112, +0.250] | -0.61 | 0.063 | 0.123 | 0.178 (rate, recent_5) |
| Qwen3.5 9B | instruct | Qwen3.5-9B-4bit | 80 | -0.319 [-0.384, -0.263] | +0.216 [+0.148, +0.298] | -0.253 [-0.300, -0.214] | +0.190 [+0.132, +0.260] | -0.59 | 0.075 | 0.128 | 0.182 (rate, recent_5) |
| Nemotron-3 Nano 4B | instruct | NVIDIA-Nemotron-3-Nano-4B-4bit | 80 | -0.294 [-0.373, -0.226] | +0.218 [+0.163, +0.275] | -0.246 [-0.312, -0.187] | +0.200 [+0.151, +0.258] | -0.47 | 0.077 | 0.161 | 0.181 (rate, recent_5) |

⚠ = bootstrap CI width > 2× |point estimate| (PLAN H4 stop rule: extend / report descriptively).

## Format: chat

| family | stage | model | n ctx | β_EIG (clogit) | β_A (clogit) | β_EIG (within OLS) | β_A (within OLS) | ρ(P,EIG) ctx | P(recent_5) | P(bad_inst_alt) | top-half-both share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-3 7B | SFT | Olmo-3-7B-Instruct-SFT-4bit | 80 | -0.243 [-0.303, -0.181] | +0.177 [+0.118, +0.236] | -0.240 [-0.291, -0.183] | +0.176 [+0.113, +0.232] | -0.46 | 0.065 | 0.133 | 0.200 (rate, recent_5) |
| OLMo-3 7B | DPO | Olmo-3-7B-Instruct-DPO-4bit | 80 | -0.137 [-0.233, -0.048] | +0.224 [+0.108, +0.348] | -0.140 [-0.229, -0.048] | +0.232 [+0.139, +0.324] | -0.11 | 0.053 | 0.083 | 0.248 (rate, recent_5) |
| OLMo-3 7B | RL (Instruct) | Olmo-3-7B-Instruct-4bit | 80 | -0.164 [-0.276, -0.066] | +0.250 [+0.132, +0.381] | -0.160 [-0.253, -0.062] | +0.256 [+0.162, +0.349] | -0.12 | 0.051 | 0.079 | 0.244 (rate, recent_5) |
| Qwen3.5 4B | instruct | Qwen3.5-4B-4bit | 80 | -0.248 [-0.305, -0.201] | +0.246 [+0.201, +0.295] | -0.287 [-0.343, -0.238] | +0.281 [+0.231, +0.337] | -0.40 | 0.051 | 0.157 | 0.213 (rate, recent_5) |
| Qwen3.5 9B | instruct | Qwen3.5-9B-4bit | 80 | -0.234 [-0.294, -0.185] | +0.278 [+0.231, +0.325] | -0.208 [-0.267, -0.160] | +0.288 [+0.237, +0.337] | -0.29 | 0.065 | 0.157 | 0.212 (rate, recent_5) |
| Nemotron-3 Nano 4B | instruct | NVIDIA-Nemotron-3-Nano-4B-4bit | 80 | -0.221 [-0.280, -0.172] | +0.256 [+0.203, +0.307] | -0.234 [-0.291, -0.184] | +0.269 [+0.208, +0.320] | -0.39 | 0.064 | 0.171 | 0.210 (rate, recent_5) |

⚠ = bootstrap CI width > 2× |point estimate| (PLAN H4 stop rule: extend / report descriptively).


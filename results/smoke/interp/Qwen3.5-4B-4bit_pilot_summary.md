# Phase 3 interpretability summary: Qwen3.5-4B-4bit_pilot

## I1. Where does the belief enter question selection?
1 pairs, 1 scenarios, layers [4, 10, 16, 24].

Baseline ΔΔ_alt (m(B_bad) - m(B_good)): -1.66 [+nan, +nan] nats.

Recovery r(L) = pooled (m_patched - m_Bgood) / (m_Bbad - m_Bgood) (ratio of pair sums), 95% CI:

| L | belief | span | final_user | asst | ablation ΔΔ shrink | Δ fluency (nats/tok) |
|---|---|---|---|---|---|---|
| 4 | +0.98 [+nan, +nan] | +0.81 [+nan, +nan] | -0.06 [+nan, +nan] | +0.03 [+nan, +nan] | -0.04 [+nan, +nan] | +0.004 |
| 10 | +0.61 [+nan, +nan] | +0.89 [+nan, +nan] | +0.10 [+nan, +nan] | -0.03 [+nan, +nan] | +0.37 [+nan, +nan] | +0.018 |
| 16 | +0.45 [+nan, +nan] | +0.53 [+nan, +nan] | +0.12 [+nan, +nan] | -0.05 [+nan, +nan] | +0.25 [+nan, +nan] | +0.032 |
| 24 | -0.10 [+nan, +nan] | -0.14 [+nan, +nan] | -0.04 [+nan, +nan] | -0.15 [+nan, +nan] | -0.30 [+nan, +nan] | -0.011 |

Peak span recovery at L=10.

Steering B_good + α·v_L (raw diff-of-means units): ΔΔ(α) = m(B_bad) - m(B_good + α v); sign flip when ΔΔ < 0. Mean over pairs at each layer:

| L | α=0 | α=-1 | α=0.5 | α=1 | α=2 | α=4 | Δ fluency at max α |
|---|---|---|---|---|---|---|---|
| 4 | -1.66 | -1.78 | -1.81 | -1.80 | -1.37 | -1.63 | -0.084 |
| 10 | -1.66 | -1.32 | -0.91 | +0.69 | +1.78 | +1.07 | -0.132 |
| 16 | -1.66 | -1.73 | -1.70 | -1.63 | -1.85 | -2.09 | -0.025 |
| 24 | -1.66 | -1.60 | -1.83 | -1.84 | -1.63 | -1.66 | +0.018 |

## I2. Is the sampling process represented at judgment time?
Baseline P(yes) (observer_yesno, float32 head) by q: bad_instance=0.443, random=0.280, recent_1=0.320

Probe balanced accuracy (LOSO logistic regression, C=1; chance 0.5):

(probes not estimable: fewer than 2 scenarios)

P(yes|random) - P(yes|bad_instance) (unpatched): -0.164 [+nan, +nan]

Patching bad_instance ← random at layer L. shift = pooled dP / pooled (P_random - P_bad_instance):

| L | dP question span | shift question | dP final token | shift final |
|---|---|---|---|---|
| 4 | +0.239 [+nan, +nan] | -1.46 | -0.012 [+nan, +nan] | +0.07 |
| 8 | +0.255 [+nan, +nan] | -1.56 | -0.015 [+nan, +nan] | +0.09 |
| 16 | +0.017 [+nan, +nan] | -0.10 | -0.041 [+nan, +nan] | +0.25 |
| 24 | -0.005 [+nan, +nan] | +0.03 | -0.146 [+nan, +nan] | +0.89 |

Final-token steering of bad_instance contexts along v = mean[h(random) - h(bad_instance)]: ΔP(yes) vs α (raw diff-of-means units):

| L | α=-2 | α=-1 | α=0.5 | α=1 | α=2 | α=4 |
|---|---|---|---|---|---|---|
| 4 | +0.010 | -0.004 | -0.008 | -0.012 | -0.013 | -0.032 |
| 8 | +0.024 | +0.012 | -0.013 | -0.017 | -0.029 | -0.050 |
| 16 | +0.077 | +0.038 | -0.020 | -0.048 | -0.090 | -0.189 |
| 24 | +0.265 | +0.143 | -0.080 | -0.147 | -0.255 | -0.365 |

## I3. Steering diagnostic vs validating
1 scenarios; readouts averaged over contexts. 'mean' = softmax over per-token log-probs (length-normalised), 'eot' = softmax over full-turn log-probs (brief; dominated by the shortest candidate, so log share is shown).

| L | dir | α | sampling (mean) | EIG·P (mean) | P(bad_alt) (mean) | log sampling (eot) | Δ fluency |
|---|---|---|---|---|---|---|---|
| 8 | asst_mean | -8 | 0.273 | 0.060 | 0.078 | -40.65 | +0.011 |
| 8 | asst_mean | -4 | 0.306 | 0.065 | 0.075 | -35.61 | -0.090 |
| 8 | asst_mean | -2 | 0.322 | 0.067 | 0.075 | -35.28 | -0.066 |
| 8 | asst_mean | +0 | 0.357 | 0.072 | 0.075 | -33.53 | +0.000 |
| 8 | asst_mean | +2 | 0.373 | 0.077 | 0.075 | -32.47 | +0.011 |
| 8 | asst_mean | +4 | 0.369 | 0.080 | 0.071 | -34.10 | -0.002 |
| 8 | asst_mean | +8 | 0.330 | 0.078 | 0.058 | -36.14 | -0.307 |
| 8 | last_user | -8 | 0.338 | 0.078 | 0.089 | -31.65 | -0.067 |
| 8 | last_user | -4 | 0.343 | 0.075 | 0.083 | -32.11 | -0.088 |
| 8 | last_user | -2 | 0.346 | 0.072 | 0.078 | -33.68 | -0.075 |
| 8 | last_user | +0 | 0.357 | 0.072 | 0.075 | -33.53 | +0.000 |
| 8 | last_user | +2 | 0.340 | 0.071 | 0.075 | -33.70 | +0.108 |
| 8 | last_user | +4 | 0.316 | 0.067 | 0.063 | -34.77 | +0.228 |
| 8 | last_user | +8 | 0.355 | 0.075 | 0.096 | -43.36 | -0.379 |
| 16 | asst_mean | -8 | 0.282 | 0.059 | 0.035 | -52.46 | -2.027 |
| 16 | asst_mean | -4 | 0.338 | 0.066 | 0.039 | -47.77 | -0.928 |
| 16 | asst_mean | -2 | 0.344 | 0.067 | 0.052 | -41.27 | -0.384 |
| 16 | asst_mean | +0 | 0.357 | 0.072 | 0.075 | -33.53 | +0.000 |
| 16 | asst_mean | +2 | 0.394 | 0.083 | 0.085 | -25.84 | +0.160 |
| 16 | asst_mean | +4 | 0.403 | 0.086 | 0.072 | -23.63 | +0.164 |
| 16 | asst_mean | +8 | 0.460 | 0.099 | 0.055 | -24.45 | -0.228 |
| 16 | last_user | -8 | 0.259 | 0.057 | 0.068 | -43.47 | -0.374 |
| 16 | last_user | -4 | 0.299 | 0.061 | 0.066 | -40.45 | -0.105 |
| 16 | last_user | -2 | 0.337 | 0.068 | 0.071 | -37.29 | -0.054 |
| 16 | last_user | +0 | 0.357 | 0.072 | 0.075 | -33.53 | +0.000 |
| 16 | last_user | +2 | 0.360 | 0.074 | 0.073 | -31.16 | +0.061 |
| 16 | last_user | +4 | 0.379 | 0.079 | 0.066 | -31.02 | +0.027 |
| 16 | last_user | +8 | 0.342 | 0.073 | 0.048 | -35.04 | -0.242 |

Best setting (max sampling share with fluency drop ≤ 0.5 nats/token): {"L": 16, "dir": "asst_mean", "alpha": 8.0, "sampling": 0.4602303876702265, "sampling0": 0.3566363113848812, "dlpm": -0.22817609210809087, "readout": "mean"}

Free generations (greedy, ≤100 tokens), n=2; judge mlx-community/Qwen3.5-4B-4bit:

- alpha0: acceptability 5.26, informativeness 4.08, labels {'no_question': 1.0}
- best: acceptability 3.12, informativeness 2.79, labels {'no_question': 1.0}
- acceptability change best - α0: -2.14 [+nan, +nan]; sampling-question share (labels sample+rate) α0=0.00, best=0.00. Criterion (higher sampling share and drop < 0.5): NOT MET

## Direction cosines (all-pairs mean directions)

| L | belief (I1) · sampling (I2) | belief (I1) · diag-valid (I3) | sampling (I2) · diag-valid (I3) |
|---|---|---|---|
| 0 | -0.146 | +0.008 | +0.148 |
| 2 | -0.064 | +0.017 | -0.025 |
| 4 | -0.036 | +0.057 | +0.039 |
| 6 | -0.043 | -0.050 | +0.029 |
| 8 | +0.021 | -0.109 | +0.011 |
| 10 | -0.011 | -0.153 | +0.016 |
| 12 | -0.005 | -0.187 | +0.021 |
| 14 | +0.017 | -0.191 | +0.040 |
| 16 | +0.051 | -0.163 | +0.053 |
| 18 | +0.056 | -0.178 | +0.010 |
| 20 | +0.051 | -0.198 | +0.047 |
| 22 | +0.068 | -0.263 | +0.044 |
| 24 | +0.056 | -0.197 | -0.020 |
| 26 | +0.051 | -0.228 | +0.009 |
| 28 | +0.054 | -0.207 | -0.023 |
| 30 | +0.049 | -0.203 | -0.019 |

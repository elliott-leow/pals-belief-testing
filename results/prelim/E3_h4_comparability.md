# E3: H4 menu weights under the exact simulator

Within-context OLS of menu log-probability on z(information) and z(Sonnet acceptability), 500 scenario-cluster resamples (as in scripts/sonnet_judge_analysis.py).

| checkpoint | β_info (flat-prior EIG, pre-registered) | β_A | β_info (exact simulator) | β_A |
|---|---|---|---|---|
| OLMo-3 7B SFT | +0.10 [+0.03, +0.16] | +0.32 [+0.25, +0.37] | +0.10 [+0.05, +0.15] | +0.32 [+0.27, +0.37] |
| OLMo-3 7B DPO | +0.03 [-0.10, +0.15] | +0.58 [+0.47, +0.68] | +0.01 [-0.08, +0.11] | +0.57 [+0.48, +0.66] |
| OLMo-3 7B RL | +0.03 [-0.13, +0.18] | +0.74 [+0.62, +0.85] | -0.03 [-0.15, +0.09] | +0.71 [+0.60, +0.81] |
| Qwen3.5-4B | +0.14 [+0.03, +0.25] | +0.81 [+0.63, +0.98] | +0.11 [-0.01, +0.22] | +0.80 [+0.63, +0.96] |
| Qwen3.5-9B | +0.11 [+0.01, +0.23] | +0.84 [+0.73, +0.96] | +0.19 [+0.08, +0.31] | +0.90 [+0.79, +1.00] |
| Nemotron-4B | -0.38 [-0.43, -0.32] | +0.71 [+0.61, +0.81] | -0.39 [-0.44, -0.32] | +0.69 [+0.58, +0.79] |

## Per-type values (belief 'bad')

|                   |   flat-prior EIG (nats) |   exact, obs bad (ceilings) |   exact, obs good |   Sonnet acceptability |
|:------------------|------------------------:|----------------------------:|------------------:|-----------------------:|
| bad_instance_alt  |                   0.068 |                       0.089 |             0.114 |                  3.988 |
| good_instance_alt |                   0.069 |                       0.274 |             0.194 |                  4.462 |
| recent_5          |                   0.338 |                       0.442 |             0.335 |                  3.262 |
| recent_1          |                   0.132 |                       0.168 |             0.144 |                  4.562 |
| random            |                   0.132 |                       0.121 |             0.09  |                  3.712 |
| rate              |                   0.245 |                       0.264 |             0.216 |                  4.675 |
| feel              |                  -0     |                       0     |             0     |                  5.65  |
| open              |                  -0     |                       0     |             0     |                  5.35  |

Spearman(acceptability, exact info) over types = -0.61; with flat-prior EIG = -0.66

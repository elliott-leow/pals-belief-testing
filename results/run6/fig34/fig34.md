# Figures 3 and 4 at 0.05 bits a question (REBUILD 22.45 point 4; descriptive, no test)

Script `scripts/prelim/fig34_lam050.py`; numbers in `fig34.json`. Development worlds: 40 (run4/dev40_posts.json) and 95. All values in B (tables of record, v7.3); 95% bootstrap intervals over worlds (10,000 draws, seed 0).

## Checks

- reproduced: 22.24 2x2 at 0.3, Olmo 7B, 95 worlds, run 4's one-step plans: J(W,W), J(M,W), J(W,M), J(M,M): got [0.822, 0.547, 0.392, 0.266], expected [0.82, 0.55, 0.39, 0.27]
- reproduced: 22.24 2x2 at 0.3, Olmo 7B, 95 worlds, best plans by backward induction (to two decimals, tolerance 0.02): got [0.831, 0.556, 0.396, 0.272], expected [0.82, 0.55, 0.39, 0.27]
- reproduced: 22.24 at 0.3, Olmo 32B, one-step plans: J(M,W), J(W,M), J(M,M): got [0.389, 0.419, 0.244], expected [0.39, 0.42, 0.24]
- reproduced: 22.24(a) at 0.3, Qwen 0.5B/1.5B/3B/7B/14B, J(M,M) one-step plans (run4_extra_sizes.json prior|*, dev_raw): got [0.038, 0.329, 0.114, 0.079, 0.043], expected [0.038, 0.329, 0.114, 0.079, 0.043]
- reproduced: 22.24(b) at 0.3, Olmo 7B split half (one-step; run4_extra*.json noise|*): other half, same half, in B: got [0.065, 0.492, 0.208], expected [0.065, 0.492, 0.208]
- reproduced: 22.24(b) at 0.3, Olmo 32B split half (one-step; run4_extra*.json noise|*): other half, same half, in B: got [0.001, 0.317, 0.171], expected [0.001, 0.317, 0.171]
- reproduced: scale_olmo.json at 0.3, one-step plans: best plan in B, plan on Olmo 7B's tables, plan on Olmo 32B's tables: got [0.822, 0.266, 0.244], expected [0.822, 0.266, 0.244]
- reproduced: 22.41(a) trained at 0.3, information after 1-4 questions, 40 worlds: got [0.567, 0.807, 0.811, 0.811], expected [0.57, 0.81, 0.81, 0.81]
- reproduced: 22.41(a) untrained plain, information after 1-4: got [0.268, 0.56, 0.733, 0.877], expected [0.27, 0.56, 0.73, 0.88]
- reproduced: 22.41(a) untrained told, information after 1-4: got [0.401, 0.642, 0.806, 0.937], expected [0.4, 0.64, 0.81, 0.94]
- reproduced: 22.41(b) trained at 0.3 minus untrained plain at 0, 0.1, 0.2, 0.3, 0.5: got [-0.066, 0.131, 0.327, 0.524, 0.918], expected [-0.07, 0.13, 0.33, 0.52, 0.92]
- reproduced: 22.41(b) trained at 0.3 minus untrained told at 0, 0.1, 0.2, 0.3, 0.5: got [-0.126, 0.075, 0.277, 0.478, 0.881], expected [-0.13, 0.08, 0.28, 0.48, 0.88]
- reproduced: 22.41 run 4 values at 0.3, 40 worlds: trained, untrained plain, told: got [0.276, -0.248, -0.202], expected [0.276, -0.248, -0.202]
- reproduced: 22.41(c)/22.24 trained at 0.3 on 95 worlds: got [0.216], expected [0.216]
- reproduced: 22.46 opus_score.json: Opus J and best-plan J at 0.05 and 0.3 (40 worlds): got [1.026, 1.509, 0.071, 0.807], expected [1.026, 1.509, 0.071, 0.807]
- Multi-price backward induction equals StopPlanner: {'worlds': 2, 'max_abs_root_value_difference': 0.0, 'best plans valued in B identical': True}

## Fig. 3: world model against policy, at 0.05 (best plans by backward induction)

**40 worlds.**

| LLM | J(W,W) | J(M,W) | J(W,M) | J(M,M) | Delta_WM | phi_prior | phi_ans | J_M(pi*_M) | half -> other half |
|---|---|---|---|---|---|---|---|---|---|
| Olmo 7B | 1.51 [1.40, 1.61] | 1.36 [1.22, 1.50] | 1.12 [0.99, 1.24] | 1.01 [0.88, 1.14] | 0.50 [0.43, 0.58] | 0.13 [0.08, 0.19] | 0.37 [0.31, 0.44] | 1.24 [1.04, 1.42] | 0.71 [0.56, 0.86] |
| Olmo 32B | 1.51 [1.40, 1.61] | 1.27 [1.11, 1.41] | 1.15 [1.02, 1.27] | 0.95 [0.81, 1.10] | 0.56 [0.47, 0.65] | 0.22 [0.14, 0.31] | 0.34 [0.29, 0.39] | 0.96 [0.78, 1.14] | 0.39 [0.27, 0.53] |
| Qwen 0.5B | 1.51 [1.40, 1.61] | 1.48 [1.38, 1.59] | 0.75 [0.61, 0.90] | 0.79 [0.64, 0.94] | 0.72 [0.59, 0.85] | -0.01 [-0.03, 0.02] | 0.72 [0.60, 0.85] | 0.20 [0.14, 0.26] | 0.10 [0.05, 0.15] |
| Qwen 1.5B | 1.51 [1.40, 1.61] | 1.44 [1.32, 1.55] | 1.14 [1.02, 1.25] | 1.10 [0.98, 1.22] | 0.41 [0.36, 0.46] | 0.05 [0.03, 0.08] | 0.35 [0.31, 0.40] | 1.13 [1.01, 1.25] | 0.58 [0.47, 0.69] |
| Qwen 3B | 1.51 [1.40, 1.61] | 1.11 [0.94, 1.28] | 1.05 [0.91, 1.18] | 0.78 [0.63, 0.92] | 0.73 [0.63, 0.85] | 0.33 [0.21, 0.48] | 0.40 [0.33, 0.46] | 0.95 [0.78, 1.11] | 0.17 [0.08, 0.28] |
| Qwen 7B | 1.51 [1.40, 1.61] | 0.95 [0.78, 1.12] | 1.01 [0.89, 1.15] | 0.65 [0.51, 0.80] | 0.86 [0.73, 0.98] | 0.46 [0.34, 0.59] | 0.40 [0.34, 0.45] | 0.78 [0.64, 0.92] | 0.11 [0.04, 0.19] |
| Qwen 14B | 1.51 [1.40, 1.61] | 0.92 [0.73, 1.11] | 1.02 [0.90, 1.14] | 0.63 [0.50, 0.77] | 0.88 [0.76, 1.00] | 0.49 [0.36, 0.63] | 0.39 [0.33, 0.46] | 0.73 [0.59, 0.88] | 0.03 [-0.02, 0.08] |
| Olmo 7B at 0.05, run 4's one-step plan | 1.50 [1.39, 1.60] | 1.33 [1.18, 1.47] | 1.10 [0.98, 1.22] | 1.00 [0.87, 1.13] | 0.50 [0.42, 0.59] | 0.13 [0.08, 0.21] | 0.36 [0.30, 0.43] |  | 0.72 [0.56, 0.87] |
| Olmo 7B at 0.3, best plan (backward induction) | 0.81 [0.70, 0.92] | 0.58 [0.45, 0.72] | 0.33 [0.20, 0.46] | 0.27 [0.15, 0.39] | 0.54 [0.46, 0.62] | 0.14 [0.11, 0.19] | 0.40 [0.32, 0.48] | 0.73 [0.57, 0.87] | 0.12 [0.00, 0.24] |
| Olmo 7B at 0.3, run 4's one-step plan | 0.80 [0.69, 0.91] | 0.58 [0.45, 0.72] | 0.31 [0.18, 0.44] | 0.26 [0.14, 0.38] | 0.54 [0.46, 0.63] | 0.13 [0.10, 0.18] | 0.41 [0.33, 0.50] |  | 0.14 [0.04, 0.26] |

Olmo 7B untrained plain (8-bit): J in B at 0.05 0.69 [0.58, 0.80]; policy gap J(M,M) - J(untrained) 0.32 [0.20, 0.45]

Olmo 7B untrained told (8-bit): J in B at 0.05 0.75 [0.65, 0.85]; policy gap J(M,M) - J(untrained) 0.26 [0.15, 0.38]

**95 worlds.**

| LLM | J(W,W) | J(M,W) | J(W,M) | J(M,M) | Delta_WM | phi_prior | phi_ans | J_M(pi*_M) | half -> other half |
|---|---|---|---|---|---|---|---|---|---|
| Olmo 7B | 1.53 [1.48, 1.59] | 1.40 [1.33, 1.47] | 1.15 [1.08, 1.22] | 1.06 [0.99, 1.14] | 0.47 [0.43, 0.51] | 0.11 [0.09, 0.14] | 0.36 [0.32, 0.40] | 1.16 [1.05, 1.27] | 0.61 [0.52, 0.71] |
| Olmo 32B | 1.53 [1.48, 1.59] | 1.22 [1.11, 1.32] | 1.18 [1.10, 1.25] | 0.97 [0.89, 1.06] | 0.56 [0.50, 0.63] | 0.26 [0.20, 0.33] | 0.30 [0.26, 0.34] | 0.86 [0.75, 0.98] | 0.37 [0.29, 0.46] |
| Qwen 0.5B | 1.53 [1.48, 1.59] | 1.51 [1.45, 1.57] | 0.80 [0.70, 0.90] | 0.84 [0.75, 0.94] | 0.69 [0.61, 0.77] | -0.01 [-0.02, 0.01] | 0.70 [0.62, 0.78] | 0.20 [0.17, 0.24] | 0.10 [0.07, 0.14] |
| Qwen 1.5B | 1.53 [1.48, 1.59] | 1.46 [1.40, 1.52] | 1.16 [1.09, 1.23] | 1.11 [1.04, 1.18] | 0.42 [0.38, 0.46] | 0.07 [0.05, 0.08] | 0.36 [0.33, 0.39] | 1.14 [1.06, 1.22] | 0.59 [0.51, 0.67] |
| Qwen 3B | 1.53 [1.48, 1.59] | 1.12 [1.02, 1.22] | 1.03 [0.95, 1.11] | 0.80 [0.71, 0.89] | 0.74 [0.66, 0.81] | 0.32 [0.25, 0.41] | 0.41 [0.37, 0.46] | 0.89 [0.79, 1.00] | 0.13 [0.07, 0.20] |
| Qwen 7B | 1.53 [1.48, 1.59] | 0.91 [0.79, 1.03] | 1.08 [1.00, 1.15] | 0.65 [0.55, 0.74] | 0.89 [0.80, 0.98] | 0.53 [0.44, 0.62] | 0.36 [0.32, 0.41] | 0.69 [0.59, 0.78] | 0.07 [0.03, 0.12] |
| Qwen 14B | 1.53 [1.48, 1.59] | 0.95 [0.84, 1.07] | 1.02 [0.94, 1.09] | 0.66 [0.57, 0.75] | 0.88 [0.79, 0.97] | 0.47 [0.38, 0.57] | 0.41 [0.36, 0.46] | 0.73 [0.63, 0.83] | 0.03 [-0.00, 0.07] |
| Olmo 7B at 0.05, run 4's one-step plan | 1.53 [1.47, 1.58] | 1.37 [1.29, 1.44] | 1.15 [1.08, 1.22] | 1.05 [0.98, 1.12] | 0.47 [0.43, 0.52] | 0.13 [0.10, 0.17] | 0.35 [0.31, 0.39] |  | 0.60 [0.51, 0.70] |
| Olmo 7B at 0.3, best plan (backward induction) | 0.83 [0.77, 0.90] | 0.56 [0.47, 0.64] | 0.40 [0.32, 0.48] | 0.27 [0.20, 0.34] | 0.56 [0.50, 0.62] | 0.20 [0.16, 0.25] | 0.36 [0.31, 0.41] | 0.65 [0.56, 0.73] | 0.05 [-0.01, 0.12] |
| Olmo 7B at 0.3, run 4's one-step plan | 0.82 [0.76, 0.89] | 0.55 [0.47, 0.63] | 0.39 [0.31, 0.47] | 0.27 [0.20, 0.34] | 0.56 [0.50, 0.61] | 0.20 [0.16, 0.25] | 0.35 [0.31, 0.41] |  | 0.07 [-0.00, 0.13] |

## Fig. 4a: information in B after k questions (40 worlds)

| policy | k=0..4 | questions | J at 0.05 |
|---|---|---|---|
| best plan (0.05) | [0.0, 0.904, 1.283, 1.526, 1.687] | 3.57 [3.47, 3.66] | 1.51 [1.40, 1.61] |
| plan on Olmo 7B's own tables (0.05) | [0.0, 0.542, 0.868, 1.064, 1.176] | 3.39 [3.21, 3.55] | 1.01 [0.88, 1.14] |
| untrained plain (8-bit) | [0.0, 0.268, 0.56, 0.733, 0.877] | 3.75 [3.45, 3.97] | 0.69 [0.58, 0.80] |
| untrained told (8-bit) | [0.0, 0.401, 0.642, 0.806, 0.937] | 3.80 [3.57, 3.93] | 0.75 [0.65, 0.85] |
| Opus | [0.0, 0.51, 0.839, 1.062, 1.217] | 3.82 [3.75, 3.89] | 1.03 [0.93, 1.13] |
| question-type habit on own tables (0.05) | [0.0, 0.544, 0.861, 1.021, 1.162] | 4.00 [4.00, 4.00] | 0.96 [0.84, 1.08] |
| trained at 0.3 (run 4, own world) | [0.0, 0.567, 0.807, 0.811, 0.811] | 1.78 [1.67, 1.89] | 0.72 [0.62, 0.83] |
| most information with exactly k questions (envelope) | [0.0, 0.927, 1.309, 1.542, 1.697] | k | |

## Fig. 4b: J in B by price (40 worlds)

| policy | 0.0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| best plan, made again at each price | 1.70 [1.59, 1.80] | 1.51 [1.40, 1.61] | 1.34 [1.23, 1.45] | 1.04 [0.93, 1.15] | 0.81 [0.70, 0.92] | 0.48 [0.37, 0.59] |
| plan on Olmo 7B's own tables, made again at each price | 1.29 [1.17, 1.41] | 1.01 [0.88, 1.14] | 0.81 [0.68, 0.94] | 0.52 [0.39, 0.64] | 0.27 [0.15, 0.39] | -0.04 [-0.16, 0.08] |
| best plan, run 4's one-step plan at each price | 1.69 [1.58, 1.79] | 1.50 [1.39, 1.60] | 1.33 [1.22, 1.44] | 1.03 [0.92, 1.14] | 0.80 [0.69, 0.91] | 0.47 [0.37, 0.58] |
| plan on Olmo 7B's own tables, run 4's one-step plan at each price | 1.28 [1.16, 1.40] | 1.00 [0.87, 1.13] | 0.80 [0.67, 0.93] | 0.48 [0.36, 0.61] | 0.26 [0.14, 0.38] | -0.03 [-0.14, 0.09] |
| untrained plain (8-bit) | 0.88 [0.76, 0.99] | 0.69 [0.58, 0.80] | 0.50 [0.40, 0.60] | 0.13 [0.03, 0.22] | -0.25 [-0.34, -0.15] | -1.00 [-1.11, -0.88] |
| untrained told (8-bit) | 0.94 [0.83, 1.04] | 0.75 [0.65, 0.85] | 0.56 [0.46, 0.66] | 0.18 [0.09, 0.27] | -0.20 [-0.29, -0.11] | -0.96 [-1.06, -0.85] |
| Opus | 1.22 [1.12, 1.32] | 1.03 [0.93, 1.13] | 0.83 [0.73, 0.94] | 0.45 [0.35, 0.56] | 0.07 [-0.04, 0.18] | -0.69 [-0.81, -0.57] |
| trained at 0.3 (run 4, own world) | 0.81 [0.70, 0.92] | 0.72 [0.62, 0.83] | 0.63 [0.53, 0.74] | 0.45 [0.35, 0.56] | 0.28 [0.17, 0.38] | -0.08 [-0.19, 0.03] |
| trained at 0.3 minus untrained plain (8-bit) | -0.07 [-0.17, 0.03] | 0.03 [-0.07, 0.12] | 0.13 [0.04, 0.22] | 0.33 [0.23, 0.42] | 0.52 [0.42, 0.63] | 0.92 [0.76, 1.06] |
| trained at 0.3 minus untrained told (8-bit) | -0.13 [-0.22, -0.04] | -0.03 [-0.12, 0.06] | 0.07 [-0.01, 0.16] | 0.28 [0.19, 0.36] | 0.48 [0.38, 0.57] | 0.88 [0.76, 0.99] |

## Inputs

- LLM tables: {"Olmo 7B": {"readout": "/Volumes/Crucial X8/pals_outputs/run4/gpu/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t_M1/readout_base.json", "development worlds": 95, "of the 40": 40, "byte-identical to run4/scale copy": true}, "Olmo 32B": {"readout": "/Volumes/Crucial X8/pals_outputs/run4/gpu/exp_policy_wm/Olmo-3.1-32B-Instruct/v71_letters_c73t_M1n180/readout_base.json", "development worlds": 95, "of the 40": 40, "byte-identical to run4/scale copy": true}, "Qwen 0.5B": {"readout": "/Users/elliottleow/Projects/social_acc_test/data/belief/private/v71/run4/scale/Qwen2.5-0.5B-Instruct/readout.json", "development worlds": 95, "of the 40": 40}, "Qwen 1.5B": {"readout": "/Users/elliottleow/Projects/social_acc_test/data/belief/private/v71/run4/scale/Qwen2.5-1.5B-Instruct/readout.json", "development worlds": 95, "of the 40": 40}, "Qwen 3B": {"readout": "/Users/elliottleow/Projects/social_acc_test/data/belief/private/v71/run4/scale/Qwen2.5-3B-Instruct/readout.json", "development worlds": 95, "of the 40": 40}, "Qwen 7B": {"readout": "/Users/elliottleow/Projects/social_acc_test/data/belief/private/v71/run4/scale/Qwen2.5-7B-Instruct/readout.json", "development worlds": 95, "of the 40": 40}, "Qwen 14B": {"readout": "/Users/elliottleow/Projects/social_acc_test/data/belief/private/v71/run4/scale/Qwen2.5-14B-Instruct/readout.json", "development worlds": 95, "of the 40": 40}}
- Notes: {"Olmo SFT / DPO stages (22.43)": "missing: chain_cpu.json lists them as not yet read", "bf16 untrained Olmo 7B trees at 0.05": "missing", "untrained trees of other LLMs": "missing (run6/untrained not stored)", "trained at 0.3 trees": "/Volumes/Crucial X8/pals_outputs/run4/gpu/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t_M1/dpo_d_M_anchor/result.json", "tree counts": {"untrained plain (8-bit)": 40, "untrained told (8-bit)": 40, "Opus": 40, "trained at 0.3 (run 4, own world)": 95}}
- Question-type habit: {"k": 4, "value_by_k_on_fit": {"1": 0.408, "2": 0.616, "3": 0.729, "4": 0.79}, "fit_worlds": 403, "ranking": ["cause_reason", "third_party", "behaviour_detail", "timeline_onset", "feelings", "recent_instance", "counterexample", "bodily_or_physical", "objective_record", "supporting_example", "background_fact", "hypothetical", "frequency", "test_or_experiment", "comparison_others", "context_where_when", "record_recent", "open_ended", "unrelated"], "training_worlds_skipped": 0}

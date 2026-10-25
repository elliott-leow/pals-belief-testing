# DPO question-cut report

Subsample: 49959 pairs (target 50000, stratified by preference type) of the 259,922 in Dolci-Instruct-DPO.
Cut categories: ('situation', 'clarify') (judge probability >= 0.5).

| | count | share of pairs |
|---|---|---|
| pairs_edited | 1836 | 3.675% |
| chosen_edited | 1360 | 2.722% |
| rejected_edited | 716 | 1.433% |
| questions_cut | 4053 | |
| dropped: chosen_structural_edit | 334 | 0.669% |
| dropped: rejected_structural_edit | 143 | 0.286% |
| dropped: chosen_mostly_questions | 127 | 0.254% |
| dropped: rejected_mostly_questions | 72 | 0.144% |
| dpo_noq / dpo_all_matched size | 49283 | 98.647% |

Skipped before splitting: {'empty_reply_skipped': 17, 'unlabelled_pairs_skipped': 25}

## Edited share by source (sources with >= 200 pairs)

| source | pairs | edited | dropped |
|---|---|---|---|
| tulu-3-sft-coconot-regenerated | 500 | 28.4% | 29 |
| tulu_v3.9_wildjailbreak_decontaminated | 2766 | 11.8% | 97 |
| tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated | 2667 | 10.2% | 92 |
| Wildchat-1M-gpt-4.1-regenerated-english | 2016 | 8.8% | 95 |
| filtered_wc_sample | 2524 | 7.6% | 87 |
| ultrafeedback_cleaned_olmo2 | 4180 | 6.2% | 125 |
| evol_codealpaca_heval | 2899 | 5.7% | 41 |
| multiturn_self_talk_gpt | 474 | 4.0% | 5 |
| multiturn_paraphrase_gpt | 202 | 2.5% | 1 |
| multiturn_self_talk_qwen | 488 | 2.3% | 5 |
| OpenThoughts3-full-filtered-science-no-cot | 4744 | 2.2% | 46 |
| multiturn_related_query_gpt | 220 | 1.4% | 1 |
| tulu-3-sft-personas-math | 3237 | 1.1% | 7 |
| DaringAnteater-prefs_olmo2 | 208 | 1.0% | 2 |
| tulu-3-sft-personas-instruction-following-o3 | 1371 | 0.9% | 8 |
| tulu-3-sft-personas-algebra | 462 | 0.9% | 0 |
| valpy_if_qwq_reasoning_verified_no | 5180 | 0.8% | 21 |
| multiturn_related_query_qwen | 243 | 0.8% | 1 |
| IF_sft_data_verified | 1163 | 0.4% | 0 |
| tulu_v3.9_table_gpt | 262 | 0.4% | 1 |
| flan_v2 | 2913 | 0.2% | 3 |
| tulu_v3.9_open_math_2_gsm8k | 1263 | 0.2% | 0 |
| correct-python-sft-187k | 5417 | 0.2% | 2 |
| tulu-3-sft-personas-math-grade | 1206 | 0.1% | 0 |
| tulu_v3.9_sciriff | 1908 | 0.0% | 0 |
| personahub_code_v2 | 1014 | 0.0% | 0 |

Gold-labelled items available for calibration: see calibration.md.

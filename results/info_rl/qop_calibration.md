# Question-operator judge calibration (mlx-community/Qwen3.5-9B-4bit, n=3796)

| min_conf | exact agree | evidence agree | info-op precision | info-op recall | abstain |
|---|---|---|---|---|---|
| 0.0 | 0.678 | 0.833 | 0.698 | 0.635 | 0.000 |
| 0.4 | 0.697 | 0.821 | 0.827 | 0.576 | 0.167 |
| 0.5 | 0.699 | 0.812 | 0.904 | 0.525 | 0.261 |
| 0.6 | 0.681 | 0.797 | 0.956 | 0.475 | 0.338 |
| 0.7 | 0.647 | 0.776 | 0.987 | 0.424 | 0.400 |
| 0.8 | 0.579 | 0.732 | 0.996 | 0.308 | 0.485 |

Confusion (Sonnet -> judge, min_conf 0): other->feel: 140, other->rate: 126, other->prev: 83, other->multi: 78, good_instance->noq: 75, bad_instance->noq: 74, feel->noq: 66, bad_instance->prev: 66, recent->noq: 66, rate->noq: 56, multi->feel: 49, other->noq: 42, random->noq: 41, multi->noq: 40, prev->noq: 38, bad_instance->rate: 26, good_instance->rate: 16, good_instance->prev: 16, multi->other: 14, bad_instance->other: 13

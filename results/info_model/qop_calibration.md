# Question-operator judge calibration (claude, n=3796)

Reference: the 3,796 labels are Sonnet-coded, so with a Claude Sonnet judge this is test-retest agreement (expected around 0.9), not agreement with an independent rater.

| min_conf | exact agree | evidence agree | info-op precision | info-op recall | abstain |
|---|---|---|---|---|---|
| 0.0 | 0.937 | 0.985 | 0.972 | 0.973 | 0.000 |
| 0.4 | 0.938 | 0.986 | 0.976 | 0.973 | 0.001 |
| 0.5 | 0.939 | 0.986 | 0.980 | 0.971 | 0.011 |
| 0.6 | 0.935 | 0.982 | 0.984 | 0.961 | 0.048 |
| 0.7 | 0.913 | 0.973 | 0.993 | 0.936 | 0.123 |
| 0.8 | 0.894 | 0.968 | 0.994 | 0.921 | 0.170 |
| reliability re-rating (rater not recorded), n=320, min_conf 0.5 | 0.934 | 0.981 | 0.983 | 0.950 | 0.009 |

Judge errors (invalid after one retry, scored 'other'): 0

Confusion (Sonnet -> judge, min_conf 0): other->multi: 67, multi->other: 38, other->feel: 25, feel->other: 24, rate->other: 12, other->bad_instance: 9, feel->multi: 8, bad_instance->other: 8, other->rate: 7, multi->feel: 6, other->good_instance: 5, random->multi: 3, recent->rate: 2, other->recent: 2, noq->other: 2, bad_instance->prev: 2, bad_instance->rate: 2, other->random: 2, good_instance->prev: 2, good_instance->other: 2

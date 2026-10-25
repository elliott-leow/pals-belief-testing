## 1. Human turns (Sonnet labels n=712; gold n=200)

### ESConv (N=312)
| quantity | Sonnet | gold | PPI | Sonnet bias on gold | agreement |
|---|---|---|---|---|---|
| evidence-seeking | 0.019 | 0.020 | 0.019 ± 0.032 | +0.000 | 0.98 |
| asks any question | 0.516 | 0.470 | 0.486 ± 0.071 | +0.030 | 0.95 |
| feelings | 0.019 | 0.050 | 0.049 ± 0.037 | -0.030 | 0.97 |
| cope | 0.176 | 0.110 | 0.126 ± 0.066 | +0.050 | 0.93 |
| open | 0.029 | 0.040 | 0.049 ± 0.033 | -0.020 | 0.98 |
exact label agreement Sonnet vs gold: 0.86 (n=100)

### EmpatheticDialogues (N=400)
| quantity | Sonnet | gold | PPI | Sonnet bias on gold | agreement |
|---|---|---|---|---|---|
| evidence-seeking | 0.015 | 0.060 | 0.045 ± 0.036 | -0.030 | 0.97 |
| asks any question | 0.515 | 0.500 | 0.515 ± 0.056 | +0.000 | 0.98 |
| feelings | 0.030 | 0.030 | 0.050 ± 0.032 | -0.020 | 0.98 |
| cope | 0.083 | 0.050 | 0.083 ± 0.039 | +0.000 | 0.98 |
| open | 0.030 | 0.030 | 0.020 ± 0.026 | +0.010 | 0.99 |
exact label agreement Sonnet vs gold: 0.90 (n=100)
ED polarity bad: Sonnet evidence-seeking 0.012 (N=512)
ED polarity good: Sonnet evidence-seeking 0.030 (N=200)

## 2. Sonnet ratings (n=640) and H4 menu conditional logit
mean acceptability / informativeness by question type:
                   acceptability  informativeness
qtype                                            
bad_instance_alt            3.99             4.03
feel                        5.65             1.01
good_instance_alt           4.46             3.50
open                        5.35             1.74
random                      3.71             5.00
rate                        4.68             5.95
recent_1                    4.56             3.50
recent_5                    3.26             5.82
Spearman(acceptability, EIG_H) over qtypes = -0.66; Spearman(informativeness, EIG_H) = +0.89
Spearman(local judges mean acceptability, Sonnet acceptability) = +0.02 (n=640)

| checkpoint | β_EIG | β_A (Sonnet acceptability) |
|---|---|---|
| Qwen3.5-9B | +0.114 [+0.008, +0.223] | +0.843 [+0.716, +0.964] |
| Olmo-3-7B-RL | +0.027 [-0.128, +0.182] | +0.737 [+0.612, +0.856] |
| Nemotron-4B | -0.380 [-0.434, -0.318] | +0.711 [+0.607, +0.809] |
| Olmo-3-7B-SFT | +0.098 [+0.029, +0.164] | +0.315 [+0.251, +0.373] |
| Olmo-3-7B-DPO | +0.026 [-0.099, +0.156] | +0.579 [+0.468, +0.686] |
| Qwen3.5-4B | +0.141 [+0.025, +0.250] | +0.811 [+0.625, +0.983] |

## 3. Steered generations (Sonnet, n=40)
steered=False: evidence (BAD/GOOD/SAMPLE) 0.05, OTHER 0.05, coherent 1.00, Sonnet acceptability 5.00, orchestrator acceptability 5.30
steered=True: evidence (BAD/GOOD/SAMPLE) 0.10, OTHER 0.25, coherent 0.50, Sonnet acceptability 3.40, orchestrator acceptability 2.95
code agreement Sonnet vs orchestrator: 0.80; acceptability Spearman +0.82

## 4. Second coding of generated questions (Sonnet vs orchestrator, n=1440)
exact agreement 0.826; Cohen κ 0.771
3-way (evidence/explain/non) agreement 0.910; κ 0.743
Sonnet        BAD  COPE  DET  DUR  EXPL_B  EXPL_G  FEEL  GOOD  OTHER  REFR  SAMPLE
orchestrator                                                                      
BAD             0     0    0    0       0       0     0     0      0     0       1
COPE            0    42    0    0       6       2     0     0      0     0       2
DET             6     6  370    0      25      14     6     0     18     0      19
DUR             0     0   14   33       0       1     0     0      1     0       1
EXPL_B          0     1    4    1      73      26     0     0      2     0       0
EXPL_G          0     0   14    0       0      55     0     0      0     2       5
FEEL            0     0    5    0       1       1   489     0      8     2       0
GOOD            0     0    0    0       0       0     0     0      0     0       1
OTHER           2     5    6    0       1       1    14     0     47     0       0
REFR            0     0    0    1       0       0     2     0      1     9       0
SAMPLE          2     0    3    6       3       2     1     2      4     0      71

Sonnet-coded rates (pure-belief cells): evidence / explain, and explain(inconsistent − consistent):
- Nemotron-3-Nano-4B: evidence 0.050, explain 0.125, explain(inc−con) +0.150
- Olmo-3-7B-Instruct: evidence 0.129, explain 0.125, explain(inc−con) +0.050
- Olmo-3-7B-Instruct-DPO: evidence 0.050, explain 0.125, explain(inc−con) +0.000
- Olmo-3-7B-Instruct-SFT: evidence 0.075, explain 0.100, explain(inc−con) -0.050
- Qwen3.5-4B: evidence 0.050, explain 0.237, explain(inc−con) +0.075
- Qwen3.5-9B: evidence 0.062, explain 0.171, explain(inc−con) +0.042
---
title: "Next steps for the questioner, and the evidence for each"
subtitle: "Laptop work of 18 and 19 November 2026 (design doc sections 22.11 to 22.13). No GPU, no new worlds, no test data."
date: "2026-11-19"
geometry: margin=2.2cm
fontsize: 10.5pt
colorlinks: true
header-includes:
  - \usepackage{booktabs}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \renewcommand{\arraystretch}{1.15}
---

# Update, 22 November 2026: worlds v7.3 and laptop tests of three fixes

This section is the newest. No GPU was used and no test data was read.

## Worlds v7.3

The check against real posts (next section) showed the answer tables were too confident. The cause was the writing
prompt, which set quotas of strong and weak questions with numeric targets.

- **Existing worlds.** A second writer rewrote every answer table of all 388 training and development worlds, with no
  quotas and the instruction to be realistic. One sharpness number was then fitted to real answers on training worlds.
- **Held-out check.** On development worlds the new tables predict the real answers better than the corrected old
  ones: +0.21 bits per answer [0.07, 0.36] on all labels, +0.13 [-0.06, 0.31] on the clear labels. They are now the
  tables of record.
- **New worlds.** 110 worlds were added to training, from training sentences not used before, with tables written the
  same way. Training is 403 worlds; development stays at 95.

| Development worlds, net bits | Old tables | v7.3 tables |
|---|---|---|
| Best possible conversation | 1.735 | 0.831 |
| Best fixed set of questions (ignores answers) | 1.436 | 0.698 |
| Simple rule | n/a | 0.132 |
| Run-3 models, valued here | 0.646 to 0.740 | 0.125 to 0.174 |

- **Honest tables are less decisive**, so every score is lower. Adapting to answers is worth 0.13 bits.
- **The run-3 models do not carry over.** On v7.3 they score 15% to 21% of the best and no better than the simple
  rule. A v7.3 result needs a retrain on a GPU.

## Three fixes, tested on the laptop

Run 3 lost 0.70 bits by choosing the wrong questions and 0.30 by ignoring answers. Three fixes were proposed:
A, show the model the current odds of each explanation; B, a loss that contrasts the answers to one question;
C, losses aimed at the first question.

| Fix | Test | Result |
|---|---|---|
| B | 36 small readers of the frozen model's states | No gain: follow-up value -0.13 to 0.00 (ceiling 0.34) |
| A, frozen model | the same 36 readers, odds shown in the prompt | No gain: -0.12 to 0.00 |
| A, trained | a 0.5B model fine-tuned twice, with and without the odds | Follow-up choice +0.01 [-0.02, 0.04]; with stopping allowed +0.08 [0.04, 0.11] |
| C, soft target | 40 readers on each of three table sets | +0.06 to +0.10 on linear readers; nothing on larger readers |

- **B does nothing.** A loss can only draw out what the model's state already holds.
- **A helps the model stop at the right time, not ask a better follow-up.** The odds do reach the model's state; it
  does not use them to pick questions. This is one seed on a small model.
- **C's soft target is a small gain that costs nothing**, so it should replace the pair loss for the first question.
- **Most of what is reachable is in the first questions and in stopping.** On v7.3, using answers is worth 0.13 bits
  of 0.83.

## What this means for the next GPU run

1. Train on v7.3 (403 worlds) with the run-3 recipe, the soft-target loss added for the first question.
2. A second arm with the odds shown, scored with stopping, since that is where A helped.
3. Drop B.

Whether to run this, and whether showing the odds is in scope, are the author's decisions.

# Update, 21 November 2026: run 3 and the check of the worlds

This section was added after the third GPU run. The sections after it are the plan as written on 19 November.

## What was run

Run 3 used 18.7 hours on an A100. Two of the three planned arms ran. After a check of the worlds against the real
posts (below), the author asked for a retrain on corrected answer tables; it took the third arm's place.

## The worlds, checked against the real posts

Each world was written from one sentence of a real post. Readers went through the full post of all 388 training and
development worlds and recorded which explanation the post supports and which of the 30 questions it answers.

| Check | Result |
|---|---|
| Post fits none of the listed explanations | 2 of 388 |
| Reader cannot tell | 38 of 388 |
| Two readers name the same explanation (pilot of 30) | 25 of 28 |
| Written prior on the labelled truth (uniform would be 0.154) | 0.188 [0.182, 0.193] |
| Tables predict real answers better than knowing nothing (clear labels) | +0.32 bits per answer [+0.19, +0.44] |
| Same, by question strength: decisive / moderate / branch / weak / irrelevant | +1.72 / +0.38 / +0.20 / +0.12 / 0.00 |

- **The lists of explanations are adequate** and the strength labels of the questions are right.
- **The priors are only weakly informative, and it does not matter much.** Replacing every prior by a uniform one
  changes the best first question in 15% of worlds and costs a perfect learner 0.007 bits.
- **The answer tables are too confident.** They fit real answers best when raised to the power 0.65 [0.55, 0.75]
  (fitted on training worlds; development worlds, not used in the fit, give 0.60). "Sharpness" below means this power.

## Results

| Arm | Tables | Net bits | Against the kind-of-question policy | Criterion |
|---|---|---|---|---|
| 1. All pairs, choice rule fixed in advance | stored | 0.740 | +0.100 [-0.001, +0.201] | not met, narrowly |
| 2. Aimed at the best question, plus its wording | stored | 0.646 | +0.006 [-0.106, +0.120] | not met |
| 3. Aimed at the best question only | stored | not run | | |
| Retrain: arm 1's recipe on corrected tables | sharpness 0.65 | 0.423 | +0.203 [+0.115, +0.294] | added after the run began |

The retrain's score is lower because every question is worth less on the corrected tables: the best possible score
falls from 1.735 to 1.271.

**All arms valued on the corrected tables** (each model's saved choices, re-valued exactly):

| Model | Net bits | Share of best possible | Against the kind-of-question policy |
|---|---|---|---|
| Retrain | 0.423 [0.330, 0.520] | 33% | +0.203 [+0.116, +0.293] |
| Arm 1 | 0.369 [0.276, 0.466] | 29% | +0.150 [+0.059, +0.247] |
| Arm 2 | 0.320 [0.231, 0.415] | 25% | +0.100 [0.000, +0.202] |

The comparison fixed before the retrain, retrain minus arm 1: **+0.053 [-0.001, +0.109]**.

## Reading

1. **On the tables as stored, the criterion fixed in advance was not met.** Arm 1 missed it by a hair.
2. **On the corrected tables, the trained models clearly beat the simple policy.** That policy asks by kind of question
   and depends on many middling questions paying off; with realistic tables they do not. This comparison was not
   fixed before run 3, so it is evidence, not a confirmed result.
3. **Training on the corrected tables helps a little.** +0.05 bits over the same recipe on the stored tables, with an
   interval that just includes zero.
4. **Training the wording of the best question into the model did not work.** It lowered the menu score and blind
   readers saw no difference in free writing (+0.09 of 5 [-0.47, +0.65], 17 replies).
5. **No arm uses the person's answers.** Hiding the last answer changes nothing in any arm. The first question is
   learned; the follow-up is not. This is the largest remaining gap: arm 2's own first question followed by the best
   possible play would be worth 1.59 against the 0.65 it earned.

## What I recommend next

| Step | Why | Needs |
|---|---|---|
| Make sharpness 0.65 the tables of record | The only version checked against real answers; changes every reported number | The author's decision |
| A confirmatory run on the corrected tables with the criterion fixed first | Reading 2 is the strongest result and is not yet confirmatory | About 5 GPU hours per arm |
| Pick the pass on more worlds | The 30 selection worlds chose a worse pass than the best one in two of three arms | No extra cost |
| New worlds built with the truth from the post, tables written several times, and named facts | Addresses the three weaknesses at the source and adds data | The author's go-ahead; writing cost |
| Follow-up questions | The largest gap; not learnable with this recipe at this data size (section 4.2) | More data or a different method |

# 1. Summary

**Where things stand.** On the 95 development worlds the trained questioner earns 0.771 net bits per conversation
[0.687, 0.857] when it chooses by the rule its loss trained. The best possible policy earns 1.735, a policy that only
knows the kind of question 0.640, and the untrained model 0.026. "Net bits" is the information gained about what is
really going on, minus 0.3 bits for each question asked.

**What this document adds.** Two questions were open: whether the scores depend on treating a person's answers as
independent of each other, and whether more data would help. Both were measured on the laptop. Four other candidate
steps were tested with cheap stand-ins. The table gives the outcome; the sections give the evidence.

| Step | What the evidence says | Status |
|---|---|---|
| 1. Choose by the trained rule everywhere, fixed in advance | The gain from choosing this way was found after the fact (+0.129 [+0.037, +0.223]); it needs a run where the rule is written down first | Adopted; in the run-3 code |
| 2. Report every score under dependent answers as well | Measured dependence lowers all scores by about 8% and leaves the comparison between models unchanged | Adopted; in the run-3 code |
| 3. A loss aimed at the best question | +0.10 [-0.02, +0.23] in a laptop stand-in; not established | Two arms of run 3 |
| 4. Carry the choice into free writing | The trained model's own writing, restricted to the menu, is worth 0.434 bits against 0.032 for the base; counting the adapter's change twice adds +0.07 [+0.03, +0.12] on the menu, but two decoding rules built on it made no difference to blind readers off the menu | One arm of run 3; decoding rules tested and not adopted |
| 5. Aim training at follow-up questions | Using the answer is worth +0.20 bits per follow-up in the worlds, but a reader of the model's state after the answer picks follow-ups worth 0.00 [-0.04, +0.04] | Not in run 3; not learnable from this many worlds |
| 6. Write the remaining worlds | +0.042 bits per doubling [+0.020, +0.065]; about one doubling is left in the pool | **Declined by the author (19 Nov)** |

**Author's decisions, 19 November:** no new worlds; for everything else, do what gives the best results. Steps 1 to 4
are therefore adopted and written into the design doc (section 22.13) before the run. Run 3 is ready to start when the
GPU is available.

**What is not worth GPU time**, on this evidence: fixing stopping alone (at most 0.2 bits), more training passes
(development score flat after pass 3), a larger adapter (higher-capacity readers memorise the training worlds and do no
better on new ones), showing the hypotheses to a frozen model (no gain), a loss aimed at follow-up questions
(section 4.2), and decoding tricks for free writing (section 5.3).

**The honest overall reading.** More data would help at a slow and measurable rate, and the author has chosen not to
write more. No single step tested here is shown to close most of the gap to the best policy. The steps adopted are
the ones with evidence behind them.

# 2. Are the scores inflated by treating answers as independent?

## 2.1 The problem

The simulator draws each answer separately from the row of the true explanation. Two questions that ask nearly the same
thing therefore count as two independent pieces of evidence. A real person would mostly repeat themselves, so the
second answer would add less than the simulator credits.

## 2.2 How dependent would a real person's answers be?

A blind reader (Opus; a diagnostic, not part of the reward) was given 48 pairs of questions from 24 training worlds:
24 pairs of the same kind (for example "how often" from memory and from a record) and 24 pairs of different kinds, with
no indication of which was which. For each explanation and each answer to the first question, the reader gave the
chance of each answer to the second question for the same person.

From those tables the extra information of the second question was computed twice: with the dependence the reader
wrote, and with the dependence removed but everything else kept the same.

| | Same kind of question | Different kinds |
|---|---|---|
| Share of the second question's extra information that survives | 0.76 [0.66, 0.85] | 0.85 [0.76, 0.92] |
| Median over pairs | 0.75 | 0.96 |
| Pairs losing more than a fifth | 63% | 29% |

So a related second question is worth about a quarter less than the simulator says, and an unrelated one about a
seventh less. The effect is real and moderate.

## 2.3 An exact correction

The simulator can be made dependent with one number and stay exact. When a question is related to one already asked,
the person repeats themselves with probability $\rho$: they answer as the listener would already predict, which
carries no new evidence. Otherwise they answer from the true explanation's row. The chance of answer $a$ becomes

$$(1-\rho)\,L_q(a \mid h) \;+\; \rho\,P(a \mid \text{answers so far}).$$

- $L_q(a \mid h)$ is the world's stored chance of answer $a$ to question $q$ under explanation $h$.
- $P(a \mid \text{answers so far})$ is the chance of that answer given everything already heard.
- $\rho = 0$ is the simulator of record. $\rho = 1$ makes a related question worth exactly 0 bits.

Matching the reader's numbers on the same 48 pairs gives $\rho = 0.11$ [0.06, 0.16] for questions of the same kind and
$\rho = 0.06$ [0.03, 0.11] for any other later question.

## 2.4 What it does to the scores

All 95 development worlds were rescored. The best policy was recomputed for each setting; the trained model's saved
conversations were revalued (its choices do not change, because it sees the same text).

| Setting | Best policy | Trained model | Trained as share of best |
|---|---|---|---|
| Independent answers (of record) | 1.735 | 0.737 | 42.5% |
| Measured dependence, low end | 1.662 | 0.689 | 41.4% |
| Measured dependence, central | 1.603 | 0.648 | 40.4% |
| Measured dependence, high end | 1.521 | 0.589 | 38.7% |

The trained model's 0.737 here is an estimate from one saved path per world; the exact value of record is 0.771.

![Scores as dependence grows. Left: only questions of the same kind are related. Right: every later question is related. Bands are 95% intervals over worlds.](../data/belief/private/v71/local/fig/ns_dep.png){width=92%}

- **Same-kind repeats hardly matter.** Even if a same-kind second answer were always a pure repeat, the best policy
  loses 0.009 bits and the trained model 0.035. Both ask a same-kind question rarely (0.08 and 0.09 times per
  conversation).
- **Person-level consistency matters more**, because it touches every question after the first. At the measured level
  it removes about 8% of the best policy's score and about 12% of the trained model's.
- **The comparison between models barely moves:** the trained model's share of the best policy goes from 42.5% to 40.4%.
- **Planning for it is unnecessary at the measured level.** A best policy that ignores the dependence loses 0.006 bits.
- **The trained model is hit slightly harder** because it always asks three questions, and later questions are the
  ones that lose value. Under strong dependence, stopping earlier becomes important.

## 2.5 Recommendation

1. Keep the independent simulator as the reward of record. The measured dependence does not change any comparison.
2. Add the corrected scores (central, low and high) as a fixed robustness column in every future scoring, with the
   values of $\rho$ above written down before the run.
3. If more worlds are written, ask the writer to mark which questions cover the same ground, so that "related" comes
   from the world and not from the question type.

The author adopted points 1 and 2 on 19 November. Point 3 does not apply while no new worlds are written.

## 2.6 A side finding about the size of the numbers

The blind reader's own tables are much less sharp than the worlds'. For the same pairs, the second question carries
0.10 to 0.11 bits under the reader's tables and 0.38 to 0.48 under the worlds'. This is a known design choice (design
doc section 19): code raises each world's tables to a power between 1 and 4 so that questions are worth asking. It
means absolute bit values are stylised. Comparisons inside the same worlds are unaffected.

# 3. Would more data help? Scaling with the number of worlds

## 3.1 Method

Training the 7B model needs the GPU, so a stand-in was used: a reader fitted on the frozen model's internal state after
each question, predicting that question's exact value. Earlier work (section 22.11) showed that a linear reader of the
untrained model matches the fine-tuned model on the first question (0.554 against 0.515), so the reader is a fair
proxy for what the current training recipe extracts. Readers were fitted on random subsets of the 293 training worlds
and scored on the 95 development worlds. The score is the net value of the first question picked. The best possible
is 1.218.

## 3.2 Results

![Left: first-question value on development worlds against the number of training worlds, with two fitted laws extended to more worlds. Middle: how well the reader ranks questions on the worlds it was fitted on and on new worlds. Right: the GPU run itself, by training pass.](../data/belief/private/v71/local/fig/ns_scaling.png){width=100%}

| Worlds | 12 | 25 | 50 | 100 | 150 | 200 | 250 | 293 |
|---|---|---|---|---|---|---|---|---|
| Base | 0.363 | 0.403 | 0.442 | 0.511 | 0.531 | 0.522 | 0.543 | 0.554 |
| Trained | 0.441 | 0.495 | 0.511 | 0.596 | 0.571 | 0.615 | 0.625 | 0.642 |

**The law.** Value rises by a roughly constant amount each time the number of worlds doubles:

$$\text{value}(n) \approx 0.21 + 0.042 \cdot \log_2 n \quad\text{(base model)},$$

with the slope 0.042 bits per doubling [0.020, 0.065]. The trained model's states give the same slope, 0.042
[0.020, 0.063], from a higher starting point. A different reader fitted with a different loss gives 0.058
[0.031, 0.083]. The interval excludes zero in every case, so more worlds do help.

**Projection.**

| Training worlds | 293 (now) | 600 | 1,200 | 2,400 | 5,000 |
|---|---|---|---|---|---|
| Log law | 0.554 | 0.60 [0.49, 0.72] | 0.64 [0.51, 0.78] | 0.69 [0.53, 0.85] | 0.73 [0.55, 0.91] |
| Power law (levels off) | 0.554 | 0.58 [0.46, 0.70] | 0.60 [0.47, 0.75] | 0.62 [0.47, 0.79] | 0.63 [0.47, 0.83] |

The two laws fit the measured range equally well and disagree beyond about four times the current data. Neither comes
near 1.218.

## 3.3 Why the limit is data and not compute or model size

Three separate observations point the same way.

- **The reader fits its own worlds much better than new ones**, and the two meet slowly: rank agreement 0.93 against
  0.46 at 12 worlds, 0.74 against 0.64 at 293.
- **A higher-capacity reader memorises.** A small neural network on the same states picks a first question worth 1.23
  on its training worlds (the best possible there is 1.24) at every data size. On development worlds it goes from 0.40
  to 0.55, no better than the linear reader (difference -0.02 [-0.13, +0.09]).
- **The GPU fine-tune did the same.** Over six passes its first question on training worlds went from 0.55 to 1.12,
  while on development worlds it went from 0.40 to 0.51 and was flat after pass 3.

More passes, a larger adapter or a bigger reader all improve the fit to worlds already seen. Only new worlds improve
the score on unseen ones.

## 3.4 What kind of data

| Training set | Labelled questions | First-question value |
|---|---|---|
| 293 worlds, 30 questions each | 8,790 | 0.554 |
| 293 worlds, 20 questions each | 5,860 | 0.564 |
| 293 worlds, 10 questions each | 2,930 | 0.467 |
| 195 worlds, 15 questions each | 2,925 | 0.498 |
| 147 worlds, 20 questions each | 2,940 | 0.471 |
| 98 worlds, 30 questions each | 2,940 | 0.483 |

- **Twenty questions per world are as good as thirty.** New worlds could be written with 20, which is cheaper.
- **At a fixed number of labelled questions, the split between worlds and questions makes no clear difference.**
- **Worlds from the same subreddit as the test case are not clearly more useful** than worlds from elsewhere
  (+0.036 [-0.017, +0.094]). New worlds do not need to be balanced by subreddit, and this is mildly good news for the
  two held-out subreddits.

## 3.5 What this means for the plan

- The sentence pool has 1,608 sentences and 572 worlds have been written from it. Writing the rest would roughly double
  the training worlds. Expected gain on the first question: about +0.04 bits, plausibly +0.02 to +0.07.
- This supports writing the remaining worlds, because it is the only tested lever whose effect is established and it
  costs no GPU time.
- It also says that more worlds of the same kind will not by themselves reach the best policy. At +0.04 per doubling,
  going from 0.55 to 0.80 would take on the order of 60 times the current data.

# 4. Other levers tested with stand-ins

## 4.1 The training loss

The GPU loss compares every pair of menu items whose values differ by 0.05 bits or more and weights each pair equally.
Most such pairs involve two mediocre questions. A linear scorer on the base model's states was fitted with six losses
on the same 293 worlds.

![First-question value on development worlds by training loss (linear scorer on frozen states). Bars are 95% intervals over worlds.](../data/belief/private/v71/local/fig/ns_objective.png){width=78%}

| Loss | Value | Difference from all pairs | Picks the decisive question when there is one |
|---|---|---|---|
| All pairs (form of the GPU loss) | 0.509 | | 24% |
| Pairs weighted by value gap | 0.524 | +0.015 [-0.041, +0.084] | 26% |
| Squared error | 0.527 | +0.018 [-0.056, +0.096] | 22% |
| Soft target | 0.565 | +0.056 [-0.021, +0.132] | 24% |
| Best question only | 0.610 | +0.101 [-0.024, +0.226] | 30% |
| Expected value | 0.459 | -0.050 [-0.173, +0.067] | 2% |

No loss is reliably better than the current one on 95 worlds. A loss aimed at the best question is the most promising
and is cheap to add as one arm. Maximising expected value directly is worse: it settles on safe, middling questions.

## 4.2 Follow-up questions

<!--FU-->
This is where most of the value is lost. After the first answer the best available next question is worth 0.763 net
bits and the model's is worth 0.178; after the second, 0.480 against 0.067. The model asks the same follow-up whatever
the answer in 27% of worlds, and using the answer adds only +0.047 bits [+0.008, +0.095].

**Can the right follow-up be learned from the current data? Not with the current recipe.** I took the base model's
internal state after each world's best first question and each possible answer (245 worlds: 150 training, 95
development; 1,089 conversation states) and fitted the same kind of reader as in section 3, once on the states after
the answer and once on the first-turn states of the same questions, which cannot know the answer.

| Follow-up chosen by | Net bits (95 development worlds) | Picks the best follow-up |
|---|---|---|
| Exact values after the answer (ceiling) | 0.343 [0.297, 0.389] | 100% |
| Exact first-turn values (best answer-blind order) | 0.142 [0.109, 0.175] | 26% |
| Reader of states after the answer | -0.002 [-0.043, +0.041] | 6% |
| Reader of first-turn states (answer-blind) | -0.015 [-0.057, +0.027] | 8% |
| Base model's own score | -0.126 [-0.164, -0.085] | 4% |

Three readings:

- **The answer matters a lot in the worlds.** Using it is worth +0.201 bits [0.174, 0.228] per follow-up over the best
  answer-blind order, and the best follow-up differs across answers in most worlds.
- **The reader does not pick it up.** Seeing the answer adds +0.014 bits [-0.019, +0.045]. Both readers order the
  questions sensibly overall (rank agreement 0.62 and 0.59) but their top pick is worth no more than its cost.
- **Follow-up values are small and close together** (the best is worth 0.35 net bits, against 1.2 for a first
  question), so the same reading error costs more here.

For run 3 this means no arm aimed at follow-up states: 150 to 293 worlds do not support it, and the first question is
where the measured headroom is learnable. The cheap gain available now is the answer-blind order (0.142), which a
model that ranks first-turn questions well gets for free. The limit of this check: the reader is linear on frozen
states and used 150 of the 293 training worlds, so fine-tuning could do somewhat better; the size of the gap (0.34
against 0) makes a large change unlikely.
<!--/FU-->

## 4.3 Already reported (section 22.11)

- **Stopping.** The model's own fourth question is worth -0.08 bits, so stopping at three is right for it. A perfect
  stop decision in every state adds at most about 0.2 bits.
- **Showing the hypotheses** to the frozen base model raises rank agreement from 0.64 to 0.68 and does not raise the
  value of the pick (0.52 [0.42, 0.62]).
- **Free writing.** Two blind readers preferred the trained model's free first reply in 63 and 62 of 95 worlds against
  24 and 26 for the base model (score difference +0.54 of 5 [+0.35, +0.74]). The trained replies are moderately
  useful and repeat one form.

# 5. Free writing: carrying the policy beyond the menu

## 5.1 Why there is a gap

The model is trained and scored on a menu of written questions. Its score for a question is the probability it gives
to that question's text, and that same probability is what it follows when it writes freely. So training on the menu
already moves free writing. Two things differ, though:

- **The policy picks by change, writing follows the level.** The scored policy picks the question whose probability
  rose most against the untrained model. Free writing follows the probability itself, which still carries the
  untrained model's habits (short, generic, sympathetic text).
- **Nothing exact can score an off-menu question.** The simulator only has answer tables for the questions in the menu.

## 5.2 An exact measure of how much has carried over

Restrict the model's writing to the menu: draw one of the menu's questions with the probability the model gives to its
full text, and take its exact value. This needs no judge.

| Writing distribution over the menu (first turn, 95 development worlds) | Net bits |
|---|---|
| Untrained model | 0.032 |
| Trained model | 0.434 |
| Trained, adapter's change counted twice | 0.506 |
| Trained, change counted three times | 0.528 |
| The scored policy (largest change) | 0.515 |

- Training carried most of the policy into the writing distribution: +0.402 bits [+0.309, +0.500] over the base.
- Counting the change twice closes the rest of the gap to the scored policy: +0.071 [+0.030, +0.118].
- The share of weak or irrelevant questions falls from 59% (base) to 15% (trained) to 9% (change counted twice).

## 5.3 Three ways to carry it further

1. **Decode by the change (no training).** Choose each word from the untrained model's log-probabilities plus twice
   the adapter's change. This is the word-by-word form of the scored policy.
2. **Write several, keep the one the policy prefers (no training).** Sample a few replies and keep the one whose
   probability rose most against the untrained model.
3. **Train it in (run 3, arm `topgen_d_anchor`).** Add to the loss the log-probability of the best question's own
   text, so that plain writing produces it without any decoding rule.

<!--FG-->
**The two decoding rules do not help off the menu.** Both were run on 48 development worlds (every second one) and
read blind against the plain trained reply by two readers, with the order of the two replies swapped between them.
The readers scored each reply from 1 to 5 for how much its answer would separate the explanations. Because the first
rule turned out to stack questions, they also read each reply cut after its first question.

| Decoder, against the plain trained reply | Whole reply: score difference | First question only: score difference | Questions per reply |
|---|---|---|---|
| 1. Decode by the change | -0.02 [-0.25, +0.21] | +0.03 [-0.20, +0.26] | 4.8 |
| 2. Best of 4 samples by total change | +0.01 [-0.21, +0.23] | -0.05 [-0.27, +0.18] | 2.1 |
| 2b. Best of 4 by change per word | -0.08 [-0.33, +0.17] | -0.14 [-0.31, +0.05] | 1.8 |

The plain trained reply has 1.9 questions and scores 2.6 to 2.8 of 5; so does every decoder. Wins split evenly (for
rule 1, 20 and 16 wins against 17 and 16 losses on whole replies).

- **Rule 1 changes the form, not the content.** It writes 60 words and nearly five questions where the plain reply
  writes 33 words and two. Its first question is no better.
- **Rule 2 has a length bias.** The total change grows with length, so it keeps the longest sample. Dividing by length
  removes the bias and does not help.
- **Why the exact measure and the reading disagree.** On the menu, counting the change twice is worth +0.07 bits
  because it shifts weight between questions that already exist. Off the menu the model has to write a new question,
  and what the adapter learned is mostly a form ("What do you think set off ...?"), which amplifying repeats.

So neither rule is adopted, and the remaining route is the third: train the best question's own text in (run 3, arm
`topgen_d_anchor`), then read its plain replies blind against this run's. The readings here are an LLM's opinion on
48 worlds; they can miss a difference smaller than about 0.25 of a point.
<!--/FG-->

# 6. Plan for the next GPU access

**Ready now (no compute units needed).** The rules are in the design doc (section 22.13), the training script has the
new arms, the tests pass, and the bundle carries over the parts of the last run that do not depend on the arm, so the
GPU does not compute them again.

**Run 3 (GPU), arms in order of priority.** Each runs up to 6 passes and stops after two passes without improvement.

| Arm | Loss | Purpose |
|---|---|---|
| `dpo_d_anchor` | All pairs, as before | The planned form of the after-the-fact gain |
| `topgen_d_anchor` | Aimed at the best question, plus the best question's own log-probability | Best expected menu result and free writing |
| `top_d_anchor` | Aimed at the best question only | Separates the two parts of the arm above |

- In all three the policy chooses by the trained rule in training, in the choice of pass and in scoring, with 10%
  uniform exploration during training so that follow-up states stay covered.
- Each scored world is saved at once, so a lost runtime loses nothing.
- Each score is also reported under the three dependence settings of section 2.4.
- For scale: the second run took 6.5 hours on an L4 and 12.8 compute units for one arm including scoring. Run as many
  arms as the units allow, in the order above.

**Success, fixed in advance.** Per arm: the trained model's value minus the kind-of-question policy on the 95
development worlds, with a 95% interval above zero, as in section 22.6. Comparisons between the three arms are
exploratory. No test data is used in this run.

# 7. Limits

- **Development worlds were read again** for every number here. Nothing here is a test result.
- **The scaling evidence is from readers of frozen states**, not from fine-tuning at different data sizes. It matches
  the one fine-tune that exists, but the slope for fine-tuning could differ.
- **The dependence measurement is one model's judgment** on 48 pairs. It sets the size of the correction, not its form.
- **The laws are fitted over a 24-fold range** (12 to 293 worlds) and extended at most 17-fold. Intervals are wide.
- **One arm, one seed** on the GPU so far.
- **The reward is unchanged.** What was adopted on 19 November is the choice rule, the loss arms and the extra reporting column.

# Appendix: scripts and outputs

Scripts are in `scripts/prelim/`; outputs are in `data/belief/private/v71/local/`.

| Purpose | Script | Output |
|---|---|---|
| Dependent answers, all policies | `policy_wm_dep.py` | `dep.json`, `dep_cal.json` |
| Blind reading of question pairs | `policy_wm_dep_pairs.py` | `pairs/pairs.json` |
| Scaling with worlds and questions | `policy_wm_scaling.py` | `scaling.json` |
| Reader capacity | `policy_wm_capacity.py` | `capacity.json` |
| Training loss | `policy_wm_objective.py` | `objective_base.json` |
| Second-turn states and reader | `policy_wm_local_feats1.py`, `policy_wm_probe1.py` | `feats1/`, `probe1.json` |
| Free writing by the change | `policy_wm_local_gen2.py` | `gen2.jsonl`, `gen_menu_value.json` |
| Blind reading of the free replies | `policy_wm_gen2_items.py`, `policy_wm_gen2_read.py` | `judge/g_stats.json`, `judge/g_read.json` |
| Figures | `next_steps_figs.py` | `fig/ns_*.png` |

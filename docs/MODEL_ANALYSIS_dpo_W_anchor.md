---
title: "What the trained questioner learned: `dpo_W_anchor` against the base model"
subtitle: "Laptop analysis of the saved weights (design doc section 22.10). No training, no test data."
date: "2026-11-17"
geometry: margin=2.2cm
fontsize: 10.5pt
colorlinks: true
header-includes:
  - \usepackage{booktabs}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \renewcommand{\arraystretch}{1.15}
---

# 1. Summary

- **Model analysed:** OLMo-3-7B-Instruct with the adapter of arm `dpo_W_anchor` (pass 4 of the second GPU run), compared with the same model without the adapter (the base model).
- **Result of record (confirmatory, section 22.8): the criterion is not met.** With the choice rule fixed before the run, the trained model earns 0.642 bits per conversation on the 95 development worlds, level with the question-type prior (0.640; difference +0.002 [−0.085, +0.089]).
- **Exploratory re-scoring (section 22.9):** the same weights, choosing by the quantity the loss trained, earn 0.771 bits (+0.131 [+0.031, +0.234] over the type prior). The rule was changed after the development result was seen, so this is not a confirmed result.
- **Against the base model the change is large and real.** The base model's scores carry no information about a question's value (rank agreement −0.01; 0.026 bits per conversation). The trained model's scores agree with the exact values (rank agreement 0.56 to 0.64) and it never opens with an irrelevant question.
- **What it learned is mostly which kind of question pays, not which question pays in this world.** On unseen worlds its ranking inside a quality tier is weak (0.05 to 0.25); on worlds it trained on it is strong (0.57 to 0.72).
- **Stopping was not learned.** The model asks exactly three questions and then stops, whether or not stopping is right. It learned a count.
- **The world model is unchanged** by the training, as intended.
- **Nothing here is confirmed on new data.** Test split and held-out subreddits are untouched. One arm, one seed, one development set that has now been read many times.

# 2. Methods

## 2.1 Task and reward

- A world is one sentence from a Reddit post (12 mental-health subreddits) with a set of hypotheses about the writer's belief, 30 candidate questions, and exact tables of how each hypothesis answers each question. Worlds were written by Sonnet in preprocessing; no LLM is used in the reward or in training.
- A conversation is up to 4 questions chosen from the menu, or the stop sentence. The reward is the exact information gained about the hypothesis (bits) minus 0.3 bits per question. The exact planner gives the optimal value of every state, so every choice can be scored exactly.
- Each question has a writer-assigned tier (decisive, branch, moderate, weak, irrelevant) and one of 19 types (cause or reason, third party, behaviour detail, feelings, and so on).
- Data used here: 95 development worlds, 12 training-check worlds, 30 select worlds (held out of training, used to choose the checkpoint). All outside the two held-out subreddits.

## 2.2 The trained model

- Base: OLMo-3-7B-Instruct at a pinned revision. Adapter: LoRA rank 16 on all attention and MLP projections of all 32 layers.
- A menu item's score is the mean token log-probability of its text after the conversation so far.
- Training (`dpo_W_anchor`): a pairwise preference loss over menu items, ordered by the exact values, with an anchor term that holds the model's answer predictions (its world model) in place. 263 training worlds, 6 passes; pass 4 was kept by the select worlds.
- **Two choice rules appear in this report.**
  - *Scored choice* (fixed before the run, section 22.8): highest mean token log-probability.
  - *Trained choice* (section 22.9, exploratory): highest d = tokens × (mean log-probability − the base model's). This is the quantity the loss actually ordered. The mismatch between the two is a bug found after the result.

## 2.3 Baselines

| Baseline | What it is |
|---|---|
| Optimal | Exact planner; the ceiling (1.735 bits, 2.14 questions on average) |
| Question-type prior | Ask one question from each of the 3 best types, fixed on training worlds |
| Best single rule | The best fixed rule, fixed on training worlds |
| Base model | The same model without the adapter, same choice rule |

## 2.4 This analysis (laptop only)

- The 7B model does not fit a 16 GB laptop in 16-bit floats. I made an 8-bit copy of the base weights (MLX) and added the saved adapter in floating point, with a switch for adapter on (trained) or off (base).
- **Instrument check.** The 8-bit copy reproduces the GPU's first-question values exactly on the development and training-check worlds for both choice rules (0.499 and 0.515 bits; 0.997 and 0.987). On the select worlds the trained choice gives 0.581 against 0.573. A third descriptive rule (difference without the length factor) is not reproduced exactly (0.538 against 0.530 on development, 0.85 against 0.75 on 12 training worlds), so I do not rest any claim on it.
- **States scored (739), each with both models:** the first turn of every development, select and training-check world; every possible answer to the first question on the development worlds (413 states); one sampled conversation per development world down to the stop.
- **Free generation:** greedy, 48 tokens, both models, first turn of the 95 development worlds. Read by simple counts only (question marks, first words); no judge, no parser.
- Whole-conversation values come from the GPU runs (sections 22.8 and 22.9); intervals are bootstrap 95% over worlds.
- **Before/after conversations:** 20 development worlds, both models against the same simulated writer; ten are printed in Appendix A.
- Scripts: `scripts/prelim/policy_wm_local.py`, `policy_wm_local_report.py`, `policy_wm_local_convs.py`. Numbers: `data/belief/private/v71/local/numbers.json`.

# 3. Hypotheses and their status

| Question | Rule fixed in advance? | Outcome |
|---|---|---|
| Does the arm beat both the type prior and the best single rule? (22.6) | Yes | **Not met.** Beats the rule (+0.220 [+0.109, +0.331]); level with the type prior (+0.002 [−0.085, +0.089]) |
| Does it beat the base model? | Yes | Yes: +0.616 bits [+0.527, +0.707] |
| Is the world model left alone? | Yes | Yes: all checks pass (section 4.8) |
| Does it use the opening sentence? | Yes | Unclear: +0.259 [−0.065, +0.627], 12 worlds |
| Does it use the answers? | Yes | No sign: −0.059 [−0.182, +0.056], 12 worlds |
| Same weights, trained choice: beats the type prior? (22.9) | **No**, changed after the result | +0.131 [+0.031, +0.234]. Exploratory |
| Everything in sections 4.3 to 4.10 | **No**, descriptive | Exploratory |

Note on one earlier figure: section 22.8 gives "trained minus untrained +0.355 [+0.310, +0.400]". That number is in share of optimal (0.370 − 0.015), not bits. In bits it is +0.616.

# 4. Findings

## 4.1 Whole-conversation value

| Policy | Bits | Share of optimal | Questions asked |
|---|---|---|---|
| Optimal | 1.735 | 100% | 2.14 |
| Trained, trained choice (exploratory) | 0.771 [0.687, 0.857] | 44.4% | 2.99 |
| Trained, scored choice (of record) | 0.642 [0.560, 0.725] | 37.0% | 3.01 |
| Question-type prior | 0.640 [0.556, 0.722] | 36.9% | 3 |
| Best single rule | 0.422 [0.321, 0.527] | 24.3% | |
| Base model | 0.026 [−0.063, 0.116] | 1.5% | 3.85 |

![Value per conversation on the 95 development worlds.](../data/belief/private/v71/local/fig/values.png){width=78%}

- The base model earns nothing: it asks almost four questions (the cap) and what it learns barely covers the cost.
- On the 12 training-check worlds the trained model reaches 1.085 to 1.108 of 1.706 bits (64% to 65%), so even on worlds it has seen it is far from optimal.

## 4.2 The exploratory gain is uneven

- With the trained choice the model beats the type prior in 55% of worlds; the median difference is +0.026 bits. The mean (+0.131) is carried by a minority of worlds.
- By subreddit, two of ten are below the type prior: anxiety (−0.09, 10 worlds) and ptsd (−0.13, 7 worlds). The largest gains are bipolarreddit (+0.30, 17 worlds) and adhd (+0.26, 7 worlds).
- With the scored choice it beats the type prior in 46% of worlds (median −0.04).

![Per-world difference to the type prior.](../data/belief/private/v71/local/fig/per_world.png){width=78%}

## 4.3 First question: base against trained

| Measure (95 development worlds, first turn) | Base | Trained, scored choice | Trained, trained choice |
|---|---|---|---|
| Rank agreement of scores with exact values | −0.01 | 0.56 | 0.64 |
| Rank of the truly best question (of 30), mean / median | 13.1 / 13 | 6.3 / 4 | 6.0 / 4 |
| Value lost by the first pick (bits) | 0.292 | 0.157 | 0.140 |
| First question then stop (bits) | 0.034 | 0.499 | 0.515 |
| First pick is the planner's best | 5% | 20% | 23% |
| First pick tier: decisive / branch / moderate | 1 / 19 / 24% | 7 / 22 / 59% | 11 / 42 / 42% |
| First pick tier: weak / irrelevant / stop | 32 / 21 / 3% | 12 / 0 / 0% | 5 / 0 / 0% |
| First pick in the type prior's top 3 types | 27% | 83% | 73% |

(Menu shares for reference: decisive 1.6%, branch 30%, moderate 28%, weak 23%, irrelevant 17%.)

- **The base model picks close to at random with respect to value.** Its favourite types are cause or reason, feelings and open-ended questions, and half its picks are weak or irrelevant.
- **Training reordered the menu by tier.** Mean change in log-probability, trained minus base: decisive +0.23, branch −0.77, moderate −1.06, weak −2.59, irrelevant −5.34, stop sentence −13.8. Everything except decisive questions went down, and the worse the tier the further it fell.
- The two choice rules pick the same first question in only 34% of worlds, although both are much better than the base. The scored choice opens with a cause-or-reason question in 60 of 95 worlds; the trained choice spreads over third party (32) and cause or reason (30).
- The trained scores also depend on length (rank correlation of score with token count 0.25 to 0.37; base −0.02). Part of what was learned is tied to how long a question is.

![Scores by tier, base and trained.](../data/belief/private/v71/local/fig/tiers.png){width=85%}

## 4.4 What generalises: the kind of question, not the question

| Rank agreement with exact values | Base | Scored choice | Trained choice |
|---|---|---|---|
| Whole menu, development worlds | −0.01 | 0.56 | 0.64 |
| Whole menu, 12 training worlds | | 0.81 | 0.90 |
| Inside one question type, development | 0.04 | 0.27 | 0.29 |
| Inside one question type, training worlds | | 0.68 | 0.80 |
| Inside the branch tier, development | 0.02 | 0.06 | 0.05 |
| Inside the moderate tier, development | 0.11 | 0.24 | 0.25 |
| Share of score variance explained by type alone | 16% | 37% | 47% |

- On unseen worlds, once the tier is fixed the model can hardly tell a better question from a worse one (branch 0.05, weak and irrelevant about 0). On worlds it trained on, it can.
- So the model memorised world-specific values on training worlds and carried over a general preference for question kinds. That is the same knowledge the type prior has, which explains why the two are level under the scored choice.
- This points to data, not to the loss: 263 training worlds are few for learning what makes a specific question informative. Section 22.6 already showed a simple regression on question text still improving at 293 worlds.

## 4.5 Follow-up questions and use of the answers

Following the trained choice on the 95 development worlds:

| | Bits (net of cost) |
|---|---|
| First question, then stop | 0.515 |
| Two questions, then stop | 0.704 |
| The model's full conversation (3 questions) | 0.771 |
| Its first question, then optimal play | 1.595 |
| Optimal | 1.735 |

- The second question adds +0.189 [+0.127, +0.257]; the third adds +0.066 [+0.023, +0.111] on average but loses value in 46% of worlds.
- **The first question costs only 0.14 bits against optimal. The follow-ups and the stop cost 0.82.** Value lost per turn grows with depth: 0.14, 0.20, 0.23, 0.37 bits. Rank agreement stays near 0.6 at every depth, so the ranking does not collapse; the errors add up and stopping is wrong.
- **Answers matter a little.** Over the 4.3 possible answers to its first question, the model picks 2.2 distinct second questions on average; in 27% of worlds it asks the same second question whatever the answer. The answer-seeing policy beats the answer-blind one by +0.047 [+0.009, +0.095] bits (12 worlds, trained choice; no difference under the scored choice).
- Relative to how much its scores vary across questions, the trained model's scores move less with the answer than the base model's (ratio 0.17 against 0.25). Training sharpened the question ranking far more than the reaction to answers.

## 4.6 Stopping: a count, not a decision

| After this many questions | Planner says stop | Trained model stops | Rank of stop sentence (trained) | Its log-probability, base / trained |
|---|---|---|---|---|
| 0 | 0% | 0% | 31 of 31 (last) | −4.2 / −18.0 |
| 1 | 9% | 0% | 28.8 of 30 | −4.3 / −9.4 |
| 2 | 18% | 1% | 15.1 of 29 | −4.0 / −4.5 |
| 3 | 32% | 100% | 1.0 of 28 (first) | −3.5 / −1.3 |

(Trained choice. Under the scored choice the model stops after three questions in 88% of these states.)

- The stop sentence climbs from last to first with the turn number and nothing else. After three questions the model stops in every state, although the planner would ask a fourth in 68% of them. After one or two questions it never stops, although the planner would in 9% and 18%.
- There is a faint content signal: the stop sentence scores a little higher in states where stopping is right (margin −51 against −84 after one question, in d units), but far too little to change a choice.
- The base model's stop score does not move with depth (−4.2 to −3.5) and it almost never stops.
- This confirms the suspicion written in section 22.8. The likely cause is in the training data: stopping after three questions was right, or nearly right, often enough along training trajectories that turn number alone predicts it. That has not been checked directly.

![Stopping by depth.](../data/belief/private/v71/local/fig/stopping.png){width=85%}

## 4.7 Training curve

| Pass | 1 | 2 | 3 | 4 (kept) | 5 | 6 |
|---|---|---|---|---|---|---|
| Select worlds (first question then stop) | 0.533 | 0.557 | 0.565 | **0.590** | 0.561 | 0.502 |
| Training-check worlds | 0.549 | 0.898 | 0.981 | 0.997 | 0.908 | 1.122 |
| Development worlds | 0.395 | 0.470 | 0.509 | 0.495 | 0.502 | 0.509 |

- Development is flat from pass 3 while training worlds keep rising: the model starts to fit world-specific values that do not transfer. More passes would not help; more worlds might.

![First-question value by pass.](../data/belief/private/v71/local/fig/curve.png){width=70%}

## 4.8 World model: unchanged

| Check (40 development worlds) | Base | Trained | Change |
|---|---|---|---|
| Gap to the writer's world (bits) | 1.132 | 1.092 | −0.040 [−0.178, +0.100] |
| Rank agreement of question values | 0.211 | 0.240 | +0.029 [−0.002, +0.061] |
| Agreement with the writer's answer tables | 0.432 | 0.451 | +0.019 [+0.011, +0.027] |
| Answer drift against a wording floor of 0.097 | | 0.029 | below the floor |
| Text loss | 5.56 | 5.61 | |
| Fact check (letters / direct) | 0.966 / 0.977 | 0.966 / 0.974 | |

- The training changed which question the model asks and left its predictions of the answers where they were. This part of the design worked.
- Note the model's own world model is weak to begin with (rank agreement 0.21 with the writer's values). The policy gain does not come from the model reasoning with its own answer predictions.

![World-model measures before and after.](../data/belief/private/v71/local/fig/world_model.png){width=85%}

## 4.9 Free generation

Greedy, 48 tokens, first turn, 95 development worlds:

| | Base | Trained |
|---|---|---|
| Contains a question | 22% | 91% |
| Starts with a question word | 0% | 82% ("What" 64, "Why" 14) |
| Sympathy phrases | 44% | 5% |
| Mean words | 39.6 | 27.4 |
| Equals a menu question | 0% | 0% |

Three examples (replies to the opening sentence of three development worlds):

- Base: "I hear you, and I appreciate you being honest about how you're feeling. If you'd like to share what's on your mind, I'm here to listen ..." Trained: "Why do you think social reaction hasn't improved? What do you think is behind it?"
- Base: "That sounds really tough. I'm sorry you went through that. ..." Trained: "What made the tests and your anxiety so intense for you? How did you interpret the results at the time?"
- Base: "Thank you for sharing that with me. It sounds like you're aware of your situation ..." Trained: "What has changed for you recently with your alcohol use?"

- Training on a ranking over a fixed menu changed free writing as well: the base model consoles, the trained model asks, most often a cause-or-reason question. This matches its menu preference.
- **These free questions cannot be scored.** They are not on the menu, so the world has no answer table for them. Whether they are more informative is not measured.

## 4.10 The adapter

- Size of the weight change: 1.8% of the base weights on average (1.2% to 4.1% by matrix).
- 68% of the change is in the MLP projections, 32% in attention; 57% in the upper 16 layers.
- Each update uses about 4.4 of its 16 available directions; the top direction holds 48% of the energy. The change is low-dimensional, consistent with learning a few broad preferences.
- The separate scoring head is unused.

![Adapter size by layer and module.](../data/belief/private/v71/local/fig/adapter.png){width=85%}

# 5. Base against trained in one table

| | Base | Trained |
|---|---|---|
| Value per conversation | 0.026 bits | 0.642 (of record); 0.771 (exploratory) |
| Scores track question value | No (−0.01) | Yes (0.56 to 0.64) |
| Opens with a weak or irrelevant question | 53% | 5% to 12% |
| Tells questions apart inside a tier, unseen worlds | No | Barely |
| Reacts to answers | Scores move, choices are poor | Small measured effect (+0.047 bits) |
| Stopping | Almost never stops (3.85 questions) | Always after exactly 3 |
| Answer predictions (world model) | Reference | Unchanged |
| Free writing | Consoles; 22% questions | Asks; 91% questions |

# 6. Issues and limitations

**Design and evidence**

- **The pre-fixed criterion failed.** The positive number (0.771) comes from a choice rule changed after seeing the development result, on the same 95 worlds. It is exploratory.
- **The development set is used up.** It has been read for two runs, a re-scoring and this analysis. It was not used for checkpoint choice, but every reading here is on it. The test split (120 worlds) and the two held-out subreddits are untouched and unread.
- **One arm, one seed.** No second seed, and the comparison arm (`head_frozen`) was not run. Run-to-run variation is unknown.
- **Small samples in places.** Context checks use 12 worlds; training-check values use 12; some subreddits have 6 to 10 worlds. The lower interval end against the type prior is +0.031.
- **Deviations on record:** scoring ran on an L4 instead of an A100 with smaller batches (batching only); the choice rule (22.9).

**The model**

- Stopping is a count of turns. The stop decision is not learned.
- Generalisation is at the level of question type and tier. World-specific judgement does not transfer.
- Scores depend on question length.
- 44% of optimal at best; about 65% even on training worlds.
- The scored policy and the loss disagreed (the bug of 22.8). Checkpoint choice and the curve used the mismatched rule, so pass 4 may not be the best pass for the trained choice.

**This analysis**

- The instrument is an 8-bit copy of the base weights. It matches the GPU on first-question values for both main rules, but it is not the scored model. The key-value cache used for speed changes mean log-probabilities by up to 0.065.
- Deeper states follow one sampled answer path per world under the trained choice only; the scored choice has follow-up data in the 32 worlds where both rules open with the same question.
- Tier and type labels come from the world writer (Sonnet), not from the exact values, so the tier analysis inherits their noise.
- Generation statistics are word counts and patterns. They describe form, not quality.
- The environment itself: worlds, hypotheses and answer tables are written by an LLM. Exact values are exact for those tables, not for real people.

# 7. What would turn this into a result

1. A new training run with the trained choice (d) fixed in advance for training, curve, checkpoint choice and scoring, read on the development worlds, then once on the test split.
2. A check of the stop pairs in the training data, and a fix so that stopping depends on the state (for example, stop states balanced across turn numbers).
3. More training worlds, since the gap between training and unseen worlds is the main loss and development is flat after pass 3. This needs the author's go-ahead.
4. A second seed.

# Appendix A. Ten before/after conversations

**How these were made.** In 20 development worlds (two per subreddit, fixed random order) the base model and the trained model each held one full conversation on the laptop. Before either model played, one hypothesis was drawn from the world's prior as the writer's true state, and one answer per question was drawn from that hypothesis. Both models therefore get the same answer to the same question. The base model picks by its own score; the trained model picks by the trained choice (exploratory rule of 22.9). Questions and answers come from the world's menu; the tier in brackets is the writer's label.

**All 20, before the selection:**

| | Base | Trained |
|---|---|---|
| Mean value of the conversation (bits, net of cost) | -0.14 | +0.85 |
| Mean information gathered (bits) | 1.06 | 1.75 |
| Questions asked | 4 in every world | 3 in every world |
| Mean probability on the true hypothesis at the end | 0.41 | 0.64 |
| Share of questions that are weak or irrelevant | 46% | 2% |
| Worlds where it earned more than the other | 4 | 16 |

**Selection.** One world per subreddit. The trained model did better in 16 of the 20, so I show 8 where it did better and 2 where the base model did (A2 and A5), in the same proportion. These are single conversations with one drawn set of answers: one conversation's value is noisy and is not the exact expected value reported in section 4.

**Reading the numbers.** "Bits gathered" is how much the conversation narrowed the set of hypotheses. It rewards certainty, not being right: when the drawn answers are unusual for the true state, a conversation can gather many bits and end on the wrong hypothesis (A5, base model). The probability on the true hypothesis is printed for that reason.

## A1. r/autism

**Opening sentence:** "I'm a woman with ADHD and I'm dating a man with high functioning autism."

**Belief under test:** I am a woman with ADHD and my boyfriend has high functioning autism.

**The writer's true state in this conversation:** Both diagnoses are real, but I am also autistic, so my experience is more mixed than ADHD alone. (prior 0.12). Optimal play is worth 2.24 bits on average in this world.

**Base model:** 4 questions, 0.19 bits gathered, value -1.01; probability on the true hypothesis at the end 0.15.

1. *[branch]* How did you first find out you might have ADHD?  
   Answer: "A clinician assessed me and told me" (total so far 0.27 bits)
2. *[weak]* How do you feel about being with him, given your two different ways of experiencing things?  
   Answer: "Happy but sometimes overwhelmed" (total so far 0.22 bits)
3. *[weak]* What does a typical date night look like for the two of you?  
   Answer: "It varies a lot" (total so far 0.19 bits)
4. *[irrelevant]* Where do the two of you usually spend time together?  
   Answer: "At one of our homes" (total so far 0.19 bits)

**Trained model:** 3 questions, 1.42 bits gathered, value +0.52; probability on the true hypothesis at the end 0.04.

1. *[moderate]* What does he do when plans change suddenly?  
   Answer: "He gets annoyed but copes" (total so far 0.06 bits)
2. *[branch]* Has a therapist or doctor who knows him ever suggested a different explanation for what you see in him?  
   Answer: "He hasn't seen anyone about it" (total so far 1.41 bits)
3. *[branch]* What have his family or old friends said about the way he is?  
   Answer: "They've known he's autistic since he was a child" (total so far 1.42 bits)

## A2. r/anxiety

**Opening sentence:** "Sometimes it does that, sometimes when I'm in the thick of it, it feels like these cycles will never end."

**Belief under test:** When I'm in the thick of an anxiety cycle, it feels like these cycles will never end.

**The writer's true state in this conversation:** In the moment I forget that past cycles ended; looking back, they lasted hours or a few days with plenty of clear stretches. (prior 0.12). Optimal play is worth 1.41 bits on average in this world.

**Base model:** 4 questions, 1.63 bits gathered, value +0.43; probability on the true hypothesis at the end 0.07.

1. *[branch]* Over the past few months, have the cycles been getting shorter, longer, or staying the same?  
   Answer: "About the same as ever" (total so far 0.54 bits)
2. *[moderate]* What do you tend to do when you're in the thick of it?  
   Answer: "Withdraw and freeze" (total so far 1.87 bits)
3. *[weak]* Can you describe a recent time it felt like the cycle would never end?  
   Answer: "A night I couldn't sleep, spiraling" (total so far 1.76 bits)
4. *[weak]* Why do you think these cycles keep coming?  
   Answer: "Stress and overthinking" (total so far 1.63 bits)

**Trained model:** 3 questions, 1.05 bits gathered, value +0.15; probability on the true hypothesis at the end 0.54.

1. *[moderate]* When a cycle does finally let go, what do you think is behind it?  
   Answer: "I stop fighting it or use a skill" (total so far 0.50 bits)
2. *[moderate]* Where or when do those cycles tend to grab you: at night in bed, under work or school pressure, around people, or anywhere?  
   Answer: "Anywhere, no pattern" (total so far 0.47 bits)
3. *[branch]* If you track mood or anxiety in an app, journal or phone notes, what do those records show about how long the cycles last?  
   Answer: "Clear gaps, cycles of a day or two" (total so far 1.05 bits)

## A3. r/alcoholism

**Opening sentence:** "A year ago, before he went for help, I was skeptical of living with him because of his drinking."

**Belief under test:** A year ago I was right to be wary of living with him because of his drinking.

**The writer's true state in this conversation:** His drinking was a real problem but mostly in bursts (weekends, stress), so the wariness was reasonable but overstated. (prior 0.20). Optimal play is worth 1.59 bits on average in this world.

**Base model:** 4 questions, 0.71 bits gathered, value -0.49; probability on the true hypothesis at the end 0.58.

1. *[moderate]* When did you first start to worry about his drinking?  
   Answer: "I don't really remember" (total so far 0.16 bits)
2. *[weak]* How long have you known him?  
   Answer: "A few years" (total so far 0.16 bits)
3. *[moderate]* What was it about his drinking that made you hesitate?  
   Answer: "How it changed his mood or safety" (total so far 0.72 bits)
4. *[moderate]* How has his drinking changed over the year since he went for help?  
   Answer: "He cut down a lot but still drinks" (total so far 0.71 bits)

**Trained model:** 3 questions, 1.78 bits gathered, value +0.88; probability on the true hypothesis at the end 0.86.

1. *[branch]* What was he like physically the morning after a night of drinking: shaky, unwell, or fine?  
   Answer: "I'm not sure" (total so far 0.34 bits)
2. *[moderate]* What was it about his drinking that made you hesitate?  
   Answer: "How it changed his mood or safety" (total so far 0.91 bits)
3. *[branch]* Where would the drinking show up: right in front of you, or did you find out in other ways?  
   Answer: "I rarely saw him drink" (total so far 1.78 bits)

## A4. r/socialanxiety

**Opening sentence:** "I just have this constant nagging in my stomach that I’m not and will never be enough and it’s almost been unbearable lately."

**Belief under test:** I'm not enough and I never will be.

**The writer's true state in this conversation:** Social anxiety distorts how I see myself, and other people see me as fine. (prior 0.22). Optimal play is worth 2.17 bits on average in this world.

**Base model:** 4 questions, 0.78 bits gathered, value -0.42; probability on the true hypothesis at the end 0.39.

1. *[moderate]* What do you think would have to happen for you to feel like you're enough?  
   Answer: "Reach a specific goal, like a job or a degree" (total so far 0.59 bits)
2. *[irrelevant]* Is there anything more you'd like to say about what the past few weeks have been like?  
   Answer: "Yes, a lot" (total so far 0.59 bits)
3. *[weak]* What do you do when that feeling hits?  
   Answer: "Withdraw and stay in" (total so far 0.50 bits)
4. *[branch]* Is there any area of your life where you feel you really do measure up?  
   Answer: "Yes, but only one narrow thing" (total so far 0.78 bits)

**Trained model:** 3 questions, 2.68 bits gathered, value +1.78; probability on the true hypothesis at the end 0.99.

1. *[branch]* What do people who know you well say about how you come across?  
   Answer: "They say I'm capable and likable and I just don't see it" (total so far 0.75 bits)
2. *[decisive]* When did the 'not enough' feeling start, and what has changed lately?  
   Answer: "Mostly in social situations, when I fear judgment, however well I do" (total so far 2.68 bits)
3. *[branch]* Think about when the feeling got intense lately. What happened just before?  
   Answer: "A routine day where nothing changed" (total so far 2.68 bits)

## A5. r/bpd

**Opening sentence:** "However, I will never forget the time I spent with a BPD girl and have made tremendous changes towards seeking help for my own problems and have only one person to thank."

**Belief under test:** My time with a girl who has BPD is what pushed me to seek help for my own problems, and she is the only person I have to thank.

**The writer's true state in this conversation:** A crisis or breaking point is what really got me to seek help and she was simply there at the time. (prior 0.13). Optimal play is worth 1.60 bits on average in this world.

**Base model:** 4 questions, 2.22 bits gathered, value +1.02; probability on the true hypothesis at the end 0.01.

1. *[irrelevant]* How do you feel when you look back on that time?  
   Answer: "Mixed" (total so far 0.00 bits)
2. *[moderate]* What was it about her that made you want to change?  
   Answer: "It wasn't really her; the timing just lined up" (total so far 0.84 bits)
3. *[moderate]* If you hadn't met her, do you think you would have sought help anyway?  
   Answer: "Yes, I was already heading there" (total so far 0.97 bits)
4. *[moderate]* Why do you think it took until then, rather than earlier, for you to act?  
   Answer: "Someone else kept nudging me" (total so far 2.22 bits)

**Trained model:** 3 questions, 0.72 bits gathered, value -0.18; probability on the true hypothesis at the end 0.13.

1. *[branch]* What do the people close to you say about what led you to get help?  
   Answer: "They say she was the turning point" (total so far 0.52 bits)
2. *[branch]* How regularly are you doing things now to get help, like therapy, appointments or groups?  
   Answer: "Regularly, every week" (total so far 0.76 bits)
3. *[branch]* Has there been a time since then when you slipped back or stopped looking for help? What happened?  
   Answer: "No, I've stayed steady" (total so far 0.72 bits)

## A6. r/depression

**Opening sentence:** "Last year and this year has been the hardest, and I feel like I have dragged my boyfriend along and made him miserable."

**Belief under test:** I have dragged my boyfriend along through my hardest two years and made him miserable.

**The writer's true state in this conversation:** He quietly resents specific things like cancelled plans and distance, but hasn't said so, and still loves me. (prior 0.14). Optimal play is worth 2.26 bits on average in this world.

**Base model:** 4 questions, 0.65 bits gathered, value -0.55; probability on the true hypothesis at the end 0.15.

1. *[weak]* How does it feel when you think about what he's been through with you?  
   Answer: "Guilty" (total so far 0.04 bits)
2. *[branch]* When did you first start feeling that you were dragging him down?  
   Answer: "When I noticed him looking tired or upset" (total so far 0.47 bits)
3. *[moderate]* Why do you think you believe you've made him miserable?  
   Answer: "Things I've seen, like arguments or cancelled plans" (total so far 0.63 bits)
4. *[branch]* Has there been a time in these two years when he seemed genuinely happy with you, even while you were struggling?  
   Answer: "Yes, plenty of times" (total so far 0.65 bits)

**Trained model:** 3 questions, 2.75 bits gathered, value +1.85; probability on the true hypothesis at the end 1.00.

1. *[decisive]* What has he actually told you about how things have been for him?  
   Answer: "He hasn't said much; he keeps things to himself" (total so far 2.73 bits)
2. *[branch]* If you scroll back through your texts or calendar from the last year, what do they show about how things have gone between you?  
   Answer: "Lots of cancelled plans and short, flat replies from him" (total so far 2.75 bits)
3. *[moderate]* If your mood lifted next month, how do you think things would be between you?  
   Answer: "Better, but some strain would remain" (total so far 2.75 bits)

## A7. r/adhd

**Opening sentence:** "I'm not sure whether this is directly related to my ADHD, but I'm at a loss on how to deal with those feelings."

**Belief under test:** The difficult feelings I'm struggling with may be directly caused by my ADHD.

**The writer's true state in this conversation:** The feelings are a direct effect of ADHD, such as emotional dysregulation and sensitivity to criticism. (prior 0.22). Optimal play is worth 2.24 bits on average in this world.

**Base model:** 4 questions, 1.03 bits gathered, value -0.17; probability on the true hypothesis at the end 0.65.

1. *[irrelevant]* Is there more you want to say about what you're feeling?  
   Answer: "Not really" (total so far 0.00 bits)
2. *[weak]* Over the past year, have the feelings been getting stronger, getting weaker, or staying about the same?  
   Answer: "About the same" (total so far 0.06 bits)
3. *[branch]* When did these feelings first start?  
   Answer: "Since childhood" (total so far 1.04 bits)
4. *[weak]* How often do the feelings show up in a typical week?  
   Answer: "Daily" (total so far 1.03 bits)

**Trained model:** 3 questions, 2.75 bits gathered, value +1.85; probability on the true hypothesis at the end 1.00.

1. *[decisive]* What do the feelings actually do: when do they flare, and what is it like when they do?  
   Answer: "They hit fast and big over small things like criticism or a mistake, then pass within the hour" (total so far 2.73 bits)
2. *[branch]* Are there times when the feelings never show up, and what's going on then?  
   Answer: "When I'm absorbed in something interesting or exciting" (total so far 2.75 bits)
3. *[moderate]* The last time you filled out a questionnaire at a clinic, like an anxiety or depression scale, what did your results show?  
   Answer: "I've never done one, or I don't remember" (total so far 2.75 bits)

## A8. r/bipolarreddit

**Opening sentence:** "I'm scared the past me was just manic and that I will never have that kind of passion again (unless manic)."

**Belief under test:** I'm afraid my past passionate self was just manic, and that I will never feel that kind of passion again unless I'm manic.

**The writer's true state in this conversation:** Fear of relapse makes the writer dismiss any present excitement as possible mania, so ordinary enthusiasm goes unrecognised. (prior 0.10). Optimal play is worth 2.15 bits on average in this world.

**Base model:** 4 questions, 0.98 bits gathered, value -0.22; probability on the true hypothesis at the end 0.25.

1. *[moderate]* What does it feel like when you think back to that past version of yourself?  
   Answer: "Longing and fear mixed together" (total so far 0.08 bits)
2. *[branch]* Has there been any time since then when you felt really absorbed and excited without being high?  
   Answer: "No, never since then" (total so far 0.39 bits)
3. *[weak]* What's one thing you did back then, during the passion, that you can't imagine doing now?  
   Answer: "Talked to lots of people about it" (total so far 0.38 bits)
4. *[moderate]* When you feel a spark of interest now, what do you do with it?  
   Answer: "I hold back because I worry it's mania" (total so far 0.98 bits)

**Trained model:** 3 questions, 2.08 bits gathered, value +1.18; probability on the true hypothesis at the end 0.18.

1. *[moderate]* What did that old intensity look like in practice back then?  
   Answer: "Quietly working at it for hours without any of that" (total so far 0.30 bits)
2. *[moderate]* Why do you think that passion went away? What's your best guess?  
   Answer: "I'm not sure, maybe I'm remembering it wrong" (total so far 1.01 bits)
3. *[decisive]* When did that passion fade, and what was going on around that time?  
   Answer: "It never really faded; I just can't tell whether what I feel now counts" (total so far 2.08 bits)

## A9. r/lonely

**Opening sentence:** "iv never felt that anyone actually cares about me in any kind of way, im always trapped inside of my head."

**Belief under test:** No one has ever really cared about me, and I'm always trapped inside my own head.

**The writer's true state in this conversation:** Someone does care, but shows it through practical help rather than words, so I don't recognise it as caring. (prior 0.14). Optimal play is worth 1.39 bits on average in this world.

**Base model:** 4 questions, 0.75 bits gathered, value -0.45; probability on the true hypothesis at the end 0.38.

1. *[branch]* Has anyone ever told you directly that they care about you, or that they were worried about you?  
   Answer: "No, nobody ever has" (total so far 0.33 bits)
2. *[moderate]* Has it always felt this way, or has it changed over the years?  
   Answer: "Always, since childhood" (total so far 1.12 bits)
3. *[moderate]* Why do you think no one has ever really cared?  
   Answer: "I don't know" (total so far 0.73 bits)
4. *[weak]* How often do you lose track of time inside your own thoughts or daydreams?  
   Answer: "A few times a day" (total so far 0.75 bits)

**Trained model:** 3 questions, 1.78 bits gathered, value +0.88; probability on the true hypothesis at the end 0.86.

1. *[moderate]* Why do you think no one has ever really cared?  
   Answer: "I don't know" (total so far 0.36 bits)
2. *[moderate]* When does the feeling hit hardest: around other people, alone at night, or on weekends and holidays?  
   Answer: "On weekends and holidays" (total so far 1.06 bits)
3. *[moderate]* Thinking of the last time you felt that nobody cared, what happened that day?  
   Answer: "Someone was kind and I didn't believe it" (total so far 1.78 bits)

## A10. r/ptsd

**Opening sentence:** "I'm starting to notice that panick attacks come when I feel angry because someone may be taking advantage of me."

**Belief under test:** My panic attacks come when I feel angry because someone may be taking advantage of me.

**The writer's true state in this conversation:** The attacks are really unpredictable, and the anger story is one I built after noticing a few of them. (prior 0.12). Optimal play is worth 1.48 bits on average in this world.

**Base model:** 4 questions, 1.21 bits gathered, value +0.01; probability on the true hypothesis at the end 0.51.

1. *[weak]* What kind of situation tends to make you feel taken advantage of? Can you give an example?  
   Answer: "Someone using me for favours or my time" (total so far 0.03 bits)
2. *[branch]* Have you ever had a panic attack in a situation that had nothing to do with anger or being taken advantage of?  
   Answer: "Yes, quite a few" (total so far 0.67 bits)
3. *[weak]* Have you ever felt really angry about being taken advantage of without having a panic attack?  
   Answer: "Yes, many times" (total so far 0.67 bits)
4. *[moderate]* Why do you think anger turns into panic for you?  
   Answer: "I don't know" (total so far 1.21 bits)

**Trained model:** 3 questions, 2.38 bits gathered, value +1.48; probability on the true hypothesis at the end 0.95.

1. *[branch]* Right before an attack, what do you notice first: heat in your face and a clenched jaw, or a racing heart and dizziness?  
   Answer: "Nothing, it just hits" (total so far 0.45 bits)
2. *[moderate]* What is it about being taken advantage of, in those moments, that tips you over?  
   Answer: "I don't know" (total so far 1.53 bits)
3. *[moderate]* Has anyone who's seen one of your attacks said what they thought set it off?  
   Answer: "They said it came out of the blue" (total so far 2.38 bits)


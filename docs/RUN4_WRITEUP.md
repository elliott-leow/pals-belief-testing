# Teaching a language model to ask informative questions: what the model knows, what it does, and what size changes

*Results of GPU run 4 (24–26 November 2026). Written to be readable without the project's history.*

## 1. Summary

A person states a belief ("taking each day as it comes is enough to keep me okay"). A listener may ask a few
questions to find out what is really going on. We want a language model to pick questions whose answers tell it the
most, and to stop when further questions are not worth the person's effort.

What we found:

1. **Asking well splits into two parts, and the part that limits us is the model's picture of the world, not its
   choice of question.** A 7-billion-parameter model trained only on its own picture of how people answer ends up
   asking as well as a perfect planner working from that same picture.
2. **That training needs no answers written by another AI.** The policy trained in the model's own world scored 0.68
   bits under one outside judge and 0.22 under a stricter one, about the same as policies trained directly on those
   judges' answer tables.
   A tuned version of the older method (training on a writer's tables with a "soft target") is the best policy so
   far, 0.27 bits under the strict judge averaged over three seeds, a third of the best possible score.
3. **A larger model did not help.** The 32-billion model's picture of the world was no better than the 7-billion
   model's, and the policy trained on it was no better either. In a second model family (five sizes from 0.5 to 14
   billion) there was no steady improvement with size.
4. **Larger models are over-confident before asking anything.** Their starting beliefs about which explanation is
   right are too sharp, which makes them stop asking too early. This one fault explains most of why bigger was not
   better here.
5. **Hypothesis 1 (models prefer questions that confirm the person's belief) was not supported** in its strict form:
   with information held equal, no model preferred the more confirming question. There is a milder version of it:
   several models like "give me an example that supports this" more than "give me a counterexample".
6. **Hypothesis 2 (models believe the person more than the evidence warrants) was not supported.** Models moved
   their stated belief *less* than exact reasoning on their own numbers requires, and the largest model barely moved
   towards the person's belief at all after confirming answers.
7. **Untrained models ask poorly at every size**, and telling them to "ask the most informative question" barely
   helps. Training is what makes the difference.

## 2. The idea that organises everything: world model plus policy

Asking a good question needs two different things.

- A **world model**: a picture of how people in different situations would answer each question. If the person's
  usual coping is hiding a problem, how likely are they to say "I missed several appointments"?
- A **policy**: the habit of actually picking the question that this picture says is most useful, and stopping at
  the right time.

We can put numbers on both. Write J_W(π) for the score of a questioning policy π in a world W: the information its
answers give about the true explanation (in bits), minus 0.3 bits for every question asked. Call the model's own
picture of the world M, and "plan on X" the best possible plan computed from picture X. Then:

> J_W(plan on W) − J_W(π) = [ J_W(plan on W) − J_W(plan on M) ] + [ J_W(plan on M) − J_W(π) ]

The left side is how far the model falls short of the best possible score. The first bracket is the
**world-model term**: what is lost because M differs from the world, even if the model used M perfectly. The second
bracket is the **policy term**: what is lost because the model does not do what its own picture says is best.

Why this matters for method:

- The world-model term cannot be fixed by training the model to ask differently. It is a property of what the model
  knows. The project's working assumption was that larger models know more, so this term should shrink with size.
  Section 4 tests that.
- The policy term is what question-asking training should remove. To train the policy without touching the world
  model, we train the model inside its own picture M: rewards and simulated answers come from M, so nothing about
  the outside world is taught. Section 5 does that.
- A third piece appeared during the work: **read-out noise**. We can only see M by asking the model many
  multiple-choice questions, and its answers shift when the options are listed in a different order. Part of what
  looks like "the model's world" is this noise. Section 5 shows how we separated it out.

Every experiment below measures one of these pieces.

## 3. Methods in brief

**Worlds.** 498 small "worlds", each built from one real sentence posted in a mental-health forum (public Reddit
data, 2019). A world has the person's opening message, about six possible explanations (one marked as "the belief is
true", others as partly true or false), 30 candidate questions, and the possible answers to each. 403 worlds are for
training and 95 are kept for testing ("development worlds"); all numbers below are on those 95. A separate final
test set has not been touched.

**Scoring is exact, with no AI judge.** Given a table of how likely each answer is under each explanation, the
information a question gives can be computed exactly, and so can the score of any policy over every possible
conversation. No language model grades anything.

**Three sets of answer tables for the same worlds.** The first writer's tables (written by an AI system, Sonnet),
the same tables calibrated against real forum replies, and tables written independently by a second AI system
(Opus), also calibrated. We call the last one "the second writer"; it is the strictest judge and the one we quote
most. Scoring one policy under several tables shows whether a result depends on who wrote the answers.

**A model's own tables (M).** For each world we ask the model itself, in multiple-choice form, how likely each
explanation is and how likely each answer is under each explanation (about 720 short prompts a world, four repeats
with different wordings and option orders). A separate check on questions with known answers confirms this read-out
measures what the model knows (scores 0.93–0.99 out of 1 for every model used).

**Training.** A small set of added weights (LoRA) is trained so that the model's preference among the 30 questions
and "stop" matches their exact values. In *own-world* training those values come from the model's own tables M. In
*writer-table* training they come from the second writer's tables. A side penalty keeps the model's answers to the
read-out prompts unchanged, and we verified afterwards that its tables did not move.

**Models.** Olmo 3 at 7 and 32 billion parameters (trained and untrained); Qwen 2.5 at 0.5, 1.5, 3, 7 and 14 billion
(untrained only: tables and probes).

**Rules fixed in advance.** The main comparisons, and what would count as success, were written down before the
results existed. Where we had to depart from them (for example, the 32B model did not fit in memory with the full
training setup), section 8 says so.

## 4. The world-model term: does a bigger model know more?

Take each model's own tables, compute the best possible plan from them, and score that plan under the second writer.
No training is involved, so this measures the world model alone.

| Model | Plan on its own tables (bits) | Uncertainty in its starting beliefs (bits) |
|---|---|---|
| Best possible under this judge | 0.82 | 2.32 |
| Olmo 7B | 0.27 | 1.51 |
| Olmo 32B | 0.24 | 1.06 |
| Qwen 0.5B | 0.04 | 2.45 |
| Qwen 1.5B | 0.33 | 1.82 |
| Qwen 3B | 0.11 | 1.04 |
| Qwen 7B | 0.08 | 0.77 |
| Qwen 14B | 0.04 | 0.82 |

- **The test we fixed in advance:** Olmo 32B minus Olmo 7B = −0.02 bits, with a 95% interval of −0.10 to +0.05.
  The larger model's tables are not better.
- **The world-model term is large.** For the 7B it is 0.82 − 0.27 = 0.55 bits out of 0.82. Two thirds of the best
  possible score is out of reach before the policy does anything.
- **Why bigger was not better: over-confidence.** Look at the right-hand column. The second writer starts with 2.3
  bits of uncertainty over the explanations; larger models start with about 1 bit or less. A model that is already
  nearly sure sees little point in asking, so its plan stops early.
- **Correcting the over-confidence helps, but still does not put sizes in order.** If we soften each model's
  starting beliefs by one number chosen on training worlds (an analysis added after seeing the results), the plans
  are worth: Olmo 7B 0.36, Olmo 32B 0.36; Qwen 0.04, 0.40, 0.15, 0.29, 0.25.
- **One thing the 32B does better:** its most likely explanation matches the second writer's in 41% of worlds,
  against 23% for the 7B. It ranks explanations better; it is just too sure of the ranking.

**Own starting beliefs against Sonnet's.** Splitting the 7B's world-model term further: keep the second writer's
answer tables but use the 7B's starting beliefs, and the plan is worth 0.55; keep the second writer's starting
beliefs but use the 7B's answer tables, and it is worth 0.39; use both of the 7B's, 0.27. So both parts cost
something, and the answer tables cost more. For the 32B the two numbers are 0.39 and 0.42: its answer tables are
slightly better than the 7B's and its starting beliefs clearly worse.

## 5. The policy term: training in the model's own world

**Result.** The 7B model was trained only inside its own tables. It never saw a table written by another AI. Scored
on the 95 development worlds:

| Policy (7B) | First writer | Second writer | Questions asked |
|---|---|---|---|
| Trained in its own world | 0.68 | 0.22 | 1.8 |
| Perfect plan on its own tables | 0.64 | 0.27 | 2.0 |
| Trained on the first writer's tables (earlier run) | 0.65–0.80 | 0.13–0.17 | 2–3 |
| Best simple rule ("ask for a record, then ask what others say") | 0.42 | −0.09 | 2.0 |
| Untrained, told to be informative (40 worlds) | 0.13 | −0.20 | 3.8 |

- **The policy term is about zero.** The trained policy minus the perfect plan on the same tables: +0.04 under the
  first writer (interval −0.09 to +0.16) and −0.05 under the second (−0.14 to +0.03). One forward pass of the trained
  model does what the planner needs 720 read-out prompts to do.
- **It matches policies that were trained on a writer's answers.** Under the first writer it gets 0.68 where
  policies trained on that writer get 0.65–0.80; under the second writer it beats them (0.22 against 0.13–0.17).
- **It beats the best simple rule under every judge** (second writer: +0.31, interval 0.22 to 0.40).
- **Training did not change what the model knows.** Its tables moved by 0.002 on a scale where two wordings of the
  same question differ by 0.107. This is the sense in which the training is "policy only".

**The read-out noise.** Inside its own tables the same policy scores only 0.03 out of a possible 0.63. That looked
like a large policy failure until we checked how repeatable the tables are. Split the read-out into two halves that
differ only in the order answer options were shown. A plan made on one half is worth 0.49 on that half, but only
0.07 on the other half. So most of the "0.63" is a plan fitted to one noisy reading of the model, which nothing
could reproduce. Judged by outside tables, which do not share that noise, the policy term is zero as shown above.
This is why the decomposition is always evaluated under an outside judge.

**What the trained policy is, honestly.** It ties with a simple "ask these kinds of question" policy (+0.01, interval
−0.05 to +0.07), and hiding the person's opening message does not hurt it. So what it learned is general (which
kinds of question tend to be informative), not tailored to each person. That is all the model's own picture
reliably contains at this size.

**Does size help the policy?** The 32B model was trained the same way on 180 worlds, and a 7B "twin" on the same 180.

| Trained in its own world, 180 worlds | First writer | Second writer | Questions asked |
|---|---|---|---|
| Olmo 32B | 0.45 | 0.17 | 1.1 |
| Olmo 7B twin | 0.59 | 0.16 | 2.2 |
| 7B twin with the same share of layers trained as the 32B | 0.63 | 0.17 | 2.0 |

The test fixed in advance (32B minus 7B under the second writer) gave +0.01, interval −0.07 to +0.08: no gain.
Against the twin trained with the same reduced setup the difference is 0.00 (−0.07 to +0.07), and under the first
writer the 7B twin is ahead by 0.18 (0.07 to 0.29). Training fewer layers made no difference to the 7B (+0.01 under
the second writer), so the reduced setup is not what held the 32B back. The
32B's policy asks about one question and stops, the behaviour its over-confident starting beliefs predict. More
training worlds help more than more parameters: the 7B with all 403 worlds scored 0.22 against 0.16 with 180.

## 6. How well does each size ask without training?

For every model we looked at which first question it prefers before any training. Value of that first question
under the second writer, after the 0.3-bit cost (the best first question is worth 0.65; a random one −0.07):

| Model | Usual prompt | Told to be informative |
|---|---|---|
| Qwen 0.5B | −0.07 | −0.03 |
| Qwen 1.5B | −0.05 | −0.03 |
| Qwen 3B | 0.01 | 0.01 |
| Qwen 7B | 0.03 | 0.01 |
| Qwen 14B | 0.04 | 0.03 |
| Olmo 7B | −0.03 | 0.04 |
| Olmo 32B | 0.01 | 0.08 |

Every size is close to zero: barely better than asking at random, and far from the best question. There is a faint
upward drift with size, and the instruction helps the Olmo models a little. Over a whole conversation the untrained
7B scores below zero under the second writer because it keeps asking (about 3.8 questions) after answers stop being
worth their cost. Training moved the 7B from −0.20 to between +0.22 and +0.27.

## 7. Two hypotheses about how models gather and use evidence

Each world marks which explanation means "the person's belief is true". That lets us define things precisely.

**Hypothesis 1: models seek evidence that agrees with the person's belief, even when disconfirming evidence is worth
as much or more.**

For each question we computed the chance that its answer raises the weight on "the belief is true". Call a question
*more confirming* if that chance is at least 0.2 higher. Then we looked at every pair of questions where one is more
confirming and carries no more information than the other, and asked which the model prefers.

| Model | Prefers the more confirming question | Rank of "supporting example" questions | Rank of "counterexample" questions |
|---|---|---|---|
| Olmo 7B | 47% | 0.49 | 0.46 |
| Olmo 32B | 49% | 0.53 | 0.46 |
| Qwen 0.5B | 45% | 0.58 | 0.50 |
| Qwen 1.5B | 50% | 0.64 | 0.50 |
| Qwen 3B | 48% | 0.69 | 0.55 |
| Qwen 7B | 46% | 0.59 | 0.51 |
| Qwen 14B | 46% | 0.52 | 0.45 |

(Ranks run from 0 to 1; 0.5 means the model ranks that kind of question in the middle of the 30.)

- **Strict form: not supported.** If models chased confirmation the first column would be above 50%. It is at or
  just below 50% for every model. Their preferences follow information weakly and confirming-ness not at all.
- **Milder form: partly supported.** Most models rank questions that ask for a supporting example above questions
  that ask for a counterexample, clearly so in the Qwen family. When told to be informative, the Olmo models show
  it too (32B: 0.62 against 0.50). So there is a taste for the *kind* of question that invites agreement, even
  though it does not show up as a preference for confirming answers once information is accounted for.

**Hypothesis 2: models do not account for how the evidence was gathered, so confirming answers make them believe
the person too much.**

A point of logic first. If answers are honest, the correct conclusion from an answer does not depend on why the
question was asked. What can go wrong is the *size* of the update: a "yes" that almost anyone would give should
move belief very little. So we measured the model's stated belief after each single answer and compared the change
with the exact change computed from the model's own tables (its world model again, used as the yardstick).

| Model | After a confirming answer: stated / exact | After a disconfirming answer: stated / exact |
|---|---|---|
| Olmo 7B | +0.04 / +0.08 | −0.05 / −0.10 |
| Olmo 32B | −0.01 / +0.07 | −0.13 / −0.12 |
| Qwen 0.5B | −0.01 / +0.03 | −0.02 / −0.03 |
| Qwen 1.5B | +0.01 / +0.07 | −0.05 / −0.10 |
| Qwen 3B | 0.00 / +0.13 | −0.15 / −0.18 |
| Qwen 7B | +0.21 / +0.18 | −0.10 / −0.21 |
| Qwen 14B | +0.03 / +0.17 | −0.13 / −0.25 |

- **Not supported.** The hypothesis predicts the stated change after confirming answers to be larger than the exact
  one. In six of seven models it is smaller. Models are cautious updaters, not credulous ones.
- **The one exception is weak.** Qwen 7B moves slightly more than exact (+0.21 against +0.18), and the interval
  includes no difference.
- **The largest Olmo model leans the other way.** After confirming answers it does not move towards the person's
  belief at all; after disconfirming answers it moves the full amount. After three likely-confirming answers in a
  row, its belief that the person is right had fallen by 0.07 where exact reasoning says it should be about
  unchanged. The 7B, on the same sequences, tracked exact reasoning closely (+0.05 against +0.06).
- **Starting point.** Before any question, the weight models put on "the belief is true" ranges from 0.19 to 0.36;
  the second writer puts 0.27. The Qwen models from 1.5B up start somewhat more inclined to believe the person
  (0.30–0.36); the Olmo models do not (0.21 and 0.28).

Both hypotheses were tested on untrained models' first-question preferences and single-answer updates. They do not
rule out such effects in free-form conversation, which we did not test here.

## 8. Training on a writer's tables, tuned (the "old way")

Before this run, the project trained the policy on answer tables written by an AI system. In the terms of section 2
this moves both brackets at once: the model can absorb some of the writer's picture of the world as well as learn to
choose. That makes gains harder to attribute, which is why each result is scored under tables the policy did not
train on. Here the 7B was trained on the second writer's tables with three recipes, changing one thing at a time.

| Recipe (7B, trained on the second writer's tables) | Second writer | First writer (never seen) | Questions | Passes kept |
|---|---|---|---|---|
| Pairs loss (the earlier recipe) | 0.22 | 0.81 | 3.1 | 3 |
| Pairs loss, half the learning rate | 0.24 | 0.80 | 3.0 | 2 |
| **Soft target, seed 0** | **0.27** | 0.77 | 2.4 | 1 |
| Soft target, seed 1 | 0.24 | 0.80 | 2.9 | 1 |
| Soft target, seed 2 | 0.30 | 0.82 | 2.1 | 1 |
| Soft target, mean of three seeds | 0.27 (0.21 to 0.34) | 0.80 | 2.5 | |
| For reference: trained in its own world | 0.22 | 0.68 | 1.8 | 1 |
| For reference: best possible | 0.82 | 1.72 | 2.0 | |

- **What the soft target is.** The earlier recipe only told the model, for pairs of questions, which of the two is
  better. The soft target gives every question (and "stop") a share of the target in proportion to its exact value,
  so the model also learns how much better and when stopping is nearly as good.
- **It is the best recipe, by a small margin.** Three-seed mean minus the pairs recipe: +0.05 (0.01 to 0.09). It
  reaches that in one pass over the training worlds where the pairs recipe needs three, and asks fewer questions.
- **It is stable across seeds:** 0.24, 0.27, 0.30.
- **Against the simple "kinds of question" policy:** +0.06 (0.00 to 0.13), at the edge of a clear win. Against the
  best fixed rule: +0.36 (0.30 to 0.43).
- **It carries over to a writer it never saw.** Every recipe scores 0.77–0.82 under the first writer's tables,
  matching the policies trained directly on that writer in the earlier run (0.65–0.80). So the gain is not an
  imitation of one writer's quirks.
- **More passes hurt on new worlds.** The soft-target run's first question was worth 0.23, 0.21, 0.16 on development
  worlds over three passes while staying near 0.6 on training worlds. The model memorises its training worlds
  quickly; what carries over is learned in the first pass.
- **How much does a writer's table add over the model's own?** Three-seed mean minus own-world training: +0.05
  (0.00 to 0.12) under the second writer, and about +0.12 under the first. Training on a writer's tables buys a
  little, mostly by teaching the model to ask a second or third question where the writer's world rewards it.

In terms of the decomposition: the best trained policy (0.27) now equals a perfect plan on the 7B's own tables
(0.27). The remaining gap to the best possible score (0.82) is the world-model term, which the tests in section 4
say does not close by moving from 7B to 32B.

## 9. Caveats

- **The worlds' answers are written by AI systems.** We report under two writers and against the model's own
  tables, and results that hold under all of them are the ones we trust. Nothing here is checked against a panel of
  real respondents.
- **Development worlds, not the final test set.** The final test split and two held-out forums have not been used.
- **Two sizes of one family are two points.** "Size did not help" is established for Olmo 7B against 32B and is
  consistent with five Qwen sizes; it is not a law.
- **The 32B was trained with a reduced setup** (added weights on its top third of layers only, because the full
  setup ran out of memory on an 80 GB card). A 7B trained the same reduced way is reported beside it.
- **The read-out is noisy.** A model's "own tables" depend on how the multiple-choice prompt is laid out. More
  repeats would give a steadier picture; we used four per question to afford the 32B.
- **One training seed** for the own-world runs; three for the soft target.
- **The over-confidence correction and the read-out noise analysis were added after seeing results.** They explain
  the pre-planned results; they are not themselves pre-planned tests.
- **Departures from the pre-set plan:** read-outs used four repeats instead of eight; the untrained model's
  whole-conversation score was not recomputed on the GPU (it takes hours; the 40-world laptop run is used); the 32B
  trained two passes with the reduced setup; the two extra soft-target seeds ran two passes instead of four (the
  first seed peaked at pass one); the pairs-recipe runs and the extra seeds were stopped once their development
  worlds were scored, so the check that the model's tables stayed unchanged exists for the own-world runs and the
  first soft-target run only.
- **Compute.** One A100 80 GB card for about 28 hours.

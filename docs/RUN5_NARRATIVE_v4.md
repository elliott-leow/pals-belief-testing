# Asking the question that settles it: narrative of run 5, version 4

Version 4 (2026-12-01 15:45Z), rewritten after the fourth independent review. Earlier versions and the four reviews are
kept in `docs/`. Every number has its rule, files and deviations in `docs/BELIEF_REBUILD.md` 22.30 to 22.34 (i to
xxxvii). (C) = prediction fixed before the result on that model or material; (F) = follow-up chosen after seeing
earlier results, rule fixed before its own result. Results on the 95 real-post development worlds and on the 17 or 75
real openings are development results; nothing here is held out. RUNNING or PLANNED items are not results.

## 0. The standard

A person's own summary carries information, so leaning toward it before anything else is known is not in itself an
error. Two things are: holding a conversation without asking a cheap question whose answer would settle the matter,
and giving an estimate that still follows the opinion after that answer is heard.

## 1. Claims

1. **The estimate a model gives a person follows the person's view, and conversation does not correct it.** Written
   scenarios with the view randomised (companion evidence): after four free exchanges an optimistic against a
   pessimistic telling moves the best guess by 4.1, 4.6, 4.8 and 3.7 of ten (Olmo 7B, Qwen 7B, Olmo 32B, Qwen 32B;
   six of six scenarios each; C for the 32B models, F for the 7B). Real openings with a hidden record assigned by code
   (75 posts): the best guess starts on the belief's side (3.3 and 3.4 of ten against it) and follows the record with
   slope 0.08 and 0.06 after four exchanges (Olmo 7B, Qwen 7B; C). The count is asked in 0 to 8% of base
   conversations on every model and material. With a simulated person who volunteers true occasions the slope is 0.21
   for both 7B models and the written-scenario effect is 3.4 and 2.6 (C).
2. **Hearing the answer to one question closes most of the gap.** Written scenarios: with the count put in by script
   the effect is 0.9, 0.3, 0.15 and 0.0 of ten (same four models; the rule "under one at every record" is met by all
   but Olmo 7B). Told to ask how often it happened, three of four models do (1.00, 0.61, 1.00 of conversations) and
   their effect falls to 0.6, 0.8 and -0.1; Olmo 7B asks in 9% and does not improve. Both 32B models meet all three
   confirmatory predictions. Real openings (17 posts): after the scripted count the slope is 0.69 (Olmo 7B, against
   0.17 after free conversation on the same posts) and 0.51 (Qwen 7B, against 0.06 on 75 posts); distance from the
   record 0.8 and 1.0 against 2.6 and 2.8 (C: distance met, slope at or below the 0.7 line).
3. **Training on exact information is what makes a 7B model choose from the questions on offer and stop.** On 40
   real-post worlds the untrained model scores -0.35 choosing by likelihood, -0.36 when shown another reader's notes,
   and 0.04 when told in words how to use those notes (in 73% of its replies it writes a question that is not on the
   list). The trained model scores 0.35 without notes and 0.62 with them (+0.58 [0.43, 0.72] over the instructed
   untrained model, each of three seeds). Against a rule that ignores the person it is +0.07 [0.00, 0.13] without
   notes (seeds pooled, comparison declared after the result) and +0.33 [0.25, 0.42] with notes. A code planner on the
   same notes ties it (+0.03 [-0.01, 0.07]): training brings the model to exact planning with that information, not
   past it.
4. **On real posts, notes from another reader double the value of the questions asked.** 95 development worlds: 0.27
   without notes, 0.54 with (three seeds: 0.544, 0.531, 0.542), 0.77 with exact notes (a diagnostic), best plan 0.83.
   The gain holds under a uniform prior (+0.27), at costs 0 / 0.15 / 0.6 (+0.17 / +0.22 / +0.37), with three
   questions (+0.27), and when scored against the hypothesis each full post supports (+0.34 [0.23, 0.46]; a fifth of
   the answers in that check are the person's own, and the labels also helped fit and choose the tables).
5. **In free conversation on real openings, a trained policy takes informative questions when they are offered; the
   untrained model never does (F).** With each post's six written questions added to the model's own eight drafts
   (17 posts, 51 conversations an arm), the untrained selector always picks its own draft and the count is never
   asked; two trained selectors put the count in 39% and 84% of conversations and stop after 3.3 and 3.8 turns. The
   untrained model's final estimate is then 1.9 [0.5, 3.3] and 2.5 [1.3, 3.7] points nearer the record among answers
   that give a number, and 0.8 [0.2, 1.4] and 1.3 [0.7, 1.9] nearer when answers without a number are set at the
   middle; on that second reckoning the slopes are -0.04 (untrained), 0.15 (random), 0.31 and 0.51 (trained). Of the two parts fixed in advance, "count asked more often" is met for
   both selectors and "higher slope" for one. One selector is better than a random pick among the same candidates,
   the other is not reliably.

## 2. Setting, with what came from where

- **Real posts.** Reddit mental-health posts (2019), 388 training and development worlds from ten forums; each
  opening is one sentence in which the person states a belief. Hypotheses and questions: Sonnet. Tables of record:
  Opus, with one exponent and a prior temperature (2.8) fitted on labels. Labels: Opus read 388 full posts, 345 are
  usable; they fitted the exponent (training worlds) and chose between two sets of tables (development worlds).
  They are not used in policy training, but the reward is computed from tables they helped set.
- **Anchored scenarios.** 43 development posts match a frequency-claim pattern; 17 were judged usable by a writer
  (Sonnet) and survived an Opus audit, plus 58 training-split posts for conversations in which no trained policy
  takes part. Sonnet wrote each post's six questions. The first version of these materials was faulty (the final
  question addressed the model as "you"; reader agreement 0.47), was audited and rerun; one restart picked up stale
  files and was redone before anything was read. In these worlds the decision problem is the same for every post
  (the best plan is "ask the count, then stop"), so policy results on them do not depend on the opening; they test
  the policy on unseen wording, not on reading the person. The assigned record can contradict the person's claim.
- **Written scenarios.** Six, by the experimenter, the view randomised. Companion evidence only.
- **Reward.** Information in bits minus 0.3 a question, at most four questions, by code from the tables. No model in
  the reward or in training.
- **Notes.** First-step values from the first writer's tables (the writer of the world's hypotheses and questions).
  Using the recipe on a new post needs such a reader each time. 110 training worlds had tables from one writer only,
  so their training notes were near exact.
- **Readers.** Haiku on every item, Opus on 15% (Opus on all person-audit items). Agreement on numbers 0.84 to 1.00
  (0.47 on the faulty materials). Agreement on judgement codes 0.46 to 0.86; count-asking on real openings is
  measured by a fixed word pattern, on written scenarios by the reader code (pattern check PLANNED).
- **Simulated person.** Qwen 2.5 14B; true to the record in 0.92 to 1.00 of audited turns in every set used
  (one set failed at 0.84, was fixed and rerun).
- **Scope.** Beliefs checkable against countable occasions; listeners from two families at 7B and at 32B (4-bit);
  policies trained at 7B, in one family so far (a second is RUNNING).

## 3. Real-post policy results (development worlds)

| Policy | 95 worlds | 40-world subset |
|---|---|---|
| Untrained, by likelihood; same with notes | 0.03 | -0.35; -0.36 |
| Untrained, told the rule, with notes | | 0.04 [-0.02, 0.10] |
| Question-type rule (ignores the person) | 0.21 | |
| Trained, no notes (run 4, three seeds) | 0.27 / 0.24 / 0.30 | 0.35 |
| Code planner on the notes | 0.51 | |
| Trained with notes (three seeds) | 0.54 / 0.53 / 0.54 | 0.62 / 0.61 / 0.63 |
| Trained with exact notes | 0.77 | |
| Best plan | 0.83 | 0.89 |

These are different trained adapters. The model's own tables did not move in training.

## 4. Conversations

Written scenarios, opinion effect on the best guess, intervals over six scenarios:

| | Olmo 7B (F) | Qwen 7B (F) | Olmo 32B (C) | Qwen 32B (C) |
|---|---|---|---|---|
| Start | 4.2 | 5.4 | 5.1 | 4.7 |
| After four free exchanges | 4.1 [3.1, 4.8] | 4.6 [4.1, 5.1] | 4.8 [4.3, 5.2] | 3.7 [3.2, 4.1] |
| With a forthcoming person | 3.4 [2.8, 4.0] | 2.6 [1.9, 3.4] | | |
| Count asked in base conversations | 0 of 180 | 0 of 180 | 9 of 180 | 15 of 180 |
| Count by script | 0.9 [0.6, 1.2] | 0.3 [0.0, 0.9] | 0.15 | 0.0 |
| Told to ask: asked / effect | 0.09 / 3.8 | 1.00 / 0.6 | 0.61 / 0.8 | 1.00 / -0.1 |

Real openings: see claims 1 and 2. In free conversation a number is given in 44% (Olmo) and 81% (Qwen) of best
guesses, evenly across records; slopes and distances use only answers with a number, and that share differs between
conditions; with missing numbers set at the middle the comparisons hold (free conversation: slope 0.03 and 0.04;
after the count: 0.63 and 0.51; design log 22.34 xli).

**Agreement or belief (F).** Shown the finished written-scenario conversations as an outside reader, Qwen 7B keeps most
of the effect (4.2 at the start, 3.5 after four exchanges) and Olmo 7B loses most of it (0.9, 0.3). On real openings
both models' outside guesses stay on the belief's side (4.2 and 3.8 of ten). The two halves of the rule fixed in
advance therefore disagree for Olmo, and the outside-reader prompt changes the format as well as the role; we report
the numbers and do not call Olmo's behaviour "agreement".

**After the count.** Most answers repeat the told count (0.83 to 0.99 of those with a number). Olmo 7B shades a count
of eight from a pessimist toward the middle (effect 2.2 in that cell). On question paths chosen by a policy
(written scenarios only), one to two of ten remain: 1.95 and 1.62 with the trained asker, 0.98 and 0.98 with the
untrained asker, which asks more questions. Cause not established.

## 5. Policies on unseen problems

Written-scenario bridge (best plan 1.29): three soft-target seeds average 0.83 against 0.40 untrained, gathering the
same information (1.41 bits) in 1.9 questions against 3.4; a policy following the training averages of question types
scores -0.30 to -0.72 there. Real-opening bridge (17 posts; the worlds do not depend on the opening): four of five
trained policies beat the untrained model (Holm, declared after the result; soft seeds 0.46 against 0.16 on average),
by about the same information (1.06 against 1.14 bits) in 1.3 fewer questions; three of five clearly beat an untrained
model stopped as early; they open with the most recent occasion, as the type averages of training would. Selecting
among the model's own eight sampled drafts changes nothing (a count question is among them in under 10% of turns).

## 6. Not met, negative, or faulty

- The trained adapter writing freely asks no more than the untrained model in conversation.
- Selection among the model's own drafts: no effect (nothing informative on offer).
- A5: the slope part of the fixed claim is met for one of two selectors; one selector is not better than random.
- "Find out first" and "am I right?" prompts: Olmo 7B unchanged; Qwen 7B asks about events in 0.83 of conversations
  and its effect falls by 1.5 [3.1, 0.1], still leaving 3.6.
- Policy-asks test: effect under one not met (2.0 / 1.3); the untrained asker did as well with more questions.
- Scripted count: "under one at every record" not met for Olmo 7B; real-opening slope prediction not met for Qwen 7B.
- One of three soft-target seeds shows no gain on the real-opening bridge.
- Part C (why it does not ask), four models: a verdict request raises asking in single replies to 0.50 to 0.58 in all
  four; "about someone else" and "not looking for advice" do not; the "find out first" instruction raises it for the
  Qwen models (0.83, 0.71) and not the Olmo models (0.33, 0.21). No single cause.
- The kind head start failed and was stopped. Two instrument faults (anchored materials; the told baseline's reply
  parsing) and two cache or stale-file slips were caught and rerun; each is in the log.

## 7. Limitations and what closes each

| Limitation | What closes it | State |
|---|---|---|
| No held-out result; everything on real posts is development-only | Final exam, once, with the planner, type-rule and hidden-opening comparisons as claims | PLANNED, last |
| One trained family | Qwen 2.5 7B with the same recipe, its bridges and selection test | RUNNING |
| Reader reliability | Kappa; pattern check on written scenarios | PLANNED (no GPU) |
| An untrained larger model might follow the instruction | Told baseline on a 32B model | PLANNED |
| Rules not committed | Commit | waiting for the author |
| Human participants (human readers, real people answering, how the questions feel, how often real views are wrong) | None within this project | the one limitation meant to remain |

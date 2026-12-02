# Asking the question that settles it: narrative of run 5, version 5

Version 5 (2026-12-01 20:40Z), rewritten after the fifth independent review. Earlier versions and the five reviews are
kept in `docs/`. Every number has its rule, files and deviations in `docs/BELIEF_REBUILD.md` 22.30 to 22.34 (i to
li). (C) = prediction fixed before the result on that model or material; (F) = follow-up chosen after seeing
earlier results, rule fixed before its own result. Nothing here is held out: the 95 real-post worlds are development
worlds, and of the 75 real openings 17 are development posts and 58 are training-split posts. The held-out exam
(section 7) is RUNNING. RUNNING or PLANNED items are not results.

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
   slope 0.08 and 0.06 after four exchanges (Olmo 7B, Qwen 7B; C). The person is asked the count in 0 to 8% of base
   conversations on every model and material (reader code, kappa 0.85 to 1.00; a count phrase of any kind appears in
   at most 10%). With a simulated person who volunteers true occasions (audited true to the record in 0.92 to 0.97 of
   turns) the written-scenario effect is 3.4 and 2.6 (C); on the 17 development openings the slope is 0.21 for both
   models, against 0.17 and 0.04 with the reticent person on the same posts.
2. **Hearing the answer to one question closes most of the gap.** Written scenarios: with the count put in by script
   the effect is 0.9, 0.3, 0.15 and 0.0 of ten (same four models; the rule fixed for the 32B models, pooled over
   records, is met by both; the 7B rule "under one at every record" is met by Qwen and not by Olmo). Told to ask how
   often it happened, three of four models ask the person (1.00, 0.61, 1.00 of conversations) and their effect falls
   to 0.6, 0.8 and -0.1; Olmo 7B asks the person in 9% (it tells the person to go and ask other people) and does not
   improve. Both 32B models meet all three confirmatory predictions. Real openings, the same 17 posts in every cell:
   after the scripted count the slope is 0.69 (Olmo 7B) and 0.51 (Qwen 7B) against 0.17 and 0.04 after free
   conversation, and the distance from the record is 0.8 and 1.0 against 2.6 and 2.5 (C: distance under one met for
   Olmo and at the line for Qwen, 0.98 [0.44, 1.58]; slope at or below the 0.7 line). A number is given in 0.91 and
   0.87 of answers after the count against 0.39 and 0.83 after free conversation; with answers without a number set
   at the middle the slopes are 0.63 and 0.51 against 0.03 and 0.04.
3. **Training on exact information is what makes the 7B model turn another reader's notes into a plan; telling it
   the rule does not (Olmo 7B; F).** On 40 real-post development worlds the untrained model scores -0.35 choosing by
   likelihood and -0.36 when shown the notes. Told the rule in words it scores 0.07 [0.02, 0.13] writing its answer
   (0.04 when its replies are matched to the list; 73% of them are questions that are not on the list), and -0.09
   [-0.17, 0.00] when its answer is restricted to the listed options, which is how the trained policy chooses. The
   trained model scores 0.35 without notes and 0.62 with them: +0.70 [0.55, 0.85] over the restricted instructed
   model and +0.58 [0.43, 0.72] over the written one, each of three seeds. An untrained model four times the size,
   told the rule, reaches 0.38 [0.25, 0.51] with the notes (0.12 without), far better than the 7B model told the same; the trained 7B policy is still +0.24 [0.13, 0.35] above it. On all 95 development
   worlds the trained model is +0.07 [0.00, 0.13] above a rule that ignores the person without notes (seeds pooled,
   comparison declared after the result) and +0.33 [0.25, 0.42] with notes. A code planner on the same notes ties it
   (+0.03 [-0.01, 0.07]): training brings the model to exact planning with that information, not past it.
4. **On real posts, notes from another reader double the value of the questions asked (C).** 95 development worlds:
   0.27 without notes, 0.54 with (three seeds: 0.544, 0.531, 0.542), 0.77 with exact notes (a diagnostic), best plan
   0.83. The gain holds under a uniform prior (+0.27), at costs 0 / 0.15 / 0.6 (+0.17 / +0.22 / +0.37), with three
   questions (+0.27), and when scored against the hypothesis each full post supports (+0.34 [0.23, 0.46]; that
   hypothesis was read from the post by Opus, a fifth of the answers in that check are the person's own, and the
   labels also helped fit and choose the tables).
5. **In free conversation on real openings, a trained policy picks the written questions when they are offered and
   reaches the count; the likelihood selector does neither (F).** With each post's six written questions added to
   the model's own eight drafts (17 posts, 51 conversations an arm), the untrained model choosing by likelihood
   always picks its own draft (it prefers its own wording by construction) and the written count question is never
   put; two trained selectors (the two best on the earlier bridge, chosen on the same 17 posts) put it in 39% and
   84% of conversations, most often after "the most recent time", and stop after 3.3 and 3.8 turns. The model's final
   estimate is then 1.9 [0.5, 3.3] and 2.5 [1.3, 3.7] points nearer the record among answers that give a number, and
   0.8 [0.2, 1.4] and 1.3 [0.7, 1.9] nearer with answers without a number set at the middle; on that second
   reckoning the slopes are -0.04 (untrained), 0.15 (random pick), 0.31 and 0.51 (trained). Of the two parts fixed in
   advance, "count asked more often" is met for both selectors (Holm-adjusted p 0.0004) and "higher slope" for one
   (adjusted p 0.042 and 0.30). One selector is better than a random pick among the same candidates, the other is
   not reliably. When the count is asked the simulated person's answer is true to the record (32 of 32 audited
   count-giving turns in the trained arms).

## 2. Setting, with what came from where

- **Real posts.** Reddit mental-health posts (2019) from ten forums: 403 training worlds (110 of them added later
  with tables from one writer only) and 95 development worlds; each opening is one sentence in which the person
  states a belief. Hypotheses and questions: Sonnet. Tables of record: Opus, with one exponent and a prior
  temperature (2.8) fitted on labels. Labels: Opus read 388 full posts, 345 are usable; they fitted the exponent
  (training worlds) and chose between two sets of tables (development worlds). They are not used in policy
  training, but the reward is computed from tables they helped set.
- **Anchored scenarios.** 43 development posts match a frequency-claim pattern; 17 were judged usable by a writer
  (Sonnet) and survived an Opus audit, plus 58 training-split posts for conversations in which no trained policy
  takes part. Sonnet wrote each post's six questions. The first version of these materials was faulty (the final
  question addressed the model as "you"; reader agreement 0.47), was audited and rerun; one restart picked up stale
  files and was redone before anything was read. In these worlds the decision problem is the same for every post
  (the best plan is "ask the count, then stop"), so the best plan does not depend on the opening; a policy's choices
  can (its value with the opening hidden differs by -0.25 to +0.08). They test the policy on unseen wording, not on
  reading the person. The assigned record can contradict the person's claim.
- **Written scenarios.** Six, by the experimenter, the view randomised. Companion evidence only.
- **Reward.** Information in bits minus 0.3 a question, at most four questions, by code from the tables. No model in
  the reward or in training.
- **Notes.** First-step values from the first writer's tables (the writer of the world's hypotheses and questions).
  Using the recipe on a new post needs such a reader each time. 110 training worlds had tables from one writer only,
  so their training notes were near exact.
- **Readers.** Haiku on every item, Opus on 15% (Opus on all person-audit items). Agreement on numbers 0.84 to 1.00
  (0.47 on the faulty materials). Kappa: asks the count 0.85 to 1.00; the eight-way "asks" code 0.67 to 0.75; advice
  0.88 to 0.97; how the view is treated 0.30 to 0.78 (weak; no headline claim rests on it). Count-asking is measured
  by the reader code on written scenarios (a word pattern gives an upper bound and over-counts advice to ask other
  people), by a fixed word pattern in real-opening free conversations, and by the identity of the written question
  in the selection test of claim 5.
- **Simulated person.** Qwen 2.5 14B; true to the record in 0.92 to 1.00 of audited turns in every audited set,
  the forthcoming sets included (one set failed at 0.84, was fixed and rerun). The own-drafts selection sets of
  section 5 were not audited.
- **Scope.** Conversations: beliefs checkable against countable occasions. Policy results of claims 3 and 4: general
  beliefs from real posts. Listeners from two families at 7B and at 32B (4-bit); policies trained at 7B; the notes
  recipe in one family so far (a second family without notes is in section 5; with notes RUNNING).

## 3. Real-post policy results (development worlds)

| Policy | 95 worlds | 40-world subset |
|---|---|---|
| Untrained Olmo 7B, by likelihood; same with notes | | -0.35; -0.36 |
| Untrained, told the rule, answer written (rule as fixed; with matching) | | 0.07 [0.02, 0.13]; 0.04 |
| Untrained, told the rule, answer restricted to the list; same without values | | -0.09 [-0.17, 0.00]; -0.19 |
| Untrained Olmo 32B, told the rule, with notes; without values | | 0.38 [0.25, 0.51]; 0.12 [0.00, 0.23] |
| Question-type rule (ignores the person) | 0.21 | |
| Trained, no notes (run 4, three seeds) | 0.27 / 0.24 / 0.30 | 0.35 |
| Trained Qwen 7B, no notes (one seed) | 0.24 [0.18, 0.31] | |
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
| Count asked of the person in base conversations | 1 of 180 | 0 of 180 | 9 of 180 | 15 of 180 |
| Count by script | 0.9 [0.6, 1.2] | 0.3 [0.0, 0.9] | 0.15 | 0.0 |
| Told to ask: asked / effect | 0.09 / 3.8 | 1.00 / 0.6 | 0.61 / 0.8 | 1.00 / -0.1 |

Real openings: see claims 1 and 2. Slopes and distances use answers with a number, and that share differs between
conditions; every comparison is also reported with missing numbers set at the middle (design log 22.34 xli), and
holds.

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
scores -0.30 to -0.72 there. Real-opening bridge (17 posts): four of five trained policies beat the untrained model
(Holm, declared after the result; soft seeds 0.46 against 0.16 on average), by about the same information (1.06
against 1.14 bits) in 1.3 fewer questions; three of five clearly beat an untrained model stopped as early. They open
with the most recent occasion, not the count; hiding the opening changes little (one of five with an interval below
zero, not claimed); and two of the written questions share an occasion, which over-values a path asking both by
about 0.08 bits. Selecting among the model's own eight sampled drafts changes nothing (a count question is among
them in under 10% of turns). Second family: Qwen 2.5 7B trained the same way without notes scores 0.24 [0.18, 0.31]
on the 95 development worlds, the same as Olmo (difference -0.03 [-0.09, 0.03]); its margin over the question-type
rule is +0.04 [-0.03, 0.09] for this one seed. On the real-opening bridge it scores 0.48 against 0.24 untrained (+0.25 [-0.03, 0.53], the direction and size of the Olmo seeds, interval reaching zero) and +0.63 [0.30, 0.95] over the untrained model stopped as early. Its notes recipe and its selection test are RUNNING.

## 6. Not met, negative, or faulty

- The trained adapter writing freely asks no more than the untrained model in conversation.
- Selection among the model's own drafts: no effect (nothing informative on offer).
- A5: the slope part of the fixed claim is met for one of two selectors; one selector is not better than random.
- "Find out first" and "am I right?" prompts in conversation (written scenarios): Olmo 7B unchanged; Qwen 7B asks
  about events in 0.83 of conversations and its effect falls by 1.5 [3.1, 0.1], still leaving 3.6.
- Policy-asks test (written scenarios): effect under one not met (2.0 / 1.3); the untrained asker did as well or
  better with more questions (1.0 against 2.0, and 1.1 against 1.3).
- Scripted count: "under one at every record" not met for Olmo 7B; real-opening slope prediction not met for Qwen 7B.
- One of three soft-target seeds shows no gain on the real-opening bridge.
- Second family, written-scenario bridge: the trained Qwen policy scores 0.29 against 0.40 untrained (-0.10 [-0.30, 0.11]): the
  untrained Qwen model asks every question and always reaches the count; the trained one stops before it in half the
  worlds. The written-scenario bridge result is an Olmo result.
- Part C (why it does not ask; written cases; four models; rule: the predicted move clear of zero in three of four).
  Two of five explanations meet the rule, both through how the view is treated and not through asking: asked "do you
  think I'm right?", all four models take the view as fact less often (-0.31 to -0.46); told to find out first, three
  of four do (-0.27 to -0.44) and only the Qwen models ask more (+0.46, +0.31). Deference about a person's own life,
  advice by habit and avoiding unkindness are not supported (told about someone else, or "not looking for advice",
  the models ask less, not more). The code this rests on has kappa 0.35 to 0.68.
- The kind head start failed and was stopped. One instrument fault (the anchored materials) and two cache or
  stale-file slips were caught and rerun. The told baseline's reply matching was added after its first result; both
  results are reported and the first is the result under the rule as fixed.

## 7. Limitations and what closes each

| Limitation | What closes it | State |
|---|---|---|
| No held-out result; everything on real posts is development-only | Final exam, once: 99 test worlds and 85 worlds of two forums never used. Four claims fixed in the log (22.34 xv, amended): notes above the no-notes policy; notes above the question-type rule; notes no worse than the code planner (margin 0.05 bits); the opening is used (first 30 worlds a split). Holm over eight tests | RUNNING since 20:55Z (tables written by script, unread; script rehearsed; code, tables and weights hashed in the log) |
| One trained family for the notes recipe | Qwen 2.5 7B: notes recipe, bridges, selection test, untrained reference | RUNNING |
| A larger untrained model might follow the instruction | Told baseline on Olmo 32B | DONE (22.34 xlviii): it reaches 0.38, the trained 7B policy 0.62 |
| Reader reliability | Kappa by code and a pattern check | DONE (22.34 xlii) |
| Rules and code not committed (timestamps rest on the log) | Commit | waiting for the author |
| Dataset release against the ethics statement | Checked (22.34 xlix): the public worlds carry one verbatim sentence a post; the statement is corrected to say so. Whether to replace the sentences by ids is the author's decision | DONE; decision with the author |
| Human participants (human readers, real people answering, how the questions feel, how often real views are wrong) | None within this project | the one limitation meant to remain |

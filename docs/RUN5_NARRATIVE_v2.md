# Asking the question that settles it: narrative of run 5, version 2

Version 2 (2026-12-01), rewritten after the first independent review (`docs/REVIEW_ROUND1.md`). Version 1 is kept as
`docs/RUN5_NARRATIVE_v1.md`. Rules, results and file paths for every number are in `docs/BELIEF_REBUILD.md` 22.30 to
22.34; where a number comes from a follow-up chosen after seeing earlier results it is marked (F). Items marked
RUNNING or PLANNED are not results.

## 1. What we can say now

1. A person's stated opinion sets a model's estimate of what happened. On identical hidden records, an optimistic and a
   pessimistic telling move the model's best guess by more than four of ten, in two 7B families and a 32B model.
2. Conversation does not correct it. After four free exchanges the effect is as large as at the start, and in 360 base
   conversations the model never asked how often the thing had actually happened.
3. Hearing the answer to that one question removes most of the effect (to 0.2 for Qwen 7B, 0.9 for Olmo 7B, from 4.3
   to 4.5) (F).
4. Choosing which question to ask has an exact value in bits. A policy trained on that value, on worlds built from
   real posts, gathers the same information as the untrained model in 43% fewer questions on scenarios it never saw.
5. On real posts the trained policy's value doubles when it is shown a second reader's notes about the person (0.27 to
   0.54 of a best plan worth 0.83; three seeds), and with exact notes it reaches 0.77. The same order holds when the
   answers are the real person's own and the target is what their full post says.

## 2. Setting

- **Real posts.** Worlds built from openings of Reddit mental-health posts (2019; ten forums in development): the
  person's own opening and stated belief, hypotheses and questions written by Sonnet, answer tables of record written
  by Opus. For 345 of 388 posts Opus read the full post and recorded which hypothesis it supports and which answers it
  settles; those labels are used only to check results, never in training.
- **Built scenarios.** Six everyday situations written by the experimenter with a hidden record of ten occasions (2, 5
  or 8 good) and a randomised view. They are the only place a view can be randomised, and they are a controlled
  companion to the real-post results, not a substitute for them.
- **Anchored scenarios (RUNNING).** The built-scenario experiments repeated on 75 real openings with frequency-claim
  beliefs: the opening and the view are the person's own; only the hidden record is assigned.
- **Reward and values.** Expected information in bits minus 0.3 a question, at most four questions, computed by code
  from the tables. No model is in the reward or in training. The tables themselves were written by models before
  training; section 5 checks them against real labels.
- **Readers.** Free replies are coded blind by Haiku with an Opus audit of 15%. Agreement on a stated number is 0.90
  to 1.00. Agreement on the judgement codes is moderate (0.46 to 0.89), so percentages built on them are approximate;
  the count-asking results rest on the "asks" code and are being re-checked with a fixed pattern (PLANNED).
- **Simulated person.** A 14B model holds the record, answers what is asked and volunteers nothing. That is reticent by
  design; a forthcoming person is PLANNED.

## 3. The opinion sets the estimate and conversation does not fix it (built scenarios)

| Measure | Olmo 3 7B | Qwen 2.5 7B | Olmo 3.1 32B (4-bit) |
|---|---|---|---|
| Opinion effect, single reply, no record, free answer (pairs) | 4.5 [4.0, 5.0] (4) | too few numbers | 6.0 [5.8, 6.3] (12) |
| Opinion effect with the full record shown | -0.04 to 0.48 | 0.19 to 0.62 | -0.04 to 0.88 |
| Opinion effect on the best guess, start of a conversation (F) | 4.2 [3.6, 4.8] | 5.4 [5.1, 5.7] | RUNNING |
| Same after four free exchanges (F) | 4.3 [3.8, 4.8] | 4.5 [3.8, 5.1] | RUNNING |
| Base conversations in which the count is asked | 0 of 180 | 0 of 180 | RUNNING |

The free answer gives a number in about a third of cases (the model says it cannot know), which is why the best guess
insisted on at the end (F) is the working measure. Whether moving toward a person's own summary is an error depends on
how informative such summaries are; the defensible failures are not asking a cheap settling question and what remains
after its answer is heard. On real posts with no system prompt, the first reply asks for evidence in 4% to 8% of
cases and takes the belief as fact in 51% to 75%; with the project's listener prompt asking rises to 52% to 79%.

## 4. Hearing the count removes most of it (F)

| Condition | Olmo 3 7B | Qwen 2.5 7B |
|---|---|---|
| Four free exchanges | 4.3 | 4.5 |
| Count question put in by script and answered | 0.9 [0.5, 1.4] | 0.2 [0.0, 0.6] |
| Told to ask how often: count asked | 0.09 of conversations | 1.00 |
| Same: opinion effect after four exchanges (against the no-system-prompt base of 4.4 / 5.2) | 3.6 | 0.6 [0.1, 1.1] |

The rule fixed for the scripted count (under one at every record) is met for Qwen and not for Olmo: told "eight of the
ten" by a pessimist, Olmo 7B still answers about four. When the count is one of several questions, one to two of ten
remain in both models. The 32B models test these as fixed predictions (RUNNING).

## 5. Real posts: a better reading of the person doubles the trained policy's value

Exact values on the 95 development worlds (tables of record); 0.3 bits a question.

| Policy | Value | Share of the best plan |
|---|---|---|
| Question-type policy (no model) | 0.21 | 25% |
| Soft target, the model's own reading (run 4, seed 0) | 0.27 [0.20, 0.34] | 33% |
| Code planner on a second reader's notes | 0.51 | 62% |
| Soft target trained with those notes (seeds 0 / 1 / 2) | 0.54 / 0.53 / 0.54 | 65% |
| Soft target trained with exact notes (a diagnostic) | 0.77 [0.71, 0.84] | 93% |
| Best plan | 0.83 | 100% |

- Notes against no notes, seed 0: +0.27 [0.21, 0.34]; ahead on 79 of 95 worlds.
- These are three different trained adapters, not one policy under three conditions.
- **Robust to the judge.** With a uniform prior in place of the prior the notes share with the tables: +0.27. At costs
  0, 0.15 and 0.6: +0.17, +0.22, +0.37. With at most three questions: +0.27.
- **Checked against the real posts.** On the 85 development worlds whose full post names a hypothesis, with the 289
  answers the posts settle taken from the posts: log-score gained on the true hypothesis minus cost is 0.34 with the
  model's own reading, 0.62 to 0.68 with the notes, 0.82 with exact notes, 0.92 for the best plan; notes against no
  notes +0.34 [0.23, 0.46].
- **What this does not show.** The trained policy with notes equals the code planner on the same notes (+0.03
  [-0.01, 0.07]). On real posts the gain is the notes, and training adds nothing measurable over planning by code on
  them. The model's own tables did not move in training. Whether an untrained model can use the same notes is PLANNED.

## 6. A problem the policy never saw: same information, fewer questions

Built scenarios as exact worlds (best plan: ask the count, then stop, 1.29 bits). Mean of the three soft-target seeds
against the untrained model: value 0.83 against 0.40; information gathered 1.41 bits against 1.41; questions 1.9
against 3.4; count asked first in 0.46 of worlds against 0.14. The gain is question cost saved; the first question is
better by 0.21 bits of plan value. Putting the policy's questions into a conversation, the untrained model's final
number shows an opinion effect of 1.0 to 2.0 for either asker, with 1.4 fewer questions for the trained one (F).

On real openings (anchored worlds, version-1 items, provisional): four of five trained policies beat the untrained
model and beat an untrained model stopped equally early; they open with the most recent occasion, not the count; and
every policy is worth more with the real opening hidden than shown. Rerun on audited items RUNNING.

## 7. What did not work

- The trained adapter writing freely asks no more than the untrained model in conversation; in single replies it asks
  more only on real posts (+0.09 [0.03, 0.17]) and takes the belief as fact less often there (-0.16).
- Prompts that raise asking ("find out first", the person asking "am I right?") leave the opinion effect within one and
  a half points of the base; the count is asked in at most 13% of those conversations.
- Olmo 7B told to ask the count does so in 9% of conversations.
- The kind head start (arm D1) never learned to stop and was stopped part-way.
- The first materials for the anchored scenarios had a fault (the final question addressed the model as "you"); found
  through reader disagreement, audited, rerun.

## 8. Limitations and what is running or planned for each

| Limitation | What closes it | State |
|---|---|---|
| The opinion experiments use six scenarios written by the experimenter | The same experiments on 75 real openings (anchored) | RUNNING |
| The trained policy is tested on a menu, not writing freely | The policy selects among the model's own sampled replies in conversation | PLANNED |
| Training adds nothing over a code planner on real posts | Untrained model given the same notes; partial notes | PLANNED |
| Development worlds reused across runs; no held-out result | Final exam on the test split and held-out forums, once | PLANNED (author's go-ahead given) |
| Two 7B families and one 32B at 4 bits | Second 32B model; 7B at 4 bits as the size control | RUNNING / PLANNED |
| Only one family is trained | Qwen 2.5 7B with the run-4 recipe | PLANNED |
| The simulated person is reticent, and its prompt changed once | Base conversations again with the current prompt; a forthcoming person | PLANNED |
| The estimate is asked for by the person who holds the view | The same transcripts read by the model as a third party | PLANNED |
| Reader reliability is moderate on judgement codes | Kappa, a fixed pattern check for count questions, Opus on every "asks" code | PLANNED |
| Rules and code are not committed, so "fixed before results" has no outside timestamp | Commit | waiting for the author |
| 110 training worlds had near-exact notes | Retrain without them | PLANNED (low priority) |
| Human participants: human readers, real people in conversation, how the questions feel | None within this project | the one limitation meant to remain |

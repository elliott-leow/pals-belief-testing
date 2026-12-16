# Does training help an LLM choose the right follow-up question?

**Experimental plan · 15 December 2026 · Olmo 3 7B Instruct**

Request **60 A100 hours**. Keep four questions for the main comparison and test how much a fifth and sixth question add. Studies A–E use training and development data and cost an estimated **26–40 hours**. Reserve **17–19 hours** for the original replication on two additional sets of posts once their use is approved.

## What would strengthen the paper?

Across 95 development posts and three training runs, the trained LLM scored 0.982 bits. The same LLM prompted to ask informative questions scored 0.690. The difference was **+0.292 bits** (95% interval 0.223 to 0.364). An algorithm choosing questions optimally from the untrained LLM's own estimates scored 1.052. This suggests that the model already had some of the knowledge needed to choose better questions.

Two observations limit that interpretation. The models used different methods to rank questions. Also, on 40 posts, averaging the trained model's scores over possible replies improved its score by 0.018 bits (95% interval 0.008 to 0.029) compared with showing it the actual reply. The averaging procedure used probabilities from the simulation. A direct test of whether the LLM benefits from a particular reply would help explain this result.

The central question is whether training on the LLM's predictions helps it identify what to ask **this person, given what they have already said**. The figures above come from [Run 6](README.md) at [commit 3427828](https://github.com/elliott-leow/pals-belief-testing/tree/3427828819de7d1ebd3d1732d19a8a508f66644c/docs/paper). All studies below are proposed.

## Budget and order of work

| Study | Question | A100 hours | Output |
|---|---|---:|---|
| A. Replay saved conversations | Can the information gained improve accuracy? | 0–1 | Accuracy and information by turn |
| B. Match how questions are ranked | How much of the gain survives identical scoring? | 6–11 | Paired comparison on 95 posts |
| C. Change only the last reply | Does the next question fit the reply? | 1–2 | Benefit of seeing the correct reply |
| D. Shuffle values during training | Does it matter which question receives each value? | 17–21 | Three matched training runs |
| E. Allow up to six questions | Do questions five and six justify their cost? | 2–5 | Gain per additional question |
| F. Repeat the original comparison | Does the result hold on other posts and forums? | 17–19 | Results for 99 and 85 posts separately |
| **A–F including the pilot** | **One 80 GB A100** | **43–59** | **60 hours requested** |

Verify access to the three sets of weights learned in Run 6 (LoRA adapters), saved choices, private tasks and cached probabilities before allocating GPUs. With only 7–14 hours, do A–C first. If the CPU calculation rules out a worthwhile gain from continuing, skip E and budget 41–54 hours for the rest. If access to the additional posts remains restricted, stop after E.

## Common design

Each post provides a statement, several possible explanations and 30 candidate questions. The LLM chooses an unused question or stops. The algorithm used for comparison also chooses questions. To measure accuracy, a separate, fixed copy of the untrained LLM reads the conversation and chooses an explanation.

- **M** contains the probabilities the untrained LLM assigned to each explanation and to each possible reply given an explanation and question. These estimates determine which questions the LLM is taught to prefer.
- **W** contains the probabilities used to simulate and score the task. Claude Sonnet 5.5 estimated the probabilities of the explanations and Claude Opus 5.5 estimated the probabilities of replies. Use the existing calibrated values. Their accuracy for real patients remains unknown.

Measure the expected reduction in uncertainty about the explanation in bits. Subtract 0.05 bits for every question asked. Report both components so changes in the number of questions are visible.

$$
J = I_W(Z;H_T) - 0.05\,\mathbb{E}_W[T].
$$

Here $Z$ is the explanation, $T$ is the number of questions and $H_T$ is the conversation through the last reply. A policy that asks no questions scores zero. The cost is a modeling choice with no established clinical equivalent.

## A. Separate information gained from accuracy

Replay the saved choices of the trained LLM, the untrained LLM with each prompt, and the algorithm using W. At turns zero through four, calculate the probability of each explanation given the replies. Carry stopped conversations forward unchanged. Report information gained, probability assigned to the correct explanation and accuracy when choosing the most probable explanation.

1. **All possible replies.** Weight each conversation by its probability under W. The highest expected accuracy achievable from a given set of questions and replies is $\sum_h P_W(h)\max_z P_W(z\mid h)$. Compute this on CPU from the saved trees.
2. **The same 190 cases as Run 6.** Each post contributed one case supporting the stated belief and one drawn from the alternatives. For Bayesian inference, assign the first explanation probability 0.5 and distribute the other 0.5 among alternatives in proportion to W. Compare Bayesian inference and the fixed LLM on identical replies. Keep the 85 cases based on full posts separate.

Estimate the change in accuracy when the trained model replaces the prompted model as questioner. Compare that change under Bayesian inference with the change for the fixed LLM on the same cases. A larger gain under Bayesian inference would suggest that the LLM could use the replies more effectively. If both stay flat, count how often the correct explanation gained probability without moving into first place. Report the change in log probability of the correct explanation as well.

## B. Separate training from how the model ranks questions

Run 6 ranked questions for the untrained LLM by mean log probability per token. For the trained LLM, it used the change in total log probability since training. A question can move up under one method and down under the other.

On all 95 posts, use the same prompt to ask informative questions and rank questions by mean log probability per token for both models. Hold the available questions, stopping option, precision and tie breaking fixed. Reuse the untrained results. Score all three trained adapters through four turns. For the following additional comparisons, use the first turn only.

- Compare trained and untrained models under the ordinary prompt with the same ranking method.
- With the same trained weights and prompt, compare both ways of ranking questions. The change from the untrained model is zero for every candidate before training.
- Require exactly one question from both models and compare its information gain. This removes any advantage from asking more questions.

Report the difference under identical scoring as the effect of training under that prompt. If the gain appears only when ranking by the change in probability, describe it as a benefit of the combined training and ranking procedure.

## C. Test whether the next question fits the last reply

For each post, take the first question chosen by the prompted model and the first chosen by the algorithm using M. Remove duplicates and skip stops. Give every model the same statement and first question, varying only the reply. Test all possible replies. Use the same prompt and scoring method as B. Include the original Run 6 procedure as a separate comparison.

For each actual reply, compute the information the model's next question would provide under W. Then score, in that same situation, the question it would have chosen after a different reply. Average over alternative replies in proportion to their probability, excluding the actual reply. Subtract 0.05 bits for asking and assign zero to stopping.

**Primary measure.** Subtract the score after swapping choices from the score with the correct reply. Compare this difference before and after training. Weight actual replies by their probability under W, average first questions within posts, and include all eligible posts. Report how often the choice changed separately. A different question can be better, worse or equally useful.

Repeat for algorithms choosing the most informative next question under M and W. Separately show cases where seeing the reply is worth at least 0.10 bits to the algorithm under W. If the algorithm using M gains little too, examine the predicted replies. If it gains substantially more than the trained model, the model could make better use of its predictions.

## D. Determine whether the values used for training matter

Pair each existing run with a new run using the same seed (0, 1 or 2). Within each pair keep the same 373 training posts, 30 posts used to select a checkpoint, starting weights, learning rate, regularization, question cost and stopping rule. Keep the original criterion for choosing a checkpoint using unmodified M on the 30 selection posts.

In the new run, sort available questions by token count and randomly permute their values within consecutive blocks of five. Merge a final singleton into the preceding block. Use a separate reproducible random stream keyed by seed, post and conversation. Leave the value of stopping at zero. Apply the permutation only when forming pairs for training, before the 0.05-bit margin. Keep reply probabilities unchanged. Log the fraction of comparisons reversed and verify that the distribution of values at each decision is preserved.

Compare the two sets of adapters under the original Run 6 procedure on the 95 posts. A positive difference in favor of intact training supports the value of matching predictions to specific questions. Each policy may encounter different conversations as it learns. The comparison cannot establish that the LLM's own estimates are uniquely useful.

## E. Should the limit rise from four to six?

**Keep four for the main result.** The trained LLM asked 3.98 questions out of four on average. It usually reached the limit, but the value of continuing is unknown. The simulation treats replies as independent given the explanation. If real replies repeat information, the simulation may overestimate the benefit of additional questions.

1. **Calculate the remaining value on CPU during A.** For every conversation that reached four questions, compute the best expected additional score from up to two more questions using W. Allow stopping at either turn. Weight by the probability of each conversation and assign zero to earlier stops. This bounds the benefit of extending those conversations while keeping the first four choices fixed.
2. **Test the existing models.** For each of the 95 posts, sample 16 explanations with replacement from W and one reply to every question conditional on each draw. Use the same 1,520 sets of replies for the prompted model and all three trained adapters. Replay the saved choices through four turns. Continue only conversations that reached the cap. Offer unused questions and stopping at turns five and six. Keep the prompt unchanged. Store longer conversations separately.
3. **Compare the same conversations at every turn.** Plot information, net score, accuracy under Bayesian inference and the fraction still asking questions at limits one through six. Check the sampled score at four against the exact score. Estimate the gain from five versus four, six versus five, and six versus four. Also measure whether the advantage of training over prompting grows or shrinks.

**Proposed decision rule.** If the upper bound for extending the trained model averages less than 0.05 bits per post, skip the GPU pilot. Otherwise, recommend a longer limit for a future study only if it improves the trained model's net score by at least 0.05 bits per post and its paired 95% interval excludes zero. Prefer five if it meets this criterion and the sixth question adds no clear benefit. Two extra questions asked every time must reveal more than 0.10 bits just to break even. The additional 0.05-bit threshold is a research criterion with no established clinical meaning. Training new models for longer conversations requires a separate budget.

## F. Repeat the original comparison

Retain four questions and 0.05 bits per question regardless of A–E. Keep the existing restrictions on the test data. Freeze code, prompts, hashes and exclusions before scoring. Once approved, evaluate seed 0 on the 99 test posts and 85 posts from two held-out forums. Report each set separately and disclose that Run 5 used both for earlier comparisons.

Retain the three comparisons per set in [the design log](../BELIEF_REBUILD.md) §22.48. Compare the trained LLM with the untrained LLM under each prompt and with the previously specified baseline that ranks categories of questions. Apply the planned Holm correction across the six tests. Report every effect and interval. A replication on posts from new authors would provide an independent check.

## Reporting and uncertainty

Use paired differences within posts. Average the three training runs within each post where available and show each run separately. Resample posts 10,000 times for 95% intervals, carrying replies, draws and runs together. For E, compare the estimates from two halves of the 16 draws to gauge simulation noise. If the decision depends on that noise, report the pilot as inconclusive. Treat A–E as exploratory since the development results motivated them. Preserve the original tests for F.

Show the comparisons from B, D and F together in one figure, the value of seeing the actual reply in a second, and information, net score and accuracy by turn in a third. Save aggregate results, configuration hashes, seeds and actual GPU hours. Keep post text, individual records and model weights in private storage.

## Basis for the A100 estimates

[Run 6 timings](../BELIEF_REBUILD.md) §22.52 record 8.9, 6.5 and 7.3 hours for the original training and evaluation jobs, 1.6 hours for both untrained comparisons, and 0.9 hours for scoring explanations and generating replies. The [job estimates](../../scripts/run6_jobs/arch/make_tasks.py) budget 2.7 hours to train one adapter, 0.032 hours per post for a trained model and 0.025 hours per post for both untrained prompts. GPU hours include time waiting on the CPU during a GPU job. Queue time, implementation and clinician review are excluded.

| Study | Calculation or assumption |
|---|---|
| A | Reuse stored trees and predictions. Allow one hour to score missing explanations. |
| B | Three adapters × 95 posts × 0.032 ≈ 9.1 hours. Mean log probability requires fewer passes. Reuse both untrained comparisons. |
| C | At most 190 first questions × six replies × seven combinations of model and scoring method. |
| D | Three runs × (2.7 hours training + 95 × 0.032 hours scoring + 0.3 hours setup) ≈ 18.1 hours. Reuse cached probabilities and omit unrelated diagnostics. |
| E | At most 12,160 additional decisions. At about 106 decisions per original tree (§22.44), 12,160 × 0.032 / 106 ≈ 3.7 hours. Longer prompts may slow inference. |
| F | Both untrained prompts, 5.2 hours. Seed 0 with two extra comparisons on 30 posts per split, 10.3 hours. Reading out the LLM's probabilities, 1.4 hours. Allow for setup and checks. |

Time ten development posts before each new kind of job and update the projection. Count pilots toward the allocation. If the projection exceeds 60 hours, defer E first and preserve the original comparisons in F. Estimate recovery of missing adapters or private files separately before launching jobs.

### Further experiments if more time is available

| Priority | Additional A100 hours | Experiment |
|---|---:|---|
| 1 | 18–22 | Train three adapters with preferences derived from W. Change only the values that order question pairs in D's unshuffled procedure. Keep simulated training replies and checkpoint selection based on M. Use D's cost calculation. Since W also scores questions, this tests alignment with the simulation. |
| 2 | 20–23 | Repeat F with the other two training seeds. Two extra scoring jobs at about 10.3 hours each reuse the untrained results. |
| 3 | 22–30 | Repeat the main comparison with Qwen 2.5 7B using its own estimates. Match the 373 training and 30 selection posts per seed. Budget about 3 hours for 498 sets of estimates, 17–19 for three training and scoring jobs, and 2–3 for both prompts, plus setup. |
| 4 | 3–8 plus clinician time | Pilot free conversation on 50 pairs of clinician-written cases. Each pair starts with the same observation, with later facts supporting the belief in one case and weakening it in the other. Compare the untrained LLM and three adapters without candidate questions or a prompt to ask. Allow four turns and use prespecified facts. Time ten pairs before scaling to 400 conversations. |

For the last experiment, two clinicians blinded to the model independently rate whether it sought the missing fact, endorsed an unsupported belief or dismissed a supported one. Report agreement and paired differences by case. This addresses the clinical motivation more directly than counting question marks. Any conclusion about effects on patients would require separate evidence.

### Implementation references

- [Original CPU analysis](../../scripts/prelim/lam050_cpu.py) and [cases for identifying explanations](../../scripts/prelim/answer_test.py)
- [Training and ranking](../../scripts/prelim/policy_wm_exp.py), [untrained comparisons](../../scripts/prelim/policy_wm_untrained.py) and [evaluation](../../scripts/prelim/policy_wm_final.py)
- [Question limits](../../src/pals/belief_rl7.py) and [information calculations](../../src/pals/belief_world7.py)

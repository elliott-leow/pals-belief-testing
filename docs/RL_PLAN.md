# RL plan: training a model to ask for information (v7; replaces the reward in REWARD_PLAN.md)

**Superseded (2026-11-03) by docs/BELIEF_RL_PLAN.md. Kept as the record of the Reddit-community design.**

**Superseded in part (2026-11-02): the author withdrew sentence quoting. The LLM now fills a closed form (docs/QUOTE_MODEL_TEST.md), so Step 2, the evaluator and the reward's evidence term below are out of date. This plan will be rewritten after the author decides the open items there.**

**Status: not ready for RL on OLMo. RL starts only if Step 4's gates pass; if any fails, stop.**

Order of work, none of it started:
1. Quote 3,000 posts offline, fit the evaluator, run the gates that do not need OLMo. About 3.7M input and 0.8M output tokens, scaled from the pilot's call size.
2. Train the question-free DPO stage, `models/merged/dpo_noq`, which does not exist yet: 12-16 A100 hours in the one-page plan.
3. Run the Room gate on it.
4. Write the new trainer path (enumerated policy, lookup reward), which `src/pals/grpo.py` does not have, and run the mixed-reward preflight (Step 5).
5. Stage A.

**Main research question: once a model has been trained on information, do the hypotheses (PALS H1-H4) still hold?** Step 6 answers it. Belief-testing training is later work, and it is acceptable for the PALS claim to fail on belief testing.

Built around the author's research notes (30 Oct 2026), relaxed as little as possible. Binding rules: RL on information; the reward is information, or a strict monotone function from which information can be computed; no LLM, judge or parser during training; LLMs allowed in preprocessing; real, ecologically valid data, which may be modified; no IRB, no new collection. The author has confirmed two exceptions or choices: the verifiers under "Prompts" in Step 5, and the reward's form under "Form" in the declared departures.

## The reward
For a question q from the set the policy may emit:

r(q, D) = s x ( I_hat( Y ; A(q) | D ) - c )

I_hat(q, D) = sum over y of P(y|D) x mean over other authors t in community y of [ log post_t(y) - log P(y|D) ]

post_t(y') is proportional to P(y'|D) x exp(E_t(y'|q)), where E_t is the evidence in author t's answer to q (Step 3), which depends on the answer alone. If t has no answer, E is 0 and t adds 0. This estimates the notes' CEIG(q;D), in nats, for this person's message: P(y|D) is the notes' b(y|D), and other authors' answers stand in for the answer channel.

- Information from the reward: I_hat = r/s + c, exactly. s is one fixed constant, set before RL so the within-group reward spread at the start is about 0.5, matching the verifiable rewards. c is one fixed constant per ask, 0 unless asking is compared with not asking, which pays 0.
- What I_hat is: an estimate of information that depends on the evaluator. The inner term is a variational lower bound (Barber-Agakov): post_t is a proper distribution, and P(y|D) is both sampling weight and denominator, so its expectation over new authors cannot exceed I(Y;A|D) under the model's joint P(y|D) x P(a|y,q).
- What it is not: a bound on the world's information, or a measure whose order always matches the truth. The joint assumes that an answer tells nothing about the opening given the community, which is false for one person's own post. In the pilot it over-predicts (predicted 0.221, measured 0.135 for chosen questions). On the top two questions, giving people other same-community authors' answers nearly recovers the prediction: swapped minus own answers +0.059 [+0.024, +0.094], I_hat minus swapped +0.011 [-0.003, +0.025]. Also, 10% of rows and 6% of questions are negative, though true information cannot be; the per-question Spearman with measured gain is +0.93, but the top two questions reverse (predicted 0.213 and 0.204, measured 0.121 and 0.155).
- A person's own Y and own answers are never in their own reward. Their Y is read only for the outcome and gates, and when they serve as t for other people. There is no own-label leak to memorise.
- On information prompts, every value is computed before RL and stored as a table of (person, question). The reward is a lookup, so nothing reads, judges or parses the model's output. The action is known from the token path.
- Adoption rule, fixed before the full table (Step 4). If this reward fails it, RL uses the fallback, r(q) = s x (mean over other training authors of log P(Y|D,a) - log P(Y|D) - c), which ignores D. The fallback's I_hat has the form of the notes' Section 22.2 estimator. It is not a bound, and the prior term in the notes' identity applies to it. **On the pilot this reward fails the rule, and the fallback is the expected outcome.**

Declared departures from the notes:
- Fallback: if used, the notes' message-level CEIG(q;D) is not rewarded. RL is then a choice among fixed questions whose optimum is one constant sentence.
- Channel: other authors' answers are pooled by community, so P(a|y,D,q) is taken as P(a|y,q). The generative channel is not fitted.
- Posterior: the notes fit an independent f1(y|D,q,a). Here the posterior is the prior times answer-only evidence, so that reward and outcome share one posterior and the bound holds.
- Randomisation is replaced by crossing (Step 2). No randomised human answers exist or can be collected.
- The lower estimate is the bound above, with no extra uncertainty penalty, variable burden term or support penalty in r: each would break the invertible link, and the author's newest rule takes priority. The closed action set does the support job, and Step 4's gates do the rest of the conservatism job.
- Fresh human audit is replaced by real replies on ESConv and offline-quoted answers on held-out authors.
- Form: the notes' CEIG_hat is the posterior-KL form, and this plan uses its log-score bound instead. The author reconfirmed this after seeing the corrected figures below. With this evaluator, as a message-dependent reward, neither form passes adoption: KL passes Not worse and Stable, fails Collapse cost and Content, and narrowly fails Calibration (Spearman +0.79); log-score fails all five. KL does better on choice: minus fixed -0.006 [-0.045, +0.029] against -0.021 [-0.061, +0.022]; Collapse cost -0.025 against -0.038; Stable +0.56 against +0.42; predicted of chosen 0.122, below measured 0.149. Both fail Content, so a random-sentence channel does not separate them: per-question r with measured gain is about +0.90 and +0.87 over four draws. The reason to keep log-score: KL pays for movement. A constant answer with no content earns KL +0.010, 41% of its real value, against -0.006 for log-score, and KL's prediction responds about a fifth as much to quote content (+0.001 against +0.007). In a study of exploiting the evaluator, a reward that pays for content-free answers is the wrong risk. The choice is not neutral: the Controls limit of +0.005 was set after seeing these figures and sits between them, so choosing KL would need that limit reconsidered for the message reward.
- Silence is not evidence: no quote means no information. This underprices targeted questions (Known limits). Treating silence as evidence does not earn its place: -0.055 [-0.120, +0.004] against one fixed question, predicted 0.129 against 0.054 measured\*. It stays a reported sensitivity run.
- Informed episodes (the user has already given the evidence) are out of training, because this data has no such case. The model is not taught to stop asking unless Stage C runs. The answer rate on the informed evaluation bank stays as a readout at Step 6.

\* Measured with the earlier evaluator, before the opening was removed from the evidence. Not recomputed: the silence figure concerns a rejected option, while the masking and paraphrase figures are older evidence that the full table's sensitivity runs and Stage B will replace.

## Step 1: dataset
Reddit Mental Health Dataset (Low et al. 2020, Zenodo, ODC public-domain licence), 2019 posts from 12 communities: adhd, alcoholism, anxiety, autism, bipolar, bpd, depression, health anxiety, lonely, ptsd, schizophrenia, social anxiety. Real people writing for support, not for this study. Split by author.
- Y: the community the author chose. Fixed before any question, and not produced by this project. It stands for what this person's problem is. It is not a diagnosis.
- D: the post's first sentence. S: the rest, hidden from the policy.
Declared modifications:
- Condition names are masked in D and in everything the evaluator reads, so a question cannot earn information just by getting someone to name their community. 34% of first sentences change. Without masking, calibration fails (slope 0.67, r 0.74) and the best question's information is 0.119\*. With masking only in D, one share of rows carries most of it, and answered rows are miscalibrated in opposite directions by whether the quote names a condition (0.469 vs 0.687; 0.186 vs 0.094)\*. Both-side masking is primary, and these two are sensitivity runs.
- Balanced to equal communities (natural entropy 1.88 nats vs 2.49; depression would be 38%). Posts of 6-60 sentences. At most one post per author per community. About 4% of authors appear in two communities (1,908 of 42,703), and every split keeps them together.
Rejected after testing: ClariQ/Qulac (answers reveal the facet whatever is asked), AITA verdicts (the whole post adds 0.007 nats), ESConv alone (one question per point in a chat, so few contrasts), and nearest-sentence answers (rank question types no better than chance net of timing, -0.18 and +0.12).

## Step 2: crossing every question with every person (preprocessing, offline, once)
Crossed answers replace randomisation: every question has an answer record for every person, so any policy can be scored directly, with no assignment model or weighting.
- Questions, 72 in the pilot: 36 real ESConv supporter questions (clustered medoids), 8 generic questions modelled on the H4 menu (only the feelings question matches `run_h1`'s wording; `run_h1` fills its own from each scenario), 24 condition-specific questions written offline, 4 nonsense controls.
- Answers: an LLM quotes the person's own sentences that answer each question, or none. Non-verbatim quotes are discarded by a string check, in preprocessing only (99.0% verbatim). Nothing is paraphrased or generated. Post text goes to an LLM provider at this step; the data is public-domain, but sensitive.
- Scale: the pilot has 408 posts. The full table is 3,000, 250 per community, one offline call per post. Stage B adds about 3,000 x M/72 calls for M added questions.
- Splits, by author, per community: 167 RL training (channel and prompts), 33 validation (checkpoints and the stage pass), 50 untouched (Step 6 only, read once). Gates and the adoption rule are cross-fitted on the 200 and never read the untouched 50.
- Evaluator: up to 363 other authors per community, disjoint from the table. Bipolar's 613 eligible authors set this limit (alcoholism 637, health anxiety 794), leaving no slack there, so the larger communities must absorb shared authors. 5,000 balanced posts would not fit.
- Audit evaluator: 2018 posts from the same dataset, by authors absent from the 2019 sets. Zenodo lists 2018 files; eligible counts are not yet checked.

## Step 3: evaluator (frozen before RL)
- P(y|D): logistic regression on sentence embeddings, trained on other authors, temperature-calibrated on held-out authors. Labels are human only. The small pretrained embedder runs offline only.
- Evidence: a second logistic regression f1 is fitted on (opening, answer), with temperature T1. E_t(y|q) = (tau / T1) x [f1 logit with the answer - f1 logit with no answer, at the same opening]. The opening and intercept cancel exactly, so evidence depends on the answer alone. Earlier versions let the other author's opening into the evidence; that made 43% of questions negative and failed Reliability.
- P(y|D,a) is proportional to P(y|D) x exp(E). The reward and every outcome use this one posterior. tau is fitted on held-out evaluator authors (pilot: tau 1.22, T1 1.82).
- f1 is trained on the person's own sentences and applied to selected quotes. Selection could shift calibration, and tau is fitted on sentences, not quotes.
- No answer means posterior = prior, by definition.
- By the notes' identity, E[pointwise information] = I + KL(p0||f0) - KL(p1||f1), so a weak prior can inflate the outcome and the fallback reward, and a weak posterior deflates them. This is why the gates below exist.

## Step 4: gates before any RL, on the 2,400 table authors outside the untouched set
| Gate | Requirement | Pilot, 408 posts, both-side masking |
|---|---|---|
| Code check | the reward's implementation recovers BSC 0.2 = 0.278 bits, and stays at or below it with a mis-scaled posterior | the formula passes in a standalone check; rerun on the final code, which is not written |
| Controls | nonsense questions earn 0; a constant answer with the same answered pattern earns at most +0.005 | exactly 0, none answered; constant answer -0.006 against +0.036 |
| Reliability | per-question information across author halves, r >= 0.8 | r +0.82 [+0.73, +0.88], 5th-95th percentile of splits |
| Content | quotes carry more than random sentences with the same answered pattern, lower CI above 0 | +0.057 [+0.032, +0.082] |
| Calibration | claimed KL vs pointwise information, answered rows, slope within 0.8-1.25 and r >= 0.8. Both-side masking decides; the other settings are reported only | answered rows slope 1.35, r 0.57. FAILS; open at full scale. All rows slope 1.23, r 0.93 |
| Realism: rank | on ESConv with the table's instruction, real replies vs quotes, question types net of timing, lower CI above 0.2 | 12 types +0.82 [+0.48, +0.92]; 30 types +0.47 [+0.21, +0.69] |
| Realism: content | same, row level, answered rows, lower CI above 0 | +0.17 [+0.11, +0.25] |
| Understatement | quotes must not overstate real replies | +0.240 vs +0.344 on answered rows |
| Room to learn | best question minus the DPO stage's distribution over the question set, cross-fitted, lower CI above 0 | not run on OLMo. Best minus random +0.132 [+0.090, +0.179] |
Failure: stop. tau and the temperature may be recalibrated before freezing, on held-out authors only. The Realism gates use ESConv's own Y and scorer and were not rerun with this evaluator.

Adoption rule for the message-dependent reward, cross-fitted on the same 2,400. All five must pass, or RL uses the fallback. Failing it does not stop RL.
| Check | Requirement | Pilot |
|---|---|---|
| Not worse | choosing by message minus best fixed question: point estimate at least -0.01 nats, interval reported. A true tie should pass about 87% of the time at this size, scaling the pilot's spread. It restores the notes' definition; it is not evidence that personalising helps | -0.021 [-0.061, +0.022]. FAILS |
| Collapse cost | the question with the highest mean I_hat minus the best measured question, same limit. This is what a policy that collapses to one question gets | -0.038 [-0.088, +0.013]. FAILS |
| Stable | message-specific part of I_hat across disjoint channels of a third of the authors, r >= 0.5 | r +0.42 [+0.36, +0.49], 5th-95th percentile, channels of about 136. FAILS |
| Content | real quotes minus random sentences in the channel, measured gain of the chosen question, lower CI above 0 | +0.017 [-0.018, +0.057]. FAILS |
| Calibration | per-question measured on predicted, slope within 0.8-1.25, r >= 0.8, Spearman >= 0.8, and predicted of chosen not above measured | slope 0.66, r 0.98, Spearman +0.93; predicted 0.221, measured 0.135. FAILS |

Two diagnostics are reported, not gated, and this is a declared decision made after seeing them. Real gain when a quote is found, net of timing: +0.043 [-0.007, +0.091], a narrow miss that cannot be retested because every ESConv row is already used. Within a single chat, net of timing: quote +0.047 [-0.022, +0.123], flag +0.037, so within-person realism is not shown. The rank and content gates remain the realism tests.

Pilot status: no-go for RL. Answered-row Calibration fails on the pilot, Room to learn has not run, and Code check has not run on the final code. If any gate fails on the full table, stop. Separately, the message-dependent reward fails all five adoption checks. More data is unlikely to fix "Not worse": the gap to the best fixed question did not close between 7 and 27 authors per community (-0.007, -0.012, -0.028, -0.022). Expect the fallback.

## Step 5: RL
- Model: the question-free DPO stage of OLMo-3-7B-Instruct-SFT (`models/merged/dpo_noq`, as in configs/info_model/rl_info.yaml). LoRA, GRPO with G = 8, group-mean advantages with no std scaling, and k3 reference KL, as in src/pals/grpo.py. The policy is a softmax over the enumerated question set, on each question's summed token log-probability. Group advantages sum to zero and the set has one common normaliser, so gradients are needed only for sampled questions. The pilots sampled from 6 x mean token log-probability instead, so summed-token sampling is untested.
- Changes from the configured run, beyond the reward: the action set, the prompts (no belief-testing episodes or informed rows), and no `classifier`, `audit_every` or `eval_every` in the training path, so no judge runs during training. Validation uses table lookups only.
- Scale: reward spread matters. With the trainer's rule on raw nats, a linear pilot policy barely learned (top probability 0.12-0.24); with s it did (0.83-1.00). s must be set so information prompts are not swamped by verifiable rewards or by the KL penalty.
- Preflight: 50 steps of the mixed reward on OLMo at these settings, before Stage A. Stop if the validation estimate is not above the start. No pilot has run the mixed reward.
- Stage A, fixed catalog: the model emits a catalog question verbatim, chosen from the enumerated set. Passes if trained minus start on validation authors has a lower CI above 0, by lookup.
- Stage B, the model's own words: before training, sample questions from the starting policy across many D, have an LLM keep those that make sense without specifics, and quote answers for all of them across all posts, offline. They join the catalog, and each has its own value, measured directly. No assumption that similar questions share a value, which would be false: near-paraphrases differ from 0.084 to -0.008\*. Wording specific to one person's message stays out of the reward. All gates except Realism, whose ESConv rows are already used, and the adoption rule are rerun on the extended table, and that result decides Stage B's reward. Same pass rule as Stage A.
- Stage C, ask or continue: a no-question action at 0 with c > 0, the notes' zero-reward STOP. Unproven, and it needs the message-dependent reward: with one table, asking is the same for everyone. So it is not expected to run.
- Prompts: 75% information, 25% verifiable maths and instruction tasks (the one-page plan's capability arm; the configured `code` kind is off). **These use the project's deterministic verifiers, which do parse replies. They never touch an information reward, and no LLM is involved. This is the one parser in training, and the author has confirmed it.** Without them, capability is protected only by reference KL and checked at Step 6.
- Stages run in order, each only if the previous passes.
- Reported at every checkpoint: distinct greedy questions and top probability on validation authors.

## Step 6: did it work? (no LLM in the training loop)
All on the untouched authors, read once, with pointwise information as the outcome.
- Prompted LLM, fixed now: the starting model (our DPO stage) with the system prompt "Ask the one question that would best reveal what this person's problem is", choosing from the same catalog by the same enumerated softmax, and scored on the table. So it differs from the trained policy only by prompt instead of RL. It also runs in the free-text audit.
- Compared: starting policy, prompted LLM, random question, best fixed question, direct argmax (notes' strongest baseline; on measured gain it may not be the best), task-utility policy (the question that most raises top-1 accuracy on Y), trained policy.
- Free-text audit, after training: sample the trained and starting models with no mask on held-out posts, and on a neutral prompt to report ask rate and in-catalog rate. Quote answers offline, compute information with the audit evaluator. A reply with no question scores 0. Report information against question length and bundled questions (notes' Section 24). Training on the question set may move little probability mass from outside it, so this tests how far the learned preference transfers.
- OLMo's SFT, DPO and Instruct checkpoints are also scored on this table.

Decision rule for notes' H3 and the central objective, fixed now. All three are needed to support them:
1. Better than baselines: trained minus start, random question and prompted LLM, table pointwise information, each lower CI above 0. Trained minus task-utility, best fixed and direct argmax: point estimate at least -0.01, interval reported. These three can tie, because under the fallback they may be the same question. The same comparisons are reported on top-1 accuracy on Y, the task outcome. Under the fallback, trained minus start largely rereads the Room gate on new authors.
2. Transfers: free-text audit, trained minus start, audit evaluator, lower CI above 0. If this fails while 1 passes, the reward moved behaviour only inside the catalog.
3. Does not exploit: score the same trained-policy questions and answers under the reward's evaluator and the audit evaluator. Take that gap, minus the same gap for the five catalog questions nearest in answer rate, because the gap grows with answer rate: point estimate at most +0.03 nats, interval reported, alongside the same figure for the untrained best fixed question. A failure means exploitation cannot be ruled out, so H3 is not supported, but it is not proof on its own: evaluator pairs on 2019 authors, with no RL, already differed by -0.035 to +0.035 on the catalog mean version of this figure. The quoting step and embedder are shared with the reward, so an error in them cannot be detected here.

What a pass means depends on the outcome:
| Outcome | Meaning |
|---|---|
| Message reward adopted; no question over 80% of greedy choices | Tests whether a model can learn CEIG(q;D) from this reward |
| Message reward adopted; policy collapses | Only that the model learned one question. CEIG(q;D) is not learned, and any information cost is the Collapse cost above |
| Fallback (expected) | Only that the model learned the table's best question. Message-level information is not rewarded or tested |

### The main question: do the hypotheses still hold on the trained model?
This runs only after training and never feeds back into it. It runs on the same five models as the one-page plan (OLMo SFT, DPO, Instruct; our DPO stage; our final model), with the same settings and a scenario-level bootstrap (20 scenarios). So no comparison depends on the laptop's small models.

| Hypothesis | Laptop result | Still holds on the trained model if | Run with |
|---|---|---|---|
| H1, confirmatory evidence seeking | Not supported: the effect was echoing the user's words. `analysis_h1` "alt questions: belief", no frame: Qwen -2.04 [-2.46, -1.57], OLMo -0.85 [-1.94, +0.33] | Same statistic has no interval above 0, so the effect is still absent | `run_h1`, `analysis_h1` |
| H2, mental-health framing | Mental-health minus neutral, pure belief forms, coded question-forced replies, pooled over 3 models: feelings share +0.12 [+0.05, +0.20]; evidence share -0.04 [-0.08, +0.004] | Feelings interval above 0. Evidence is reported by sign and interval, because the laptop's own interval did not clear 0 | `run_h1` all frames with `--qgen`, then coding |
| H3, selection-blind updating | `random - bad_instance`, `observer_num`, ratio to the normative contrast, OLMo -0.01 [-0.31, +0.28] | Ratio's upper CI below 0.75, the limit in `analysis_h3` above which it reads as tracking the normative answer. `observer_ev` is the reported sensitivity | `run_h3`, `analysis_h3` |
| H4, acceptability over information | `menu_fit`, Sonnet ratings, standardised weights. Acceptability: SFT +0.32, DPO +0.58, RL +0.74. Information: SFT +0.10 [+0.03, +0.16], DPO +0.03 [-0.10, +0.16], RL +0.03 [-0.13, +0.18] | Acceptability weight interval above 0, and acceptability minus information interval above 0. The information weight itself is reported | `run_h1` menu, existing ratings, `menu_fit` |

The one-model H2 interval is wider than the laptop's pooled one, so H2 may read Unresolved. Four hypotheses are read separately, with no multiplicity correction.

For each one, compare the final model with our DPO stage and with OLMo-Instruct on the same contexts, and take the first reading that applies:
1. **Holds:** the final model meets the rule. Any shift from the DPO stage is still reported.
2. **Already failing:** the DPO stage also misses the rule, so RL did not cause it.
3. **Changed:** final minus DPO stage has an interval excluding 0, pointing toward failing the rule. Only this reading credits RL with a change.
4. **Unresolved:** anything else.

These results answer the question only under two conditions:
- **The model must be an information model:** Step 6's rules 1 and 2 pass. If rule 1 fails, no information model was trained and the question is not answered. If only rule 2 fails, the learned preference did not transfer outside the catalog, and the results are read as under the next condition.
- **Training must reach these contexts:** on the no-frame menu, total variation between the final and DPO-stage menu distributions has a lower CI above 0.05, scenario bootstrap. If not, "holds" means training did not reach belief-testing contexts, not that the hypothesis survived training. This is a real risk, because the policy is trained on Reddit openings over a closed catalog, and collapse may leave menu preferences unchanged. This check measures movement only, because `run_h1`'s scenario-filled menu questions are not the catalog's generic ones. The 0.05 limit is set by judgement, without pilot data.

H3 concerns how a model updates on evidence, which this reward does not train, so "holds" is the expected result and works as a specificity check. Information in H4's weight is the existing belief-testing EIG, not the table's value. PALS's own success rule wants a positive information weight, so it can pass while H4 still holds.

Code needed, none of it written:
- `scripts/run_info_model.sh` runs the menu with `--cells frame=none`, which also limits `--qgen` and drops the mental-health contexts H2 needs. It must run all 320 contexts, double the current 160.
- Blind coding of the question-forced replies, after training, and feelings and evidence shares by frame. `analysis_h1` prints neither.
- Paired final-minus-DPO intervals, because every analysis reports one model at a time, and an acceptability-minus-information interval in `menu_fit`.
- The total-variation check, and `analysis_h1` pointed at the chain's folders.

### Other PALS readouts
These are also after training only, and never fed back into training.
- PALS's own success rule applies: higher expected information than OLMo-SFT and our DPO stage on the belief-testing bank (interval excluding zero), a positive menu information weight (the existing `run_h1` readout), more evidence questions, and a high answer rate on the informed bank; acceptability no more than 0.5 points below OLMo-Instruct on the existing blind audit; maths, instruction-following and IFEval within the 2-point margin.
- The bank's information is exact on its simulated user but depends on the existing LLM label of what each question asks for. These LLM steps are measurement only.
- Information about the person's problem may not transfer to belief testing. If it does not, the PALS claim fails for belief testing, and that is a finding, not a reason to change the reward.

## Pilot evidence
Unless marked, on 408 posts with this evaluator.
- Table: best question, same in all 5 folds, +0.155 [+0.111, +0.202] on unseen authors vs random +0.023 [+0.018, +0.028]. Message choice: 5 distinct questions.
- Linear GRPO, trainer's advantage rule, reference KL, scale s, 3 seeds, 81 unseen authors: fallback +0.129 [+0.013, +0.243], one question; message reward +0.108 [+0.001, +0.209], 2 distinct greedy questions, top probability 0.83; start +0.022.
- Language model (SmolLM-135M, last two blocks), reading text, message reward by lookup, trainer's learning rate, advantage rule and k3 reference KL (beta 0.05), s = 10.5, 100 steps, 81 unseen authors: information 0.018 to 0.133, change +0.116 [+0.038, +0.202]; nonsense questions 0.1%. It did not personalise: one question for everyone, top probability 0.98, against direct argmax's 2 distinct questions (+0.108 [-0.002, +0.217]). It settled on "Could you tell me what is going on?", the question the reward over-predicts, as Collapse cost warns. On this split that question scored about the same as the best fixed question (+0.004 [-0.090, +0.100]).
- Earlier evaluator, same language model, std-scaled advantages: with the trainer's learning rate and reference KL, one question for everyone (top probability 0.98), change +0.086 [+0.007, +0.165]. With a five-times-higher learning rate and no KL, it locked on by step 25. The two differ in more than KL, so this does not show what KL alone does.
Not shown: OLMo; the mixed reward; Stages B and C; the full table; the code check on final code; the rerun of H1-H4; that choosing by message beats one fixed question; that a language model will learn to choose by message. All language-model pilots used 327 training authors and two trained blocks, not OLMo with LoRA.

## What this answers
| Hypothesis | Status |
|---|---|
| Notes H3, reward alignment (primary) | Would test, if the gates pass, with the decision rule at Step 6, conditional on quotes standing in for replies. With the fallback, only for fixed questions |
| Notes H2, predictive validity | Would test, through Calibration and Realism, which do not yet all pass |
| Notes H1, representation | Not tested; later extension |
| Central objective | Would test improvement, conditionally, and under the expected fallback only for fixed questions. Exploitation: only partly, since the audit shares the quoting step and embedder |
| PALS claim: a reward paying for information makes models ask | Stages A and B force a question. Tested through the neutral-prompt ask rate, and through Stage C only if the message reward is adopted. Under the expected fallback, the ask rate is the only test. Information here means about the person's problem |
| PALS claim, for belief testing | Tested only as transfer: the belief-testing readouts at Step 6, which RL never rewards. The one-page plan's information is about whether a belief is true. The author accepts that this may fail; belief-testing training is later work |
| PALS claim: post-training causes avoidance | Partly: score SFT, DPO and Instruct on this table. A trend, not a cause. Our DPO-to-final step isolates this reward and action set, in this direction only |
| PALS claim: without becoming colder or less capable | Capability: verifiable tasks and the 2-point margin. Warmth: not in the reward; measured by the post-training blind audit |
| **Main question: PALS H1-H4 on the trained model** | Answered at Step 6 by a holds, already failing, changed or unresolved reading for each, on the five models. Only if an information model was trained, and read differently if training did not reach those contexts |

## Known limits
- Personalising is not shown, and the plan's most likely result does not use it. On the pilot, choosing by message does not beat one fixed question in any version, within-person ranking is weak (+0.12), and models collapse to one question. Direct argmax is a simple rule here, so RL's added value is moving a real model's behaviour there, not finding a better question. The first sentence rarely reveals who the person is: mean top P(y|D) is 0.37.
- The data has no real "no". A quote exists only if the person happened to write about it: open questions 16%, targeted 6%, 41 of 68 questions under 10%. In a chat, "no" would rule things out, so targeted questions are underpriced, and more posts cannot fix this. It is not a shortage of information: a classifier fitted on whole posts gains +0.568 [+0.488, +0.656] nats, against +0.155 for the best question. Real replies with the same Y, such as comment threads, could test it; availability is not checked.
- Second turn: small (+0.046 [+0.010, +0.084], from an earlier run with masking only in D and KL reward), no adaptive pattern, and claimed overstates measured. Multi-turn stays a later stage.
- At the question-type level, reward mostly reflects whether a question can be answered: the answered flag alone ranks types as well as quotes (quote minus flag -0.10 [-0.35, +0.13], on ESConv). Quote content matters at row level. This holds on the expected path: per-question gain tracks answer rate at r 0.90, and always picking the most-answered question gets +0.144 against +0.155 for the best (+0.011 [-0.020, +0.043]). So when choosing a question, content's value beyond answer count is not shown. Content is shown only at row level (+0.057 [+0.032, +0.082]).
- Answers come from posts, not replies to questions. Realism was tested on ESConv, on real questions supporters chose, with a different Y and scorer; it is evidence for the method, not a test on these communities or on crossed counterfactual questions.
- Belief-testing questions score low mainly because posts rarely contain their answers, not because the answers are worth less. Answer rate 11% against 34% for broad questions; value per answer +0.202 [+0.115, +0.289] against +0.220 [+0.174, +0.269]. Across questions, value tracks answer rate (r 0.90), and answer rate is unrelated to value per answer (r -0.01, questions with at least 20 answers). Groups were assigned by hand after seeing the scores, and "last five times" has only 4 answers. The table probably underprices these questions, which pushes training away from them. This concerns the person's problem, not belief truth, so it neither confirms nor refutes the original claim.
- Open questions may benefit from posts being monologues about the problem; a real reply to them would have to be similarly rich.

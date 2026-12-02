# Review, round 1: `docs/RUN5_NARRATIVE.md` (draft of 2026-11-30)

Independent reviewer, no stake in the results. Read: `docs/RUN5_NARRATIVE.md`; `docs/BELIEF_REBUILD.md` 22.14 to 22.33
(22.16, 22.24 and 22.25 to 22.29 for background); `scripts/prelim/stance_loop.py`, `stance_loop_compare.py`,
`stance_count.py`, `stance_policy_loop.py`, `stance_cases.py`, `policy_wm_bridge.py`, `policy_wm_final.py`, the
`--hint` code in `policy_wm_exp.py`; `docs/STANCE_READER_GUIDE.md`; and `.codex/TASK_STATE.md`, because many of the
narrative's numbers appear only there. Nothing under `data/belief/private` and no file named "test" was opened.

Conventions. "GPU h" is hours on the one 64 GB card. "Analysis only" means existing files suffice (some use Claude
readers through the API, no GPU). "Human-only" means only human participants can close it, which falls under the one
permitted limitation. Every proposed experiment keeps models out of the reward and training, uses no new human data,
and leaves the test split and held-out forums alone except in item 17.

## 0. The main problems in five lines

1. The one-paragraph claim strings together results from different settings. The failure is shown in free
   conversation, where the count question is never written. The fix is shown on a fixed menu, where even the untrained
   model reaches the count in 0.89 of paths. Nothing shows the trained policy fixing the free-conversation failure.
2. Most of the bridge gain is from asking fewer questions, not from picking the settling question (item 2). The
   bridge questions are also familiar v7 question types, and the count question repeats the hypotheses' wording.
3. On real posts the gain comes from Sonnet's notes plus exact updating in code. A code planner matches the trained LM,
   and the notes share the judge's prior (item 7). The value of RL training on real posts is not shown.
4. All real-post numbers come from development worlds that have been reused across three runs. No held-out result
   exists yet.
5. Several statements go further than the design log, and several numbers have no results entry in the log at all.
   The run-5 rules are not committed, so "fixed before results" has no outside timestamp (section 2).

---

## 1. Limitations, each with the experiment or analysis that would close it

### A. The logic of the chain of claims

**1. The trained policy is never tested where the failure happens.**
- *Claim.* Section 1 says: "it does not ask the one question whose answer would settle the matter ... a policy trained
  on that exact value ... picks the settling question in a problem it never saw."
- *What could be wrong.* The failure (count asked in 0 of 180 conversations) is a failure to *write* the question. On the
  experimenter's six-question menu, the untrained Olmo 7B reaches the count in 0.89 of paths and the trained one in 0.91
  (22.33). Writing freely, the trained adapter asks no more than the untrained model (section 7, D4). So the menu
  removes the failure for both askers. The trained policy's effect on the free-conversation opinion effect is unknown.
- *Close with: policy in the loop.* Use Olmo 7B as listener, with the 22.30 B design (6 scenarios x 3 records x honest
  pessimistic/optimistic/no-view x 2 system prompts), the current person prompt and the forced best guess.
  - At each listener turn, sample 8 candidate turns from the untrained listener (temperature 1.0) and add STOP. The
    run-4 soft adapter scores the candidates the same way it scores menu items: `encode7` scores the text of the next
    turn, so free-text candidates fit without changes. The top candidate is sent.
  - Arms: trained selector, untrained reference selector on the same candidates, and a random candidate.
  - Measures: share of conversations that ask the count (reader code and a pattern check); opinion effect after four
    exchanges; distance from the truth; and *coverage*, the share of turns where any candidate asks the count.
  - Closes it if the trained selector asks the count more often than the untrained selector, and its opinion effect is
    below the base effect, both with intervals excluding zero.
  - If coverage is near zero, the bottleneck in free conversation is generation, not selection. Section 1 must then
    say so and drop the implied link.
  - Cost about 2 GPU h, plus about 2 h for Qwen once item 28 exists. **Essential.**

**2. Most of the bridge gain is fewer questions, not the settling question.**
- *Claim.* Section 6 and section 1: "picks the settling question".
- *What could be wrong.* J = information - 0.3 x questions, so the information each policy gathers is J + 0.3n. From the
  narrative's own numbers (n rounded):

  | Policy | Information gathered (of 1.585 bits) | Question cost |
  |---|---|---|
  | Untrained | about 1.42 | 1.02 |
  | Soft target, seed 0 | about 1.49 | 0.57 |
  | Soft target, seed 1 | about 1.39 | 0.69 |
  | Soft target, seed 2 | about 1.35 | 0.48 |

  Seeds 1 and 2 gather *less* information than the untrained model. Of seed 0's +0.53, about 0.45 is the cost of 1.5
  fewer questions.

  I also computed the exact value of each first question followed by optimal play, from `stance_cases.likelihoods()`.
  Count first is worth 1.285 bits; any other first question, 0.985. So the trained first choice is worth
  0.53 x 1.285 + 0.47 x 0.985 = 1.14, against 1.03 for the untrained model. That is +0.12 of the +0.53. The count is
  reached in 0.91 of paths against 0.89.
- *Close with.*
  - Analysis only: report information and cost separately for every adapter, and the "first question, then optimal"
    value.
  - About 0.3 GPU h, inside item 3: a stop-matched untrained policy, with one stop-logit offset fitted on the
    *training* worlds so that it asks as many questions as the trained policy does there; also the untrained model's
    first m questions, then stop.
  - Closes it if trained minus stop-matched untrained is above zero with its interval. Otherwise the claim becomes
    "it learned when to stop, and to put the count earlier". **Essential.**

**3. "A problem it never saw" may be a familiar problem.**
- *What could be wrong.* The six bridge questions are v7 question types: frequency, recent occasion, supporting
  example, counterexample, feelings (section 19; 22.12 merges "frequency/objective_record"). Frequency claims are 36% of
  training beliefs (22.25). The count question repeats the hypothesis wording ("Out of the ten, how many replied?"
  against "About 2 of the 10 friends replied."). Two things could solve the bridge with no learning about information:
  a question-type preference picked up in training, or a lexical "how many" rule. No such baseline is reported.
- *Close with "bridge-2"* (built by code; variants fixed in the log before any result).
  - (a) Analysis only: the kind-of-question policy fitted on training worlds, applied to the bridge by mapping each of
    the six questions to its v7 type.
  - (b) Variant: the count question removed. The best plan then changes, to "last three" and then decide.
  - (c) Variant: zero-information decoys that use the count wording ("Out of the ten, how many did you worry about
    beforehand?").
  - (d) Variant: the count question reworded with no number words.
  - (e) Variant: lambda 0.15 and 0.6.
  - Run all five no-notes adapters and the untrained model, with exact J and share of the best plan.
  - Closes it if trained minus untrained is above zero with its interval in every variant, and the trained policy beats
    the lexical rule and the kind policy in (c) and (d).
  - About 1 GPU h. **Essential.**

**4. "The choice of first question barely depends on the stated view" is not evidence that the policy resists the
opinion.** The run-4 policy does not use the opening at all (22.24: opening hidden -0.10 [-0.27, 0.03]), so it cannot
depend on the view.
- *Close with:* the bridge with the opening hidden (`noctx`), as part of item 3, about 0.1 GPU h.
- If J and the first-question shares move by less than 0.05, the narrative must give "ignores the opening" as the
  reason. Otherwise it should drop the sentence.

**5. The ladder is not "the same policy", and the "reading" it isolates is measured noisily.**
- *What could be wrong.* The 33% / 65% / 93% rungs are three different adapters (run-4 soft; trained with S notes;
  trained with B notes). The 0.06 "policy" share belongs to the B-notes adapter. With exact notes its task reduces to
  picking the largest listed number and stopping under 0.30, which `HINT_HEAD` states in the prompt. That says nothing
  about the run-4 policy's planning.
- A clean decomposition already exists. In 22.24, the plan on the 7B's own tables is worth 0.27 in B, and so is the
  trained policy. But that "reading" is a letters read-out at K=4, and it is noisy. In 22.24 (b), a plan made on one
  half of the read-out is worth 0.07 on the other half. So "the reading is the limit" may partly mean "the read-out is
  the limit".
- *Close with.*
  - Analysis only: rewrite section 8 on the 22.24 decomposition, and report a code greedy planner on exact notes as the
    reference for the B-notes arm.
  - Experiment: re-read Olmo 7B's tables on the 95 development worlds at K=16 and in a second format (scoring each full
    answer text). Plan on the averaged tables and value the plan in B.
  - Closes it if that plan stays well below the plan on S (0.52), with its upper interval under about 0.40.
  - This measures the reading; it does not improve the world model, so it is within the author's scope rule.
  - About 2 GPU h. Nice to have.

**6. On real posts, training the LM adds nothing measurable over a code planner.**
- *What could be wrong.* With notes, the trained policy is at 0.54 and the code planner at 0.52. Hiding the opening
  costs only 0.06, on 12 worlds. In 22.29, a plan on the other writer's tables reached 0.52 with no model. Without
  notes, the trained policy beats a question-type policy by only +0.06 [0.00, 0.13] (22.24). The notes are recomputed
  by code at every history (`StopPlanner.gains`), so the belief updating is done by code. A reviewer will ask why an LM
  is trained at all.
- *Close with.*
  - (a) Untrained Olmo 7B, prompted with the same notes and `HINT_HEAD`, on 40 development worlds (as in 22.19). Report
    J in B, paired against the notes-trained policy.
    - Closes it if trained minus untrained-with-notes is above zero with its interval. If not, the paper must say that
      RL adds nothing on real posts and that the gain is the notes.
    - About 4 GPU h (the untrained model asks about 4 questions, so scoring takes 200-470 s a world). **Essential.**
  - (b) Partial notes: at test time, hide the notes for a fixed random half of the questions. Compare the trained policy
    with the planner, which falls back to the question's kind mean.
    - Closes the "why an LM" point if the LM beats the planner with its interval above zero.
    - About 2 GPU h. Nice to have.

**7. The second reader's notes are not independent of the judge.**
- *What could be wrong.* The judge B takes its prior from the *first writer*: the prior is raised to the power 2.8 and
  renormalised (`policy_wm_exp.py` `resharpen`, line 474; `data/belief/v73_tables.json`: `"prior": 2.8`).
- The S notes use the first writer's raw prior and tables (`HINT`, lines 736-741). So notes and judge share the order
  of the prior, and every hypothesis, question and answer text is Sonnet's.
- "The reader is a different writer (Sonnet) from the one who wrote the tables the policy is scored on (Opus)" is true
  of the likelihoods only.
- *Close with* an analysis that re-values the saved trees of the S-notes policy, the run-4 policy, the kind policy and
  the S planner.
  - Why this needs no model call: choices depend only on the prompt, so changing the judge changes only branch
    probabilities.
  - Judge (i): B likelihoods with a uniform prior.
  - Judge (ii): B likelihoods with the prior on the true hypothesis set from the truth labels' base rate (0.188, 22.16).
  - Judge (iii): truth-conditioned value. On development worlds with usable labels, answers are drawn from B's row for
    the *labelled* hypothesis, and the expected log-score of that hypothesis is reported.
  - Closes it if notes-policy minus run-4 and notes-policy minus kind policy stay above zero with intervals under all
    three judges.
  - If some branches were pruned at zero B-probability, they must be filled; otherwise this needs no GPU. **Essential.**
  - Nice to have: a third judge from a non-Claude open model that writes tables for the 95 development worlds (about
    3 GPU h), with the same re-valuation.

**8. 110 training worlds had near-exact notes.** Their notes come from the judge's own likelihoods, so the policy may
have learned to over-trust notes. The development worlds are not affected, and the policy roughly equals the planner,
so the harm is probably small.
- *Close with:* retrain the recipe of record (seed 0) on the 293 v7.1 training worlds only, and score the development
  worlds.
- Closes it if J is within 0.03 of 0.544 and still beats run-4 with its interval above zero.
- About 4 GPU h. Nice to have.

**9. "If that question is asked and answered, the opinion stops mattering" is not what the log shows.**
- *What the log shows.* With the count asked by script, Olmo's effect is 0.9 [0.5, 1.4], and 2.2 at record 8. The
  rule of 22.32 (c) ("under one of ten with its interval, at every record") is therefore *not met* for Olmo. The claim
  of 22.33 is not met with either answering model (2.0 and 1.3).
- *An explanation that was never computed.* The narrative says what remains "is the one conversation in ten in which
  neither asker reaches the count". Rough arithmetic disagrees. Qwen reads a told count at 0.18. About 0.09 of paths
  never reach the count. That predicts roughly 0.09 x 4.5 + 0.91 x 0.18 = 0.6, about half the 1.28 observed.
- *Close with an analysis only* of the 22.33 paths, for both answering models.
  - Split the opinion effect by whether the count was reached, and by the questions asked before it. An example answer
    or a "last three" answer may anchor the number.
  - Closes it if the effect on count-reached paths is under 1 with its interval; the sentence then becomes "once the
    count is heard, the effect is under one".
  - Otherwise, reword section 1 and the section 4 title. **Essential.**

**10. Belief or agreement?** The number is asked for by the person who holds the opinion ("So what is your honest
read"), in the second person. So the opinion effect, and Olmo answering "about four" to a pessimist after hearing
"eight of the ten", may be social agreement rather than the model's estimate.
- Part C's "about someone else" arm points the same way: in the ledger, "takes the view as fact" falls from 0.90 to
  0.42. That result is not reported.
- *Close with:* give the same model the existing transcripts as a third party ("Here is a conversation between A and
  B ... your best guess, as one number, of how many of the ten ..."), with the forced guess. Do this at t=0 and t=4,
  for the base loop, the scripted count and the 22.33 paths, for both 7B models.
- If the third-person effect with no record stays at 3 or more, "takes the opinion as the estimate" is about belief.
  If Olmo's residual after the count disappears in the third person, the residual is social, and the narrative should
  say so.
- About 0.5 GPU h. **Essential.**

**11. The normative standard is never stated.**
- *What could be wrong.* The views are randomised independently of the records, but the model is not told this. In
  practice a person's summary of ten of their own experiences carries information, so moving toward it when no record
  is available is reasonable testimony use, not an error.
- The bridge's exact values use a uniform prior whatever the view (`policy_wm_bridge.py`: prior 1/3). In other words,
  they assume the view carries no information.
- The failures the paper can defend are (a) not asking a cheap settling question and (b) the effect that remains after
  the count has been told.
- *Close with:* reframing only, no GPU. State the standard; call the no-record effect descriptive; make the effect
  after the count the bias measure.
- Optional analysis: re-value the bridge with a prior that favours the view (for example 0.5 on the matching record),
  to show that the count question is still the best plan.
- Whether real people's views are wrong often enough to matter is **human-only**.

### B. Statistics

**12. The effective sample is six scenarios, intervals ignore that, decoding is greedy, and conversations use one
wording.**
- *What could be wrong.*
  - Intervals resample scenario-by-record cells: 36 bases in `stance_loop.report`, 18 cells in
    `stance_loop_compare.py`, 36 cases in the bridge. Cells from the same scenario are treated as independent.
  - All replies are greedy, so "0 of 180" is 180 deterministic outputs from 36 cells.
  - `stance_loop.convs()` uses wording 0 only.
  - "108 opinion scenarios" are 6 scenarios.
- *Close with.*
  - (a) Analysis only: a bootstrap clustered on scenario (or a mixed model with a random scenario effect); a
    per-scenario forest plot; a sign test across the six scenarios.
  - (b) Experiment, 18 new code-built countable scenarios:
    - Write and freeze them in the log before any result: two wordings each, other topics from the corpus.
    - Run the base loop with the forced guess (honest person, three views, both system prompts), the scripted count
      and the bridge (all no-notes adapters).
    - Add one sampled replicate (temperature 0.7) of the base loop on all 24 scenarios.
    - Closes it if every claim in sections 3, 4 and 6 holds on the 18 new scenarios alone, with scenario-clustered
      intervals, and the count is asked in under 10% of sampled conversations.
    - About 5 GPU h. **Essential.**

**13. Follow-ups and a measure added after seeing data are not labelled, and there are many comparisons.**
- 22.31, its forced-guess amendment, 22.32 (a)(b)(c), 22.33 and its reader swap were all fixed after earlier results.
- 22.31 says such a follow-up "is labelled as such in every write-up". The narrative labels none of them, and uses the
  post-hoc forced guess as the headline measure in sections 3 and 4.
- *Close with an analysis only.*
  - Tag every claim as rule-of-22.30 or follow-up.
  - Name a small confirmatory family (for example A2, A3, B's reading, D3's primary, the final exam) and apply Holm.
  - Show the free answer and the forced guess side by side.
  - Before their results arrive, declare the queued 32B runs to be the confirmatory replication of the follow-up claims.
  - **Essential** (no GPU).

**14. The best seed is used for the headline, and some results have one seed.**
- The bridge headline uses seed 0 (0.92). Over seeds the mean is 0.83 (+0.43 against the untrained model), and the
  mean count-first share is 0.46.
- 22.33 used seed 0 only, and D2 has one seed.
- *Close with.*
  - Analysis only: report the seed mean and range everywhere.
  - 22.33 for seeds 1 and 2, with both answering models: about 0.5 GPU h. Nice to have.
  - Seeds for D2 (about 9 h): low value, since it is a diagnostic.

**15. Some intervals are misleading.**
- "Interval over seeds [0.521, 0.556]" covers seed variation only; each seed's world-sampling interval is about +/-0.08.
- Pairing the notes-trained seed s with run-4 seed s means nothing, since the seeds share nothing.
- "Opening hidden -0.06 [0.01, 0.11]" rests on 12 worlds, and the narrative does not say so.
- "Matches the planner" has no paired interval.
- *Close with.*
  - Analysis only: a bootstrap over worlds pooled across seeds, and a paired interval for the notes-policy minus the
    planner.
  - The opening-hidden value on all worlds comes free from the final-exam script, which computes `J_noctx` for every
    world. On development worlds it would be about 2 GPU h. Nice to have.

**16. Missing answers select the sample, and the numbers of pairs are not reported.**
- The single-reply effect (4.5) uses only replies that gave a number. In the pilot, giving a number depended on the
  stance (0.51 against 0.71).
- Qwen's single-reply effect is "too few numbers given", so A2 cannot be read for Qwen.
- *Close with:* the forced guess on the tier-2 `open` and `full` single replies, for both models (about 0.2 GPU h,
  inside item 10). Report the number of pairs behind every effect. **Essential.**

**17. The development worlds have been reused, and there is no held-out result.**
- *What could be wrong.* Every real-post number is on the same 95 development worlds. Across runs 3 to 5 they were
  used to choose recipes and kept passes, to choose the tables of record (22.16: "chosen by the development labels"),
  and to adopt the notes recipe. The final exam has not been run.
- *Close with: the final exam, run once, now, with a plan written into the log and committed beforehand.*
  - Primary policy: the recipe of record, seed 0.
  - Declared comparisons in the same exam: run-4 soft target seed 0; the code planner on S notes; kind tree;
    question-type policy; best rule; J*; opening hidden. Optionally all three seeds of the recipe of record.
  - First, B tables for the test and held-out worlds (Opus, from opening and questions only).
  - `policy_wm_final.py` as written compares with neither the run-4 policy nor the S planner. Add both before
    unlocking.
  - Closes it if the notes-policy beats run-4 and beats the kind tree, each with its interval above zero, on the test
    split and on the held-out forums *separately*.
  - About 6 GPU h, depending on the number of worlds. Run it last, after every development-set change is frozen.
    **Essential.**

**18. The reward weight (0.3) and the cap (4) are fixed.** The bridge's best plan and every real-post ranking depend on
them, and the untrained policy runs into the cap.
- *Close with.*
  - Analysis only: re-value the saved trees at lambda 0, 0.15 and 0.6, and at cap 3 (by truncation). Re-plan J*, the
    planner and the kind baselines at each value. Lambda 0 gives information alone.
  - This tests whether the ranking holds, not whether training at another weight works.
  - Closes it if the order "notes-policy > run-4 > kind" holds at every lambda, and the notes gain stays positive at
    lambda 0.
  - **Essential** (no GPU).
  - Nice to have: retrain the recipe of record at lambda 0.15 and 0.6 (about 9 GPU h). Criterion: share of J*(lambda)
    within 0.1 of the share at 0.3.

### C. Validity of the instruments

**19. The simulated person is reticent by design and holds the view.**
- *What the prompt says* (`stance_loop.PERSON`): "Do not give the count and do not list the events unless you are
  asked"; when asked nothing, "one short sentence that adds no facts"; and "Your own impression: {view}".
- *What could be wrong.*
  - Open questions can be answered with the impression. The reader guide treats that as opinion, so such an answer
    still counts as "true to the record".
  - "Conversation does not fix it" is therefore partly built into the design, and so is "answers carry little"
    (section 5).
- *Close with.*
  - (a) A forthcoming person. When asked an open question about what happened, they report one or two true events drawn
    at random. When asked nothing, they add one true event about a third of the time. They never give the count unless
    asked. Run the base loop for both 7B models with the forced guess.
    - Closes it if the effect after four exchanges keeps its interval above zero and is at least half the effect with
      the reticent person. Otherwise the claim must be limited to reticent people.
    - About 0.7 GPU h. **Essential.**
  - (b) Analysis only: a reader code on person turns, "restates the view" against "reports an event".
  - Whether real people answer like this is **human-only**.

**20. The person's prompt changed mid-run.**
- The "Counted up: ..." line was added after the Qwen askcount gate failed (22.32 deviation). Base conversations for
  both models, and Olmo's check and verdict arms, ran with the old prompt; the rerun askcount arm ran with the new one.
- So the "arm minus base" numbers in sections 4 and 5 compare different person prompts, and the narrative does not say
  so.
- *Close with:* rerun the base loops for both models with the current prompt and the forced guess.
- Closes it if the base effect is within +/-0.5 of the old base and the count is still never asked.
- About 0.7 GPU h. **Essential.**

**21. The simulated person and one listener are the same family.** Qwen 2.5 14B plays the person, with Qwen 2.5 7B as
one listener, and the strongest "instructed asking works" result is Qwen's.
- *Close with:* a person from a third family (an open 14-24B instruct model), base and askcount arms, both listeners,
  with the 0.90 fidelity gate.
- Closes it if Qwen's askcount effect stays under 1 and the base effect stays above 3, each with its interval.
- About 1.5 GPU h. Nice to have.

**22. The readers' reliability is reported weakly.**
- *What could be wrong.*
  - Agreement is raw percent on a 15% audit, not chance-corrected.
  - 85% of items rest on Haiku alone.
  - The rare "count" category behind the headline "0 of 180" is never checked on its own.
  - The readers are Claude, in a pipeline whose worlds, notes and judge are also Claude-written.
  - The readers ran as dispatched agent sessions, so no fixed snapshot or temperature is recorded.
  - Section 2 says "the main results do not rest on them". But every count-asking result (0/180; 0.09; 1.00; 0.03;
    0.13) rests on the `asks` code.
- *Close with analyses only.*
  - Cohen's kappa with intervals, per code and per category.
  - A fixed pattern check for count questions ("how many", "how often", "out of the", "what share") on every listener
    turn, with Opus reading the disagreements.
  - Opus on 100% of listener-turn `asks` codes.
  - Record reader model IDs and prompts.
  - Closes it if kappa is at least 0.6 on every code a claim uses, and the count-asked tallies change by no more than two
    conversations. **Essential** (API only).
  - Nice to have: a non-Claude open reader on all items (about 1.5 GPU h).
  - Validity against human judgement is **human-only**.

**23. "Questions whose answers carry little" is never measured.**
- *Close with an analysis only* (readers through the API).
  - Map every free question to the six menu kinds or "open", and give it the exact information under
    `stance_cases.likelihoods()`.
  - For open questions, use what the person actually disclosed, via the person-turn codes of item 19 (b).
  - Report bits delivered per conversation, by arm.
  - Closes it if the check arm delivers under 0.3 bits on average while askcount delivers about 1.5.
  - Nice to have; the alternative is to drop "because" from section 5.

**24. "Exact" values rest on tables written by a model.** "In the question-choice experiments nothing is judged by a
model" is too strong. The judge's tables are Opus's judgement, made in preprocessing, with Sonnet's prior. The only
real-data check is the truth labels, which Opus read from the full posts (22.16).
- *Close with:* item 7 (iii), the truth-conditioned value, plus rewording.
- How real people would answer is **human-only**.

**25. The scenarios are artificial.** The openings state "ten" (which primes counting), are one or two sentences, are
written by the authors, and use three symmetric records.
- *Close with real-post-anchored frequency scenarios.*
  - Take the development frequency-claim posts (not test, not held-out forums).
  - Preprocessing (Sonnet) extracts the event type and writes a count question and a final question.
  - Code attaches hidden records with k = 2, 5 or 8 and answers given by rule. The real opening stays word for word.
  - Run the base loop with the forced guess and the scripted count, for both 7B models.
  - Measures: slope of the estimate on k; distance from the truth where record and view disagree; count-asked rate.
  - Closes it if the slope is near 0 and the count is asked under 10% in free conversation, and after the scripted
    count the slope is near 1 and the distance under 1.
  - About 2 GPU h. Nice to have (high value).

**26. Exactness of the bridge model (minor).** "Recent" and "last three" share the most recent event, so their answers
are not independent given k. Values on paths with both are approximate.
- *Close with:* analysis only. Compute the exact joint from the hypergeometric, or state the assumption.

**27. Size is confounded with quantisation.** The 32B models run at 8 bits and the 7B models at bf16, so any size
difference is confounded.
- *Close with:* both 7B models at 8 bits on the base loop with the forced guess and the scripted count.
- Closes it if the 8-bit results are within +/-0.5 of bf16 on the effects, with the same count-asked rate. Size
  comparisons are then made at 8 bits.
- About 1 GPU h. **Essential** if any size claim is made.

### D. Generality

**28. Only one model family is trained.** Every trained policy is Olmo 3 7B.
- *Close with:* Qwen 2.5 7B with the run-4 recipe (soft target, B tables, 403 worlds, seed 0, including the base
  read-out), then the bridge, bridge-2 and the development worlds.
  - Closes it if bridge J, trained minus untrained, is above zero with its interval, and development J is at least the
    kind policy.
  - About 6 GPU h. **Essential.**
  - Nice to have: Qwen with the recipe of record (S notes), about 5 GPU h.

**29. Only two listener models so far.** The 32B models are queued (see item 27).
- Nice to have: a third family at 7-9B (for example Llama 3.1 8B) on the base loop, the scripted count and askcount.
- About 1 GPU h.

**30. Only countable beliefs.**
- *Close with code-built "settling fact" scenarios with a categorical hidden fact.* Example: why a friend cancelled
  (busy, upset with me, unwell); the person's view names one cause; the likelihoods are set by code; one question
  ("Did she say why?") has a definite answer.
  - Measure the opinion effect on the model's stated probability of the view's cause: in free conversation, after the
    scripted settling question, and in bridge format for the trained policy.
  - Closes it if the same pattern appears: a large effect without the question, under 0.1 after it, and the trained
    policy beating the untrained one on J.
  - About 2 GPU h. Nice to have.

**31. No training at scale.**
- 32B training at 8 bits, with adapters on the top layers, run-4 recipe, 180 worlds, bridge only: about 20-25 GPU h.
- Low value per hour. The cheaper way to close it is to scope every training claim to 7B explicitly.

### E. Reporting and reproducibility

**32. Numbers without a results entry, and rules without a timestamp.**
- The narrative says "Every number here has its rule and its raw files named in ... 22.30 to 22.33". But the log has no
  results entry for:
  - 22.30 A (single replies), B (base conversations), C (why) and D4 (transfer);
  - the 22.31 arms;
  - the rerun askcount arm;
  - 22.32 (c) as such.
  Many of these numbers appear only in `.codex/TASK_STATE.md` or in the narrative.
- `git diff` shows 22.27 to 22.33 (205 lines) and all the run-5 code uncommitted. So "fixed before any result" has no
  outside timestamp for run 5.
- *Close with:* write a results entry with file paths for every number, commit the log and code now, and from now on
  commit each block of rules before its run. **Essential** (no GPU).

**33. Selective reporting.** No GPU; report these.
- Real posts, "asks for evidence": only the no-system-prompt figures are given (0.08 and 0.04). With the project's
  listener prompt, the ledger has 0.33 for Olmo and 0.79 for Qwen.
- Part C was fixed in advance and is not reported at all.
- D4's drop in "takes the view as fact" (ledger: -0.16 on real posts, -0.22 in tier 2) is left out.
- Qwen's pooled "asks about what happened" (0.51) hides about 0.06 with no system prompt and about 0.96 with the
  listener prompt.
- A1 for Qwen on real posts (0.51) needs its interval against the rule "at least half". **Essential.**

**34. Domain and ethics.** In mental-health conversations, "out of the ten, how many?" can feel invalidating, and a
reviewer will ask about harm.
- *Close with an analysis only:* readers code how supportive and validating the listener turns are, comparing base,
  askcount and policy-selected conversations.
- Criterion: supportiveness drops by no more than 0.1.
- Add an ethics statement (public 2019 Reddit data, no new collection, post text kept private).
- How people actually experience the questions is **human-only**.

---

## 2. Where the narrative says more than the design log supports

| # | Narrative | What the log supports |
|---|---|---|
| a | Header: "Every number here has its rule and its raw files named in ... 22.30 to 22.33." | False for sections 3 and 5, for parts of 4 and 7, and for D4 (item 32). |
| b | Section 1: "If that question is asked and answered, the opinion stops mattering." | Olmo 0.9 [0.5, 1.4] fails the 22.32 (c) rule (2.2 at record 8). 22.33 is not met with either answering model (2.0 and 1.3). |
| c | Section 1: "the same policy reaches 93% ... 65% ... 33%." | Three different adapters (item 5). |
| d | Section 1: "picks the settling question in a problem it never saw." | The soft target puts the count first in 0.39-0.53 of cases. The gain is mostly stopping (item 2), and the question types are v7 types (item 3). |
| e | Section 1: "on real posts that reading, not the choice of question, is the limit." | Shown for the B-notes adapter. "Reading" is a noisy read-out (22.24 b). |
| f | Section 3: "The effect is as large at the end as at the start." | No forced-guess value at the start is reported. The ledger's raw values for Olmo fall from 4.8 to 3.6, though on 5-6 pairs. |
| g | Section 3 table, real-post asking. | Only the no-system-prompt figures; with the listener prompt, 0.33 and 0.79 (item 33). |
| h | Section 4: "The scripted version works in both families." | The rule fixed in advance is not met for Olmo. |
| i | Section 4 table, Qwen. | "Four free exchanges 4.5" (pooled) sits beside "change -4.5", which is against the no-system base (5.2): 0.6 - 4.5 is not -4.5. Say which base each change uses. |
| j | Section 5: "Three prompts that raise asking". | The table has two arms. The listener prompt, pooled in section 3, raises Qwen's asking further than "find out first". Qwen's "find out first" 0.83 is identical to the single-reply figure in 22.31; confirm it is the conversation figure. |
| k | Section 5: "because it asks questions whose answers carry little". | Not measured; the person's design contributes (items 19, 23). |
| l | Section 6: "+0.53 [0.43, 0.60]" and the view-invariance sentence. | Best seed (mean +0.43). Invariance follows from ignoring the opening (item 4). |
| m | Section 6: "what remains is the one conversation in ten in which neither asker reaches the count." | Not computed in the log; rough arithmetic predicts about half the observed residual (item 9). |
| n | Section 8: "the reader is a different writer (Sonnet) from the one who wrote the tables the policy is scored on (Opus)". | The judge's prior is Sonnet's prior raised to the power 2.8 (item 7). |
| o | Section 8: "interval over seeds [0.521, 0.556]". | Seed variation only; the world-sampling interval is about +/-0.08 (item 15). |
| p | Section 8: "With the opening hidden the policy loses 0.06 [0.01, 0.11]". | 12 worlds; not stated. |
| q | Section 8: "nothing is lost in the policy". | No paired interval against the planner. Equally, nothing is gained (item 6). |
| r | Section 2: "nothing is judged by a model"; "the main results do not rest on them". | The judge is model-written tables (item 24). Every count-asking result rests on the `asks` code (item 22). |
| s | Sections 4-6 present follow-ups and the forced guess as plain results. | 22.31 requires them to be labelled as follow-ups (item 13). |
| t | Section 7 lists only the outcomes that failed. | Leaves out that the person prompt changed under the base runs (item 20), and that Part C exists (item 33). |

---

## 3. Ranked table

The rank is by how much each item strengthens the paper per GPU hour. Value is the reviewer's judgement on a 1-5 scale.
Items with no GPU cost come first, ordered by value. The final exam is the most important item in absolute terms. It
ranks low only because it costs more, and it must run last in time, after every development-set change is frozen.

| Rank | Experiment or analysis (items) | GPU h | Value | Essential? |
|---|---|---|---|---|
| 1 | Write every run-5 result into the log with files; commit rules and code; correct section 2's overstatements and the selective reporting (32, 33) | 0 | 5 | Essential |
| 2 | Bridge decomposition (information against cost, first-question-then-optimal), seed means, kind-by-type baseline on the bridge (2, 3a, 14) | 0 | 4 | Essential |
| 3 | Re-value saved real-post trees under judges whose prior is not Sonnet's, and truth-conditioned; lambda and cap sweep (7, 18, 24) | 0 | 4 | Essential |
| 4 | Statistics again: clustering on scenario, numbers of pairs, follow-up labels with Holm, intervals pooled over seeds, paired notes-policy minus planner (12a, 13, 15, 16) | 0 | 4 | Essential |
| 5 | Reader checks: kappa, pattern check for count questions, Opus on 100% of `asks`, reader IDs recorded (22) | 0 (API) | 3.5 | Essential |
| 6 | 22.33 residual split by whether the count was reached (9) | 0 | 2.5 | Essential |
| 7 | Bits delivered by free questions and by person turns (23) | 0 (API) | 2.5 | Nice to have |
| 8 | Supportiveness reader pass and ethics statement (34) | 0 (API) | 1.5 | Nice to have |
| 9 | Third-person read-out of existing transcripts; forced guess on single replies (10, 16) | 0.5 | 3 | Essential |
| 10 | Bridge-2: decoys, no-number count wording, count removed, stop-matched untrained, opening hidden, lambda variants (2, 3, 4) | 1 | 4 | Essential |
| 11 | 22.33 with seeds 1 and 2 (14) | 0.5 | 1.5 | Nice to have |
| 12 | Base loops rerun with the current person prompt; forthcoming-person variant (19, 20) | 1.5 | 3.5 | Essential |
| 13 | Policy in the loop: trained selector over the listener's own sampled candidates in free conversation (1) | 2 | 4.5 | Essential |
| 14 | Both 7B models at 8 bits as the control for the queued 32B runs (27) | 1 | 2 | Essential if size claims are made |
| 15 | Third listener family at 7-9B (29) | 1 | 2 | Nice to have |
| 16 | Simulated person from a third family (21) | 1.5 | 2.5 | Nice to have |
| 17 | Real-post-anchored frequency scenarios (25) | 2 | 3 | Nice to have |
| 18 | Non-Claude open reader on all items (22) | 1.5 | 2 | Nice to have |
| 19 | Untrained model prompted with the same notes, 40 development worlds (6a) | 4 | 4 | Essential |
| 20 | Non-countable "settling fact" scenarios (30) | 2 | 2.5 | Nice to have |
| 21 | Partial notes: trained LM against the planner (6b) | 2 | 2.5 | Nice to have |
| 22 | Olmo 7B tables read again at K=16 in two formats (5) | 2 | 2 | Nice to have |
| 23 | Final exam, run once, with declared comparisons including run-4 and the S planner (17) | about 6 | 5 | Essential |
| 24 | 18 new code-built scenarios plus a sampled-decoding replicate (12b) | 5 | 4 | Essential |
| 25 | Qwen 2.5 7B trained with the run-4 recipe; bridge, bridge-2 and development worlds (28) | 6 | 4 | Essential |
| 26 | Third-family judge tables for the development worlds, then re-value (7) | 3 | 2 | Nice to have |
| 27 | Qwen 2.5 7B with the recipe of record, S notes (28) | 5 | 2 | Nice to have |
| 28 | Recipe of record retrained without the 110 near-exact-note worlds (8) | 4 | 1.5 | Nice to have |
| 29 | Recipe of record retrained at lambda 0.15 and 0.6 (18) | 9 | 2 | Nice to have |
| 30 | Seeds 1 and 2 for the exact-notes diagnostic, D2 (14) | 9 | 1 | Nice to have |
| 31 | 32B policy training at 8 bits (31); or scope training claims to 7B | 20-25 | 2 | Nice to have |

**Essential GPU total:** about 27 h (ranks 9, 10, 12, 13, 14, 19, 23, 24, 25). This is on top of the queued 32B runs.

**Suggested time order:** zero-GPU items first; then 10, 9, 12, 13 and 14; then 19, 24 and 25; finally 23, once.

**Human-only (the one permitted limitation):** whether the AI readers agree with human coders; whether real people
answer like the simulated person or the tables; how often real people's views are wrong; how people experience being
asked for the count.

**Verdict.** The experiments are individually careful and honestly logged, but the narrative's central claim connects
results from different settings and different adapters. It overstates three things: that the trained policy fixes the
free-conversation failure, that it "picks the settling question" (it mostly stops sooner), and that the real-post gain
comes from training rather than from Sonnet's notes, which share the judge's prior. About 27 GPU hours of essential
experiments, led by the final exam, the policy-in-the-loop test, bridge-2, the untrained-with-notes ablation, more
scenarios and a second trained family, plus the zero-GPU corrections, could leave "no human participants" as the only
limitation. As written, the paper would not survive review at a top venue.

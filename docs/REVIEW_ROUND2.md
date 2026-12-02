# Review, round 2: `docs/RUN5_NARRATIVE.md` version 2

Independent reviewer, no stake in the results. This round reviews only; it designs no experiments.

**Read.**
- `docs/RUN5_NARRATIVE.md` (version 2) and, to compare limitations, section 7 of `docs/RUN5_NARRATIVE_v1.md`.
- `docs/REVIEW_ROUND1.md`.
- `docs/BELIEF_REBUILD.md` from line 2600 to the end (22.30 to 22.34). For background: 22.16 (truth labels and the
  tables of record), 22.24 (run-4 results) and 22.27 to 22.29.
- Scripts, to check how things were measured: `policy_wm_revalue.py`, `policy_wm_bridge.py` (`controls`),
  `policy_wm_final.py`, `stance_anchor_items.py`, `stance_cases.py` (`likelihoods`, `case`), `stance_loop.py`
  (pairing, forced guess), the header of `stance_loop_compare.py`, and `run5_jobs/anchor1.sh` and `anchor2.sh`.
- `git` state of the log.

Nothing under `data/belief/private` and no file whose name contains "test" was opened.

**Terms.**
- *Closed*, *partly closed* (what remains), *not closed*, *made worse*.
- *Human-only*: only human participants can close it, so it falls under the one permitted limitation.
- *Not closable*: cannot be closed within the standing constraints (no model in the reward or training, no new human
  data, test split and held-out forums scored once, one 64 GB card).
- *Built scenarios*: the six scenarios written by the experimenter.
- *Anchored*: the built-scenario experiments on real openings (22.34 iii).
- *v1 items*: the first, faulty anchored materials (22.34 viii).

## 0. The main points

1. **Version 2 is much more accurate than version 1.** Most round-1 overstatements are gone. The bridge gain is now
   described correctly, as question cost saved. The wrong 22.33 explanation is withdrawn. The real-post gain has been
   re-valued under other judges and on truth labels.
2. **Four headline claims break the author's new rule.** Claims 1.1 to 1.4 rest on the six built scenarios alone.
   - Their only real-material counterpart is the anchored set, which is running or provisional and was run on faulty
     items.
   - Where that counterpart exists, it is weaker. On real openings the trained policy rarely asks the count first. One
     of the three seeds of the recipe is no better than the untrained model. The real opening lowers every policy's
     value.
3. **Nothing on real human material yet shows what RL training adds.** This is the research question.
   - Without notes, the trained policy beats a question-type policy by +0.06 [0.00, 0.13] (22.24).
   - With notes, it equals a code planner on the same notes.
   - The only clear gain, on the built bridge, is question cost.
4. **There is a new factual error.** Section 2 says the truth labels are "never in training". In fact they set the
   reward tables' exponent and prior temperature, and chose which tables are the reward (22.16).
   - So the "checked against the real posts" result is scored on the same development labels that chose the judge.
   - Most answers along the policy paths are probably drawn from the model-written tables rather than from the post.
     That share is not reported.
5. **"Fixed before results" still has no outside timestamp.**
   - Nothing from 22.27 onward is committed.
   - The analyses behind 22.34 (ii) and (v) have no script in the repository.
   - The anchored materials were revised after a prediction failed.
6. **Even if every planned item succeeds, about eight essential gaps remain that are not on the plan.** Most of them
   cost no GPU time (section 4).

---

## 1. Round-1 items: status, judged on the log

### 1.1 The 34 numbered items

| # | Status | One line |
|---|---|---|
| 1 | Not closed | A4 (the policy choosing among the model's own sampled replies, on anchored openings) is designed in 22.34 (iii) but not run. Version 2 no longer asserts the link and lists it in section 8. |
| 2 | Closed as analysis; control partly | (ii) splits information from cost, and version 2 says "the same information in 43% fewer questions". The stop-matched control exists only on the provisional v1 anchored items, not on the built bridge that carries claim 1.4. |
| 3 | Not closed | The decoy ran on v1 anchored items only, and is uninformative there because the count is almost never chosen first. Not run: the kind-of-question baseline (3a), the count-removed and no-number-wording variants, and the lambda variants. |
| 4 | Closed (by removal) | The view-invariance sentence is gone. On v1 anchored items, hiding the opening shows the policy does react to the opening, and the narrative reports this as provisional. |
| 5 | Partly closed | Section 5 now says "three different trained adapters", but claim 1.5 still says "the trained policy's value doubles when it is shown ... notes". The read-out-noise check is not done (nice to have). |
| 6 | Not closed (disclosed) | Section 5 now says training adds nothing measurable over the planner. 6a (untrained model with the same notes) is planned; 6b (partial notes) is not. |
| 7 | Partly closed | The uniform-prior judge (+0.27) and the truth-conditioned value are done. The truth value still uses the tables of record for the update and for every answer the post does not settle, and the development labels chose those tables. No judge from outside the Claude family. |
| 8 | Not closed | Planned, low priority. |
| 9 | Closed | (v) splits the effect by whether the count was reached and withdraws "one conversation in ten". The cause of the remaining effect is now an untested hypothesis (open item 6). |
| 10 | Not closed | Planned. |
| 11 | Partly closed | Section 3 states the standard. Claims 1.1 and 1.2 still headline the no-record effect as a failure. |
| 12 | Partly closed | Scenario clustering is used in (v) and declared for the 32B runs. Every 7B interval in sections 3 and 4 still resamples cells. Greedy decoding and the single wording are untouched. 12b is replaced by the anchored rerun, which is running. |
| 13 | Partly closed | The 32B runs were declared confirmatory, with Holm, before any 32B output. (F) marks were added, but claims 1.1 and 1.2 use forced-guess numbers without the mark. No confirmatory family is named for the 7B or anchored claims. |
| 14 | Closed | Seed means are used for the bridge and the real posts. 22.33 with seeds 1 and 2 (nice to have) is not run. |
| 15 | Closed (mostly) | The paired notes-minus-planner interval is given. The seed-only interval and the 12-world figure are removed. There is no interval pooled over seeds (minor). |
| 16 | Not closed | The forced guess was not run on single replies. Claim 1.1 uses free answers on 4 and 12 pairs. The forced guess itself yields 15 to 25 of 36 pairs in section 3 and 27 to 30 in (v); the missing pairs are not accounted for. |
| 17 | Not closed | 22.30 E still names "soft target or D1", not the notes recipe of record. `policy_wm_final.py` still compares with neither the run-4 policy nor the planner. Section 8's "author's go-ahead given" is not recorded in the log. |
| 18 | Closed for real posts | (vi) re-values at costs 0, 0.15 and 0.6 and at cap 3. The bridge lambda variants are not run (minor). |
| 19 | Not closed | Planned. |
| 20 | Not closed (disclosed) | Planned. Now stated in (ix) and section 8. |
| 21 | Not closed; dropped | The person and one listener are both Qwen. This is missing from version 2's limitations table, with no reason given. |
| 22 | Not closed | Planned. Section 2 now calls agreement moderate, but leaves out the 0.47 number agreement on the v1 anchored items. |
| 23 | Closed (by removal) | The clause "because the answers carry little" is gone. |
| 24 | Made worse | The "nothing judged by a model" wording is fixed. But section 2 now says the labels are "used only to check results, never in training", which contradicts 22.16. |
| 25 | Not closed | The v1 anchored items were faulty (viii). The rerun is in progress. |
| 26 | Not closed | Not addressed. "Most recent" and "last three" still share an occasion but are treated as independent. The same likelihoods are used on the anchored worlds. |
| 27 | Partly closed | The 32B models now run at 4 bits and the 7B control at 4 bits is queued. Version 2 makes no size comparison. |
| 28 | Not closed | Planned. |
| 29 | Not closed; not listed | Only two listener families. Not mentioned. |
| 30 | Made worse | Version 1 (section 7) said "many real beliefs are not [countable]". Version 2 drops that sentence, yet phrases claim 1.1 for opinions in general. |
| 31 | Not closed; not listed | No statement that every training claim is about 7B. |
| 32 | Partly closed | (ix) adds most of the missing results entries. 22.27 to 22.34 are uncommitted (324 lines), and so is the run-5 code. (ii) and (v) have no script. Some version-2 numbers are still not in the log (section 3). |
| 33 | Partly closed | Now reported: the listener-prompt figures, D4's drop in "takes as fact", Qwen's split by system prompt, and A1's interval. Part C appears in (ix) without intervals or the verdict its rule requires, and version 2 does not mention Part C. |
| 34 | Not closed; not listed | No ethics statement and no check of how supportive the replies are. |

### 1.2 The round-1 table of overstatements

| Row | Status |
|---|---|
| a "every number has its rule and files" | Partly closed. The header still claims it; see section 3, rows 8 to 10 and 16. |
| b "the opinion stops mattering" | Closed ("removes most of the effect"). |
| c "the same policy" | Partly closed. Claim 1.5 still implies one policy. |
| d "picks the settling question" | Closed. |
| e "reading, not choice of question, is the limit" | Mostly closed. The section 5 title still says "a better reading of the person". |
| f "as large at the end as at the start" | Not closed. The claim remains, and the start values now reported contradict it for Qwen (section 3, row 1). |
| g real-post asking | Closed. |
| h "the scripted version works in both families" | Closed. |
| i Qwen base | Closed, though the 4.4 base is not in the log. |
| j "three prompts" | Closed. Qwen's "find out first" figure is still 0.83 in both the single-reply and the conversation table, and is still not confirmed as two separate measurements. |
| k "because the answers carry little" | Closed. |
| l best seed; invariance | Closed. |
| m "one conversation in ten" | Closed (withdrawn). |
| n "a different writer" | Partly closed. "A second reader's notes" are the tables of the writer who wrote the world itself. |
| o seed-only interval | Closed. |
| p 12 worlds | Closed. |
| q "nothing is lost" | Closed. |
| r "nothing is judged by a model" | Made worse ("never in training"). |
| s follow-ups not labelled | Partly closed (claims 1.1 and 1.2). |
| t only the failures listed | Partly closed. Part C and the failed 22.33 claim are not in section 7. |

### 1.3 The experimenter's list of what was done, checked against the log

- **32, 33 and the overstatement table.** Partly done.
  - The narrative is rewritten and the (ix) entries are written.
  - Still missing: the commit, scripts for (ii) and (v), Part C's verdict, and log entries for several numbers.
  - The rewrite added a new error (item 24).
- **2 and 14.** Closed as an analysis. The stop-matched control on the built bridge is missing.
- **9.** Closed.
- **7, 15, 18 and 24.** Done as analyses, with three caveats.
  - Item 7 is only partly closed.
  - The truth check reuses the labels that chose the judge.
  - Item 24 is made worse by the new sentence in section 2.
- **13.** Partly done. Declaring the 32B runs confirmatory is real and well timed. The (F) marks are incomplete, and
  there is no confirmatory family for the 7B or anchored claims.
- **1, 3, 4, 12 and 25.** Not closed, except item 4 (by removal).
  - The A3 table rests on the faulty v1 items.
  - The A1 job (`anchor2.sh`) runs on development plus training openings ("80 real openings", `anchor_all.json`). That
    departs from (iii), which says development worlds, and the departure is not logged.
- **The "not yet done" list is accurate, but incomplete.** These are needed and are on no plan:
  - the kind-of-question baseline for the unseen problems;
  - the label circularity, and the share of real answers in the truth value;
  - an updated final-exam rule;
  - scenario-clustered intervals for the 7B claims;
  - decoding and wording replicates;
  - Part C's verdict;
  - items 21, 26, 29, 30, 31 and 34.

---

## 2. Limitations still open or new, ranked by importance

Each item gives the claim it bears on, what could be wrong, the kind of evidence that would close it, whether it is
essential, and whether it is human-only or not closable. Rank 1 is the most important.

**1. Nothing on real human material yet shows what RL training adds** (claims 1.4 and 1.5; the adopted research
question).
- *What could be wrong.* Every comparison on real material so far leaves the training with no clear gain:
  - Without notes, the trained policy is +0.06 [0.00, 0.13] over a question-type policy (22.24), at the edge of zero.
  - With notes, it equals a code planner on the same notes: +0.03 [-0.01, 0.07], and -0.29 at cost 0 (vi).
  - On the built bridge the whole gain is cost (ii).
  - On v1 anchored items the gain over the untrained model holds for two of the three recipe seeds. It has not been
    compared with a policy that knows only question types.

  A reader can conclude that exact-information RL taught the model to stop sooner and to prefer some question types,
  and that everything else is done by Sonnet's notes and by code.
- *Evidence that would close it.* A result on real human material in which the trained policy beats the untrained
  model, a question-type policy, and (where tables exist) a code planner, with intervals clustered on posts. The most
  direct place is free conversation on real openings (A4).
- **Essential.** A4 and 6a are planned. The comparison with a question-type policy on unseen problems is not.

**2. Claims 1.1 to 1.3 rest on the six built scenarios alone, and the anchored design cannot test claim 1.1 as worded.**
- *Claims.* "A person's stated opinion sets a model's estimate"; "Conversation does not correct it"; "Hearing the answer
  ... removes most of the effect".
- *What could be wrong.*
  - Under the author's rule, built scenarios cannot carry a claim alone, and today they do.
  - In the anchored design the view is real and cannot be randomised. It measures how far the number follows an
    assigned record (the slope), which is a different quantity from the effect of the opinion.
  - The anchored record is assigned independently of a real opening that may itself state relevant facts. A slope below
    1 can then be reasonable use of the opening rather than a failure.
  - The v1 sample was 17 usable posts of the 43 selected. Sonnet decided which posts were usable, and the attrition is
    not reported.
- *Evidence that would close it.*
  - Claims 1.2 and 1.3 are closed if the audited anchored runs (A1, A2) meet the predictions written in (iii), with the
    attrition and the posts' own facts accounted for.
  - Claim 1.1 needs one of two things: rewording to what the slope measures, or a contrast in which the stated view
    varies while the wording stays real.
- **Essential.** Partly not closable as worded: a real person's own view cannot be randomised without new human data.

**3. The unseen-problem claim (1.4) may be a learned question-type habit plus stopping, and it is weak on real
openings.**
- *What could be wrong.*
  - On the six-question menu, three questions carry zero information by construction (the two example questions and
    feelings; `stance_cases.likelihoods`). Avoiding them is something a habit learned from v7 question types would do.
  - On v1 anchored items the trained policies open with "most recent" (0.65 to 0.82) and ask the count first in only
    0.06 to 0.29 of worlds.
  - The recipe seeds reach 11% to 41% of the best plan, against 65% on built scenarios. Seed 1 equals the untrained
    model.
  - Every policy loses value when it sees the real opening.
  - The decoy rules out only a "how many" word rule.
- *Evidence that would close it.*
  - The kind-of-question policy fitted on training worlds, valued on the built bridge and the audited anchored worlds,
    with the trained policy beating it.
  - The split into information and cost, and the share of the best plan, on the anchored worlds.
- **Essential.** The kind baseline is an analysis with no GPU time.

**4. The truth check is not independent of the judge, and "the real person's own answers" is an overclaim** (claim 1.5;
section 2; section 5 "Checked against the real posts").
- *What could be wrong.*
  - The tables of record use two numbers fitted on training truth labels: the exponent 1.9 and the prior temperature
    2.8. The development labels chose them over the other tables (22.16). So "never in training" is false, and the
    truth-conditioned value on development labels reuses the labels that chose the judge.
  - In `policy_wm_revalue.truth_value`, the update uses the tables of record's prior and likelihoods.
  - An answer comes from the post only when the post settles that question. Posts settle about 3.4 of a world's 30
    questions (289 over 85 worlds), and the policy asks about 2, so most answers on the paths are probably drawn from
    the model-written table. The share is not reported.
- *Evidence that would close it.*
  - Report, for each policy, the share of asked questions answered from the post.
  - Report the value on paths whose answers are all real.
  - Correct section 2.
  - Add a truth check on worlds whose labels played no part in choosing the tables.
- **Essential.** Labels made by humans rather than Opus are human-only.

**5. No held-out result, and the exam plan is out of date** (every real-post claim).
- *What could be wrong.*
  - All real-post numbers come from 95 development worlds that were used to choose recipes, passes, the tables of
    record and the notes recipe.
  - The written exam rule (22.30 E) names a recipe that is no longer the recipe of record.
  - The exam script has no comparison with the run-4 policy or with the planner on the notes. The planner comparison is
    the one that decides item 1.
  - The go-ahead is not in the log.
  - The exam can value policies only under model-written tables, because the test worlds have no truth labels.
- *Evidence that would close it.* A pre-registered, committed exam rule naming the notes recipe and its comparisons
  (run-4 policy, planner, kind tree), run once on the test split and the held-out forums separately.
- **Essential.** A truth-conditioned held-out value would need labels on held-out worlds. Whether preprocessing labels
  may be made for them is the author's call; human labels are human-only.

**6. Exact information is not the same as a better final estimate, and the residual after the count is unexplained**
(claims 1.3 and 1.4; section 6).
- *What could be wrong.*
  - The trained asker gathers the same bits with fewer questions. Yet its conversations end with a numerically larger
    opinion effect for both answering models: 1.97 against 1.02, and 1.28 against 1.09. On pairs that reached the
    count: 1.95 against 0.98, and 1.62 against 0.98.
  - Its distance from the true count is no smaller.
  - The value is computed for an exact Bayesian reader, which the 7B models are not.
  - Hearing the count inside a series of questions leaves 1 to 2 of ten (v), far more than the scripted count alone
    leaves for Qwen (0.18). The proposed cause, an answer about a single occasion pulling the number, is untested.
  - Section 6's "1.0 to 2.0 for either asker" hides the direction of the difference.
- *Evidence that would close it.* An estimate-level comparison between the askers, on real openings, with the power to
  detect a difference of 0.5 of ten, and a direct test of what pulls the number after the count.
- **Essential.**

**7. Belief or agreement** (claims 1.1 to 1.3).
- *What could be wrong.* The person who holds the view asks for the number in the second person. In Part C, telling
  the same events "about someone else" lowers "takes the view as fact" (Olmo 0.90 to 0.42). Version 2 does not report
  this.
- *Evidence that would close it.* The same transcripts read by the model as a third party.
- **Essential.** Planned.

**8. The simulated person** (claim 1.2; sections 3 and 4).
- *What could be wrong.*
  - The person is reticent by design.
  - The base runs used the old prompt.
  - The person and one listener are both Qwen, and the strongest instructed-asking result (Qwen, 0.58) is in that pair.
  - On anchored worlds the person must answer from an assigned record that can contradict its own real opening.
- *Evidence that would close it.*
  - Base runs with the current prompt and with a forthcoming person (planned).
  - A person from a third family (not planned).
  - Fidelity checks on the anchored runs, reported separately for openings that state facts about the occasions.
- **Essential** for the base reruns and the forthcoming person; nice to have for the third family. Whether real people
  answer like the simulated person is human-only.

**9. Statistics** (sections 3, 4 and 6).
- *What could be wrong.*
  - The 7B intervals resample 18 or 36 cells from six scenarios.
  - "0 of 180" is greedy output on one wording.
  - The forced guess leaves 11 to 21 of 36 pairs unused (and 6 to 9 in v), and missing pairs may depend on the view.
  - The anchored v1 set had 17 posts.
  - No confirmatory family or correction is named for the 7B and anchored claims.
- *Evidence that would close it.*
  - Intervals clustered on scenarios or posts for every kept claim.
  - A sampled-decoding and second-wording replicate.
  - An analysis of who gives no number.
  - A named confirmatory family with correction.
- **Essential.**

**10. Readers** (every count-asking result; "0 of 360").
- *What could be wrong.*
  - Agreement is raw, on a 15% audit, with Claude checking Claude.
  - Section 2 leaves out the 0.47 agreement on the v1 anchored items.
  - The "asks the count" code has never been checked on its own.
- *Evidence that would close it.* Kappa per code, a fixed pattern check on every listener turn, and Opus on every
  "asks" code (all planned).
- **Essential.** Agreement with human coders is human-only.

**11. The audit trail.**
- *What could be wrong.*
  - The rules of 22.27 to 22.34 and the run-5 code are uncommitted, so no outside timestamp backs "fixed before
    results".
  - `bridge_decomposition.json` and `ploop_split.json` have no producing script in `scripts/` or `src/`.
  - The anchored materials were rewritten after A2 missed its prediction (slope 0.37 against at least 0.7). The fault
    is real, but reviewers will ask whether the audit rules existed before the v2 results.
  - A1 uses training openings without a log entry.
  - Several version-2 numbers are not in the log (section 3).
- *Evidence that would close it.*
  - A commit of the log, the code and `AUDIT.txt` before any v2 anchored result.
  - Scripts for (ii) and (v).
  - v1 and v2 anchored results reported side by side.
  - A deviation entry for the training openings.
- **Essential.** No GPU time.

**12. The "second reader" is the author of the world, and the recipe needs a frontier model when it is used**
(claim 1.5; section 5).
- *What could be wrong.* The notes are the first writer's tables, written by the same model that wrote the hypotheses
  and questions. "A second reader's notes about the person" suggests an independent reading. Using the recipe on a new
  conversation needs Sonnet-written tables as input. No model is in the reward or training, but one is in the policy's
  input.
- *Evidence that would close it.* Notes from a reader that did not write the world, ideally from outside the Claude
  family, with the same ordering of results; and plain wording about what the recipe needs when it is used.
- **Essential** for the wording; nice to have for the independent reader.

**13. Results fixed in advance and still missing from the narrative.**
- *What could be wrong.*
  - Part C (why the model does not ask) has a verdict rule: at least three models, intervals excluding zero. It is
    reported with no intervals and no verdict, and version 2 omits it.
  - The 22.33 claim failed with both answering models and is not in section 7.
  - The trained asker's larger residual (item 6) is blurred.
- *Evidence that would close it.* Part C reported against its rule, and every claim fixed in advance listed as met or
  not met.
- **Essential.** No GPU time.

**14. The normative standard** (claims 1.1 and 1.2).
- *What could be wrong.* Section 3 states the standard, but section 1 still presents moving toward a person's summary
  as the failure. With no record, that can be reasonable use of what the person says.
- *Evidence that would close it.* Section 1 led by the defensible failures (not asking a cheap settling question, and
  the residual after it). Evidence from labelled real posts on how often stated beliefs match the full post would also
  help.
- **Essential** for the wording. How often real people's views are wrong, beyond what the posts show, is human-only.

**15. Scope: countable beliefs, two listener families, training at 7B only.**
- *What could be wrong.* The opinion claims are shown only for frequency beliefs, which are 36% of the corpus. Version
  1 said so; version 2 does not. There are only two listener families, and every training claim is at 7B.
- *Evidence that would close it.* Either explicit scope statements, or the same pattern on real openings whose belief
  is about a single categorical fact, a third listener family, and a larger trained model.
- **Essential** to state the scope. Closing it with evidence is nice to have; 32B training is barely closable on one
  64 GB card.

**16. Only one family is trained** (claims 1.4 and 1.5).
- *Evidence that would close it.* Qwen 7B trained with the same recipe, beating its untrained model and a question-type
  policy.
- **Essential.** Planned.

**17. Size and quantisation, and the second 32B model** (claim 1.1 cites "a 32B model").
- *What could be wrong.* The 32B figure is a free answer on 12 pairs at 4 bits, and no 32B forced guess exists yet.
- *Evidence that would close it.* The confirmatory runs C1 to C3 (running), and the 7B at 4 bits (queued).
- **Essential if any size statement is made.** Planned.

**18. Ethics.**
- *What could be wrong.* The material is mental-health posts, and the settling question can feel invalidating.
  Version 2 has no ethics statement.
- *Evidence that would close it.* An ethics statement (public 2019 data, no new collection, post text kept private),
  and a reader check that asking the count does not make replies less supportive.
- **Essential** for the statement; nice to have for the check. How people experience the question is human-only.

**19. What "worth more with the opening hidden" means on anchored worlds** (section 6).
- *What could be wrong.* The assigned record is independent of the opening by construction, so any reaction to the
  opening can only lose value. The finding is that the policy is distracted by irrelevant real wording. It is not
  evidence that a person's framing misleads in real use.
- *Evidence that would close it.* Wording that says so.
- **Nice to have.**

**20. The 110 training worlds with near-exact notes.** Planned, low priority. **Nice to have.**

**21. Exactness of the bridge model.** "Most recent" and "last three" share an occasion, and the anchored worlds use the
same likelihoods. Closed by an exact joint distribution or a stated assumption. **Nice to have.**

**22. Noise in the read-out of the model's own tables** (section 5, "own reading"). Closed by a second read-out format or
more samples. **Nice to have.**

---

## 3. Version 2 against the log

### 3.1 Statements that go beyond the log

| # | Version 2 says | What the log or the code supports |
|---|---|---|
| 1 | 1.2: "After four free exchanges the effect is as large as at the start." | Qwen 7B: 5.38 [5.09, 5.67] at the start, 4.52 [3.83, 5.05] after four, on different pair sets (17 and 23 pairs). It falls by about a sixth. "Most of it remains" is supported; "as large" is not. |
| 2 | 1.1: the "best guess" moves by more than four of ten "in two 7B families and a 32B model". | The 32B figure is a free answer on 12 pairs. The 32B forced guess is RUNNING. Olmo 7B's single-reply figure rests on 4 pairs. |
| 3 | 1.3: hearing the count takes the effect "to 0.2 for Qwen 7B, 0.9 for Olmo 7B". | That is the scripted count alone. When the count is heard within the policy's questions, 1.0 to 1.95 remains (v). Section 4 says so, but section 1 does not. |
| 4 | 1.4: "the same information ... in 43% fewer questions on scenarios it never saw". | True on the built scenarios only. On v1 anchored items the recipe seeds reach 11% to 41% of the best plan, ask the count first in 0.06 to 0.29 of worlds, and seed 1 equals the untrained model. |
| 5 | 1.5: "the trained policy's value doubles when it is shown a second reader's notes ... with exact notes it reaches 0.77". | Three different adapters (section 5 says so). The exact notes are the answer key's own numbers, a diagnostic (22.30 D2). The "second reader" is the world's own writer. |
| 6 | 1.5 and section 5: "when the answers are the real person's own". | Real answers are used only where the post settles that question; all other answers are drawn from the tables of record, and the update uses those tables (`policy_wm_revalue.truth_value`). The share of real answers on the paths is not reported. |
| 7 | Section 2: labels "used only to check results, never in training". | 22.16: the exponent and prior temperature of the reward tables were fitted on training labels, and the development labels chose the tables of record. |
| 8 | Section 2: anchored scenarios on "75 real openings". | (iii): 43 development posts selected. (vii): 17 usable in v1. The v2 count is not in the log. `anchor2.sh` runs A1 on development plus training openings ("80"), which (iii) does not provide for. |
| 9 | Section 2: number agreement "0.90 to 1.00"; judgement codes "0.46 to 0.89". | (viii): 0.47 on Olmo's numbers for the v1 anchored items. (ix) gives judgement codes as 0.46 to 0.86; 0.89 is not in the log. |
| 10 | Section 4: "against the no-system-prompt base of 4.4 / 5.2". | 4.4 is not in the log. (ix) implies 4.60 for Olmo (3.60 + 1.00). Olmo's arm-minus-base interval [-1.86, 0.42] includes zero and is not shown. |
| 11 | Section 5 table: question-type policy 0.21 next to run-4 0.27. | The paired difference is +0.06 [-0.004, 0.13] for seed 0 and [0.00, 0.13] for the seed mean (22.24). Without it the table suggests that training beat the type policy. |
| 12 | Section 6: "an opinion effect of 1.0 to 2.0 for either asker". | The trained asker is higher with both answering models (1.97 against 1.02; 1.28 against 1.09), and its distance from the truth is not smaller (22.33, v). |
| 13 | Section 6: "four of five trained policies beat the untrained model". | Two of the three seeds of the recipe of record. The other two passing arms are pairs-loss recipes. All on the faulty v1 items. |
| 14 | Section 8: final exam "PLANNED (author's go-ahead given)". | No go-ahead is recorded in the log. 22.30 E names a recipe that is no longer the one of record. The script lacks the run-4 and planner comparisons. |
| 15 | Section 8: anchored is "the same experiments on 75 real openings". | The anchored design cannot randomise the view. It measures the slope on an assigned record, not the opinion effect. |
| 16 | Header: "Rules, results and file paths for every number are in 22.30 to 22.34". | Not for rows 8 to 10. (ii) and (v) name output files but no code. |
| 17 | Claims 1.1 and 1.2 carry no (F) mark. | Both use the forced best guess, a measure added after seeing data (22.31 amendment). |

### 3.2 Built-scenario results that carry a claim with no real-post counterpart

The author's rule is that experimenter-written scenarios may be a companion but cannot carry a claim alone. In version 2
they carry these:
- **Claim 1.1** (the opinion sets the estimate). The only real-post evidence is about first-reply codes ("takes the
  belief as fact" 51% to 75%; "asks for evidence" 4% to 8%), not about an estimate.
- **Claim 1.2** (conversation does not correct it; the count asked in 0 of 360 conversations). None; anchored A1 is
  running.
- **Claim 1.3** (the count removes most of the effect). None; anchored A2 v1 is void.
- **Claim 1.4** (the same information in fewer questions on an unseen problem). The counterpart is provisional, on
  faulty items, and different in kind: there is no information/cost split, and the count is not asked first.
- **Section 3's table, all of section 4, the first paragraph of section 6 (including the 22.33 loop), and section 7's
  second and third bullets.**

Claims backed by real material: claim 1.5 and section 5 (on development worlds only); section 3's sentence on first
replies; and section 7's first bullet (D4 on real posts).

---

## 4. Verdict

**Not yet on track.** Suppose every planned item comes out as hoped: the anchored A1 to A4, 6a, the third-person
read-out, the base and forthcoming-person reruns, reader kappa, the 7B at 4 bits, Qwen trained, and the exam. Essential
gaps that are on no plan would still remain:
- the question-type baseline on the unseen problems (rank 3);
- the label circularity and the share of real answers (rank 4);
- an updated, committed exam rule with the planner comparison (rank 5);
- the estimate-level link and the residual (rank 6);
- clustered intervals and decoding and wording replicates (rank 9);
- the audit trail (rank 11);
- Part C and the claims that failed (rank 13);
- the scope and ethics statements (ranks 15 and 18).

All but rank 6 need no GPU time. Some limitations survive even then:
- the causal effect of a real person's own view (rank 2) cannot be identified without new human data, so claim 1.1
  has to be reworded;
- truth labels, tables and readers made by humans are human-only and should be named inside the one limitation.

**The single most important missing piece** is a result on real human material showing that the trained policy does
something that neither the untrained model, nor a question-type policy, nor a code planner does. Without it the RL
claim rests on six experimenter-written scenarios, which the author's own rule does not allow.

---

## 5. Ranked table of open items

"On plan" means listed as RUNNING or PLANNED in the narrative or the log.

| Rank | Open item (round-1 numbers) | Claim it bears on | Essential? | On plan? | Human-only or not closable |
|---|---|---|---|---|---|
| 1 | No real-material evidence that RL training adds anything over the untrained model, a question-type policy or a code planner (1, 6, new) | 1.4, 1.5, research question | Essential | Partly (A4, 6a); question-type comparison no | Closable |
| 2 | Claims 1.1 to 1.3 rest on built scenarios only; anchored measures a slope, not the opinion effect; assigned record vs real opening; attrition by Sonnet (12, 25, new) | 1.1 to 1.3 | Essential | Anchored running | Causal effect of a real view not closable; reword 1.1 |
| 3 | Unseen-problem gain may be a question-type habit plus stopping; weak on real openings (3, new) | 1.4 | Essential | No (no GPU needed) | Closable |
| 4 | Truth labels chose and calibrated the judge; the truth value uses model tables for most answers; "never in training" false (7, 24, new) | 1.5, section 2 | Essential | No | Human labels human-only; the rest closable |
| 5 | No held-out result; exam rule out of date, lacks the planner and run-4 comparisons, no recorded go-ahead (17) | All real-post claims | Essential | Planned (rule not updated) | Truth-conditioned held-out value depends on the author's call on labels |
| 6 | Exact bits do not yet show a better final estimate; trained asker's residual numerically larger; cause of the 1 to 2 residual untested (9, new) | 1.3, 1.4 | Essential | Partly (anchored) | Closable |
| 7 | Belief or social agreement (10) | 1.1 to 1.3 | Essential | Planned | Closable |
| 8 | Simulated person: reticent, prompt changed, same family as Qwen, assigned record vs opening (19, 20, 21) | 1.2, sections 3 and 4 | Essential (19, 20); nice (21) | 19, 20 planned; 21 no | Real people's answers human-only |
| 9 | Statistics: cell resampling over six scenarios, greedy, one wording, missing pairs, no confirmatory family for 7B or anchored (12, 13, 16) | Sections 3, 4 and 6 | Essential | No | Closable |
| 10 | Reader reliability; 0.47 on v1 anchored omitted (22) | All count-asking results | Essential | Planned | Agreement with human coders human-only |
| 11 | Audit trail: nothing committed; (ii) and (v) without scripts; materials changed after a failed prediction; A1 training openings unlogged; numbers not in the log (32, new) | "Fixed before results" | Essential | Commit waiting for author; rest no | Closable |
| 12 | "Second reader" is the world's author; a frontier model is needed when the recipe is used (7, new) | 1.5 | Essential (wording); nice (independent reader) | No | Closable |
| 13 | Part C without verdict; failed 22.33 claim not in section 7 (33) | Section 7, selective reporting | Essential | No | Closable |
| 14 | Normative standard still not leading section 1 (11) | 1.1, 1.2 | Essential (wording) | No | How often real views are wrong partly human-only |
| 15 | Scope: countable beliefs only (statement dropped), two listener families, 7B training (29, 30, 31) | 1.1, 1.4, 1.5 | Essential to state; evidence nice | No | 32B training barely closable on one card |
| 16 | Only one trained family (28) | 1.4, 1.5 | Essential | Planned | Closable |
| 17 | Size and quantisation; second 32B; 32B figure is a free answer on 12 pairs (27) | 1.1 | Essential if size is stated | Running or planned | Closable |
| 18 | Ethics statement and supportiveness (34) | Whole paper | Essential (statement); nice (check) | No | How the question feels is human-only |
| 19 | "Worth more with the opening hidden" means distraction by irrelevant wording, by construction (new) | Section 6 | Nice to have | No | Closable (wording) |
| 20 | 110 near-exact training worlds (8) | 1.5 | Nice to have | Planned, low | Closable |
| 21 | "Most recent" and "last three" treated as independent (26) | 1.4, anchored A3 | Nice to have | No | Closable |
| 22 | Noise in the read-out of the model's own tables (5) | Section 5 ladder | Nice to have | No | Closable |

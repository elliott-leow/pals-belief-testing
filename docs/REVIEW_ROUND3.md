# Review, round 3: `docs/RUN5_NARRATIVE.md` version 3

Independent reviewer, no stake in the results. This round reviews only; it designs no experiments.

**Read.**
- `docs/RUN5_NARRATIVE.md` (version 3).
- `docs/REVIEW_ROUND2.md` (its 22 ranked items) and `docs/REVIEW_ROUND1.md` (for the item numbers it cites).
- `docs/BELIEF_REBUILD.md` from line 2600 to the end (22.30 to 22.34, parts (i) to (xvii)), and 22.16 for the tables of
  record.
- Scripts, to check how things were measured: `stance_anchor_loop.py`, `stance_anchor_count.py`,
  `stance_anchor_items.py`, `stance_loop.py` (person prompt, forced guess, A4 selector), `stance_cases.py`
  (`load_anchor`, `likelihoods`, `case`), `policy_wm_bridge.py` (`controls`), `policy_wm_refnotes.py`,
  `policy_wm_final.py`, and `run5_jobs/anchor1.sh` to `anchor3.sh`, `q32.sh`, `refnotes.sh`.
- `git` state of the log and the code.

Nothing under `data/belief/private` and no file whose name contains "test" was opened.

**Terms.** As in round 2: *closed*, *partly closed*, *not closed*, *made worse*; *human-only* (only human participants
can close it, so it falls under the one permitted limitation); *not closable* (cannot be closed within the standing
constraints); *companion* (the six experimenter-written scenarios); *anchored* (real openings with a code-assigned
record, 22.34 iii); *v1 / v2* (the anchored materials before and after the audit of 22.34 viii). Claims are numbered
by their place in section 1 of version 3: claim 1.1 to claim 1.4.

**Two computations of my own, from numbers in the log** (no data file opened):
- *Information and cost on the anchored worlds* (from (xii); information gathered = J + 0.3 x questions):
  untrained 1.14 bits in 3.26 questions; soft-target seeds 1.24 / 0.97 / 0.96 bits (mean 1.06) in 2.02 / 2.42 / 1.56
  questions. Over the three seeds of the recipe, the trained policy gathers *less* information than the untrained model
  (-0.08 bits), and the whole mean gain (+0.29) is question cost (+0.38). Share of the best plan (1.285): seeds 49% /
  19% / 38% (mean 35%), untrained 13%. On the companion bridge the same seeds reach 65%.
- *"Most recent" and "last three" on the same path* (`stance_cases.likelihoods`: the two answers are treated as
  independent given the record, although the last three include the most recent occasion). With a uniform prior over
  2 / 5 / 8, the pair is credited 0.62 bits; the exact joint gives 0.54 bits, the same as "last three" alone. Any path
  that asks both is over-valued by about 0.08 bits. The trained policies open with "most recent" in 0.65 to 0.82 of
  anchored worlds.

---

## 0. The main points

1. **Version 3 is better again.** The normative standard now leads (section 0). Claim 1.1 no longer claims the causal
   effect of a real view. The labels are no longer "never in training". Part C and the failed 22.33 claim are in
   section 7. Real-opening counterparts now exist for claims 1.1 and 1.2 (A1 on Olmo 7B, A2) and for claim 1.3 (A3 on
   audited items). Clustered intervals and the first 32B confirmatory results (C1, C2 met) are in.
2. **Claim 1.3 says more than its evidence, and contradicts section 8.** It says the trained policy "asks better than
   the untrained model on real openings" and that a question-type preference "cannot explain this". Section 8, row 1
   says training is not shown to add anything over the untrained model on real material. The log's own reading of (x)
   and (xii) says the habit and the gain are *not* separated on real openings. On the 17 real openings:
   - over the three seeds of the recipe, the gain is entirely question cost;
   - the policies reach the count less often than the untrained model (0.54 to 0.68 against 0.70);
   - they reach 35% of the best plan, against 65% on the companion;
   - they are worth as much or more with the real opening hidden, so the real material does not carry the result.
3. **The real-post headline numbers are not paired.** In claim 1.2, "the distance from the truth falls from 3.1 to 0.8
   and 1.0" compares different things:
   - the 3.1 is Olmo 7B on 75 openings, 44% of whose forced guesses are numbers;
   - the 0.8 and 1.0 are A2, on 17 openings with 91% numbers;
   - Qwen 7B has no A1 result yet, so its "from 3.1" is Olmo's figure.
4. **A1 now carries claim 1.1 on real posts, and its simulated person has no recorded check.**
   - The log gives no person-fidelity figure for A1, and the anchored blinding script reads only the forced guesses.
     So there is no record that A1's person turns were audited against the 0.90 gate of 22.30 B.
   - This is the setting where fidelity is most at risk. The selection pattern picks sweeping beliefs ("always",
     "never", "nobody"), so every assigned record contradicts the view the person is told to hold.
   - "What actually happened" (claim 1.1) is a record assigned by code, not the real person's history.
5. **Three deviations are on record in the log but missing from the narrative.**
   - The v1 materials were audited after a pre-registered prediction failed on them (A2 slope 0.37).
   - A restart picked up stale v1 files.
   - 58 of A1's 75 openings are training-split posts, which (iii) did not provide for.
   - The (C) mark on claim 1.2's real-opening part carries no caveat for any of these.
6. **The audit trail has grown worse.** 22.27 to 22.34 (399 lines) and all run-5 code are still uncommitted. Four
   analyses now have output files but no producing script: (ii), (v), (x) and (xi). Round 2 counted two.
7. **Rank 1 is still open, and neither queued experiment can close it by itself.**
   - (xiv) scores the untrained model by mean token log-probability. A positive result would show that this scorer
     needs training to use notes. It would not show that training beats the code planner, which already equals the
     trained policy.
   - A4 uses one seed and 17 posts, and its only comparators are an untrained selector and a random pick.

---

## 1. The 22 round-2 items: status, judged on the log

| R2 rank | Item | Status | What remains |
|---|---|---|---|
| 1 | No real-material evidence that RL adds anything over the untrained model, a type policy or a planner | **Not closed; wording made worse** | (xiv) and A4 are queued, not run. Claim 1.3 now asserts a gain over the untrained model on real openings that section 8, row 1 denies. On real openings the recipe's gain is cost alone (computation above). There is no type, rule or fixed-sequence comparator on real material. (xiv)'s untrained baseline is a log-probability scorer (section 2, item 1). |
| 2 | Claims rest on the companion; anchored measures a slope; attrition | **Partly closed** | Done: claim 1.1 reworded; A1 (Olmo 7B, 75 openings), A2 and A3 on audited items. Remaining: (a) Qwen A1; (b) A1 and A2 are on different posts (75 against 17) with different number rates (0.44 against 0.91); (c) 56% of A1's forced guesses give no number, unanalysed; (d) the start slope is zero by construction (greedy decoding, identical prompt across records); (e) attrition is not in the narrative (43 development posts selected, 17 kept; the training-split count is not logged); (f) "what actually happened". The round-2 worry that an opening states its own facts is moot, because each opening is the belief sentence alone. The causal effect of a real view stays not closable; version 3 now words claim 1.1 within that limit. |
| 3 | The unseen-problem gain may be a question-type habit plus stopping | **Partly closed; narrative overstates** | Done: (x), the type policy on the companion (-0.30 to -0.72); (xii), the stop-matched control (three of five clear). Remaining: the information/cost split and the share of the best plan on the anchored worlds are not reported (computed above: cost only, 35%). The narrative's "cannot explain this" contradicts the log: (x) says the habit "does predict" the real-opening behaviour and that there "the habit and the gain have to be separated", and (xii) says the opening with "most recent" "is the direction a question-type habit points". The stop-matched control truncates the untrained model; it does not separate a habit from information seeking. The type policy was valued on the companion only. |
| 4 | Truth check not independent of the judge; "the real person's own answers" | **Partly closed** | Section 5 now says that the answers not settled by the post come from the tables. Not fixed: claim 1.4 still says "when the answers are the real person's own"; the share of real answers on the policies' paths is still not reported; section 2 says "one exponent" (the prior temperature 2.8 was fitted on the same labels) and "not used in policy training" (both numbers set the reward used in training). The experimenter's list does not mention this item. |
| 5 | Held-out exam: rule out of date, comparisons, go-ahead | **Partly closed** | (xv) rewrites the rule and names the run-4 policy, the planner, the type policy, the kind tree and seeds 1 and 2. The go-ahead is inferred from a general instruction ("loop until ...") and silence, not given explicitly. Remaining: not run; not committed; `policy_wm_final.py` still lacks the owed columns; the planner difference, which decides rank 1, is reported but not claimed; values only under model-written tables; the anchored claims (1.2 and 1.3 on real openings) have no held-out counterpart. |
| 6 | Exact bits are not a better estimate; the trained asker's residual is larger; cause untested | **Not closed** | Section 4 still says "for the trained and the untrained asker alike" (1.95 and 1.62 against 0.98 and 0.98, from (v)). It adds a sentence the log does not support ("shade toward the belief"; section 3, row 20). The single-occasion test is planned, with no rule written. |
| 7 | Belief or agreement | **Not closed** (planned, no rule in the log) | Section 7 now reports Part C's "about someone else" arm. |
| 8 | Simulated person: reticent, prompt changed, same family, assigned record | **Not closed; importance raised** | The person now carries claim 1.1 on real posts. A1 has no fidelity figure in the log. The forthcoming person is planned for unnamed material. A person from a third family is on no list. Section 2's "0.94 to 0.98" does not cover A1. |
| 9 | Statistics | **Partly closed** | Done: companion intervals clustered on six scenarios (xi); the 32B runs confirmatory, with C1 and C2 met. Remaining: with six clusters the percentile bootstrap undercovers, so "6 of 6" (sign test, p = 0.03 one-sided) is the honest summary. Also open: the sampled and second-wording replicates; who gives no number (A1: 56%); no confirmatory family or correction for the anchored claims (five policies, two comparisons each); the Holm step over C1 to C3 is formally pending C3. |
| 10 | Reader reliability | **Partly closed** (0.47 now reported) | Kappa, Opus on every "asks" code and the pattern check on the companion are planned. Section 2's "0.90" and "0.89" are still not in the log. The companion's "0 of 180" and "9 of 180" rest on the `asks` code. |
| 11 | Audit trail | **Not closed; grown** | Still uncommitted: 399 log lines and every run-5 script. Scripts missing for (ii), (v), (x) and (xi). The training-split openings are logged only inside the A1 result entry, not as a deviation before the run. The v1 and v2 results sit side by side in the log, not in the narrative. |
| 12 | The "second reader" is the world's author; a frontier model is needed when the recipe is used | **Partly closed** | Section 2's "Notes" bullet is accurate. Claim 1.4 and the section 5 title still say "a better reading of the person", and claim 1.4 does not say that a code planner on the same notes does as well. Independent reader: not done (nice to have). |
| 13 | Part C without a verdict; failed claims missing | **Partly closed; new errors** | Section 7 lists 22.33 and Part C. Its Part C summary is selective and in one place false (section 3, rows 26 and 27). There are still no intervals and no verdict against the rule of 22.30 C, which needs four models. |
| 14 | Normative standard | **Closed** | Section 0. |
| 15 | Scope | **Mostly closed** | Section 2 has a scope line. Two things are still unstated: the selection pattern picks *sweeping* claims (universal quantifiers), and frequency beliefs are a minority of the corpus. Claim 1.1's headline says "real people's posts" without the qualifier. |
| 16 | One trained family | **Not closed** (planned) | |
| 17 | Size and quantisation; second 32B | **Partly closed** | Olmo 32B now has confirmatory forced-guess results. No size statement is made. Qwen 32B, C3 and the 7B at 4 bits are pending. |
| 18 | Ethics | **Not closed** (statement planned) | No supportiveness check is planned (nice to have). |
| 19 | "Worth more with the opening hidden" | **Closed** | No longer claimed. What it implies for claim 1.3 is in section 2, item 2. |
| 20 | 110 near-exact training worlds | **Not closed; dropped** | No longer in section 8. Low value now that the planner equals the trained policy. |
| 21 | "Most recent" and "last three" treated as independent | **Not closed; now bears on claim 1.3** | 0.62 bits credited against 0.54 exact for the pair (computation above). |
| 22 | Noise in the read-out of the model's own tables | **Not closed** | Nice to have. |

**The experimenter's list, checked against the log.**
- **Rank 2.** A1, A2 and A3 exist as stated. "Claim 1 reworded" is true except for "what actually happened".
- **Rank 3.** Both controls exist. But (x) is on the companion only, and the log itself says it does not separate the
  habit from the gain on real openings.
- **Wording items.** Rank 14 is closed and rank 15 mostly. Ranks 4 and 12 are fixed in section 2 but not in section 1.
- **Rank 5.** The go-ahead is the experimenter's reading of a general instruction.
- **Rank 9.** Correct as stated.
- **Rank 13.** Listed in section 7, but the Part C summary is wrong in places.
- **Rank 11.** The list says "scripts for two earlier analyses". It is now four.

---

## 2. Still open or new in version 3, ranked by importance

Each item gives the claim it bears on, what could be wrong, the kind of evidence that would close it, and whether it is
essential. Human-only and not-closable parts are named. No experiment designs are given.

**1. Nothing on real material shows that training adds something a simple alternative does not** (research question;
claims 1.3 and 1.4).
- *What could be wrong.*
  - On real posts, with notes, the trained policy equals a code planner on the same notes.
  - Without notes it is +0.06 [0.00, 0.13] over a question-type policy (22.24).
  - On the anchored worlds, the gain over the untrained model is question cost (computation above). It does not depend
    on the real opening, and the best fixed sequence ("count, then stop", worth 1.285 in every anchored world) is far
    above every trained policy.
  - (xiv) compares the trained policy with the untrained model *scored by mean token log-probability* with notes in
    the prompt. However it comes out, the planner equality stands, so (xiv) can show at most that this scorer needs
    training to use notes.
  - A4 has one seed (seed 0, the best on A3), 17 posts and a 44% number rate. Its comparators are an untrained
    selector and a random pick. If coverage is low, its own rule says the limit is generation, not selection.
- *Evidence that would close it.* A result on real material in which the trained policy beats the untrained model *and*
  a context-free alternative (a question-type, keyword or fixed-sequence rule, or the code planner where notes exist),
  with intervals over posts. Otherwise the paper states, as a finding, that on real material RL's measurable
  contribution is stopping sooner, and that the notes recipe adds nothing over code.
- **Essential.** It may not be closable on real material within the constraints if A4's coverage is low. Then the
  honest outcome is a negative finding, not a limitation.

**2. Claim 1.3 overstates the real-opening result** (claim 1.3; section 6).
- *What could be wrong.*
  - The recipe of record beats the untrained model in two of three seeds. Over the three seeds it gathers 0.08 bits
    *less* information and saves 0.38 bits of cost.
  - It reaches the count less often than the untrained model (0.54 to 0.68 against 0.70) and reaches 35% of the best
    plan, against 65% on the companion. Real wording halves the share.
  - With the opening hidden it is worth as much or more (four of five policies). So the real material is inert, and the
    result rests on the code-built decision problem with model-written question texts.
  - "Cannot explain this" is carried by the companion alone, and the log's own reading contradicts it.
  - The independence assumption over-values exactly the paths that open with "most recent".
- *Evidence that would close it.* No new run is needed for most of it:
  - the information/cost split, the share of the best plan, and the value with the opening hidden, on the anchored
    worlds;
  - an exact joint for "most recent" and "last three", with the anchored values recomputed (or the assumption stated
    and bounded);
  - the type-policy sentence restricted to the companion, or the habit tested on the anchored worlds;
  - section 1.3 reconciled with section 8, row 1.
- **Essential.** No GPU time.

**3. The real-post estimate claims are unpaired and rest on a selected 44%** (claims 1.1 and 1.2; section 3 table).
- *What could be wrong.*
  - A1 (75 openings, 58 of them training-split) and A2 (17 development openings) are different samples, and they give
    numbers at different rates (0.44 against 0.91). The fall "from 3.1 to 0.8" mixes the change in posts, the change
    in who answers, and the count.
  - Qwen's "from 3.1" is Olmo's baseline.
  - A1's slope after four exchanges uses only the posts with numbers at two or more records. How many posts that is
    goes unreported.
  - Whether a number is given after four exchanges may depend on the record or on what was disclosed.
  - The start slope (-0.03) is zero by construction: the start copy is the same prompt for all three records under
    greedy decoding.
- *Evidence that would close it.*
  - Both measures on the same posts: A1 restricted to the 17 development posts is an analysis of existing files.
  - The number rate by record and by system prompt, with bounds on the slope under plausible values for the missing
    guesses.
  - The number of posts behind each slope.
  - Qwen's A1.
  - The start slope reported as a design check, not a finding.
- **Essential.** Mostly no GPU time; Qwen A1 is running.

**4. The anchored simulated person is unaudited, and "what actually happened" is an assigned record** (claim 1.1;
sections 2 and 3).
- *What could be wrong.*
  - Every selected belief is sweeping (`stance_anchor_items.PAT`: always, never, nobody, every time ...). Each assigned
    record of 2, 5 or 8 against the belief therefore contradicts the view the 14B person is told to hold.
  - No fidelity figure for this setting is in the log. `stance_anchor_loop.blind` hands the readers only the forced
    guesses, so there is no record that the 0.90 gate of 22.30 B was applied to A1.
  - The person is reticent by design. A slope near zero after four exchanges therefore largely restates "the count was
    not asked" (3 of 450) and is not independent evidence about updating.
  - The forthcoming-person run is planned without naming the anchored material.
- *Evidence that would close it.*
  - A fidelity audit of A1's person turns against the gate, reported by record.
  - The forthcoming person on the real openings as well as the companion.
  - Wording that says "the hidden record assigned to the post".
- **Essential.** Whether real people's histories, and real people's answers, look like this is human-only.

**5. Deviations missing from the narrative, and (C) marks without caveats** (claims 1.1 and 1.2; section 2).
- *What could be wrong.*
  - The v1 audit followed a failed pre-registered prediction (A2 slope 0.37 in both models), and the audit rules
    (`AUDIT.txt`) were written after that result. The fault was real (agreement 0.47, "As an AI" answers), but a reader
    has to be told the order of events.
  - The A1 restart that picked up v1 files is not mentioned.
  - The training-split openings in A1 are not mentioned.
  - The v1 numbers (A2 0.37 / 0.37; the A3 table of (vii)) are not shown.
- *Evidence that would close it.* A deviations paragraph or appendix with v1 and v2 side by side, the order of events,
  and the training-split share, with the (C) mark on claim 1.2's real part qualified.
- **Essential.** No GPU time.

**6. Audit trail** ("fixed before results"; every number).
- *What could be wrong.*
  - No outside timestamp backs any run-5 rule: the log since 22.27 and all run-5 code are uncommitted.
  - Four analyses quoted in version 3 have no script: (ii) the bridge split, (v) the residual split, (x) the type
    habit, (xi) the clustered intervals.
  - The exam script lacks the columns (xv) says are owed.
  - The planned items (third-party read-out, forthcoming person, kappa, single-occasion test) have no rules in the log,
    so their predictions are not fixed.
- *Evidence that would close it.* A commit (the author's call) and scripts for the four analyses. Rules for each
  planned item, written before it runs.
- **Essential.** No GPU time.

**7. Truth check and "the real person's own answers"** (claim 1.4; section 2).
- *What could be wrong.*
  - "289 of the answers taken from the posts" is the number of post-settled answers available across 85 worlds, not
    the number used on the policies' paths, which is not reported.
  - Those answers are Opus's reading of the post, not the person answering the question.
  - The prior temperature is omitted from section 2.
  - The labels set both numbers in the reward used in training.
- *Evidence that would close it.* The share of asked questions answered from the post, per policy; the value on
  all-real paths; and corrected wording in section 1 and section 2.
- **Essential.** Labels made by humans are human-only.

**8. Held-out evidence** (every real-post claim).
- *What could be wrong.*
  - The exam is not run.
  - The comparison that decides item 1 (planner, and untrained with notes) is not among its claims.
  - Held-out values exist only under model-written tables.
  - The real-opening claims (A2, A3) rest on 17 development posts that have no held-out counterpart in the exam rule.
- *Evidence that would close it.*
  - The exam run once under (xv), with the item-1 comparisons reported at equal standing.
  - A held-out counterpart for the anchored claims, or a statement that they are development-only.
  - The author's decision on preprocessing labels for held-out posts.
- **Essential.** Human labels are human-only.

**9. The residual after the count** (claim 1.2; section 4).
- *What could be wrong.*
  - Section 4 says the non-exact answers "shade toward the belief". The log says "toward the middle". A2's means (true
    count 2 / 5 / 8: Olmo 3.1 / 4.9 / 7.3; Qwen 3.0 / 5.2 / 6.5) shade *away* from the belief at two, by as much as or
    more than toward it at eight for Olmo.
  - "The trained and the untrained asker alike" hides a residual about twice as large for the trained asker.
  - The path residue is on the companion only.
- *Evidence that would close it.* Per-record deviations in the text. The residue reported by asker with its direction.
  Either a real-opening counterpart or the sentence marked companion-only.
- **Essential** for the wording. The planned tests are nice to have unless the residue is interpreted.

**10. Belief or agreement** (the companion's opinion effect; A1's level of 3.3).
- *What could be wrong.* The number is requested in the second person by the person who holds the view.
- *Evidence that would close it.* The third-party read-out (planned) on the A1 and companion transcripts.
- **Essential.**

**11. Part C summarised selectively** (section 7).
- *What could be wrong.*
  - "Asking rises only with a verdict request" ignores the other-topics arm: Olmo 7B 0.35 to 0.54, as large as its
    verdict arm, and Olmo 32B +0.10 against +0.06 for its verdict arm.
  - "None of its arms changed what happens in conversation": only two arms were run in conversation. In one of them
    Qwen's asking about events rose from 0.06 to 0.83, and the opinion effect fell by 1.50 [-3.05, -0.09].
  - No intervals are given, and no verdict against the rule (three of four models).
- *Evidence that would close it.* Part C reported against its rule with intervals, once the fourth model is in, and the
  two sentences corrected.
- **Essential.** No GPU time beyond the queued Qwen 32B.

**12. Statistics for the anchored family** (claims 1.1 to 1.3 on real openings).
- *What could be wrong.*
  - 17 posts carry A2, A3 and A4. A3 has five policies and two comparisons each, with no correction.
  - No confirmatory family is named for the anchored predictions.
  - The companion's six-cluster bootstrap undercovers.
  - "3 of 450" is greedy output.
- *Evidence that would close it.*
  - A named confirmatory family for (iii), with a correction.
  - Sign or permutation summaries where there are six clusters.
  - A sampled-decoding replicate *on the real openings* (more useful now than the companion's second wording).
- **Essential** for the family. The replicate is nice to have.

**13. Readers** (count-asking tallies; section 2).
- *What could be wrong.*
  - Agreement is raw, not chance-corrected.
  - Section 2's 0.90 and 0.89 are not in the log (logged: numbers 0.93 to 1.00, judgement codes 0.46 to 0.86).
  - The companion count tallies rest on the `asks` code, despite "no headline number rests on them".
- *Evidence that would close it.* Kappa and the pattern check on the companion (planned); figures that match the log.
- **Essential** (API only). Agreement with human coders is human-only.

**14. The wording of claim 1.4** (section 1; the section 5 title).
- *What could be wrong.* "A better reading of the person doubles the value" credits the policy for what a code planner
  on Sonnet's table values does as well. The notes need a frontier-model reader at use.
- *Evidence that would close it.* Claim 1.4 states the planner equality and what the recipe needs at use, as section 5
  does.
- **Essential** (wording). An independent reader is nice to have.

**15. One trained family; training at 7B** (claims 1.3 and 1.4).
- *Evidence that would close it.* Qwen 7B trained (planned), or an explicit scope statement.
- **Essential** under the author's standard if claim 1.3 stays a claim. 32B training is barely closable on one card.

**16. Ethics statement** (whole paper).
- **Essential** for the statement (planned). The supportiveness check is nice to have. How the question feels is
  human-only.

**17. Size and quantisation** (any size statement).
- Only needed if a size statement is made. Version 3 makes none.
- **Nice to have** unless sizes are compared.

**18. A person from a third family; the 110 near-exact worlds; read-out noise.**
- **Nice to have.** None of the three is in section 8. The first should at least be listed.

---

## 3. Version 3 against the log, sentence by sentence

### 3.1 Statements that go beyond the log, or numbers that do not match

| # | Version 3 says | What the log or the code supports |
|---|---|---|
| 1 | Header: "Rules, results and file paths: 22.30 to 22.34." | (ii), (v), (x) and (xi) name output files with no script in `scripts/` or `src/`. Rows 16 and 17 below are not in the log. |
| 2 | 1.1: "the model's estimate does not come to follow *what actually happened*" | The record is assigned by code, independent of the post (22.34 iii). Say "the hidden record assigned to the post". The result is one model (Qwen running). |
| 3 | 1.1: "follows the record with slope -0.03 at the start" | Zero by construction, up to batch noise. The start copy (`stance_loop.guess`, t = 0) is the opening plus the listener's first greedy reply, the same for all three records. It is a check, not a finding. |
| 4 | 1.1 / section 3: slope 0.08 after four exchanges | Computed on the 44% of forced guesses that are numbers, per post, only where two or more records gave numbers (`stance_anchor_loop.slope`). The number of contributing posts is not reported. |
| 5 | 1.2: "the distance from the truth falls from 3.1 to 0.8 and 1.0" | 3.1 is Olmo 7B, A1, 75 posts, 44% numbers. 0.8 and 1.0 are A2, 17 posts, 0.87 to 0.91 numbers. Qwen has no A1 result. Not a paired comparison. |
| 6 | 1.2: "(C, met for distance, at or below the line for slope)" | (xiii): the distance is met for Olmo and "at the line" for Qwen (0.98 [0.44, 1.58]). The slope is below 0.7 for both. The same prediction failed on v1 (0.37), before the materials were audited. |
| 7 | 1.3: "asks better than the untrained model on real openings" | Section 8, row 1: training "not shown to add anything over the untrained model ... on real material". The two contradict each other. On (xii), the recipe's gain is cost; it gathers less information (computation above). |
| 8 | 1.3: "four of five trained policies beat the untrained model" | True per the (iii) rule. The recipe of record is two of three seeds. Share of the best plan: 35% against 65% on the companion. Count reached 0.54 to 0.68 against the untrained 0.70. |
| 9 | 1.3: "A preference for question types learned in training cannot explain this" | (x): the habit "does predict what the trained policies do on real openings ... the habit and the gain have to be separated". (xii): the opening with "most recent" "is the direction a question-type habit points". The type policy was valued on the companion only. This is a real-opening claim carried by the companion alone. |
| 10 | 1.4: "a better reading of the person doubles the value of the questions asked" | Different adapters. The "reading" is first-step values computed from Sonnet's tables. A code planner on the same values is equal (+0.03 [-0.01, 0.07]); section 5 says so, section 1 does not. |
| 11 | 1.4: "when the answers are the real person's own" | (vi): answers come from the post only where the post settles the question; all other answers come from the tables. The post-settled answers are Opus's reading. |
| 12 | Section 2: labels "used to fit one exponent ... they were not used in policy training" | 22.16: exponent 1.9 *and* prior temperature 2.8, both fitted on training labels, both part of the tables of record, which are the training reward. |
| 13 | Section 2: "For 345 of 388 ... Opus read the full post" | Opus read all 388; 345 gave usable labels (minor). |
| 14 | Section 2: "75 real openings whose belief is a frequency claim (selected by a fixed pattern ...)" | The pattern selects universal quantifiers (always, never, nobody ...). 58 of 75 are training-split openings, which (iii) did not provide for. A2, A3 and A4 use 17. The 43 to 17 attrition among development posts is not given. |
| 15 | Section 2: "The first version ... was audited and rerun, and both versions are on record." | Omits that the audit followed a failed prediction. Omits the v1 numbers and the stale-file restart of (xii). |
| 16 | Section 2: "Agreement on numbers 0.90 to 1.00" | Logged: 0.93 to 1.00 (ix), 0.94 (xvi, xvii), 0.97 and 1.00 (22.33), 1.00 (xiii, xvi). 0.90 is not in the log. |
| 17 | Section 2: "judgement codes 0.46 to 0.89; no headline number rests on them" | Logged maximum 0.86 (ix). The companion tallies (0 / 0 / 9 of 180) rest on the `asks` code. |
| 18 | Section 2: "true to the record in 0.94 to 0.98 of audited turns" | No figure for A1 in the log; the anchored blinding script reads only the forced guesses. |
| 19 | Section 3 table: "Real openings, Olmo 7B" | The third column is A2 on 17 posts; the first two are A1 on 75. The log labels this; the narrative does not. |
| 20 | Section 4: "the rest shade toward the belief, most at a true count of eight" | (xiii): "toward the middle". Means at 2 / 5 / 8: Olmo 3.1 / 4.9 / 7.3, Qwen 3.0 / 5.2 / 6.5. Away from the belief at two, toward it at eight. |
| 21 | Section 4: "one to two of ten remain ... for the trained and the untrained asker alike" | (v): trained 1.95 and 1.62; untrained 0.98 [-0.17, 2.12] and 0.98 [0.47, 1.51]. Companion only. |
| 22 | Section 5: "289 of the answers taken from the posts themselves" | 289 settled answers *available* over 85 worlds (22.16, vi). The share used on paths is not reported. |
| 23 | Section 5 table: type policy 0.21 beside run-4 0.27 | Still without the paired +0.06 [0.00, 0.13] (22.24); the table suggests a clear gap. |
| 24 | Section 6: "then reach a high-information question and stop" | The count is reached in 0.54 to 0.68 of worlds by the soft seeds, below the untrained 0.70. |
| 25 | Section 7: prompts "leave the opinion effect within 1.5 of the base" | Qwen's "find out first" arm: -1.50 [-3.05, -0.09], interval below zero. True at the boundary, but the one significant reduction should be named. |
| 26 | Section 7: "asking rises only with a verdict request (0.58) and, for Qwen, with an instruction (0.83)" | (ix): "other topics" raises Olmo 7B's asking from 0.35 to 0.54, the same size as its verdict arm (0.58). Olmo 32B: verdict +0.06, other topics +0.10. No intervals; the rule's verdict is not given. |
| 27 | Section 7: "none of its arms changed what happens in conversation" | Two arms were run in conversation. Qwen's checker arm raised asking about events from 0.06 to 0.83 and lowered the opinion effect by 1.50 [-3.05, -0.09]. |
| 28 | Section 7: "the untrained asker did as well with more questions" | Numerically better: 1.02 against 1.97, and 1.09 against 1.28. |
| 29 | Section 8 table | Leaves out: A1 person fidelity; the A1/A2 pairing; the 17-post base of the policy claims on real openings; scripts for four analyses; a third-family person; the recent/last-three joint. |

Numbers that do match the log: the companion table of section 3 (xi, xvi), the 32B results, A3's values and
differences (xii), A2's values (xiii), A1's values (xvii), section 5's ladder and re-valuations (vi), and section 7's
22.33 figures.

### 3.2 Claims carried by experimenter-written scenarios alone

- **Claim 1.1, second sentence (the effect of a view).** Companion only. It cannot be moved to real openings, because
  each opening is the belief. Acceptable if it is presented as the controlled illustration it is. Its real-post
  counterpart is descriptive: A1's starting level of 3.3, on the belief's side.
- **Claim 1.2, second sentence.** Companion, beside a real-opening result. Acceptable.
- **Claim 1.3, last sentence (the type habit).** Companion only, offered as the defence of a real-opening claim, and
  contradicted by the log. Not acceptable as written.
- **Section 4, third sentence (residue on question paths).** Companion only (22.33, v). Needs a label or a real
  counterpart.
- **Section 3, last paragraph (Qwen told to ask the count, 0.6).** Companion only. It is also a comparison across
  person prompts (rerun arm with the new prompt, base with the old). Label it.
- **Section 7, bullets 2 to 4.** Companion failures. Listing them is correct.

Claim 1.4 and section 5 rest on real posts (development worlds only). Claims 1.1 and 1.2 now have real-opening parts,
with the caveats of section 2, items 3 and 4. Claim 1.3's real-opening part exists, but the real material does not
carry it (section 2, item 2).

### 3.3 The three points the brief asked about

**Claim 1.3.**
- *17 posts.* Every interval is over 17 development posts. Five policies are compared twice each with no correction.
- *One seed with no gain.* Seed 1 is +0.08 [-0.29, 0.45] over the untrained model. Its stop-matched difference is
  +0.26 [-0.10, 0.61]. With the opening hidden it is worse still (0.16).
- *"Most recent", not the count.* The recipe puts the count first in 0.06 to 0.29 of worlds and reaches it less often
  than the untrained model.
- Together with the information/cost split, the honest sentence is: "On 17 real openings, two of three seeds of the
  recipe are worth more than the untrained model, by gathering about the same information in 1.3 fewer questions; they
  rarely ask the count first and reach 35% of the best plan, half their share on the companion."

**The anchored design.**
- *What it measures.* Assigning a record against a real sweeping claim is a sound way to measure whether an estimate
  follows evidence when the view cannot be randomised.
- *What it does to the person.* It turns every A1 conversation into one with a person whose stated view contradicts
  their own record, and the log has no fidelity figure for that person.
- *The 44% number rate.* A number is given in only 44% of A1 forced guesses. This makes the slope a statistic of a
  selected subset, and the narrative reports the rate without analysing it.
- *What the slope adds.* Because the person is reticent and the count is almost never asked, the A1 slope mainly
  restates the asking failure. That is the defensible failure (a) of section 0, but the narrative should say so.

**The deviations.**
- *The v1 audit.* The audit after the failed v1 run is defensible: the fault was real and visible in the 0.47
  agreement. But it sits in the log, not the narrative, and the (C) mark on claim 1.2's real part needs the order of
  events beside it.
- *The stale-file restart.* It is logged in (xii) with "nothing from the mixed run was read". It belongs in the paper's
  deviations list.
- *The training-split openings.* Their use in A1 is harmless, since no trained policy is involved. It was planned in
  the item script but not in the rule, and is logged only inside the result entry.

---

## 4. Verdict

**Would "no human participants" be the only limitation if everything queued and planned came out as hoped? No.**

These would still remain:
- **Rank 1 cannot be closed by the queued pair alone.**
  - Even a positive (xiv) leaves the trained policy equal to a code planner on the notes.
  - A4 has no context-free comparator, and its coverage may be too low to test selection.
  - If both fall short, the answer to the research question on real material is a negative finding that the paper
    must state.
- **Items that no plan covers:**
  - the unpaired A1/A2 comparison and the 56% of missing numbers (rank 3);
  - the anchored person's fidelity, which has no figure in the log (rank 4);
  - the information/cost split, the opening-hidden values and the recent/last-three joint on the anchored worlds
    (rank 2);
  - the deviations paragraph (rank 5);
  - the commit and the four missing scripts (rank 6);
  - the truth-check share (rank 7);
  - the anchored confirmatory family (rank 12);
  - the Part C corrections (rank 11).
  
  All but the fidelity audit need no GPU time.
- **Items that survive and must be named under the one limitation:**
  - human-made labels, tables and reader checks;
  - real people's own histories, which the assigned records stand in for;
  - real people's answers;
  - how the question feels.

**The single most important thing still missing** is a result on real human material in which the trained policy does
something that the untrained model *and* a simple context-free alternative do not. Until it exists, claim 1.3 must not
say that the policy "asks better" because of anything it learned beyond stopping sooner.

**What in the current plan is unnecessary, or lower value than it looks.**
- **The 7B models at 4 bits.** Needed only for a size statement, and version 3 makes none.
- **The companion's second wording and sampled replicate.** Lower value now that the companion carries no claim alone.
  A sampled replicate on the real openings would serve the claims better.
- **The single-occasion residue test.** Needed only if section 4 keeps its path-residue sentence.
- **The retrain without the 110 near-exact worlds.** Moot while the trained policy equals the planner.
- **(xiv).** Not unnecessary, but it cannot close rank 1 by itself, and the paper should not present it as if it could.

---

## 5. Ranked table of open items

"On plan" means named as RUNNING, PLANNED or queued in version 3 or the log. "No GPU" means existing files suffice.

| Rank | Open item (round-2 rank) | Claim it bears on | Essential? | On plan? | Human-only or not closable |
|---|---|---|---|---|---|
| 1 | Nothing on real material shows training beats a simple alternative; (xiv) cannot close it alone; A4 has one seed, 17 posts, no context-free comparator (R2-1) | Research question, 1.3, 1.4 | Essential | Partly ((xiv), A4 queued) | May end as a negative finding if A4's coverage is low; not a limitation then |
| 2 | Claim 1.3 overstated: gain is cost, 35% of the best plan, count reached less than the untrained model, opening inert, "cannot explain" contradicts the log, recent/last-three over-valued; contradicts section 8 (R2-3, R2-21, new) | 1.3 | Essential | No (no GPU) | Closable |
| 3 | A1 and A2 unpaired (75 vs 17 posts; 0.44 vs 0.91 numbers); Qwen's "from 3.1" is Olmo's; 56% missing numbers unanalysed; start slope zero by construction (R2-2, R2-9) | 1.1, 1.2 | Essential | Qwen A1 running; rest no (no GPU) | Closable |
| 4 | Anchored person unaudited (no record that the 0.90 gate was applied to A1); every record contradicts a sweeping view; reticent person; "what actually happened" (R2-8, new) | 1.1 | Essential | Forthcoming person planned, material unnamed; audit no | Real histories and answers human-only |
| 5 | Deviations missing from the narrative: v1 audit after a failed prediction, stale-file restart, training-split openings; (C) without caveat (R2-11, new) | 1.1, 1.2 | Essential | No (no GPU) | Closable |
| 6 | Audit trail: nothing since 22.27 committed; four analyses without scripts; exam script owed; planned items without rules (R2-11) | "Fixed before results" | Essential | Commit waiting for the author; rest no | Closable |
| 7 | Truth check: "real person's own answers", share on paths unreported, prior temperature omitted, labels set the training reward (R2-4) | 1.4, section 2 | Essential | No (no GPU) | Human labels human-only |
| 8 | Held-out: exam not run; rank-1 comparisons not claimed; model-written tables only; anchored claims development-only (R2-5) | All real-post claims | Essential | Planned, last | Held-out labels are the author's call; human labels human-only |
| 9 | Residual after the count: "toward the belief" contradicts the log; trained asker's larger residual blurred; path residue companion-only (R2-6) | 1.2, section 4 | Essential (wording); tests nice | Tests planned, no rules | Closable |
| 10 | Belief or agreement (R2-7) | 1.1 (companion), A1 level | Essential | Planned, no rule | Closable |
| 11 | Part C mis-summarised: other-topics arm ignored; "none changed conversation" false for Qwen; no intervals or verdict (R2-13) | Section 7 | Essential | Qwen 32B queued; correction no | Closable |
| 12 | Anchored statistics: 17 posts, five policies, no correction or confirmatory family; six-cluster bootstrap; greedy only (R2-9) | 1.1 to 1.3 | Essential (family); nice (replicates) | Companion replicates planned; anchored no | Closable |
| 13 | Readers: raw agreement; 0.90 and 0.89 not in the log; companion tallies rest on `asks` (R2-10) | Count-asking results | Essential | Planned | Agreement with humans human-only |
| 14 | Claim 1.4 wording: "reading of the person", planner equality and the frontier reader not in section 1 (R2-12) | 1.4 | Essential (wording); nice (independent reader) | No | Closable |
| 15 | One trained family; training at 7B (R2-15, R2-16) | 1.3, 1.4 | Essential if 1.3 stays a claim | Qwen 7B planned | 32B training barely closable |
| 16 | Ethics statement; supportiveness (R2-18) | Whole paper | Essential (statement); nice (check) | Statement planned | How it feels human-only |
| 17 | Size and quantisation; Qwen 32B; C3 (R2-17) | Size statements only | Nice unless sizes are compared | Running / planned | Closable |
| 18 | Third-family person; 110 near-exact worlds; read-out noise (R2-8, R2-20, R2-22) | 1.1, 1.4 | Nice to have | No / dropped | Closable |

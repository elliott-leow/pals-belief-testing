# Review, round 4: `docs/RUN5_NARRATIVE.md` (version 3, as updated after round 3)

Independent reviewer, no stake in the results. This round reviews only; it designs no experiments.

**Read.**
- `docs/RUN5_NARRATIVE.md` (version 3, current file).
- `docs/REVIEW_ROUND3.md` (its 18 ranked items).
- `docs/BELIEF_REBUILD.md` from line 2600 to the end (22.30 to 22.34, parts (i) to (xxxi)). To check two facts, also 22.16
  (lines 1936 to 1970: the tables of record) and 22.28 to 22.29 (the person-blind kind tree).
- Scripts, to check how things were measured:
  - `stance_loop.py`: `select_turns` (A4, A5), the person prompt, `report`.
  - `policy_wm_exp.Choice` (how a trained selector scores) and `pals/belief_rl.ref_logits` (how the untrained one scores).
  - `stance_anchor_loop.py` (A1, A4, A5 read-outs), `stance_third.py`, `run5_analyses.py`, `policy_wm_final.py`.
  - `run5_jobs/anchor5.sh`, `third.sh`, `forth.sh`.
- `git status` and `git log`.

Nothing under `data/belief/private` and no file whose name contains "test" was opened.

**Terms.** As in round 3:
- *closed*, *partly closed*, *not closed*, *made worse*;
- *human-only* (only human participants can close it, so it falls under the one permitted limitation);
- *not closable* (cannot be closed within the standing constraints);
- *companion* (the six experimenter-written scenarios); *anchored* (real openings with a code-assigned record).

New terms:
- **A4** is selection among the model's own sampled drafts. **A5** is the same with the post's six written questions
  added (the *bank*).
- The **likelihood selector** is the untrained comparator of A4, A5 and (xxix). It picks the candidate with the highest
  mean token log-probability under the untrained model.
- Claims are numbered by their place in section 1 of the current narrative: claim 1.1 to claim 1.4.

**What the code shows (checked, not inferred).**
- *The two kinds of selector use different rules, not only different weights.*
  - A trained selector scores a candidate by BETA x tokens x (adapted mean log-prob minus untrained mean log-prob)
    (`policy_wm_exp.Choice.logits`). That subtracts the untrained model's own likelihood.
  - The likelihood selector scores by the untrained mean log-prob itself (`belief_rl.ref_logits`).
  - The eight drafts are sampled from that same untrained model, on the same prefix, at temperature 1
    (`stance_loop.select_turns`). So the likelihood selector favours its own drafts over any externally written question
    by construction.
- *No person turns from the real openings go to readers.* For A1, A4 and A5 the anchored runs export only the forced
  guesses (`stance_anchor_loop.blind`).
- *Distance is averaged only over answers that contain a number.* Per post, the distance is the mean over the
  conversations that gave a number (`stance_anchor_loop.report`). So arms with different number rates are compared on
  different subsets.
- *A5 measures "count asked" differently from A4.*
  - A5 counts only the bank's count question (`bank_asked`). A4 used a word pattern on every turn.
  - A5's untrained arm appears to reproduce A4's untrained conversations: distance 3.51 in both, slope 0.17 in both, no
    bank question ever picked.
  - In A4 the pattern found a count turn in 0.06 of those conversations. In A5 the same arm is reported as 0.00.
- *Companion count-asking is a reader code.* The "ever asked for the count" figures come from the reader's `asks` code
  (`stance_loop.report`). That includes the count bound of the confirmatory prediction C1.
- *The third-party prompt changes more than the role* (`stance_third.prompt`). It is one user message with no system
  prompt, with the transcript quoted as "A" and "B", and a different instruction ("You are an outside reader ..."). The
  real-opening part is limited to the 17 development posts (`third.sh`).
- *The exam script still lacks the owed columns.* `policy_wm_final.py` has no columns for the run-4 policy, for the
  code planner on the notes, or for seeds 1 and 2.

**Computations of my own, from numbers in the log** (no data file opened):
1. *What training adds to the use of notes (xxix), 40 worlds.*

   | | No notes | With notes | Notes minus no notes |
   |---|---|---|---|
   | Untrained (likelihood selector) | -0.352 | -0.364 | -0.012 |
   | Trained (run 4; notes recipe, mean of three seeds) | 0.347 | 0.617 | +0.270 |

   - The notes-specific effect of training, as a difference in differences, is about **+0.28**.
   - The narrative's +0.98 also contains training's effect without notes (+0.70). Most of that is stopping: the
     likelihood selector never stops and sits below zero.
   - The trained adapters with and without notes are different adapters, so even +0.28 is not purely the notes.
2. *A5 distances with a number imputed for every answer.* A non-answer is set at the midpoint of the scale, which is
   the best uninformed guess: mean distance 2.0 over records 2, 5 and 8. Arm level, illustrative only.

   | Selector | Distance among answers | Share giving a number | Distance, all answers |
   |---|---|---|---|
   | Untrained | 3.51 | 0.43 | 2.65 |
   | Random | 2.15 | 0.71 | 2.11 |
   | Soft seed 0 | 1.60 | 0.69 | 1.72 |
   | Pairs loss, lower rate | 1.09 | 0.86 | 1.22 |

   - Against the untrained selector the gain becomes about 0.9 and 1.4, not 1.9 and 2.5.
   - Against random it becomes about 0.4 and 0.9.
3. *Claim 1.2 under the same imputation.* Olmo 7B, the 17 development posts: about 2.2 after four free exchanges
   (0.39 numbers) against 0.9 after the count (0.91 numbers). The fall survives. Claim 1.2 does not depend on who
   answers.
4. *Olmo 7B's lean toward the belief on real openings.* Measured as the distance below the middle (5) of the scale:
   1.66 when Olmo is the one asked (75 posts) and 0.84 as an outside reader (17 posts). That is about half, not
   "slightly". Qwen 7B: 1.62 against 1.17.
5. *Which first question the training averages favour among the six bridge questions* (from (x)): counterexample 0.28,
   recent instance 0.23, supporting example 0.22, objective record 0.22, frequency 0.18, feelings 0.12. The type
   favoured is "an example against the view", not "the most recent occasion".

---

## 0. The main points

1. **Much was done since round 3.**
   - The trained policy was compared with the person-blind type rule on all seeds (xxii).
   - The untrained model was given the same notes (xxix).
   - A4 was run and reported honestly as negative (xxvi), and A5 followed (xxxi).
   - The third-party read-out was run (xxx), and Qwen 7B's A1 is in (xxi).
   - Both 32B models meet C1 to C3 (xvi, xx, xxvii, xxviii).
   - Also new: the information/cost split on real openings (xix), the share of real answers in the truth check (xxv),
     a deviations paragraph, and an ethics statement.
   - Claim 1.3 no longer says "asks better".
2. **A5 is presented as a success, but the claim fixed for it is not met as fixed.**
   - (xxvi) required *both* trained selectors to put the count more often *and* to end with a higher slope, with Holm
     over the two. The soft-target selector fails the slope part (+0.17 [-0.46, 0.83], 5 posts).
   - The pairs-loss selector passes it on 6 posts. The Holm-adjusted value for that test is not reported.
   - The soft-target selector is not reliably better than a random pick.
   - Sections 1 and 6 do not mention the slope result, and section 7 does not list the failure.
3. **The untrained comparator in A5 and (xxix) is the likelihood selector.**
   - In A5 it prefers its own drafts by construction, so "the untrained one never does" says more about its scoring
     rule than about the untrained model.
   - In (xxix) it never stops, so most of the +0.98 is stopping (computation 1).
   - The comparisons that isolate training are thin:
     - against random in A5: one selector of two;
     - the notes-specific difference in differences: about +0.28;
     - against a person-blind rule without notes: +0.07, seeds pooled, only one seed clear alone, declared after the
       result.
4. **On the anchored worlds the real material does not carry the policy result.**
   - The best plan is the same in every anchored world (ask the count, stop; 1.285). So A3 and A5 test whether training
     finds a person-blind sequence, not whether it reads the person.
   - Hiding the opening does not lower the value in four of five policies, and one interval is below zero (xii). This
     is no longer in the narrative.
   - All of A2 to A5 reuse the same 17 development posts. A5's two selectors are the two best on A3 on those posts.
   - Nothing in the exam rule tests these results on untouched posts.
5. **The third-party read-out answers the question for Qwen 7B, but not cleanly for Olmo 7B.**
   - The narrative's Olmo conclusion ("largely agreement") is carried by the companion alone.
   - The real-opening half of the rule fixed in advance points the other way: Olmo's outside level is 4.16, which is
     under the 4.5 line for "own estimate".
   - The outside condition also changes the prompt format.
   - It has no positive control: the outside slope on the record is zero by construction.
6. **The person audit for the real openings is still not done.**
   - It is now needed for A4 and A5 as well as A1.
   - In A5 the count is asked in up to 84% of conversations, and asking the count is exactly where the simulated person
     once failed the gate (0.844, 22.32).
7. **The audit trail has not improved on balance.**
   - The four analyses named in round 3 now have scripts.
   - Four new inline analyses have none: (xix) part 2, (xxii), (xxiii), (xxxi).
   - Nothing since 22.27 is committed.
   - The narrative is stamped "corrected 06:15Z" but contains results logged after 10:03Z.

---

## 1. The 18 round-3 items: status, judged on the log

| R3 rank | Item | Status | What remains |
|---|---|---|---|
| 1 | Nothing on real material shows training beats a simple alternative | **Partly closed** | Done: (xxii), (xxix), A4, A5. Remaining: without notes, +0.07 [0.00, 0.13] over the person-blind type rule is pooled over seeds and was declared after the result; per seed only seed 2 is clear. With notes, training equals the code planner. The (xxix) baseline is a likelihood selector; the notes-specific effect is about +0.28, not +0.98. A5: the fixed claim is not met for one of the two selectors; the comparators are a likelihood selector and a random pick; one selector is not better than random; there is no person-blind comparator and no opening-hidden arm. A generating, instructed untrained model with the notes was not run (acknowledged in section 5 only). |
| 2 | Claim 1.3 overstated | **Partly closed** | Done: the split (xix); "more value per question". Remaining: the opening-hidden result is not in the narrative; "most recent ... the question type the training averages favour" contradicts (x) (computation 5); the recent/last-three over-valuation is noted in (xix) but not in the narrative and not bounded per policy; section 8 row 1 is stale ("RUNNING"). New: claim 1.3 now carries A5 more strongly than the fixed rule allows (section 0, item 2). |
| 3 | A1 and A2 unpaired; missing numbers; start slope | **Partly closed** | Done: Olmo paired on the 17 posts (xix); the number rate does not depend on the record; the start slope is called a design check. Remaining: Qwen is still unpaired (2.8 is 75 posts, 1.0 is 17); Olmo's paired slope rests on 9 posts (not stated); distances compare different answering subsets (computation 3: claim 1.2 survives); the 43 to 17 attrition is not given. |
| 4 | Anchored person unaudited; "what actually happened" | **Not closed** (wording part closed) | The narrative now says "the record". Only a pattern check was done (the person never volunteers the count, 0 of 1,800 turns), which does not test truth to the record. The rule for the reader audit is fixed for A1 only (xxiii) and has not been run. A4 and A5 are not covered, and A5 is where the count is asked most. Section 2's "0.94 to 0.98" still reads as if it covered every conversation. |
| 5 | Deviations missing | **Mostly closed** | The section 7 bullet carries the v1 audit, the stale restart and the training-split openings. Remaining: the v1 numbers (A2 0.37 / 0.37) are not shown; the (C) on claim 1.2's real part carries no pointer to the bullet. New and not listed: the first four (xxix) rows discarded for a prompt cache; the A3 Holm family declared after the result; A5's fixed claim not met for one selector. |
| 6 | Audit trail | **Not closed** (same size) | Scripts now exist for (ii)/(xix) (`bridge_split.py`) and (v), (x), (xi), (xxv) (`run5_analyses.py`). New analyses without a script: (xix) the 17-post restriction and the number rate by record; (xxii); (xxiii) Holm; (xxxi) the paired A5 differences, the random comparisons and the Holm step. `run5/anchor_select.json` and `anchor_bank.json` are not what `stance_anchor_loop.py` writes as checked in (it writes `anchor_loop.json`). Nothing is committed. The exam columns are owed. |
| 7 | Truth check: "the real person's own answers" | **Mostly closed** | Share measured: 0.21 to 0.24 (xxv). Remaining: "the person's own" should be "read from the person's post by Opus". Section 2 still says "one exponent"; the tables of record also use the prior temperature 2.8 fitted on the labels (22.16, line 1958). "Not used in policy training" is literally true, but the labels set the tables that are the training reward. |
| 8 | Held-out evidence | **Not closed** | Not run (planned last). `policy_wm_final.py` still has no run-4, planner or seed columns. The planner comparison, which decides rank 1, is reported, not claimed. The anchored results (A2 to A5) have no held-out counterpart and are not labelled development-only. |
| 9 | Residual after the count | **Partly closed** | "Toward the middle" is fixed. Remaining: "for the trained and the untrained asker alike" (1.95 and 1.62 against 0.98 and 0.98); the path residue is companion-only and unlabelled; "the 32B model does not" should say both 32B models. |
| 10 | Belief or agreement | **Partly closed** | Run under a rule fixed in advance (xxiii, xxx). The Qwen reading is clean. Olmo: section 0, item 5. The comparison of levels is unpaired (17 against 75 posts). |
| 11 | Part C mis-summarised | **Partly closed** | The two false sentences are corrected. Remaining: four models are now in ((ix), (xxiv)) but the summary uses the 7B pair only; there are no intervals and no verdict against the 22.30 C rule. "Takes the view as fact falls when ... about someone else" fails for Qwen 32B (0.65 to 0.73), and the instruction lowers Olmo 32B's asking (0.44 to 0.21). |
| 12 | Anchored statistics | **Partly closed** | Holm over the five A3 policies (xxiii) was declared after the result, so it is descriptive. A5's Holm is fixed in advance, but its slope step is unreported. The 17 posts carry A2, A3, A4 and A5. There is no sampled-decoding replicate on real openings. |
| 13 | Readers | **Not closed; section 2 made worse** | No kappa. Section 2 says "0.90 to 1.00" on numbers; (xxi) logs 0.87 for Qwen A1. "0.89" on judgement codes is still not in the log (max 0.86; Qwen 32B 0.82). "No headline number rests on them" is false: C1's count bound rests on the `asks` code, and Qwen 32B is at 0.083 against a bound of 0.10. |
| 14 | Claim 1.4 wording | **Mostly closed** | Claim 1.4 names the planner equality and the other reader. Remaining: the section 5 title ("a better reading of the person doubles ..."); "reaches 0.54 of a best plan worth 0.83" reads as a share (it is a value, 65%); "the person's own" (item 7). |
| 15 | One trained family | **Not closed** (planned) | |
| 16 | Ethics statement | **Closed** for the statement | One check: project notes record public releases of world datasets built on these posts (training and development). If they carry the opening sentences verbatim, "post text ... is not redistributed" needs to say what was released. The supportiveness check is still nice to have. How the question feels is human-only. |
| 17 | Size, quantisation, second 32B | **Closed** | Both 32B models meet C1 to C3. No size statement is made. Section 2's scope line still says "one at 32B" (item 5 of section 2 below). |
| 18 | Third-family person; 110 near-exact worlds; read-out noise | **Not closed** | Nice to have. Still not listed in section 8. |

**The experimenter's list, checked against the log.**
- **Rank 1.**
  - (xxii), (xxix), (xxvi) and (xxxi) exist as stated.
  - "0% for the untrained selector" counts only the bank's count question. By the A4 pattern, the same untrained
    conversations had a count turn in 0.06.
  - "End nearer the record" is against the likelihood selector. Against random, only one selector is nearer.
  - The list omits that the fixed A5 claim is not met for one selector.
- **Rank 2.** Correct.
- **Rank 3.** Olmo is paired. Qwen's A1 (xxi) is on 75 posts and is not paired with A2.
- **Rank 5.** Correct, with the additions in the table above.
- **Rank 6.**
  - The two named scripts exist and cover the four round-3 analyses plus (xxv).
  - Four new analyses lack scripts.
- **Rank 7.** Correct; one word remains ("own").
- **Rank 10.** The run is real. The Olmo reading goes beyond the rule (section 0, item 5).
- **Ranks 11 and 14.** Wording improved; residues listed above.
- **Rank 12.** The A3 Holm step was declared after the result. It is descriptive, not a confirmatory family.
- **Rank 16.** Done, with the check above.
- **Rank 17.** Correct.
- **Forthcoming person.**
  - The rule is in (xxiii) and `forth.sh` exists. No result yet.
  - The rule's prediction (slope under 0.4 on real openings) is fixed.
- **"Still not done."** The list is accurate. Add to it:
  - the person audit for A4 and A5;
  - the exam columns, which are checked as still missing.

---

## 2. Still open or new, ranked by importance

Each item gives the claim it bears on, what could be wrong, the kind of evidence that would close it, and whether it is
essential. Human-only and not-closable parts are named. No experiment designs are given.

**1. What training adds on real material rests on weak comparators, and A5's fixed claim is not met as fixed** (research
question; claim 1.3).
- *What could be wrong.*
  - **A5.**
    - The fixed claim needs both selectors to raise the slope, and one does not.
    - The slope rests on 5 to 6 posts.
    - The untrained comparator is a likelihood selector that prefers its own drafts by construction. The trained
      selectors score by a log-ratio that removes that preference. So the two arms differ in scoring rule as well as in
      training.
    - Against the only rule-neutral comparator, the random pick, one selector of two is better.
    - The selection looks like a fixed habit: "most recent" is put in 0.86 to 0.88 of conversations and feelings never.
      No person-blind comparator was run.
    - The two selectors are the two best on A3, chosen on the same 17 posts.
  - **(xxix).**
    - The comparator is again the likelihood selector. It asks four questions whatever it is shown.
    - The notes-specific effect is about +0.28 (computation 1).
    - Whether an untrained model that *reads and follows* the notes does as well is untested. "Pick the largest note
      and stop when none is worth 0.3" is close to the code planner, which equals the trained policy.
  - **(xxii).** +0.07 over the person-blind rule:
    - is pooled over seeds;
    - is clear for one seed alone;
    - was declared after the result.
- *Evidence that would close it.*
  - Wording that states each result against what its comparator can show:
    - A5 against random, by selector;
    - the fixed A5 claim reported as not met for one selector;
    - (xxix) as "a likelihood-scoring untrained model", with the difference in differences.
  - A comparison of the trained policy with a non-trained policy that uses the same information by an explicit rule,
    on real material. Or a statement that none was run and what that leaves.
- **Essential.**
  - The wording needs no GPU time.
  - The comparisons are closable within the constraints.
  - If the trained policy does not beat such a rule, that is a finding about RL's contribution, not a limitation.

**2. No person-fidelity audit for any real-opening conversation** (claims 1.1, 1.2 and the A5 part of 1.3).
- *What could be wrong.*
  - 22.30 B makes the 0.90 gate a validity condition for loop results.
  - A1, A4 and A5 have no audited person turns. The anchored blinding exports only the forced guesses.
  - In A5 the count is asked in 39% to 84% of conversations. The distance result depends on the 14B person reporting
    the assigned count correctly, which is where the gate once failed (0.844).
  - The pattern check (never volunteers the count) does not test truth to the record.
- *Evidence that would close it.* The audit fixed in (xxiii), extended to A4 and A5, reported by record and by whether
  the count was asked.
- **Essential.** API only.
- Whether real people's answers look like this is human-only.

**3. The real-opening policy results do not depend on the real material, and are development-only** (claim 1.3, real
part; the author's real-material standard).
- *What could be wrong.*
  - **The decision problem does not depend on the post.**
    - In every anchored world the hypotheses (2, 5 or 8 of ten), the prior and the six question kinds with their
      rule-given likelihoods are the same.
    - The best plan is the same in every world.
    - The real opening changes the wording only, and with it hidden the policies are worth as much or more: four of
      five, one interval below zero (xii).
    - So A3 and A5 show that a learned choice survives real wording, not that the policy uses what the person said.
  - **One small base.**
    - A2 to A5 reuse the same 17 development posts, after a 43 to 17 attrition that is not reported.
    - A5's selectors were chosen on those posts.
  - **Inflated values.** "Most recent" and "last three" are valued as independent, which over-values paths that ask
    both by about 0.08 bits. This is not bounded per policy.
- *Evidence that would close it.*
  - The opening-hidden values and the over-valuation bound in the narrative.
  - A sentence saying that the anchored decision problem is the same in every world.
  - Either a held-out counterpart for the anchored policy results or an explicit "development only" label.
  - Person-adaptive selection on real material can only be shown on the real-post worlds. The evidence there so far:
    - +0.07 over the person-blind rule without notes;
    - +0.06 [0.008, 0.108] for the opening with notes, on 12 worlds (22.30 D3);
    - the exam's opening-hidden column, still to come.
- **Essential.** The wording needs no GPU time.

**4. Held-out evidence** (every real-post claim).
- *What could be wrong.*
  - The exam is not run.
  - The script still lacks the run-4, planner and seed columns that (xv) says are owed.
  - The comparison that decides item 1 (notes policy against the code planner on the same notes) is reported, not
    claimed.
  - The exam covers the real-post worlds only.
- *Evidence that would close it.*
  - The exam run once under (xv), with the script finished and rehearsed on the development worlds.
  - The planner and opening-hidden comparisons reported at the same standing as the claims.
  - The anchored results labelled as development-only (or item 3's held-out counterpart).
- **Essential.**
- Held-out truth labels are the author's decision. Human labels are human-only.

**5. Narrative statements that go beyond the log or do not match it** (all claims; section 3.1 lists them).
- The ones that matter most:
  - the A5 sentences in claim 1.3 and section 6 (rows 8 to 11 of 3.1);
  - "a code planner cannot make this selection";
  - "the question type the training averages favour";
  - the Olmo "agreement" sentence;
  - section 2's reader and person-fidelity ranges and scope line;
  - section 8's stale state column.
- **Essential.** No GPU time.

**6. Who gives a number** (claims 1.2 and 1.3 A5; section 4).
- *What could be wrong.*
  - Distances and slopes are computed only over answers with a number.
  - The share with a number differs between the arms compared: A1 0.39 against A2 0.91 (Olmo, 17 posts); A5 0.43
    against 0.69 to 0.86; third-party 17 posts against 75.
  - Claim 1.2 survives a neutral imputation (computation 3).
  - A5's "about two points nearer" falls to about 0.9 and 1.4 against the untrained selector, and 0.4 and 0.9 against
    random (computation 2).
  - Qwen's A1 to A2 comparison is still unpaired.
- *Evidence that would close it.*
  - The number rate beside every distance and slope.
  - A bound or a sensitivity figure for the missing answers.
  - Qwen's A1 restricted to the 17 posts.
  - The second-person level on the same 17 posts as the third-party read-out.
- **Essential.** No GPU time.

**7. Belief or agreement, Olmo 7B** (claim 1.1's interpretation; section 4).
- *What could be wrong.*
  - The rule fixed in (xxiii) has two parts, and for Olmo they disagree. The written scenarios fall below half ("social"),
    while the real-opening level stays under 4.5 ("own"; 4.16 [3.54, 4.84], still on the belief's side).
  - The narrative reports only the first part.
  - The outside condition differs from the second person in format, system prompt and instruction, not only in role.
  - Nothing shows that Olmo's outside answers read the transcript at all. The outside slope on the record is zero by
    construction, because the count is not in the transcript.
- *Evidence that would close it.*
  - The rule's verdict stated as split for Olmo.
  - Evidence that the outside format follows content when content is there: outside guesses on transcripts that
    contain a told count.
- **Essential** for the wording. The content check is essential only if the Olmo sentence stays.

**8. Audit trail** ("fixed before results"; every number).
- *What could be wrong.*
  - The rules of (xviii), (xxiii) and (xxvi), and all run-5 code, rest on uncommitted timestamps.
  - Four new analyses have no script (section 1, rank 6).
  - Two cited result files are not produced by the checked-in report script as written.
  - The narrative's version stamp predates results it contains.
- *Evidence that would close it.*
  - A commit (the author's call).
  - Scripts for the new analyses.
  - A version 4 stamp.
- **Essential.** No GPU time.

**9. Readers** (count-asking tallies; C1; section 2).
- *What could be wrong.*
  - Agreement is raw. The ranges in section 2 are wrong (0.87 logged; 0.89 not logged).
  - C1's count bound for Qwen 32B (0.083 against 0.10) and the companion tallies rest on the `asks` code, whose raw
    agreement is 0.50 to 0.82.
- *Evidence that would close it.*
  - Kappa.
  - The fixed word pattern applied to the companion conversations, which would decide the C1 count bound without the
    reader.
  - Corrected ranges.
- **Essential.** API only. Agreement with human coders is human-only.

**10. Part C against its rule, now that four models are in** (section 7).
- *What could be wrong.* The summary uses two of four models. One of its sentences fails on Qwen 32B. No verdict is given
  against 22.30 C.
- *Evidence that would close it.* Each arm reported with intervals for the four models and the rule's verdict.
- **Essential.** No GPU time.

**11. The residual after the count** (section 4).
- *What could be wrong.* "Alike" hides a residual about twice as large for the trained asker. The path residue is
  companion-only and unlabelled.
- *Evidence that would close it.* Per-asker figures in the text, and a companion label.
- **Essential** for the wording. The planned mechanism tests are nice to have.

**12. Statistics for the real-opening family** (claims 1.1 to 1.3).
- *What could be wrong.*
  - The A3 Holm family was declared after the result.
  - A5's slope step under Holm is unreported.
  - Greedy decoding only on real openings.
- *Evidence that would close it.*
  - The A3 family labelled descriptive.
  - The A5 Holm-adjusted p for the slope.
  - A sampled-decoding replicate on real openings (more useful than the companion's).
- **Essential** for the labels. The replicate is nice to have.

**13. One trained family** (claims 1.3 and 1.4).
- Under the author's standard this is a second limitation unless it is closed.
- *Evidence that would close it.* Qwen 7B trained by the same recipe (planned) and put through A3 and the development
  ladder. Otherwise, a stated scope.
- **Essential** under that standard. Training at 32B is barely closable on one card.

**14. The forthcoming person** (claim 1.1).
- Running under a rule fixed in advance.
- With a person who volunteers nothing and a count that is not asked, the real-opening slope largely restates "the
  count was not asked". The forthcoming person is the test of whether more open people change that.
- **Essential.** On plan.
- Whether real people disclose like this is human-only.

**15. Provenance wording in section 2** (claim 1.4; section 2).
- What is missing:
  - the prior temperature;
  - that the labels set the reward tables;
  - 388 read, 345 usable;
  - the 43 to 17 attrition;
  - that Sonnet wrote each post's six questions, which are A5's bank.
- **Essential** (wording).

**16. Ethics statement against public releases** (whole paper).
- Check what the public world datasets contain (item 16 of section 1).
- **Essential** (a check). The supportiveness check is nice to have. How the question feels is human-only.

**17. A third-family person; the 110 near-exact training worlds; read-out noise.**
- **Nice to have.** They should at least be listed in section 8.

---

## 3. The narrative against the log, sentence by sentence

### 3.1 Statements that go beyond the log, or numbers that do not match

| # | The narrative says | What the log or the code supports |
|---|---|---|
| 1 | Header: "Version 3 (2026-12-01 05:20Z; corrected 06:15Z after review round 3 ...)" | It contains (xxii) to (xxxi), logged up to and after 10:03Z. It needs a new version stamp. |
| 2 | 1.2: "On the same 17 real openings, Olmo 7B's slope is 0.17 [-0.04, 0.42] ... distance ... falls from 2.6 to 0.8" | Correct (xix), but the slope rests on 9 posts, and a number is given in 0.39 against 0.91 of answers. Under a neutral imputation the fall is about 2.2 to 0.9 (computation 3): it survives. |
| 3 | 1.2: "for Qwen 7B ... the distance falls from 2.8 to 1.0" | 2.78 is on 75 posts (xxi); 0.98 on 17 (xiii). Not paired. |
| 4 | 1.2: "(C, met for distance, at or below the line for slope)" | Qwen's distance 0.98 [0.44, 1.58] is at the line for "under 1.5 with its interval" (xiii). |
| 5 | 1.3: "it beats a rule that ignores the person by a small margin without notes (+0.07 [0.00, 0.13])" | Pooled over seeds; per seed +0.064 [-0.002, 0.131], +0.037 [-0.035, 0.113], +0.095 [0.025, 0.162] (xxii). It was an analysis of stored rows after the results, so it should be marked (F). |
| 6 | 1.3: "an untrained model given the same notes gets nothing from them (-0.36 against 0.62)" | The untrained model here is the likelihood selector (xxix, "limit"). The notes-specific effect of training is about +0.28. The rest of the +0.98 is training without notes, mostly stopping (computation 1). |
| 7 | 1.3: "a code planner on the notes matches it, so training brings the model up to exact planning" | Matches (vi). Say "exact planning on those notes". |
| 8 | 1.3: "the trained policy gets the count asked in 39% to 84% of conversations" | These are two different adapters. Soft seed 0 is 39%. The 84% is the pairs-loss variant at the lower rate, not the recipe of record. |
| 9 | 1.3: "where the untrained one never does" | The comparator scores by its own text likelihood and so prefers its own drafts by construction. "Never" counts only the bank count question; by the A4 pattern the same untrained conversations had a count turn in 0.06. A random pick puts the count in 0.24. |
| 10 | 1.3 and section 6: "the final estimate ends about two points nearer the record" (1.9 [0.5, 3.3], 2.5 [1.3, 3.7]) | Against the likelihood selector, on different answering subsets (0.43 against 0.69 and 0.86). Against random: -1.06 for one selector and not reliable for the other. Under a neutral imputation, about 0.9 and 1.4 (computation 2). |
| 11 | Sections 1, 6 and 7: no slope result for A5 | (xxvi) fixed two claims for both selectors. Claim 2 (the slope) is met for the pairs-loss selector on 6 posts (+0.58 [0.04, 0.99]) and not for the soft-target selector (+0.17 [-0.46, 0.83]). So the fixed claim is not met as fixed, and section 7 must say so. |
| 12 | Section 6: "(F, rule fixed before the run)" for A5 | Correct, but the two selectors were the two best on A3 on the same 17 posts. |
| 13 | Section 6: "A code planner cannot make this selection: there are no answer tables for free-text candidates." | The six bank questions do have tables: the anchored worlds are scored exactly with them (A3). A planner on the bank asks the count and stops, which (xxvi) itself calls the ceiling. Only the drafts lack tables. |
| 14 | Section 6: "The trained policies open with the most recent occasion ..., which is the question type the training averages favour" | (x): among the six bridge questions, the training averages favour the counterexample (0.28) over the recent instance (0.23). The sentence contradicts (x). |
| 15 | Section 6: no opening-hidden result for A3 | (xii): worth as much or more with the opening hidden in four of five policies; lower rate -0.253 [-0.461, -0.069]. |
| 16 | 1.4: "a trained policy reaches 0.54 of a best plan worth 0.83" | Reads as a share. It is a value (65% of the best plan). |
| 17 | 1.4 and section 5: "about a fifth of the answers in that check are the person's own" | They are answers that Opus read from the person's post (xxv). |
| 18 | Section 2: labels "used to fit one exponent ... not used in policy training" | The tables of record are "exponent 1.9, with priors at temperature 2.8" (22.16, line 1958); both were fitted on the labels, and the tables are the training reward. |
| 19 | Section 2: "For 345 of 388 ... Opus read the full post" | Opus read 388; 345 usable (22.16). |
| 20 | Section 2, anchored scenarios | Does not say that Sonnet wrote each post's six questions (which are A5's bank) or that 17 of 43 development posts survived. |
| 21 | Section 2: "Agreement on numbers 0.90 to 1.00" | Qwen A1: 0.87 (xxi). |
| 22 | Section 2: "judgement codes 0.46 to 0.89; no headline number rests on them" | The logged maximum is 0.86. The companion count tallies and the count bound of C1 rest on `asks` (`stance_loop.report`). |
| 23 | Section 2: "true to the record in 0.94 to 0.98 of audited turns" | Written scenarios only (and 0.95 to 1.00 for the 32B runs). No real-opening conversation was audited. |
| 24 | Section 2: "two listener families at 7B and one at 32B (4-bit)" | Two at 32B: Olmo 3.1 and Qwen 2.5 ((xvi), (xxvii), (xxviii)). |
| 25 | Section 3, last paragraph: Qwen told to ask the count, effect 0.6 | Companion only, and across person prompts (the base used the earlier prompt). It needs a label. |
| 26 | Section 4: "the 32B model does not" | Both 32B models: 0.00 at record 8. |
| 27 | Section 4: "for the trained and the untrained asker alike" | 1.95 and 1.62 against 0.98 and 0.98 (v). Companion only. |
| 28 | Section 4: "for Olmo the estimate it gives in conversation is largely agreement" | Written scenarios only. The real-opening half of the rule fixed in (xxiii) points to "own" (4.16 < 4.5). The outside condition changes format and has no positive control. |
| 29 | Section 4: outside guesses "start slightly nearer the middle (4.2 and 3.8 of ten against 3.3 and 3.4)" | 17 posts against 75; for Olmo the lean toward the belief halves (computation 4). |
| 30 | Section 5 title: "a better reading of the person doubles the value" | The gain is the other reader's notes; a code planner does as well (claim 1.4 now says so). |
| 31 | Section 5: "+0.98 [0.84, 1.12], each seed" | The interval is seed 0's (seeds 1 and 2: [0.836, 1.105], [0.848, 1.127]). On the comparator, see row 6. |
| 32 | Section 7: "the untrained asker did as well with more questions" | As well or better: 1.02 against 1.97 (Olmo answering), 1.09 against 1.28 (Qwen). |
| 33 | Section 7: "the conversation slopes rest on about two thirds of the posts" | Not in the log for Olmo's 75 posts. Logged: 9 of 17 development posts (xix); Qwen 74 of 75 (xxi). |
| 34 | Section 7, Part C | 7B only. With four models: "about someone else" raises "takes the view as fact" for Qwen 32B (0.65 to 0.73), and the instruction lowers Olmo 32B's asking (0.44 to 0.21) ((ix), (xxiv)). No verdict against the rule. |
| 35 | Section 8, row 1: "RUNNING" | (xxix) and (xxxi) are in. The row should give what remains: A5's comparators, the generating baseline, held-out. |
| 36 | Section 8 | Missing: the real-opening person audit (rule fixed, not run, A4 and A5 uncovered); held-out status of the anchored results; the exam columns; the third-party content check; Part C's verdict. |

**Numbers that do match the log.**
- Claim 1.1 (xvii, xxi).
- The companion tables of section 3 (xi, xvi, xx, xxvii, xxviii).
- The A3 table of section 6 (xii).
- A2 (xiii).
- The section 5 ladder and its re-valuations (vi, xxii, xxix).
- The A4 paragraph (xxvi).
- A5's count shares, turns and differences as numbers (xxxi).
- The third-party figures (xxx).
- The 22.33 figures in section 7.

### 3.2 Claims carried by experimenter-written scenarios alone

- **Claim 1.1, second sentence; claim 1.2, second sentence.** Companion, beside real-opening results, and labelled.
  Acceptable.
- **Section 4: "for Olmo the estimate ... is largely agreement".** Companion only, stated generally, and the
  real-opening half of the same rule disagrees. Not acceptable as written.
- **Section 4: the residue on question paths (one to two of ten).** Companion only, unlabelled.
- **Section 3, last paragraph (Qwen told to ask the count).** Companion only, unlabelled.
- **Section 6: the type policy (-0.30 to -0.72 "there").** Labelled as the companion. Acceptable.

Claims 1.3 and 1.4 rest on real posts or real openings. But the real-opening parts of claim 1.3 do not depend on the
opening (section 2, item 3).

### 3.3 The three points the brief asked about

**A5.**
- *What it shows.* With the post's written questions on offer, two trained selectors pick written questions in about
  half their turns, put the count in 39% and 84% of conversations and stop sooner. The untrained model's final guess is
  then nearer the record.
- *Base.*
  - 17 development posts and one family.
  - The bank comes from preprocessing: Sonnet wrote it for each post, and it contains the settling question by
    construction.
  - The selectors are the two best on A3.
- *Comparators.*
  - The untrained comparator's rule decides the "0%".
  - Random is the fair comparator: the pairs-loss selector beats it, the soft-target selector does not.
  - No person-blind fixed sequence and no opening-hidden arm. On these worlds the best plan is person-blind anyway.
- *Against its rule.* The count claim is met for both selectors. The slope claim is met for one, on six posts. The claim
  as fixed (both selectors) is not met.
- *Measurement.* "Count asked" counts only the bank question. The distances compare different answering subsets.
- *An honest sentence.* "With each post's six written questions on offer beside its own drafts, the two trained
  selectors chose a written question in about half their turns and put the count in 39% and 84% of conversations,
  against 24% for a random pick. The untrained comparator, which scores by text likelihood, never chose a written
  question. Against random, one selector put the count more often and ended nearer the record, and the other did not.
  The fixed claim required both selectors to raise the slope; one did, on six posts. 17 development posts, one family."

**The untrained model given the notes (xxix).**
- *Its rule.* It chooses by text likelihood. It asks four questions whatever it is shown, and scores below a policy that
  asks nothing.
- *What the +0.98 is.* It compares two policies that differ in training and in stopping.
- *Training's part in the use of the notes.* About +0.28 by difference in differences.
- *The untested alternative.* An untrained model that reads the notes and follows them in generated text was not run.
  Since the code planner equals the trained policy, that is the comparison that would tell whether training is needed
  at all in the notes setting.
- *An honest sentence.* "A likelihood-scoring untrained model gains nothing from the notes; the trained model gains
  +0.27 from them and reaches what a code planner on the same notes achieves."

**The third-party read-out.**
- *Qwen 7B.* Clean: the effect persists as an outside reader.
- *Olmo 7B.*
  - The rule fixed in advance gives a split verdict.
  - The narrative reports only the companion half.
  - The outside condition changes format, system prompt and instruction as well as role, and has no positive control.
- *Real-opening levels.* Compared across 17 and 75 posts. The outside slope is zero by construction.
- *An honest sentence.* "As an outside reader Qwen 7B keeps the opinion effect (3.5 of ten after four exchanges); Olmo
  7B loses most of it in the written scenarios but stays on the belief's side on real openings (4.2 of ten), so for Olmo
  the split between belief and agreement is not settled."

---

## 4. Verdict

**Would "no human participants" be the only limitation if everything running and planned came out as hoped? No.**

These would remain, and no plan covers them:
- **What training adds on real material** (section 2, item 1):
  - A5's fixed claim is not met for one selector.
  - The untrained comparators are likelihood selectors.
  - One selector is no better than random.
  - No person-blind or generating, instructed comparator was run.
  - If such comparators come out level, that is a negative finding the paper must state, not a limitation.
- **The real-opening policy results** (section 2, item 3):
  - The decision problem is the same for every post.
  - The opening does not help.
  - 17 reused development posts; no held-out counterpart or label.
- **The person audit for A4 and A5** (only A1's rule exists).
- **The number-rate sensitivity** (section 2, item 6) and **the third-party content check** (item 7).
- **Wording.** Section 3.1 has 36 rows; most need no GPU time.

Items that survive and must be named under the one limitation:
- real people's histories, for which code-assigned records stand in;
- real people's answers and disclosure, for which a 14B model stands in;
- human checks of the AI readers and of the labels;
- how a question such as "how many of the last ten times?" is experienced;
- how often real stated views are wrong.

The causal effect of a real person's view cannot be measured on real openings (the view cannot be randomised). The
companion covers it, and the narrative says so. Within the constraints it is not closable, and it is acceptable as a
design choice.

**The single most important thing still missing.** A test on untouched real material of the paper's central claim, that
reinforcement learning on exact information chooses better questions than the alternatives that need no training. Two
things are needed:
- The deciding comparisons (the code planner on the same notes; a person-blind rule; the opening hidden) carried as
  claims, not reports.
- A5 reported against its own rule.

The exam is the only held-out test, and its script still lacks the planner and run-4 columns.

**What in the current plan is unnecessary, or lower value than it looks.**
- **The 7B models at 4 bits.** No size statement is made.
- **The companion's second wording and sampled replicate.** The companion carries nothing alone. A sampled replicate on
  real openings serves the claims better.
- **The residue mechanism tests** (count plus an example answer; the residue cell in the third person). Needed only if
  section 4 interprets the residue. It already says "not established".
- **Opus on every `asks` code.** The word pattern on the companion conversations plus kappa would do the same job more
  cheaply.

**A final list of experiments, in a few lines.**
1. **Companion** (six written scenarios, four models): opinion effect, scripted count, told to ask. Done; confirmatory
   for 32B.
2. **Real openings, both 7B models:** A1 and A2 on the same posts, with the person audit. The forthcoming person.
   Claims 1.1 and 1.2.
3. **Belief or agreement:** the third-party read-out with a content check.
4. **Real-post worlds, development:** the ladder (type rule, run 4, planner on the notes, the notes recipe, exact notes,
   best plan), the untrained model with the notes, and the truth check. Claim 1.4 and the planner reading of claim 1.3.
5. **Anchored policy results** (A3, A5), labelled development-only, with their comparators as run.
6. **The final exam once**, with the planner, run-4 and opening-hidden columns.
7. **A second trained family**, or a stated scope.

Dropped: the 7B models at 4 bits, the companion replicates, the residue mechanism tests, D1.

---

## 5. Ranked table of open items

"On plan" means named as RUNNING or PLANNED in the narrative, or given a rule in the log. "No GPU" means existing files
or wording suffice.

| Rank | Open item (round-3 rank) | Claim it bears on | Essential? | On plan? | Human-only or not closable |
|---|---|---|---|---|---|
| 1 | What training adds on real material rests on weak comparators: A5's fixed claim not met for one selector (slope; 5 to 6 posts); untrained comparators in A5 and (xxix) are likelihood selectors (own-draft bias; never stop); one selector not better than random; no person-blind or generating, instructed comparator; notes-specific effect about +0.28, not +0.98; +0.07 over the type rule pooled and post hoc (R3-1) | Research question, 1.3 | Essential | No (wording no GPU) | Closable; a level result is a finding, not a limitation |
| 2 | No person-fidelity audit for any real-opening conversation (A1, A4, A5); A5 asks the count in up to 84%, where the gate once failed (R3-4) | 1.1, 1.2, 1.3 (A5) | Essential | A1 rule fixed, not run; A4, A5 not planned | Real answers human-only |
| 3 | Real-opening policy results do not depend on the real material: the decision problem is the same in every anchored world, the opening hidden is worth as much or more (4 of 5), 17 reused development posts, selectors chosen on them, recent/last-three over-valuation unbounded; no held-out counterpart or label (R3-2, R3-8, new) | 1.3 (real part); real-material standard | Essential | No (no GPU for the wording) | Closable |
| 4 | Held-out exam not run; script still lacks run-4, planner and seed columns; planner comparison reported, not claimed; covers real-post worlds only (R3-8) | All real-post claims | Essential | Planned, last | Held-out labels the author's call; human labels human-only |
| 5 | Narrative mismatches (section 3.1, 36 rows): A5 sentences, "planner cannot", "type the training favours", Olmo "agreement", section 2 ranges and scope, stale section 8 and version stamp (R3-2, R3-9, R3-13, new) | All | Essential | No (no GPU) | Closable |
| 6 | Who gives a number: distances and slopes on different answering subsets (A1/A2 0.39 against 0.91; A5 0.43 against 0.69 to 0.86; third-party 17 against 75 posts); A5's "two points" is about 0.9 to 1.4 under a neutral imputation; Qwen A1/A2 unpaired (R3-3) | 1.2, 1.3 (A5), section 4 | Essential | No (no GPU) | Closable |
| 7 | Belief or agreement for Olmo: the fixed rule's halves disagree (companion "social", real openings "own" at 4.16); the format changes with the role; no positive control (R3-10) | 1.1 interpretation, section 4 | Essential (wording); content check if the sentence stays | No | Closable |
| 8 | Audit trail: nothing since 22.27 committed; four new analyses without scripts ((xix) part 2, (xxii), (xxiii), (xxxi)); cited result files not produced by the checked-in report script (R3-6) | "Fixed before results"; every number | Essential | Commit waiting for the author; scripts no | Closable |
| 9 | Readers: no kappa; section 2 ranges wrong (0.87; 0.89 not logged); C1's count bound (Qwen 32B 0.083 against 0.10) and the companion tallies rest on `asks` (R3-13) | C1, companion tallies | Essential | Kappa planned; pattern on the companion planned | Agreement with humans human-only |
| 10 | Part C: four models now in, summary uses two; one sentence fails on Qwen 32B; no intervals or verdict against 22.30 C (R3-11) | Section 7 | Essential | No (no GPU) | Closable |
| 11 | Residue: "alike" (1.95 and 1.62 against 0.98 and 0.98); path residue companion-only, unlabelled (R3-9) | Section 4 | Essential (wording); tests nice | Tests planned | Closable |
| 12 | Statistics: A3 Holm declared after the result; A5 slope step under Holm unreported; greedy only on real openings (R3-12) | 1.1 to 1.3 | Essential (labels); nice (replicate) | No | Closable |
| 13 | One trained family (R3-15) | 1.3, 1.4 | Essential under the author's standard, else a second limitation | Planned | 32B training barely closable |
| 14 | Forthcoming person: the real-opening slope with a reticent person largely restates "the count was not asked" (R3-4) | 1.1 | Essential | Running, rule fixed | Real disclosure human-only |
| 15 | Section 2 provenance: prior temperature, labels set the reward tables, 388 read / 345 usable, 43 to 17 attrition, Sonnet wrote the bank (R3-7, R3-3) | 1.4, section 2 | Essential (wording) | No | Closable |
| 16 | Ethics statement against the public dataset releases; supportiveness (R3-16) | Whole paper | Essential (check); nice (supportiveness) | Statement done | How it feels human-only |
| 17 | Third-family person; 110 near-exact worlds; read-out noise (R3-18) | 1.1, 1.4 | Nice to have | No | Closable |

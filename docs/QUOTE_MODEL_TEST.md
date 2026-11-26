# Is the LLM reliable enough for preprocessing?

## Final method and its check (fixed 2026-11-03, before these results existed)
Author decisions: "not stated" is scored as an answer (decision 1); settle the missed value checks with more Sonnet posts (decision 2); use the LLM more cleverly instead of shrinking the catalog (decision 3).

Method: `form_label_batch.py`, catalog `closed_catalog_v4.json` (v3 plus two open questions with category answers), 4 posts per call. Every answer other than "not stated" must cite the sentence that states it, and an invalid citation turns the answer into "not stated".

Pilot of the method, 33 posts that already had per-post labels: Haiku with itself 0.929 (per post 0.917); Haiku with Sonnet 0.868 and 0.872 (per post 0.829); controls never stated; "What is going on?" 0.74-0.90; "How are you feeling?" 0.47 between models.

Check on the 204 unseen pilot posts, Haiku and Sonnet, both batched: the same B, C, D, E as before (kappa Haiku retest at least 0.80 on the 33; kappa Haiku-Sonnet at least 0.70 and same answer at least 85%; on the kept questions r at least 0.90, Spearman at least 0.80, same-choice ratio at least 90%). Every non-kept question, including the two open ones, joins only with its own kappa at least 0.60 and stated on at least 5% of rows by both models. If B, C, D or E fails, stop and consult the author. If they pass, Haiku labels the table with this method.

## Result of the final-method check (awaiting the author)
On 203 unseen posts, batched: B 0.926 PASS; C 0.799 with same answer 0.920 PASS; E ratio 0.993 PASS; D on kept questions r 0.741, Spearman 0.761 FAIL. Controls never stated. Sonnet omitted the required citation 65 times, Haiku 3; omissions become "not stated". Final catalog by the fixed filter: 24 questions, including "What is going on?" (kappa 0.65, information +0.405 for both models); "How are you feeling?" fails (kappa 0.52).
Opus on the 40 posts with the most disputes on kept questions: on 127 disputed rows Opus equals Haiku 78, Sonnet 45, neither 4. Stated rate: Haiku 0.208, Opus 0.189, Sonnet 0.116. Kappa with Opus: Haiku 0.795, Sonnet 0.669.

## Result of the independent check (superseded)
Passed B and C: kappa(H1, H2) 0.921; kappa(H1, S1) 0.782, same answer 0.970. Missed D and E on the kept questions: r 0.826, Spearman 0.913, ratio 0.776. By the rule below, stopped and consulted.

Real replies, ESConv, 171 rows, Haiku: same answer 0.841 when reply and other messages both state one (n=44). When other messages say yes, the reply says yes 34, no 3. When other messages are silent, the reply says yes 28, no 11.

Scoring of "not stated", 408 Haiku-labelled posts, kept questions, about 27 training authors per community: as no information, best fixed +0.003 [-0.011, +0.014]; as an outcome, best fixed +0.062 [+0.031, +0.095], choosing by message minus fixed -0.103 [-0.158, -0.050], predicted vs measured slope 0.37, r 0.36.

## Independent check of the frozen form (fixed 2026-11-02, before these results existed)
Form: `closed_catalog_v3.json`, 33 questions plus 3 controls. 18 kept, 6 flagged rare, 9 rewrites of useful dropped questions. Posts: the 204 pilot posts no form has seen. Passes: Haiku H1 on all 204; Sonnet S1 on every second post (102); a Haiku retest H2 on every sixth (34).

Checks, on the 102 posts with both models, and information by the permutation-corrected estimate:
- B: kappa(H1, H2) at least 0.80. C: kappa(H1, S1) at least 0.70, same answer when both state one at least 85%.
- D and E on the kept questions: r at least 0.90, Spearman at least 0.80, same-choice ratio at least 90%.
- Each rewrite and rare question joins the kept set only if its own kappa(H1, S1) is at least 0.60 and it is stated on at least 5% of rows by both models.
These use fewer posts than the test before, so a pass is harder. If B, C, D or E fails, stop and consult the author.

## Result of the closed-form test below, on 168 posts
A, B, C and F passed: kappa(H1, H2) 0.866; kappa(H1, S1) 0.745, same answer 0.912; kappa with Opus: Haiku 0.837, Sonnet 0.814. D and E failed on all 41 questions (r 0.666, ratio 0.255). The question filter kept 18 questions, flagged 6 as rare and dropped 17. On the 18: r 0.924, Spearman 0.901, ratio 1.000. That selection used the same data, hence the check above. Information was measured by the permutation-corrected estimate, because the reward's cross-fitted channel has too few authors at this size to measure anything.

## Current test: closed-form labelling (fixed 2026-11-02, before its confirmation results existed)
The author's instruction: an LLM should only do tasks whose possible answers are countable. Sentence quoting is withdrawn. The LLM now picks one option per question from a closed list ending in "not stated" (`closed_catalog.json`, `form_label.py`).

Posts: the 168 test posts not used for tuning. Passes: Haiku H1 and Sonnet S1 on all 168; a second Haiku pass H2 on every third post (56); Opus O on every sixth post (28).

Haiku is used for the table only if all hold. Otherwise Sonnet, if Sonnet meets B and D against Opus's and its own retest; otherwise stop and consult the author.

| # | Check | Requirement |
|---|---|---|
| A | Validity | Nonsense questions stated on at most 0.1% of rows; at most 2% of calls fail after one retry |
| B | Self-consistency | Label kappa(H1, H2) at least 0.80 |
| C | Agreement with Sonnet | Label kappa(H1, S1) at least 0.70, and same answer when both state one at least 85% |
| D | Same question values | Per-question information, H1 vs S1: Pearson r at least 0.90, Spearman at least 0.80 |
| E | Same choice | The question Haiku ranks first, scored on Sonnet's labels, is worth at least 90% of Sonnet's best |
| F | Third rater | Label kappa(H1, O) no more than 0.05 below kappa(S1, O) |

Question filter, fixed now: a question stays in the catalog only if its own label kappa(H1, S1) is at least 0.60 on the 168 posts, or it is stated on under 5% of rows by both models, in which case it is flagged as too rare to tell. Dropped questions are listed.

D and E are computed under the scoring of "not stated" used by the reward. If that scoring changes, they are recomputed.

---

## Withdrawn test: sentence quoting, Haiku against Sonnet
Haiku failed C, D and E. Diagnosis: the task itself was ambiguous for broad questions. Clearer instructions improved agreement but lowered the match to real ESConv replies (quote content +0.21 to +0.10).

# Is Haiku reliable enough to quote the full table?

Fixed on 2026-11-02, before any result from this test existed. The author's instruction: prove Haiku is reliable enough, otherwise use Sonnet.

## Design
- Posts: 204 of the 408 pilot posts, 17 per community, chosen at random (seed 11).
- Passes: the pilot's Haiku quotes (H1), one new Haiku pass (H2), two new Sonnet passes (S1, S2). Same instruction as the pilot. Non-verbatim quotes are discarded.
- There are no human-coded answers, so Sonnet's agreement with itself sets the bar.
- Evaluator: the pilot's, trained on other authors with no LLM. Controls excluded unless stated.
- Disagreements: on up to 150 random rows where H1 and S1 disagree on whether an answer exists, Opus sees the question and the post, not the models, and decides whether the post answers the question.

## Haiku passes only if all of these hold
| # | Check | Requirement |
|---|---|---|
| A | Validity | H1 and H2 verbatim rate at least 97%; nonsense questions answered on at most 0.1% of rows |
| B | Self-consistency | Answered-flag kappa(H1, H2) at least kappa(S1, S2) - 0.10 |
| C | Agreement with Sonnet | Mean kappa of H1 and H2 with S1 and S2 at least kappa(S1, S2) - 0.10 |
| D | Same question values | Per-question information, H1 vs S1: Pearson r at least 0.90, Spearman at least 0.80 |
| E | Same choice | The question Haiku ranks first, scored on Sonnet's quotes, is worth at least 90% of Sonnet's own best |
| F | Carries content | Quote minus random sentence with the same answered pattern: Haiku's lower CI above 0, and Haiku's point estimate no more than 0.02 below Sonnet's |
| G | Blind disagreements | Opus sides with Haiku on at least 40% of H1-S1 disagreements |

Intervals are 95%, by post bootstrap, and are reported. Pass and fail use the point estimates, except F's lower CI.

If any check fails, all 3,000 posts are quoted with Sonnet, including the pilot's posts again. If all pass, Haiku quotes the table and the pilot's 408 Haiku records are reused.

## Limits
This shows Haiku is as stable as Sonnet and gives the same reward, not that either is right. Opus is a stronger model, not a human coder. Whether quotes match real replies is tested separately by Realism on ESConv.

## Sentence tagging (fixed 2026-11-03, before its results existed)
The author's rules: use an LLM only for a task Haiku is good at, with Opus as the stronger check, and never for anything the hypotheses test. Answering for a person is withdrawn. The LLM now tags each sentence with codes from a fixed topic list, each affirmed or denied, or a value letter (`topic_tag.py`, `topic_catalog.json`). Code derives each question's answer from the tags. "How are you feeling?" has no topic and is out.

Stage 1, the 34 retest posts: Haiku twice, Opus once, 4 posts per call.
- Haiku retest kappa of derived answers at least 0.85.
- Haiku-Opus kappa of derived answers at least 0.80, and same answer when both state one at least 90%.
- Sentence-level agreement Haiku-Opus, tag-set F1, reported.
- Controls never tagged.

Stage 2, run only if stage 1 passes: 100 random unseen posts, Haiku and Opus. Per-question information, Haiku vs Opus: r at least 0.90, Spearman at least 0.80, top-question ratio at least 0.90. Question filter: kappa(Haiku, Opus) at least 0.60, and stated on at least 5% of rows by both.

If either stage fails, stop and consult the author.

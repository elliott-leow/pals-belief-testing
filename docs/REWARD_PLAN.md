# Plan: determining the RL reward (v18, reward only; supersedes v17)

**Status: under this plan's own rules, the pilot says stop, and the table as written pays nothing. Two gates fail: Placebo and Band reliability (Step 5). RL goes ahead only if the author explicitly overrides both, on the terms stated there. All pilot Value figures below are under that override.**

Built around the author's research notes (30 Oct 2026): single-turn, bounded domain, finite catalog first, conservative CEIG, frozen evaluator, GRPO.
Constraints: real datasets; no new human collection, so no IRB; LLMs allowed in preprocessing only, never during training or as a judge of replies; no deterministic parser; RL on information is mandatory.

## The reward
For a real conversation history D in turn band b, and an action t (a catalog question, or CONTINUE, a reply with no question):

v(t, b) = LCB( standardised gain of t minus CONTINUE, in band b ) - lambda
r(t, D) = v(t, b) / s          if cell (t, b) is supported and band b passes its reliability gate
r(t, D) = min(v(t, b), 0) / s  if cell (t, b) is supported and band b fails the gate
r(t, D) = -u / s               if cell (t, b) is unsupported
r(CONTINUE, D) = 0

The standardised gain is what asking type t adds over a reply with no question, across all histories in the band (Step 4). The reward depends only on (t, turn band), both visible to the policy. Y enters only offline, in estimating the table. Every value is computed before RL and stored. During RL the reward is a lookup: no LLM, no parser, no model call. The action is known from the token path under a closed mask.

Declared departures from the notes:
- CONTINUE is not the notes' silent STOP. Real non-question turns also draw information (+0.055 nats on average), so paying asks against 0 would reward information the reply would bring anyway: 84% of rows would pay (80% tables) rather than the 14% below. The reward is what asking adds. A silent STOP has no observed outcome in this data.
- Randomisation is replaced by Step 2, because new collection is ruled out.
- A fresh human audit is replaced by held-out real replies (Step 6).
- lambda is a late-turn floor (Step 4), not a measured burden: this data has no burden measure outside seeker feedback, which stays out of the reward.

## Step 1: dataset
Base: ESConv (1,300 real support chats, academic use only). Sensitivity: FailedESConv, the released low-quality chats, because ESConv was filtered on post-chat ratings. 13,747 rows after merging consecutive turns; 2,920 question rows.
- D: everything the seeker has said before a supporter turn, verbatim. Y: the seeker's own pre-chat free-text situation, written before the chat, among K = 8 candidates: the true one plus 7 from other dialogues with the same problem type, averaged over 5 distractor draws. The uniform prior is by design, given problem type.
- q: the supporter's real turn, with the supporter's own strategy label "Question" and a question mark (a preprocessing filter that drops about 250 labelled turns; it never runs in training). A: the seeker's next turn, verbatim. Nothing in D, q, A or Y is rewritten or generated. No LLM-generated answers, even extractive ones: that would bring back a simulator.
- LLM preprocessing, offline, once: (a) assign each real question to a catalog type; the author checks a random 100; (b) write paraphrases, used only in a test. K-means types are the no-LLM comparison. The number of types is fixed before the final fit, by the gates on development folds: on K-means, 12 types pass raw-mean reliability and Value, though not reliability on the paid quantity; 30 types pass neither.
- Catalog wording: for each type, one real supporter question that does not depend on specifics, shown verbatim (the notes' rendering layer).
- Split by dialogue. Worker IDs are not public, so a repeat seeker can cross splits.

ClariQ/Qulac (the 30 Oct memo's recommendation) were tested and rejected for the reward. They have the crossed structure the notes want, but gain tracks answer length (Delta -0.09 under 3 tokens, +0.86 otherwise), near-duplicate questions do not reproduce each other's scores (r -0.05 vs +0.04 for unrelated pairs), and type differences are small and unstable (SD 0.06, split-half r +0.12 to +0.32). Annotators reveal the facet whatever is asked.

## Step 2: identification
CEIG(t|D) = I(Y; A(t) | D) is identified under:
- Exchangeability: Y was written before the chat and the supporter chooses from the transcript alone, so Q is independent of Y given D. The paper does not say whether supporters saw the survey. Data check: at most 3 of 1,300 first supporter turns use two or more situation words the seeker had not yet said, depending on the stop list, and those found are generic.
- Positivity: enforced. Reward exists only in supported cells. Propensities are estimated by band from training rows, not known.
- Consistency: tested by the wording gate.
- Y fixed: pre-chat, so a question cannot change it.
The reward conditions on the turn band, not on all of D, and this is confounded: supporters ask the paying question after replies that revealed little (Placebo gate fails). So exchangeability given the band is false, and the claim needs the assumption in Step 5. A raw cell mean would be inflated, so the table uses the standardised estimate instead. Within-D contrasts cannot be tested, because each history has one real question. The matched tests are probes, not proof.

## Step 3: evaluator
- f0(y|D), f1(y|D,q,a): conditional logits over the K candidates on TF-IDF cosines (D, reply, question and products), nested, fitted only on other dialogues. No LLM and no pretrained model.
- Realised gain per row: Delta = log f1(Y|D,q,a) - log f0(Y|D). By the notes' identity, E[Delta] = I + KL(p0||f0) - KL(p1||f1), so a poor f0 can inflate it. The f0 is weak: a richer one removes 0.20 nats. Inflation looks small, since question text alone adds +0.0015 and reply words already in D add +0.0075, and these controls are gates.
- Answer channel (the design's P(A|Y,D,do(q))): S = log f1 - log f0 is the low-dimensional response score; P(S | candidate true or false, cell) is a Gaussian mixture on evaluator folds, with EIG by quadrature. It is the answer-calibration test and the cross-check on cell values. The log-score form is primary because the channel has more free assumptions on so few replies; the notes ask for both to be compared.
- Sensitivity scorer: the same logits plus offline NLI features from a small pretrained entailment model, computed before RL only and never in the reward. It shares the first scorer's features (row correlation 0.949), so it is a sensitivity check, not an independent outcome. This data has no outcome independent of log score.
- Algebraic checks, latent embeddings and Blackwell ordering stay for later extensions, as the notes recommend.

## Step 4: the reward table
Settings are fixed from now on. They were chosen after seeing all dialogues in the pilot, so the rerun on the LLM catalog is the first clean test of them, and even that reuses these dialogues.
- Turn bands: 1-3, 4-7, 8-13, 14+. No other context: an earlier version also used the uncertainty of f0, which contains Y through the candidates.
- Estimate: within each band, split training rows into 9 strata by terciles of H(f0) and of words the seeker has said. In each stratum take mean Delta of type t minus mean Delta of CONTINUE, then weight by the stratum's share of all the band's rows, because a policy asks in every row of a band, not only where supporters chose to. A stratum with fewer than 3 rows of t or of CONTINUE contributes 0. Strata are used in estimation only. H(f0) is not purely a measure of disclosure, because the candidates contain Y's text.
- Supported: at least 40 training rows. LCB = estimate - 1.64 * SE, combining dialogue-clustered stratum SEs, so a question must clear its own uncertainty.
- Band reliability, on training rows, on the quantity paid: type effects, as gain minus CONTINUE within the table's strata, correlate between dialogue halves, mean r >= 0.5 and 5th percentile >= 0.2. A failing band keeps its negative cell values and cannot pay above 0, so measured gain is not punished as if it were unsupported.
- lambda: upper bound of question minus CONTINUE gain in the 14+ band, floored at 0.001, set on training folds (pilot 0.008-0.019 nats).
- u: the larger of the 90th percentile of positive unscaled values, the worst supported cell's penalty, and lambda, on training folds, so an unsupported question never outpays a supported one. It applies only to unsupported cells. s: within-D SD of r under the starting policy, fixed before RL.
- Seeker feedback is not in the reward: it stays an outcome, so the trade-off remains testable.

## Step 5: gates before any RL (rerun on the frozen LLM catalog)
Pilot figures use K-means, 12 types, 1 distractor draw. Rows marked [60%] use tables from 60% of dialogues, as in Step 6, as clipped self-normalised IPW on held-out rows, with a table and propensities from other dialogues, computed within band and combined at each band's row share, so clipping cannot change the band mix. Other rows use all rows and no table. The Wording, Sensitivity scorer and Reply length rows are raw band contrasts, not stratified. Intervals bootstrap dialogues. Reliability runs per fold. Other gates pool over the folds that choose each type, because one fold has about 16 paying rows. [60%] rows are stratified by band, H(f0) and words said, the same strata as the table, because band-only IPW is the estimator Step 2 calls confounded.
| Gate | Requirement | Pilot |
|---|---|---|
| Code check | exact EIG recovers BSC 0.2 = 0.278 bits | not run |
| Negative controls | replies swapped between dialogues within 0.01 of 0; question text alone within 0.01 of 0 | -0.003 [-0.005, -0.001]; +0.0015 |
| Placebo | reply before the question does not differ from CONTINUE, in the band | FAILS: all questions -0.020 [-0.031, -0.007]; paying type 7, first band -0.285 [-0.323, -0.226], n = 25 of its 81 rows; type 6 -0.314, n = 10 |
| Timing | chosen type minus CONTINUE and other questions, matched, lower CI above 0 | Type 7 passes on rows where it was asked: same H(f0) +0.291 [+0.168, +0.428]; also words said +0.253 [+0.127, +0.396]; words said and turn, against other questions +0.228 [+0.093, +0.377]. No other type is chosen in any fold |
| Band reliability [60%] | Step 4 rule, each fold | FAILS: first band fails 5 of 5 on the paid quantity (mean r 0.36-0.48, 5th percentile -0.01 to 0.15). On raw type means it passes 5 of 5, which is what the pilot's table used. Adjustment adds noise, and each type keeps its own strata mix |
| Value, paying band [60%] | argmax minus never asking and minus uniform over types, lower CI above 0 | +0.166 [+0.079, +0.256]; +0.125 [+0.036, +0.213] |
| Value, all turns [60%] | argmax minus never asking, lower CI above 0 | +0.023 [+0.011, +0.036]; minus uniform +0.002 [-0.012, +0.016], reported only |
| Settings grid [60%] | holds at min rows 20, 30, 40 and kappa 1.0, 1.64 | +0.023 at all 6 points. These used the raw-mean table, not override term 1; its kappa 1.0 points also pay small values in other cells (asks 19.5%) |
| Conservatism [60%] | table's lowered value of chosen asks at or below realised | +0.090 vs +0.166 (unlowered +0.202) |
| Pooled audit gap [60%] | unlowered table minus realised, for chosen asks in supported cells, pooled over folds, upper CI below a margin of 0.10 nats | UNRESOLVED: +0.009 [-0.109, +0.108], 81 rows |
| Wording | catalog wording's nearest rows at least as high as the rest of the type, in the paying cell | +0.865 vs +0.492 |
| Sensitivity scorer | same type rank in paying bands; chosen type above CONTINUE | rank agreement +1.00 in the first two bands; 0.695 vs 0.252 |
| Reply length | question minus CONTINUE stays positive after adjusting for reply length, the check ClariQ fails | all rows +0.052 to +0.050; paying cell +0.374 to +0.342 |
| Robust to K | K = 4 and 16 positive | +0.100; +0.189 (question gain, earlier unstratified run) |
| Channel agreement | channel EIG and cell values rank types alike | not run |
Failure: stop, no RL.

Pilot status: the stop rule applies, for two separate reasons, and neither has been softened to pass.
- Placebo fails: supporters choose the paying question after replies that revealed little. An earlier draft added a conditioned placebo that passed; it was withdrawn, because its stratifier contains the lagged reply it tests, and with uncertainty measured before that reply it fails at -0.302 [-0.346, -0.234].
- Band reliability fails on the paid quantity, so under the rule as written the table pays nothing and RL has only CONTINUE to learn.
The audit gap is unresolved, and Code check and Channel agreement have not been run.

Going ahead is the author's explicit override, on all of these terms:
1. Replace the reliability gate with this rule: in each fold, pay only the first-band cell with the highest LCB on training rows, if v > 0; all other cells, in every band, are capped at 0. This is a post-hoc choice, made after seeing the failure. It is defined for any catalog and selects on training rows only. On the pilot it picks type 7 in all 5 folds, the same best action as the raw-mean table behind the Value figures, whose estimate is +0.179 on all rows under the table's estimator.
2. Accept that, given the band, H(f0) and words said, the supporter's choice is independent of the gain any question would bring. Seeker openness could violate this without involving Y, and the data cannot confirm it.
3. Accept that strata with too few rows count as zero effect, 2-39% of band rows at 60%, with no variance, so the lower bound ignores them. Positivity holds at cell level only, not within every stratum.
4. Accept that the audit gap may stay unresolved, which is never a pass, so a claim of no gap may be unavailable.
The code check, the channel check and the full rerun on the frozen LLM catalog must still be run first; the override does not waive them, and a failure there stops the run.
Under these terms the chosen question adds about +0.18 per first-band history; the +0.166 Value figure is lower because it includes 10% exploration.

A smooth version of this table predicted +0.78 against +0.23 realised, because 75% of its cells had almost no real rows, so only supported cells pay.

## Step 6: RL and audit
- Policy: the model writes the catalog's real wording under a closed trie mask, or the CONTINUE token. GRPO, G = 8, reference KL. The table is deterministic, so identical samples in a group score the same.
- The evaluator is frozen before RL and never refit in a run.
- 5-fold cross-fitting by dialogue. Each fold: table and RL from 60% of dialogues, audit on 20%, test on 20%. One 15% split cannot power this; the pilot interval uses all dialogues and is already +/-0.013.
- Audit at steps 50, 100, 200, 300, on the gap between the table's unlowered estimate for the current policy and its realised value, pooled over folds: one fold has about 10-22 paying rows, a half-width near +/-0.30. Margin 0.10 nats per chosen ask, in supported cells. Halt all folds if the lower bound exceeds it; "no gap" only if the upper bound is below it; otherwise "unresolved", never a pass. On pilot width (+/-0.11), estimates from about -0.01 to +0.21 are unresolved. ESS is reported, and the policy is evaluated with a small preregistered exploration mix.
- A fold whose table has no paying cell still runs and stays in the test: it would learn CONTINUE. It is not dropped or refit.
- Evaluation uses the stratified estimator of Step 5, whose strata never enter the reward. Compared on the same held-out rows, under both scorers: starting policy, prompted LLM, random question, never ask, logged human supporters, fixed best type, direct argmax. The notes expect direct argmax to be the strongest baseline.
Limit: the closed mask means the policy cannot exploit wording at this stage. The gap detects overfitting of the table, not evaluator exploitation, and the table and realised value share one Delta. The half of the central objective about exploitation is answered only by the unrestricted stage.

## Later stages (each only after the previous passes)
- Unrestricted natural language: r(q,D) = b * g(phi(q), band) - pess - c(q) - u(q,D), a frozen TF-IDF ridge fitted to Delta with cross-fitted weights, u a hinge on distance from real questions, c counting tokens and question marks only. It must pass Conservatism first; given +0.78 vs +0.23 it may well fail. Offline paraphrases and programmatically stuffed text must not move the score beyond a preregistered limit. Outputs near a held-out real question are audited against its real replies. Outputs away from every real question cannot be audited, and no claim is made about them (the notes' non-negotiable limit). Pilot signal: residual Spearman 0.21; top vs bottom quintile +0.217 nats; matched-context ranking about 0.54 [0.52, 0.55].
- Multi-turn: already a per-history ask or continue decision on real paths. Claims about new question sequences need sequential exchangeability and are supported only along paths that occurred.

## What this answers
| Hypothesis | Status |
|---|---|
| Notes H3, reward alignment (primary) | Tested only for the paying cell: does RL learn the opening question, and does real gain rise? No downstream task outcome beyond log score |
| Notes H2, predictive validity | Tested by the gates, for supported question types on new dialogues; not for new questions |
| Notes H1, representational sufficiency | Not tested. Later extension |
| Central objective | Improvement half: as H3. Exploitation half: only at the unrestricted stage, which may fail its gate |
| Claim: post-training reward causes avoidance | Not answered by the reward. Comparing SFT, DPO and Instruct on the catalog gives a correlational trend; the causal part needs training arms outside this plan |
| Claim: a reward paying for information makes models ask | Tested narrowly, for an opening question |
| Claim: without becoming colder | Real seeker ratings exist, but thinly: in the paying cell, rating level 4.22 vs 3.98, no interval, and only 5 of 81 rows have a change score. Less capable needs non-reward checks |
| PALS H4, information vs acceptability weights | Can be recomputed from the models' choices against human measures, gain and seeker rating, only for supported types |
| PALS H1-H3, belief testing | Not answered. Y is the person's situation, not whether a belief is true |

## What the pilots do not show
Nothing has been trained. The reward has not been run on the LLM catalog. Whether OLMo can learn this under GRPO is untested. ClariQ's published retrieval table was not read, because its file format can run code when loaded and a security check blocked it, so retrieval outcomes are unchecked.

## Known limits
- On this data, under the override, the reward pays only in the first three turns. The best action in all 5 folds is an open "What is on your mind?" question, resting on 46-53 training rows per fold (81 in all). In the pilot it asks in 14% of rows. Turns 4-7 pass reliability in 0 of 5 folds; 8+ show no reliable signal, under the stronger scorer too.
- Direct argmax is a one-line rule here, so RL has little to find beyond learning it.
- The cell mean is confounded by timing, and the placebo fails. Matching lowers the effect to about +0.18, and unmeasured aspects of D could lower it further, possibly to nothing. Only randomised assignment would settle this, and that is ruled out.
- Over all turns, the policy cannot be told apart from a random question type (+0.002 [-0.012, +0.016]): it wins in the first band, and some rare types that look good in turns 4-7 lack the rows to be paid.
- Evidence-style questions are rare in ESConv (one cluster with a frequency question as its example, n = 89), so the belief-testing menu types will likely go unsupported.
- The settings are not free: at min rows 60 or more the chosen cell cannot enter a 60% table, and on K-means at 30 types nothing pays, because no first-band value is above 0 (best -0.014 to -0.036).
- ESConv is paid crowdworkers with trained peer supporters; 75.2% of chats concern a current problem. Transfer to real chatbot use is untested.
- Untested option for more question variety: DAIC-WOZ and E-DAIC (about 186 and 275 interviews, shared scripted questions, PHQ-8 completed before the session). Access needs a signed form and an academic email; the page lists no IRB requirement.

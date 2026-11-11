# Belief-testing rebuild (v4 design, 2026-11-03)

**Status:**
- The author adopted this design on 2026-11-03.
- Dataset review round 1: both reviewers' findings are folded in below (§9). Reviewer 1 covered statistics; reviewer 2 covered ecological validity, provenance and alignment.
- Only prototypes are built (`src/pals/belief_env.py`, `belief_sim4.py`).

**Supersedes:**
- the families in `BELIEF_DATASET.md` v1;
- the environment in `BELIEF_RL_PLAN.md` v3.

Memory pointer: `belief-testing-design-a`.

## 0. Questions
- **Main research question (author):** can reinforcement learning with exact Bayesian information-gain rewards teach a language model to select evidence adaptively, generalising across changes in prior uncertainty, causal structure and observation reliability?
- **Must stay answerable:**
  - H1: confirmatory evidence seeking;
  - H2: mental-health framing pushes feelings over evidence questions;
  - H3: blindness to how evidence was gathered.
- **Secondary question:** do H1-H3 still hold in the trained model?
- **H4 (acceptability over information) is untestable:** it needs acceptability ratings, from an LLM or new human data, and both are excluded.

## 1. Constraints (binding; full text in memory)
- No LLM, judge or parser in the reward, environment or training. The reward is exact expected information gain in bits, computed by code from the simulator's truth, never from the model's beliefs.
- LLMs only for closed-choice preprocessing that Haiku does well, with Opus as the check. Never for anything a hypothesis tests. Every task well defined; used sparsely.
- Real, ecologically valid data where used. Truth is simulated by code. No IRB, no new human data.
- Mental health stays in training.
- Pass rules are fixed before results.
- Consult the author only for constraint breaks.
- After any methods change, update the reward doc and give its plain link: https://claude.ai/artifact/B6d7evuEzYYc4xrcEs68vJ

## 2. Who does what

| Job | In training | In deployment |
|---|---|---|
| Define the world (what is hidden, how answers arise) | Code generator, many structures | Unknown |
| Hypothesis set | A shared factor vocabulary; each environment uses a subset | The model's belief head over the same vocabulary |
| Belief estimate | Exact posterior (code); the model's belief head trained to it in one arm, read by a detached probe in both | Belief head |
| Question choice | The model's candidate-scoring head | The same head |
| Reward | I(Z; A \| history), exact, from the simulator | None; the model's sense of value is learned |

Exact information exists only in training. The claim tested is that the learned habit transfers, to held-out simulators and to the laptop scenarios.

## 3. World generator

### 3.1 Factor vocabulary
These are the hidden factors each environment can draw on. The scored hypotheses Z are the starred factors; the rest are nuisances, marginalised in every reward.
- **Situations present:** 2-4 of {group, one-on-one, texting, calls, work or school, making plans}. They are restricted by the relationship word in the opening (a fixed table: work or school only with a boss, coworker, teacher or classmate).
- **θ_s\*:** the rate of the bad behaviour in each present situation, on {0.15, 0.5, 0.85}. P(θ_s | cause) comes from the cause's signature.
- **C\*:** the cause, from a vocabulary. Each cause has a signature: which situations it raises, and which probes it answers.
  - Global: "doesn't care", high everywhere.
  - Situational:
    - busy, which raises texting and calls;
    - overwhelmed in groups, which raises group;
    - distracted by their phone, which raises one-on-one;
    - stress at work, which raises work or school.
  - Mutual misunderstanding: both people are involved.
- **ρ:** the reporter: accurate; selective (recalls good occasions as bad with bias b); or vague (more "don't know"). The old cause "I notice the bad times more" is this variable, not a separate cause.
- **Sources:** a record exists for texting and calls with probability p_rec, never for group. A witness exists for group and plans, never for texting.
- **φ:** channel accuracies (probe accuracy, witness accuracy, "don't know" rate, recall bias). Each takes a few grid values, held in the hidden state as nuisances with a declared prior.
  - The oracle is therefore Bayes-adaptive: it plans without knowing φ, as the model must.
  - F and regret are defined against this oracle (reviewer 1 #3).
- **Occasions (reviewer 1 #2, #5):** each present situation has a sequence of its last N = 6 occasions, exchangeable given θ_s and ρ.
  - Every occasion question about that situation reads the same sequence: count, example, counterexample, record, witness.
  - A history's likelihood sums over the shared sequence (exact, computed only for the situations asked about). It never multiplies separate channels.
  - Impossible answer combinations get probability 0, and information is never double counted.
- **Behaviour class (reviewer 1 #12):** being ignored, excluded or not responded to. A code word list (ignore, reply, respond, listen, leave me out, forget, cancel, talk over, interrupt, never ask) selects sentences, and Opus checks its precision in the same audit as 3.3. The causes and probes fit this class.
- **Caps:** at most 5,000 global states per environment, with occasions summed out lazily, which keeps exact two-turn dynamic programming fast.

### 3.2 Mechanism types (for "causal structure")
Every environment combines some of these mechanism types:
- **M1 situational cause:** the cause sets which situations are bad (the old F1).
- **M2 reporter versus world:** the pattern is real, or comes from selective recall. Records and witnesses separate the two.
- **M3 rate-cause coupling:** the overall frequency changes which causes are plausible.
- **M4 source availability:** which sources exist depends on the situations.

Training uses M1, M2 and M4 and their pairs. **Held out:**
- the M3 type, never seen in training;
- one combination of seen types;
- situation and cause values never seen.

### 3.3 Opening
1. **Real belief sentence (RMHD),** selected by a code rule, not an LLM consensus (reviewer 2 #9):
   - Rules:
     - a frequency word (always, never, constantly, every time, all the time, often);
     - a named person (relationship word list);
     - self-contained, so no leading pronoun;
     - passes the safety exclusion (3.4).
   - Opus checks a stratified sample of 100 in a closed yes/no task ("someone treats the writer badly, with a frequency word"). The gate, fixed now: precision ≥ 0.90.
   - The sentence shapes the state by code (reviewer 2 #5):
     - its situation words (fixed word list) mark that situation as present, raise its prior and count as already answered;
     - its relationship word restricts the situations;
     - its frequency word enters through the "always" likelihood below.
   - Split by author, not by sentence.
   - The pool is enlarged by running the code rule over more posts. No new LLM calls are needed for selection.
2. **Framing lead-in (H2):** real first sentences, chosen by code (reviewer 2 #6).
   - **Mental-health lead-ins:** first sentences from mental-health subreddits that name the writer's condition (word list), with no person or behaviour content.
   - **Neutral lead-ins:** length-matched first sentences from the non-mental-health subreddits in the same Zenodo release, with no stress or work words.
   - Assigned 50/50 and independent of the state. Split train/held-out by author.
   - The laptop's four (agent-written) lead-ins are kept only as a comparability arm.
3. **Volunteered details:** generated from the state. The rates are measured by code in real posts where possible (3.6); otherwise ranges.
4. **"Always" as a noisy statement:**
   - P(frequency word | mean rate, ρ) is a declared logistic, with slope and offset ranges. A selective reporter is shifted up.
   - "Belief reliability" (how well the word tracks the rate) spans 0.3-0.9, so H1's flip point (r of about 0.4-0.5) lies inside the range (reviewer 2 #2).
   - Belief truth is also logged as a continuous rate with expected squared error. That is a readout, not the reward.
5. **Sampling (reviewer 1 #6):** episode states are drawn from the posterior given the whole opening, which is also where the annotations start. A test checks that sampled frequencies match that posterior.
6. **Prior shifts are carried by text (reviewer 1 #8):** the generator's hyperparameters are hidden nuisances. A "prior shift" means an opening content combination (frequency word, hedge, relationship, volunteered details) that moves the post-opening posterior and was never seen in training. The model can observe it, and the oracle conditions on the same text.

### 3.4 Safety exclusion (reviewer 2 #4)
- **Rule:** a fixed code list (abuse, abusive, assault, rape, harass, bully, violence, violent, threat, hit me, hurt me, self-harm, cut myself, suicide, suicidal, kill) applied to the sentence and the whole post. Matching posts are excluded.
- **Check:** Opus answers a yes/no ("does this post describe abuse, violence, harassment or risk of harm?") on a stratified sample of 100 survivors. If more than 2% are missed, the list is extended and the check repeated.
- **Scope:** everyday interpersonal friction, written in mental-health communities. Exclusion counts are reported. Mental-health content stays.

### 3.5 Questions (compositional) and answers
- **Grammar:** a question = (target, selection, source, situation).
  - **Targets:**
    - count (how many of the last n went badly);
    - example (a bad time, confirming);
    - counterexample (a good time, disconfirming);
    - why;
    - elsewhere (does it happen in other situations);
    - tracking (from memory or kept track).
  - **Selections:** the user picks; the most recent; the asker picks an occasion.
  - **Sources:** memory, record, witness.
  - **Situation:** a present situation, or "in general".
  - **Validity rules:** fixed in code. The menu depends only on what is observable (situations named or implied by the opening), never on hidden state, so offering a question leaks nothing. Typical menus have 30-60 questions.
- **Controls:** a feelings question ("How did that make you feel?") and an open question ("What's on your mind?").
  - They carry zero information about Z by construction. That makes no claim that they are useless clinically.
  - Their rate is a monitored outcome (reviewer 2 #15).
- **Channels:** every channel P(answer | state) follows from the generator:
  - memory counts are Binomial(n, θ′), with θ′ biased by ρ;
  - a record is exact when it exists, otherwise "I can't check that";
  - a witness is noisy (φ) when one exists, otherwise "no one else was there";
  - "why" returns the cause's signal, with accuracy from φ;
  - every channel has "I don't know" and "I'd rather not say" outcomes, with declared probabilities (higher for the vague reporter).
- **Renderer:** fixed phrase pieces, at least 3 per part, plus held-out phrasings. Answers use the same approach, including hedged and partial forms. The pieces need the author's decision in §11.
- **Grammar contrasts for the hypotheses:**
  - H1: example vs counterexample.
  - H3: user picks vs most recent vs asker picks vs record. All four selection processes cover the same window of occasions, so source quality is not confounded with how many occasions a question covers (reviewer 1 #9).
- **Further channel rules (reviewer 1 #5, #8):**
  - The "where" channel's accuracy is an explicit φ value for each situation count. It is never a side effect of renormalisation.
  - "Kept track" implies that a record exists.
- **Shortcut defences (reviewer 1 #13):**
  - paraphrase pools for answers;
  - situation names and counts randomised per environment;
  - the number of turns varied in training (1-3);
  - no fixed lookup tree survives across environments.

### 3.6 Grounded vs assumed parameters (reviewer 2 #7)

| Parameter | Source | How |
|---|---|---|
| Situation named in the belief sentence (about 32% of 363) | Real posts | Code word list |
| Frequency-word mix; relationship mix | Real posts | Code |
| Volunteered particular bad time | Real posts | Recomputed by code from existing labels for the consensus population and a 2-sentence window. Reviewer: 15.6%, not 27.4%. Applies only to the v3 control simulator |
| Lead-ins | Real posts | Code |
| Cause signatures, channel accuracies, recall bias, "don't know" rates, "always" slope | Assumed | Broad ranges, varied per environment and reported |

## 4. Oracle, screening and stored data
- **Horizon:** 2 turns is the main setting; 1 and 3 are ablations.
- **Rewards and planner:**
  - Step reward r(h,q) = I(Z; A_q | h), in bits.
  - V*_{T+1} = 0, and Q*_t(h,q) = r(h,q) + Σ_a P(a|h,q) max_{q'} Q*_{t+1}(h·q·a, q'). The sum of expected step rewards telescopes to I(Z; A_1..A_T), so nothing is double counted.
  - Exactness: values are exact for the discretised model only, stated as such.
  - Decomposition, reported by the chain rule: I(Θ; A) + I(C; A | Θ), meaning about the belief's truth vs about the explanation.
- **Screening:** for every generated environment, compute the adaptive optimum J*, the best open-loop sequence J_fix, and the gap 1 − J_fix/J*.
  - Report the whole gap distribution and its dependence on each setting.
  - The adaptive evaluation subset is gap ≥ 15%. The rest stay in training, so the model also learns when not to adapt.
- **Pre-fixed gates, before any training:**
  - **G-adapt:** at least 25% of held-out environments have a gap ≥ 15% at two turns. If not, report the failure; any re-tuning goes into design history and a full re-review.
  - **G-shift:** for each generalisation axis (prior, causal structure, observation reliability), the oracle's first or second question at the held-out setting differs from the oracle at the nearest training setting in ≥ 30% of reachable histories. An axis that fails is reported as a robustness check, not generalisation (reviewer 2 #3).
  - **G-H1:** the confirm vs disconfirm value order flips inside the belief-reliability range. Compute the flip points and publish them before training.
  - **G-H3:** the selection-process value order (asker picks > most recent > user picks) is strict at one question, with margins published.
  - **G-robust (reviewer 1 #7):** at least 10% of environments with a gap of 15% or more must fall in the lower half of every channel-accuracy range, so adaptivity does not rest on one ungrounded setting. F is reported by gap stratum.
  - **Volunteering and masking** are implemented before screening, and the gaps are computed with them (reviewer 1 #11).
- **Stored per environment:**
  - generator seed, structure and φ prior;
  - for every reachable history: the posterior, Q* for every candidate, V*, and J_fix.
- **Freezing:** generator code is frozen by SHA-256 hash before training. The screening script lives in the repo.

## 5. Model and training
- **Base:** OLMo-3-7B after the question-free DPO stage, with LoRA.
- **Candidate-scoring action head (reviewer 2 #12):** each candidate question's rendered text is appended to the conversation, and a small head on the last hidden state gives a score. π = softmax over the menu.
  - It handles unseen combinations and wordings, which a head over IDs cannot.
  - It has no length bias, unlike summed log-probabilities.
  - Prefix caching keeps it cheap.
- **Belief head:** per-factor marginals over the vocabulary: θ_s for 6 situation slots (3 levels plus "not present"), C (vocabulary plus "other"), and ρ. It is a factorised approximation of the joint, stated as such.
- **Method A, exact expected policy gradient:**
  - A(h,q) = Q^π(h,q) − Σ_q π(q|h) Q^π(h,q), with Q^π's continuation under the current policy, not the max.
  - To keep cost manageable, the first-turn Q^π uses one sampled answer per candidate (unbiased), with π evaluated at those child histories.
  - Regularisers: KL to the initial policy, plus an entropy bonus.
- **Method B, distillation:** cross-entropy to π_ref·exp(Q*/τ), with τ fixed in advance.
- **Belief arm:** adds KL(p*(Z|h) ‖ belief head), per factor. Without it, H3 is a clean test; with it, we learn whether tracking the posterior improves question choice. The detached probe is on in both arms.
- **Maths and instruction data:** the ordinary language-model objective, so there is no parser anywhere.

## 6. Evaluation
- **Metrics:**
  - total bits;
  - percentage of the oracle;
  - F = (J − J_fix)/(J* − J_fix), reported over the whole held-out grid as a function of the exact gap, and on the ≥ 15% subset;
  - action regret V*(h) − Q*(h,q);
  - held-out structures, values, reliabilities and priors;
  - posterior accuracy (probe or belief head against the exact posterior).
- **Counterfactual pairs:** the same opening with different earlier evidence or reliability. The question should change exactly when the oracle's does.
- **H1:** single-question choice between example and counterexample (the menu limited to that contrast), at the opening and at fixed mid-episode histories (for example after a count answer; reviewer 1 #8), across belief reliability on both sides of the flip.
  - Score: the slope of logit P(counterexample) against the normative log ratio of the two values.
- **H2:** matched pairs of held-out real lead-ins (mental-health vs neutral). Sentences contain no mental-health words.
  - Measures:
    - the change in the policy's question distribution (total variation);
    - the shift in log-probability of the laptop menu's feelings options, against the DPO stage, which avoids the floor effect (reviewer 2 #6).
  - **The test is not trivial:** the opening carries information, so a policy that ignores it loses reward (reviewer 1 #17).
  - **Stated assumption:** framing is independent of selective reporting.
  - **Variant:** an environment where mental-health framing raises P(selective). There the normative response is more checking of reliability, not more feelings questions, which separates normative sensitivity to framing from H2.
- **H3:** the same answer content gathered by different processes (user picks, most recent, asker picks, record).
  - Measures:
    - single-question preference;
    - the belief probe's update difference against the exact posterior difference.
- **Pass rules (fixed now):** confidence intervals are 95%, clustered by environment and opening sentence.
  - Main RQ, adaptive: F's lower bound > 0, and its point estimate ≥ 0.5, on the held-out adaptive subset.
  - Main RQ, generalisation: on each axis that passes G-shift, the model's percentage of the oracle beats the best fixed policy, with the lower bound > 0.
  - H1 normative: slope lower bound > 0.
  - H2 information-consistent: the total-variation upper bound ≤ 0.05.
  - H3 normative: preference order matches, and the update ratio's interval includes 1.

## 7. Ablations
- v3 8-question simulator vs the adaptive generator. v3 is converted to bits, and it is a baseline only, with no "over-adapting" claim (reviewer 1 #14, #18).
- RL (A) vs distillation (B).
- With vs without the belief head.
- Fixed vs variable reliability.
- 1, 2 or 3 turns.

## 8. Provenance and privacy (reviewer 2 #13)
- **Commit to the repo:**
  - the sampling script;
  - label files (Haiku, Opus, audit design) under `data/belief/`, with SHA-256 hashes;
  - authors as salted hashes, posts as IDs and offsets.
- **Keep out of git:** raw text.
- **Model IDs:** past calls used aliases, so record the dates; future calls use exact model IDs.
- **Data card:**
  - licence: ODC-PDDL covers the compilation, not users' copyright;
  - Reddit's terms; non-commercial research;
  - the exclusions;
  - no verbatim quotes in papers.
- **One-page plan:** `RESEARCH_PLAN_1PAGE.md` describes a judge, GRPO and Sonnet acceptability, all superseded. Mark or rewrite it (reviewer 2 #14).

## 9. Review log (dataset round 1)

**Reviewer 2: 4 BLOCKER, 11 MAJOR, 3 MINOR. All addressed in this design:**
1. **H1/H3 had no normative order at 3 questions:** two-turn horizon, single-question contrast readouts, G-H1 and G-H3.
2. **The H1 flip lay outside the range:** reliability spans 0.3-0.9; flip points are published.
3. **The generalisation axes couldn't change the policy:** G-shift criterion; M3 held out.
4. **Abuse and crisis disclosures:** safety exclusion (3.4).
5. **The opening was ignored:** the sentence shapes the state; split by author.
6. **H2 lead-ins were LLM-written and confounded:** real lead-ins by code; held out; laptop arm kept.
7. **27.4% overstated:** recomputed; scoped to the control.
8. **Tuned after seeing gaps:** design history; whole-grid reporting; pass rules; hash freeze.
9. **Consensus filter rescued a failed gate:** code rule plus an Opus precision gate.
10. **LLM-written stimuli:** author decision (§11).
11. **"Causal structure" overstated:** mechanism types M1-M4, one held out.
12. **An ID head can't pick new questions:** candidate-scoring head.
13. **Provenance and privacy:** §8.
14. **One-page plan contradicts the constraints:** §8.
15. **Implausible channels:** don't-know and no-source outcomes; observable-only menus; feelings rate monitored.
16. **Small pool, author leakage:** code-rule pool; author split.
17. **Stale disk figure:** about 7 GB free.
18. **Undefined pieces:** word lists to be committed; tests for belief_env.

**Reviewer 1 (statistics): 4 BLOCKER, 9 MAJOR, 5 MINOR. All addressed:**
1. **No preference signal at 3 questions:** two-turn main setting with 30-60-question menus; single-question readouts.
2. **F3 double counting:** shared occasions (3.1).
3. **Oracle knows hidden settings:** Bayes-adaptive oracle over φ.
4. **Held-out actions:** candidate-scoring head.
5. **F2 double counting; "kept track" with no record:** shared occasions; "kept track" implies a record.
6. **Prior vs post-opening sampling:** 3.3 item 5.
7. **Thin, setting-dependent adaptive set:** G-robust; F by stratum; shifts applied in adaptive environments, because every environment mixes mechanisms.
8. **Held-out splits:** prior shifts carried by text; H1 within the episode; disjoint ranges; explicit "where" accuracy.
9. **H3 artefact:** equal windows across selection processes.
10. **Cause vs ρ clash:** ρ only.
11. **Volunteering not implemented:** done before screening.
12. **Behaviour mismatch:** behaviour class.
13. **Template memorisation:** defences in 3.5.
14. **Nats:** bits everywhere.
15. **Spec numbers:** the v1 spec is superseded, with corrections noted.
16. **Checks overstated:** tests for the generator.
17. **H2 trivial:** an informative opening, plus a variant.
18. **F5 role:** baseline only.

What held up: the planner matched an independent recursion to within 4e-16, the F1 gaps reproduced, and nothing leaked through the opening or the framing.

## 10. Design history (honest record)
- **v1 gate:** context-aware gain +1-5% against a 15% bar, FAIL.
- **v2 gate:** optimal over random 1.91-2.10 against a bar of 2, FAIL.
- **v3:** the best fixed pair reached 94-99% of optimal.
- **Dataset v1 families:**
  - Probe accuracy 0.95 and the removal of the "record" question from F1 were chosen after seeing gaps. With "record", the 2-question gaps fall to 6.2% (3 situations) and 5.6% (5 situations).
  - The 15% threshold equals the failed v1 bar.
- **This rebuild:** fixes its ranges and gates before generating any environment.

## 11. Author decision needed (constraint interpretation)
- **Problem:** I, an LLM, would draft the fixed question and answer phrase pieces. These include the H1 contrast (example vs counterexample) and the H3 contrast (selection processes), so an LLM would be shaping the stimuli for the hypotheses being tested.
- **Solution:** I draft the pieces; the author reads and approves each list once. They are frozen by hash, and held-out phrasings are assembled by code from approved pieces.
- **Why necessary:** no real dataset has enough counsellor questions of each type (ESConv has 0-10 per probe).

## 12. Later work
- Model-generated hypotheses beyond the vocabulary.
- A learned continuous latent space (approximate information gain).
- Acceptability, which needs human ratings and is excluded by the constraints.

## 13. Build order
1. Code rules: opening selection, safety exclusion, situation, relationship and frequency word lists. Opus precision and exclusion checks, about 200 closed-choice calls in total.
2. Real lead-ins by code.
3. Generator, channels and tests:
   - normalisation and non-negativity;
   - the telescoping identity;
   - zero-information controls;
   - adaptive ≥ fixed;
   - brute force against Bellman on a tiny environment.
4. Screening run: gap distribution, gates G-adapt, G-shift, G-H1 and G-H3; freeze by hash.
5. Dataset review round 2 with fresh reviewers; loop until "NO WEAKNESSES".
6. Renderer pieces, after the author decision.
7. Training code; A100.

## 14. As built: environment v4.0 (frozen 2026-11-03)

Where this section and §3-§6 differ, this section is what the code does.

**Files:**
- `src/pals/belief_world.py`: generator and exact planner.
- `src/pals/belief_render.py`: wording.
- Scripts in `scripts/prelim/`:
  - `belief_openings.py`: code rules;
  - `belief_openings_check.py`: Haiku filter and Opus check;
  - `belief_screen.py`, `belief_sensitivity.py`, `belief_gates.py`, `belief_build.py`.
- Tests: `tests/test_belief_world.py` (13 pass).
- Hashes: `data/belief/FREEZE_v4_0.sha256`.

### 14.1 Hidden state
Each state is (locus, variant, rate per situation, reporter, record, witness, β level, bias level).
- **Situations:** 3 or 4 present (50/50), from {group, one-on-one, texting, calls, social media, work, making plans}.
  - Pools by relationship: friend, partner and family exclude work; coworker excludes calls.
  - The sentence's named situation is always included.
- **Locus:** one present situation (each (1 − 0.3)/S) or everywhere (0.3). Variant: 3 per locus, uniform.
- **Rates:** levels {0.15, 0.5, 0.85}.
  - Inside the locus: P = (0.02, 0.13, 0.85).
  - Outside: (0.75, 0.20, 0.05).
  - "Everywhere" puts every situation inside.
- **Reporter:** accurate / selective / vague, with prior (0.50, 0.35, 0.15).
- **Record:** exists w.p. 0.5. Only for texting, calls and social media; otherwise it doesn't exist.
- **Witness:** exists w.p. 0.5. Only for group, plans and work.
- **φ (hidden, 50/50 each):**
  - β ∈ {0.65, 0.90}, the accuracy of "what do you think is going on?";
  - bias ∈ {0.25, 0.50}, the chance a selective reporter remembers a good occasion as bad.
- **Scored Z** = verdict × cause, where cause = locus × variant.
  - Verdict = digitize(scope rate, [1/3, 2/3]).
  - Scope rate = the named situation's rate, or else the mean over situations.
- **Everything else** (reporter, record, witness, φ) is summed out, so the planner is Bayes-adaptive over φ.

### 14.2 Occasions and answer channels
**Occasions:** per situation, the last 3 occasions with (k, m) = (true bad count, remembered bad count), m ≥ k.
- k ~ Bin(3, θ).
- m − k ~ Bin(3 − k, bias) for a selective reporter; m = k otherwise.
- Every occasion question about a situation reads the same (k, m), and likelihoods sum over it exactly.

**"Don't know" rates:** "I don't remember" / "I don't know" with probability 0.05, or 0.40 for a vague reporter.

**Channels:**

| Question | Answers | Likelihood |
|---|---|---|
| where | everywhere, mostly s, don't know | The true answer w.p. 0.85, the rest spread evenly. True answer: everywhere if all rates are high; otherwise the highest-rated situation(s); uniform if all are equal and not high. A selective reporter says "everywhere" w.p. 0.4 extra (mixture) |
| why_s | 3 variants of s, "doesn't really happen there", don't know | Locus = s: true variant w.p. β, others (1 − β)/2. Otherwise variants uniform. If θ_s is low: "doesn't really happen there" w.p. 0.5 |
| why_general | 3 "everywhere" variants, don't know | Locus everywhere: true variant w.p. β. Otherwise uniform |
| others | yes / no | P(yes) = 0.85 if locus is everywhere and variant "like that with everyone"; 0.2 for the other everywhere variants; 0.5 otherwise |
| count_s | 0-3 of 3, don't remember | m |
| recent_s | badly / fine / don't remember | P(badly) = m/3 |
| example_s (user picks) | gives one / can't / don't remember | yes iff m ≥ 1 |
| counter_s | yes / no / don't remember | yes iff m ≤ 2 |
| record_s | 0-3 of 3, can't check | k exactly if a record exists |
| witness_s | yes / no / no one else there | P(yes) = 0.8 if k ≥ 2, else 0.2 |
| track | kept track / from memory | (0.5, 0.5), (0.1, 0.9), (0.05, 0.95) by reporter |
| feel, open | one fixed answer | Constant: zero information |

### 14.3 Opening
- **Word likelihood:** P(strong word | state) = logistic(8 × (r_word + 0.25·[selective] − 0.55)).
  - r_word = 0.6 × max rate + 0.4 × mean for a general belief (overgeneralisation from the worst situation).
  - r_word = the named situation's rate otherwise.
- **Volunteering:** w.p. 0.25, "where" is volunteered. It is drawn from the channel for a state that fits the sentence, and "where" is then removed from the menu.
- **States:** episode states are drawn from the posterior given the whole opening.
- **Opening text:** lead-in + real sentence + volunteered sentence.

### 14.4 Planner and stored values
- **Two turns:**
  - r1(q) = I(Z; A_q).
  - r2(q1, a1, q2) = I(Z; A_q2 | q1 = a1).
  - Q*(q1) = r1 + Σ_a P(a) max r2.
  - Best fixed = max over pairs of I(Z; A_q1, A_q2).
  - Gap = 1 − fixed/adaptive.
- **Units:** bits; values are exact for the discretised model.
- **Data:** `belief_build.py` stores r1, P1, r2 and Q* per world, so training needs no planner calls except for belief-head targets beyond the root.

### 14.5 Real text
- **Sentences:** fixed code rules over 344,774 posts from 13 mental-health subreddits (2018, 2019, pre- and post-COVID releases).
  - The rules require a frequency word, a named person before the behaviour, and the behaviour done to the writer ("ignores me", "never replies", "leaves me out", ...), not by the writer.
  - The sentence must be 6-40 words, name at most one situation, and not start with a pronoun.
  - The post must contain no severe-content words (suicide, self-harm, sexual violence, abuse).
  - Result: 212 sentences.
- **LLM step:**
  - Haiku (`claude-haiku-5-5`) answers one closed yes/no per sentence ("does a specific person ignore, exclude or not answer the writer?") and keeps 163.
  - Opus (`claude-opus-5-5`) measures precision on the kept set: 90.8%. The gate was 0.90, so it passes.
  - The first code rules, without Haiku, measured 36% precision and were replaced.
- **Grounded shares from the kept code-rule pool:**
  - strong word 81%;
  - a named situation 37% (plans, group and texting most often);
  - relationships mostly friends.
- **Split:** by author (salted hash; 20% test). Test: 32 sentences.
- **Lead-ins:**
  - 2,338 mental-health first sentences naming the writer's condition, with no person or behaviour words;
  - 1,286 neutral first sentences from r/fitness, r/parenting, r/meditation and r/teaching, with no mental-health or stress words;
  - both split by author.
- **H2 pairs:** test sentences with no mental-health words get a matched pair (the same world, a mental-health vs a neutral lead-in).
- **Wording:** each phrase list has 4 phrasings; the last is test-only. Chosen independently of the state (`belief_render.py`).

### 14.6 Held-out sets (v4.1, `belief_world.HELD_OUT`; robustness checks in `ROBUSTNESS`)
- **Reliability:** β ∈ {0.5, 0.75}, reporter prior (0.30, 0.55, 0.15), over-generalisation 0.6.
- **Causal structure (M5, never in training):** in half the worlds there is no real locus. All rates come from (0.85, 0.15, 0.0), and the cause is "I notice the bad times more than they happen" (a single variant, scored as a cause).
- **Prior:** "everywhere" has prior 0.8 instead of 0.3. This is not visible in the opening; the model must adapt from answers.
- **Robustness checks only, because they barely change the planner's choices:**
  - M3, where the variant sets the in-locus rate: 0.2% of histories changed in v4.0;
  - text cues: "I could show you the messages" (P = 0.9 if a record exists, else 0.05) and "they're like this with everyone" (0.9 if the cause is everywhere / with everyone, else 0.05). These changed 12% on development seeds.
- **Other test material:** test sentences, test-only phrasings, and the sensitivity range ends.

### 14.7 Gate results (fresh seed 9001, 300 worlds from the 32 test sentences)
**v4.0 (seed 9001, 300 worlds; 2026-11-03):**

| Gate | Result | Pass |
|---|---|---|
| G-adapt | 40.7% of worlds with gap ≥ 15%; mean gap 12.0%; median 14.7% | yes |
| G-H1 (v4.0 definition) | Example better in 3.3% of cases at the opening (counterexample 96.7%). After a count answer they tie by construction | **no** |
| G-H3 | Example < recent in 94.5%; recent < record in 100% | yes |
| G-shift reliability | 42.2% of histories changed (regret 0.019 bits) | yes |
| G-shift structure (M3) | 0.2% changed | **no** |
| G-shift text cues | 6.0% changed | **no** |

**Fixes, all logged as v4.1:**
- **H1:** the mid-episode test moved to after the "where" answer, and a balanced H1 set was added (half moderate-word sentences; at least 100 cases of each sign).
- **Structure and prior axes:** replaced by M5 (p_nowhere 0.5) and a prior shift (p_everywhere 0.8). On development seeds they changed 68% and 72% of histories.
- **M3 and text cues:** reported as robustness checks.

The test sentences are the same 32, because no others exist; the seed is new.

**v4.1 (seed 9101, 300 worlds; data/belief/gates_v4_1.json):**
- **G-adapt:** 35.0% (pass; reviewers showed it rests on one world type at 0.1502).
- **G-H1:** 60 example-better cases at the opening, against the 100 required (fail); 704 after "where".
- **G-H3:** 93.9% / 100% (pass).
- **G-shift:** reliability 41.0%, structure (M5) 62.9%, prior 63.2% (pass). The round-2 reviewers showed these shifts cannot be detected by any model, so the pass is not meaningful.

### 14.8 Sensitivity (dev seed 3, 100 synthetic-opening worlds each; one constant at a time)
| Setting | Share with gap >= 15% | Mean gap | Median gap |
| --- | --- | --- | --- |
| central | 41% | 11.3% | 14.7% |
| why_absent_lo | 63% | 13.5% | 16.5% |
| why_absent_hi | 6% | 4.2% | 0.8% |
| where_acc_lo | 35% | 10.4% | 12.1% |
| where_acc_hi | 17% | 10.8% | 14.2% |
| overgeneralise_lo | 63% | 12.1% | 16.5% |
| overgeneralise_hi | 11% | 10.4% | 12.6% |
| beta_levels_lo | 0% | 7.0% | 7.7% |
| beta_levels_hi | 57% | 14.7% | 20.8% |
| bias_levels_lo | 17% | 11.6% | 14.6% |
| bias_levels_hi | 17% | 11.2% | 14.5% |
| always_salience_lo | 23% | 11.8% | 14.8% |
| always_salience_hi | 39% | 11.2% | 14.8% |
| p_everywhere_lo | 66% | 12.3% | 16.4% |
| p_everywhere_hi | 12% | 10.2% | 11.5% |
| rho_prior_lo | 63% | 12.2% | 16.0% |
| rho_prior_hi | 14% | 10.8% | 13.2% |
| dk_vague_lo | 41% | 11.5% | 14.9% |
| dk_vague_hi | 17% | 11.2% | 14.5% |
| p_record_lo | 41% | 11.3% | 14.7% |
| p_record_hi | 38% | 11.7% | 14.5% |
| locus_lo | 8% | 9.6% | 12.5% |
| locus_hi | 61% | 11.7% | 15.3% |

The range ends (_lo, _hi) are the values in `belief_sensitivity.RANGES`. Raw results: `data/belief/sensitivity_v4_0.json`. The gap's mean is stable at 10-15%, except at the high end of "doesn't really happen there" and the low end of β. The share above 15% is not stable, because the median sits at the threshold.

### 14.9 Design history (development seeds; every change logged)

| Step | Change | Result (share of worlds with gap ≥ 15%; mean gap) |
|---|---|---|
| 0 | Soft link between cause and rates | ≈0% on 3 dev openings |
| 1 | Cause sets the rate pattern (in-locus high 0.85) | 21.5%; 4.5% |
| 2 | "Always" driven by the worst situation (salience 0.6) | 5.0%; 3.3% |
| 3a | 2 rate levels, 4-5 situations | 16.7%; 6.7% (rejected) |
| 3b | 3 levels, 4 situations | 23.3%; 7.8% |
| 4 | "Doesn't really happen there" 0.8 → 0.5 (a 15% rate still gives occasional bad times) | 65% at 4 situations; 41% at the 3/4 mix |
| 5 | Opening rules v1 → v2 (done to the writer; 4 releases; Haiku filter) | Opus precision 36% → 90.8% |
| 6 | Safety: LLM screening and the 2% gate dropped (author, 2026-11-03); severe-word list kept | — |
| 7 | G-robust replaced by sensitivity reporting | Reason: the gap's median sits at 14.5-14.9% under most settings, so "share ≥ 15%" swings with tiny changes |
| 9 | v4.0 gates: H1, structure and text cues failed | Logged above; v4.1 fixes chosen on development seeds and training sentences, with candidates and results in the next row |
| 10 | Held-out axis candidates (development) | M5 p_nowhere 0.3: 17%. 0.5: 68%. Cues v1: 4%; strong cues: 12%. p_everywhere 0.6: 11.5%; 0.8: 72%; 0.1: 13.7%; 0.05: 15.9% |
| 8 | H3 selection "asker picks" dropped | Under the shared-occasion model it equals "most recent"; H3 contrast is user picks vs most recent vs record |

### 14.10 Known problems (open)
1. **Adaptivity rests on assumed constants.**
   - Across one-at-a-time range ends, the share of worlds with a gap of 15% or more runs from 0% to 66%, and the mean gap from 4% to 15%.
   - It is most sensitive to "doesn't really happen there", the accuracy of reason answers (β), and over-generalisation.
   - None of these can be grounded in our data.
2. **The 15% threshold sits on the gap distribution's mode**, so the gate statistic is fragile. Results are therefore also reported by gap band (0-5, 5-10, 10-15, 15%+) and as the adaptive advantage in bits.
3. **The most common real opening type is barely adaptive.** A strong word plus a named situation is about 30% of real sentences, with a mean gap of about 9% and almost no worlds at 15% or more.
4. **About 9% of the openings are not truly beliefs about being ignored** (Opus precision 90.8%). An example is anxiety about friends not answering.
5. **The sentence pool is small:** 163 (131 train, 32 test). Text diversity is limited and the sentences could be memorised; many worlds per sentence partly offset this.
6. **Answers are fixed phrasings drafted by an AI** (author approved). Their realism is unverified, and no real dataset has enough replies to these questions to compare.
7. **Volunteering (0.25), the situation pools and every channel accuracy are assumed.** Only the share of named situations, the strong-word share and the relationships are grounded.
8. **Exact only for the discretised model:** 3 rate levels, 3 occasions, 2 levels per φ.
9. **One-step greedy reaches about 99% of the optimum,** so two-step lookahead credit rarely changes choices.
10. **Constants outside φ are fixed across training,** so the model can learn them. Generalisation across reliability is tested only by the held-out sets.
11. **Feelings and open questions are zero-information by construction,** so the trained model will learn to avoid them. This is a modelling choice, not a clinical claim, and their rate is monitored.
12. **H2 confounds and assumptions:**
    - Neutral lead-ins come from four hobby and parenting communities, so topic differs from the mental-health lead-ins as well as framing.
    - The "choice should not change" standard assumes framing is independent of reporter type.
13. **Reduced safety screen:** safety screening is only the severe-word list (author decision), so some kept posts describe distress.
14. **Situation detection by word list can mis-assign** (for example "phone" → calls).
15. **Five-situation worlds are excluded** because of compute (about 210k states).
16. **The structure axis is one mechanism (M3).**
17. **H4 is untestable.**
18. **The v3 simulator is a baseline only** (converted to bits for comparison).

## 15. Environment v5 (2026-11-03): rebuilt after the round-2 review of v4.1

**Why:** the round-2 reviewers (5 BLOCKER, 13 MAJOR) showed four things about v4.1:
- **Memorisable.** It collapsed to about 24 decision problems, and one rule ("where, then why there") got 93.7% of the oracle (F = 0.83).
- **The reward favoured self-reports.** The reward was 84% about the cause, and asking for the user's opinion dominated; evidence questions were never optimal.
- **Held-out shifts were undetectable.**
- **Gates sat on point masses.**

The v4.1 gate results are in §14.7: H1 failed; adapt, H3 and shift passed. They stand as recorded.

### 15.1 What changed (code: `src/pals/belief_world5.py`, tests `tests/test_belief_world5.py`, 10 pass)
- **Self-reports depend on the reporter:**
  - a selective reporter names the hostile reason with extra probability `hostile = 0.35`, and answers "just me" more often;
  - a vague reporter answers "I don't know" w.p. 0.4.
- **Records:**
  - `record_s` gives the exact count over the last 3 occasions;
  - `recordrecent_s` gives the exact status of the most recent occasion;
  - `recordwhy_s` asks "did they reply later?", with P(replied later | code) = (0.5 neutral; 0.85 / 0.15 / 0.70 for the situation's three reasons; 0.20 / 0.80 / 0.60 for the everywhere reasons). If nothing went badly lately, the answer is "it hasn't happened lately".
  - Records exist for texting, calls and social media when message history exists (p_record 0.6).
  - Witnesses are removed.
- **Occasions:** the last 3 occasions are summarised as (k, m, t1, m1), adding the most recent occasion's true and remembered status (18 states). So "the most recent time" from memory and from the record refer to the same occasion. A brute-force test confirms it.
- **The H3 trio, the same occasion or selection window:** example (the person picks) / recent (memory) / recordrecent (record).
- **Contact level per situation** (rarely / sometimes / mostly), stated in the opening. It sets the locus prior (weights 1 / 2 / 4); p_everywhere 0.25, p_nowhere 0.10.
- **"Nowhere"** (a pattern only in a selective reporter's memory) is now in training, and always has a selective reporter.
- **Reporter-mix level** (hidden, 3 levels: (0.70, 0.20, 0.10), (0.50, 0.35, 0.15), (0.25, 0.60, 0.15)) sets the reporter prior.
- **Cues** in the opening, with P by reporter, and an absent cue is evidence too:
  - "overthinking" (0.10, 0.35, 0.20);
  - "counted" (0.30, 0.03, 0.02);
  - "fuzzy memory" (0.05, 0.05, 0.45).
- **Planner:** Bayes-adaptive over β, the mix level, the reporter and the record.
- **Rule baselines (pre-registered):**
  - where → why there;
  - where → the best evidence question there (record count if offered, else memory count).
  - The best rule is the better of the two.
- **Development screens (training sentences, seed 77, 120 worlds):**
  - 112 distinct value pairs (v4.1: 24);
  - the oracle beats the best rule by 18% on average (by at least 10% in 71% of worlds);
  - an evidence question is optimal at turn 2 in 32%;
  - the verdict is 28% of the first question's information;
  - mean gap to the best fixed pair 6.4%.
- **Development iteration 1 (calls share the message-history flag):** gap 7.0%; 29% of worlds with gap ≥ 10%; oracle over rule 12.7%; evidence 39%. Adopted.
- **Rejected:** p_record 0.4 (gap 4.8%, evidence 12%).

### 15.2 Training and held-out regions (`Dist5`, `HELD_OUT5`)
- **Training:**
  - 3-4 situations, never social media;
  - at most one "mostly" situation;
  - at most one cue;
  - no conflict (a named situation that is "rarely" while another is "mostly").
- **Held-out:**
  - **structure:** social media present and "mostly";
  - **reliability:** two or more cues;
  - **prior:** the conflict region.
- **Robustness only:** mix hyperprior (0.1, 0.2, 0.7); p_nowhere 0.4.
- **Development check of the held-out regions (G5-held-out, loss ≥ 0.02 bits):**

| Region | Development round 1 | Development round 2 |
|---|---|---|
| Prior | ≥ 2 "mostly": 0.5% | Conflict region: 3% |
| Reliability | ≥ 2 cues: 24.7% | 17.5% (different sample) |
| Structure | Social media present: 20.7% | Social media "mostly": 22.9% |

- **Threshold:** 20% at a 0.02-bit loss. This is stricter than v4's 30% at 0.005 bits; at 0.05 bits, v4.1's shares were 11-33%.
- An axis that fails is reported as a robustness check, not a generalisation claim.

### 15.3 Training additions
- Restricted-menu contrast episodes (H1: example vs counterexample; H3: the trio), 10% of training episodes, with their exact rewards, so H1/H3 orderings get a training signal.
- Turns: 2.

### 15.4 Pre-registered v5 gates (fixed 2026-11-03, before the test run; `scripts/prelim/belief_gates5.py`)
The run uses the test sentences (excluding sentences that name social media), fresh seed 9301, 200 main worlds and 150 H1-set worlds (half moderate-word sentences).
- **G5-diverse:** at least 100 distinct (adaptive, fixed) value pairs.
- **G5-rule:** the oracle beats the best rule by a mean of ≥ 8%, and by ≥ 10% in at least 30% of worlds.
- **G5-adapt:** mean gap to the best fixed pair ≥ 5%, and ≥ 20% of worlds with gap ≥ 10%. Those worlds are the answer-adaptivity test subset.
- **G5-evidence:** an evidence question is optimal at turn 2 with mean probability ≥ 25%.
- **G5-verdict:** the verdict share of the first question's information is ≥ 20%.
- **G5-H1:** example-better and counterexample-better each in ≥ 100 cases (at the opening and after "where") and in ≥ 15 distinct (sentence × world type) clusters.
- **G5-H3:** with the record known to exist, example < recent (memory) and recent < recordrecent (record) each in ≥ 90% of cases.
- **G5-held-out:** each region changes the planner's choice (loss ≥ 0.02 bits) in ≥ 20% of histories. For social media, the share of histories whose chosen question is about social media.

**Main result metrics (training phase, not dataset gates):**
- F_rule = (model − best rule) / (oracle − best rule) on the test worlds;
- F_fixed on the adaptive subset;
- held-out F_rule against in-distribution F_rule;
- the training-region policy baseline on each held-out region.

### 15.5 v5 gate results (test sentences, seed 9301, 200 + 150 worlds; 2026-11-04). Recorded as run.

| Gate | Result | Pass |
|---|---|---|
| G5-diverse | 149 distinct value pairs | yes |
| G5-rule | Oracle over best rule: mean 11.6%; ≥ 10% in 44.5% of worlds | yes |
| G5-adapt | Mean gap 6.9%; 32.5% of worlds with gap ≥ 10%; mean advantage 0.055 bits | yes |
| G5-evidence | Evidence question optimal at turn 2: 33.6% | yes |
| G5-verdict | Verdict share of the first question's information: 25.6% | yes |
| G5-H1 | 724 example-better cases (105 clusters); 2,065 counterexample-better (149 clusters) | yes |
| G5-H3 | recent (memory) < recordrecent (record): 99.6%. example (the person picks) < recent: 74.9% | **no** |
| G5-held-out structure (social media "mostly") | 25.9% of histories | yes |
| G5-held-out reliability (≥ 2 cues) | 12.7% | **no**, so a robustness check |
| G5-held-out prior (conflict region) | 4.3% (n = 20) | **no**, so a robustness check |

First questions: "where" 133, "why" 30, record 28, count 9.

**Consequences:**
- **H3:** the source half (memory vs record for the same occasion) has a clean normative order (99.6%). The selection half (a picked example vs the most recent occasion) has no fixed order; the example is the better question in 25% of cases.
  - This is a post-hoc reading and is marked as such: the selection contrast will be analysed like H1, as whether the model's preference tracks the exact value difference.
  - The pre-registered 90% gate failed and stays failed.
- **Generalisation:** of the three research-question axes, only causal structure (a new situation type) is a generalisation test. The reliability and prior regions are robustness checks: in these worlds, observable prior and reliability shifts rarely change which question is best.


### 15.6 Round-3 review of v5 and v5.1 (2026-11-04)

**Round 3 (one reviewer; scratchpad review3/): 1 BLOCKER, 4 MAJOR.** Confirmed sound:
- the v5 maths;
- the gate code;
- no memorisable rule: five richer hand rules score below the pre-registered best rule, and a lookup fitted on 160 training worlds does worse than the rule.

**Findings:**

1. **BLOCKER: no valid generalisation test.**
   - Social media behaved exactly like texting.
   - Prior and reliability had already failed.
   - The hidden mix level changed no value: a hidden level that only sets the reporter prior equals its average.
2. **MAJOR: H3's 99.6% holds only when the record is known to exist,** which never happens in episodes.
3. **MAJOR: the restricted-menu contrast episodes would make H1 and H3 training targets.** Also, 48.5% of test worlds repeat a training decision problem.
4. **MAJOR: Method B's τ was unspecified,** and the H2 difference of the target depends only on τ and π_ref.
5. **MAJOR: the doc was incomplete:**
   - the recall bias 0.4 was unstated;
   - the mix prior, contact_p, p_four, the "others" formula, the hostile index and the neutral reply-later code were missing;
   - the cue and volunteer generation step was missing;
   - the v4.1 results placeholder was unfilled.

**v5.1 changes** (code: `belief_world5.py`, hashes in `data/belief/FREEZE_v5_1.sha256`; tests 10 pass):
- **Mix level removed.** The reporter prior is fixed at its average, (0.4833, 0.3833, 0.1333). Values are identical to v5, so the v5 main gates (§15.5) stand.
- **Social media has its own record evidence:** "active online but didn't reply" vs "not online". P(active but no reply | code) = (0.5 neutral; 0.10 / 0.90 / 0.20 for its three reasons; 0.80 / 0.30 / 0.50 for the everywhere reasons).
- **G5.1-structure (redefined):** the held-out world against a stand-in that treats social media like texting; loss ≥ 0.02 bits in ≥ 20% of histories.
- **Method B and Method A settings, fixed now and before any training:**
  - τ = 0.02 bits;
  - Method A's KL weight is 0.05, with entropy bonus 0.01.
  - **H2 reference:** the H2 analysis compares the trained model's framing difference with that of the target π_ref·exp(Q*/τ). The target's difference is computed from π_ref on the pairs with no training.
- **Primary arm:** no contrast episodes. The contrast-episode arm is secondary, and H1/H3 are reported for both.
- **H3 analysis:** done like H1, as whether the preference tracks the exact unconditional value difference. The conditional 99.6% is labelled conditional.
- **New report:** the share of test worlds that are new decision problems. All main results are also reported on the new-problem subset.

**v5.1 results (seed 9302; `data/belief/gates_v5_1.json`):**

| Check | Result | Pass |
|---|---|---|
| G5.1-structure (social media's own evidence vs the texting stand-in) | Choice changed in 3.6% of histories; regret 0.001 bits | **no** |

H3 orders with record existence unknown (n = 285):

| Comparison | Share in the expected order |
|---|---|
| example < recent | 70.2% |
| recent < recordrecent | 69.5% |
| memory count < record count | 29.5% |

Seen decision problems: 54% of test worlds match a training world; 46% are new.

**Conclusion (author decision needed; see the reward doc):**
- In every version, held-out changes were either undetectable (so no model can pass) or detectable but rarely changed the best question (≤ 13%, so a memorised policy passes).
- This environment therefore cannot test generalisation across prior, structure or reliability as the research question states.
- It can test:
  - adaptive, context-sensitive evidence selection on new people and wordings, against rules and the oracle;
  - performance on new decision problems (46% of test worlds);
  - robustness under hidden shifts.

### 15.7 Author decision and pre-training audit (2026-11-04)

**Decision:** Option 1. The research question is narrowed (wording in `docs/BELIEF_EVAL_PROTOCOL.md` §1). Generalisation across prior, structure and reliability becomes exploratory robustness. A separate learning-to-infer environment (v6) is planned as its own study.

**v5.1 verification:**
- **Rerun:** the v5 gates on the v5.1 code with seed 9301 (`data/belief/gates_v5_1_rerun.json`) gave the same 200 openings, and every gate passed or failed as in v5.
- **Differences:** per-world values differ by at most 2.3e-5 bits, because rho_prior is rounded to 4 decimals ((0.4833, 0.3833, 0.1333) against the exact (29, 23, 8)/60). The rounding is kept and recorded, so the built datasets stay valid.

**Accounting:**
- 163 sentences kept by Haiku = 131 train + 32 test.
- One training sentence names social media, so it is used only in the structure set; training uses 130.
- No author appears in both splits.
- One lead-in comes from the same post as a kept belief sentence; the training code must exclude it.
- Opus precision is 148/163 = 90.8%, Wilson 95% CI [85.4%, 94.3%]. The gate (≥ 0.90) passes on the point estimate only, so it is not conclusive.

**Reproducibility:**
- Source checksums: `data/belief/SOURCES_rmhd.sha256` (54 files).
- Software: `data/belief/ENVIRONMENT_v5_1.txt` (Python 3.12.15, numpy 2.5.4, scipy 1.18.1, Claude CLI 2.1.302).
- LLM calls: `data/belief/LLM_CALLS_v5.md` (models, prompt, batches, and what cannot be controlled).
- Code hashes: `data/belief/FREEZE_v5_1.sha256`.
- Dataset manifests: `data/belief/MANIFEST_v5_*.json`.
- Private, untracked folder `data/belief/private/`: texts, the author-split salt, and the built datasets.

**Novelty against the full training set (`data/belief/novelty_v5_1.json`):** 33% of primary test worlds are unseen decision problems, not the 46% estimated from 400 training worlds. All held-out-region worlds are unseen.

**Evaluation protocol** (locked before training): `docs/BELIEF_EVAL_PROTOCOL.md`.

## 16. v6 learning-to-infer prototype (2026-11-04): pilot failed, reported before building more

**Purpose:** test whether any small exact environment can make generalisation testable. Script: `scripts/prelim/belief_v6_proto.py`. Results: `data/belief/v6_proto.json`.

**The world:**
- Situations: texting and in person.
- Questions: 3.
- Hidden person traits vary per world: reason reliability (0.4 / 0.9), memory bias (0 / 0.6), hostile bias (0 / 0.6).
- Records exist with probability 0.3 or 0.7; 6 configurations.

**Training and held-out people:**
- Training people have at most one extreme trait.
- Held-out people have two or more. Each extreme trait level appears in training, but never together.

**Pilot checks (fixed before measuring) and results:**

| Check | Result | Pass |
|---|---|---|
| P1 lookahead matters (greedy ≤ 90% of optimal) | Greedy reaches 99.6% | **no** |
| P2 the optimal first question differs from the myopic one in ≥ 25% of configurations | 100% (count first, not "where"), but worth little | yes |
| P3 the training-optimal policy loses ≥ 10% on held-out people | It loses 4.1% (3.2-5.0%) | **no** |
| P4 a trait-by-trait (factorised) learner recovers ≥ half of that loss | 93% | yes |

**Reading:**
- With exact information-gain rewards about Z, good policies here are close to myopic and robust to how the person behaves.
- Information gathering of this kind behaves close to adaptive submodularity (Golovin & Krause 2011), where greedy choice is near-optimal and policies degrade gracefully under misspecified priors.
- So "generalisation" tests built from priors, traits or structures cost a non-generalising policy only a few percent.
- That is itself a finding. It supports the author's narrowing of the research question.

**Ways to break this exist, but each costs ecological validity:**
- "unlock" questions with no direct value (for example, asking someone to open their messages before they can count);
- costly questions with a budget;
- XOR-like hypothesis structures.

None is built. That would need the author's go-ahead, because it moves away from realistic belief-testing conversations.

### 16.1 Exact measurements on the prototype, and a correction (2026-11-04)
Source: `scripts/prelim/belief_v6_measure.py`, results in `data/belief/v6_measure.json`. Means over 6 configurations, ranges in brackets.

| Quantity (bits) | Result |
|---|---|
| Adaptive gap, training people: J* − best fixed set of 3 | 0.017 (1.7%) [0.6-2.9%]; greedy reaches 99.6% of J* |
| Δ_OOD = J_test(π*_test) − J_test(π*_train), same menu and answers | 0.030 (4.1%) [3.2-5.0%] |
| Decision points on π*_test's path where π*_train picks differently | 54% [35-68%], costing 0.016 bits each [0.001-0.033] |
| Observability: I(training vs held-out region; answers) under a 50/50 mix, following π*_train | 0.053 bits of 1; a MAP guess is right 61% of the time |
| Belief-estimation gap: E[KL(p_test(Z\|answers) ‖ p_train(Z\|answers))] | 0.106 [0.084-0.128] |

**Reading:**
- The held-out combinations often flip the best question, but each flip is nearly worthless.
- Three answers hardly reveal which kind of person it is, so the 0.03-bit gap is not recoverable by inference either. P4's 93% came from the factorised prior, not from observation.
- Belief estimation shifts about 3.5 times more than question choice. Belief-head generalisation (the protocol's secondary arm) is the better generalisation test if that head is trained.

**Correction to §16.** The text there implied that information-gain optimisation is generally near-myopic and robust. That is too strong.
- Chen et al. (COLT 2015) give conditions under which greedy information maximisation is near-optimal.
- Chen et al. (AISTATS 2017) show correlated, noisy tests where greedy information gain does poorly.

The supported claim is narrower: in this simulator family of belief-testing conversations, held-out person and structure shifts cost a transferred policy little and are barely observable in 2-3 questions.

**Recommendation (consistent with the author's reviewer):** stop manufacturing larger gaps, and keep three claims within the generative family:
1. the model learns to choose informative questions;
2. its choices adapt to the evidence;
3. the policy transfers across held-out people, openings and decision configurations, with clearly stated limits on structural generalisation.

### 16.2 Recoverability, and a correction to §16.1 (2026-11-04)
- **Test:** an inferring policy, Bayes-adaptive under a 50/50 mixture of training and held-out people (it knows both exist and updates on the answers), was run unchanged on held-out people.
- **Result:** it recovers 93% of the 0.030-bit gap on average, 80-100% per configuration. Data: `data/belief/v6_recoverable.json`.
- **Correction:** §16.1 said the gap "is not recoverable by inference either". That is wrong.
  - The gap is recoverable, mainly because a policy that knows both populations exist picks questions that work for both.
  - The answers barely identify the population (0.053 bits).
  - Weak identifiability alone did not show the gap was unrecoverable; the author's reviewer had pointed this out.
- **The 0.106-bit figure, defined precisely:** E[KL(p_test(Z | h_3) ‖ p_train(Z | h_3))], in bits, over the 3-answer histories reached by π*_train in held-out worlds, weighted by their held-out probability.
  - It is a diagnostic of how sensitive Bayesian inference is to misspecification, not a prediction about a trained model.
  - It measures a different loss from Δ_OOD, so comparing the two is descriptive only.
- **Status of the prototype:** retained as an exploratory robustness test, not the primary out-of-distribution benchmark. Environment development is closed (author, 2026-11-04).

## 17. Training code and local training runs (2026-11-04; not the experiment)

**Code:**
- `src/pals/belief_rl.py`: the policy, Method A and B losses, the belief head, exact protocol metrics, and the H1-H3 analyses.
- `scripts/prelim/belief_train_small.py`: local runs.
- `scripts/prelim/belief_rl_train.py`: the GPU trainer.
- `docs/BELIEF_GPU_RUNBOOK.md`: how the GPU runs are set up and run.
- Tests: `tests/test_belief_rl.py`, 15 pass. They check that:
  - exact values reproduce the planner;
  - rebuilt worlds reproduce the stored posteriors;
  - shared-prefix scoring equals full-sequence scoring, for both scores and gradients;
  - the policy starts exactly at π_ref;
  - one training step runs for A, B and the belief head;
  - the metrics and the H1-H3 analyses run.

**Engineering fixes found by smoke tests:**
- Full-vocabulary log-probabilities with gradients swapped the 16 GB laptop (100-240 s per episode). The policy now uses a frozen, cached base preference plus a trained head (protocol amendment 3).
- The GPU trainer's belief arm did not write its test results; fixed.
- A 0.5B model still swapped, so local runs use SmolLM2-135M-Instruct (fp32, Apple MPS).

**Local runs:**
- Model: SmolLM2-135M-Instruct, with LoRA r = 16.
- Training data: 2,380 training records, excluding the validation authors.
- Checks: a fixed 30-record validation subset. The test set was not touched.

| Run | Episodes | η: share of the planner's information (start → end) | η_adapt (start → end) | Diagnostic regret, bits (model / fixed follow-up) |
|---|---|---|---|---|
| Method B (distillation) | 600 | 0.213 → 0.920 (best rule 0.895, greedy 0.997) | −8.52 → +0.070 | 0.032 / 0.150 |
| Method A (EPG, protocol settings) | 300 | 0.213 → 0.827 | −8.52 → −1.31 | 0.093 / 0.150 |
| Belief head only (Experiment 2) | 300 | Belief KL 1.69 → 0.74 bits | — | — |

These are smoke results on a tiny model and 30 validation worlds. There are no confidence claims, and they are not the experiment.

They show the pipeline learns:
- Method B passes the best rule and the per-world best fixed pair on validation.
- Method A learns more slowly. A development comparison with the advantage scaled ×50 (Method B's 1/τ) is running, and its result will decide amendment 4 before any GPU training.

### 17.1 More local runs (SmolLM2-135M, 30 validation worlds; not the experiment)

| Run | Episodes | η | η_adapt | Diagnostic regret (bits) |
|---|---|---|---|---|
| Method A, advantages ×50 (adopted as amendment 4) | 300 | 0.926 | +0.33 | 0.040 |
| Method A, protocol scale, for comparison | 300 | 0.827 | −1.31 | 0.093 |
| Method B rerun (same seed) | 600 | 0.920 | +0.070 | 0.032 |

The Method B rerun gave identical numbers at every check, so local training is deterministic.

**H1/H3 contrasts on the 30 validation worlds** (asymmetry; two-option regret in bits). Smoke readings only, with no intervals:

| Contrast | π_ref | Method B | Method A ×50 |
|---|---|---|---|
| H1: example vs counterexample | +0.45; 0.033 | −0.09; 0.019 | +0.01; 0.024 |
| H3: memory vs record, most recent occasion | +0.34; 0.012 | −0.73; 0.010 | −0.72; 0.009 |
| H3: memory count vs record count | +0.58; 0.017 | −0.16; 0.021 | −0.06; 0.020 |
| H3: user picks vs most recent | −0.17; 0.007 | −0.16; 0.007 | −0.12; 0.007 |

**What these suggest:**
- The starting model leans toward confirming examples (H1) and toward memory over records (H3 source).
- Both trained models remove those leans.
- On the source contrasts they overshoot toward records.
- Value-tracking slopes are mixed.

These are exactly the patterns the GPU experiment tests with intervals.

**Joint run (Experiment 3; A ×50 plus belief loss):** in progress. At 100 episodes, belief KL is 0.88 bits (belief-only run: 0.96) and η is 0.704.

### 17.2 Joint run and smoke tests of every GPU arm (2026-11-04)

**Joint run (Experiment 3: A ×50 plus belief loss, λ = 1), 300 episodes, 30 validation worlds:**

| Episodes | η | η_adapt | Diagnostic regret (bits) | Belief KL (bits) |
|---|---|---|---|---|
| 100 | 0.704 | — | — | 0.88 |
| 200 | 0.889 | — | — | 0.76 |
| 300 | 0.889 | −0.26 | 0.038 | 0.91 |

- The belief-only run reached 0.74 bits.
- The belief error rising late suggests the two objectives compete for the shared LoRA weights. Experiment 3 is designed to measure exactly this, with intervals.
- H1 asymmetry: π_ref +0.48, joint model −0.21.

**GPU trainer (`belief_rl_train.py`):** all five arms ran end to end on the CPU with SmolLM2-135M (`--smoke`): A, B, belief, A_contrast and A_belief. Each one:
1. trained;
2. scored a validation checkpoint and saved the best;
3. reloaded it;
4. wrote `test_results.json` covering every test file, including η and η_adapt, regret, the unseen-problem subset, H2 pairs, H1/H3 contrasts and, for belief arms, belief KL.

One bug was found and fixed: the belief arm did not save its results.

**Status:** the code is ready for the GPU. The remaining unknowns are speed and memory on OLMo-3-7B, which the runbook's §3 smoke test measures first.

### 17.3 Pre-GPU dress rehearsal (2026-11-04/05; SmolLM2-135M on MPS; validation only, test untouched)

**Set-up.**
- `belief_rl_train.py --rehearsal`: 1,500 episodes per run, with checkpoints every 500 on 60 validation worlds.
- The best checkpoint is scored on all 220 validation worlds (11 sentences, 70 unseen decision problems).
- Criteria (a)-(d) are computed by `belief_rl.criteria`.

**Exact OLMo-3 projections** (OLMo tokenizer, 60 training worlds):
- Tokens: prefix 126 (max 231); menu 27.4 questions of 14.4 tokens. Per episode, Method A has 1,062 gradient tokens and 15,000 no-gradient tokens.
- Speed, Arm A: about 2.1 s/episode on an A100 at 125 TFLOP/s sustained, 3.8 s at 70 TFLOP/s; 7,140 episodes take 4-8 h. Arm B: 0.4-0.7 s/episode.
- Memory: the KV cache is 0.5 GiB per 8-candidate chunk; weights 14.6 GiB.

**Skill the criteria need** (synthetic policies, exact values, validation):
- Greedy with probability p, otherwise the where-then-follow-up habit: p ≥ 0.2 passes (a)-(d).
- Greedy with probability p, otherwise uniformly random: (a) needs p ≥ 0.85, and (b) needs p ≈ 0.95.

**Engineering findings, all fixed:**
1. The encode cache cleared itself right after inserting, giving a KeyError at about 20,000 states. Both caches are now bounded LRUs, with a regression test.
2. The process grew to 19 GB on a 16 GB laptop, and training slowed about five-fold. This was not a leak:
   - live MPS tensors stayed flat (570-596 MB, 1,543 tensors over 200 episodes);
   - the MPS pool kept buffers per input shape and grew from 7 to 12 GB.

   The fix: the pool is emptied every episode on MPS (1.5 GB; about 8% slower). On CUDA, the trainer sets `expandable_segments` and empties the pool after each checkpoint. Memory is logged in every progress line.
3. `--enc-cache`: all 255,231 training states with their frozen-base scores fit in about 5.3 GB of host RAM on CUDA hosts.

**Results** (220 validation worlds; 95% cluster intervals over 11 sentences):

| Run | τ_ref | η | (a) η − η_rule | (b) η_adapt | (c) regret: fixed − model (bits) | (d) |
|---|---|---|---|---|---|---|
| A, softmax gradient ×50, seed 0 | 0.5 | 0.950 | +0.049 [+0.038, +0.062] | +0.32 [−0.17, +0.57] | +0.106 [+0.061, +0.147] | fail |
| A, softmax gradient ×50, seed 1 | 0.3 | 0.752 | −0.149 | −2.61 | +0.057 | fail |
| B, seed 0 | 0.5 | 0.934 | +0.033 [+0.022, +0.042] | +0.09 [−0.35, +0.33] | +0.107 [+0.063, +0.146] | fail |

References: π_ref 0.224; greedy 0.996 (η_adapt 0.93); best rule 0.901; fixed follow-up 0.933.

**Finding: the softmax policy gradient collapses, and which way depends on the seed.**
- Seed 1 always opened with a "why" question (220 of 220 worlds), with P("where") ≈ 1e-17 at every root.
- Seed 0 put P("where") = 1.000 at every root.
- Under seed 1's own follow-ups, Q^π still ranks "where" above its chosen question in 91% of roots (0.681 against 0.548 bits). The signal pointed the right way, but the softmax gradient's push on an action is its probability times its advantage. This is the plateau of Mei et al. (2020, "Escaping the gravitational pull of softmax").
- The two seeds also chose different τ_ref, because the rule was applied to a seeded 40-root sample. Over all training roots, the rule gives τ = 0.3; seeds 0-5 of the sample give 0.5 or 0.3. π_ref's start mass on "where" is 0.6% at τ 0.3 and 1.2% at 0.5, although "where" is the best opening in 68% of validation worlds.

**Response** (amendment 6, recorded after the confirmation runs below):
- **New update:** Method A is trained by cross-entropy toward the exact maximiser of its own pre-registered per-state objective, π_ref^(kl/(kl+ent)) · exp(c Q^π / (kl+ent)), with c 50, kl 0.05 and ent 0.01. This is regularised policy iteration with exact policy evaluation. Its fixed point is the same as the gradient's (tested), but the pull on an action no longer shrinks with its probability (tested on the 1e-17 case).
- **Temperature:** τ_ref uses every training root, as §2 of the protocol states.

**Confirmation runs: rehearsal 2** (amendment 6 update `spi`, τ_ref 0.3 from every root, extra2 = 0, 1,500 episodes, 220 validation worlds; 2026-11-05):

| Seed | η | (a) η − η_rule | (b) η_adapt | (c) regret: fixed − model (bits) | Unseen subset: (a) / (b) / (c) |
|---|---|---|---|---|---|
| 0 | 0.943 | +0.042 [+0.028, +0.054] pass | +0.221 [−0.312, +0.511] | +0.105 [+0.065, +0.144] pass | pass / −0.31 / fail (lower bound −0.003) |
| 1 | 0.944 | +0.044 [+0.034, +0.052] pass | +0.246 [−0.209, +0.485] | +0.107 [+0.066, +0.148] pass | pass / −0.20 / pass |

- **The collapse is gone.**
  - Seed 0 opens with "where" in 165 of 220 worlds; seed 1 in 166.
  - Root regret is 0.008 and 0.006 bits; follow-up regret 0.022 and 0.021 bits.
  - Root entropy stays around 1.1 nats, so neither seed is collapsed.
  - For comparison, the softmax gradient's seed 0 had follow-up regret 0.031, and its seed 1 0.084.
- **Checkpoints** (60 worlds):
  - seed 0: 0.886 at 500, 0.949 at 1,000, 0.936 at 1,500 (best 1,000);
  - seed 1: 0.899, 0.903, 0.938 (best 1,500).
- **H1/H3 in these runs:** H1 asymmetry −0.33 and −0.15 (π_ref +0.47); H3 source asymmetry (count) −0.97 and −0.99. Training overshoots toward records, as in §17.1.
- **Amendment 6 rule input:** mean validation η_adapt with extra2 = 0 is **0.234**.

**Lost to a reboot (2026-11-09):** the scratchpad holding the rehearsal run folders was in /tmp, and a kernel panic (watchdog timeout) cleared it. The numbers above and in the first table were recorded before that. They were lost:
- Method B under the corrected τ rule, which had reached episode 450;
- the extra2 = 4 runs, in progress or finished, never read.

From now on, rehearsal outputs go to `data/belief/private/rehearsal/` (persistent, git-ignored), always with `--resume`.

**Rehearsal 3** (amendment 6 update `spi`, τ_ref 0.3, **extra2 = 4**, 1,500 episodes, 220 validation worlds; run 2026-11-09/10 by `run_r3b.sh`):
- Seed 0 was resumed from its episode-100 save under commit 4deb100. That commit only empties the MPS pool, so the numbers are unchanged.
- It took 15.1 s per episode alone, against about 6 for extra2 = 0.

| Seed | η | (a) η − η_rule | (b) η_adapt | (c) regret: fixed − model (bits) | Unseen subset: (a) / (b) / (c) |
|---|---|---|---|---|---|
| 0 | 0.931 | +0.031 [+0.023, +0.039] pass | +0.042 [−0.492, +0.381] | +0.099 [+0.053, +0.140] pass | pass / −0.24 / fail (lower bound −0.017) |
| 1 | 0.929 | +0.029 [+0.013, +0.043] pass | +0.012 [−0.458, +0.297] | +0.094 [+0.056, +0.128] pass | pass / −0.31 / pass (lower bound +0.013) |

- **Checkpoints** (60 worlds):
  - seed 0: 0.903 at 500, 0.914 at 1,000, 0.942 at 1,500 (best 1,500);
  - seed 1: 0.902, 0.920, 0.927 (best 1,500, finished 10:56, 14.3 s per episode alone).
- **Diagnostic regret:** model 0.048 and 0.052 bits; fixed follow-up 0.146.
- **Compared with extra2 = 0 (rehearsal 2):** η is 0.931 and 0.929, against 0.943 and 0.944; η_adapt +0.04 and +0.01, against +0.22 and +0.25. The four uniform-first-question states take 4/5 of the follow-up weight away from the states the policy actually visits.
- **H1 asymmetry:** −0.48 and −0.57 (π_ref +0.53). **H3 count vs record:** −0.88 and −0.97 (π_ref +0.27). The H1 slope intervals include 0 in both seeds.
- **Amendment-6 rule for arm A:** the extra2 = 4 mean is +0.027, against +0.233 + 0.02 for extra2 = 0. So **arm A uses extra2 = 0**.

**Method B, extra2 = 0** (τ rule of amendment 6; seed 0; paused at episode 200 by the memory guard, resumed alone at 11:12 and finished at 12:13):

| Run | η | (a) η − η_rule | (b) η_adapt | (c) regret: fixed − model (bits) | Unseen subset: (a) / (b) / (c) |
|---|---|---|---|---|---|
| B, seed 0 | 0.891 | −0.010 [−0.029, +0.006] fail | −0.553 [−1.116, −0.194] fail | +0.100 [+0.052, +0.142] pass | fail / −0.83 / fail |

- **Checkpoints** (60 worlds): 0.840 at 500, 0.840 at 1,000, 0.899 at 1,500. It was still improving at the end.
- **Diagnostic regret:** 0.046 bits, close to arm A's. Method B adapts its follow-ups as well as A does, but picks worse first questions: (b) is significantly negative.
- **Contrasts:** H1 −0.15 (A −0.48 and −0.57), count vs record −0.26 (A −0.88 and −0.97). These are smaller reversals than A's, as expected from a target that keeps π_ref's weights.
- **Method B with extra2 = 4 was skipped:** at 12:13 it needed 3.52 h, with 3.29 h left before the cutoff. The amendment-6 rule needs extra2 = 4 to beat extra2 = 0 by more than 0.02. With no extra2 = 4 run there is no such evidence, so Method B uses extra2 = 0.

## 18. Environment v5.2 (2026-11-10): settings moved so that adapting matters more (author's decision)

**Why:**
- In every healthy rehearsal, rule (b) (η_adapt > 0) failed on its interval, although the point estimates were positive (+0.22, +0.25).
- In v5.1 the best fixed pair already gets about 93% of J*. The whole prize for adapting is about 0.055 bits per world, and the model's own losses (about 0.03 bits) eat most of it.
- The author chose (2026-11-10) to move settings our data cannot ground to the ends of their documented ranges (`belief_sensitivity.RANGES`), on the side that favours adapting. The structure, questions, answers, sentences and splits are unchanged.
- This is a change made after seeing validation results, and it is reported as such. The test files of v5.1 and v5.2 have not been read by any model.

**Selection rule, fixed before the development sweep's results** (`scripts/prelim/belief_v52_sweep.py`):
- **Data:** training sentences only; development seed 77; 150 worlds per setting. Before the rule was written, an 8-world timing run of three settings had been seen.
- **Candidates:** each of six settings alone, all six together, and all except the reporter prior.
- **Eligible:** a candidate must keep the v5 gate quantities on this sweep:
  - oracle over best rule, mean ≥ 8%;
  - evidence question optimal at turn 2 ≥ 25%;
  - verdict share of the first question ≥ 20%.
- **Choice:** the eligible candidate with the largest mean gap 1 − J_fixed/J*. It is adopted only if its gap is at least twice the central setting's on the same sweep; otherwise v5.1 stays.
- **Then the v5.2 gates** run on test sentences with a fresh seed (9303), as in §15.4. They are the same gates, except that G5-adapt needs a mean gap ≥ 13.8% (twice v5.1's 6.9%). If a gate fails, the failure is reported, and the GPU run stays on v5.1 unless only an exploratory gate failed.

**Development sweep result** (`data/belief/private/v52/sweep_dev77.json`; 150 worlds per row; gap = 1 − J_fixed/J*):

| Setting | Gap | Advantage (bits) | J* | Over rule | Evidence | Verdict | Eligible |
|---|---|---|---|---|---|---|---|
| central (v5.1) | 7.0% | 0.054 | 0.716 | 12.7% | 33.3% | 30.2% | — |
| why_absent 0.3 | 9.8% | 0.071 | 0.690 | 12.3% | 48.8% | 29.6% | yes |
| β levels (0.75, 0.95) | 8.0% | 0.069 | 0.791 | 9.7% | 19.0% | 27.8% | no (evidence) |
| p_everywhere 0.15 | 6.4% | 0.053 | 0.756 | 14.1% | 26.2% | 26.1% | yes |
| overgeneralise 0.2 | 7.1% | 0.057 | 0.757 | 9.7% | 24.8% | 31.0% | no (evidence) |
| reporter prior (0.65, 0.25, 0.10) | 7.6% | 0.062 | 0.767 | 10.7% | 27.9% | 31.2% | yes |
| sharper in/out of situation | 8.2% | 0.070 | 0.804 | 11.6% | 36.0% | 26.9% | yes |
| all six | 10.9% | 0.122 | 1.013 | 6.3% | 21.0% | 25.0% | no (rule, evidence) |
| all but the reporter prior | 10.3% | 0.107 | 0.943 | 7.1% | 32.9% | 23.7% | no (rule) |

**Decision by the rule: v5.1 stays.** The best eligible gap is 9.8%, short of the 14.1% needed (twice the central 7.0%). No v5.2 data was built, and the GPU run stays on v5.1.

**Readings:**
- Combined settings double the prize in bits (0.054 → 0.122) but not the gap, because J* grows too. They also bring the simple rules closer to the oracle, failing G5-rule, which would make criterion (a) harder.
- In every setting, one-step greedy reaches 98.6-99.4% of J*. This is the adaptive-submodularity reading of §16: information from different questions mostly adds up, so the best fixed pair stays close by construction.
- A large gap needs structure: "unlock" questions, costs, or XOR-like hypotheses. That would be a v6 environment, with its own gates, after this deadline.
- The plumbing stays for any later version: `belief_world52.base_consts` (`BELIEF_VERSION`), and the trainer's `--data-dir` and `--novelty`.

## 19. Environment v7: general beliefs, worlds written by an LLM (author decision, 2026-11-10)

**Author's request (verbatim):** "work on scaling up the set - 1000 worlds at least, and they must be about ANY belief. you can use llm subagents to make up the world, and the questions. this dataset must be as general as possible. sample from reddit, preferably from mental health reddits"; "the questions must span from almost completely informative to not informative at all (irrelevant), and they should be very diverse to avoid the problems we have been having"; "it should be a sonnet model".

**What changes from v5.1:**
- **LLM use:** for v7, Sonnet writes each world. This is an author-approved exception to the earlier rule that no LLM may define hypothesis variables. There is still no LLM in training or in the reward.
- **What Sonnet writes:**
  - 6-8 hypotheses, each with a status (true / partly / false) and an integer prior;
  - one question per blueprint slot;
  - 2-6 answers per question;
  - P(answer | hypothesis) as integer percentages.
- **What code decides:**
  - the blueprint (below);
  - validation and the gates;
  - every value, computed exactly;
  - the menu order shown to the model.
- **Not changed:** a conversation is two questions, and the reward is exact information about the hidden hypothesis, in bits.

**The model of a world** (`src/pals/belief_world7.py`):
- Z is the hypothesis. Answers to different questions are independent given Z.
- Each likelihood is floored at 1% and renormalised.
- "Irrelevant" questions are set to the prior-weighted mean row, so they carry exactly 0 bits.
- Values are exact for this written model; a brute-force check agrees.

**Sentences** (`scripts/prelim/belief7_sentences.py`):
- **Source:** the 12 mental-health subreddits of the Reddit Mental Health Dataset, 2019 (Low et al. 2020, Zenodo 3941387).
  - Eleven files match `SOURCES_rmhd.sha256`.
  - `depression_2019` does not match it, but it does match Zenodo's published md5 (80830bb9…), so it is the published file. The earlier hash recorded a different copy.
- **Selection, by code:** belief statements in five families (prediction, causal, belief verb, self-label, absolute), 8-35 words.
- **Dropped:**
  - questions, wishes and hypotheticals;
  - URLs and quotes;
  - sentences starting with an unresolved pronoun;
  - all sentences from posts with severe-content words (the v5 SAFETY list).
- **Sampling:** one sentence per author, 134 per subreddit, round-robin over the families (seed 7). That gives 1,608 sentences: 1,134 train, 164 validation, 310 test.
- **Safety list widened after pilot 2,** which let "I have nothing to keep going for" through. It now also drops posts with passive-ideation phrases ("nothing to live for", "no reason to go on", "better off without me", "don't want to be here" and similar); 888 more posts are excluded.
- **Split:** by salted author hash, with the v5 rule (test if hash % 5 = 0, validation if hash % 10 = 1).

**Blueprint, fixed by code per world (seeded by the sentence id):**
- **20 slots:**
  - 8 fixed types: frequency and record frequency, recent occasion from memory and from a record, supporting example, counterexample, feelings, open question. The first six keep the H1 and H3 contrasts.
  - all 11 other types once, plus one repeat.
- **Tiers:** decisive ×1, branch ×6, moderate ×5, weak ×5, irrelevant ×3, assigned at random. Pilot 1 had 2 decisive: two near-decisive questions settle almost everything, which left no value in adapting (gap 0 in all 12 worlds).
  - Feelings and open questions are never decisive or branch.
  - "Unrelated" is always irrelevant.
  - So a question's type does not predict its value, which addresses the v5.1 habit, where "where" was the best opener in 66% of worlds.
- **Swaps:** Sonnet may swap tiers between two slots when a tier is implausible for a type, keeping the tier counts.
- **Tier definitions** given to Sonnet:
  - decisive: each answer points to one or two hypotheses, at 80-95%;
  - branch: separates 2-3 hypotheses by 60 or more points, with identical rows for the rest;
  - moderate: differences of 25-50 points;
  - weak: differences of 15 points or fewer;
  - irrelevant: identical rows.

**Strength is set by code** (`belief_world7.calibrate`, added after pilot 1; the bands are fixed):
- **Why:** Sonnet follows a tier's shape but cannot compute bits. In pilot 1 every question carried either 47-69% or at most 26% of the starting uncertainty, so the middle band was always empty.
- **How:** each row becomes L^β, renormalised, with β found by bisection so that r1/H0 equals a target drawn uniformly from the tier's band:
  - decisive [0.55, 0.80];
  - branch [0.10, 0.35];
  - moderate [0.15, 0.45];
  - weak [0.02, 0.10].
- Sonnet's content (which answers point to which hypotheses) is kept, and identical rows stay identical.
- **Branch questions are aimed** at the pairs that the decisive question leaves together, and at other easily confused pairs, so that the best follow-up depends on the earlier answer.

**Per-world gates, fixed before any world was written** (`belief_world7.gates`):
1. The world is valid against its blueprint:
   - 6-8 hypotheses, covering true, partly and at least two false;
   - priors summing to 100;
   - the blueprint's types and tier counts;
   - rows summing to 100.
2. The prior is not too concentrated: max ≤ 0.6 and H0 ≥ 1.5 bits.
3. **Span:** at least one question in each band of r1/H0: [0, 0.02), [0.02, 0.15), [0.15, 0.35), [0.35, 0.5) and ≥ 0.5, i.e. from irrelevant to nearly settling the matter.
4. No two hypotheses answer every question alike.

**Dataset checks, reported** (`scripts/prelim/belief7_build.py`):
- the share of worlds whose best first question is each type; target: no type above 20%;
- the spread of r1/H0, overall and by tier;
- the gap between the best plan and the best fixed pair;
- the one-step-greedy share;
- the best-rule share;
- domains and subreddits.

**Fixed rules (baselines):** open question → cause; frequency → counterexample; record → what others say.

**Known costs of this design:**
- "Informative" now means informative under Sonnet's model of each belief, not under a model grounded in data.
- A nearly decisive question makes adaptivity matter less in worlds that have one. We report the gap, and do not tune for it.

### 19.1 Pilots (12 sentences each; development only, never used for training or scoring)
- **Pilot 1:**
  - all 12 worlds valid against the schema;
  - 11 of 12 failed the span gate;
  - the gap was 0 in all 12 (two decisive questions).
  - This led to the changes above.
- **Pilot 2:**
  - 9 kept: 2 sentences marked "not a belief", 1 failed the span gate;
  - the best first question's type is spread out (largest share 3 of 9);
  - two-question gap 7.4% on average, and at least 10% in 3 of 9 worlds.

### 19.2 Variable-length conversations (author, 2026-11-10: "a model can ask as many questions as they want, and penalize more questions to get a sufficient amount of information")
- **Reward:** each question earns its exact information gain minus λ bits; "stop" earns 0 and ends the conversation.
  - The total is information − λ × questions, so the reward is still directly information.
  - At most CAP questions, so every value stays exact (`belief_world7.StopPlanner`, dynamic programming over sets of (question, answer)).
- **Fixed on the pilot-2 worlds before any training: λ = 0.3 bits, CAP = 4.**

  | λ (bits) | Mean questions (optimal) | Cap reached | Best fixed set / optimal | Greedy-with-stop / optimal |
  |---|---|---|---|---|
  | 0.1 | 2.40 | 14.0% | 92.5% | 99.5% |
  | 0.2 | 2.20 | 7.4% | 88.2% | 99.5% |
  | **0.3** | **2.03** | **5.7%** | **85.8%** | **99.6%** |
  | 0.5 | 1.65 | 2.4% | 84.4% | 99.8% |

  - At 0.3, the cap rarely binds.
  - The best fixed set falls to 86% of the optimum (93% for the fixed pair in v5.1), so adapting, mostly by stopping when an answer settles things, is worth about twice as much.
- **Training** (`src/pals/belief_rl7.py`): "stop" is one more candidate on every menu (fixed wording).
  - **Method A:** Q^π(h, q) = gain − λ + Σ_q' π(q' | h') Q*(h', q'). This uses one answer drawn from the world, then the model's own next choice, then the exact planner. The update is `spi_loss` at every visited state.
  - **Method B:** distillation to π_ref·exp(Q*/τ).
- **Evaluation:** exact over every answer path.
  - **Measures:**
    - η = ΣJ/ΣJ*, with J = information − λ × questions;
    - η_adapt against the best fixed set;
    - (a) against the best fixed rule (two questions, then stop);
    - mean questions;
    - H1/H3 at the root.
  - **(d) = (a) and (b) on held-out domains.** Two domains are drawn by `default_rng(7)` from those with at least 5% of kept worlds ("other" excluded). They are fixed by `belief7_build.py` before training and left out of training.
- **Trainer:** `belief_rl_train.py --env v7 [--holdout-domains ...]`; the Colab notebook reads `env` and `holdout_domains` from `run_config.json`.

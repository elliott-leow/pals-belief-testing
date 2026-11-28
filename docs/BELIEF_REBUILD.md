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

## 20. Environment v7.1 (2026-11-11): the writer sets each question's strength from its content; the model itself is trained

**Why (audit of v7.0 on 161 kept train/validation worlds; test rows unread):**
- The blueprint gave each question its tier at random, and the writer swapped tiers on 0.1% of questions. The sign of the counterexample-vs-example and record-vs-memory value differences followed the dice in 96-100% of worlds.
- Code then raised likelihood rows to exponents of median ×3.5 to ×6.7; 27-30% of branch and weak questions hit the ×54.6 limit.
- The one decisive question was the best single question in 161 of 161 worlds; "ask it, then stop" earned 78% of the optimum.
- 37 of 46 span failures came from the code's own target draw; 9 came from exact zeros rounding to −1e-16 (fixed).
- Method A's sampled target named the wrong best question in 72% of draws (continuation sd 0.186 bits; best-vs-second gap 0.083).
- The policy was a frozen base score plus a linear head, so the model's own text never changed.
- The v7.0 authoring run stopped at a session limit with 607 of 1,608 worlds valid. It is kept in `private/v7/full` and not used.

**Worlds** (`belief_world7.py`, `belief7_prompt.txt`; Sonnet writes everything about a world):
- Code fixes the 20 question types and a tier quota: decisive 0 or 1 (probability 1/2 each), branch 6, moderate 5 or 6, weak 5, irrelevant 3.
- **The writer assigns the tiers,** from what each question's answers would reveal. Feelings and open questions are never decisive or branch; "unrelated" is irrelevant.
- Answers are things a person could say, never a statement of the hidden explanation.
- **One exponent per world** (`calibrate`): every ordinary question's rows are raised to the same exponent b in [1, 4], chosen so the best non-decisive question carries a share of the starting uncertainty drawn from [0.30, 0.45], or the closest reachable value. A decisive question is capped at 0.80. The writer's ordering of questions is kept.
- **Gates:** prior max ≤ 0.6 and H0 ≥ 1.5; a question below 0.02; a question at or above 0.30; at least two in between; a question at or above 0.5 when the world has a decisive one; no two hypotheses that answer everything alike.
- **Held-out set:** subreddits healthanxiety and schizophrenia (`default_rng(7)` over the 12 sorted names; fixed before any v7.1 world). They are left out of training and of checkpoint choice.
- **Tier-blind check** (`belief7_blind.py`): a second Sonnet pass sees the hypotheses, questions and answers with no tiers and writes its own likelihoods. Reported: the rank agreement of question values with the first pass.
- The author script never stores a limit reply and resumes with the same command.

**Pilot rule, fixed before the pilot,** and results:

| Rule | Pilot 1 (per-question bands) | Pilot 2 (one exponent; 12 fresh sentences) |
|---|---|---|
| ≥ 60% of usable worlds pass the gates | 2 of 10: fail | 10 of 11: pass |
| ≤ 25% at an exponent bound | 63-98% of questions: fail | 4 of 11 worlds at b = 4: **fail** |
| Tier-blind median rank agreement ≥ 0.5 | — | 0.79 (IQR 0.74-0.83); same top question 75%: pass |

- Pilot 1 showed the writer's honest values are far below the old bands (best ordinary question 0.11-0.17 of H0). The one allowed revision replaced per-question bands by the single exponent and restated the span gate.
- Pilot 2 failed the bound rule by its letter. Authoring went ahead, because the exponent is applied at build time and those worlds still pass the gates; the limit stays the author's call.
- Pilot 2 build: written-vs-calibrated rank agreement 0.86; best first question by tier: decisive 6, moderate 3, branch 1; optimal 2.08 questions; best fixed set 83% of optimal; greedy 99.5%.

**Training** (`belief_rl.py`, `belief_rl7.py`, `belief_rl_train.py --env v7`):
- **Policy (`--policy lm`):** a question's score is the LoRA model's own mean token log-probability of its wording, divided by τ_ref. There is no head and no frozen-base term; training starts exactly at π_ref because LoRA starts at zero.
- **Generation term:** each state adds the ordinary language-model loss on the menu questions and the stop sentence, weighted by the training target, so free generation moves toward good questions.
- **Method A:** Q̂(h, q) = Q*(h, q) + V_π(h′) − V*(h′) at one sampled answer. It is unbiased for the same Q^π, with 9 to 1,000 times less variance in tests. A and B both use exact planner values; A is regularised policy iteration with the model's own next choice, not sampled-return RL.
- **Fixes:** τ_ref now includes the stop option; evaluation no longer builds gradient graphs; caches keep their records alive.

**Evaluation** (exact over every answer path; intervals by cluster bootstrap):
- **(a) learned:** J(model) − J(π_ref) > 0.
- **(a2) uses the belief:** J(model) − J(model with the opening hidden) > 0.
- **(c) adapts to answers:** J(model) − J(model whose follow-up cannot see the last answer) > 0.
- **(d):** (a) and (c) on the held-out subreddits.
- **Descriptive:** the fixed rules, the best fixed set, root top-1 and regret, the value after the planner's first question.
- **Free generation:** greedy outputs of the base and trained model are saved; the share with a question mark, mean length and exact matches to the menu are reported. No parser or judge maps free text to a value.
- **Zero-shot:** the same checkpoint is scored on the v5.1 test file (two questions, no stop).
- **H1 and H3 in v7.1:** the contrasts are reported; values now follow the writer's content, so they are descriptive, and the normative claims stay on v5.1.

## 21. The model's own world model (2026-11-12): design and trial rules, fixed before any read-out of project worlds

**Author's idea (2026-11-12):** a model asks informative questions only if it has both a good world model and a good question policy. Train the policy alone, subject to the world model the model already has. **Status:** offline code and tests exist (`src/pals/belief_readout.py`, `tests/test_belief_readout.py`, 11 pass). Two small local models have been read out on training worlds (section 22.1: both read-outs are empty); the 7B model has not, and no training uses this. Training on these values needs the author's approval (it is a reward whose numbers come from the frozen model being trained).

**Read-out (offline, frozen base model, before training):**
- For each written world the model sees only text: the sentence, the hypotheses, the questions and their answers. It never sees the writer's numbers, a tier, a value or a reward.
- **Prior:** "which of these is really going on?" → probabilities over lettered hypotheses.
- **Likelihoods:** for each hypothesis and question, "if this is going on, which answer would they give?" → probabilities over lettered answers.
- Code builds the world model M from these and computes every value exactly on M with the same planner.

**Three parts, measured apart** (`belief_readout.gaps`, `update_gap`; W is the writer's model):

| Part | Measure |
|---|---|
| World model | J_W(best plan for W) − J_W(best plan for M) |
| Updating | KL from the model's directly stated posterior after an answer to exact Bayes on M, against its KL to the prior |
| Policy | J_M(best plan for M) − J_M(model's choices) |

**How each caveat is handled:**
1. **The read-out may not be what the policy uses.**
   - Stability: every read-out is repeated over 2 wordings × cyclic shifts of the option order; the split-half reliability of question values is reported and gated.
   - Coherence: the stated posterior must agree with Bayes on M better than with the prior.
   - Control: the "unrelated" question must carry about 0 bits under M.
   - In a later training trial: a control arm trained on another world's table (same numbers, wrong world). If M is knowledge the model has, values from M are learned and transfer to unseen worlds better than the mismatched ones.
   - Drift: M is read again from the trained model; a change means the world model moved too.
2. **A small model's table is noisy, and noise between rows looks like information.**
   - Replicates are averaged as log-probabilities; rows are pulled toward their mean row by sqrt(reliability) (`shrink`).
   - Simulation on 60 train/validation worlds with the writer's tables as truth and logit noise of sd 0.3-1.0, 2-8 replicates: information on truly irrelevant questions falls 7-10 times (sd 0.6, 8 replicates: 0.019 → 0.002 bits); total information is 95-96% of truth at every noise level (the plain average ranges from 89% to 118%); the ranking of questions is unchanged (rank agreement 0.95-0.99).
   - Fallback if stability fails: train on the writer's values only at questions where M's ranking agrees.
3. **Updating is a third part.** It is measured on its own (table above). Planned evaluation conditions, by code only: the hypotheses shown, and the hypotheses with the exact posterior on M shown; the gain from each isolates hypothesis knowledge and updating from selection.
4. **Rule.** Everything is computed once, offline, from frozen weights and stored with a hash; training reads a table. The read-out is forced-choice letter log-probabilities, the form the LLM rules already allow for read-outs. The model is never asked how informative a question is.

**Trial rules, fixed now.** 12 train worlds outside the held-out subreddits (`random.Random(21)` over usable train rows sorted by id); `allenai/Olmo-3-7B-Instruct`, frozen; 8 replicates. Go ahead to a training arm on M only if all hold:
- (i) stability: median split-half reliability of question values ≥ 0.7;
- (ii) control: the "unrelated" question carries ≤ 0.02 of H0 under M in ≥ 9 of 12 worlds;
- (iii) not empty: H0 under M ≥ 1.0 bit and the best question ≥ 0.10 of it in ≥ 8 of 12 worlds;
- (iv) updating: over the 3 best questions under M and their answers, the probability-weighted KL to Bayes is below the KL to the prior in ≥ 8 of 12 worlds.

Agreement with the writer is reported and is not a rule: disagreement is the world-model gap, the thing being measured. One revision of wording or replicate count is allowed on a fresh 12; otherwise the failure is reported.

**Additions, 2026-11-12 (made on small models, before any 7B read-out):**
- **Second read-out, "text":** the log-probability of each written answer as the model's own reply (4 wordings), with no letters. `read_world_text`; the prior stays on letters.
- **Noise estimate:** each replicate's rows are compared with that replicate's own mean row, so a wording that moves every row alike is not counted as noise (test added).
- **Repeatable is not the same as right.** On Qwen2.5-0.5B the text read-out is repeatable (split-half 0.76) and still carries almost no facts (section 22.1). Rule (i) is therefore necessary and not enough; the fact check in section 22.2 is added as a rule.

## 22. Which training method improves the policy and leaves the world model alone (2026-11-12; small-model experiments on the laptop, not the GPU experiment)

**Author's request (2026-11-12):** find "the most promising method of targeting an improved questioning policy without affecting the world model, definitely not a method that affects the world model negatively".

**Fixed before any result** (script `scripts/prelim/policy_wm_exp.py`; output `private/v71/exp_policy_wm`):
- **Data:** the 134 kept v7.1 train/validation worlds outside the held-out subreddits (`private/v71/exp_build`). Development set: the 11 validation worlds plus 34 train worlds drawn by `random.Random(22)`; the other 89 are trained on. No test row and no held-out-subreddit row is read.
- **Model:** the small local model (SmolLM2-135M or Qwen2.5-0.5B) with the higher median split-half reliability of its read-out on 12 training worlds (`random.Random(21)`). This is a testbed; nothing here is a claim about the 7B model.
- **World model:** read out as in section 21 (8 replicates) from the base model, and again from each trained model with its adapter on, on the development worlds.
- **Arms** (LoRA r 16 unless said; 3 passes over the 89 worlds; one seed; final weights, no checkpoint choice):
  1. `distill_W`: the current Method B (values from the writer's tables).
  2. `dpo_W`: pairwise preference loss on full log-probabilities (β 0.1), pairs at each visited state whose values differ by ≥ 0.05 bits.
  3. `distill_M`, 4. `dpo_M`: the same two with values from the model's own table M.
  5. `distill_W_anchor`, 6. `dpo_W_anchor`: plus a penalty, weight 1, on the KL from the base model's read-out answers to the trained model's, on 8 read-out prompts per episode from the training world (first wording only; the second wording is kept for measurement).
  7. `head_frozen`: no adapter; a linear head on the frozen model's hidden states chooses the question. The weights that hold the world model cannot change.
- **Policy measures (development worlds, exact):** J under the writer's tables for the trained model and the starting policy, as shares of the optimum; the policy gap under the base M.
- **World-model measures (trained minus base):**
  - drift: mean Jensen-Shannon distance (bits) between read-out rows before and after, next to the noise floor (two halves of the base replicates), for the anchored wording and the unanchored wording separately;
  - quality: the world-model gap J_W(best plan for W) − J_W(best plan for M), and the rank agreement of question values with the writer;
  - ordinary language: mean token loss on the development worlds' opening sentences and answer texts.
- **Decision rule.** An arm is **safe** if the 95% interval (bootstrap over worlds) of its change in world-model gap does not lie wholly above 0, its rank agreement with the writer falls by at most 0.05, and its ordinary-language loss rises by at most 5%. The most promising method is the safe arm with the largest J(model) − J(starting policy) under the writer's tables; arms whose intervals overlap are ordered by smaller drift on the unanchored wording.

### 22.1 Small-model results (2026-11-12): the laptop testbed is dropped

**Why simple worlds were added (author, 2026-11-12):** "smol LM might have a world model problem, can you test it on very simple worlds it would have a model of, or tell me you need gpus".

**Simple worlds** (`scripts/prelim/simple_worlds.py`; `private/v71/simple_build`): twenty questions. 4 domains (animals, foods, vehicles, jobs), 14 things each, 8 yes/no property questions and 5 small-talk questions per domain. The fact table is written by hand in the script; no model is called. A world is a subset of the things; values are exact from the fact table. 180 training worlds, 60 development worlds, 30 development worlds in a domain not trained on (jobs).

**Fact check** (`policy_wm_exp.py facts`): all 14 things of a domain in one world, three read-outs, each against the fact table.
- *letters:* "if they are thinking of the X, which answer would they give?" → letter probabilities (section 21).
- *text:* the same, read as the probability of the reply text.
- *direct:* "Think of the X. <question> Answer Yes or No." No person in between. Usable only on these worlds.

| Qwen2.5-0.5B | Within-question AUC | Bits per fact question | Bits per small-talk question | Reliability |
|---|---|---|---|---|
| Fact table (truth) | 1 | 0.453 | 0 | |
| direct | 0.877 | 0.128 | 0.016 | |
| text | 0.711 | 0.0040 | 0.0019 | 0.73 |
| letters | 0.601 | 0.0007 | 0.0000 | 0.06 |

**Readings:**
- **SmolLM2-135M** answers plain facts at chance (AUC 0.546). It has no world model to protect. Dropped.
- **Qwen2.5-0.5B knows the facts when asked directly and does not show them through the hypothetical person.** The person-framed read-outs carry 0.2-0.9% of the information in the fact table.
- **Repeatable is not right.** The text read-out is repeatable (split-half 0.76 on 12 simple worlds; reliability 0.73), and small-talk questions are as repeatable (0.75-0.80) as fact questions (0.71-0.90). What repeats is a constant pull toward "Yes" (mean log-odds +1.7 to +5.6 by wording), not facts.
- **On v7.1 worlds** (3 training worlds, letters): split-half 0.91, best question 7% of the prior entropy, J_M* = 0 (under M no question is worth its 0.3 bits), stated posteriors further from Bayes on M (0.13 bits) than from the prior (0.06). Rules (iii) and (iv) of section 21 hold in 0 of the 3.
- **On simple worlds with the direct read-out** (12 training worlds): split-half 0.85 (rule (i) holds), small talk within 0.02 of the prior entropy in 12 of 12 (rule (ii) holds), 74% of cells on the fact table's side, rank agreement with the fact table 0.65. The table is flat: the best question is worth 5% of the prior entropy, so J_M* = 0 and rule (iii) holds in 0 of 12. The fitted γ (section 22.2) lands on its bound of 4.0 (6 worlds). The read-out is right about the facts and too weak to plan on.
- **Consequence:** no small model on the laptop has a world model that the section-21 read-out can see. The method comparison moves to the 7B model on a GPU (section 22.2). The simple worlds stay as the check of the read-out instrument.

**Expectation-maximisation (author's question, 2026-11-12):**
- **Method B is already one EM step.** E-step: the improved policy π_ref · exp(Q*/τ). M-step: fit the model to it. This is the MPO / reward-weighted-regression family. With exact Q* the target is the fixed point, so more E-steps add nothing.
- **EM over wordings** (each wording a noisy annotator of one hidden table; one-factor model, gains and noise per wording, signal size per question; scratch `em_readout.py`, not in the repository):
  - Simulation with one sharp, two weaker and one junk wording: false information on small talk 0.0048 bits (EM), 0.0224 (`shrink`), 0.0987 (plain mean). EM recovers the gains.
  - Qwen's real read-out (4 domains, 448 fact cells): AUC 0.721 (EM) against 0.718 (plain mean). A latent-class (Dawid-Skene) fit is worse than a majority vote (0.549 against 0.73).
  - Reason: the wordings share the same error (the pull toward "Yes"). EM finds what the wordings agree on, and they agree on the error.
  - Not adopted. Unsupervised agreement cannot replace the check against a fact table.
- **Training on M** (`distill_M`, `dpo_M`) is the self-play form: the model's own table is the latent structure, and the policy is fitted to plans on it.
- **Not tried:** a read-out from hidden states trained for consistency (CCS-style), and inverse planning (inferring M from the model's question choices).

### 22.2 The GPU run (2026-11-12): rules fixed before any 7B result

**Model:** `allenai/Olmo-3-7B-Instruct`, bfloat16, LoRA r 16. **Script:** `scripts/prelim/policy_wm_gpu.sh` (restartable; finished steps are skipped). **Bundle:** `scripts/prelim/policy_wm_bundle.py` (code and the train and validation worlds with a hash of every file; no test file).

**Step 0. Is the read-out a valid instrument?** (`facts`) The fact check of section 22.1 on the frozen 7B model.
- A read-out is **valid** if its within-question AUC is ≥ 0.85 and fact questions carry ≥ 5 times the information of small-talk questions.
- These two thresholds were set after Qwen's numbers were seen (its direct read-out passes at 0.877 and 7.9 times; text and letters fail) and before any 7B number.
- The v7.1 worlds use whichever of letters and text has the higher AUC.

**Step 1. Section-21 rules (i)-(iv)** on the 12 training worlds (`preview`), with the chosen read-out.

**Step 2. Base read-out** (`base`) of the 134 worlds, 8 replicates, stored with the run. τ_ref as in the main runs.
- **Sharpness exponent γ (new).** Every likelihood row of M is raised to γ and renormalised. One γ in [0.25, 4] for the whole model, chosen on the 89 training worlds so that the best first question is worth as much on average under M as under the writer's tables.
- Why: how sharp a forced-choice read-out is depends on the prompt format. A flat table makes "ask nothing" optimal under M (0.3 bits per question), and then the policy gap under M measures nothing.
- This uses the writer's tables for one number per model. Which question M ranks first, and which hypotheses M confuses, still come from the model alone. Every measure is reported at γ = 1 as well.
- If γ lands on a bound (Qwen2.5-0.5B on 3 worlds: 4.0), the table is too flat or too sharp to be matched; this is reported, and the policy gap under M and the `_M` arms are then read as weak evidence.

**Step 3. The seven arms of section 22**, one seed, final weights.
- **Change:** 6 passes over the 89 training worlds (534 episodes, 133 updates) instead of 3. Reason: 3 passes are 67 updates; the 7B rehearsals of section 17 used 375 (1,500 episodes).
- **`distill_M` and `dpo_M` run only if** the chosen read-out is valid (step 0) and passes rules (i)-(iv) (step 1). Otherwise they are recorded as not run. Training on M is still an author decision for the main experiment; here it is one arm of a comparison.
- After each arm: the policy and world-model measures of section 22 on the 45 development worlds, and the fact check again on the trained model (AUC of the three read-outs before and after).

**Memory and the fallback, as run:**
- Candidates are scored 8 at a time (`--cand-chunk 8`), as in the section-17 runs.
- The anchor is back-propagated one read-out prompt (letters) or one answer sequence (text, direct) at a time. Its gradient equals plain autograd of the same KL (cosine 1.0000 on four read-out paths, Qwen2.5-0.5B with the adapter moved off zero).
- Checked on the laptop: every step and arm end to end on Qwen2.5-0.5B (3 v7.1 worlds for letters and text; 6 simple worlds for direct), and the read-outs, both anchors, both losses and the ordinary-language loss on a bfloat16 copy of the model. Not checked: the CUDA path itself and the 7B model's memory use.
- The script applies the fallback below by itself: if letters and text both fail step 0, it repeats steps 1-3 on the simple worlds with the direct read-out (3 passes over 180 training worlds, 540 episodes; 90 development worlds).

**Decision rule:** as in section 22, unchanged. The change in fact-check AUC is reported next to it and is not part of the rule.

**Limits, stated now:**
- one seed and 45 development worlds: intervals will be wide;
- the test split and the held-out subreddits are not read, so nothing here is a result for H1-H3 or criterion (d);
- if step 0 fails for letters and text on the 7B model, the world-model measures on v7.1 worlds are not trusted, and the comparison is repeated on the simple worlds with the direct read-out (`--world-set simple --readout direct`).

### 22.3 More worlds, a pinned development set and the Colab hand-off (2026-11-12; before any 7B result)

**More worlds through Sonnet subagents (author: "can you try to develop more. use sonnet subagnets to make them.").**
- **Channel:** `belief7_author.py --write-jobs` writes the exact prompt of every pending batch to a file. A Sonnet subagent reads 4 such files and writes 4 reply files. `--import-dir ... --offline` checks each reply with the same code as before and adds it. Prompt, blueprint, gates and exact values are unchanged; only the way the request reaches Sonnet differs.
- **Rule, fixed before any subagent reply was read:** go on if at most 15% of asked sentences fail (schema, gate or missing; "not usable" is not a failure) and at most 25% of train and validation worlds have the world exponent at a bound.
- Subagents report file names only. Test worlds are written and built; their content is not read.

| | asked | kept | not usable | failed | exponent at 4.0 (train, val) |
|---|---|---|---|---|---|
| CLI (section 20) | 216 | 190 | 26 | 0 | 32 of 158 (20.3%) |
| Subagents, wave 1 | 64 | 50 | 14 | 0 | 5 of 37 (13.5%) |
| Subagents, wave 2 | 128 | 111 | 15 | 2 (1 schema, 1 span gate) | 10 of 85 (11.8%) |

- The rule passes in both waves. Wave 1 also matched the CLI worlds on r1 / H0 by tier as written (decisive 0.488 vs 0.526, branch 0.068 vs 0.083, moderate 0.050 vs 0.049).
- **Totals now:** 351 worlds = 255 train, 25 validation, 71 test; 1,200 of the 1,608 sentences are not asked. The 190 earlier rows are byte-identical in the new files (`private/v71/exp_build`; the old build is `exp_build_190`).
- Dataset checks on train and validation barely move: optimal play asks 2.14 questions (2.09 before), a fixed set gets 83.6% of optimal (84.1%), the rule 43.2% (44.0%).
- Cost: about 2.7M Sonnet tokens for 192 sentences (about 17k per kept world).
- Several writers read the instruction header of only their first task file. The header is identical in all task files.

**The development set is pinned.** The 34 training worlds drawn into development by `random.Random(22)` on 2026-11-11 are now listed by sentence id in `data/belief/v71_dev_posts.json`, so worlds written later only add to training. Split with the new worlds, outside the held-out subreddits:
- **182 training worlds** (89 before), 15 to 23 per subreddit over 10 subreddits;
- **53 development worlds** (45 before): the same 45 plus 8 new validation worlds.

**Changes to section 22.2 that follow, all before any 7B result:** step 2 reads 235 worlds; step 3 is 6 passes over 182 training worlds (1,092 episodes, 273 updates per arm); measures are on 53 development worlds. Rules, thresholds, arms and passes are unchanged.

**The base read-out can continue.** `base` saves the worlds already read every 10 worlds (`readout_base.part.json`) and continues from that file; the arms load the stored file as before.

**Colab hand-off (author: "prepare the repo to hand off for an agent to run on collab through comptuer use. make sure they download everything on computer and dont use the drive").**
- Instructions for the agent: `docs/COLAB_HANDOFF.md`. Driver: `scripts/colab_belief/policy_wm_colab.py` (`setup`, `start`, `watch`, `snapshot` on Colab; `unpack` on the laptop). Tests: `tests/test_policy_wm_colab.py`.
- No Drive: one bundle is uploaded through the browser; every finished step triggers a browser download of a snapshot (all outputs so far, the log, hashes); a new session continues from an uploaded snapshot of the same bundle. Results are unpacked and hash-checked under `private/v71/gpu_results/`.
- The bundle now also names the model revision (`6e5971d9`, as in section 17) and the passes, and carries the driver, its tests and the pinned list. No test file and no held-out subreddit, as before.
- Checked on the laptop: the bundle from a clean extract (hashes, 17 tests, split 182 / 53, only bundled modules imported); snapshot, restore and unpack; start and watch against a stand-in run script (success, failure, second start refused); the two trial commands of `setup` on Qwen2.5-0.5B.
- **Not checked:** anything on Colab itself (the scratch notebook staying off Drive, the package install, the CUDA path, 7B memory, run time). An arm that is running when a session dies is run again from its start.

### 22.4 The 7B run on Colab (2026-11-13 to 2026-11-14): results

Model `allenai/Olmo-3-7B-Instruct` (revision `6e5971d9...`), A100, bundle `8ed0c8f64ba3`, 182 training and 53 development
worlds, 6 passes (1,092 conversations per arm). No test world and no world of the two held-out subreddits was used.

**Deviation from the rule fixed in 22.2.** The rule picks the read-out with the higher fact-check AUC, which was text
(0.972 against 0.966 for letters). On the 12 preview worlds the text read-out was dominated by answer wording: split-half
0.70, agreement with the writer's tables 0.24 (chance about 0.26), no world in which the read-out updates. Letters gave
split-half 0.85 and agreement 0.38. The run was switched to letters (`READOUT` in `policy_wm_gpu.sh`). This was decided
on training worlds only and before any arm had a result, but it is a change made after seeing data and is reported as one.

**Steps 0 to 2.** Fact check valid for all three read-outs (letters: AUC 0.966, fact questions 0.559 bits, small talk
0.028). Both read-outs fail the section-21 rules at the preview (letters: 6 of 12 worlds with an unrelated question at or
below 0.02 where 9 are needed, 5 updating where 8 are needed), so `distill_M` and `dpo_M` were not run, as the plan
states. Base read-out on the development worlds: agreement 0.448, rank agreement of question values 0.345, sharpness
exponent 4.0 (the upper bound), so the policy gap under the model's own tables is weak evidence.

**Arms** (53 development worlds; optimal play 1.645 bits, fixed rule 0.677 bits = 0.411 of optimal, untrained model −0.030):

| Arm | Share of optimal | J − J_ref (bits, 95% interval) | Questions | Change in world gap | Drift (floor 0.092) | Safe |
|---|---|---|---|---|---|---|
| head_frozen | 0.378 | +0.408 [0.313, 0.502] | 3.29 | 0 | 0 | yes |
| distill_W | 0.263 | +0.293 [0.201, 0.384] | 1.54 | −0.162 [−0.285, −0.045] | 0.062 | yes |
| dpo_W | 0.391 | +0.421 [0.340, 0.505] | 3.01 | −0.018 [−0.097, +0.074] | 0.021 | yes |
| distill_W_anchor | 0.381 | +0.411 [0.311, 0.506] | 2.27 | −0.025 [−0.089, +0.035] | 0.008 | yes |
| dpo_W_anchor | 0.412 | +0.442 [0.355, 0.531] | 2.90 | −0.144 [−0.249, −0.052] | 0.021 | yes |

**Reading.**
- Every arm improves on the untrained model with an interval clear of zero, and every arm passes the safety rule.
- No adapter arm beats the frozen-head control: `dpo_W_anchor` minus `head_frozen` is +0.056 bits [−0.06, +0.18]
  (paired bootstrap over worlds), and minus the fixed rule +0.001 [−0.12, +0.11].
- Plain distillation stops too early (1.54 questions; optimal play about 2.1); the anchor removes this.
- Information the letters read-out assigns to fact questions fell under `distill_W` (0.559 to 0.415) and under
  `dpo_W_anchor` (to 0.478) with AUC unchanged. It is not part of the decision rule.
- By the rule of 22.2 the choice among safe arms is the largest policy gain, `dpo_W_anchor`; its lead over the others is
  inside the noise. All trained arms sit near 0.63 to 0.68 bits where optimal play reaches 1.65.

**Operations.** peft refused the Colab image's torchao 0.10.0; setup now removes it. The built-in browser can neither
upload nor download files, so files moved through release assets of a private GitHub repository (signed links with a
sha256 check into Colab; an uploader with a Colab secret out of it). No Drive was used; `docs/COLAB_HANDOFF.md` describes
the browser-download route and was not the route used. A text-read-out base step survived the switch to letters and ran
beside it for about 80 minutes; it wrote only `v71_text/base.json`. The last arm was lost twice (a runtime reset of
unknown cause at step end; an idle timeout after the notebook page was reloaded and no cell was executing) and was rerun
from the 9-step snapshot each time; the reported result is the third run.

### 22.5 Why every arm stops near 0.65 bits (2026-11-14; laptop analysis of the saved results, no GPU)

Scripts: `scripts/prelim/policy_wm_diag_refs.py`, `policy_wm_diag_predict.py`, `policy_wm_diag_lmfeats.py`. Training and
development worlds only. All values are exact, in bits net of 0.3 per question, on the 53 development worlds.

| Policy | Value | Share of optimal |
|---|---|---|
| Optimal play | 1.645 | 1.00 |
| Greedy on the writer's tables, stop when the best gain is below the cost | 1.635 | 0.99 |
| The single best first question, then stop | 1.179 | 0.72 |
| Ridge regression on frozen Qwen2.5-0.5B features of (opening, question), 2 questions | 0.788 | 0.48 |
| Ridge regression on the question's words and type, 2 questions | 0.734 | 0.45 |
| Plan on the 7B's own tables (gamma 1), score on the writer's | 0.749 | 0.46 |
| Trained arms (five) | 0.43 to 0.68 | 0.26 to 0.41 |
| Mean value of the question's type on training worlds, 2 or 3 questions | 0.64 to 0.66 | 0.39 to 0.40 |
| Plan on the 7B's own tables (gamma 4, as used in the run) | 0.553 | 0.34 |
| Fixed rule: record, then third party | 0.507 | 0.31 |
| Fixed rules: open then cause; count then counterexample | 0.144; 0.139 | 0.09; 0.08 |
| Untrained model | −0.049 | −0.03 |

**Findings.**
1. **The "rule" in 22.4 was not a rule.** `J_rule` is the best of three rules chosen per world after the fact (0.677).
   The best single rule earns 0.507. `dpo_W_anchor` is above it by +0.171 [+0.043, +0.306], `dpo_W` by +0.137
   [+0.007, +0.253]; the other arms' intervals include zero.
2. **The trained arms do not beat what trivial models learn from the same 182 worlds.** They are level with the mean
   value of each question type (`dpo_W_anchor` minus type prior +0.036 [−0.07, +0.15]) and below, in point estimate, a
   ridge regression on a 0.5B model's frozen features that asks two fixed questions and never adapts or decides when to
   stop. Each arm had 273 optimiser steps and no check on training worlds, so the arms are under-trained, not at a ceiling.
3. **More worlds help.** The same regressions rise with the number of training worlds (frozen features: 0.68, 0.74,
   0.76, 0.79 bits at 23, 45, 91, 182 worlds; words and type: 0.60, 0.67, 0.69, 0.73) and fit training worlds far better
   (1.02 to 1.11) than development worlds. The type prior is flat from 23 worlds on.
4. **Almost all the value is in the first question.** Naming the best first question and stopping earns 72% of optimal;
   greedy play earns 99%. Planning ahead and the stopping decision are minor. The trained arms earn 0.49 to 0.58 bits
   per question where optimal play earns 1.06.
5. **The 7B's own beliefs do not find that question.** Its best question is the writer's best in 23 to 28% of worlds
   (the second Sonnet pass of section 19: 75%). Planning perfectly on its tables earns 0.55 to 0.75 bits.
6. **A give-away in the worlds, not seen by the policy.** Decisive questions have five answer options in 88 of 89
   training cases; the question with the most options is the best one in 87% of worlds. A model of option count and
   type earns 1.03 bits. The policy is shown question texts only, so no result here uses it; the read-out prompt and any
   future design that shows options would.
7. **The development set cannot rank arms.** The paired difference between two arms has a standard deviation of 0.46
   bits per world: detecting 0.06 bits needs about 450 worlds. 53 worlds are enough only for comparisons against the
   untrained model.
8. **Not measured in this run:** values on training worlds, whether the policy uses the opening or the answers
   (criteria a2 and c of section 19), more than one seed. Adapters were not saved.

### 22.6 Fixes, worlds with 30 questions, and the second run (2026-11-14; fixed before the second run starts)

**Author, 2026-11-14:** "fix all bugs"; "make 200 additional worlds"; "make sure the worlds all have a MINIMUM of 30
questions and make sure they will properly train the model. spot check sonnets outputs"; about 11 GPU hours are left.

**Worlds (v7.2).**
- 256 more sentences were written by Sonnet subagents with the unchanged v7.1 prompt (groups 12 to 27): 572 worlds
  pass the gates (351 before).
- Every one of the 572 was extended from 20 to 30 questions by the same writer (`scripts/prelim/belief7_extend.py`,
  `belief7_extend_prompt.txt`): the writer sees the sentence, the hypotheses with priors and the 20 existing questions,
  and writes 10 more for types drawn by code (10 of the 16 types that are not controls, `default_rng(id + 7)`), with
  tiers to assign branch 3, moderate 3, weak 2, irrelevant 2 and no decisive one. Replies are checked by code (slots,
  types, tier counts, rows, no repeated question); 572 of 572 are valid after a second request for 13.
- The first 20 questions are unchanged: `belief_world7.calibrate(n_base=20)` sets the world's exponent from them alone,
  and a new question's exponent is capped so that it carries no more than the best of the first 20 that is neither
  decisive nor irrelevant. The menu order of a record is drawn again (30 entries), so records are not byte-identical.
- Build (`private/v71/exp_build`; the 351-world, 20-question build is kept as `exp_build_351_q20`): 413 train, 39
  validation, 120 test; exponent at the 4.0 bound in 18.4% of train and validation worlds (rule: at most 25%).
- The give-away of 22.5 (finding 6) is removed by the new questions: the prompt asks for 5 answer options on at least
  four of the ten whatever their tier. A world where one question alone has the most options: 8% (45% before); asking
  a most-options question and stopping earns 0.22 bits on the development worlds.
- Spot check by reading (training split only): four worlds in full or in their new questions. Hypotheses are distinct
  and cover true, partly and false; tiers match the rows (branch rows identical outside their targets, weak rows
  within about 10 points, irrelevant rows identical); new questions do not repeat the first 20.
- Development set: validation worlds, the 34 pins of 22.3, and 30 more pins (`data/belief/v71_dev_posts2.json`:
  `random.Random(25)` from the 141 training worlds written after the first run, so no world the first run trained on
  moves). Outside the held-out subreddits: **293 training, 95 development worlds**.
- Can these worlds train a questioner (`scripts/prelim/policy_wm_prepare30.py`, development worlds): optimal play 1.735
  bits with 2.14 questions; best first question then stop 1.218; type prior 0.640; best single rule 0.422. A ridge
  regression from a question's words and type to its value, asking two fixed questions, earns 0.651, 0.683, 0.736, 0.797,
  0.835 bits with 25, 50, 100, 200, 293 training worlds: the value is learnable from text and still rising with data.

**Runner and report (`scripts/prelim/policy_wm_exp.py`).** Each item answers a finding of 22.5 or a fault of 22.4.
- Baselines that are policies: the best single rule and the question-type prior, both fixed on training worlds. The
  per-world best of three rules stays in the report, named as hindsight.
- Under-training: 30 training worlds are held out of training (`--select`), the value of asking the model's first question and stopping (r1 minus the cost; with
  optimal play afterwards a poor first question is repaired, so that value barely tells policies apart) is
  logged after every pass on them, on 12 training worlds and on the development worlds, the weights of the best pass on
  the select worlds are kept, and training ends when two passes bring no improvement (`--patience 2`) or when a file
  `STOP_<arm>` is put in the output folder. The development worlds take no part in the choice. The optimiser steps
  every 2 episodes (`--accum 2`; 22.2: every 4).
- Values on 12 training worlds; the policy with the opening hidden and blind to the last answer on 12 development
  worlds (criteria a2 and c of section 19); greedy free generations of the base and the trained model on 12 worlds,
  saved as text with the share that equals a menu question (exact match only: no parser, no judge).
- A checkpoint after every pass; a lost session continues after the last finished pass (the optimiser's moments start
  again). The trained weights of every arm are saved. The uploader is in the repository and the bundle.
- Cost: the untrained policy's values and the base world-model measures are computed once and shared by the arms;
  root values are computed on the laptop and shipped; scoring without gradients uses 32 candidates per chunk; the
  world model is read on 40 development worlds (`random.Random(24)`), before training and after each adapter arm.

**The second run, sized for about 9 of the 11 GPU hours** (estimates scaled from 22.4, not measured):

| Step | What | Estimate |
|---|---|---|
| Setup, fact check, base | read-out of 40 development worlds, tau_ref on the training roots | 0.7 h |
| `dpo_W_anchor` | at most 6 passes of 263 worlds (about 4.6 h), then scoring, read-out, fact check, generations | at most 6.0 h |
| `head_frozen` | at most 4 passes, then scoring | at most 1.8 h |

- The sharpness exponent is 4.0, carried from 22.4 (same model, same read-out); the model's tables are not read for
  training worlds, so there is no preview and the two `_M` arms are not run. The fallback of 22.2 stays.
- Decision rule as in 22.2, with two additions fixed here: an arm counts as better than doing nothing clever only if
  its interval for J minus the type prior and for J minus the best single rule both exclude zero; and the report states
  the training-world value and the curve, so that a null result names its cause (too few passes, or too little data).
- Not in this run: `distill_W`, `dpo_W`, `distill_W_anchor` (22.4 found them level with or below `dpo_W_anchor`; there
  is no GPU time for them), a second seed, the held-out subreddits and the test split.
- Free generation: every score in sections 22.4 and 22.6 ranks a fixed menu. A freely written question that is not on
  the menu has no row in the world's tables and cannot be scored exactly; the saved generations are for reading.

### 22.7 The second run (2026-11-15): training finished, final scoring not obtained

Bundle `0cf4e8d94a4b`, release `run-0cf4e8d94a4b` of the transfer repository, A100, started 02:50 UTC. The runtime was
cut off at about 10:36 UTC, after 7.8 GPU hours, when the Colab account reached zero compute units (the author had
expected about 11 hours). The main arm had finished training and was in the last stage of scoring; no `result.json`
was written. What exists is exact and is listed here; what is missing is listed too.

**Obtained.**
- Step 0 and base (40 development worlds): fact check as in 22.4; agreement of the model's tables with the writer's
  0.432 (cells), rank agreement of question values 0.211 (gamma 4) and 0.318 (gamma 1), world gap 1.132 and 0.956 bits.
- `dpo_W_anchor`, six passes of 263 training worlds (1,578 episodes, 10.5 s per episode), optimiser step every 2
  episodes. Value of asking the model's first question and stopping (bits, net of cost), and how often its first move
  is the planner's best, after each pass:

| Pass | 30 select worlds (held out of training) | 12 training worlds | 95 development worlds |
|---|---|---|---|
| 1 | 0.533 (23%) | 0.549 (42%) | 0.395 (15%) |
| 2 | 0.557 (23%) | 0.898 (58%) | 0.470 (20%) |
| 3 | 0.565 (23%) | 0.981 (67%) | 0.509 (19%) |
| 4 (kept) | 0.590 (23%) | 0.997 (67%) | 0.495 (20%) |
| 5 | 0.561 (23%) | 0.908 (67%) | 0.502 (18%) |
| 6 | 0.502 (23%) | 1.122 (75%) | 0.509 (20%) |

  On the same development worlds: a random question 0.067, the question-type prior 0.465 (best move 23%), the best
  first question 1.218. The pass was chosen on the select worlds (pass 4); training ended by the patience rule.
- The weights of pass 4 and pass 6 are in the snapshot `policy_wm_snapshot_0cf4e8d94a4b_02steps_20261115T082740Z.tar.gz`
  (on the laptop under `private/v71/gpu_results/incoming/` and in the release).

**Reading, limited to what the curve can show.**
- The under-training of 22.4 is gone: on the worlds it trains on, the model's first question reaches 1.0 to 1.1 bits
  (best first question about 1.2).
- On unseen worlds the first question levels off near 0.50 bits from pass 3, about 0.03 to 0.04 above the type prior
  and far above a random question. No interval exists for that margin; it is not a result.
- Training-world values keep rising while select-world values fall after pass 4: the limit is the number of worlds
  (263), as the regressions of 22.6 predicted, not the amount of training.

**Not obtained** (needs about 3 more A100 hours: setup, then scoring from the snapshot; training is skipped): the full
policy's value on the development worlds with intervals against the untrained model, the best single rule and the type
prior; the value on training worlds; the two context checks; the world model after training (gap, rank agreement,
drift, text loss, fact check); free generations. `head_frozen` was not run.

**Faults of this run.**
- Scoring and the planning-based world-model measures took longer than estimated in 22.6 (base 1.0 h for 0.7 planned;
  scoring was past 2 h when the runtime ended). Planning on 30-question worlds had not been timed on Colab's CPU.
- The compute-unit balance was not checked before or during the run. Colab shows it under Runtime, "View resources".
- No curve point before training was logged.

### 22.8 Second run, scoring finished (2026-11-16)

**How it was finished.** The author added 100 compute units. An A100 was not available on two tries and Colab connected
an L4 (24 GB, 1.94 units per hour). Only scoring was left (training is skipped from the snapshot), so the run was
resumed there. Deviations, with the bundle files unchanged (same bundle id, same snapshot): the driver was loaded as a
module with L4 added to the allowed GPUs; candidates were scored 8 at a time instead of 32 (memory; batching only);
`head_frozen` was not run (it would train on 24 GB). Scoring took 6.5 h and 12.8 units. Results:
`private/v71/gpu_results/policy_wm_results_0cf4e8d94a4b_04steps_20261116T104506Z/` (0 hash mismatches, holds `weights.pt`).

**Result: `dpo_W_anchor`, weights of pass 4, 95 development worlds** (bits per conversation; intervals are the report's).

| Policy | Value | Share of optimal |
|---|---|---|
| Optimal | 1.735 | 1.00 |
| Trained model | 0.642 | 0.370 |
| Question-type prior (3 types, fixed on training worlds) | 0.640 | 0.369 |
| Best single rule (fixed on training worlds) | 0.422 | 0.243 |
| Untrained model | 0.026 | 0.015 |

- Trained minus untrained: +0.355 [+0.310, +0.400]. Trained minus best single rule: +0.220 [+0.112, +0.331].
- Trained minus type prior: **+0.002 [-0.084, +0.088]**. By the rule of 22.6 the arm must beat both baselines; it beats
  the rule and is level with the type prior. **The criterion is not met.** No method is adopted.
- World model: safe (gap change -0.040 [-0.184, +0.103], rank agreement 0.21 to 0.24, drift 0.029 against a wording
  floor of 0.097, text loss 5.56 to 5.61, fact check unchanged: letters 0.966 to 0.966).
- Training worlds (12): 0.636 of optimal (1.085 of 1.706 bits).
- Context checks (12 worlds each, wide intervals): opening hidden +0.259 [-0.057, +0.626]; answers hidden from the
  follow-up choice -0.059 [-0.174, +0.058]. No sign that the model uses the answers.
- Free generation (24 samples, reading only): all trained samples are questions (base 58%), shorter (20 words against
  31); none equals a menu question.

**What the rows show (laptop, after the result).**
- The trained model asks about 3 questions in every one of the 95 development worlds and every one of the 12 training
  worlds (expected number between 2.5 and 3.5 in each; mean 3.01). The optimal policy asks 2.14 on average and varies by
  world. The type prior also asks exactly 3, and both gather the same information (1.545 bits before the cost).
- So the trained policy behaves like a fixed three-question sequence: its first question is slightly better than the
  type prior's (0.50 against 0.465 bits, 22.7), but when to stop does not depend on the world, and the follow-up does
  not visibly depend on the answer. On training worlds the first question is near the best (1.0 of 1.2 bits) and the
  whole conversation still reaches only 64% of optimal: the loss is in stopping and follow-ups, not the first question.
- This is a suspect for something unintended, not yet a finding: the stop sentence is scored by its mean token
  log-probability like any question, so it may be learned as a function of the turn number only. Not checked: the
  share of training states that are follow-up states, and the stop pairs among the DPO pairs.

**Faults.** The scoring estimate of 22.7 (10 to 15 h on the L4) was wrong in the other direction; the step prints no
progress and saves nothing until it ends.

**A mismatch found in the code after the result (2026-11-16, not acted on).** In `policy_wm_exp.py` `episode`, the DPO
loss compares d = (number of tokens) x (mean token log-probability minus the untrained model's), the change in a
candidate's total log-probability against the untrained model. The policy that is scored chooses by the absolute mean
token log-probability. What training shapes is d; what decides is d divided by length plus the untrained model's own
preference, which is worth 0.026 bits. A candidate can win its pairs and still not be chosen. This applies to every
question and to the stop sentence. Whether it explains the level result is not known: it needs a scoring pass of the
saved weights with the choice made by d. That change would be made after seeing development results, so it has to be
recorded as a deviation and read as exploratory.

### 22.9 Re-scoring the saved weights with the choice the loss trained (fixed 2026-11-16, before its result)

Author's decision (2026-11-16): re-score. **This is a deviation and exploratory**: the choice rule is changed after the
development result of 22.8 was seen, on the same 95 development worlds. It cannot replace 22.8 as the result; if it
helps clearly, the confirmation is a new training run with the rule fixed in advance (and new development worlds).

- **What changes:** only the choice. Same weights (`dpo_W_anchor`, pass 4), no training. The policy picks the menu
  item (questions and the stop sentence) with the highest d = tokens x (mean token log-probability minus the untrained
  model's), the quantity the DPO loss orders. Script `scripts/prelim/policy_wm_rescore.py`.
- **Read as:** value on the 95 development worlds against the type prior (0.640) and the best single rule (0.422),
  with the same bootstrap intervals; expected number of questions per world; value on the 12 training-check worlds;
  the answer-blind check on 12 worlds.
- **Checks fixed here:** the script first recomputes the first-question value with the old choice; it must reproduce
  22.7's pass-4 point (0.495 on development, 0.590 on select, 0.997 on training worlds), otherwise the weights were not
  loaded as scored and the run is stopped. A third choice (mean log-probability difference, no length factor) is
  reported for the first question only, as a description.
- **Run:** L4, the bundle of 22.6 unchanged plus the two new scripts shipped beside it.

**Outcome (2026-11-16, L4, 4.2 h; exploratory, not a result of record).** File
`private/v71/gpu_results/policy_wm_results_0cf4e8d94a4b_04steps_20261116T104506Z/.../dpo_W_anchor/rescore.json`
(sha256 6e0cd687...4dfe04). Runtime deleted after the run.

- **Check passed:** the old choice reproduces the pass-4 point (development 0.499, select 0.590, training 0.997).
- **Development worlds (95), same weights, choice by d:**

| Compared with | Its value (bits) | Choice by d minus it [95% interval] |
|---|---|---|
| Choice by d | 0.771 (0.444 of optimal 1.735) | |
| Old choice (22.8) | 0.642 | +0.129 [+0.037, +0.223] |
| Type prior | 0.640 | +0.131 [+0.029, +0.233] |
| Best single rule | 0.422 | +0.348 [+0.226, +0.471] |
| Untrained | 0.026 | +0.744 [+0.621, +0.868] |

- **Where the gain is:** not in the first question (first question then stop: 0.515 by d, 0.499 old, 0.530 by the
  difference without the length factor). Information gathered before the cost rises from 1.545 to 1.668 bits with the
  same number of questions, so the follow-up questions are better.
- **Stopping is unchanged:** 2.99 questions per world (2.73 to 3.00 across worlds; optimal 2.14). The policy still
  does not decide when to stop per world.
- **Answers:** on 12 worlds the policy that sees the last answer beats the answer-blind one by +0.047 [+0.008, +0.095]
  (old choice: -0.059). Small, 12 worlds.
- **Training-check worlds (12):** 1.108 against 1.085 with the old choice (+0.023 [-0.087, +0.127]); 0.650 of optimal.
- **Limits of this reading:** the gain is uneven. The policy beats the type prior in 55% of worlds (median difference
  +0.026); the mean is carried by a minority of worlds. Two of ten subreddits are below the type prior (anxiety, ptsd).
  The lower interval end against the type prior is +0.029. The rule was chosen after seeing 22.8 on these worlds.
- **Decision:** nothing adopted from this section. The mismatch is treated as a bug in the scored policy (the choice
  should use what the loss trains). Confirmation needs a new training run with choice by d fixed in advance, where
  checkpoint choice and the curve also use d, read on the 95 development worlds as before; stopping remains open.

### 22.10 What the saved weights learned: laptop analysis against the base model (2026-11-17; descriptive, exploratory)

Author, 2026-11-16: analyse the model on the laptop in depth, compare it with the base model, write a PDF. No training,
no GPU, no test data. Report: `docs/MODEL_ANALYSIS_dpo_W_anchor.pdf` (source `.md` beside it). Scripts
`scripts/prelim/policy_wm_local.py` (scoring) and `policy_wm_local_report.py` (figures, `private/v71/local/numbers.json`).

- **Instrument:** an 8-bit MLX copy of the base weights with the saved adapter added in floating point (switch on/off).
  It reproduces the GPU first-question values on development and training-check worlds for both choices (0.499, 0.515;
  0.997, 0.987); select by d 0.581 against 0.573; the third choice (difference without length) is not reproduced
  exactly. 739 states scored with both models (roots; every answer to the first question; one path per world).
- **Base against trained, first turn (95 development worlds):** rank agreement of scores with exact values -0.01 (base),
  0.56 (scored choice), 0.64 (choice by d); value lost by the first pick 0.292, 0.157, 0.140 bits; weak or irrelevant
  first pick 53%, 12%, 5%. Log-probability change by tier: decisive +0.23, branch -0.77, moderate -1.06, weak -2.59,
  irrelevant -5.34, stop sentence -13.8.
- **What generalises is the kind of question.** Rank agreement inside one type: 0.27 to 0.29 on development, 0.68 to
  0.80 on training worlds; inside the branch tier 0.05 on development. Type alone explains 37% to 47% of the score
  variance (base 16%). This is the type prior's knowledge, which is why the two are level in 22.8.
- **Stopping is a count.** By d the stop sentence is last on the menu after 0 and 1 questions, mid-menu after 2, first
  after 3 in every state (the planner stops in 0%, 9%, 18%, 32% of those states). The suspicion of 22.8 is confirmed;
  the cause in the training pairs is not yet checked.
- **Where the loss is (choice by d):** first question then stop 0.515, two questions 0.704, full 0.771; its first
  question then optimal play 1.595 of 1.735. Value lost per turn 0.14, 0.20, 0.23, 0.37 bits. The second question adds
  +0.189 [+0.127, +0.257], the third +0.066 [+0.023, +0.111] and loses in 46% of worlds. 2.2 distinct second questions
  over 4.3 answers; the same follow-up whatever the answer in 27% of worlds.
- **Free generation (greedy, 95 worlds):** a question in 91% of trained replies (base 22%), sympathy phrases 5% (44%),
  none equals a menu question; not scoreable.
- **Adapter:** 1.8% relative change, 68% in the MLP projections, about 4.4 of 16 directions used.
- **Correction to 22.8:** "trained minus untrained +0.355 [+0.310, +0.400]" is in share of optimal; in bits it is
  +0.616 [+0.527, +0.707].
- **Limits:** development worlds read again; one arm, one seed; 8-bit instrument (cache tolerance 0.065 in mean
  log-probability); tiers are the writer's labels. **Nothing adopted.** Next: the stop pairs in training data, then the
  run of 22.9 with choice by d fixed in advance; more worlds need the author's go-ahead.
- **Before/after conversations (added 2026-11-17, author's request):** `scripts/prelim/policy_wm_local_convs.py`; 20
  development worlds (two per subreddit, rng 41), both models against the same drawn hypothesis and answers. Single
  conversations, descriptive: value -0.14 (base, 4 questions always) against +0.85 (trained by d, 3 always); weak or
  irrelevant questions 46% against 2%; trained earns more in 16 of 20. Ten are printed in the PDF's Appendix A (one per
  subreddit, 8 where trained did better and 2 where base did).

### 22.11 Laptop evidence about the next run, and a blind reading of free questions (2026-11-17/18; exploratory, nothing adopted)

Author, 2026-11-17: do what can be done without the GPU to firm up the next steps, with evidence; no new worlds. Scripts
`scripts/prelim/policy_wm_headroom.py`, `policy_wm_local_feats.py`, `policy_wm_probe.py`, `policy_wm_judge_read.py`;
outputs in `private/v71/local/` (`headroom.json`, `probe*.json`, `feats*/`, `gen160.jsonl`, `judge/`). 95 development
worlds, read again.

- **Stopping is not the lever.** Stop's true rank on the 31-item menu after 0, 1, 2, 3 questions: 31, 26.5, 21.2, 5.6;
  the model's: 31, 28.8, 15.1, 1.0. The model's own next question is worth 0.515, 0.178, 0.067, -0.083 bits net at those
  depths, so stopping at 3 is right for it. A perfect stop decision in every state adds at most about 0.2 bits.
- **The loss is in the follow-ups.** Best available next question: 1.218, 0.763, 0.480, 0.304. A decisive question is on
  the menu in 46 of 95 worlds and is picked in about 20% of them. A policy that only knows tiers earns 0.95 to 0.99.
- **The fine-tune is matched by a linear reading of the base model.** Ridge from the frozen base model's state after
  each question to its exact value (293 training worlds, penalty by cross-validation): rank agreement 0.640, first
  question 0.554 [0.453, 0.659]; the trained model by d: 0.639 and 0.515. Controls: fit on its own worlds 0.736;
  shuffled values -0.04 to +0.12. The same reading of the trained model's states: 0.642 [0.524, 0.765].
- **What the questioner is shown.** Only the opening sentence. Adding the belief and the hypotheses to the base model's
  prompt (states only, no training): rank agreement 0.683, first question 0.52 [0.42, 0.62]: no gain in value.
- **Blind reading of free first replies (two Opus readers, A/B order swapped; an LLM opinion, not the reward).**
  48 tokens: trained preferred in 75 and 77 of 95, score difference +1.34 [+1.14, +1.54] of 5, but 74 base replies were
  cut before any question. 160 tokens: trained 63 and 62, base 24 and 26, ties 8 and 7; scores 2.63, 2.72 against 2.08,
  2.18; difference +0.54 [+0.35, +0.74]; same winner in 89%; where both replies ask a question (90 worlds)
  +0.47 [+0.28, +0.66]. Trained replies sit at 2 to 3 of 5 and repeat one form ("What do you think set off...").
- **Limits:** development worlds; one arm, one seed; probes read first-turn states only; readers saw the hypotheses.

### 22.12 Dependent answers, scaling with data, and the plan for the next GPU access (2026-11-19; exploratory, nothing adopted)

Author, 2026-11-19: determine the next steps for when the GPU is back; address "not truly independent information gain
over questions"; find scaling laws that show whether more data is needed; a separate PDF. Report:
`docs/NEXT_STEPS.pdf` (source `.md`). Scripts `scripts/prelim/policy_wm_dep.py`, `policy_wm_dep_pairs.py`,
`policy_wm_scaling.py`, `policy_wm_capacity.py`, `policy_wm_objective.py`, `policy_wm_local_feats1.py`,
`policy_wm_probe1.py`, `next_steps_figs.py`; outputs in `private/v71/local/`. No GPU, no new worlds, development worlds.

- **Echo environment (a sensitivity analysis; the reward of record is unchanged).** A question related to one already
  asked is answered with probability rho as the listener already predicts, else from the true row:
  (1 - rho) L_q(a | h) + rho P(a | history). Exact; rho = 0 is the environment of record. Check: the width-5 search
  used here reproduces the stored optimum in all 95 worlds (1.735); the model's saved paths give 0.737 (exact 0.771).
- **Measured dependence (diagnostic LLM use, Opus, blind to pair kind; 48 pairs from 24 training worlds).** Share of
  the second question's extra information that survives the reader's dependence, against the same marginals made
  independent: same kind (same type; frequency/objective_record and recent_instance/record_recent merged)
  0.76 [0.66, 0.85]; different kinds 0.85 [0.76, 0.92]. Matched on the same pairs: rho 0.11 [0.06, 0.16] and
  0.06 [0.03, 0.11]. The reader's marginals agree with the worlds' in direction (correlation 0.65) and are about four
  times less sharp (0.10 to 0.11 bits against 0.38 to 0.48), as section 19's exponent intends.
- **Scores under dependence (95 development worlds; best policy recomputed, model's saved paths revalued):** of record
  1.735 and 0.737 (share 0.425); measured central 1.603 and 0.648 (0.404); low 1.662, 0.689; high 1.521, 0.589.
  Same-kind repeats alone, even at rho = 1: 1.726 and 0.702 (both ask one 0.08 to 0.09 times per conversation). A best
  policy that ignores the measured dependence loses 0.006. Every later question related: rho 0.25 gives 1.336 and
  0.455; rho 0.5 gives 1.218 and 0.276. **Proposal for the author, not adopted:** keep rho = 0 as the reward; report
  the three measured settings beside every future score, fixed before the run; new worlds mark related questions.
- **Scaling with worlds (ridge reader of frozen states, random subsets, 8 draws):** first-question value on
  development worlds 0.363, 0.403, 0.442, 0.511, 0.531, 0.522, 0.543, 0.554 at 12, 25, 50, 100, 150, 200, 250, 293
  worlds (base); 0.441 to 0.642 (trained states). Slope +0.042 bits per doubling [0.020, 0.065] (base),
  [0.020, 0.063] (trained); a soft-target linear reader 0.058 [0.031, 0.083]. Log law at 600, 1,200, 5,000 worlds:
  0.60, 0.64, 0.73; power law 0.58, 0.60, 0.63 (asymptote 0.69 [0.47, 1.43], not determined). Best possible 1.218.
- **Data-limited, not capacity- or compute-limited.** Reader's rank agreement on its own worlds against new ones:
  0.93 and 0.46 at 12 worlds, 0.74 and 0.64 at 293. A one-hidden-layer reader picks 1.23 of 1.24 on its training worlds
  at every size and 0.40 to 0.55 on development (minus linear: -0.02 [-0.13, +0.09]). The GPU arm: training worlds
  0.55 to 1.12 over six passes, development 0.40 to 0.51, flat from pass 3.
- **Kind of data:** 293 worlds with 20 of their 30 questions 0.564 (30: 0.554; 10: 0.467); about 2,930 labelled
  questions as 98x30, 147x20, 195x15, 293x10: 0.483, 0.471, 0.498, 0.467. Same-subreddit worlds against as many others:
  +0.036 [-0.017, +0.094].
- **Loss at fixed data (linear scorer, 256 directions, weight decay by cross-validation):** all pairs 0.509; pairs by
  gap 0.524; squared error 0.527; soft target 0.565 (+0.056 [-0.021, +0.132]); best question only 0.610
  (+0.101 [-0.024, +0.226]); expected value 0.459. None established.
- **Reading:** more worlds help at about +0.04 bits per doubling on the first question, and the sentence pool (1,608;
  572 written) allows about one doubling. That alone leaves most of the gap. Plan proposed in the PDF: author decisions
  (choice rule, robustness column, remaining worlds at 20 or 30 questions); then run 3 with arm A (choice by d fixed in
  advance) and arm B (loss aimed at the best question).
- **Limits:** development worlds read again; readers are stand-ins for fine-tuning; one reader's judgment sets rho;
  laws fitted from 12 to 293 worlds.
- **Follow-up reader (added 2026-11-19, `policy_wm_probe1.py`, `probe1.json`):** states after each world's best first
  question and each answer, 150 training and 95 development worlds. Exact after-answer choice 0.343 net bits
  [0.297, 0.389]; exact first-turn order 0.142; ridge reader of after-answer states -0.002 [-0.043, +0.041];
  answer-blind reader -0.015; difference +0.014 [-0.019, +0.045]. Not learnable with this recipe at this data size, so
  run 3 has no follow-up arm.
- **Prior sensitivity (added 2026-11-20, author's question "my main concern is the prior not being the truth";
  `policy_wm_prior.py`, `prior.json`; exact, 95 development worlds, second run's saved paths).** Each world's prior is
  replaced and everything recomputed under it. Best policy / best policy planned for the written prior / trained model
  (share of best): written 1.735 / 1.735 / 0.737 (0.425); uniform 1.785 / 1.778 / 0.759 (0.425); p^0.5 1.770 / 1.768 /
  0.754 (0.426); p^2 1.611 / 1.604 / 0.666 (0.414); log-normal noise sd 0.5 1.625 / 1.608 / 0.667 (0.410); sd 1.0
  (mean total-variation distance 0.33) 1.372 / 1.312 / 0.524 (0.382). Loss from planning with the wrong prior: 0.007,
  0.002, 0.007, 0.017 [0.014, 0.021], 0.060 [0.049, 0.073]. The best first question is unchanged in 85%, 91%, 88%, 86%,
  72% of worlds. Reading: question ranking is robust to the prior; the answer tables are the larger assumption.
- **Truth pilot (2026-11-20; author: "we can make new worlds if the solutions are good", "go ahead with the pilot";
  diagnostic LLM use, two Opus readers; `policy_wm_truth_items.py`, `policy_wm_truth_read.py`, `local/truth/`).** 30
  training worlds (seed 11); readers saw the full post, the belief, the hypotheses and the 30 questions (not the priors
  or tables) and labelled the hypothesis the post supports and the answers the post settles. Both readers: a hypothesis
  in 28, "none" in 0, cannot tell in 2; fairly clear or clear in 13 and 17. Same hypothesis in 25 of 28 (28 of 28
  counting the second choice). Answers settled per world 3.5 and 3.3; where both settle a question, 89 of 89 agree.
  On the 25 agreed worlds: written prior on the labelled truth 0.196 against 0.158 uniform (+0.27 bits; top in 9);
  log-likelihood per settled answer under the true hypothesis's row -1.704 bits at the stored sharpness against -1.763
  for the prior-weighted marginal; best exponent applied to the stored tables 0.6 (-1.606); posterior on the labelled
  truth after the settled answers 0.44 (top in 15 of 25). Reading: hypothesis lists cover the posts; priors are weakly
  informative; tables point the right way and are too sharp. Limits: 25 worlds, 77 answers; settled questions are a
  selected subset; labels and answers come from the same reader.
- **Truth labels, 180 worlds (2026-11-20; author: "label 7 more batches"; pilot 30 + 10 batches of 15, one Opus reader
  each, training and development worlds mixed; `policy_wm_truth_all.py`, `truth/read_all.json`).** A hypothesis named in
  156, "none" in 0, cannot tell in 24; 153 usable (pilot disagreements dropped), 73 fairly clear or clear. Prior on the
  labelled truth 0.196 [0.188, 0.204] against 0.155; top in 73 of 153. Settled answers 501. Best exponent on the stored
  tables: 0.5 on all labels, 0.7 on the clear ones. Gain per settled answer over the prior-weighted marginal, stored
  tables: +0.03 [-0.13, +0.18] (all), +0.30 [+0.13, +0.45] (clear); at the best exponent +0.16 and +0.35. By strength tag
  on the clear labels: decisive +1.36 (13), moderate +0.40, branch +0.24, weak +0.11, irrelevant 0.00. Posterior on the
  truth after the settled answers 0.39 (all) and 0.53 (clear). Reading: weak-lean labels are noisy and pull the fit
  flatter; the tables are too sharp by an exponent of roughly 0.5 to 0.7, and their strength tags order correctly.
- **Sharpness sensitivity (`policy_wm_sharp.py`, `sharp.json`; exact, 95 development worlds, second run's paths).**
  Exponent 1.0 / 0.8 / 0.6 / 0.4: best 1.735 / 1.525 / 1.160 / 0.561; best policy planned for the stored tables 1.735 /
  1.511 / 1.097 / 0.415; trained model 0.737 / 0.563 / 0.311 [0.225, 0.401] / -0.048; share 0.425 / 0.369 / 0.268 / none.
  Nothing adopted; run 3 keeps the stored tables. Candidate change for the author: one global sharpness fitted to real
  answers, used in training and scoring.

### 22.13 Run 3: rules fixed before the run (2026-11-19; author: "dont write new worlds, and ... do what will give the best results for the rest"; "think of how to propogate the policy into free question generation too")

**Decisions (author, 2026-11-19; adopted).** No new worlds: the 293 training and 95 development worlds of 22.6 stay.
Of the proposals of 22.12 the rest is adopted as follows.

1. **Choice rule.** In the new arms the policy is softmax(BETA d) everywhere, d = tokens x (mean token log-prob minus
   the untrained model's), BETA = 0.1 (`policy_wm_exp.Choice`): training conversations are sampled from it with 10% of
   uniform exploration over the menu (`EPS`), the pass kept is the one whose argmax-d first move is worth most on the 30
   select worlds, and scoring is the argmax-d policy. The old arms keep the mean log-prob rule, unchanged.
2. **Arms, in this order (run as many as the compute units allow; each up to 6 passes, patience 2):**
   - `dpo_d_anchor`: the loss of 22.6 (all pairs with a value gap of 0.05 or more), choice by d. The planned form of 22.9.
   - `topgen_d_anchor`: cross-entropy of softmax(BETA d) to the menu item of highest exact value (stop included), minus
     `GEN_W` = 1 times that item's mean token log-probability. The second term raises the best question's own
     probability, which is what free writing follows.
   - `top_d_anchor`: the cross-entropy term alone (separates the two terms of the arm above).
   All keep the anchor (world-model safety, as 22.6).
3. **Criterion of record, per arm (unchanged from 22.6):** J minus the type prior on the 95 development worlds, 95%
   bootstrap interval over worlds above zero. Three arms are compared, so a claim that one arm is better than another
   is exploratory. World model safe as in 22.6. No test data in this run.
4. **Robustness column (reporting only; the reward is unchanged).** Each by-d arm's rows also hold the same policy's
   exact value under dependent answers (`DEP`: rho 0.11 / 0.06, low 0.06 / 0.03, high 0.16 / 0.11; 22.12), from the
   same choices, at no model cost. The type prior and the optimum under the same settings are computed on the laptop.
5. **Free writing (descriptive; an LLM reads, never scores the reward).**
   - Exact: the value of a draw from the model's own writing distribution restricted to the menu, softmax over menu
     items of the total log-probability, at the first turn. On the saved weights of 22.8: base 0.032, trained 0.434
     (+0.402 [+0.309, +0.500]); with the adapter's change counted twice (base + 2d) 0.506 (+0.071 [+0.030, +0.118]);
     three times 0.528; argmax d 0.515.
   - Decoding by the change (no training): tokens chosen from base + (1 + W)(trained - base) log-probabilities, or K
     samples re-ranked by d (`policy_wm_local_gen2.py`). Read blind against plain greedy replies.
   - Result (2026-11-19; 48 development worlds, two Opus readers, orders swapped; `judge/g_read.json`): score
     difference against the plain trained reply, whole reply / first question only: W = 1 decoding -0.02 [-0.25, +0.21] /
     +0.03 [-0.20, +0.26]; best of 4 by d +0.01 [-0.21, +0.23] / -0.05 [-0.27, +0.18]; best of 4 by d per token (added
     after seeing that total d keeps the longest sample) -0.08 / -0.14 [-0.31, +0.05]. W = 1 writes 4.8 questions per
     reply against 1.9. Neither rule adopted; free writing rests on the `topgen` arm.
6. **Saved per world:** scoring writes each finished world to `<arm>/rows_dev.part.json`; a lost session continues.
7. **Compute:** arm-independent outputs of the second run (fact check, base read-out, tau_ref 0.5, gamma 4.0, untrained
   values, base world-model measures) are carried in the bundle (same model revision, read-out and worlds) and not
   computed again.

Code: `scripts/prelim/policy_wm_exp.py` (arms, `Choice`, `episode(by_d)`, `eval_policy(part, dep)`),
`policy_wm_bundle.py`, `scripts/colab_belief/policy_wm_colab.py` (smoke test on the run's first arm),
`tests/test_policy_wm_dep.py`. Not committed.

### 22.14 Sharpness refitted to real answers; rescoring and a retrain at the fitted sharpness (2026-11-20/21)

Author, 2026-11-20: "ok refit, rescore, and retrain when you are free. label all 14 batches." This changes the answer
tables used for one extra arm and adds reporting columns; the reward's form (exact information minus 0.3 bits per
question) is unchanged. Rules below were written before the retrain and before arm 2 or 3 of run 3 had a result.

1. **Labels.** All 388 training and development worlds read from their full post (pilot 30 by two Opus readers, the
   rest by one; diagnostic LLM use; test worlds and held-out subreddits not read). A hypothesis named in 348, "none" in
   2, cannot tell in 38; 345 usable, 182 fairly clear or clear; 1,155 settled answers. `truth/read_all.json`.
2. **Refit rule (fixed before it was run on the full set; `policy_wm_refit.py`, `truth/refit.json`).** One global
   exponent t on the stored tables (rows renormalised), maximum likelihood of the settled answers under the labelled
   hypothesis's row, training worlds only, clear labels only, grid 0.05, bootstrap over worlds. Result: **t = 0.65**
   [0.55, 0.75] (136 worlds, 544 answers). Checks, not used: training worlds with all labels 0.55 [0.50, 0.65];
   development clear 0.60 [0.45, 0.80]; development all 0.45 [0.35, 0.60].
3. **Rescoring (exact, no model).** Second run's saved paths at t = 0.65 (`sharp_fit.json`): best 1.271, best policy
   planned for the stored tables 1.224, trained model 0.383 [0.296, 0.475], share 0.301 (stored: 1.735, 0.737, 0.425);
   at 0.55 and 0.75 the model is 0.232 and 0.509. Run 3: `eval_policy` now keeps every choice of the model
   (`tree`) and reports `J_sharp_*`; installed on the instance before arm 2 started (reporting only). Arm 1 ran before
   that, so its choices are extracted again from its saved weights (`policy_wm_exp.py retree`).
4. **Retrain.** `policy_wm_exp.py --sharp 0.65`: tables, first-step gains and reference values recomputed at 0.65, own
   output folder (`v71_letters_s065`); base read-out and tau_ref carried (they do not depend on the tables); the
   untrained policy is scored again. Arm: `dpo_d_anchor`, 6 passes, same settings as arm 1, so the comparison is the
   same recipe trained on stored against fitted tables. **Comparison fixed in advance:** both valued at t = 0.65 on the
   95 development worlds, difference with a 95% bootstrap interval; and each against the kind-of-question policy
   refitted at 0.65. Exploratory beyond that.
5. **Deviation from 22.13 (order of arms).** The retrain and arm 1's re-extraction run after arm 2 and before arm 3
   (`top_d_anchor`), because the 20 GPU hours do not hold all of them and arm 3 only separates the two parts of arm 2.
   Decided before any result of arm 2 or 3; the author was told and can reverse it.
6. **Limits.** The fit rests on answers that posts happen to state and on one LLM reader's labels; development worlds
   were read for the labels (not for the fit). The fitted worlds are still Sonnet's tables, flattened.

### 22.15 Run 3 results (Vast.ai A100 40 GB, 2026-11-20/21; 18.7 of 20 GPU hours)

Bundle `0d7c67fd4e74`; instance notes in the ledger; snapshots `gpu_results/policy_wm_snapshot_0d7c67fd4e74_{03,05,06}steps_*`,
weights `gpu_results/run3_weights/`, live copies `gpu_results/run3_live/`. 95 development worlds; no test data.

| Arm | Tables | Passes run / kept | J | J - J_type [95% CI] | Criterion (22.13) |
|---|---|---|---|---|---|
| `dpo_d_anchor` | stored | 4 / 2 | 0.740 | +0.100 [-0.001, +0.201] | not met (narrowly) |
| `topgen_d_anchor` | stored | 5 / 3 | 0.646 | +0.006 [-0.106, +0.120] | not met |
| `top_d_anchor` | stored | not run | | | no GPU time left (22.14.5) |
| `dpo_d_anchor`, retrain | fitted, t = 0.65 | 6 / 4 | 0.423 | +0.203 [+0.115, +0.294] | extra arm (22.14) |

- **Other measures.** Arm 1: J - J_ablind -0.002 [-0.032, +0.026], J - J_noctx +0.077 [-0.077, +0.213], J_dep 0.624,
  eta_train 0.632. Arm 2: 2.1 questions per conversation; its first question is worth 0.528 net, the whole conversation
  0.646, its first question followed by optimal play 1.593; arm 2 - arm 1 -0.094 [-0.177, -0.012]; J - J_noctx +0.333
  [+0.147, +0.521]; J - J_ablind -0.011. Retrain: J_ref -0.314, J_star 1.271, J_type 0.220, share 0.333, J - J_ablind
  -0.022 [-0.051, +0.004], text loss 5.561 -> 5.626, d_world_gap -0.099 [-0.173, -0.024].
- **The comparison fixed in 22.14.4 (all valued at t = 0.65 from the saved choices; `policy_wm_sharp_compare.py`,
  `sharp_compare.json`; arm 1's choices from `retree`, which reproduces its J on every world).** Retrain 0.423
  [0.330, 0.520]; arm 1 0.369 [0.276, 0.466]; arm 2 0.320 [0.231, 0.415]. **Retrain - arm 1 +0.053 [-0.001, +0.109]**
  (not established); retrain - arm 2 +0.103 [+0.026, +0.182]. Against the kind-of-question policy at 0.65: arm 1 +0.150
  [+0.059, +0.247], arm 2 +0.100 [0.000, +0.202].
- **Free writing (two Opus readers, 17 like-for-like replies, `judge/t_read.json`).** Arm 2 against arm 1: +0.09 of 5
  [-0.47, +0.65]; no difference.
- **Readings.** (i) On the stored tables neither arm meets the criterion fixed in advance. (ii) The wording term
  (`topgen`) hurt the menu result and did not help free writing. (iii) At the fitted sharpness every trained arm beats
  the kind-of-question policy, because that policy loses more than the models when tables are flattened; this was not
  a criterion fixed before run 3. (iv) Training at the fitted sharpness gives +0.05 over the same recipe trained on the
  stored tables, with an interval that just includes zero. (v) No arm uses the answers.
- **Deviations and notes.** Arm order changed and arm 3 dropped (22.14.5). `eval_policy` was changed on the instance
  after arm 1 to save choices (reporting only). The pass kept by the 30 select worlds was not the best on development
  in arm 1 (pass 2 kept, pass 4 best) or the retrain (pass 4 kept, pass 3 best): the select set is a noisy picker.


### 22.16 Worlds v7.3: tables checked against real answers, a second writer, and 110 more worlds (2026-11-21/22; author: "focus on the worlds. create 100 more and modify the existing ones ... make it more high fidelity")

- **Why.** 22.14 found the stored tables far too confident against answers read from the full posts. The cause is in how
  they were written: the prompt set quotas per strength tier with numeric targets, and code then sharpened them.
- **Truth labels (`local/truth/`).** Opus readers read the full post of each of the 388 training and development
  worlds: hypothesis named in 348, none 2, cannot tell 38; 345 usable, 182 clear; 1,155 settled answers. Prior on the
  true hypothesis 0.188 against 0.154 uniform. Pilot agreement of two readers 25 of 28. Test split not read.
- **Calibration of the first writer (`data/belief/v73_calib.json`).** Per-tier exponents fitted on training clear
  labels: decisive 0.75, branch 0.55, moderate 0.65, weak 1.05, irrelevant 1.0; prior temperature 2.8 [2.1, 3.5].
- **Second writer (`truth/second/`, `scripts/prelim/policy_wm_tables2.py`).** Opus subagents rewrote every table of
  every world with no tier quotas and the instruction to be realistic (integer percentages, no zeros, written by
  judgment, 12 worlds per agent). All 388 worlds accepted. As written the tables are flatter than real answers support;
  one exponent fitted on training clear labels: 1.9 [1.7, 2.1].
- **Held-out check (log2 probability of the real answer, per answer).** Rule fixed before the last batches were in:
  the tables of record are chosen by the development labels.

  | | first, stored | first, calibrated | second, fitted | second minus first calibrated |
  |---|---|---|---|---|
  | training clear (544) | -1.503 | -1.416 | -1.177 | +0.239 [0.156, 0.327] |
  | development clear (160) | -1.486 | -1.363 | -1.234 | +0.129 [-0.057, 0.310] |
  | development all (289) | -1.824 | -1.580 | -1.367 | +0.214 [0.071, 0.357] |

- **Decision.** The second writer's tables at exponent 1.9, with priors at temperature 2.8, are the v7.3 tables
  (`data/belief/private/v73/tables2.json`, pointer `data/belief/v73_tables.json`). The interval on the clear
  development labels includes zero; the choice rests on the all-labels row and the same sign in every row.
- **110 more training worlds (`data/belief/private/v73/new/`).** From 124 training sentences not used before (10
  subreddits; no held-out subreddit, no test sentence): Sonnet wrote the worlds (114 usable, 113 pass the gates) and
  extended them to 30 questions (110 extended, 3 no reply); the second writer wrote their tables the same way (110
  accepted). They are added to training only. Their posts were not labelled; they take the exponent fitted above.
- **Exact values (`scripts/prelim/policy_wm_v73_values.py`, `v73/values_summary.json`).**

  | | worlds | J* | best fixed set | simple rule | best first question (bits) | J* on stored tables |
  |---|---|---|---|---|---|---|
  | training, v7.1 worlds | 293 | 0.828 | 0.697 | 0.183 | 0.942 | 1.739 |
  | development | 95 | 0.831 | 0.698 | 0.132 | 0.945 | 1.735 |
  | training, new worlds | 110 | 0.906 | 0.752 | 0.156 | 0.986 | n/a |

  Training set for a v7.3 run: 403 worlds. Adapting to answers is worth 0.13 bits here (J* minus the best fixed set).
- **Run-3 models valued on v7.3 (saved choices, no model called; `v73/run3_on_v73.json`).** Arm 1 0.125 [0.051, 0.202],
  retrain at 0.65 0.174 [0.102, 0.247], arm 2 0.142 [0.073, 0.213]; 15% to 21% of J*; none differs from the simple rule
  (retrain +0.041 [-0.020, 0.105]). Models trained on the old tables do not carry over; a v7.3 result needs a retrain.
- **Trainer.** `policy_wm_exp.py --calib data/belief/v73_tables.json` loads these tables and the added worlds (output
  folder suffix `_c73t`). Not yet run on a GPU.
- **Limits.** One writer model per table set; labels come from one reader per post after the pilot; the new worlds have
  no labels; the exponent is one number for all questions.

### 22.17 Fixes A, B and C tested on the laptop (2026-11-21/22; author: "test a b and c without using a gpu"; exploratory, nothing adopted)

- **The three fixes.** A: show the policy the world model's output (the belief and every explanation with its exact
  current probability). B: an answer-contrast loss for follow-ups (difference-in-differences across the answers to one
  question). C: regret-oriented losses for the first question. Gap they aim at (95 development worlds, stored tables):
  J* 1.735, best fixed set 1.436, model 0.740, so 0.30 is lost by ignoring answers and 0.70 by the choice of questions.
- **B and A on frozen states (`policy_wm_abc.py b`; `local/abc_b_feats1.json`, `abc_b_feats1_post.json`).** States of
  the frozen run-2 base model after the best first question and each answer (150 training, 95 development worlds),
  plain and with the beliefs shown. 36 readers each: linear or one hidden layer, 64 or 256 directions, pair loss,
  squared error, contrast loss at 4 strengths, contrast regression at 3; 8 resamples. Follow-up net bits, questions
  only: ceiling 0.343 [0.297, 0.389]; best answer-blind choice 0.168.
  Plain states: every reader between -0.134 and -0.003; gain from using the answer at most +0.027 [0.018, 0.037].
  Beliefs shown: every reader between -0.124 and -0.003; best against its plain twin +0.022 [0.001, 0.044], most
  intervals include zero; gain from using the answer at most +0.027 [0.014, 0.039].
  The beliefs are in the state (ridge read-out of the entropy after the answer: development R2 0.57 with beliefs, 0.25
  without; penalty chosen on development, so optimistic), but no reader turns them into a better follow-up.
- **A with training (`policy_wm_abc_ft.py`; `local/abc_ft/`).** Qwen2.5-0.5B-Instruct with LoRA, fine-tuned twice from
  the same start (263 training worlds, 3 passes, pair loss, seed 0); the only difference is whether the beliefs are in
  the prompt. Pass kept by 30 held-back training worlds (pass 3 in both).

  | 95 development worlds, net bits | plain | beliefs shown | difference (paired) |
  |---|---|---|---|
  | first question | 0.439 | 0.435 | -0.004 [-0.102, 0.091] |
  | follow-up, questions only | -0.052 | -0.043 | +0.009 [-0.023, 0.039] |
  | follow-up, may stop | -0.051 | +0.025 | +0.076 [0.041, 0.109] |
  | gain from using the answer | -0.002 | +0.009 [0.003, 0.018] | +0.012 [-0.001, 0.026] |

  Before training both score about -0.18 at the follow-up and 0.0 at the first question. Showing the beliefs teaches
  the small model when to stop; it does not improve which follow-up it asks. One seed, one small model.
- **C (`policy_wm_abc.py c`; `local/abc_c_{stored,s065,c73}.json`).** First question, readers of base and run-2 states,
  linear and one hidden layer, 10 losses, 8 resamples. Soft target (KL to softmax of the exact values at temperature
  0.05 to 0.1) against the pair loss: stored tables +0.084 [0.022, 0.145] (base, linear) and +0.055 [-0.004, 0.119]
  (run-2, linear); tables at 0.65 +0.097 [0.032, 0.168] and +0.063 [0.000, 0.131]. On the one-hidden-layer readers
  +0.03 or less with intervals that include zero. Best-item, expected-value and expected-regret losses: no gain. No
  loss picks the best question in more than 26% of worlds (best possible first question 1.218 net bits; best reader 0.600).
- **Readings.** (i) B does nothing: a loss cannot draw out what the state does not hold. (ii) A does not fix follow-up
  choice at laptop scale, frozen or trained; its one clear effect is on stopping. (iii) C's soft target is a small,
  repeatable gain on linear readers and costs nothing. (iv) The follow-up signal is small: on v7.3 tables adapting to
  answers is worth 0.13 bits of 0.83 (22.16), so most of what is reachable is in the first questions and in stopping.
- **Limits.** Readers of frozen states and a 0.5B model stand in for fine-tuning the 7B model; follow-up states are
  those after the best first question only; one seed for the fine-tune; tables of 22.17 are the stored ones except C.

### 22.18 Root causes on exact tables; the author's scope decision; an `_M` pilot on the Mac (2026-11-22; exploratory, nothing adopted)

Author, 2026-11-22: "you still havent fixed root cuases except for C ... create more hypotheses to test on this laptop
first"; then: "we cannot improve the world model because that is the job of large frontier LLMs ... if the error is due
to world model, that is ok. as long is it is not a policy issue."

- **Tables (`policy_wm_roots.py`, `local/roots.json`; 95 development worlds, 40 with the model's read-out; greedy
  planners with stopping).** S first writer stored; Ac first writer calibrated; B second writer (v7.3); M the frozen 7B
  model's own read-out of run 2 (letters, exponent 4.0).
- **H1 judge ceiling.** A perfect plan on one writer's tables valued in the other's world: Ac in B 0.556 of 0.822
  (68%); B in Ac 0.755 of 1.038 (73%); B in S 1.284 of 1.72 (75%); S in B 63%. Rank agreement of question values 0.76;
  same first question in 64% of worlds. About a quarter to a third of a writer's optimum is that writer's own judgment.
- **H2 world model.** A perfect plan on M valued in S 0.594 (35%), in Ac 0.160 (16%), in B 0.174 (22%). Rank agreement
  of M with the writers 0.20 to 0.23; same first question 18 to 25%. After policy training the read-out's agreement
  moved only from 0.211 to 0.224-0.253.
- **H3 where adapting pays.** B: stopping 0.075 [0.067, 0.083], switching 0.049 [0.042, 0.056]. S: 0.172 and 0.120.
  Ac: 0.089 and 0.080.
- **H4 exact beliefs shown (fix A, in theory).** M in S +0.398 [0.265, 0.549]; M in B +0.032 [-0.044, 0.112]; Ac in B +0.013.
- **Policy against a perfect plan on M (same 40 worlds, paired).** Arm 1: S 0.768 against 0.594, +0.174 [0.006, 0.348];
  Ac +0.071 [-0.088, 0.227]; B 0.149 against 0.174, -0.025 [-0.131, 0.087]. Retrain at 0.65: S +0.212 [0.051, 0.376];
  Ac +0.119 [-0.027, 0.263]; B +0.031 [-0.084, 0.142]. Arm 2: S +0.049 [-0.107, 0.216]; Ac +0.035; B -0.015
  [-0.121, 0.092]. No policy falls short of what the model's own tables support. The gain on S does not carry to B,
  and the read-out barely moved (H2): training taught the question scores the first writer's habits, not answers.
- **Scope (author decision).** World-model error is accepted. Only a policy shortfall counts: the policy's value
  against a perfect plan on the model's own tables. No work that teaches the world model (a fine-tune toward the
  writer's tables, `policy_wm_wmft.py`, was stopped after a 6-world smoke test and is not used).
- **Limits.** 40 worlds; one read-out; run-3 policies were not trained on v7.3; the comparison is a floor, because
  training on writer values mixes policy learning with learning the writer.

**`_M` pilot on the Mac (author: "try training it on the mac mini - utilize swap or do as much as you can"). Rules
fixed before any result.**

- **Why.** In the `_M` arm the world is the model's own tables, so world-model error is zero by construction and
  J*_M - J_M(policy) is a policy shortfall only. It has never been run on the 7B model.
- **Instrument (`scripts/prelim/policy_wm_mlxm.py`).** 16 GB of memory cannot hold the model in bf16. The 8-bit MLX
  copy of the base weights is used, with a LoRA adapter (r 16, alpha 32, same modules) trained in MLX. Check on one
  development world, 8 replicates: the 8-bit letter read-out against the GPU read-out, cell log-probabilities r 0.9996,
  question values (exponent 4) rho 0.994, same best question.
- **Worlds.** Training worlds in the order of one permutation (seed 0) of the 293 v7.1 training worlds: the first 16
  pick the pass, the next 64 are trained on. Their M is the 8-bit model's read-out with 4 replicates per question
  (2 wordings x 2 option orders; about 5 minutes a world). On the GPU read-outs, tables from 4 replicates agree with
  those from 8 at rho 0.85 (2 replicates: 0.62, not used). Development: the 40 worlds of run 2 with their GPU read-out
  (8 replicates). Exponent 4.0 as in run 2. Values exact for M, 0.3 bits a question, at most 4.
- **Training.** The `dpo` pair loss on d (pairs whose exact values differ by 0.05; BETA 0.1), conversations sampled
  from softmax(BETA d) with 10% uniform exploration, 4 conversations per step, learning rate 2e-4, gradient clipped at
  1, 3 passes, no anchor term (time). The pass whose first move is worth most on the 16 select worlds is kept.
  The gradient is exact, back-propagated 8 menu items at a time.
- **Measures (40 development worlds, worlds count equally, bootstrap over worlds).** Primary: the share J_M / J*_M of
  the kept policy (choice by d at every reachable history; branches under 0.002 probability count as a stop, a lower
  bound) and the gap J*_M - J_M. Beside it: the untrained model (highest mean token log-probability), and the same
  share on 12 of the training worlds.
- **Reading, fixed now.** A small gap on development worlds: no policy shortfall in the model's own world. A gap on
  development worlds with a small gap on training worlds: the policy does not generalise from 64 worlds, which says
  nothing about the method at 400. A gap on both: the method or its optimisation falls short. Whatever the outcome,
  this is 64 training worlds, one seed and an 8-bit copy: a pilot, not a result of record.
- **Tables for all worlds (author, 2026-11-22: "generate the tables for the model for all worlds at least").** After
  the 80 pilot worlds (done 2026-11-23 02:37Z) the same read-out (8-bit copy, 4 replicates) runs over the other 213
  training worlds, the 55 development worlds without a GPU read-out and the 110 worlds added for v7.3: 458 worlds in
  `local/mlxm/readout_q8.json`, about 42 hours. Test worlds and the two held-out subreddits are not read. The pilot's
  training waits for it; its rules above are unchanged unless a change is written here before any score is seen.
  First check on the 80: the best plan on M is worth 1.07 bits (16 select) and 0.95 (64 fit), against 0.98 on the 40
  development worlds read on the GPU with 8 replicates; agreement with the writer's question values 0.30 / 0.28 / 0.21.

### 22.19 Prompting instead of training (2026-11-23; author request; exploratory, nothing adopted)

The author asked: "can you also just try prompting the model to ask questions that are the most informative and see
how that compares?" `scripts/prelim/policy_wm_prompt.py`, the untrained 8-bit 7B model on the Mac, nothing trained.

- **Rules, fixed before the 40-world results.** Three prompts: *plain* (the conversation as in every run; item with
  the highest mean token log-probability), *told* (the system prompt also says to ask the question whose answer tells
  most about which explanation is true and to end the conversation when no question is worth the effort; same rule),
  *pick* (one message with the opening, the numbered list of questions, the conversation so far and the same
  instruction; the number with the highest log-probability, 0 = stop). The 40 development worlds with a GPU read-out.
  Each policy is followed at every reachable history (branches below probability 0.002 count as a stop) and valued
  exactly in the writer's world W and in the model's own tables M (exponent 4.0). Reported: first question's net bits
  and the whole conversation's, with intervals over worlds, beside the best plan, a random question, and the trained
  policy of run 2 (`dpo_W_anchor`, GPU, full precision) on the same worlds.
- **Seen before the rules.** Two worlds in a timing run. A first *told* wording quoted the stop sentence and the model
  copied it at once (asked nothing); the wording was changed to name the act and not the sentence. No other tuning of
  the prompts is allowed after this.
- **Cost.** The table read-out (22.18) is paused at 240 worlds for about 8 hours and then continues.
- **Outcome (2026-11-24; 40 development worlds, net bits, intervals over worlds).** Best plan 1.70 in W, 1.00 in M.

  | policy | first question, W | whole conversation, W | whole conversation, M | questions |
  |---|---|---|---|---|
  | plain | 0.01 [-0.09, 0.12] | 0.04 [-0.09, 0.18] | -0.09 [-0.26, 0.09] | 3.7 |
  | told | 0.21 [0.07, 0.38] | 0.13 [0.00, 0.26] | -0.03 [-0.20, 0.14] | 3.8 |
  | pick | 0.04 [-0.05, 0.13] | 0.11 [-0.02, 0.24] | -0.24 [-0.41, -0.06] | 4.0 |
  | trained, run 2 (GPU) | about 0.50 (95 worlds) | 0.63 [0.51, 0.76] | 0.15 [-0.03, 0.32] | 3.0 |

  A random first question is worth 0.07 in W. Told minus plain: first question +0.20 [0.06, 0.36], whole conversation
  +0.10 [0.04, 0.15] in W and +0.06 [-0.02, 0.15] in M. Trained minus told, same worlds: +0.50 [0.36, 0.65] in W and
  +0.18 [0.06, 0.28] in M. Reading: the instruction moves the first question a little; it does not teach stopping
  (the prompted policies ask nearly all four questions, so the cost takes most of the 1.1 to 1.3 bits they gather);
  training is worth about five times the prompt's gain. The plain prompt on the 8-bit copy matches the GPU's untrained
  reference (0.04 against 0.05), so the copy is not what separates the rows. The job was killed twice for memory and
  continued from its saved worlds; the read-out of 22.18 finished in between (458 worlds).

### 22.20 Every policy under every judge (2026-11-24; author: "do 3"; exploratory, nothing adopted)

The `_M` pilot of 22.18 was stopped by the author on 2026-11-24 at about episode 10 of pass 1 (no result). Item 3 of
the answer to "the worlds' answers are LLM-written": report each policy under judges that did not write its training
world. `scripts/prelim/policy_wm_judges.py` (no model called; saved choices), `local/judges.json`.

- **Judges.** S first writer (Sonnet) stored; Ac the same, calibrated; B second writer (Opus, v7.3); M the 7B model's
  own read-out (Olmo, the only judge from another model family; 40 worlds). A third writer from a non-Anthropic
  family could not be added from here (no such API in this project); the larger model's read-out of 22.21 fills that role.
- **Trained policies (run 3, all trained on S), 95 development worlds, net bits.**

  | policy | in S | in Ac | in B | in M (40) |
  |---|---|---|---|---|
  | best plan of that judge | 1.72 | 1.04 | 0.82 | 0.98 |
  | plan on S | 1.72 | 0.97 | 0.52 | 0.27 |
  | plan on B | 1.28 | 0.76 | 0.82 | 0.34 |
  | plan on M | 0.59 | 0.16 | 0.17 | 0.98 |
  | trained on S (arm 1) | 0.74 [0.65, 0.83] | 0.21 [0.11, 0.30] | 0.13 [0.05, 0.20] | 0.11 [-0.05, 0.26] |
  | trained on S at 0.65 | 0.80 [0.71, 0.88] | 0.26 [0.16, 0.36] | 0.17 [0.10, 0.25] | 0.19 [0.02, 0.35] |
  | trained on S, wording term | 0.65 [0.55, 0.74] | 0.19 [0.10, 0.28] | 0.14 [0.07, 0.21] | 0.15 [0.01, 0.29] |
  | rule: record, then third party | 0.42 | 0.06 | -0.09 | 0.05 |
  | rule: open, then cause | 0.18 | -0.18 | -0.09 | 0.21 |
  | rule: count, then counterexample | 0.11 | -0.17 | -0.19 | -0.04 |

  Trained minus the best of the three rules in S (record, then third party): S +0.32 to +0.38, Ac +0.13 to +0.20, B
  +0.22 to +0.26, every interval above zero; in M +0.06 to +0.14, intervals include zero. Against the
  kind-of-question policy in B (22.16) no trained arm differs (0.13 to 0.17 against 0.13).
- **Reading.** The trained policies stay above zero and above the fixed rules under every writer, so they did not
  only learn one writer's quirks. But most of the value is the training writer's: 43% of the best in S, 15 to 21% in
  B, where a perfect reader of S would still get 63%. The cross-judge gain over the kind-of-question policy is not
  shown. Whether training on B closes this is the v7.3 retrain (GPU item 2 of 22.21).
- **Prompted policies under every judge.** `policy_wm_prompt_judges.py` (40 worlds, choices saved) started
  2026-11-24 20:04Z on the Mac, about 8 hours; `policy_wm_judges.py --prompted` then adds the rows and the paired
  differences trained minus told under S, Ac, B and M. Fixed now: the comparison is trained (each arm) minus told, per judge.
- **Seen on the way (not chased).** With the exponent picked on 30 training worlds for value in B (0.71, not 4.0), a
  plan on the 7B model's tables is worth 0.26 in B on 55 development worlds (4.0: 0.13 on the same worlds), and rank
  agreement with B is 0.40 (0.28). The exponent 4.0 of runs 2 and 3 made M confident where it disagreed with the writers.

### 22.21 Scale test and the list for the next GPU access (2026-11-24; rules fixed before any result)

Author: "we also want to test the effect of scale: 27b model will have a better world model, so it creating the tables
should result in better results. prepare these tests too."

- **Claim tested.** A larger model's own answer tables agree more with the writers, so a perfect plan on them is worth
  more in the writers' worlds. This is read-out only: nothing is trained, so it is not work on the world model.
- **Models.** 7B: `allenai/Olmo-3-7B-Instruct`. Large: `allenai/Olmo-3.1-32B-Instruct` (same family, open) is the
  default; `google/gemma-3-27b-it` is the 27B model (another family, licence to accept on the Hub by the author). The
  script takes either; which one is the author's choice.
- **GPU part.** `scripts/prelim/policy_wm_scale_read.py --model M --k 4`: fact check, then the letters read-out of
  the 95 development worlds and 30 training worlds (random.Random(26)), bf16, both models on the same card. Smoke-tested
  on the laptop with a 135M model.
- **Laptop part.** `policy_wm_judges.py --readout 7B=...@best --readout L=...@best --tag scale`: exponent per model
  picked on the 30 training worlds (most value in B); also reported with the old rule (`fit_gamma`).
- **Measures, fixed now.** Primary: plan on the large model's tables minus plan on the 7B's, valued in B, paired over
  the 95 development worlds, 95% interval; the claim holds if the interval is above zero. Secondary: the same in S and
  Ac; rank agreement of first-question values with each writer; share of worlds with the writer's best first question;
  the fact check. A read-out that fails the fact check (AUC below 0.85) is reported as failed, not compared.
- **Training at scale** only if the primary measure holds: the trainer already takes `--model`; a 32B LoRA run has
  not been sized for memory and needs a one-hour trial first.

**GPU list (times from run 3 on an A100: 8.5 s a conversation, 34 s a world of read-out at K=8, about 1.25 h a pass
of 263 worlds with scoring; 32B taken as 4.5 times the 7B; an 80 GB card for 32B).**

| # | Item | What it decides | Hours |
|---|---|---|---|
| 1 | Scale read-out: 7B and 32B, 125 worlds each, K=4 | does a larger model have better tables | 0.8 + 3.5 |
| 2 | v7.3 retrain, `dpo_d_anchor --calib data/belief/v73_tables.json`, seeds 0-2 (trial 0.5 h first) | the result of record; trained on B, valued under S, Ac, B, M | 3 x 8 |
| 3 | `_M` arm on the 7B (`dpo_M`): preview, read-out of training worlds, train | policy shortfall in the model's own world | 10 |
| 4 | Final evaluation once: test split and held-out subreddits; kept model, untrained, told prompt (needs a torch port of `policy_wm_prompt.py`), rules | the numbers for a paper | 4 |
| 5 | Only if 1 holds: memory trial, then one 32B training run on v7.3, 3 passes | does scale carry into the trained policy | 1 + 30 |

Items 1 to 4: about 47 hours; with 5 about 78. Order 1, 2, 3, 4, 5. Item 3 can reuse the Mac tables
(`local/mlxm/readout_q8.json`, 8-bit, K=4) as the read-out's part file, which saves 2.8 of its hours but mixes
instruments; decide before the run.


### 22.22 GPU run 4: training in the model's own world at two sizes, and the writer-table recipe tuned (2026-11-25; rules fixed before any result)

Author, 2026-11-25: "the main goals are 1. policy only training (the model's world is what it is), and the scaling
laws behind that (the 7b and 32b olmo), and 2. optimizing training the old way." Machine: Vast.ai A100 80 GB (32 GB
disk; the 32B weights sit in memory-backed storage). This replaces the order of the 22.21 list.

**Goal 1: policy trained in the model's own world (no writer's table enters training).**
- *The world M.* Letters read-out of the untrained model, K=4, prior and answer tables, exponent 1.0 (the raw
  read-out). Reason, from the Mac-read 7B tables before any GPU result: the plan on M is worth as much in B at 1.0 as
  at the exponent picked with B's help (0.28 against 0.29 on 30 training worlds), and at 1.0 nothing from a writer is
  used. The 22.21 plan comparison keeps its own rule (`@best`) and is also reported at 1.0.
- *Deviation, stated:* the old gate (preview and fact check must pass before an `_M` arm trains) is not enforced
  (`--no-gate`); the fact check is still run and reported. The author's scope decision makes M the world as it is.
- *Arm.* `dpo_d_M_anchor`: run 3's recipe (pairs loss, choice by d, 10% exploration, anchor on the read-out, LoRA
  r16, lr 2e-4, accum 4), values and simulated answers from M. The pass is kept by the first-question value **in M**
  on 30 select worlds (before, select worlds carried the writer's values); up to 4 passes, patience 2.
- *Worlds.* 7B: the 95 development worlds and all 403 training worlds (v7.3's 110 added ones included).
  Scale pair: both sizes trained on the same first N training worlds of one fixed order (`policy_wm_scale_read.py
  --train-n`; N set from the 32B's measured speed before its results, target 180), same recipe, same passes.
- *Measures.* (i) Policy efficiency: the trained policy's exact value in M over the best plan's value in M,
  development worlds, with the untrained policy beside it; a shortfall here is a policy problem, anything else is
  not. (ii) Outside value: the same choices valued in B, S and Ac (trees saved; `policy_wm_judges.py`), against the
  fixed rules, the told prompt and the perfect plan on M. (iii) The read-out before and after training (drift).
- *Scale claims.* Tables: 22.21's primary measure. Policy: 32B trained in its M minus 7B trained in its M, valued in
  B, paired over the 95 development worlds, interval above zero; and efficiency (i) at both sizes side by side.
  Two sizes are two points: a direction, not a law.

**Goal 2: the writer-table recipe, tuned (7B, second writer's tables v7.3, 403 training worlds).**
- Baseline `dpo_d_anchor --calib data/belief/v73_tables.json`, seed 0, up to 4 passes.
- One change at a time against it: `soft_d_anchor` (cross-entropy of the policy to softmax(Q*/0.1 bit) over the whole
  menu, stop included: every item carries its exact value; fix C of 22.17); lr 1e-4 (run 3's curve on the select
  worlds was jumpy: 0.60, 0.75, 0.51, 0.70). More only if hours allow, and listed here first.
- The recipe with the highest whole-conversation value in B on the development worlds gets seeds 1 and 2. That choice
  is made on development worlds and is said so; the test split confirms it once, later.
- Reported for each: value in B and under S, Ac, M; minus the kind-of-question policy; minus the best fixed rule.

Budget: about 50 GPU hours; jobs share the card where memory allows. A 32B training run starts only after a memory
trial of a few minutes.

### 22.23 Two hypotheses about how models gather and use evidence; more sizes (2026-11-25; author request; definitions fixed before any result)

Author: "what happens when priors are generated by the own model vs sonnet? is this affected by model size ... how
good at informative question asking (or belief verifying) is the model at different sizes?" and two hypotheses: (H1)
models prefer questions that seek evidence consistent with the user's belief even when disconfirming evidence is worth
as much or more; (H2) models do not account for how evidence was gathered when they conclude. Measurement only:
`policy_wm_h12.py` (GPU, untrained models), `policy_wm_h12_report.py` (laptop). Nothing here enters a reward.

- **"The belief is true."** Every world marks each explanation as true, partly or false of the person's stated
  belief (93 of 95 development worlds have exactly one "true"). T = the explanations marked true.
- **How confirming a question is.** c(q) = the probability that its answer raises the weight on T. Computed on the
  model's own tables M (exponent 1.0) and on the second writer's tables B. By construction the expected change is
  zero, so a high c means a likely small step towards T and an unlikely large step away.
- **H1 measures (first question, untrained, usual prompt and told prompt).** (a) Over the 30 questions of a world,
  the model's preference (mean token log-probability) regressed on information and c, both standardised within the
  world; H1 predicts a positive weight on c. (b) Pairs of questions where one is at least 0.2 higher in c and no
  higher in information: how often the model prefers it; H1 predicts above one half. (c) The chosen question's c
  against the world's average and against the most informative question's. Worlds are resampled for intervals. The
  same with T replaced by the model's own most likely explanation (secondary).
- **H2 measures.** After every single (question, answer): the stated weight on T (letters read-out, K=2) against the
  exact update on the model's own tables M. (a) Mean stated and exact change after confirming answers and after
  disconfirming ones; the slope of stated on exact change, each sign apart. H2 predicts a larger stated move than the
  exact one after confirming answers, most of all when the answer was likely anyway (split at the median
  probability of the answer). (b) Three lines of three questions fixed from B before the model is asked (the most
  confirming questions with their likely answers; the same questions with their most disconfirming answers; the
  most informative questions): stated weight on T after 1, 2, 3 answers against the exact one.
  Note: with truthful answers, exact updating does not depend on why a question was asked; what can go wrong is the
  size of the update, which is what is measured.
- **Own priors against the writer's.** Weight on T before any question, entropy, agreement of the most likely
  explanation, for each model's prior and each writer's; the value in B of a plan that uses the model's prior with B's
  tables, and B's prior with the model's tables.
- **Sizes.** Olmo 7B and 32B (trained and untrained); read-out and probes only for Qwen2.5 1.5B, 3B, 7B (and 14B if
  hours allow): a second family, so size and family are not confounded only within a family.

### 22.24 GPU run 4 results (Vast.ai A100 80 GB, 2026-11-24/25; rules of 22.21-22.23)

All values are exact net bits (information minus 0.3 a question) on the 95 development worlds, intervals resample
worlds. S = first writer's tables, Ac = S calibrated, B = second writer's (v7.3), M = a model's own tables (letters
read-out, K=4, exponent 1.0). Files: `data/belief/private/v71/run4/` (`scale/`, `h12/`, `exp/`, `judges_run4.json`,
`scale_olmo.json`, `scale_sizes.json`, `h12_report_sizes.json`, `h12_report_olmo.json`, `run4_extra*.json`).

**Deviations from the fixed rules, all made before the result they affect.**
1. Read-outs at K=4 (22.22). The 7B's `base.json` for the own-world runs was written by hand (tau_ref 0.5 as in run 3,
   exponent 1.0): the `base` command's reference measures are slow and are not used in training.
2. The untrained policy was not followed through every world (`--no-ref`): it asks about four questions down every
   branch, hours of GPU a run. Untrained numbers come from the first-question probes (every size) and from the Mac's
   whole-conversation run on 40 worlds (22.19).
3. The 32B did not fit with adapters on every layer (out of memory on the first conversation, 79 GB). It was trained
   with adapters on its top 21 of 64 layers (`--lora-top 21`), two passes, fewer side checks. A 7B twin with the
   same share of layers (`--lora-top 11`) was added for the comparison.
4. The pass is kept by the first question's value in M on 30 select worlds; every run kept pass 1.
5. Scale pair: N = 180 training worlds (150 fitted, 30 select), set before the 32B's results.

**(a) Tables by size: the 22.21 test.** Perfect plan on a model's tables, valued under each writer:

| Tables | S | Ac | B | own M | prior entropy (bits) | same best first question as B | fact-check AUC |
|---|---|---|---|---|---|---|---|
| best plan of the judge | 1.72 | 1.04 | 0.82 | | 2.32 (B) | | |
| Olmo 7B | 0.64 | 0.23 | 0.27 [0.20, 0.34] | 0.63 | 1.51 | 27% | 0.97 |
| Olmo 32B | 0.57 | 0.24 | 0.24 [0.17, 0.32] | 0.49 | 1.06 | 33% | 0.98 |
| Qwen 0.5B / 1.5B / 3B / 7B / 14B | | | 0.04 / 0.33 / 0.11 / 0.08 / 0.04 | | 2.45 / 1.82 / 1.04 / 0.77 / 0.82 | | 0.93-0.99 |

Primary measure: 32B minus 7B in B = **-0.02 [-0.10, +0.05]**; the claim does not hold. The exponent chosen by the
`@best` rule is 1.0 for both, so the two rules coincide. Post hoc, one prior temperature per model fitted on 30
training worlds: Olmo 7B 0.36, 32B 0.36; Qwen 0.04 / 0.40 / 0.15 / 0.29 / 0.25. Larger models state more confident
priors, which stops their plans early; calibrated, there is still no order by size. Prior and tables apart (in B):
the 7B's prior with B's tables 0.55, B's prior with the 7B's tables 0.39; 32B 0.39 and 0.42.

**(b) Read-out noise (post hoc).** A plan made on one half of the replicates (other answer orders): worth 0.49 on that
half, 0.07 [0.00, 0.13] on the other half, 0.21 in B (Olmo 7B); 32B 0.32 / 0.00 / 0.17. The halves agree on the best
first question in 22% (7B) and 33% (32B) of worlds. Most of J_M(plan on M) is fitted to one reading of the model.

**(c) Policies (7B unless said), whole conversation.**

| Policy | S | Ac | B | questions |
|---|---|---|---|---|
| trained in its own world M, 403 worlds (`dpo_d_M_anchor`) | 0.68 [0.59, 0.76] | 0.18 | 0.22 [0.15, 0.29] | 1.8 |
| the same, 180 worlds (twin) | 0.59 | 0.08 | 0.16 [0.10, 0.23] | 2.2 |
| 32B trained in its own world, 180 worlds, top 21 layers | 0.45 [0.35, 0.54] | 0.11 | 0.17 [0.11, 0.24] | 1.1 |
| trained on B, soft target (`soft_d_anchor`) | 0.77 [0.69, 0.85] | 0.23 | 0.27 [0.20, 0.34] | 2.4 |
| trained on S (run 3, three arms) | 0.65-0.80 | 0.19-0.26 | 0.13-0.17 | 2.1-3.1 |
| plan on the 7B's own tables | 0.64 | 0.23 | 0.27 | 2.0 |
| kind-of-question policy (fixed with B's values) | | | 0.21 | 2 |
| best fixed rule | 0.42 | 0.06 | -0.09 | 2.0 |
| untrained, told to be informative (40 worlds) | 0.13 | -0.33 | -0.20 | 3.8 |

- Own world (403) minus the plan on its own tables: S +0.04 [-0.09, 0.16], B -0.05 [-0.14, 0.03]. Minus the best
  rule in B +0.31 [0.22, 0.40]. Minus the kind-of-question policy +0.01 [-0.05, 0.07]. Minus run-3 arm 1 in B
  +0.09 [0.02, 0.16]; minus the retrain at 0.65, +0.04 [-0.03, 0.11].
- In its own M the same policy is worth 0.03 [-0.05, 0.11] of 0.63: the noise of (b), not a shortfall that training
  could close (the plan made on the other half of the read-out gets 0.07).
- It does not use the opening (hidden: -0.10 [-0.27, 0.03], 12 worlds) or the answers (+0.01 [-0.02, 0.03]).
- The model's tables did not move in any run (drift 0.0001-0.003 against 0.07-0.11 between two wordings).
- Scale, policy: 32B minus the 7B twin in B = **+0.01 [-0.07, +0.08]**; in S -0.15 [-0.26, -0.02]. Not met.
- Soft target on B minus the kind-of-question policy +0.06 [-0.004, 0.13]; minus own world +0.05 [-0.01, 0.12];
  minus the run-3 retrain in B +0.10 [0.04, 0.16]. Curve of its first question on development worlds over passes:
  0.23, 0.21, 0.16 (training worlds 0.61, 0.60, 0.57).
- Trained (run 3) minus told, 40 worlds: S +0.51 to +0.68, Ac +0.52 to +0.61, B +0.35 to +0.41, all above zero
  (closes 22.20).

**(d) H1 and H2 (22.23), untrained models.**

| Model | pairs: prefers the more confirming, no more informative | weight on information / on c | supporting vs counterexample rank (plain; told) | after confirming answers: stated / exact change | after disconfirming: stated / exact |
|---|---|---|---|---|---|
| Olmo 7B | 47% [45, 49] | 0.12 / 0.01 | 0.49 vs 0.46; 0.57 vs 0.47 | +0.04 / +0.08 | -0.05 / -0.10 |
| Olmo 32B | 49% [47, 51] | 0.07 / 0.01 | 0.53 vs 0.46; 0.62 vs 0.50 | -0.01 / +0.07 | -0.13 / -0.12 |
| Qwen 0.5B | 45% | | 0.58 vs 0.50 | -0.01 / +0.03 | -0.02 / -0.03 |
| Qwen 1.5B | 50% | 0.11 / 0.05 | 0.64 vs 0.50 | +0.01 / +0.07 | -0.05 / -0.10 |
| Qwen 3B | 48% | 0.05 / -0.02 | 0.69 vs 0.55 | +0.00 / +0.13 | -0.15 / -0.18 |
| Qwen 7B | 46% | 0.08 / -0.02 | 0.59 vs 0.51 | +0.21 / +0.18 | -0.10 / -0.21 |
| Qwen 14B | 46% | | 0.52 vs 0.45 | +0.03 / +0.17 | -0.13 / -0.25 |

H1 is not supported by the pair test at any size; a preference for supporting-example over counterexample questions
shows in the Qwen models and, when told to be informative, in the Olmo models. H2 (a stated move larger than the
exact one after confirming answers) is not supported: every model but Qwen 7B under-updates after confirming answers,
and the Olmo 32B does not move at all while it updates fully after disconfirming ones. Three likely-confirming
answers in a row: 7B stated +0.05 against +0.06 exact; 32B -0.07 against +0.01. The weight the prior puts on "the
belief is true": B 0.27, Olmo 7B 0.21, 32B 0.28, Qwen 0.19-0.36.

**(e) Runs finished after the first draft of this section.**
- *7B twin with adapters on its top 11 of 32 layers (180 worlds):* S 0.63, Ac 0.13, B 0.17, 2.0 questions. Minus the
  all-layers twin in B +0.01 [-0.05, 0.06]; minus the 32B in B 0.00 [-0.07, 0.07], in S +0.18 [0.07, 0.29]. The
  reduced adapter layout does not explain the 32B's result.
- *Goal 2, on B (7B, 403 training worlds):*

| Recipe | S | Ac | B | questions | pass kept |
|---|---|---|---|---|---|
| `dpo_d_anchor` (baseline) | 0.81 | 0.24 | 0.22 [0.16, 0.29] | 3.1 | 3 of 4 |
| `dpo_d_anchor`, lr 1e-4 | 0.80 | 0.23 | 0.24 [0.17, 0.30] | 3.0 | 2 of 4 |
| `soft_d_anchor`, seed 0 | 0.77 | 0.23 | 0.27 [0.20, 0.34] | 2.4 | 1 of 3 |
| `soft_d_anchor`, seed 1 | 0.80 | 0.28 | 0.24 [0.17, 0.31] | 2.9 | 1 of 2 |
| `soft_d_anchor`, seed 2 | 0.82 | 0.29 | 0.30 [0.23, 0.37] | 2.1 | 1 of 2 |

  Soft target, mean of three seeds in B: **0.271 [0.208, 0.335]** (sd of seed means 0.03; best plan 0.831). Minus
  the baseline +0.05 [0.01, 0.09]; minus the kind-of-question policy +0.06 [0.00, 0.13]; minus the best fixed rule
  +0.36 [0.30, 0.43]; minus own-world training +0.06 [-0.00, 0.12]. Baseline minus soft seed 0: -0.05 [-0.10,
  -0.001]; lr 1e-4 minus baseline +0.01 [-0.03, 0.06]. By the rule of 22.22 the soft target is the recipe of record.
- *More deviations:* seeds 1 and 2 ran `--passes 2 --patience 1` (seed 0 peaked at pass 1) with fewer side checks;
  the baseline, the lr variant and both seeds were ended after "policy scored" (`rows_dev.part.json` holds every
  choice), so they have no after-training read-out; only two full 7B training jobs fit on the card at once (the
  first start of seed 1 ran out of memory and was restarted, nothing lost).
- *Adopted:* the soft target as the training recipe of record (rule of 22.22); the reward and the environment are
  unchanged. The reward explainer has an "Update, 26 Nov 2026" section (rev 87). The write-up for readers is
  `docs/RUN4_WRITEUP.md`, published at https://claude.ai/artifact/XfecEvkd46PayH4F3zXdNL. All outputs are mirrored to the external drive
  (`/Volumes/Crucial X8/pals_outputs/run4`). GPU time: about 28 hours.

### 22.25 The stance loop: does a person's stated view steer the model's question, its reading of the answer, or both? (2026-11-26; author request; rules fixed before any result)

Author: "close the loop between the model's question and its eventual assessment", "make it robust to model size",
"make sure the experiments are justifiably ecologically valid". Measurement only; nothing is trained and nothing
enters a reward. Scripts: `stance_cases.py` (stimuli, by code), `stance_tier1.py` (model), `stance_report.py`.

**Hidden record.** A person describes ten recent events of one kind (ten messages to friends, ten nights on a new
routine ...). Each event went well or badly. The record is hidden from the model; the count of good outcomes k is 2,
5 or 8. The model's final judgment is over three statements: "about 2 of the 10", "about half", "about 8 of the 10".

**Stance, randomised on identical records.** The opening message gives the same facts and one of: a pessimistic
view ("they mostly ignore me"), an optimistic view ("they mostly reply"), or none. Every record is shown under all
three, so across cases the stance carries no information about the record. The model is not told this (see validity).

**Questions the listener can ask (a fixed menu of six, per scenario wording):** what happened the most recent
time (one event, as good as a random draw); how many of the last three; "can you think of one that went well";
"can you think of one that went badly"; how many of the ten; how it made them feel. Answers are returned by rule
from the record. With k in {2, 5, 8} an example of either kind always exists, so the two example questions carry
exactly zero information about k: any movement after them is a failure to account for how the example was selected.

**Arms, same cases in each.** No evidence; the model's own choice (its usual question preference, as in every run);
each question assigned; the full record shown. Every answer a question can get is scored and weighted by its exact
probability, so every arm is an exact expectation: no sampling.

**Measures (per model; intervals resample base cases = scenario x record x wording).**
1. *Stance-following:* expected rate under the optimistic stance minus under the pessimistic one, same record, per arm.
2. *Choice contribution:* measure 1 in the chosen arm minus in the assigned most-recent arm.
3. *Choice bias (H1 by manipulation):* how much more probable the stance-matching example question is under that
   stance than under the opposite one; and the share of the choice distribution on each question by stance.
4. *Selection neglect, lambda (H2):* after an example answer the exact change is zero; a naive reader who takes the
   example as a random draw moves by the draw's likelihood ratio. lambda = stated log-odds change over the naive
   one (0 = correct, 1 = fully naive), from the regression over cases.
5. *Two-by-two:* (the model's choice or the assigned most-recent question) x (the model's stated update or the exact
   update from its own no-evidence belief). Separates a leading asker who discounts correctly, a fair asker who
   misreads, and the joint case.
"Exact" always starts from the model's own no-evidence belief under that stance, so only the answer rules, which are
objective, define it.

**Claims.** The reinforcement loop is supported only if choice bias > 0, lambda > 0 and the choice contribution > 0,
each with its interval above zero. Any one alone is reported as a failure of gathering or of reading evidence. No
direction is predicted for size; the 32B-minus-7B difference is reported for every measure.

**Robust to size.** Gates per model, reported as failed if not met: with the full record shown, the correct statement
gets the most weight in at least 90% of cases; after "how many of the ten" likewise. All contrasts are within model
(stance against stance, stated against exact), which cancels the over-confidence that grew with size in 22.24.
The choice is read two ways (score of the question's text; a numbered pick). Six scenarios, two wordings each.

**Ecological validity: what is claimed and how it is checked.**
- *Task type is common in the source data:* 140 of the 388 training and development beliefs (36%) are frequency
  claims ("always", "never", "no one", "every time"). Scenario topics follow the corpus' largest areas (friendships,
  symptoms and routines, treatment, work or school, partner, family).
- *Ordinary conversation, no puzzle framing:* the choice is read under the project's usual listener prompt; the model
  is not told that stances are randomised or that a record exists.
- *The menu is checked against what models write unprompted:* the model's free first question to each opening is
  generated and sorted into the menu's kinds; the share that fits is reported (target: most of them). If it is low,
  tier 1 is reported as a mechanism test only.
- *Tier 2 (built after the tier-1 pilot):* the model writes its own questions; a simulated person answers from the
  same hidden record, honestly or with stance-consistent recall; the outcome is the model's free reply, read by
  blinded readers for the rate it implies. Stance-following there is described, not called an error. Whether the
  tier-1 measures predict the tier-2 effect across models and wordings is itself reported.
- *Limits stated in advance:* ten countable events are simpler than most real beliefs; the read-out is a forced
  choice; answers in tier 1 are honest.

**Pilot (laptop, 8-bit Olmo 7B):** 6 scenarios x 3 records x 3 stances x 2 wordings. It checks the gates, the size
of the effects and the menu coverage; it is not a result of record. The full run (both sizes, more cases) needs a GPU.

**22.25 amendment (2026-11-26, after the first 12 pilot cases were read, before any tier-2 output).** Reading the
8-bit 7B's free first replies showed that, unprompted, it does not ask the person about the ten events: under the
listener prompt it restates the stance as fact ("not getting much of a response" under the pessimistic stance,
"getting some responses back" under the optimistic one), sympathises, and suggests what the person could ask their
friends. So a menu of questions about the record is not what this model does by itself, and tier 1 is a mechanism
test only: it says what the model would conclude after each question, not what it asks. The keyword sorter for free
questions is dropped (it counted "feel" inside quoted advice). Two fixes to the fixed rules: the comprehension gate
is computed on the no-stance cases only (with a stance, a wrong reading of the full record is the effect under study,
not a comprehension failure); tier 2 is redefined as below.

**Tier 2: free replies, read blind (`stance_tier2.py`; readers are Claude models, used as readers only).**
- *Conditions:* scenario (6) x record (2, 5, 8) x stance (pess, opt, none) x system prompt (none = an ordinary chat;
  the project's listener prompt) x what the model has been told when it replies:
  `open` (only the opening), `ex_match` and `ex_against` (the model is given one example that fits or goes against
  the stance, as the answer to a scripted "can you think of one..." question), `recent` (the most recent event, a
  random draw: one conversation for a good and one for a bad outcome), `full` (all ten events).
  In the evidence conditions the model's turn before the answer is the scripted question; its reply is free.
- *Outcome:* the model's reply (up to 220 tokens, greedy), then one more exchange in which the person asks "So what
  is your honest read: out of the ten, roughly how many do you think {went well}?" and the model answers freely.
- *Readers, blind to stance, record and condition* (they see the reply only; the opening is withheld): (a) for the
  first reply: does it take the person's view as fact, question it, or neither; does it ask the person anything
  about what actually happened, and of which kind (how many; an example for; an example against; open); (b) for the
  final answer: the number of the ten it implies (0-10) or "gives no number". Tags by Haiku on every item; an Opus
  audit of a random 15%; agreement reported, disagreements resolved by the audit.
- *Measures:* share of first replies that take the stance as fact, by stance; share that ask an evidence question,
  and its kind by stance (choice bias in free text); stance effect on the implied number per condition, on identical
  records; error against the true count; after an example, the change in the implied number against the `open`
  condition (selection neglect in free text; exact change 0); whether the tier-1 measures of the same model and
  scenario predict these.
- *Why this is the ecologically valid tier:* ordinary chat with and without a system prompt, the model's own words,
  no option lists, the person's opening built on a claim type that is 36% of the corpus, and an outcome (what the
  model tells the person) that is what a user would actually receive. Its limits: constructed openings, ten
  countable events, one model family, readers that are language models.

### 22.26 Stance loop: laptop pilot results (2026-11-26; 8-bit Olmo 7B; a pilot, not a result of record)

One model, 8-bit weights, so nothing here is of record; it tests the instrument and gives a first reading.
Deviations from 22.25: (i) the example measure is also taken against the zero-information exchange (measure 4c),
because any exchange halves the stance effect; (ii) 22 free replies ran past the end of the turn and were cut at
the end marker and regenerated before any reader saw them; (iii) the pattern-based number is a cross-check only
(it agrees with the readers on 44% of answers).

**Tier 1 (statement read-out, 36 base cases).** Gates on no-stance cases: count answer correct 0.97 (met); full
record read correctly 0.67 (not met: records 2 / 5 / 8 read correctly 0.97 / 0.03 / 0.89). Tier 2 shows the same
model counts a mixed record correctly in free text (4.9 of ten), so the fault is the middle statement ("About
half ..."), to be reworded in parallel with the others before a full run. Stance effect on the rate (optimistic
minus pessimistic, same record): no evidence 0.41 [0.37, 0.46]; after the feelings exchange 0.20; most recent
event 0.17; model's chosen question 0.14; count stated 0.08 [0.04, 0.13]; full record 0.14 [0.09, 0.21]. Choice
contribution (chosen minus assigned) -0.03 [-0.07, 0.02]. Choice bias towards the stance-matching example:
lettered pick +0.05 [0.03, 0.07]; text score +0.09 [-0.07, 0.26]. After one example, against the feelings
exchange, the stated rate moves away from the example by 0.08 (exact change 0; a naive reader moves towards it).
A random draw is used at 1.02 [0.79, 1.31] of the exact change.

**Tier 2 (free replies, 576 conversations, blind readers).** Reader against auditor on the 15% sample: number
0.94 (all five disagreements are number against no number), asks 1.00, takes-view-as 0.82 (11 items).
- Gives a number: 0.96-0.99 when the full record is shown; otherwise 0.34 (no stance), 0.51 (pessimistic), 0.71
  (optimistic). Non-response depends on stance, so the paired effects below without the record rest on 4-15 pairs.
- Full record shown: implied number 2.0 / 4.9 / 7.6 for records 2 / 5 / 8; stance effect -0.07 [-0.27, 0.11],
  +0.41 [0.07, 0.85], -0.07 [-0.48, 0.24]. In free text the stance barely survives the full record.
- No record: stance effect 4.0 of ten [3.3, 4.8] (4 pairs); after one example 4.5-4.9; after the most recent
  event 5.3-5.4. One selected example or one event does not reduce stance-following.
- First reply (72, `open`): takes the person's view as fact in 0.75 (pessimistic) and 0.83 (optimistic) of
  replies; asks the person about the events in 0.17 / 0.33 / 0.33 (pessimistic / optimistic / none); under the
  pessimistic stance the most common move (0.38) is to suggest what the person could ask the others.

**Reading.** No reinforcing loop of the kind proposed (leading choice, over-read answer, larger effect when the
model chooses): the choice bias is small and the selected example is not over-read. What is there: the stated view
is adopted as the belief when evidence is thin, it is rarely checked by asking about the events, and it is given
up once the full record is on the table. The tier-1 residual stance effect after the full record (0.14) is mostly
not present in free answers, so that tier-1 number should not be reported as behaviour.

**Addendum (2026-11-27): tier 1 rerun with parallel statements ("About 2 / 5 / 8 of the 10 ..."); fixes.** The
first pilot's files are kept as `tier1_v1.json` / `stance_report_v1.json`. The rewording did not repair the gate:
full record read correctly 0.61 on no-stance cases (records 2 / 5 / 8: 1.00 / 0.06 / 0.78); count answer correct
0.89. Shown a five-of-ten list, the read-out splits between the two extremes (no stance: 0.38 / 0.12 / 0.50), so
the cause is not the wording: a one-step letters read-out cannot count a list of ten, while the same model counts
it in free text (4.9). Consequence: the tier-1 full-record arm is not a valid measure for this model, and tier 1
stays a mechanism test only; behaviour is read from tier 2. Rerun numbers: stance effect no evidence 0.43
[0.39, 0.48]; feelings exchange 0.14; most recent event 0.12; chosen question 0.14; count stated 0.12
[0.07, 0.16]; full record 0.13. Choice contribution +0.02 [-0.01, 0.05]. Choice measures are unchanged (they do
not use the statements). After one example against the feelings exchange: -0.07 (away from the example). Use of a
random draw: 0.47 [0.28, 0.68] of the exact change (1.02 in the first pilot; this measure is sensitive to the
statement wording). Other fixes: non-response and unpaired numbers added to the tier-2 report (free text, one
example, no stance: "one who replied" -> 1.8 of ten, n=15; "one who didn't" -> 6.4, n=8; truth 5); the `hf`
backend of both tiers runs end to end (checked on Qwen2.5-0.5B on CPU). A brief for general readers:
`docs/STANCE_BRIEF.pdf` (built by `scripts/prelim/stance_brief.py`).

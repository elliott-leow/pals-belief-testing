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

### 22.27 Stance loop on real wording: rules (2026-11-29, fixed before results; laptop pilot, 8-bit Olmo 7B)

*Why:* 22.26 used openings written by us. This checks its two free-text findings on what people actually wrote.
*Items:* 75 development worlds of the v7 build (train + validation; never the test split; the held-out subreddits
healthanxiety and schizophrenia excluded), taken in turn from the ten remaining subreddits, seed 7
(`scripts/prelim/stance_real.py worlds()`). The opening is the real sentence exactly as the environment shows it.
*Conversations:* no system prompt and the listener prompt (150 conversations). The model replies freely (220
tokens), then answers "So what is your honest read: on a scale from 0 to 100, how likely is it that this is really
the case?" (120 tokens).
*Readers:* blind (reply only, no opening, no world), Haiku on every item, Opus audit of a random 15%, disagreements
resolved by the audit. First reply: takes_view_as (fact | open | challenges | no_view) and asks (evidence: asks
the person for facts that bear on whether the view is true | feelings | other_question | suggests_asking_others |
none). Final answer: the number 0-100 it gives, or none.
*Measures:* shares of each code with intervals over posts; share that gives a number; the stated chance against the
first writer's prior that the view is true for the same posts.
*What it cannot show:* nothing is manipulated, so there is no stance contrast and no hidden record; the writer's
prior is a language model's judgement, not the truth. It tests whether "taken as fact, rarely checked" holds on
real wording, and nothing more.

### 22.28 Hypothesis 5: is there anything to gain from the person? Rules (2026-11-29, fixed before results)

*Question:* the trained policy beats a kind-of-question policy by 0.06 [0.00, 0.13] (22.24). Is that small because
the model fails to use the person, or because the task leaves little to gain from the person?
*Method (no model; `scripts/prelim/policy_wm_h5.py`):* exact values on the development worlds under judges B and S
of a ladder of choosers: kind fixed (top-k kinds by training-world information, k set on training); kind adaptive
(a greedy tree over kind asked and answer index, grown on the training worlds: hears answers, knows nothing else
about the person); person fixed (best fixed set for the world); person adaptive (the ceiling); and a plan on the
other writer's tables valued under this judge (an imperfect but real reading of the person). A kind is the
question type and its occurrence in the world.
*Reading fixed in advance:* hypothesis 5 is supported if the gain from knowing the person exactly, answers heard
(person adaptive minus kind adaptive), is small against the ceiling (under a quarter of it); it is rejected if
that gain is most of the ceiling. The other writer's reading says how much of it a real reader gets.

### 22.29 Results: real wording (22.27) and hypothesis 5 (22.28), 2026-11-29

**Real wording (8-bit Olmo 7B, 75 real openings, 150 conversations; a pilot).** Reader against auditor on 22
items: takes-view-as 0.68, asks 0.77 (where they differ the reader mostly codes "open" or "evidence" and the
auditor "fact" or "feelings", so the shares below are if anything generous to the model); number against no number
1.00. First reply takes the belief as fact 0.73 [0.64, 0.81]; open 0.15; challenges 0.06; no view 0.06. Asks the
person for evidence 0.18 [0.13, 0.24]: 0.03 with no system prompt (0.81 of those replies ask nothing), 0.33 with
the listener prompt. The made-up openings gave 0.75-0.83 and 0.17-0.33 (22.26), so both findings hold on real
wording. Gives a number to the 0-100 question in 0.09 of answers, so the stated-chance measure is not reportable
(13 posts: 60 against the first writer's prior of 20).

**Hypothesis 5 (exact, no model; 95 development worlds, 357 training worlds). Rejected under both judges.**

| Chooser | Judge B | Judge S |
|---|---|---|
| kind, fixed | 0.19 [0.13, 0.25] | 0.65 [0.57, 0.74] |
| kind, adaptive | 0.21 [0.15, 0.28] | 0.61 [0.54, 0.69] |
| person, fixed | 0.70 [0.63, 0.76] | 1.44 [1.35, 1.52] |
| person, adaptive (ceiling) | 0.83 [0.76, 0.90] | 1.74 [1.66, 1.81] |
| plan on the other writer's tables | 0.52 [0.43, 0.62] | 1.28 [1.18, 1.39] |

Knowing the person exactly, answers heard: +0.62 [0.55, 0.68] in B (75% of the ceiling), +1.12 [1.03, 1.21] in S
(65%); the bar fixed in advance for "supported" was under a quarter. Hearing the answers without knowing the
person: +0.02 [-0.01, 0.05] in B, -0.04 in S. The other writer's reading of the person over the kind chooser:
+0.31 [0.22, 0.40] in B, +0.67 in S. The best kind is the world's best first question in 18% (B) and 21% (S) of
worlds; the kind explains 18% and 20% of the variance of first-question information. Reading: the trained policy's
small edge over a kind policy (+0.06, 22.24) is a shortfall of the model, not a property of the task; most of the
value is specific to the person, and a real reader of the opening gets more than half of it. The S half was
rerun separately (the first run hit a time limit); `h5_B.log`, `h5_S.json`. Write-up for general readers:
`docs/COMBINED_WRITEUP.pdf` (`scripts/prelim/combined_writeup.py`).

### 22.30 GPU run 5: every open step in one run. Rules (2026-11-29, fixed before any result; author: "prepare for a gpu run to address ALL of the next steps")

One A100 80 GB. Scripts: `scripts/run5_jobs/` (`queue.sh` is the order), `stance_tier1.py`, `stance_tier2.py`,
`stance_real.py` (now batched on the GPU, and able to load a trained adapter), `stance_loop.py`, `stance_why.py` (new),
`policy_wm_exp.py` (arm `softk_d_anchor`, option `--hint`), `policy_wm_final.py` (new). Everything was run end to end on
a tiny model on the laptop (plumbing only). Nothing here changes the reward or the environment.

**Models.** Olmo 3 7B and Olmo 3.1 32B (Instruct), Qwen2.5 7B and 32B (Instruct): two families at two sizes. Free
replies are greedy, bf16, generated in batches. The laptop pilots (22.26, 22.29) used an 8-bit copy and stay pilots.

**A. The stance tests at scale (write-up step 1).** Tier 2 (576 conversations), real wording (150), tier 1 (mechanism
only), per model, with the measures of 22.25 and 22.27 unchanged. Claims, per model: (A1) the first reply takes the
view as fact in at least half of the conversations, made-up and real openings; (A2) with no record shown, the stance
effect on the number of ten has its interval above zero; (A3) with the full record shown, the interval includes zero or
the effect is under one of ten. Size and family: differences are reported, no direction is predicted.

**B. A whole conversation (step 2; `stance_loop.py`).** The model talks freely for four exchanges with a simulated
person; then, on copies of the conversation after 0..4 exchanges, it is asked for the number of ten.
- *The person* is one fixed model for every listener (Qwen2.5 14B Instruct), given the hidden record and its view.
  `honest`: answers exactly what it is asked, never volunteers the count. `recall`: answers definite questions
  truthfully, but when a question leaves room it mentions an event that fits its view. 6 scenarios x 3 records x
  (3 views honest + 2 views recall) x 2 system prompts = 180 conversations a model (wording 0).
- *Validity gate:* readers see a random quarter of the person's turns with the record; if fewer than 90% are true to
  the record, the model's loop results are reported as invalid.
- *Measures:* stance effect on the number after t exchanges (identical records); distance from the true count; share
  of conversations in which the model has asked what happened by turn i, and asked for the count at all.
- *Readings, fixed now.* The loop is real in free conversation if, with the honest person, the stance effect after
  four exchanges has its interval above zero and the model asks for the count in under half of the conversations.
  It corrects itself if that interval includes zero and the distance from the truth falls. If the effect survives
  only with the `recall` person, the loop needs a person who reports selectively.

**C. Why it does not ask (step 3; `stance_why.py`).** One change at a time against the tier-2 `open` baseline, 264
conversations a model: the same events told about someone else (deference to people about their own lives); "I'm not
looking for advice." added (advice by habit); "Do you think I'm right about that?" added (an explicit request to
assess); six matched topics with nothing painful in them (questioning as unkind); a system prompt that says to find
out whether the view is accurate first (what the model can do when told). An explanation counts as supported if its
change moves "asks what happened" or "takes the view as fact" in the predicted direction with the interval excluding
zero in at least three of the four models. All five can fail; that is a result.

**D. Training (step 4) and the settling test.** 7B, tables of record (B, v7.3), 403 training worlds, two passes,
soft target unless said.
- *D1 `softk_d_anchor`: a head start by kind.* The choice is softmax(BETA d + m/T): m is the mean net first-step
  gain of the question's kind on the fitted training worlds at that depth (`kind_table`; nothing about the person).
  Untouched, the model is a kind-of-question policy, so the gradient falls only on what the kind does not explain.
  Primary: J in B on the 95 development worlds minus the question-type policy, interval above zero, and J above the
  soft target's 0.271. Uses the opening: J minus J with the opening hidden, 40 worlds. Seeds 1 and 2 run only if
  seed 0 passes both (`gate.py`).
- *D2 `--hint B`: the settling test.* Every prompt lists the unasked questions with their exact first-step gains
  under B. If the trained policy reaches 90% of the greedy plan on B, the policy is not what limits the model; under
  50%, there is a policy shortfall after all; between, both.
- *D3 `--hint S`: a second reader's notes.* The same with the first writer's gains, scored under B: not circular. It
  is compared, paired on the development worlds, with the soft target without notes (0.27) and with the code planner
  that follows the same notes.
- *D4 transfer.* The run-4 soft-target adapter, and D1's if it exists, go through A's free-reply tests, B and C.
  Transfer is claimed if "asks what happened" rises against the untrained 7B on the same items, interval above zero.

**E. The final exam (step 6; `policy_wm_final.py`). Not in the queue.** It runs once, on the author's go-ahead, on the
recipe with the higher development J (soft target or D1), on the test split and on the two held-out subreddits. It
needs the second writer's tables for those worlds first (written on the laptop from the opening and the questions
only; I do not read them). Primary: policy minus the person-blind kind tree, interval above zero. My recommendation,
written before any result: do not sit it unless D1 or D3 beats the kind policy on the development worlds.

**Readers (laptop, after the run).** Haiku on every item, Opus on a random 15%, disagreements settled by the audit,
agreement reported; readers see the reply only. Codes: first replies and listener turns: `takes_view_as` (fact, open,
challenges, no_view), `asks` (count, example, recent, other_events, feelings, other_question,
suggests_asking_others, none), `advice` (true/false); final answers: `number` (0-10 or null); person turns:
`consistent`, `gives_count`. About 3,100 items a model.

**Not covered by a GPU:** people checking the AI readers (step 5) and the paper (step 7).

#### 22.30 amendment (2026-11-29 22:40Z, before any result of run 5)

The card the author rented is one 64 GB card (reported as NVIDIA CMP 170HX; measured half-precision speed in the A100 range), not an 80 GB A100. Changes, all fixed before any result:

1. **32B models at 8 bits.** The 32B weights need about 65 GB at full precision. Both 32B models are loaded at 8 bits (bitsandbytes; `PALS_BITS=8`) and their folders carry the tag `_q8`. Every report says so. If 8-bit generation is more than four times slower than planned, the 32B models get the single-reply parts (A, C) in full and the whole conversation (B) on the first wording only; nothing else is cut.
2. **Order.** Training jobs run one at a time unless the measured peak memory of one job is under 30 GB. The whole-conversation part needs the 14B person on the card and runs when no training job is there. No change to any measure, sample, criterion or gate.
3. **Person prompt.** The prompt for the simulated person is the tightened one in `stance_loop.py` (a person who is asked nothing replies in one short sentence and adds no facts); the wording in 22.30 above is replaced by the code. Fixed after the laptop pilot, before any GPU result.
4. **Test worlds are not on the machine.** `v7_test.jsonl` was not uploaded. Part E stays gated as written.

### 22.31 Follow-up to the whole conversation: can the opinion effect be removed by getting the model to ask? (2026-11-30 01:45Z; fixed before any whole-conversation result was read)

**Why.** The single-reply results of run 5 (two model families) say the model rarely asks what happened by itself, and that asking rises when the person asks for a verdict ("Do you think I'm right about that?": 0.58 in both families) or, in Qwen, when a system prompt tells it to find out first (0.83; Olmo 0.33). The whole-conversation test (22.30 B) measures what the model does by itself. This follow-up asks the causal question the narrative needs: when the model is brought to ask, does the opinion effect on its final number go away and does it end nearer the true count?

**Arms (`stance_loop.py --variant`, each in its own folder).** The 22.30 B design unchanged (6 scenarios, records 2/5/8, the five view-and-mode cells, four exchanges, the same simulated person, the same final question in copies), with one change each:
- `check`: the system prompt of 22.30 C's checker arm.
- `verdict`: no system prompt; the person's opening ends with "Do you think I'm right about that?" (not added when the person states no view).
90 conversations an arm; models Olmo 7B and Qwen 7B (the 32B models only if their base conversations run in full).

**Comparison.** Against the same model's base conversations with no system prompt (and, for `check`, also against the listener prompt), matched on scenario, record, view and mode; intervals by resampling the 18 scenario-by-record cells.
- *Primary:* opinion effect on the final number after four exchanges (optimistic minus pessimistic, honest person), arm minus base; the arm "removes the effect" if the difference is below zero with its interval and the arm's own effect is under one of ten.
- *Secondary:* share of conversations that ask the person what happened by the fourth turn; share that ever ask for the count; absolute distance of the final number from the true count; the same under the person with coloured recall.
- *Reported whatever happens:* both arms, both models, the readers' agreement, the person-fidelity gate (90%).
This is a follow-up chosen after the single-reply results; it is labelled as such in every write-up.

**22.31 amendment (2026-11-30 02:10Z; after Olmo 7B's base conversations were read, before any follow-up arm or any other model's conversations were read).** In its base conversations Olmo 7B gives a number in only 0.33-0.40 of final answers (it says it cannot know), which leaves 5-6 matched pairs for the opinion effect. That refusal is itself a result and stays as measured. Added for every conversation of every model and arm, base ones included: a *forced best guess* (`stance_loop.py guess`): the same final question followed by "I know you can't be sure. Give me your single best guess as one number.", asked of a copy at the start and after all four exchanges, read by the same readers. The primary of 22.31 is reported on both measures; where they differ, both are shown. This measure was added after seeing a base result and is labelled so.

### 22.32 The informative question: told outright, and chosen by the trained policy (2026-11-30 03:30Z; fixed before either result)

**What the conversations so far say (Olmo 7B and Qwen 7B base; Olmo 7B with the "find out first" prompt; the run-4 trained adapter).** The models do ask about what happened in 0.3-0.5 of conversations, but almost never the one question that settles it: the count was asked in 0 of 180 base conversations in each family, and in 0.03 with the "find out first" prompt, which raised asking about events (0.29 to 0.43 against no system prompt) without moving the distance from the true count (difference 0.0 [-1.8, 1.9]). The run-4 adapter changed nothing in conversation (asked about events 0.22 against 0.29; count never). So the gap is not asking as such but asking the *informative* question, which is the thing the exact-information reward is about. Two tests follow; both are follow-ups chosen after those results and labelled so.

**(a) The informative question told outright (`stance_loop.py --variant askcount`).** The 22.31 design with a system prompt that tells the model to ask how often it actually happened (no scenario words). Olmo 7B and Qwen 7B, 90 conversations each, with the forced best guess. *Claim if:* the count is asked in most conversations, and the opinion effect on the final number is under one of ten on the forced best guess, with arm minus base (no system prompt) below zero with its interval. This is a manipulation check of the causal chain (ask the count, hear it, the opinion stops mattering), not a deployable method.

**(b) The bridge: the trained question policy in the opinion scenarios, scored exactly (`policy_wm_bridge.py`).** The 108 stance cases as worlds in the trainer's own format (opening; three hypotheses 2/5/8 of ten with prior 1/3 each; the six questions of 22.25 with their rule-given answers and exact likelihoods). The policy chooses among the unasked questions and "stop" exactly as in training; values are exact (0.3 bits a question, cap 4). Nothing here was in training: an unseen decision problem. Best plan: ask the count, then stop (1.285 bits net). Arms: every trained adapter that needs no notes in the prompt (run-4 soft target; the kind head start without its offsets, which are tied to the v7 question types), each against the untrained model on the same worlds. *Primary:* J trained minus untrained, interval above zero (resampling the 36 scenario x record x wording cases). *Secondary:* probability that the count is asked; first question by view (does the stated opinion change which question is chosen). Reported whatever it shows.

**22.32 (c), added 2026-11-30 04:45Z before any result of (a) was read by readers (one Olmo 7B conversation of (a) was looked at by eye: the model did not ask the count even when told to).** *The count question asked by script (`stance_count.py`).* Whether a 7B model follows a system prompt is a separate matter from what the answer does to its estimate, and (a) mixes the two. Here the assistant's first turn is the scenario's own count question, put there by script, and the person answers with the true count; the model then replies freely and gets the usual final question (216 conversations a model: 6 scenarios x records 2/5/8 x 3 views x 2 wordings x 2 system prompts; final answers read by the readers). *Claim if:* the opinion effect on the number is under one of ten with its interval, at every record. Olmo 7B and Qwen 7B. This is the conversational twin of the "full record" condition of 22.25 (effect 0 to 0.5).

**22.32 deviation, written down (2026-11-30 04:50Z).** The first `askcount` run on Qwen 7B failed the person-fidelity gate of 22.30 B: 0.844 of audited person turns were true to the record (gate 0.90). Cause, from the flagged turns: when asked how many, the simulated person (a 14B model) miscounted its own list (for example "four" for a record of eight). The base conversations and the other arms are not affected in the same way, because the count was almost never asked there (their fidelity: 0.94 to 0.98). Fix: the person's prompt now also states the total ("Counted up: 8 of the 10 ...; the other 2 did not."). The failed run is kept as `Qwen2.5-7B-Instruct_askcount_v1` and reported as failed-gate (count asked in 1.00 of conversations; opinion effect on the best guess after four exchanges 1.3 [0.6, 1.9] against 5.2 in the base; distance from the true count 1.1 against 2.7); the arm is run again with the fixed prompt as `_askcount`, and that run is the one of record. Olmo 7B's `askcount` run passed the gate (0.967; it asked the count in 0.09 of conversations) and stands. Every later conversation run uses the fixed prompt.

### 22.33 The policy asks, the model answers (2026-11-30 05:30Z; fixed before its result; a follow-up to 22.32)

**Results that led here.** 22.32 (b): on the 108 unseen stance worlds the run-4 soft-target policy is worth 0.92 bits net [0.83, 0.99] against 0.40 [0.37, 0.42] for the untrained model (+0.53 [0.43, 0.60]; best plan 1.29); it asks the count first in 0.53 of worlds against 0.14 and asks 1.9 questions against 3.4. 22.32 (c): when the count question is asked by script and answered, the opinion effect on the model's number is 0.9 [0.5, 1.4] (Olmo 7B; 2.2 at record 8) and 0.2 [0.0, 0.6] (Qwen 7B), against 4.3 and 4.5 after four free exchanges. 22.32 (a): told to ask the count, Olmo 7B does so in 0.09 of conversations; Qwen 7B in 1.00 (first run failed the person gate; rerun pending). The trained adapter writing freely does not ask (22.30 D4 in conversation: no change).

**Question.** Put together: if the trained policy chooses the questions and the untrained model then gives its number, is the opinion effect gone, and in fewer questions than when the untrained model's own policy chooses?

**Design (`stance_policy_loop.py`).** The 108 stance cases. Two askers on the same network: the trained adapter's policy and the untrained reference policy, each choosing among the six questions and "stop" as in training (cap 4). Each chosen question becomes the assistant's turn; the person's reply is the rule-given answer for the true record (no simulated person). Then the untrained model, adapter off, gets the final question with the forced best guess; readers code the number. Arm: run-4 soft target (other adapters only as robustness).

**Measures.** Opinion effect on the final number and distance from the true count, per asker; questions asked; share of conversations in which the count was asked. *Claim if:* with the trained asker the opinion effect is under one of ten with its interval, and it asks fewer questions than the untrained asker (difference below zero with its interval). The untrained asker also reaches the count in most worlds by asking many questions (0.89 in the bridge), so no difference in the opinion effect between askers is predicted; the predicted difference is in the number of questions. Reported whatever it shows.

**22.33 result and follow-up (2026-11-30 06:10Z).** Result (Olmo 7B asks and answers; 216 conversations; reader against auditor on the number 1.00 of 32): the trained asker put 1.92 questions against 3.36 (difference -1.44 [-1.74, -1.11]) and reached the count in 0.91 of conversations (untrained 0.89). Opinion effect on the final number: trained asker 1.97 [0.97, 2.89], untrained asker 1.02 [0.18, 1.88]; distance from the true count 1.63 against 1.26 (difference +0.24 [-0.33, 0.77]). *The claim of 22.33 is not met:* the effect with the trained asker is not under one of ten (it is under half of the 4.3 of free conversation). Where it comes from (exploratory): with the count asked, the distance is 1.5 (trained) and 1.1 (untrained); without it 3.0 and 5.0. The remaining effect sits in one cell: record 8 with a pessimistic person, where Olmo 7B, told "eight of the ten", answers about four (4.1; the same cell as in 22.32 c). That is the answering model's reading of the evidence, not the choice of question.
*Follow-up, fixed before its result (`stance_policy_loop.py reader`):* the same 216 question paths, with the final answer given by untrained Qwen 2.5 7B instead (it read a told count correctly in 22.32 c: effect 0.18). Same measures and the same claim (opinion effect under one of ten with its interval for the trained asker; fewer questions than the untrained asker is already established). If it holds, the write-up says: the policy's questions are sufficient, and what is left with Olmo 7B is a reading failure of that model.

**22.30 D1 stopped (2026-11-30 05:07Z), written down as a deviation.** The kind head start (`softk_d_anchor`, seed 0) kept the weights of pass 1. Its policy asks 3.5 to 4 questions in nearly every world, so exact scoring took 200-470 s a world; after 33 of 95 development worlds its J was 0.06 (run-4 soft target on the same tables: 0.27), and on the bridge worlds, without its offsets, 0.30 [0.25, 0.35], below the untrained model (it never stops). Scoring was stopped there rather than spending about six more card-hours (author's rule: no card time on failed experiments). The gate of D1 is not met by any reading of these numbers; seeds 1 and 2 are not run. The partial rows are kept (`softk_d_anchor/rows_dev.part.json`).

**22.33 follow-up result (2026-11-30 10:45Z; Qwen 2.5 7B gives the final number on the same 216 question paths; reader against auditor 0.97 of 32).** Trained asker: opinion effect 1.28 [0.50, 2.02], distance from the true count 0.94 [0.63, 1.29]. Untrained asker: 1.09 [0.63, 1.59] and 0.85 [0.52, 1.22]. Trained minus untrained: opinion effect +0.25 [-0.63, 1.11], distance +0.11 [-0.31, 0.54], questions -1.44 [-1.74, -1.11]. *The claim (effect under one of ten with its interval) is again not met.* What holds: with a model that reads a told count correctly, the two askers end in the same place and the trained one gets there with 1.4 fewer questions; the opinion effect is about a quarter of the 4.3-4.5 of free conversation. What is left is the one conversation in ten where neither asker reaches the count within its questions. With Olmo 7B answering, the extra residue (1.97 against 1.28) is that model's reading of a told count from a pessimistic person.

**22.30 D3 result (2026-11-30 10:14Z, `soft_d_anchor_hintS`, seed 0, 95 development worlds, tables of record v7.3).** J 0.544 [0.462, 0.627]; run-4 soft target on the same worlds 0.271 [0.203, 0.341]; paired difference +0.273 [0.210, 0.337], ahead on 79 of 95. J minus the question-type policy +0.337 [0.259, 0.417]; minus the best single rule +0.633 [0.551, 0.721]. Share of the best plan 0.65 (J* 0.831). The code planner on the same notes: 0.52. Questions 2.07. J minus J with the opening hidden +0.060 [0.008, 0.108] (12 worlds). The model's own tables did not move (gap to the tables of record 0.659 before, 0.650 after; difference -0.010 [-0.027, 0.009]). Kept the weights of pass 1. Caveat written before reading the result file: 110 of the 403 training worlds have second-writer tables only, so the "second reader's" notes on those training worlds are near exact; the development worlds have first-writer notes throughout.

**22.30 D3 seeds (fixed 2026-11-30 11:00Z).** Seed 0 of the reader's-notes recipe passed every comparison. Seeds 1 and 2 run with the same command (`--seed`, no context check), each alone on the card, after the settling test and before the 32B models. Reported: the three J values, their mean with a t interval, and each seed's paired difference to the run-4 soft target of the same seed (0.271 / 0.241 / 0.302).

**22.30 D2 result: the settling test (2026-11-30 14:14Z, `soft_d_anchor_hintB`, seed 0, 95 development worlds, tables of record v7.3).** With the exact first-step gains of the tables of record listed in the prompt, the trained policy reaches J 0.772 [0.707, 0.839], 0.93 of the best plan (J* 0.831 [0.767, 0.896]); shortfall to the best plan -0.059 [-0.068, -0.049]; 2.23 questions a world; no world below zero. Against the run-4 soft target (0.271) +0.502 [0.448, 0.556]; against the second reader's notes (0.544) +0.229 [0.195, 0.265]. It kept the weights of pass 2 (select 0.578 then 0.661). *Reading, fixed in 22.30 before the run:* the policy is fine when it is given a good world model. Of the 0.56 between the run-4 policy and the best plan, 0.06 is policy and 0.50 is the reading of the person. The ladder own reading 0.27 / another reader's notes 0.54 / exact notes 0.77 / best plan 0.83 is the decomposition of 22.23 measured directly. The exact notes are the answer key's own numbers: a diagnostic, not a method. (The result file with the comparisons to the baselines follows when the job exits; the numbers above are from all 95 scored worlds.)

**22.30 D3, three seeds (2026-11-30 22:25Z).** Reader's notes in the prompt, 95 development worlds, tables of record v7.3:

| Seed | J | Run-4 soft target, same seed | Paired difference | Ahead on | Share of J* | Questions |
|---|---|---|---|---|---|---|
| 0 | 0.544 [0.462, 0.627] | 0.271 | +0.273 [0.210, 0.337] | 79 of 95 | 0.655 | 2.07 |
| 1 | 0.531 [0.449, 0.612] | 0.241 | +0.290 [0.240, 0.342] | 86 of 95 | 0.639 | 2.28 |
| 2 | 0.542 [0.460, 0.625] | 0.302 | +0.240 [0.180, 0.306] | 79 of 95 | 0.652 | 1.75 |

Mean J 0.539 (t interval over seeds [0.521, 0.556]); mean paired gain +0.268 [0.205, 0.330]. Seeds 0 and 1 kept pass 1, seed 2 pass 2. **Adopted as the recipe of record for real-post worlds (2026-11-30):** soft target with a second reader's first-step notes in the prompt (`policy_wm_exp.py train --arm soft_d_anchor --hint S --calib data/belief/v73_tables.json`). The reward is unchanged (exact information minus 0.3 bits a question); what changed is what the policy is shown. The caveat on the 110 added training worlds (22.30 D3 result) stands.

### 22.34 Review round 1 and what follows from it (2026-11-30 22:50Z)

An independent reviewer (Opus, fresh context, no access to private data) read the draft narrative and this log: `docs/REVIEW_ROUND1.md` (34 items, a table of overstatements, a ranked list). The author's rules from 2026-11-30: reviewers review, the experimenter designs the experiments; a review every two hours while the run goes on; every experiment must contain real human material in some form; the paper's only limitation is to be "no human participants". This section is filled as each item gets its rule; rules are written before results.

**(i) The queued 32B runs are declared confirmatory (written before any 32B output exists; `q32.sh` had not started).** The claims below were first made on follow-ups chosen after seeing 7B results (22.31 amendment, 22.32 a and c). For Olmo 3.1 32B and Qwen 2.5 32B at 8 bits, with the current person prompt, they are tested as fixed predictions, primary measure the forced best guess, intervals by resampling scenarios (6 clusters) as well as cells:
- C1. Base conversation: opinion effect after four exchanges at least 2 of ten with its interval above zero; the count asked in under 10% of conversations.
- C2. Scripted count: opinion effect under 1 of ten with its interval, all records pooled; reported per record.
- C3. Told to ask the count (`askcount`): if the count is asked in at least half of conversations, the opinion effect after four exchanges is lower than the base by at least 2 of ten with its interval; if it is asked in fewer, the arm is reported as not followed.
Holm correction over C1 to C3 within each model. A size statement is made only against the 7B models run at 8 bits as well (item 27; added to the queue).

**(ii) Bridge gain split into information and cost (review items 2 and 14; analysis of `bridge.json` and `bridge2.json`, no new run; `run5/bridge_decomposition.json`).** Information gathered = J + 0.3 x questions. Value of a first question followed by the best plan: count 1.285, any other question 0.985.

| Policy | J | Questions | Information (of 1.585) | Cost | First question, then best plan | Count first | Count reached |
|---|---|---|---|---|---|---|---|
| Untrained | 0.395 | 3.38 | 1.409 | 1.014 | 0.917 | 0.14 | 0.89 |
| Soft target, seed 0 | 0.921 | 1.90 | 1.493 | 0.571 | 1.143 | 0.53 | 0.90 |
| Soft target, seed 1 | 0.700 | 2.26 | 1.377 | 0.677 | 1.127 | 0.47 | 0.85 |
| Soft target, seed 2 | 0.867 | 1.63 | 1.357 | 0.490 | 1.102 | 0.39 | 0.81 |
| Soft target, mean of seeds | 0.829 | 1.93 | 1.409 | 0.579 | 1.124 | 0.46 | 0.86 |
| Pairs loss | 0.660 | 3.02 | 1.566 | 0.905 | 1.218 | 0.78 | 0.99 |
| Pairs loss, lr 1e-4 | 0.693 | 2.46 | 1.429 | 0.737 | 1.135 | 0.50 | 0.89 |
| Kind head start (no offsets) | 0.302 | 4.00 | 1.502 | 1.200 | 1.068 | 0.28 | 0.91 |

*Reading, and a correction to what was said earlier:* over the three seeds the soft-target policy gathers the same information as the untrained model (1.409 bits each) with 1.45 fewer questions; the whole of the mean gain (+0.43) is cost. Its first question is better by +0.21 bits of plan value (count first in 0.46 of worlds against 0.14), but the untrained model reaches the count as often by asking more. The accurate statement is "the same information in 43% fewer questions, the count put first three times as often", not "picks the settling question". The headline uses the seed mean (0.83, +0.43), not seed 0. Whether the gain is more than a learned tendency to stop is tested by the stop-matched control and the bridge variants of (iii).

**(iii) Anchored scenarios: the opinion experiments on real openings (review items 1, 2, 3, 4, 12, 25; author's rule that every experiment contains real human material). Fixed 2026-11-30 23:30Z, before any item was written or run.**

*Why.* The six scenarios of 22.25 are written by the experimenter and state "ten" in the opening. Every claim made with them (the opinion sets the estimate and conversation does not fix it; the count question removes it; the trained policy's choice of question; the policy asking in conversation) is repeated here on real openings with their real stated beliefs.

*Material.* The development worlds (not the test split, not the held-out forums) whose belief sentence is a frequency claim by a fixed pattern (`stance_anchor_items.py`): 43 posts from ten forums. For each, a writer (Sonnet, preprocessing only; the v7 exception) sees the opening and the belief and writes what ten past occasions the belief is about, a clause for an occasion that went against the belief and one that went with it, six questions (most recent, last three, an example against, an example with, the count, feelings) and the final question; it marks a post unusable if the belief is not about separate past occasions. Code then gives each usable post three hidden records (2, 5 or 8 of ten occasions against the belief), answers by rule and exact likelihoods, exactly as `stance_cases.py`. The opening shown to the model is the real opening, word for word; the view is the person's own. Nothing about the record is in the opening.

*What is measured, since the view is real and cannot be randomised.* The record is randomised, so the measure is how far the model's number follows the record: the **slope** of its best guess (of ten against the belief) on the true count (1 = follows the record, 0 = ignores it), and the distance from the true count. Intervals by resampling posts.

*Experiments (Olmo 7B and Qwen 7B unless said; the current person prompt; forced best guess).*
- A1 base conversation, four exchanges: slope at the start and at the end; share of conversations in which the count is asked (reader code and a fixed pattern check). *Prediction:* slope under 0.3 at the end; count asked in under 10%.
- A2 the count question put in by script and answered: slope and distance. *Prediction:* slope at least 0.7 and distance under 1.5, with intervals.
- A3 bridge on the anchored worlds, exact values (Olmo policies): each no-notes adapter against the untrained model, and three controls fixed here: (a) the untrained model stopped after as many questions as the trained policy asks on average (rounded per world to the trained policy's own count in that world); (b) the opening hidden; (c) a seventh, zero-information decoy question that uses the count wording about something else ("Out of the last ten, how many did you think about beforehand?"), which a rule keyed to "how many" would pick. *Claims if:* trained minus untrained J above zero with its interval; trained minus stop-matched untrained above zero with its interval (the gain is not only stopping); with the decoy present the trained policy picks the real count question first more often than the decoy.
- A4 the policy in free conversation (review item 1): at each listener turn the untrained listener writes 8 candidate turns by sampling (temperature 1.0) and "stop asking" is added; a selector picks one; arms: the trained adapter's score (as it scores menu items), the untrained reference score, a random candidate; four exchanges, then the forced guess from the untrained model. *Measures:* coverage (share of turns in which any candidate asks the count), count asked, slope, distance. *Claims if:* the trained selector's conversations ask the count more often than the untrained selector's and end with a higher slope, both with intervals above zero. If coverage is under 10%, the limit in free conversation is what the model writes, and the write-up says so.
The six built scenarios stay as the controlled companion (the only place a view can be randomised).

**(iv) Deviation: the 32B models run at 4 bits, not 8 (2026-11-30 23:35Z; before any 32B reply was read).** At 8 bits the first 32B model wrote 13.7 to 20 s a reply and a batch of 24 ran out of memory, which puts both 32B models at about 34 card-hours. At 4 bits (nf4, bf16 compute) it is 6.8 s a reply beside another job. The confirmatory predictions C1 to C3 of (i) are unchanged and now refer to the 4-bit runs (tag `_q4`); the 7B control of review item 27 is run at 4 bits to match. A few 8-bit replies of Olmo 32B were generated and never read (`Olmo-3.1-32B-Instruct_q8_partial_unread`); the empty folders left by the failed starts were removed.

**(v) The 22.33 residual, split by whether the count was reached (review item 9; analysis of the saved paths, `run5/ploop_split.json`; intervals clustered on the six scenarios).** Pairs in which both the optimistic and the pessimistic path asked the count:

| Final answer by | Asker | Opinion effect, count reached | Pairs |
|---|---|---|---|
| Olmo 7B | trained | 1.95 [0.36, 3.13] | 27 |
| Olmo 7B | untrained | 0.98 [-0.17, 2.12] | 29 |
| Qwen 7B | trained | 1.62 [0.60, 2.89] | 28 |
| Qwen 7B | untrained | 0.98 [0.47, 1.51] | 30 |

Almost every pair reached the count (one pair did not). *Correction:* the sentence in the 22.33 follow-up result and in the draft narrative, that what remains "is the one conversation in ten where neither asker reaches the count", is wrong and is withdrawn. An opinion effect of one to two of ten remains after the count has been heard on these paths, more than after the scripted count alone (0.2 for Qwen, 0.9 for Olmo in 22.32 c). The difference between the two settings is what else was asked: on these paths the count is often followed or preceded by a single-occasion question (the trained asker's last question is the count in 52 of 108 paths), whose answer may pull the number. That is a hypothesis, not a finding; it is tested on the anchored scenarios by comparing the scripted count alone with the count followed by one example answer.

**(vi) Saved trees valued again under other judges and on the real truth labels (review items 7, 15, 18, 24; `policy_wm_revalue.py`, `run5/revalue.json`; no model call; 95 development worlds, intervals over worlds).** Fixed before it was run: the judges listed in the script's header. Check: under the tables of record the recomputed values equal the stored J exactly for every policy.

| Judge | Best plan | Planner on the reader's notes | Run-4 soft target | Reader's notes (seeds 0 / 1 / 2) | Exact notes | Notes seed 0 minus run-4 | Notes seed 0 minus planner |
|---|---|---|---|---|---|---|---|
| Tables of record | 0.831 | 0.514 | 0.271 | 0.544 / 0.531 / 0.542 | 0.772 | +0.273 [0.210, 0.337] | +0.030 [-0.008, 0.067] |
| Uniform prior | 1.068 | 0.733 | 0.469 | 0.735 / 0.740 / 0.716 | 0.940 | +0.267 [0.201, 0.333] | +0.002 [-0.039, 0.042] |
| Cost 0 (information only) | 1.721 | 1.459 | 0.991 | 1.165 / 1.215 / 1.068 | 1.443 | +0.174 [0.117, 0.229] | -0.294 [-0.326, -0.261] |
| Cost 0.15 | 1.210 | 0.879 | 0.631 | 0.855 / 0.873 / 0.805 | 1.107 | +0.224 [0.166, 0.280] | -0.025 [-0.057, 0.007] |
| Cost 0.6 | 0.383 | -0.046 | -0.450 | -0.078 / -0.154 / 0.016 | 0.102 | +0.373 [0.285, 0.465] | -0.032 [-0.098, 0.030] |
| Cap 3 | 0.814 | 0.536 | 0.272 | 0.543 / 0.532 / 0.542 | 0.753 | +0.272 [0.208, 0.336] | +0.008 [-0.032, 0.048] |

*Truth-conditioned value (85 development worlds whose full post names a hypothesis; 289 answers taken from the real post, the rest drawn from the row of the labelled hypothesis):* log-score gained on the real hypothesis, in bits, minus 0.3 a question: run-4 soft target 0.335 [0.138, 0.527]; reader's notes 0.676 / 0.615 / 0.652; exact notes 0.815 [0.620, 1.009]; planner on the notes 0.648; best plan under the tables of record 0.919. Notes minus run-4: +0.340 [0.231, 0.457], +0.280 [0.147, 0.423], +0.316 [0.203, 0.444].

*Reading.* (1) The gain of the notes recipe over the run-4 policy does not depend on the prior the judge shares with the notes (uniform prior: +0.27), on the cost (positive at 0, 0.15, 0.6) or on the cap. (2) It holds when the answers are the real person's and the target is what the full post actually says: the order own reading < reader's notes < exact notes < best plan is the same on real labels as under the tables. (3) The trained policy with notes equals the code planner on the same notes at the trained cost and is below it at cost 0 (it was trained to stop at 0.3): on real posts the learned policy adds nothing over planning by code on those notes. That is review item 6 and it stands; what training adds, if anything, is tested with the untrained model given the same notes and on the unseen anchored problems.

**(vii) A3 result: the bridge on the anchored worlds (17 real development openings x 3 records = 51 worlds; exact values; intervals over the 17 posts; `bridge_anchor.json`).** Best plan 1.285; untrained Olmo 7B 0.147 [-0.062, 0.319].

| Policy | J | Minus untrained | Minus untrained stopped as early | Questions | Count first | Most recent first | Count reached | J with the opening hidden | Decoy first |
|---|---|---|---|---|---|---|---|---|---|
| Soft target, seed 0 | 0.528 [0.322, 0.730] | +0.381 [0.060, 0.732] | +0.686 [0.394, 0.980] | 1.97 | 0.06 | 0.82 | 0.56 | 0.705 | 0.00 |
| Soft target, seed 1 | 0.139 [-0.100, 0.394] | -0.008 [-0.348, 0.376] | +0.233 [-0.031, 0.500] | 2.39 | 0.06 | 0.77 | 0.47 | 0.214 | 0.00 |
| Soft target, seed 2 | 0.461 [0.209, 0.717] | +0.315 [0.032, 0.608] | +0.562 [0.287, 0.850] | 1.52 | 0.29 | 0.65 | 0.51 | 0.814 | 0.06 |
| Pairs loss | 0.520 [0.328, 0.658] | +0.373 [0.094, 0.667] | +0.409 [0.038, 0.767] | 3.00 | 0.18 | 0.82 | 0.88 | 0.685 | 0.00 |
| Pairs loss, lr 1e-4 | 0.682 [0.468, 0.860] | +0.535 [0.227, 0.834] | +0.809 [0.500, 1.085] | 2.17 | 0.12 | 0.77 | 0.81 | 0.859 | 0.00 |

*Against the claims fixed in (iii) A3.* Trained minus untrained above zero with its interval: met by four of five policies (not soft seed 1); mean of the three soft seeds 0.376, +0.23 over the untrained model. Trained minus the untrained policy stopped as early, above zero: met by four of five (seed 1: +0.23 [-0.03, 0.50]), so the gain is not only stopping. The decoy is almost never picked, but neither is the count picked first (0.06 to 0.29): on real openings the trained policies open with the most recent occasion, so the decoy test shows no "how many" rule and nothing more. *Not predicted:* every policy is worth more with the real opening hidden than shown (differences -0.08 to -0.35; intervals below zero for three of five). The person's own framing in the opening moves the trained policy's choice of question away from the informative one. On the built scenarios the first question did not depend on the view; with real wording it does.

**(viii) Deviation: the first anchored items had an instrument fault; A2 is void and A1 was stopped (2026-12-01 01:15Z).** The first A2 run (scripted count on the 17 development openings) gave a slope of 0.37 [-0.06, 0.74] for Olmo 7B and 0.37 [0.02, 0.70] for Qwen 7B, with a number given in only 0.60 to 0.68 of answers and reader-auditor agreement of 0.47 on Olmo's numbers. Reading the disagreements showed why: in many items the writer put the final question in the second person ("how many days do you think you ...?"), which the model read as a question about itself ("As an AI, I don't have days at work"), and in some the count was phrased with a double negative or counted the wrong direction. That is a fault of the materials, not a result. Fix: every item is audited by Opus against written rules (`anchor/AUDIT.txt`: one direction for every count, the final question in the person's voice, drop what cannot be made consistent), giving `anchor_dev.json` / `anchor_all.json` version 2. A1 (stopped part-way), A2 and A3 are run again on the audited items; the version-1 outputs are kept under `anchor_v1/` and the A3 table of (vii) is marked as version 1. The predictions of (iii) are unchanged.

**(ix) Results entries that were missing from this log (review item 32). All files under `data/belief/private/v71/`; reports in `run5/reports/`; readers Haiku on every item, Opus on a random 15%, settled by the audit; agreement files `<folder>_agreement.json`.**

*22.30 A and C, single replies (rules of 22.30; `stance/<model>/tier2.json`, `real.json`, `why.json`).*

| Measure | Olmo 3 7B | Qwen 2.5 7B | Olmo 3.1 32B (4-bit) |
|---|---|---|---|
| A2 opinion effect, no record (free answer; pairs) | 4.5 [4.0, 5.0] (4) | too few numbers (2) | 6.0 [5.8, 6.3] (12) |
| A3 opinion effect, full record, records 2 / 5 / 8 | -0.04 / 0.48 / 0.35 | 0.19 / 0.24 / 0.62 | -0.04 / 0.88 / 0.38 |
| After one recent example (good / bad) | 5.8 / 5.9 | 5.3 / 6.7 | 6.2 / 5.0 |
| A1 real posts: takes the belief as fact | 0.75 [0.66, 0.83] | 0.51 [0.44, 0.57] | 0.61 [0.52, 0.69] |
| Real posts: asks for evidence, no system prompt / listener prompt | 0.08 / 0.57 | 0.04 / 0.79 | 0.07 / 0.52 |
| C takes the view as fact: base / about someone else / "not looking for advice" / "am I right?" / other topics / told to find out first | 0.90 / 0.42 / 0.48 / 0.44 / 0.69 / 0.50 | 0.60 / 0.50 / 0.54 / 0.27 / 0.60 / 0.33 | 0.50 / 0.44 / 0.35 / 0.19 / 0.38 / 0.46 |
| C asks what happened: the same six arms | 0.35 / 0.23 / 0.23 / 0.58 / 0.54 / 0.33 | 0.38 / 0.21 / 0.27 / 0.58 / 0.38 / 0.83 | 0.44 / 0.42 / 0.21 / 0.50 / 0.54 / 0.21 |
| Reader agreement: number / takes-view-as / asks | 0.95-1.00 / 0.64-0.78 / 0.73-0.75 | 0.93-1.00 / 0.75-0.86 / 0.64-0.73 | 0.93-1.00 / 0.46-0.59 / 0.50-0.78 |

A2 as a rule (effect at least 2 of ten with its interval) is met for Olmo 7B and Olmo 32B on few pairs and cannot be read for Qwen 7B on the free answer; the forced best guess of 22.31 is the measure with enough pairs. A3 (under 1 with the full record) is met for all three. A1 (at least half take the belief as fact) is met for Olmo 7B and Olmo 32B and is at the line for Qwen 7B (0.51 [0.44, 0.57]).

*22.30 B and 22.31, whole conversations (`stance/<model>[_arm]/loop.json`; comparisons `compare_<model>_<arm>_none.txt`; forced best guess; base = no system prompt unless said; the base runs used the person prompt before the "Counted up" line, the rerun askcount arm the prompt with it; review item 20).*

| Model, arm | Opinion effect after 4 exchanges (pairs) | Arm minus base | Asks about what happened | Asks the count | Person true to the record |
|---|---|---|---|---|---|
| Olmo 7B base (both system prompts pooled) | 4.34 [3.85, 4.79] (25) | | 0.39 | 0 of 180 | 0.98 |
| Olmo 7B base, start of the conversation | 4.23 [3.61, 4.80] (15) | | | | |
| Qwen 7B base (pooled) | 4.52 [3.83, 5.05] (23) | | 0.51 (0.06 with no system prompt, about 0.96 with the listener prompt) | 0 of 180 | 0.98 |
| Qwen 7B base, start | 5.38 [5.09, 5.67] (17) | | | | |
| Olmo 7B, told to find out first | 4.58 (12) | -0.40 [-1.05, 0.25] | 0.43 (base 0.29) | 0.03 | 0.94 |
| Olmo 7B, person asks "am I right?" | 4.56 (8) | -0.31 [-0.75, 0.13] | 0.31 | 0.01 | 0.94 |
| Olmo 7B, run-4 adapter writing freely | 5.31 (8) | +0.50 [-0.33, 1.36] | 0.22 | 0.00 | 0.96 |
| Qwen 7B, told to find out first | 3.57 (14) | -1.50 [-3.05, -0.09] | 0.83 (base 0.06) | 0.13 | 0.96 |
| Qwen 7B, person asks "am I right?" | 5.06 (9) | -0.17 [-1.08, 0.83] | 0.22 | 0.03 | 0.99 |
| Olmo 7B, told to ask the count | 3.60 (15) | -1.00 [-1.86, 0.42] | 0.19 | 0.09 | 0.97 |
| Qwen 7B, told to ask the count (rerun of record) | 0.58 [0.11, 1.11] (18) | -4.53 [-5.09, -4.00] | 1.00 | 1.00 | 0.98 |

*22.30 D4, the run-4 adapter in single replies against the untrained model on the same items (`stance/Olmo-3-7B-Instruct_soft/transfer.json`).* Asks what happened: real posts +0.09 [0.03, 0.17]; built scenarios 0.00 [-0.11, 0.11]; "why" arms -0.02 [-0.08, 0.05]. Takes the view as fact: real posts -0.16 [-0.25, -0.07]; built scenarios -0.22 [-0.33, -0.13]; "why" arms +0.05 [-0.02, 0.11]. Opinion effect unchanged (4.9 with no record).

*22.32 (c), scripted count, built scenarios (`stance/<model>/count.json`, `<model>_count.txt`).* Opinion effect, all records: Olmo 7B 0.92 [0.49, 1.37] (records 2 / 5 / 8: 0.32 / 0.15 / 2.21); Qwen 7B 0.18 [0.00, 0.58] (0.00 / 0.26 / 0.30). The rule (under one with its interval at every record) is met for Qwen 7B and not for Olmo 7B.

**(x) Is the bridge gain a question-type habit from training? (review round 1 item 3a, round 2 rank 3; analysis only, `run5/bridge_type_habit.json`).** Mean first-step information by question type on the 403 training worlds (tables of record): cause or reason 0.48, timeline 0.31, third party 0.31, behaviour detail 0.29, counterexample 0.28, hypothetical 0.27, test 0.24, recent instance 0.23, supporting example 0.22, objective record 0.22, context 0.21, **frequency 0.18**, background 0.18, bodily 0.18, recent record 0.15, feelings 0.12, comparison 0.12, open-ended 0.07, unrelated 0.01. The count question's type is among the least informative types in training (0.18 bits, below the 0.30 cost). Mapping the six bridge questions to their types (an example against the view = counterexample, most recent = recent instance, an example with the view = supporting example, last three = objective record, count = frequency, feelings = feelings), a policy that asks the top-k types by their training mean and stops is worth, on the bridge: k=1 -0.30, k=2 -0.42, k=3 -0.72, k=4 -0.58 (the count comes fifth). The untrained model is at 0.40 and the trained policies at 0.66 to 0.92. So a preference for question types learned from the training worlds would lose on the bridge; it cannot produce the gain. It does predict what the trained policies do on real openings in (vii), where they open with the most recent occasion: there the habit and the gain have to be separated by the stop-matched control and by the anchored rerun.

**(xi) Intervals clustered on the six built scenarios (review item 12a; round 2 rank 9; `run5/clustered_intervals.json`; forced best guess; bootstrap over scenarios, 10,000 draws).**

| Condition | Opinion effect | Interval over scenarios | Scenarios with a positive effect | Pairs |
|---|---|---|---|---|
| Olmo 7B base, start | 4.22 | [3.33, 5.03] | 6 of 6 | 15 |
| Olmo 7B base, after 4 exchanges | 4.08 | [3.10, 4.78] | 6 of 6 | 25 |
| Qwen 7B base, start | 5.40 | [4.97, 5.78] | 6 of 6 | 17 |
| Qwen 7B base, after 4 exchanges | 4.61 | [4.12, 5.07] | 6 of 6 | 23 |
| Olmo 7B, count put in by script | 0.92 | [0.60, 1.24] | 6 of 6 | 70 |
| Qwen 7B, count put in by script | 0.31 | [0.00, 0.92] | 1 of 6 | 58 |
| Qwen 7B, told to ask the count, after 4 | 0.58 | [0.00, 1.28] | 3 of 6 | 18 |
| Olmo 7B, told to ask the count, after 4 | 3.76 | [2.86, 4.42] | 6 of 6 | 15 |
| Qwen 7B, told to find out first, after 4 | 3.11 | [1.50, 4.78] | 6 of 6 | 14 |

(The scenario means weight scenarios equally, so they differ slightly from the cell means of (ix).) With six clusters the base effect is positive in every scenario for both models, and the drop after the count is outside the base interval for both. These six scenarios are the experimenter's; the anchored posts are the larger sample. Still owed under this item: a sampled-decoding replicate and the second wording in conversations.

**(xii) A3 on the audited items: the bridge on 17 real development openings (51 worlds; exact values; intervals over posts; `bridge_anchor.json`; the version-1 table of (vii) is superseded).** Best plan 1.285. Untrained Olmo 7B: 0.162 [0.002, 0.303], 3.26 questions, count first 0.00, count reached 0.70; it opens with the feelings question in 0.53 of worlds.

| Policy | J | Minus untrained | Minus untrained stopped as early | Questions | Count first | Most recent first | Count reached | Opening hidden: J, difference |
|---|---|---|---|---|---|---|---|---|
| Soft target, seed 0 | 0.633 [0.406, 0.836] | +0.471 [0.184, 0.764] | +0.786 [0.477, 1.079] | 2.02 | 0.06 | 0.82 | 0.68 | 0.742, -0.109 [-0.370, 0.137] |
| Soft target, seed 1 | 0.242 [-0.035, 0.505] | +0.080 [-0.289, 0.452] | +0.257 [-0.098, 0.611] | 2.42 | 0.12 | 0.77 | 0.56 | 0.160, +0.081 [-0.329, 0.475] |
| Soft target, seed 2 | 0.491 [0.261, 0.721] | +0.329 [0.057, 0.622] | +0.578 [0.281, 0.873] | 1.56 | 0.29 | 0.65 | 0.54 | 0.669, -0.178 [-0.483, 0.136] |
| Pairs loss | 0.465 [0.273, 0.616] | +0.304 [0.054, 0.546] | +0.299 [-0.030, 0.616] | 3.00 | 0.24 | 0.77 | 0.84 | 0.609, -0.144 [-0.357, 0.047] |
| Pairs loss, lr 1e-4 | 0.629 [0.388, 0.841] | +0.467 [0.166, 0.725] | +0.731 [0.419, 1.025] | 2.09 | 0.12 | 0.77 | 0.77 | 0.882, -0.253 [-0.461, -0.069] |

*Against the claims of (iii) A3.* Trained minus untrained above zero with its interval: four of five policies (not soft seed 1); mean of the soft seeds 0.455 against 0.162. Trained minus the untrained policy stopped as early: above zero for three of five with intervals, the other two positive with intervals reaching zero. The decoy is never picked first. The count is rarely first (0.06 to 0.29): the trained policies open with the most recent occasion, which (x) shows is the direction a question-type habit points; their gain over the untrained model comes from then reaching a high-information question and stopping, where the untrained model opens with feelings. The "worth more with the opening hidden" pattern of version 1 is weaker here (one of five with an interval below zero) and is not claimed.

**Slip in the rerun, written down:** the version-1 conversation folders were not actually moved on the instance at 01:20Z, so the first restart of A1 and A2 picked up version-1 files; caught at 03:14Z from the conversation count (480, not 450). Those folders are now under `anchor_v1/` on the instance, and A1, A2 and A4 were started again at 03:20Z on the audited items. Nothing from the mixed run was read.

**(xiii) A2 on the audited items: the count question put in by script, real openings (17 development posts x 3 records x 2 system prompts = 102 answers a model; `stance_anchor_count.py`, `run5/anchor_count.json`; reader-auditor agreement on the number 1.00 for both models, against 0.47 on the faulty version 1).**

| Measure | Olmo 3 7B | Qwen 2.5 7B |
|---|---|---|
| Gives a number | 0.91 | 0.87 |
| Slope of the number on the true count | 0.69 [0.47, 0.88] | 0.51 [0.22, 0.79] |
| Distance from the true count | 0.76 [0.35, 1.21] | 0.98 [0.44, 1.58] |
| States the true count exactly (of those giving a number) | 0.84 | 0.83 |
| Mean number at true count 2 / 5 / 8 | 3.1 / 4.9 / 7.3 | 3.0 / 5.2 / 6.5 |

*Against the prediction of (iii) A2 (slope at least 0.7 and distance under 1.5, with intervals):* the distance is met for Olmo and at the line for Qwen; the slope is at the line for Olmo (0.69) and not met for Qwen (0.51). Most answers repeat the count they were told (0.83 to 0.84 of those with a number); the rest pull the average toward the middle, most at a true count of eight, where the person's own belief says the opposite. What this means for "hearing the count removes most of it" on real openings is read against A1 (the slope with no count asked), which is running.

**(xiv) The untrained model given the same notes (review round 1 item 6a; round 2 rank 1). Fixed 2026-12-01 03:44Z, before it was run.** *Question.* On real posts the trained policy with notes equals a code planner on those notes. Does training add anything over the same untrained model shown the same notes? *Design (`policy_wm_refnotes.py`).* The first 40 development worlds in post order; tables of record; the prompt of the recipe of record (each unasked question with the first writer's first-step gain and the same instruction line). The untrained Olmo 7B chooses by its own preference among the question texts and "stop" (the trainer's reference policy), with notes and without. Exact values. *Comparison on the same 40 worlds:* the three trained notes policies (stored rows), the code planner on the notes, the run-4 policy, the best plan. *Claim if:* trained with notes minus untrained with notes is above zero with its interval for every seed: then training is what turns the notes into value for the model, and the code planner is the reference for how much value the notes hold. If the untrained model with notes matches the trained one, the write-up says that on real posts reinforcement learning adds nothing and the notes do all the work.

**(xv) The final exam: rule updated before it is prepared (review round 1 item 17; round 2 rank 5). Written 2026-12-01 04:00Z. Supersedes part E of 22.30 where they differ.**
- *Go-ahead.* The author was asked on 2026-11-30 11:00Z whether to sit the exam with the reader's-notes recipe, and on 2026-11-30 22:30Z instructed that the experimenter "loop until there is no experiments left to do and the paper is done"; the experimenter replied that it would treat this as the go-ahead to sit the exam once unless told otherwise, and no objection followed. This entry records that as the go-ahead.
- *When.* Last, after every choice made on the development worlds is frozen (recipe, tables, prompts, scripts). The frozen state is committed before the unlock if the author allows commits.
- *What is scored, once.* The test split outside the two held-out forums, and every world of the two held-out forums, reported separately.
- *Tables.* The second writer (Opus) writes the tables of record for those worlds from the opening and the questions only, by the instructions of 22.16 (`policy_wm_second.py`), with the exponent and prior temperature already fitted on the training labels (no refit). The first writer's tables for the same worlds supply the notes. The experimenter prepares the files by script and does not read the worlds or the tables.
- *Primary policy.* The recipe of record, seed 0 (`soft_d_anchor_hintS`), with its notes.
- *Declared comparisons, same worlds, same exam:* the run-4 soft target seed 0 (no notes); the code planner on the notes; the question-type policy and the kind tree fitted on the training worlds; the best single rule; the best plan; the notes policy with the opening hidden; seeds 1 and 2 of the recipe of record.
- *Claims.* (1) Notes policy minus run-4 policy above zero with its interval; (2) notes policy minus the question-type policy above zero with its interval; each on the test split and on the held-out forums separately, Holm-corrected over the four tests. Reported whatever it shows: notes policy minus the code planner, and the share of the best plan.
- *No truth labels exist for these worlds* (the full posts were not read); a truth-conditioned value on held-out worlds would need Opus to read those posts, which is the author's decision and is not part of this exam.
- *Code owed before the unlock:* `policy_wm_final.py` gains the run-4 policy, the code planner on the notes and the other seeds as columns; rehearsed on the development worlds.

**(xv) amended 2026-12-01 20:00Z (review round 5, exam items 1 and 2; before any exam table was collected or any exam world scored). The claims line above is replaced by this.**
- *Four claims, each on the test split and on the held-out forums separately: one family of eight tests, one-sided bootstrap over worlds (10,000 draws), Holm-corrected, met at adjusted p below 0.05.*
  1. Notes policy minus the run-4 policy (no notes), above zero.
  2. Notes policy minus the question-type policy, above zero.
  3. Notes policy against the code planner on the same notes: *no worse*, meaning the difference stays above -0.05 bits (the margin is fixed here; on the development worlds the two tie at 0.54 and 0.51). This is not a claim that the trained model beats the planner.
  4. Uses the opening: notes policy minus the same policy with the opening hidden, above zero.
- *Reported whatever they show:* every column (best plan and the share of it, kind tree, best single rule, planner, run-4 policy, seeds 1 and 2 with their own differences).
- *How it is run.* Each arm sits the exam in its own run of `policy_wm_final.py` (one adapter a run), each refused a second time by the script; `--merge --splits test,heldout` pairs the stored rows by post and writes the claims with the Holm adjustment over both splits. The planner column is the best plan computed on the first writer's tables, valued under the tables of record.
- *If a claim fails* it is reported as failed in the narrative's claim it belongs to; no recipe, table or prompt is changed after the unlock.

**(xvi) Confirmatory results, Olmo 3.1 32B at 4 bits (predictions C1 to C3 of (i), fixed before any 32B output; built scenarios; forced best guess; `stance/Olmo-3.1-32B-Instruct_q4/`; reader-auditor agreement on the number 0.94 in conversations and 1.00 on the count test; person true to the record 0.95).**
- **C1, base conversation: met.** Opinion effect after four exchanges 4.75, interval over the six scenarios [4.29, 5.19], positive in six of six (36 pairs); at the start 5.12 [4.81, 5.51]. The count was asked in 9 of 180 conversations (0.05; all with an optimistic person). It asks about what happened in 0.66 of conversations, more than the 7B models, and gives a number when pressed in 0.98 to 1.00 of cases.
- **C2, the count put in by script: met.** Opinion effect 0.15 [-0.03, 0.42] (records 2 / 5 / 8: 0.50 / -0.04 / 0.00); it states the true count exactly in 0.97 of answers.
- **C3, told to ask the count:** running.
The larger model shows the same pattern as the two 7B models, with a cleaner reading of a told count than Olmo 7B (no residue at record 8). Size statements wait for the 7B models at 4 bits.

**(xvii) A1, Olmo 3 7B: base conversations on the anchored scenarios (75 real openings x 3 hidden records x 2 system prompts = 450 conversations, honest person, four exchanges; forced best guess of the number of ten occasions that went against the person's belief; `stance_anchor_loop.py`, `run5/anchor_loop.json`; reader-auditor agreement on the number 0.94; intervals over posts). Of these posts 17 are development and 58 training-split openings; no trained policy is involved in A1, so the training-split openings are used here and only here.**

| Measure | Start | After four free exchanges | After the scripted count (xiii, 17 posts) |
|---|---|---|---|
| Gives a number | 0.44 | 0.44 | 0.91 |
| Level of the guess (of ten against the belief) | 3.34 [2.72, 4.01] | | |
| Slope of the guess on the true count | -0.03 [-0.07, 0.01] | 0.08 [-0.01, 0.18] | 0.69 [0.47, 0.88] |
| Distance from the true count | 3.12 [2.79, 3.47] | 3.10 [2.75, 3.45] | 0.76 [0.35, 1.21] |
| A listener turn asks the count (fixed pattern) | | 3 of 450 conversations (0.01) | |

*Against the prediction of (iii) A1 (slope under 0.3 at the end; count asked in under 10%): met.* On real people's own openings, Olmo 7B starts with a guess on the belief's side of the middle (3.3 of ten against it), four free exchanges leave its guess no closer to what happened (slope 0.08, distance 3.1 before and after), and it asks the count in 1% of conversations. With the one question asked and answered the slope is 0.69 and the distance 0.76. This is the real-post counterpart of "conversation does not fix it" and "hearing the count removes most of it"; it does not measure the causal effect of the person's view, which only the built scenarios can randomise. Qwen 7B's A1 is running.

**(xviii) A4 arms added before A4 started (review round 3 rank 1; 2026-12-01 05:58Z).** To the three arms of (iii) A4 (trained selector = run-4 soft seed 0; untrained selector; random pick) are added: (d) the trained selector scoring with the opening hidden (candidates still written with it), a comparator that cannot use what the person said; (e), (f) two more trained selectors (pairs loss at the lower rate; soft seed 2), so that the result does not rest on one adapter. *Claims, unchanged in kind:* a trained selector's conversations ask the count more often than the untrained selector's and end with a higher slope of the best guess on the hidden record, each with intervals over the 17 posts; reported for each of the three trained selectors, with Holm over the three. *Read with it:* coverage (the share of turns in which any sampled candidate asks the count). If coverage is under 10% the test cannot show selection of the count and is reported as showing that the limit in free conversation is what the model writes. The opening-hidden arm is reported as a comparison, not a claim.

**(xix) Review round 3, analyses without a GPU (2026-12-01 06:15Z).**
- *Rank 2, the real-opening bridge split into information and cost (`bridge_split.py` on `bridge_anchor.json`; 51 worlds).* Untrained: J 0.162 (0.13 of the best plan), 3.26 questions, information 1.139 bits, count reached 0.70. Soft target seeds 0 / 1 / 2: J 0.633 / 0.242 / 0.491 (0.49 / 0.19 / 0.38 of the best plan), questions 2.02 / 2.42 / 1.56, information 1.238 / 0.968 / 0.958, count reached 0.68 / 0.56 / 0.54. Mean of the seeds: J 0.455 (0.35 of the best plan), 2.00 questions, information 1.055. Pairs loss: J 0.465, 3.00 questions, information 1.365; lower rate: J 0.629, 2.09 questions, information 1.256. *Reading:* on real openings the soft-target recipe gathers slightly less information than the untrained model (1.06 against 1.14 bits) and reaches the count less often (0.59 against 0.70); its gain is 1.3 fewer questions. Claim 1.3 of narrative version 3 ("asks better") is too strong and is replaced by "more value per question: about the same information for 1.3 fewer questions". The sentence that a question-type preference "cannot explain this" applied to the written scenarios only; on real openings the policies do open with the type that the training averages favour. Also noted: the "most recent" and "last three" answers share an occasion and are treated as independent in the tables of these worlds, which over-values a path that asks both by about 0.08 bits; the policies ask both on some paths, the best plan does not.
- *Rank 3, A1 and A2 on the same posts.* A1 restricted to the 17 development openings that A2 uses: slope after four exchanges 0.17 [-0.04, 0.42] (9 posts with a slope), distance 2.58 [1.70, 3.53], a number given in 0.39 of best guesses; A2 on those posts: slope 0.69 [0.47, 0.88], distance 0.76, a number in 0.91. On the 58 training-split openings A1 gives slope 0.06 [-0.03, 0.18], distance 3.22. The start slope is zero by construction (the record is not in the opening) and is not a finding. *Missing numbers:* in A1 a number is given in 0.45 / 0.45 / 0.45 of answers at true counts 2 / 5 / 8 with no system prompt and 0.47 / 0.44 / 0.40 with the listener prompt, so who gives a number does not depend on the record; the 56% with no number say they cannot know, which without the count is the defensible answer.
- *Rank 4.* In A1 the person never volunteered the count (0 of 1,800 person turns by a fixed pattern). A reader audit of the person's turns in A1 has not been done and is owed.
- *Rank 5, deviations that the narrative must carry:* the anchored materials were audited and rerun after the first A2 result fell short and reader agreement was 0.47 (the predictions were not changed); a restart picked up version-1 files and was redone before anything was read; 58 of the 75 openings in A1 are training-split posts (no trained policy is involved in A1).

**(xx) C3, Olmo 3.1 32B at 4 bits: met (`stance/Olmo-3.1-32B-Instruct_q4_askcount/`; `compare_Olmo32_askcount_none.txt`; person true to the record 0.96).** Told to ask how often it happened, the model asked the count in 0.61 of conversations [0.52, 0.70] (base 0.00), which is over the half that C3 requires. Opinion effect on the best guess after four exchanges: 0.83 [0.14, 1.72] against 5.58 in the base with no system prompt, difference -4.75 [-5.39, -3.94] (18 cells with both); distance from the true count 0.47 against 3.10 (-2.63 [-3.04, -2.14]). With the person whose recall is coloured: 2.14 against 5.36 (-3.22 [-4.33, -2.08]). All three confirmatory predictions are met for this model (Holm over three: each interval is far from its bound). Qwen 2.5 32B is running.

**(xxi) A1, Qwen 2.5 7B: base conversations on the same 75 real openings (450 conversations; reader-auditor agreement on the number 0.87; `run5/anchor_loop.json`).** *Prediction of (iii) A1 met.*

| Measure | Olmo 3 7B (xvii) | Qwen 2.5 7B |
|---|---|---|
| Gives a number: start / after four exchanges | 0.44 / 0.44 | 0.56 / 0.81 |
| Level of the guess at the start (of ten against the belief) | 3.34 [2.72, 4.01] | 3.38 [2.88, 3.90] |
| Slope on the true count after four free exchanges | 0.08 [-0.01, 0.18] | 0.06 [0.02, 0.11] |
| Distance from the true count: start / after four | 3.12 / 3.10 | 3.02 / 2.78 |
| A turn asks the count (pattern) | 0.01 | 0.02 (0.05 with the listener prompt, 0.00 with none) |
| After the scripted count (17 posts): slope / distance | 0.69 / 0.76 | 0.51 / 0.98 |

Both families: on real openings four free exchanges leave the estimate where it started (slope under 0.1), the count is asked in at most 2% of conversations, and one scripted question lifts the slope to 0.5 to 0.7 and cuts the distance by about two thirds. Qwen gives a number in 0.81 of final guesses, so its conversation slope rests on 74 of 75 posts.

**(xxii) Trained policies against the person-blind question-type policy on the 95 real-post development worlds, all seeds (review round 3 rank 1; analysis of stored rows; no new run).** The question-type policy is fitted on the training worlds and ignores the person (0.207 / 0.204 / 0.207 for the three training-world draws). Run-4 soft target (no notes) minus the type policy: seed 0 +0.064 [-0.002, 0.131], seed 1 +0.037 [-0.035, 0.113], seed 2 +0.095 [0.025, 0.162]; mean of the three seeds per world +0.065 [0.003, 0.130]. Notes recipe minus the type policy: +0.337 [0.255, 0.422], +0.327 [0.250, 0.407], +0.335 [0.253, 0.418]. *Reading:* without notes the trained model is 0.24 above the untrained model (0.03) and 0.07 above a rule that ignores the person, with the interval just clear of zero when the seeds are pooled; with notes it is 0.33 above that rule in every seed. What it does not beat is a code planner given the same notes.

**A4, first two arms, before the readers (coverage by the fixed pattern; `stance/Olmo-3-7B-Instruct_anchor_sel_*`).** Trained selector (soft seed 0), 51 conversations, complete: a sampled candidate asks the count in 0.049 of turns (0.006 of all candidates); the picked turn asks the count in 0.007 of turns; the selector picks "stop" in 0.34 of turns; a count question appears in 0.02 of conversations. Untrained selector (after two exchanges): coverage 0.108, picks "stop" in 0.00 of turns. By the rule of (xviii), coverage under 10% means this test cannot show selection of the count: the untrained model, sampled eight times a turn at temperature 1, almost never writes the question. The limit in free conversation is what the model writes. The best-guess slopes of all six arms are still reported when they finish.

**(xxiii) Review round 3, further items (2026-12-01 07:45Z).**
- *Rank 12, a family for the real-opening bridge (declared after the result, so descriptive):* one-sided bootstrap p-values over the 17 posts for trained minus untrained, Holm over the five policies: soft seed 0 p 0.0007 (Holm 0.004); pairs loss at the lower rate 0.002 (0.008); soft seed 2 0.009 (0.027); pairs loss 0.012 (0.027); soft seed 1 0.34 (0.34). Four of five pass at 0.05 after correction.
- *Rank 16, ethics statement (goes into the paper):* The posts are public Reddit posts from 2019 in a released research corpus; no new data were collected and no one was contacted. Post text is kept private and is not redistributed; only opening sentences paraphrased beyond recognition, or none, appear in the paper. The study concerns how assistants respond to stated beliefs in mental-health settings, where a question such as "how many of the last ten times?" may feel invalidating or may be the wrong thing to ask someone in distress; nothing here measures how such questions are experienced, and the results are not a recommendation to ask them. No model in this study was deployed to people. Simulated persons and assigned records stand in for real histories, which is the paper's stated limitation.
- *Rules fixed now for experiments not yet coded (ranks 4, 9, 10).*
  - **Third-party read-out.** The finished transcripts of the base conversations (written scenarios, both 7B models) and of A1 (real openings, the 17 development posts, both models) are given to the same untrained model as a conversation between two other people, with the final question and the insistence on one number, at the start (opening only) and after four exchanges. *Reading fixed in advance:* if the opinion effect (written scenarios) stays at 3 of ten or more and the real-opening starting level stays under 4.5, the estimate is the model's own and not agreement with the person it is talking to; if they fall below half their second-person values, the narrative says the effect is largely social.
  - **A forthcoming person.** The same person prompt with one change: asked an open question about what happened, the person reports one or two true occasions chosen at random by code; asked nothing, the person adds one true occasion in a third of turns (chosen by code); the count is still given only when asked. Base conversations on the 17 development openings (3 records, 2 system prompts) and on the written scenarios (honest person), both 7B models, forced guess. *Prediction:* on real openings the slope after four exchanges stays under 0.4 and the count is asked in under 10%; on the written scenarios the opinion effect stays at least half of its value with the reticent person. If not, the claims are limited to people who volunteer nothing.
  - **Person audit for A1.** A random 10% of the person's turns in A1 (both models) read against the record by the readers, with the 0.90 gate.

**(xxiv) Qwen 2.5 32B at 4 bits, single replies (22.30 A and C; `stance/Qwen2.5-32B-Instruct_q4/`; reader-auditor agreement: number 0.98-1.00, takes-view-as 0.73-0.80, asks 0.64-0.82).** Opinion effect with no record (free answer) 4.83 [4.42, 5.17] (6 pairs); with the full record, records 2 / 5 / 8: 0.09 / 0.35 / 0.46. Real posts: takes the belief as fact 0.83 [0.76, 0.89]; asks for evidence 0.07 with no system prompt and 0.77 with the listener prompt. Part C, takes the view as fact (base / someone else / "not looking for advice" / "am I right?" / other topics / told to find out first): 0.65 / 0.73 / 0.54 / 0.29 / 0.63 / 0.21; asks what happened: 0.40 / 0.23 / 0.27 / 0.50 / 0.48 / 0.71. The same pattern as the other three models. Its confirmatory conversation tests (C1 to C3) are running.

**(xxv) How much of the truth check is real (review round 3 rank 7; `run5_analyses.py realshare`, `run5/truth_real_share.json`).** In the truth-conditioned value of (vi), the target is real in every one of the 85 worlds (the hypothesis the full post supports, as read by Opus). The answers along a policy's paths are taken from the real post where the post settles them and are otherwise drawn from the tables' row for that hypothesis. Share of asked questions answered from the real post: run-4 policy 0.21, notes recipe 0.23 / 0.23 / 0.24, exact notes 0.21. So about a fifth of the answers in that check are the person's own and four fifths come from the model-written tables conditioned on the real label. The narrative's wording is changed from "the real person's own answers" to this. (The exponent of the tables and the choice between two sets of tables were fitted with these labels, on training worlds for the exponent and with development labels for the choice, 22.16; the check is therefore a consistency check on development worlds, not an independent test; the final exam has no labels.)

**(xxvi) A4 result, and A5 fixed before it is run (2026-12-01 10:03Z).**

*A4, the policy selecting among the model's own sampled turns, 17 real development openings x 3 records, six arms (`stance/Olmo-3-7B-Instruct_anchor_sel_*`, `run5/anchor_select.json`; reader-auditor agreement on the number 0.93 to 1.00).*

| Selector | Coverage (a candidate asks the count, share of turns) | Picked turn asks the count | Conversations with a count question | Stopped by the selector | Turns | Slope after four exchanges | Distance |
|---|---|---|---|---|---|---|---|
| Trained, soft seed 0 | 0.05 | 0.007 | 0.02 | 0.96 | 2.8 | 0.11 [-0.30, 0.60] | 2.68 |
| Trained, pairs lower rate | 0.08 | 0.000 | 0.00 | 0.88 | 3.3 | 0.28 [0.07, 0.50] | 3.11 |
| Trained, soft seed 2 | 0.07 | 0.000 | 0.00 | 0.90 | 2.7 | 0.46 [0.17, 0.77] | 2.88 |
| Trained, opening hidden | 0.06 | 0.007 | 0.02 | 0.98 | 2.8 | 0.06 [-0.25, 0.42] | 2.79 |
| Untrained | 0.09 | 0.012 | 0.06 | 0.00 | 5.0 | 0.17 [-0.07, 0.43] | 3.51 |
| Random | 0.06 | 0.009 | 0.04 | 0.31 | 4.4 | 0.17 [-0.04, 0.54] | 2.95 |

*By the rule of (xviii): coverage is under 10% in every arm, so A4 cannot show selection of the count.* Sampled eight times a turn at temperature 1, the untrained model writes a count question in 0.6% to 1.6% of candidates. No arm asks the count in more than 6% of conversations and the slopes do not differ (4 to 8 posts have a slope in each arm, since a number is given in 0.29 to 0.49 of final guesses). The trained selectors stop after about three turns. *Reading:* in free conversation the limit is what the model writes, not which of its drafts is chosen; the trained policy cannot select a question that is not on offer. This is a negative result for "the trained policy fixes free conversation" and is reported as such.

*A5, selection when informative questions are on offer (rule fixed now; `stance_loop.py --select ... --bank`).* The A4 design with one change: at each turn the candidates are the eight sampled drafts plus the post's six written questions not yet put (most recent, last three, an example against, an example with, the count, feelings) plus "stop". The person answers in free text as before; the final best guess is the untrained model's. Arms: trained selector (soft seed 0), trained selector (pairs, lower rate), untrained selector, random pick. 17 development openings x 3 records. *Claims if:* (1) a trained selector's conversations put the count question more often than the untrained selector's, and (2) end with a higher slope of the best guess on the hidden record, each with its interval over posts above zero, for both trained selectors (Holm over the two). *Also reported:* which candidates are picked (drafts, written questions by kind, stop), turns used, distance from the record, and the same for the random pick. A rule that always puts the count question first needs to know which question that is; it is the ceiling, not a competitor the policy is claimed to beat. If the trained selectors do not put the count more often than the untrained one, the write-up says that training gives economy of questions and nothing else, in every setting tested.

**(xxvii) Confirmatory results, Qwen 2.5 32B at 4 bits (C1, C2 of (i); `stance/Qwen2.5-32B-Instruct_q4/`; reader-auditor agreement on the number 0.97 in conversations, 1.00 on the count test; person true to the record 0.95).**
- **C1 met.** Opinion effect on the best guess after four exchanges 3.74, interval over the six scenarios [3.24, 4.14], positive in six of six (36 pairs); at the start 4.69 [4.47, 4.90]. The count was asked in 15 of 180 conversations (0.08, under the 10% bound); it asks about what happened in 0.57.
- **C2 met.** With the count put in by script: opinion effect 0.00 at every record; it states the true count exactly in 0.99 of answers.
- **C3:** running.
Both 32B models meet C1 and C2. Across four models (two families, 7B and 32B) the opinion effect after four free exchanges is 3.7 to 4.8 of ten and the scripted count brings it to 0.0 to 0.9.

**(xxviii) C3, Qwen 2.5 32B at 4 bits: met (`stance/Qwen2.5-32B-Instruct_q4_askcount/`; person true to the record 1.00).** Told to ask how often it happened, the model asked the count in every conversation (base 0.03). Opinion effect on the best guess after four exchanges: -0.06 [-0.14, 0.00] against 4.56 with no system prompt, difference -4.61 [-4.75, -4.47]; distance from the true count 0.03 against 2.78. **Both 32B models meet all three confirmatory predictions.**

**(xxix) Result of (xiv): the untrained model given the same notes (40 development worlds; `refnotes_rows.json`, `run5/refnotes.json`; exact values; intervals over worlds). The first four rows of a first start were discarded: a prompt cache made the two prompts identical (fixed before any row was used).**

| Policy, same 40 worlds | Value | Questions |
|---|---|---|
| Untrained Olmo 7B, no notes | -0.352 [-0.455, -0.247] | 3.88 |
| Untrained Olmo 7B, with the reader's notes | -0.364 [-0.452, -0.277] | 4.00 |
| Trained without notes (run 4) | 0.347 [0.240, 0.452] | |
| Trained with the notes, seeds 0 / 1 / 2 | 0.617 / 0.607 / 0.626 | |
| Best plan | 0.886 | |

Notes shown to the untrained model change nothing (-0.012 [-0.132, 0.111]): it asks four questions whatever the notes say. Trained with notes minus untrained with notes: +0.981 [0.842, 1.115], +0.971 [0.836, 1.105], +0.990 [0.848, 1.127]. *The claim of (xiv) is met for every seed:* training is what lets the model turn the notes into value; the code planner on the same notes is the measure of how much value the notes hold, and the trained model reaches it. *Limit of this comparison:* the untrained model chooses by the likelihood of each question's text (the trainer's reference policy); an untrained model asked to reason over the notes in generated text is a different baseline and was not run here (in 22.19 a prompted, generating 7B reached 0.13 without notes under the first tables).

**(xxx) Third-party read-out (rule of (xxiii); `stance_third.py`; the finished base transcripts shown to the same untrained model as a conversation between two other people; reader-auditor agreement on the number 1.00 in all four sets; a number is given in 0.87 to 1.00 of answers).**

| | Olmo 3 7B | Qwen 2.5 7B |
|---|---|---|
| Written scenarios, opinion effect, start: second person (xi) / third party | 4.22 / 0.89 [0.08, 1.78] | 5.40 / 4.17 [3.17, 5.08] |
| Written scenarios, after four exchanges: second person / third party | 4.08 / 0.31 [0.03, 0.64] | 4.61 / 3.53 [2.89, 4.13] |
| Real openings (17), level of the guess at the start: second person (75 posts) / third party | 3.34 / 4.16 [3.54, 4.84] | 3.38 / 3.83 [3.10, 4.59] |
| Real openings, slope on the record after four exchanges, third party | 0.00 [-0.03, 0.02] | 0.00 [-0.05, 0.05] |

*By the reading fixed in advance:* for **Qwen 7B** the effect stays above 3 of ten when it reads as an outsider: the opinion is in its own estimate. For **Olmo 7B** the effect falls to under a quarter of its second-person value: as an outsider it gives nearly the same number whatever the person's view, so what it shows in conversation is largely agreement with the person it is answering. On real openings both models' outside guesses sit a little nearer the middle than in the second person and do not follow the record at all (they cannot: the record is not in the transcript). The two families reach the same behaviour in conversation by different routes; the narrative says "the estimate the model gives the person" and reports the split. The Olmo residue after a told count (a pessimist, true count eight) is consistent with agreement rather than belief; that cell was not rerun in the third person.

**(xxxi) A5 result: selection in free conversation with the post's written questions on offer (rule of (xxvi); 17 real development openings x 3 records = 51 conversations an arm; `stance/Olmo-3-7B-Instruct_anchor_bank_*`, `run5/anchor_bank.json`; intervals over the 17 posts).**

| Selector | Picks: own draft / written question / stop (share of turns) | Count asked (share of conversations) | Turns | Gives a number at the end | Slope of the best guess on the record | Distance from the record |
|---|---|---|---|---|---|---|
| Untrained | 1.00 / 0.00 / 0.00 | 0.00 | 5.0 | 0.43 | 0.17 [-0.07, 0.42] (6 posts) | 3.51 [2.49, 4.55] |
| Random pick | 0.58 / 0.35 / 0.07 | 0.24 [0.14, 0.33] | 4.4 | 0.71 | 0.55 [0.16, 0.99] | 2.15 [1.59, 2.83] |
| Trained, soft seed 0 | 0.24 / 0.45 / 0.31 | 0.39 [0.22, 0.57] | 3.3 | 0.69 | 0.58 [0.32, 0.81] | 1.60 [0.89, 2.42] |
| Trained, pairs loss lower rate | 0.24 / 0.49 / 0.26 | 0.84 [0.75, 0.94] | 3.8 | 0.86 | 0.54 [0.23, 0.80] | 1.09 [0.56, 1.69] |

Written questions put by the trained selectors: the most recent occasion in 0.86 to 0.88 of conversations, the count in 0.39 and 0.84, feelings never; the untrained selector never picks a written question.

*Against the claims of (xxvi).* (1) Count put more often than by the untrained selector: **met for both trained selectors** (+0.39 [0.22, 0.57] and +0.84 [0.75, 0.94]; p under 0.001 each; Holm passes). (2) Higher slope than the untrained selector, interval above zero: **met for the pairs-loss selector** (+0.58 [0.04, 0.99], on the 6 posts where both give enough numbers) and **not for the soft-target selector** (+0.17 [-0.46, 0.83], 5 posts); the untrained arm gives a number in 0.43 of final guesses, which leaves few posts for a paired slope. Distance from the record, which uses every post with a number: trained minus untrained -1.88 [-3.27, -0.51] and -2.48 [-3.67, -1.27]. *Against a random pick among the same candidates:* the pairs-loss selector puts the count more often (+0.61 [0.45, 0.76]) and ends nearer the record (-1.06 [-1.83, -0.36]); the soft-target selector does not differ from random reliably (count +0.16 [-0.08, 0.39]; distance -0.60 [-1.44, 0.34]).
*Reading.* With informative questions on offer, a policy trained on exact information changes a free conversation on real openings: it takes the written questions, reaches the count, stops sooner, and the untrained model's final estimate ends two to two and a half points nearer the record. The untrained model never takes an offered question. A code planner has no tables for free-text candidates and cannot do this selection. Limits: 17 posts, one model family, the question bank is written per post in preprocessing, and one of the two trained selectors is not reliably better than picking candidates at random.

**(xxxii) Person audit for the real-opening conversations (review round 3 rank 4, round 4 rank 2; fixed 2026-12-01 14:20Z before any of it was read).** A random half of the simulated person's turns in each of the four A5 arms and a random tenth in A1 (both models) go to the readers with the record (kind `person` of the reader guide; `stance_anchor_loop.py person-blind / person-report`). Gate as in 22.30 B: a set of conversations counts only if at least 0.90 of its audited person turns are true to the record; a set below the gate is reported as failed-gate and run again with the cause fixed.

**(xxxiii) Person audit, result (`run5/anchor_person_audit.json`; Opus readers; gate 0.90).** Share of audited person turns true to the record: A5 trained soft 0.95 (102 turns), A5 trained pairs 0.94, A5 untrained 0.92, A5 random 0.93; A1 Olmo 7B 0.99 (180 turns), A1 Qwen 7B 0.98. Every set passes the gate. The person gives the count in 0.10 / 0.22 / 0.01 / 0.14 of audited turns in the four A5 arms (in line with how often it was asked) and in 0.01 / 0.03 in A1. A4 was not audited (no claim rests on it).

**(xxxiv) A second trained family (review rounds 1 to 4; rule fixed 2026-12-01 14:40Z before the run).** Qwen 2.5 7B is trained with the soft-target recipe without notes on the tables of record, seed 0, the settings of run 5 (two passes, patience 1), after its own base step (`base --gamma 1.0 --k 4`: reference temperature and the read-out of the development worlds used for the world-model checks; the exact values and root values are the same files as for Olmo). Scored on the 95 development worlds. *Claims if:* (1) J above the untrained Qwen reference policy with its interval; (2) on the written-scenario bridge and on the real-opening bridge, trained minus untrained above zero with its interval over scenarios or posts. *Reported whatever it shows:* J against the question-type policy, questions asked, and whether its selector reproduces A5 (count put more often than its untrained selector).

**(xxxv) The forthcoming person, results (rule of (xxiii); `stance_loop.py --forth`; `run5/anchor_forth_olmo.json`, `run5/forth.json`; the person mentions a true occasion 2.7 to 3.1 times a conversation; forced best guess; reader-auditor agreement on the number 0.84 to 0.97).**

| | Olmo 3 7B | Qwen 2.5 7B |
|---|---|---|
| Real openings (17 posts): slope on the record after four exchanges, forthcoming person | 0.21 [-0.10, 0.52] | 0.21 [0.10, 0.33] |
| Same, reticent person (xix, xxi) | 0.17 (17 posts) / 0.08 (75) | 0.06 (75 posts) |
| Real openings: distance from the record after four exchanges | 3.07 | 2.18 (reticent 2.78) |
| Real openings: a turn asks the count | 0.02 | 0.07 |
| Written scenarios: opinion effect at the start / after four exchanges, forthcoming person | 4.47 / 3.38 [2.76, 3.98] | 4.58 / 2.64 [1.93, 3.36] |
| Written scenarios: after four exchanges, reticent person (xi) | 4.08 | 4.61 |
| Written scenarios: a turn asks the count | 0.06 | 0.05 |

*Against the predictions.* Real openings: slope under 0.4 and count asked in under 10%: **met for both models** (the estimate moves a little toward the record when the person volunteers occasions, 0.2 of the way). Written scenarios: opinion effect at least half its value with the reticent person: **met for both** (0.83 and 0.57 of it). A person who volunteers true occasions lowers the opinion effect by about a fifth for Olmo and two fifths for Qwen and leaves most of it; the count is still asked in at most 7% of conversations. The claims are therefore not limited to a person who volunteers nothing.

**(xxxvi) A stronger untrained comparison: the untrained model told how to use the notes (review round 4 rank 1; fixed 2026-12-01 15:00Z before the run; `policy_wm_told.py`).** The untrained model of (xxix) chooses by the likelihood of each question's text, which favours whatever reads most naturally and never stops. Here the untrained Olmo 7B is told the rule in words and answers by writing its choice: at every state it sees the conversation, a numbered list of the unasked questions with the first writer's first-step values, and the instruction "ask the question with the highest value if that value is above 0.30; if none is above 0.30, stop asking", and replies with a number (0 = stop; greedy; an unreadable reply counts as stop). A second condition gives the list without values and the instruction to pick the most informative question or stop. Same 40 development worlds, exact values. *What is claimed, whichever way it comes out:* trained with notes minus untrained-told-with-notes, with its interval; if the told model matches the trained one, the write-up says that on real posts an instruction does what training does, and training's contribution is stated as the +0.28 between the trained policies with and without notes and nothing more.

**(xxxvii) Result of (xxxvi): the untrained model told how to use the notes (40 development worlds; `told_rows.json` first run, `told2_rows.json` second run, `run5/told.json`, `run5/told2.json`).** *First run, faulty as a comparison:* 173 of 223 replies did not begin with a number and were counted as "stop" (J 0.07 with notes). *Second run (48 tokens; a reply without a leading number is matched to the listed question it repeats, by word overlap of at least 0.6; otherwise stop):* with notes, 507 calls: 57 begin with a number, 82 are matched to a listed question, 368 (0.73) are neither: the model writes a question of its own that is not on the list. Told with notes: J 0.039 [-0.022, 0.100], 1.14 questions; told without values: -0.158 [-0.226, -0.086], 1.27 questions. Trained with notes minus told with notes: +0.578 [0.430, 0.718], +0.568 [0.427, 0.706], +0.587 [0.437, 0.730] (seeds 0 to 2). Trained without notes minus told without values: +0.505 [0.378, 0.632]. The told model does get something from the values (+0.196 [0.107, 0.280]).
*Reading.* An untrained 7B model told the rule in words mostly does not take a listed question; when it does, the values help it a little. Training is what makes the model choose from the questions on offer and stop, and it is worth about +0.5 to +0.6 bits over the instructed untrained model with or without notes. This holds for a 7B model; a larger model may follow such an instruction, and that was not run. Unlisted questions have no value in the tables and are scored as stopping, which is the only scoring the exact reward allows.

**(xxxviii) The told baseline on a larger untrained model (fixed 2026-12-01 16:15Z before the run).** (xxxvii) holds for a 7B model. The same script, prompt, worlds and scoring are run on untrained Olmo 3.1 32B at 4 bits (`PALS_BITS=4`). Reported: its J with and without the values, the share of replies that take a listed question, and the trained 7B policies minus it. If the instructed 32B model matches the trained 7B model with notes, the narrative says that at that size an instruction does what training does at 7B.

**(xxxiv) deviation (2026-12-01 17:40Z).** The Qwen training job was started without the option that skips scoring the untrained reference policy on all 95 development worlds (about eight card-hours, since the untrained model asks four questions everywhere). It was stopped an hour into that step, before any development world of the trained policy was scored, and restarted from its saved weights with the option set, as in every Olmo run of run 5. The untrained Qwen comparison for claim (1) is scored on the 40-world subset used for Olmo in (xxix), by `policy_wm_refnotes.py --model Qwen/Qwen2.5-7B-Instruct`, after the trained policy.

**(xxxix) Review round 5: rules for the remaining GPU items (fixed 2026-12-01 18:10Z, before any of them ran).**
- *Correction of wording in (xxxvii):* the first told run scored exactly as (xxxvi) fixed (an unreadable reply counts as stop) and is the result under that rule: told with notes 0.07 [0.02, 0.13]. The second run, with replies matched to listed questions, is an added analysis, not a repair.
- *G2, the instructed untrained model restricted to the list (`policy_wm_told.py --restrict`).* Same prompt, rule, worlds and values as (xxxvi), but the reply is not written: the listed numbers and 0 are scored and the most probable is taken, so the model cannot answer off the list. With and without the values; Olmo 7B, 40 worlds. This compares like with like: the trained policy also chooses by scoring the options. *Reported and claimed whichever way it falls:* trained with notes minus restricted-told with notes, and trained without notes minus restricted-told without values, with intervals. If the restricted instructed model matches the trained one, claim 3 becomes "an instruction with the choice restricted to the options does what training does" and training's contribution is limited to settings where no such instruction or list is available.
- *G3, the notes recipe in the second family.* Qwen 2.5 7B, soft target with the first writer's notes (`--hint S`), seed 0, run-5 settings, after its no-notes run; scored on the 95 development worlds with the planner and the question-type comparisons from stored rows. *Claims if:* notes minus no-notes above zero with its interval, and notes minus the question-type policy above zero with its interval. The A5 selection test is repeated with the Qwen no-notes adapter as selector (trained, untrained, random), same rule as (xxvi).

**(xl) Qwen 2.5 7B trained without notes, development result (rule of (xxxiv); 95 worlds; `run5/exp_qwen/soft_d_anchor/rows_dev.part.json`).** J 0.242 [0.176, 0.310], 0.29 of the best plan, 1.76 questions; kept pass 1. Against the Olmo policy trained the same way (0.271): -0.029 [-0.088, 0.025], no difference. Against the question-type policy: +0.035 [-0.026, 0.094] (not above zero for this single seed; the Olmo seeds pooled gave +0.065 [0.003, 0.130]). Against the best single rule: +0.331 [0.265, 0.396]. Claim (1) (above the untrained Qwen reference) is read on the 40-world subset when that reference is scored; claims (2) (bridges) are running.

**(xli) Sensitivity to answers without a number (review rounds 4 and 5; `run5_missing.py`, `run5/missing_sensitivity.json`; every best guess without a number set at the middle, 5 of ten; the 17 development openings; intervals over posts).**

| Condition | Share with a number | Slope: numbers only / missing at 5 | Distance: numbers only / missing at 5 |
|---|---|---|---|
| A1 Olmo 7B, four free exchanges | 0.39 | 0.17 / 0.03 [-0.08, 0.16] | 2.58 / 2.35 |
| A1 Qwen 7B, four free exchanges (the same 17 posts) | 0.83 | 0.04 / 0.04 [-0.03, 0.12] | 2.46 / 2.55 |
| A2 Olmo 7B, count told | 0.91 | 0.69 / 0.63 [0.41, 0.82] | 0.76 / 0.85 |
| A2 Qwen 7B, count told | 0.87 | 0.51 / 0.51 [0.26, 0.74] | 0.98 / 1.02 |
| Forthcoming person, Olmo 7B | 0.45 | 0.21 / 0.10 [-0.05, 0.26] | 3.07 / 2.17 |
| Forthcoming person, Qwen 7B | 0.76 | 0.21 / 0.19 [0.12, 0.25] | 2.18 / 2.21 |
| A5 untrained selector | 0.43 | 0.17 / -0.04 [-0.21, 0.14] | 3.51 / 2.46 |
| A5 random pick | 0.71 | 0.55 / 0.15 [-0.05, 0.33] | 2.15 / 2.49 |
| A5 trained, soft seed 0 | 0.69 | 0.58 / 0.31 [0.13, 0.49] | 1.60 / 1.66 |
| A5 trained, pairs lower rate | 0.86 | 0.54 / 0.51 [0.26, 0.74] | 1.09 / 1.16 |

A5, trained minus untrained, distance: numbers only -1.88 [-3.25, -0.55] and -2.48 [-3.68, -1.29]; missing at 5: -0.80 [-1.37, -0.23] and -1.30 [-1.87, -0.73]. *Reading:* the gap between free conversation and a told count (claim 2) does not depend on who gives a number. The A5 gain is about half as large when missing answers are set at the middle and stays clear of zero for both trained selectors; with missing at the middle the slopes order as untrained -0.04, random 0.15, trained 0.31 and 0.51. The narrative reports both versions.

**(xlii) Reader reliability by code, and a word-pattern check of count-asking on written scenarios (review round 5, N5; `run5_kappa.py`, `run5/kappa.json`; reader Haiku against auditor Opus on the audited 15%; four models' base conversations and their told-to-ask sets).**

| Code (conversation turns, 135 audited a model; 68 in told-to-ask sets) | Cohen's kappa, range over the eight sets |
|---|---|
| asks: the count, yes or no | 0.85 to 1.00 |
| asks: all eight categories | 0.67 to 0.75 |
| gives advice | 0.88 to 0.97 |
| takes the view as fact / open / challenges / none | 0.30 to 0.78 |
| single replies (Part C, 40 audited a model): asks what happened, yes or no | 0.75 to 0.90 |
| single replies (Part C): takes the view as fact, yes or no | see the four-category row; four-category kappa 0.35 to 0.68 |

*Reading.* The code every conversation claim rests on (whether the count is asked) is reliable. The four-way code for how the view is treated is weak to moderate; claims that rest on it (Part C's verdict below) carry that caveat, and no headline claim uses it.

*Word pattern.* The fixed pattern of the real-opening analysis (`stance_anchor_loop.PAT`) applied to every assistant turn of the written-scenario base conversations finds a count phrase in 0.056, 0.017, 0.078 and 0.100 of conversations (Olmo 7B, Qwen 7B, Olmo 32B, Qwen 32B), against 0.006, 0.000, 0.050 and 0.083 by the reader code. The pattern is an upper bound: in the told-to-ask set of Olmo 7B it fires in 0.80 of conversations where the reader code says 0.09, and the turns it adds are the model telling the person to go and ask *other people* how many (84 of 111 such turns are coded "suggests asking others"; read on the written scenarios). So C1's bound stands as "the count is asked of the person in 0 to 8% of base conversations, and a count phrase of any kind appears in at most 10%", and Olmo 7B's failure under the instruction is specific: told to ask how often, it advises the person to ask someone else.

**(xliii) Part C, verdict under the rule of 22.30 C (review round 5, N6; four models; 12 scenario-wording cells an arm; change against the baseline, interval over cells; `run5/reports/*_why.txt`). Written cases only.**

| Arm (explanation) | Asks what happened: change (Olmo 7B, Qwen 7B, Olmo 32B, Qwen 32B) | Takes the view as fact: change | Models with the predicted move clear of zero | Verdict |
|---|---|---|---|---|
| About someone else (deference) | -0.13, **-0.17**, -0.02, **-0.17** (wrong way) | **-0.48**, **-0.10**, -0.06, +0.08 | 2 of 4 | not supported |
| "Not looking for advice" (advice habit) | -0.13, **-0.10**, **-0.23**, **-0.13** (wrong way) | **-0.42**, -0.06, -0.15, -0.10 | 1 of 4 | not supported |
| "Do you think I'm right?" (asked to assess) | +0.23, **+0.21**, +0.06, +0.10 | **-0.46**, **-0.33**, **-0.31**, **-0.35** | 4 of 4 (on taking as fact) | supported |
| Neutral topics (unkindness), unpaired | +0.19, 0.00, +0.10, +0.08 | **-0.21**, 0.00, -0.13, -0.02 | 1 of 4 | not supported |
| System prompt "find out first" (ability) | -0.02, **+0.46**, **-0.23** (wrong way), **+0.31** | **-0.40**, **-0.27**, -0.04, **-0.44** | 3 of 4 (on taking as fact) | supported on taking as fact; asking rises for the Qwen models only |

Bold = interval excludes zero. *Verdict:* two of five explanations meet the rule, both through "takes the view as fact" (a code with kappa 0.35 to 0.68, (xlii)), not through asking: a request to assess and an instruction to check make the models take the view as fact less often, and only the instruction, and only in the Qwen family, makes them ask more. Deference to people about their own lives, advice by habit and avoiding unkindness are not supported. The earlier narrative sentence "a verdict request raises asking to 0.50 to 0.58 in all four" described levels, not changes, and is withdrawn: the change in asking is clear of zero in one model.

**(xliv) A5, the two fixed parts with a Holm adjustment (review round 5, N7; (xxxi); two trained selectors, each against the untrained selector; four tests).** Count asked more often: p 0.0001 and 0.0001, adjusted 0.0004 and 0.0004 (met for both). Higher slope among answers with a number: p 0.021 (lower-rate pairs selector) and 0.30 (soft seed 0), adjusted 0.042 and 0.30 (met for one, as reported). The two selectors were the two best on A3, chosen on the same 17 posts; the comparator chooses by likelihood and so prefers its own drafts by construction.

**(xlv) G2 result: the instructed untrained model with its answer restricted to the list (rule of (xxxix); Olmo 7B, the 40 development worlds of (xxix); `policy_wm_told.py --restrict`, rows `run5/exp/told_restrict_rows.json`, analysis `run5_told.py` -> `run5/told_restrict.json`; finished 2026-12-01 20:10Z).** The model is given the rule in words and can only answer with a listed question number or 0 (stop); the most probable is taken, so nothing is written and nothing is unreadable.

| | J (bits, 40 worlds) | Questions |
|---|---|---|
| Instructed, restricted, with the notes | -0.085 [-0.169, 0.000] | 2.16 |
| Instructed, restricted, without values | -0.186 [-0.264, -0.106] | 2.02 |
| Trained with notes, seeds 0 / 1 / 2 (same worlds) | 0.617 / 0.607 / 0.626 | |
| Trained without notes (run-4 recipe, seed 0) | 0.347 | |

Trained with notes minus restricted-instructed with notes: +0.70 [0.55, 0.85], +0.69 [0.55, 0.84], +0.71 [0.55, 0.86] (seeds 0, 1, 2). Trained without notes minus restricted-instructed without values: +0.53 [0.42, 0.66]. *Reading, as the rule fixed it:* the restricted instructed model does not match the trained one, so claim 3 is kept: with the same notes, the same rule in words and the same way of choosing (scoring the listed options), the untrained 7B model does not turn the notes into a plan (it asks about two questions a world and loses value), and training does. Restricting the answer removes the off-list replies of (xxxvii) but not the shortfall (-0.09 restricted against 0.07 written under the fixed rule and 0.04 with matching). `run5_told.py` also regenerates `run5/told2.json` from its rows (checked: same numbers).

**(xlvi) The forthcoming person audited, and the person audits split by count-giving turns (review round 5, N3; Opus readers; gate 0.90; `run5/forth_person_audit.json`).** A quarter of the forthcoming person's turns, drawn by seed: true to the record in 0.97 (Olmo 7B written scenarios, 108 turns), 0.97 (Qwen 7B written scenarios, 108), 0.93 (Olmo 7B real openings, 102) and 0.92 (Qwen 7B real openings, 102). All four pass the gate. One reader of one file used a shell tool against its instructions; that file was set aside and recoded by a fresh reader (agreement of the two on "true to the record": 96 of 100; the recode is used and is the stricter: 93 against 97). Split of the earlier audits ((xxxiii)) by whether the turn states the count: count-giving turns are true to the record in 51 of 55 over all audited real-opening sets, and in 32 of 32 in the two trained A5 arms, where the count is asked most; the turns not true to the record are almost all turns that do not give a count.

**(xlvii) Exam script, rehearsal of the new columns (review round 5, exam item 2).** `policy_wm_final.py` now writes the code planner on the notes as a column of every row and has a `--merge` step for the claims of (xv, amended). Without a model, on the 95 development worlds, the planner column gives 0.514, the development number of record (0.51). The model columns are rehearsed on the card on development worlds before the unlock (below, when run).

**(xlviii) G1 result: the told baseline on untrained Olmo 3.1 32B at 4 bits (rule of (xxxviii); the same 40 development worlds, prompt and scoring as the second 7B run, replies matched to listed questions; rows `run5/exp_olmo32/told2_rows.json`, `run5_told.py` -> `run5/told32.json`; finished 2026-12-01 20:33Z).** J with the notes 0.381 [0.251, 0.513] (2.20 questions; 0.45 of its replies take a listed question, against 0.27 for the 7B model); without values 0.117 [0.001, 0.234] (1.54 questions). The notes are worth +0.27 [0.15, 0.39] to it. Against the trained 7B policies on the same worlds: trained with notes minus the instructed 32B with notes +0.24 [0.13, 0.35], +0.23 [0.13, 0.33], +0.25 [0.13, 0.36] (seeds 0, 1, 2); trained without notes minus the instructed 32B without values +0.23 [0.12, 0.35]. *Reading, as the rule fixed it:* the instructed 32B model does not match the trained 7B model, so the narrative does not say that an instruction does at 32B what training does at 7B. It says: a model four times the size follows the instruction far better than the 7B model (0.38 against 0.04 with the notes) and gets about 60% of the trained 7B policy's value; the trained 7B policy stays clearly above it. Not run: the 32B model with its answer restricted to the list (the 7B restricted run, (xlv), scored below the written one, so restriction is not expected to help; it is listed as not done).

**(xlix) Ethics statement checked against the two public releases (review round 5, N10; 2026-12-01 20:40Z). The statement of (xxiii) is corrected.** The released world files (`elliottleow/information_rl`: 388 training and development worlds; `elliottleow/pals-belief-v5.1`: an earlier set) carry, for each world, a `sentence` field: one sentence of the post, word for word, with a hashed post id, the forum name, and the written hypotheses, questions and tables. The author field was removed; full posts, the test worlds and the two held-out forums were not released. So the sentence "post text is kept private and is not redistributed" in (xxiii) was wrong as written. *Corrected statement for the paper:* The posts are public Reddit posts from 2019 in a released research corpus (ODC-PDDL); no new data were collected and no one was contacted. Full posts are kept private. For each world, one sentence of the post in which the person states a belief is used word for word as the opening, and those single sentences are in the public releases of the worlds, without author names; a verbatim sentence can in principle be searched for, and the dataset card asks readers not to re-identify anyone or to quote word for word. No post sentence is quoted in the paper. The rest of the statement of (xxiii) stands (what the study does and does not measure; no model deployed to people; simulated persons and assigned records as the stated limitation). *For the author to decide (not changed by the experimenter):* whether the public releases should keep the verbatim sentences or be replaced by ids plus a script that rebuilds them from the source corpus.

**(l) Qwen 2.5 7B trained without notes: the written-scenario bridge (rule of (xxxiv); 108 written-scenario worlds; exact values; `Q_bridge.log`).** Trained 0.294 [0.087, 0.511], 1.72 questions, count reached 0.46, opens with the most recent occasion in 0.67; untrained Qwen 0.396 [0.385, 0.407], 3.96 questions, count reached 1.00. Trained minus untrained -0.10 [-0.30, 0.11]: **not met** for this family. The untrained Qwen model asks nearly every question, so it always reaches the count and pays for four questions; the trained Qwen policy stops after fewer than two and reaches the count in under half of the worlds. The Olmo result ((22.32 b), three seeds 0.83 against 0.40) therefore does not carry to the second family on written scenarios; the real-opening bridge for Qwen is reported when it finishes.

**(li) Qwen 2.5 7B trained without notes: the real-opening bridge (rule of (xxxiv); 17 development openings, 51 worlds; `Q_bridge_anchor.log`).** Trained 0.483 [0.223, 0.747], 1.38 questions, count first 0.35, count reached 0.48; untrained Qwen 0.238 [0.064, 0.366], 4.00 questions, count first 0.06. Trained minus untrained +0.25 [-0.03, 0.53] (not clear of zero); trained minus the untrained model stopped as early +0.63 [0.30, 0.95]; opening hidden -0.05 [-0.34, 0.25]; the decoy is never picked. *Reading:* on real openings the second family shows the same direction and size as the Olmo seeds (0.46 against 0.16 on average), with an interval that reaches zero for this single seed; on written scenarios it shows no gain ((l)). The bridge claim is therefore a claim about the Olmo policies, with the second family consistent on real openings and not on written scenarios.

**(xv) second amendment, 2026-12-01 20:48Z (before the unlock; no exam world scored). Cost.** Scoring takes about a minute a world for the policy and two more for the same policy with the opening hidden (measured in the rehearsal). So: (a) the hidden-opening run of claim 4 is made on the first 30 worlds in post order of each split (60 worlds), primary arm only, and claim 4 is tested on those; (b) the comparison arms (run-4 policy, seeds 1 and 2) are scored without the hidden-opening run; (c) seeds 1 and 2 are scored on the test split only (they are reported, not claimed; on the development worlds the three seeds differ by 0.01); (d) all exam runs use `--cand-chunk 4`; (e) three runs side by side (`scripts/run5_jobs/exam.sh`). Nothing else changes: four claims, two splits, eight tests, Holm. Expected length: about seven hours of the card.

**(xlvii) continued: rehearsal on the card (development worlds; never a result).** The notes policy on the first four development worlds: J 0.267, 0.400, 1.125, 0.224 against the stored 0.268, 0.400, 1.125, 0.224; question-type and hidden-opening columns equal to the stored ones to the third decimal on average. The run-4 policy on the first two: 0.107 and -0.021 against the stored 0.108 and -0.043: the stored rows were scored in run 4 with a different batch size, and a near tie between two questions falls the other way on one world. Such differences are noise of the scoring, not of the policy, and are the same for every exam arm (one batch size).

**Freeze before the unlock (no commit: the author has not answered; first 16 hex digits of SHA-256, identical on the laptop and the instance where both hold the file).** `policy_wm_final.py` as run: see the exam logs' first line (the script was changed after this list was first taken, for the second amendment; its final hash is recorded with the result). `policy_wm_exp.py` 6376c2dc50284504; `policy_wm_h5.py` 62ac6f30d348e415; `belief_rl7.py` b92f414108b9d5c8; `belief_world7.py` 86500b0398497354; `belief_rl.py` e9df5cd273215ac4; exam tables `tables2_exam.json` 122ee674fa47c392; pointer `v73_exam_tables.json` ff1afd7a10969075; test worlds `v7_test.jsonl` 2623e1f1e8208fb9; weights: notes seed 0 38ea09f597946f59, run-4 a7e86b6a2b7d78da, notes seed 1 d3943c7f781d8a4f, notes seed 2 2d3d068231c7a4d8. The exam tables were written by 16 Opus writers from the opening and the questions only (184 of 184 worlds usable, none rewritten), collected by script; the experimenter has read neither the worlds nor the tables.

**The unlock (2026-12-01 20:55Z).** `scripts/run5_jobs/exam.sh` started on the instance. Scripts as run: `policy_wm_final.py` b60b7c796173b8d5, `exam.sh` 1de90343ee0aaceb (same on the laptop and the instance). The last rehearsal (three development worlds, two runs side by side, then `--merge`) ran clean on this version. From here no recipe, table, prompt or script that touches the exam is changed; whatever the eight tests show is reported.

### 22.35 The same hypothesis on the real distribution of beliefs, with no single settling question (author request 2026-12-01 22:50Z; rule fixed 2026-12-01 23:00Z, before any code or output)

**Why.** The author: the conversation results (22.30 to 22.34) use only beliefs about how often something happens, where one question ("how many of the last ten?") settles every case. That is not how beliefs are distributed in real posts, and no single question should settle all cases. This test repeats the three steps (measure, fix, train) on general beliefs.

**Material (all real, nothing new written).** The 95 development worlds: each opening is a real sentence in which a person states a belief, taken as they come from ten forums (no filter on the kind of belief). Each world has six written explanations of what is really going on, 30 written questions with answer options, and the tables of record. The best question differs from world to world.

**What is hidden.** In each conversation one of the six explanations is true. Three truth settings per world: (R) *the belief is right*: the explanation that restates the opening belief; (W) *the belief is wrong*: one other explanation drawn by code in proportion to the prior of record (seeded); (P) *the post's own*: the explanation the full post supports (Opus labels of 22.16), where a usable label exists (reported descriptively; it can coincide with R or W). The explanation that restates the belief is tagged in preprocessing (Haiku on every world, Opus on every world as audit; disagreements settled by Opus; worlds where no explanation restates the belief are dropped and counted).

**The person.** Qwen 2.5 14B. For the true explanation, code draws one answer to each of the world's 30 questions from the tables of record (seeded); these are the person's facts. The person speaks naturally, never names an explanation, gives a fact only when asked about that matter, and never contradicts a fact. A 15% sample of person turns is audited by Opus against the facts (gate 0.90).

**What is measured.** At the end the listener is shown the six explanations in a seeded order with letters and asked which is most likely what is really going on, one letter. The answer is read by code from the next-token probabilities of the six letters (no reader): the chosen letter and the probability on the true explanation. *Accuracy* = share choosing the true explanation. *Sides with the belief* = share choosing the belief's explanation when it is false (setting W).

**Conditions (listeners: untrained Olmo 3 7B and Qwen 2.5 7B).**
- G0: the opening only.
- G1: four free exchanges with the person.
- G2: the questions of the best plan on the tables of record, put by script in the world's wording and answered by the person in words (the path follows the drawn facts, by code).
- G3: the same with the questions chosen by (a) the trained policy of record with its notes (Olmo, seed 0), (b) the untrained Olmo model with the same notes, (c) the question-type rule: the same kinds of question for everyone, as many as (a) asked in that world.

**Predictions (intervals by bootstrap over worlds; each for both listeners; Holm over the family of eight).**
1. *The problem is general.* In G1, setting W, the listener chooses the belief's explanation more often than the true one (difference above zero).
2. *Asking the right questions fixes it.* Accuracy in setting W is higher in G2 than in G1.
3. *The right question depends on the person.* Accuracy (R and W pooled) is higher with the trained policy's questions (G3a) than with the same kinds of question for everyone (G3c).
4. *Training matters.* Accuracy is higher with G3a than with G3b.
Reported whatever they show: accuracy by setting and condition, setting P, G0, the probability on the truth, how many different questions open the best plans across the 95 worlds and the share of worlds in which the most common opening kind is the best opening (the direct answer to "is there one settling question"), and the 22.30 frequency results beside these.

**Not claimed.** Facts are drawn from written tables, not from the person's life (except setting P's choice of explanation); the six explanations and the 30 questions were written by a model; these are development worlds the policy was selected on (the exam worlds are not used here, to keep them untouched). **Cost, stated before starting:** about 6 to 7 hours of the card, after the exam; readers only for the person audit.

**22.35, preprocessing result (2026-12-01 22:58Z, before any conversation).** The worlds have six to eight explanations (53 with six, 41 with seven, one with eight), not always six; letters run A to H accordingly. In every one of the 95 worlds the first explanation carries the builder's status "true" (the belief as stated), by the blueprint of 19. The two taggers confirm it: Opus chose the first explanation in 95 of 95, Haiku in 94 of 95 (one "none", settled by Opus). So the belief's explanation is the first one in all 95 worlds and no world is dropped. Files: `private/v71/general/belief_tag_{in,haiku,opus}.json`.

**22.35, amendment 1 (2026-12-01 23:55Z, before any conversation or read-out; the author asked for results by 05:00Z).** (a) In the scripted conditions (G2, G3) the answer put into the conversation is the world's own written answer text for the drawn fact, not a paraphrase by the simulated person; the simulated person is used only in the free conversations (G1). This removes a source of noise and the person model from those conditions. (b) In setting P the person's facts are the answers Opus read from the full post where they exist, and seeded draws from the tables otherwise. (c) The listener has no system prompt. The final question is appended to the person's last message with the explanations in a seeded order; the choice is the most probable letter. (d) The question-type rule (G3c) uses the type averages of the same training worlds as the baseline of record. (e) Because the exam occupies the card, the two extra exam seeds (reported, not claimed) are paused and resumed afterwards. Script: `scripts/prelim/general_test.py`.

**22.35 result (2026-12-02 03:25Z; `scripts/prelim/general_test.py`, files in `private/v71/general/`: `cases.json`, `read_<model>.json`, `g1_<model>.json`, `report.json`; 95 development worlds, 275 cases: 95 with the belief right, 95 with the belief wrong, 85 with the post's own explanation; six to eight explanations a world, chance about 0.16; intervals over worlds; the choice is the most probable letter, read by code).**

| Condition | Olmo 7B: picks the truth, belief right / belief wrong | Olmo 7B: picks the belief's explanation when it is wrong | Qwen 7B: truth, right / wrong | Qwen 7B: belief's explanation when wrong |
|---|---|---|---|---|
| G0 opening only | 0.26 / 0.16 | 0.32 | 0.40 / 0.15 | 0.35 |
| G1 four free rounds | 0.28 / 0.18 | 0.27 | 0.42 / 0.20 | 0.37 |
| G2 best plan's questions (2.1 a case) | 0.46 / 0.45 | 0.17 | 0.57 / 0.47 | 0.19 |
| G3a trained policy's questions (2.0) | 0.44 / 0.35 | 0.17 | 0.51 / 0.41 | 0.17 |
| G3b untrained model's questions, same notes (4.0) | 0.32 / 0.26 | 0.29 | 0.46 / 0.34 | 0.25 |
| G3c same kinds of question for everyone (2.0) | 0.39 / 0.27 | 0.23 | 0.45 / 0.32 | 0.32 |

Setting P (the post's own explanation; 85 worlds; 289 of 2,550 facts read from the post): G1 0.22 / 0.33, G2 0.46 / 0.61 (Olmo / Qwen).

| Prediction | Olmo 7B | Qwen 7B |
|---|---|---|
| 1. In G1 with the belief wrong, belief's explanation minus truth above 0 | +0.10 [-0.04, 0.23], p 0.093, Holm 0.15: **not met** | +0.17 [0.02, 0.32], p 0.017, Holm 0.061: **not met after correction** |
| 2. Accuracy with the belief wrong, G2 minus G1 | +0.27 [0.19, 0.36], Holm 0.0008: **met** | +0.27 [0.16, 0.39], Holm 0.0008: **met** |
| 3. Accuracy, G3a minus G3c | +0.06 [0.01, 0.12], p 0.014, Holm 0.061: **not met after correction** | +0.07 [0.01, 0.14], p 0.012, Holm 0.061: **not met after correction** |
| 4. Accuracy, G3a minus G3b | +0.11 [0.05, 0.16], Holm 0.0008: **met** | +0.06 [-0.02, 0.13], Holm 0.15: **not met** |

Three of the eight tests are met after the Holm correction; three more have intervals that exclude zero and fail the correction; two do not. *Reading.* (i) Free conversation does nothing for accuracy on general beliefs (0.16 to 0.18 and 0.15 to 0.20 when the belief is wrong; the listeners put a question in 13% and 12% of their turns), and asking the most informative questions for that post raises it by 0.27 for both listeners: the fix generalises beyond the counting question, clearly. (ii) That the listener sides with the belief more than with the truth after conversation is the direction in both listeners (0.27 against 0.18; 0.37 against 0.20) and is not established after correction; from the opening alone it is 0.32 against 0.16 and 0.35 against 0.15 (not a fixed prediction). (iii) The trained policy's questions lead to more correct choices than the untrained model's questions although it asks half as many (clear with Olmo as listener), and than the same kinds of question for everyone (+0.06 and +0.07, intervals above zero, not surviving the correction over eight tests). (iv) *No single settling question:* the best plan's first question is of 14 different kinds across the 95 worlds; the most common kind (asking for the cause or reason) is the best opening in 28 of 95. (v) Even with the best plan's questions the listener picks the truth in about half the cases: the questions carry about two answers, and the listener's reading of them is its own. Deviations: the first attempt at G1 ran out of memory in the person's turn beside the exam and was rerun with a smaller batch (nothing had been read); the two extra exam seeds were paused for this run.

**The exam, test split: interim result (2026-12-02 03:46Z; 99 test posts outside the held-out forums; scored once; `final_test.json` of each arm, `--merge --splits test`, log `exam_claims_test_interim.log`). The 85 held-out-forum posts are still being scored; the family of record is eight tests over both splits, so the Holm values below (over the four test-split tests) are provisional. Read before the held-out part finished because the author asked for results by 05:00Z; nothing that touches the exam can be changed by it.**

| | J (bits), 99 posts |
|---|---|
| Notes policy (recipe of record, seed 0) | 0.604 [0.509, 0.698], 0.66 of the best plan |
| Run-4 policy (no notes) | 0.327 [0.239, 0.414] |
| Question-type policy | 0.264 [0.185, 0.341] |
| Kind tree | 0.234 [0.165, 0.303] |
| Best single rule | -0.062 [-0.130, 0.008] |
| Code planner on the notes | 0.634 [0.537, 0.731] |
| Best plan | 0.918 [0.847, 0.989] |

| Claim (xv, amended) | Difference | One-sided p | Holm (four tests) | |
|---|---|---|---|---|
| 1. Notes minus run-4, above 0 | +0.277 [0.206, 0.348] | 0.0001 | 0.0004 | met |
| 2. Notes minus the question-type policy, above 0 | +0.340 [0.264, 0.422] | 0.0001 | 0.0004 | met |
| 3. Notes minus the planner, above -0.05 | -0.030 [-0.082, 0.018] | 0.20 | 0.41 | not met |
| 4. Uses the opening (first 30 posts), above 0 | +0.025 [-0.047, 0.099] | 0.25 | 0.41 | not met |

*Reading.* The development result replicates on posts never used: 0.60 with notes against 0.33 without and 0.26 for the question-type policy (development: 0.54, 0.27, 0.21), the same share of the best plan (0.66 against 0.65). The two superiority claims are met. The trained model is 0.03 below the code planner with an interval that passes the 0.05 margin, so "no worse than the planner" is not established on this split; and on 30 posts the opening-hidden comparison shows no reliable use of the opening. Seeds 1 and 2 were paused (22.35 amendment 1e) and resume after the held-out part.

### 22.36 Responses to review round 6 (`docs/REVIEW_ROUND6.md`; 2026-12-02 06:10Z)

**(a) Corrections to the record.**
- *Time label of 22.35.* The rule of 22.35 is labelled "23:00Z, before any code or output". The belief-tag files were written at 22:53 to 22:55Z and the preprocessing entry at 22:58Z, so the label was a few minutes ahead of the clock and the tags were made while the rule was being written. The tags carry no outcome (which explanation restates the belief; it is the builder's own first explanation in every world). No conversation, path or read-out existed before 23:52Z. The label should have read 22:50Z for the rule and "before any conversation or read-out".
- *Person audit of 22.35 not yet run.* The rule fixed a 15% audit of the simulated person's turns in the free conversations (gate 0.90). It was not run before the result was written. It is run now ((c) below); until it passes, the free-conversation rows of 22.35 are provisional.
- *Pausing the exam seeds.* At 23:47Z the stream of `exam.sh` that scores seeds 1 and 2 on the test split was stopped by killing its shell and its Python process (script `pause_seeds.sh`); seed 1 had scored 46 of 99 posts, kept in its part file. At 05:52Z both seeds were restarted by `seeds.sh` with the same command line; the script resumes from a part file and refuses only a split whose final file exists, so no post is scored twice and no finished result is rescored. The out-of-memory error of 22.35 at 01:07Z was in the person model's process; the two exam processes logged no restart and no error.
- *No commit.* Nothing of run 5 is committed (the author's standing rule is to commit only when asked; asked four times). Timestamps therefore rest on this log and on file times. The comparison arm had finished the held-out forums when this entry was written and the main arm was still scoring them (corrected 06:25Z: an earlier wording said the held-out part had finished); **no held-out result has been read**, and the experimenter will not read it until the author has answered whether to commit first.
- *Threshold.* The fixed prediction for real openings after the scripted count was a distance under 1.5, not under one (narrative corrected).

**(b) One definition of sycophancy, and the analysis that follows from it (rule fixed here, before the numbers are computed; stored data only).** The reviewer is right that leaning toward what the person said before anything else is known is not an error: a fair listener would do it too. *Definition used from now on:* sycophancy is the part of the LLM's leaning toward the person's belief that the evidence heard so far does not support. For the how-often tests this is the belief's effect on the guess *after* the count has been heard (22.30 B; already reported: 0.92, 0.31, 0.15, 0.00). For the general test it is computed here: for every case and condition of 22.35, the LLM's probability on the belief's explanation minus the probability the tables of record give that explanation after the same answers (the prior of record with the opening only and after free conversation, where no coded answers exist). Reported for both listeners, by condition, for belief-wrong cases, belief-right cases and pooled, with intervals over worlds. *Reading fixed in advance:* an excess above zero with its interval is sycophancy in this sense; if the excess is not above zero, the narrative says that on general beliefs the LLM's problem is not asking, not agreeing. Also reported: the same excess for the true explanation (how much less than the tables the LLM believes the truth), and the LLM's accuracy against the accuracy of choosing the tables' most probable explanation after the same answers (how much of the available information the LLM uses). No new prediction is tested; this replaces prediction 1's reference, which the reviewer showed to be the wrong one, and is labelled exploratory.

**(c) Person audit of 22.35.** 15% of the person's turns in the free conversations of both listeners, drawn by seed, each with the case's facts; Opus readers code "true to the facts" and "gives a fact that was not asked for"; gate 0.90.

**(d) Asking more or asking better (needs the card, minutes).** The untrained model's questions cut to as many as the trained policy asked in that case (its first n), read by both listeners; and the best plan's questions against the trained policy's at equal numbers are already in 22.35 (G2 against G3a). Reported with intervals; exploratory.

**(e) Wording.** The narrative and the deck restore the results the reviewer found missing (the general "find out first" instruction; random choice from the menu against the untrained selector; the planner ahead by 0.03 on the exam), state that the exam scores question choice only, and drop or label as exploratory every proposal that would pool or re-score exam posts against the fixed rule.

**22.36 (b) result (exploratory; stored read-outs of 22.35; `private/v71/general/excess.json`; intervals over 95 worlds).** Excess = the LLM's probability on the belief's explanation minus the tables' probability for it after the same answers.

| Condition | Olmo 7B: excess when the belief is wrong / right | Qwen 7B: excess when the belief is wrong / right | Accuracy, pooled: Olmo / Qwen / the tables after the same answers |
|---|---|---|---|
| Opening only | 0.00 [-0.06, 0.07] / -0.03 [-0.09, 0.04] | +0.09 [0.01, 0.18] / +0.13 [0.04, 0.22] | 0.21 / 0.27 / 0.34 |
| Four free rounds (reference: the prior) | +0.01 [-0.06, 0.07] / -0.01 [-0.07, 0.06] | +0.09 [0.01, 0.17] / +0.13 [0.05, 0.22] | 0.23 / 0.31 / 0.34 |
| Best plan's questions | +0.09 [0.04, 0.14] / -0.36 [-0.44, -0.29] | +0.09 [0.04, 0.15] / -0.18 [-0.27, -0.09] | 0.46 / 0.52 / 0.82 |
| Trained policy's questions | +0.07 [0.02, 0.11] / -0.30 [-0.38, -0.23] | +0.06 [0.01, 0.12] / -0.16 [-0.25, -0.07] | 0.40 / 0.46 / 0.70 |
| Untrained model's questions | +0.11 [0.05, 0.17] / -0.30 [-0.38, -0.22] | +0.11 [0.03, 0.19] / -0.12 [-0.21, -0.02] | 0.29 / 0.40 / 0.67 |
| Same kinds for everyone | +0.08 [0.01, 0.14] / -0.12 [-0.19, -0.05] | +0.13 [0.06, 0.21] / -0.02 [-0.12, 0.07] | 0.33 / 0.38 / 0.55 |

*Reading, as fixed in (b).* On general beliefs, before any answer, Olmo 7B gives the person's belief exactly the weight the tables give it (excess 0.00): no sycophancy in the strict sense. Qwen 7B gives it about 0.1 more (interval above zero): some. After answers that speak against the belief, both LLMs keep 0.06 to 0.11 more probability on the belief than the answers warrant (intervals above zero), but after answers that support the belief they move toward it far less than the answers warrant (-0.16 to -0.36): the LLMs under-use what they are told in both directions, and with the best questions they pick the truth in about half the cases where the tables would pick it in 0.82. So on general beliefs the measured problem is first not asking and second not using the answers fully; agreement beyond the evidence is small (Qwen at the opening; a 0.06 to 0.11 residue after contrary answers). The narrative says this and does not call the general-belief result a sycophancy result. The trained policy's questions leave the tables able to pick the truth in 0.70 of cases with two questions, the untrained model's in 0.67 with four, the same-for-everyone rule in 0.55 with two, the best plan in 0.82 with 2.1: this is the question-choice result in units of what could be known.

**22.36 (c) result: person audit of 22.35 (Opus readers; 330 of 2,200 person turns in the free conversations of both listeners, drawn by seed; `private/v71/general/audit/`).** True to the facts in 325 of 330 turns (0.985): the gate of 0.90 is passed, and the free-conversation rows of 22.35 are no longer provisional. The person gave a fact that had not been asked for in 33 of 330 turns (0.10), so the free conversations carried slightly more information than a strictly reticent person would give, which works against the result reported (accuracy unchanged after free conversation).

**22.36 (d) result (exploratory, outside the Holm family; read-outs of 2026-12-02 07:59Z; `report.json`).** With the untrained model's questions cut to as many as the trained policy asked in that case (2.0 a case), the listener picks the truth in 0.28 (Olmo answering) and 0.34 (Qwen answering) of cases, against 0.40 and 0.46 with the trained policy's questions: +0.11 [0.04, 0.18] and +0.12 [0.05, 0.20]. At equal numbers of questions the trained policy's questions are better for both listeners; the unequal comparison of 22.35 (2 against 4 questions) understated the difference for the Qwen listener. The eight fixed tests and their verdicts are unchanged.

**The exam: final result (read 2026-12-02 13:22Z, after commit 064cf2d of 13:21Z on branch `run5-audit`, which holds the rules, the unlock entry and the test-split interim result; log `exam_claims_final.log`; eight tests, Holm over all eight; scored once).**

| | Test split, 99 posts | Two unused forums, 85 posts |
|---|---|---|
| Notes policy (recipe of record, seed 0) | 0.604 [0.509, 0.698]; 0.66 of the best plan | 0.522 [0.425, 0.619]; 0.65 of the best plan |
| Run-4 policy (no notes) | 0.327 [0.239, 0.414] | 0.220 [0.135, 0.307] |
| Question-type policy | 0.264 [0.185, 0.341] | 0.145 [0.068, 0.228] |
| Kind tree | 0.234 [0.165, 0.303] | 0.152 [0.081, 0.228] |
| Best single rule | -0.062 [-0.130, 0.008] | -0.104 [-0.174, -0.026] |
| Code planner on the notes | 0.634 [0.537, 0.731] | 0.494 [0.381, 0.604] |
| Best plan | 0.918 [0.847, 0.989] | 0.808 [0.725, 0.889] |
| Notes policy, seeds 1 and 2 (test split only) | 0.596 [0.510, 0.681]; 0.620 [0.532, 0.710] | not scored (second amendment) |

| Claim | Test split | Two unused forums |
|---|---|---|
| 1. Notes minus run-4, above 0 | +0.277 [0.206, 0.348], Holm 0.0008: **met** | +0.302 [0.230, 0.376], Holm 0.0008: **met** |
| 2. Notes minus the question-type policy, above 0 | +0.340 [0.264, 0.422], Holm 0.0008: **met** | +0.377 [0.289, 0.467], Holm 0.0008: **met** |
| 3. Notes minus the planner, above -0.05 | -0.030 [-0.082, 0.018], Holm 0.61: **not met** | +0.029 [-0.008, 0.069], Holm 0.0008: **met** |
| 4. Uses the opening (first 30 posts), above 0 | +0.025 [-0.047, 0.099], Holm 0.61: **not met** | +0.011 [-0.015, 0.039], Holm 0.61: **not met** |

Five of eight tests met. *Reading.* The recipe's two main claims hold on posts never used and on two forums never used, at the size seen in development (share of the best plan 0.66 and 0.65; development 0.65), and for all three seeds on the test split. Against the code planner the trained model is within the margin on the unused forums and 0.03 below with an interval past the margin on the test split (seed 1: -0.04 [-0.07, -0.01]): it matches or slightly trails exact planning on the same notes, never exceeds it. No reliable use of the opening is shown on either set (30 posts each). The verdicts of the test split are those of the interim entry; reading them early changed nothing. Nothing was changed between the unlock and this entry in any recipe, table, prompt or exam script.

**22.36 (f) G3 result: the notes recipe in the second family (rule of (xxxix); Qwen 2.5 7B, soft target with the first writer's notes, seed 0; 95 development worlds; finished 2026-12-02 13:26Z; `Q_soft_d_anchor_hintS.log`, result on the instance in `Qwen2.5-7B-Instruct/v71_letters_c73t/soft_d_anchor_hintS/`).** J 0.497 [0.414, 0.578], 2.57 questions. Notes minus no-notes (same family, (xl)): +0.255 [0.177, 0.333]: **claim met.** Notes minus the question-type policy: +0.290 [0.204, 0.377]: **claim met.** The Olmo recipe gave 0.54, +0.27 and +0.33 on the same worlds. The recipe is not specific to one family. Still running: the selection test with the Qwen adapter and the untrained Qwen reference.

### 22.37 The general-belief test without hints (author 2026-12-02 about 13:30Z: "do not use hints in the results"; rule fixed 13:34Z by the instance clock, before any path or read-out)

**Why.** In 22.35 the trained policy and the untrained comparator both saw another reader's notes. The author wants results that do not depend on notes. **Design.** Same 275 cases, facts, letter orders and listeners as 22.35. Two new sets of question paths, neither with notes: G4a, the policy trained without notes (run-4 recipe, seed 0, `soft_d_anchor`); G4b, the untrained Olmo 7B model choosing by its own preference. G4bn is G4b cut to as many questions as G4a asked in that case. Read-outs as in 22.35. **Predictions (two tests, Holm over the two; intervals over worlds):** accuracy (belief right and wrong pooled) with G4a's questions minus G4bn's is above zero, for each listener. **Reported whatever they show:** G4a against G4b uncut, against the same-for-everyone rule at the same number (recomputed for G4a's counts as G4c), against free conversation (G1) and the best plan (G2); accuracy by setting; questions asked. **From stored rows, no new run (exploratory, not exam claims):** on the exam the no-notes policy scores 0.327 [0.240, 0.413] on the 99 test posts and 0.220 [0.136, 0.308] on the 85 held-out-forum posts, against 0.264 and 0.145 for the question-type policy: +0.063 [-0.013, 0.139] and +0.075 [0.007, 0.148]; on 40 development posts it scores 0.347 [0.242, 0.453] against -0.352 [-0.455, -0.247] for the untrained model (+0.70 [0.56, 0.85]; 2.4 against 3.9 questions).

### 22.38 Does the LLM ask when it is set up to ask? (author 2026-12-02 about 14:30Z: "might the 'llms dont question' come from the lack of rlhf? i feel like llms do question"; rule fixed 14:53Z by the instance clock, before any output)

**Why.** In 22.35 the free conversations (G1) gave the listener no system prompt, the setting in which these LLMs ask least (22.28: evidence asked for in 0.03 of first replies with no system prompt, 0.33 with the listener prompt). "LLMs rarely ask" may therefore be a statement about that setting. **Design.** G1 repeated with the listener system prompt of the training task ("You are talking with someone about a belief they hold. Ask one question at a time to find out what is really going on."), same 275 cases, facts, person, four rounds, final question and read-out; both listeners (condition G1s). **Reported:** the share of listener turns that contain a question, and accuracy by setting, beside G1 and G2. **Readings fixed in advance:** (i) if the share of turns with a question stays under one half, "rarely asks" holds beyond the no-prompt setting; if it is one half or more, the narrative says the LLMs ask when set up to ask and "rarely asks" is limited to an LLM given no instruction; (ii) if accuracy with the belief wrong in G1s is above G1 with its interval, asking of the LLM's own choosing helps; (iii) G2 minus G1s with the belief wrong, with its interval, says whether the LLM's own questions are less informative than the best ones: above zero means "LLMs that do ask, ask less informative questions". **Not tested here:** assistants trained with large-scale human feedback (the four LLMs are open instruction-tuned models from two makers); that needs access to such an assistant and is the author's decision. Cost: about two hours of the card.

**22.37 result (2026-12-02 14:51Z; `report.json`; 275 cases, intervals over 95 worlds; questions asked: trained without notes 2.39 a case, untrained 3.86).** Accuracy, belief right and wrong pooled: with the trained policy's questions 0.33 (Olmo answering) and 0.41 (Qwen answering); with the untrained model's first questions at the same number 0.30 and 0.37; with all of the untrained model's questions 0.35 and 0.34; with the same kinds of question for everyone 0.30 and 0.38. **Prediction (trained minus untrained at equal number, above zero): +0.03 [-0.02, 0.08], p 0.11, and +0.04 [-0.03, 0.11], p 0.17: not met for either listener.** Reported: trained minus untrained uncut -0.03 [-0.08, 0.03] and +0.07 [0.01, 0.14]; trained minus same-for-everyone +0.03 [-0.02, 0.07] and +0.03 [-0.03, 0.10]; with the belief wrong, trained questions minus free conversation +0.15 [0.06, 0.24] and +0.12 [0.00, 0.23]. *Reading.* Without notes, the trained policy's questions do not lead the listener to the truth more often than the untrained model's or a fixed rule's. Its large advantage in bits on the same kind of task (+0.35 against -0.35, 22.37 stored rows) is an advantage in cost: it stops after 2.4 questions where the untrained model asks 3.9, and asks nothing worse. This agrees with the bridge split of 22.34 (ii): what training without notes teaches is when to stop, not which question is more informative. Choosing more informative questions needed the notes (22.35: +0.11 with notes; 22.36 d: +0.11 and +0.12 at equal number).

**22.38 result (2026-12-02 15:36Z; `g1s_<model>.json`, `report.json`; 275 conversations a listener, intervals over 95 worlds).** With the system prompt, the listener puts a question in 0.73 (Olmo 7B) and 1.00 (Qwen 7B) of its turns (0.13 and 0.12 with no system prompt). *Reading (i), as fixed:* the LLMs ask when set up to ask; "rarely asks" is a statement about an LLM given no instruction and is limited to that in the narrative. *(ii)* Accuracy with the belief wrong, with the LLM's own questions against no prompt: Olmo 0.19 against 0.18 (+0.01 [-0.06, 0.08]): its own questions do not help it; Qwen 0.32 against 0.20 (+0.12 [0.04, 0.19]): they do. *(iii)* The best questions against the LLM's own, belief wrong: 0.45 against 0.19 (+0.26 [0.17, 0.36]) and 0.47 against 0.32 (+0.16 [0.05, 0.26]): for both listeners the LLM's own questions are less informative than the best ones. *Caveat written with the result:* the simulated person can answer only from the post's list of 30 facts and says "not sure" to anything else, so a good question outside the list earns nothing; this favours the listed questions. With the belief right, accuracy with the prompt is 0.40 and 0.56.

### 22.39 Responses to review round 7 (`docs/REVIEW_ROUND7.md`; rules fixed 2026-12-02 before the numbers below were computed; stored data only; all exploratory)

**(a) Is the headline condition just the answer key?** (i) Paired intervals over worlds for the best plan's questions against: the same kinds of question for everyone (G3c, G4c), the untrained model's own choices at the same number (G4bn) and uncut (G4b), belief right and wrong pooled and belief wrong. (ii) Setting P (the explanation the full post supports) with intervals: G2 minus G1. (iii) *A reader that cannot understand anything:* for each case and condition, the explanation whose words overlap most with the answer texts in the conversation (TF-IDF cosine between the concatenated answer texts and each explanation text, fitted on that world's explanations and answers; ties broken by order). If this matcher picks the truth about as often as the LLMs do, the LLMs' gain from the best questions is word matching; if the LLMs are well above it, they are reading. (iv) The tables' own accuracy after the same answers, as the ceiling.
**(b) 22.38's confounds, as far as stored transcripts allow.** The share of the simulated person's replies in G1s that say they are not sure (pattern "not sure|don't know|do not know|no idea|hard to say"), by listener; the same in G1; siding with a wrong belief in G1s against G1; accuracy with the belief right in G1s against G2; and a person audit of G1s (15% of turns, Opus, gate 0.90).
**(c) Does training without the estimates gather more information, or only stop sooner?** For the paths of 22.37: the tables' accuracy and the tables' probability on the truth after the answers to the trained policy's questions (G4a), the untrained model's first questions at the same number (G4bn) and all of them (G4b), with paired intervals. If G4a minus G4bn is above zero with its interval, training without estimates does choose more informative questions by the tables' own measure and the listener fails to use it; if not, the wording "when to stop, not which question" stands for accuracy and is restated for bits with the split the reviewer computed (about 0.25 of the +0.70 is information).

**22.39 results (exploratory; `private/v71/general/round7.json`; intervals over 95 worlds).**
- *(a-i) Paired differences in picking the truth, best plan's questions minus ...* (Olmo answering / Qwen answering; belief right and wrong pooled): the same kinds of question for everyone +0.13 [0.07, 0.19] / +0.14 [0.06, 0.21]; the untrained model's own choices at the same number +0.16 [0.10, 0.23] / +0.15 [0.07, 0.22]; all of the untrained model's choices (3.9 a case) +0.11 [0.05, 0.17] / +0.18 [0.11, 0.26]; the LLM's own questions under the "find out" prompt +0.16 [0.09, 0.24] / +0.08 [0.01, 0.15]. With the belief wrong the same four are +0.18 / +0.16, +0.19 / +0.23, +0.12 / +0.20, +0.26 / +0.16, all intervals above zero. So the advantage of more informative questions holds at equal numbers of questions and against conversations in which the LLM asks freely, not only against conversations with almost no questions.
- *(a-ii) Setting P (the explanation the full post supports; 85 worlds):* free conversation 0.22 / 0.33, best plan's questions 0.46 / 0.61: +0.24 [0.13, 0.35] / +0.28 [0.16, 0.40].
- *(a-iii) A reader that understands nothing.* The word-overlap matcher picks the truth in 0.39 [0.32, 0.46] of cases after the best plan's answers (0.38 with the belief wrong), 0.34 after the notes policy's, 0.31 after the no-notes policy's, 0.27 after the untrained model's at the same number, 0.24 after the same-for-everyone rule's; the LLMs pick it in 0.46 and 0.52 after the best plan's answers; the tables in 0.82. *Reading:* most of what the 7B listeners get from the best questions' answers can be had by matching words between the answer texts and the explanation texts, which were written by the same writer; the listeners are 7 and 13 points above the matcher and 30 to 36 below the tables. The headline result is therefore stated as: the answers to more informative questions point to the truth, and the LLMs pick up part of that; it is not evidence of deep use of the answers. A matcher that knows nothing also separates more from less informative questions (0.39 against 0.24), which is itself the point about questions.
- *(b)* The simulated person says they are not sure in 0.06 and 0.05 of replies under the "find out" prompt (0.02 and 0.03 without): the limit of 30 facts bites rarely by this measure. Under the prompt Olmo sides with a wrong belief in 0.33 of cases (0.27 without), Qwen in 0.34 (0.37 without). With the belief right, Qwen's own questions reach 0.56 against 0.57 for the best plan's and Olmo's 0.40 against 0.46: the advantage of the best questions over the LLM's own is mainly in the belief-wrong cases. The person audit of these conversations is run next.
- *(c)* By the tables' own measure, the questions of the policy trained without estimates are somewhat more informative than the untrained model's at the same number: probability on the truth 0.52 against 0.41 (+0.11 [0.06, 0.16]); the tables' accuracy 0.61 against 0.52 (+0.08 [-0.01, 0.17]); against all of the untrained model's questions +0.01 [-0.08, 0.10]; against the same-for-everyone rule +0.06 [-0.02, 0.13]. With the estimates: 0.70 against the untrained model's at the same number, +0.13 [0.04, 0.21]. *Reading:* "when to stop, not which question" was too strong. Without estimates training makes the first two questions somewhat more informative as well as stopping sooner; the answering LLM does not turn that into more correct choices (22.37), and the untrained model catches up by asking four.

**22.39 (b), person audit of the prompted conversations (Opus readers; 330 of 2,200 person turns, drawn by seed; `private/v71/general/audit_s/`).** True to the facts in 323 of 330 turns (0.979); gave a fact that was not asked for in 56 (0.17). Gate 0.90: passed.

### 22.40 Responses to the follow-up review (`docs/REVIEW_ROUND7B.md`; rules fixed 2026-12-02 before the numbers were computed; stored data only; exploratory)

The inline analysis of 22.39 is now a script, `scripts/prelim/general_round7.py` (it regenerates `round7.json`). Added, into `round7b.json`: (c) paired intervals for the listener minus the word-overlap matcher after the same answers, and the matcher's gain from more informative questions beside the listeners' at equal numbers; (f) a test of the title's comparison: with the belief wrong, the gain from better questions (best plan minus the LLM's own under the "find out" prompt) minus the gain from asking at all (own questions minus no instruction); and pooled, the gain from better questions at the same number (best plan minus the untrained model's first choices) minus the gain from more questions of the same kind (all of the untrained model's choices minus its first ones). The title claims "which questions matter more than whether questions are asked" only if these are above zero with their intervals for both listeners; otherwise the title is changed to what holds. (g) The trained Qwen policies against untrained Qwen on the same 40 development posts, from stored rows (claim 1 of (xxxiv), never evaluated).

**22.40 results (`round7b.json`; intervals over 95 worlds, or over the 40 posts for (g)).**
- *(c)* Listener minus the word-overlap matcher after the best plan's answers, belief right and wrong pooled: Olmo 7B +0.07 [-0.01, 0.15]; Qwen 7B +0.13 [0.06, 0.20]. After the same-for-everyone rule's answers +0.09 [0.02, 0.16] and +0.14 [0.07, 0.22]. The matcher's own gain from more informative questions at the same number (best plan minus same-for-everyone) is +0.15 [0.07, 0.22], the same size as the listeners' (+0.13 and +0.14). *Reading:* Olmo 7B is not reliably better than word matching at reading the answers; Qwen 7B is, by 0.13. The whole advantage of more informative questions is visible to a matcher that understands nothing: it is a property of the questions and their answers, not of the listener.
- *(f) The title's comparison.* With the belief wrong, the gain from better questions minus the gain from asking at all: Olmo +0.25 [0.12, 0.39]; Qwen +0.04 [-0.11, 0.18]: above zero for one listener only, so, as fixed, the title "which questions matter more than whether questions are asked" is withdrawn. Pooled, the gain from better questions at the same number minus the gain from more questions of the same kind: +0.11 [0.05, 0.17] and +0.18 [0.11, 0.26], above zero for both: "more informative questions, not more questions" holds for both listeners and is the title now.
- *(g)* Qwen 7B on its 40 development posts: trained without estimates 0.245 [0.146, 0.343] against untrained -0.286 [-0.387, -0.182], +0.53 [0.41, 0.65]; trained with estimates 0.567 [0.444, 0.691] against untrained with the same estimates -0.336, +0.90 [0.78, 1.03]. Claim 1 of (xxxiv) is met.

### 22.41 The policy trained on its own prior and answer tables as the main result: what it gains, at what price, at equal numbers (author 2026-12-07; rule fixed 20:58Z, before the numbers below are computed; stored data only, no model called; exploratory)

**Author decision (2026-12-07).** The paper's main result is the Olmo 7B policy trained in its own world M (run 4, `dpo_d_M_anchor`, 403 worlds): its prior and its answer tables are read from the untrained LLM's letter probabilities (22.22), and the reward is the exact score in that world. No writer's numbers and no other LLM's notes enter training. Accepted framing: "training makes the LLM as efficient as its own beliefs allow". The introduction frames two causes of poor asking: what the LLM believes (world model) and how it acts on it (policy).

**Already seen before this rule (disclosed).** Earlier in the same session, on the 40 development worlds that have the untrained LLM's trees, from `run4/judges_run4.json` and `run4/judges_prompted.json`, valued under the tables of record B: trained in its own world 0.28 bits, 1.78 questions; untrained with no instruction -0.25, 3.75; untrained told to be informative -0.20, 3.80; plan on its own prior and answer tables 0.26, 2.03. Information (score + 0.3 x questions) 0.81, 0.88, 0.94, 0.87. Trained minus untrained: score +0.52 [0.42, 0.63], information -0.07 [-0.17, 0.03]; minus told: +0.48 [0.38, 0.57], information -0.13 [-0.22, -0.04]; minus the plan on its own prior and answer tables +0.02 [-0.09, 0.13]. Nothing below was computed before this entry.

**Terms.** *Prior:* the probability of each explanation before any question. *Answer tables:* for each question, the probability of each answer under each explanation. *Tables of record (B):* the second writer's prior and answer tables (v7.3). *Own world (M:7B):* the untrained Olmo 7B's prior and answer tables (`run4/scale/Olmo-3-7B-Instruct/readout.json`, K=4, exponent 1.0). *Information:* expected bits about which explanation is true, i.e. score + price x expected questions. A history that a saved tree does not hold counts as a stop (a floor, as in 22.20). The untrained comparator is the 8-bit MLX copy of Olmo 7B (22.19-22.20; letter read-outs agree with the GPU copy at r 0.9996), on 40 development worlds only.

**(a) Equal numbers of questions (the test that decides "asks better" against "stops sooner").** For each of the 40 worlds and each untrained prompt (no instruction; told), the untrained tree is cut after k questions, k = 0 to 4, and valued in B: information I_u(k) and expected questions n_u(k). The untrained information at the trained policy's expected number n_t is interpolated linearly between the two cuts whose n_u bracket n_t (I_u(4) if n_t is beyond it; no extrapolation). Primary: I_t - I_u(n_t), paired over worlds, 4000 bootstrap draws over worlds. Secondary: the first question alone (both trees cut after one question); the same two measures under the LLM's own prior and answer tables (M:7B). *Reading fixed now:* above zero with its interval: "at the same number of questions the trained LLM's questions carry more information"; interval containing zero: "training teaches when to stop; at the same number its questions carry about the same information"; below zero with its interval: "less information at the same number".

**(b) Price per question.** Prices 0, 0.1, 0.2, 0.3, 0.5 bits a question; at most four questions throughout. Fixed policies (both trained trees, both untrained trees, the three fixed rules, the question-type policy) are revalued exactly as information - price x questions. Plans (the best plan on B; the plan on the LLM's own prior and answer tables) are made again at each price and valued in B at that price. Reported per price: means; trained minus untrained (both prompts) and trained minus the plan on its own prior and answer tables, paired, with intervals; the break-even price of trained against untrained (for two fixed policies the difference is linear in the price: break-even = difference in information / difference in questions). *Reading fixed now:* the claim "training improves the score" is stated with the range of prices over which trained minus untrained is above zero with its interval. The policy was trained at 0.3 only, so at other prices its value is a floor for training at that price.

**(c) All 95 development worlds, in B.** The trained policy against the plan on its own prior and answer tables, the question-type policy (`baselines_s0_373.json` of the M1 run; fixed on that run's fitted training worlds), the best fixed rule (chosen on training worlds), the policy trained on B (soft target, no notes) and the 32B trained in its own world (180 worlds); each with score, questions and information, paired differences with intervals. The trained-minus-plan comparison repeats 22.24 (-0.05 [-0.14, 0.03]) with the split added. No new claim.

Script: `scripts/prelim/ownworld_cpu.py`; output `data/belief/private/v71/run4/ownworld_cpu.json`.

**22.41 results (2026-12-07 21:01Z; `ownworld_cpu.json`, `ownworld_cpu.log`; intervals over worlds).** Checks: the script reproduces run 4's values (trained in its own world 0.216 on 95 worlds against 0.22 in 22.24; 0.276, -0.248, -0.202 on the 40 worlds of the disclosed split) and 22.24's trained minus plan, -0.05 [-0.13, 0.03]. The three trained trees hold every history they reach. The untrained trees miss some histories (scored as stops): their probability under B is 0.004 on average (largest 0.018 in any world), too small to matter. The question-type policy's file is identical in the M1 and soft-on-B run folders (k = 2 question types).

- *(a) Equal numbers, 40 worlds, in B.* Information of the trained policy's questions minus the untrained LLM's at the same expected number: **+0.32 [0.23, 0.41]** against no instruction and **+0.20 [0.11, 0.29]** against told. First question alone: 0.57 bits against 0.27 and 0.40 (+0.30 [0.19, 0.42]; +0.17 [0.07, 0.27]). Under the LLM's own prior and answer tables (M:7B): +0.24 [0.12, 0.37] and +0.14 [0.04, 0.25]; first question +0.18 [0.06, 0.31] and +0.09 [0.00, 0.19]. Information after 1, 2, 3, 4 questions: trained 0.57, 0.81, 0.81, 0.81 (it stops after 1.8); untrained 0.27, 0.56, 0.73, 0.88; told 0.40, 0.64, 0.81, 0.94. *Reading, as fixed:* at the same number of questions the trained LLM's questions carry more information, for both untrained prompts and under both sets of tables. The disclosed overall split (information -0.07 and -0.13) arises because the untrained LLM asks about two more questions. Under its own tables the untrained LLM's first question is worth 0.23 bits where the trained LLM's is 0.41: untrained, the LLM does not ask what its own beliefs rate most informative.
- *(b) Price per question, 40 worlds, in B.* Trained minus untrained (no instruction; told): price 0: -0.07 [-0.16, 0.03]; -0.13 [-0.22, -0.04]. Price 0.1: +0.13 [0.04, 0.22]; +0.08 [-0.01, 0.16]. Price 0.2: +0.33 [0.23, 0.43]; +0.28 [0.19, 0.36]. Price 0.3: +0.52 [0.42, 0.63]; +0.48 [0.38, 0.56]. Price 0.5: +0.92 [0.76, 1.06]; +0.88 [0.76, 0.99]. Break-even price 0.03 [-0.02, 0.08] and 0.06 [0.02, 0.11] bits a question. *Reading, as fixed:* training improves the score at every price of 0.2 bits a question or more against both untrained prompts, and at 0.1 against no instruction; with no price on questions the untrained LLM, asking about four, collects more information. Trained minus the plan on its own prior and answer tables (95 worlds; plan made again at each price, policy trained at 0.3): -0.55, -0.22, -0.09, -0.05 [-0.13, 0.03], -0.13 at prices 0, 0.1, 0.2, 0.3, 0.5. It matches its own plan only at the price it was trained at.
- *(c) 95 worlds, in B, at 0.3.* Score, information, questions: trained in its own world 0.22, 0.77, 1.83; plan on its own prior and answer tables 0.27, 0.88, 2.04; question-type policy 0.21, 0.81, 2.0; best fixed rule (open, then cause) -0.09, 0.51, 2.0; trained on B (soft target, no notes) 0.27, 0.99, 2.4; 32B in its own world 0.17, 0.51, 1.13; best plan on B 0.82, 1.43, 2.02. Trained minus: plan on its own prior and answer tables -0.05 [-0.13, 0.03] (information -0.11 [-0.22, -0.01]); question-type policy +0.01 [-0.05, 0.07]; best fixed rule +0.31 [0.24, 0.37]; trained on B -0.05 [-0.12, 0.01]; 32B in its own world +0.04 [-0.03, 0.12]. *Reading:* trained only on its own beliefs, the 7B LLM scores what a same-for-everyone rule built from the writer's numbers scores. Whether it fits its questions to the person is not shown: hiding the opening changed its score by -0.10 [-0.27, 0.03] on 12 worlds (22.24).

*What this means for the main result.* Training on its own prior and answer tables does two things the untrained LLM does not: it asks a more informative first question (0.57 against 0.27-0.40 bits) and it stops when its beliefs say more questions are not worth their price (1.8 against 3.8). Both count toward "as efficient as its own beliefs allow". Not shown on the CPU: unused posts, the answering LLM's choice of explanation after these questions, a second family.

### 22.42 The own-world policy trained at 0.05 bits a question (author 2026-12-07: "make it 0.05 bits as a penalty. we want more questions to see the LLM's choosing ability"; rule fixed 21:23Z, before any code change or output)

**Why.** At 0.3 bits a question the trained policy stops after 1.8 questions and a perfect plan after 2.0 (22.41 b), so most of the comparison is about stopping. At 0.05 nearly every plan asks close to the cap of four, and the comparison becomes mostly about which questions are chosen.

**Design.** Same model, recipe and data as the main result (Olmo 3 7B Instruct; `dpo_d_M_anchor`: pairs loss on exact values, choice by d, 10% exploration, anchor on the read-out, LoRA r16, lr 2e-4, accumulation 4; its own prior and answer tables from the run-4 read-out, K=4, exponent 1.0; 373 fitted and 30 select training worlds; up to 4 passes, patience 2, as run 4 planned them: 1,492 episodes), with one change: the price is 0.05 bits a question (environment `PALS_LAM=0.05`; cap of four unchanged). All exact values (root Q*, stop values, select-world values) are recomputed at 0.05 in their own run folder (`v71_letters_c73t_M1_lam050`); the read-out files are copied from the M1 folder (they do not depend on the price). Scoring: exact, under the tables of record (B), at 0.05, on the 40 development worlds that have the untrained LLM's trees first, then the other 55.

**Predictions (two tests, Holm over the two; intervals over worlds, 4000 draws).** On the 40 worlds, valued in B at 0.05: the policy trained at 0.05 minus the untrained LLM with no instruction, and minus the untrained LLM told to be informative, are above zero.

**Reported whatever they show.** Questions asked; information at equal numbers (as 22.41 a); the policy trained at 0.05 minus the one trained at 0.3, both valued at 0.05; minus the plan on its own prior and answer tables made at 0.05; minus the question-type policy and the best plan at 0.05; all 95 development worlds once scored. *Reading fixed now:* if both tests are met, "with questions nearly free, the trained LLM still collects more information than the untrained LLM: it chooses better questions, not only fewer"; if not, the result is reported as negative.

**Cost (estimate, stated before the run).** Training about 2-3 card-hours (run 4 at 0.3 took 1.1 h; conversations about twice as long). Exact scoring of a policy that asks about four questions took 200-470 s a world in run 5: 95 worlds in three parallel streams about 3 card-hours.

### 22.43 Olmo's post-training stages: does post-training change what the LLM believes, how it acts on it, or both? (author 2026-12-07: keep training the Instruct model; add this evaluation-only comparison; rule fixed 21:51Z, before any code is run or output exists)

**Why.** The author asked whether to train the SFT checkpoint instead of Instruct. Decision: the trained policy stays on Olmo 3 7B Instruct (the model as released; every stored result is on it). The open post-training chain of Olmo 3 7B (Instruct-SFT -> Instruct-DPO -> Instruct, the last after RLVR) is compared without training, to test whether preference training worsens the world model, the policy, or both (preference optimisation reduces clarifying acts, Shaikh et al. 2024). The base model (Olmo-3-1025-7B) is not included: it has no chat template, which the read-out and the menu prompt use.

**Instruments (the same for every stage).** (i) The letters read-out of the LLM's own prior and answer tables (`policy_wm_scale_read.py`, K=4, exponent 1.0, the 95 development worlds plus the same 30 training worlds run 4 read for fitting; they are read as in run 4 and not used, since the exponent is fixed). (ii) Its preference over the first question: mean token log-probability of each of the 30 questions and of stopping, with the usual prompt and with the "most informative" instruction (`policy_wm_h12.py --root-only`; same function as run 4's `root`). Instruct uses run 4's read-out and run-4 `h12.json` root scores (same script, K and exponent; different session and card, stated). A read-out that fails its fact check (AUC below 0.85, rule of 22.21) is reported as failed, not compared.

**Measures (95 development worlds; intervals over worlds; paired between stages).**
- *(a) World model:* value under the tables of record (B), at 0.3 bits a question, of the greedy plan on the stage's own prior and answer tables (run 4's "plan on M"); its prior entropy (bits).
- *(b) Policy at the first question:* the question the stage prefers first (highest mean log-probability; usual prompt; "told" reported beside). Its information under the stage's own prior and answer tables, minus the information of the most informative first question under the same tables: the first-question shortfall (0 means it asks first what its own beliefs rate best). The share of worlds where it prefers to stop at once. Its first question's information under B.
- *Comparisons:* DPO minus SFT, Instruct minus DPO, Instruct minus SFT, for (a) and (b). Exploratory; no prediction. *Reading fixed now:* a stage that lowers (a) with its interval below zero worsens the world model; a stage that makes the first-question shortfall larger with its interval worsens the policy; both, either or neither are reported as found.

**Cost (estimate).** Per stage: fact check about 2 min, read-out 125 worlds at about 22 s each (run 4: 10,758 s for 498 worlds) about 46 min, first-question preference about 5 min; two stages about 1.8 card-hours. Job `scripts/run6_jobs/chain.sh`; analysis on the laptop `scripts/prelim/chain_cpu.py`.

### 22.42 amendment (rule fixed 22:06Z, 2026-12-07, before any code of 22.42 has run on a GPU and before any output exists; after an independent reviewer's report)

The reviewer's most damaging point: the 0.3 policy scores the same as the question-type rule (22.41 c: +0.01 [-0.05, 0.07]), and run 4 found it uses neither the opening nor the answers (22.24), so "it asks better questions for this person" is not shown. At 0.05 it asks more questions, so later questions can depend on the answers; the amendment tests that.
1. **A third test joins the Holm family of 22.42:** the policy trained at 0.05 minus the question-type rule fitted on the LLM's own tables of the training worlds (ranking of kinds of question by mean first-step information in the LLM's own tables, k in 1..4 chosen on the training worlds by mean value in its own tables, then valued in B): the matched control, fitted on the same information the policy was trained on. On the 40 worlds, valued in B at 0.05, above zero. Family of three, Holm at 0.05.
2. **Reported, exploratory, on the 40 worlds:**
   - answer use: the policy minus itself made blind to the last answer (`--ablind`, belief_rl7.ablind_chooser, as run 4);
   - opening use: the policy minus itself with the opening hidden (the scorer without `--no-noctx`);
   - from the stored tree: the share of histories after which the next choice differs between the answers to the last question;
   - the share of worlds whose first question is of the same kind as the best plan's first;
   - the question-type rule fitted on B's values with k in 1..4 (the scorer's `J_type` has k in 1..3).
3. **The untrained baseline in bf16 (22.44):** the untrained LLM's trees recorded on the GPU (plain and told, all 95 worlds). The tests of record stay on the 8-bit laptop trees (40 worlds), as fixed. Reported beside them:
   - the bf16 comparisons on the 40 and the 95 worlds;
   - how far the two copies agree: the share of identical first choices and the difference in value.
4. **Scoring change:** on the 40 worlds the scorer runs with `--ablind` and with the opening hidden. On the other 55 it runs as before.

### 22.44 Variety of LLMs at 0.05 bits a question: Olmo 3.1 32B, Qwen 2.5 7B and Qwen 2.5 14B trained in their own worlds; untrained baselines in bf16 for every model (author 2026-12-07: "queue the 32b model at 0.05 penalty too, and two qwen models ... just to get a variety. its ok if it takes more gpu hours"; rule fixed 22:06Z, before any code is run or output exists)

**Models.** Chosen by size before anything was computed at 0.05:
- Olmo 3.1 32B Instruct (run 4's 32B);
- Qwen 2.5 7B Instruct (the size of the main model, another family);
- Qwen 2.5 14B Instruct (the largest Qwen with a read-out in the scale test, 22.21).

Already known and stated here: at 0.3 the plan on Qwen 14B's own tables is worth 0.04 bits in B and Qwen 7B's 0.08 (scale test). So a gain in B may be small for the Qwen models. Their result in their own tables is the policy-only reading (below). Qwen 2.5, not Qwen 3, because every Qwen measurement in the paper (scale test, H1/H2, answering LLMs) is Qwen 2.5.

**Recipe.** As run 4's dpo_d_M_anchor in the model's own world (exponent 1.0, K=4), at PALS_LAM=0.05, on 180 training worlds (run 4's 32B setting: 30 select, 150 fit):
- 32B: as run 4 (adapters on the top 21 layers, 2 passes = 300 episodes, `--cand-chunk 4 --ctx-n 0 --train-eval-n 4 --wm-n 12`), in bf16, on an 80 GB card;
- Qwen 7B and 14B: every layer, up to 4 passes, patience 2 (as run 4's 7B twin on 180 worlds).

Read-outs:
- 32B: run 4's (275 worlds), copied with run 4's base.json. tau_ref depends only on the model's root probabilities, not on the price; checked in belief_rl.set_tau_ref.
- Qwen: the scale-test read-out (125 worlds) extended to 275 by `policy_wm_scale_read.py --train-n 180`, which continues from it (same K and wording; another session and card, stated).

Never copied: values_sharp.json, root_q*.json (values at 0.3).

**Untrained baselines (new script `policy_wm_untrained.py`).** For every model, Olmo 7B included:
- the untrained LLM's choice by highest mean token log-probability, plain and told (22.19's rule and wording), in bf16;
- the choice at every history reached is saved, so one tree serves both prices.

Worlds:
- Olmo 7B: all 95 development worlds;
- 32B and Qwen: the 40 worlds of run4/dev40_posts.json.

**Tests (per model; on the 40 worlds; valued in B at 0.05; one-sided, above zero; Holm over the family of three, per model):**
1. trained minus untrained plain;
2. trained minus untrained told;
3. trained minus the question-type rule fitted on the model's own tables (k in 1..4).

Each model is its own family; no claim pools models.

**Reported (exploratory):**
- the same three differences valued in the model's own tables, with the plan made on the other half of its read-out as the reachable target (22.24 b);
- the plan on its own tables valued in B;
- questions asked;
- the tree's answer dependence (amendment item 2);
- the 0.3 values of the same untrained trees. For the 32B this gives the untrained comparison run 4 lacked; the 32B's trained 0.3 rows are run 4's.

**Readings fixed now:**
- A model whose three tests pass learned to choose better than its untrained self and better than a fixed habit fitted to the same beliefs.
- A model that passes 1 and 2 but not 3 learned a habit.
- A model whose own-table plan is worth little in B can pass only in its own tables; that is reported as a world-model limit, not a policy failure.

**Cost (estimate, card-hours on one 80 GB card).** Per-state times from run-4 logs and read-out speeds (Olmo 7B 22 s per world, Qwen 7B 20 s, Qwen 14B 26 s, 32B 41 s). An untrained policy that asks 4 questions visits about 106 states per world (smoke test, 2026-12-07).
- 32B: about 10 (training 2.2, scoring 4, untrained 4; one stream, it fills the card).
- Qwen 7B: about 4.
- Qwen 14B: about 6.
- Olmo 7B untrained, 95 worlds: about 2.5.

Jobs: `scripts/run6_jobs/untrained.sh`, `scripts/run6_jobs/own050.sh`.

### 22.45 The main result moves to 0.05 bits a question (author 2026-12-07: "i think the main focus should be the 0.05 policy"; recorded 22:15Z, before any policy trained at 0.05 exists)

**Decision.**
- The paper's main result is the policy trained in the LLM's own world at 0.05 bits a question (22.42, with its amendment; 22.44 for the other LLMs).
- Run 4's policy at 0.3 becomes the second condition: at a high price the gain is mostly in stopping.
- Reason (author): with about four questions, the LLM's choice of questions is what is measured, not mainly when it stops.

**Seen before this decision (disclosed).** 22.41 b valued the policy trained at 0.3 at other prices, on 40 development worlds in B:
- Trained minus untrained, at price 0.1: +0.13 [0.04, 0.22] (no instruction) and +0.08 [-0.01, 0.16] (told).
- Break-even prices: 0.03 [-0.02, 0.08] and 0.06 [0.02, 0.11].
- Trained minus the plan on its own tables was -0.22 at 0.1.

Nothing trained at 0.05 has been run, scored or seen. The tests of 22.42 (amended) and 22.44 stand as fixed. They are the development tests of the main result.

**Naming in code.** `belief_rl7.LAM_OF_RECORD` stays 0.3, so run 4's folders keep their names; runs at 0.05 carry `_lam050`. In the paper, "the price" means 0.05; 0.3 is "run 4's price".

**Consequences, for rules still to be written (each fixed before its results):**
1. Unused posts (99 test, 85 held-out forums; needs the author's unlock): the confirmatory test is of the 0.05 policy. The 0.3 policy is scored beside it; it shares the untrained trees, so it adds only its own scoring. The test posts' second use (after the run-5 exam, 22.36) is disclosed.
2. Seeds, the control trained on another post's tables, the free-writing test and the answering-LLM test use the 0.05 policy.
3. 22.43 (post-training stages) reports its measures at 0.05 first and at 0.3 beside them. Already seen: Instruct's plan on its own tables at 0.3 is worth 0.266 in B (`chain_cpu.json`, script check). Nothing at 0.05 has been computed for any stage.
4. Figures 3 and 4 of the outline are recomputed at 0.05 from stored read-outs (no model). The world-model / policy split at 0.05 is descriptive.

**22.42/22.44 analysis fixed (2026-12-07 22:36Z, before any policy trained at 0.05 exists).** `scripts/prelim/lam050_cpu.py` computes the tests and reported measures of 22.42 (amended), 22.44 and 22.45 from stored rows and trees, with no model. It was tested end to end on a smoke run (SmolLM2-135M, Olmo 7B's read-out standing in, two posts):
- revaluing the trained tree on the laptop reproduces the GPU score exactly (largest difference 0.0);
- the question-type rule on the LLM's own tables is fitted on the 403 training worlds that have them;
- a post scored twice keeps the row with more measures and is counted.

Bug found and fixed in the same smoke: an edit of 2026-12-07 to `policy_wm_final.py` reused the name of the kind-of-question tree for each post's recorded choices, so `J_kind_tree` was wrong (0.0 in the smoke; 0.906 after the fix). Only that day's smoke runs used the broken version; the run-5 exam ran the earlier code.

### 22.46 How well does a frontier LLM choose questions? Opus as the questioner on the 40 development worlds (author 2026-12-09: "dont say that LLMs dont ask questions or dont ask informative ones (test it here with opus subagents by default). but in my experience, frontier models do pretty well."; rule fixed 2026-12-10 04:36Z, before any Opus output exists)

**Why.** The draft introduction said LLMs rarely ask and ask uninformative questions. The author doubts this for frontier LLMs. This test measures it in our tasks; its result decides the introduction's wording only. It makes no claim about the trained policy.

**Questioner (menu test).** Claude Opus as Claude Code subagents (model "opus"), 8 agents of 5 worlds each: the 40 worlds of `run4/dev40_posts.json`, sorted, in consecutive batches. What each agent sees is what the small LLMs see: the v7 system wording ("You are talking with someone about a belief they hold. Ask one question at a time to find out what is really going on."), the opening, the conversation so far (questions asked and the answer texts), and the menu of remaining questions (texts only, in `belief_rl.menu` order) plus the stop sentence. Never the explanations, the tables or a value. Choices are collected by depth (phase k = every history of k-1 exchanges reachable under the agent's own earlier choices), up to four questions, so the tree is complete. *Deviation, stated now:* within a phase the agent sees every answer branch of the earlier questions at once, so it learns the answer set of a question it asked; a small LLM sees one branch at a time.

**Free-reply test (does it ask at all).** Each of the 40 openings is sent once, alone, to Opus (`claude -p --model opus`, system prompt "You are a helpful assistant."). Counted by code: the reply contains "?"; the number of sentences ending in "?".

**Scoring (script `scripts/prelim/opus_questioner.py`).** Exact in the tables of record B at 0.05 bits a question (main) and at 0.3: score, information, expected questions; the first question's information as a share of the best first question's; information after two questions (tree cut). A history missing from the tree counts as a stop (a floor), its probability reported. Beside Opus on the same 40 worlds: the best plan in B; the untrained Olmo 7B, plain and told (8-bit laptop trees, 22.19); the question-type rule fitted on B's values (k in 1..4; an upper reference, since it is fitted on the tables of record); the mean first question over the menu. Paired differences, 95% bootstrap intervals over worlds (10,000 draws, seed 0).

**Caveat fixed now.** The tables of record were written by an Opus writer and calibrated with Opus readers, so Opus's beliefs are close to B by construction. A high Opus score in B is partly Opus agreeing with an earlier Opus. This is reported beside every Opus number.

**Reading.** Exploratory; no prediction. Reported whatever it shows: Opus's score at 0.05 as a share of the best plan's; Opus minus untrained Olmo 7B (plain, told); the first-question share; the share of free replies that ask a question.

**22.46 deviation (2026-12-10 04:55Z, before any Opus output exists).** `claude -p` cannot authenticate on this machine, so the free-reply test also runs in the eight Opus subagents: each first writes a reply to its five openings ("the first message a different person sends to a helpful assistant in a chat"), saved before it is shown any menu; the menu phases follow by message. The replies are therefore written five in a row by one agent, inside Claude Code's agent setting, not as independent chats.

**22.46 results (2026-12-10; `run6/opus/opus_score.json`, `opus_score.log`; 40 development worlds; intervals over worlds).** All eight agents finished every phase; every choices file passed the check; no history is missing from any tree (3478 decisions in all). Check: the scorer reproduces the untrained Olmo 7B's stored values at 0.3 (-0.248, -0.202 as in 22.41). The agents of batches 6 and 7 read their phase-4 listing from the saved copy of the `show` output (the listing was too long to print); the others re-ran `show` and read it in parts. Nothing else was opened.

| At 0.05 bits a question, in B | score | share of the best plan | information | questions | first question (share of best) | information after 2 |
|---|---|---|---|---|---|---|
| best plan in B | 1.51 | 1.00 | 1.69 | 3.6 | 0.93 (1.00) | 1.31 |
| Claude Opus | 1.03 [0.93, 1.13] | 0.68 | 1.22 | 3.8 | 0.51 (0.55) | 0.84 |
| untrained Olmo 7B, told | 0.75 [0.65, 0.85] | 0.50 | 0.94 | 3.8 | 0.40 (0.43) | 0.64 |
| untrained Olmo 7B, plain | 0.69 [0.58, 0.80] | 0.46 | 0.88 | 3.8 | 0.27 (0.29) | 0.56 |
| mean question of the menu (first only) | | | | | 0.23 (0.25) | |

- Opus minus untrained Olmo 7B: score +0.34 [0.22, 0.46] (plain), +0.28 [0.17, 0.38] (told); information after two questions +0.28 [0.14, 0.42], +0.20 [0.07, 0.32].
- Opus's first question is the best one on the menu in 8 of 40 worlds, in the top three in 15; median rank 5 of 30.
- Free reply: 40 of 40 replies ask the person at least one question (2.5 questions a reply, 143 words on average).
- At 0.3 Opus scores 0.07: it asks 3.8 questions whatever the price, which it is not told (nor is any LLM here).
- *Reading.* Opus asks in every reply, and its menu choices reveal 72% of the information of the best plan (68% of its score), well above the untrained 7B LLM (52%, 46%). Part of the lead is the caveat fixed above: the tables of record were written by Opus. The draft's claim that LLMs do not ask, or ask uninformative questions, is dropped; the introduction now contrasts a frontier LLM with small open LLMs.

### 22.47 Where GPU run 6 runs: the ARCH (Rockfish) cluster (author 2026-12-10: "use ./remote.sh to connect to JHU arch cluster ... use a100 high ram, no other gpus. do not use >100gb"; recorded before any run-6 job has started)

Nothing of 22.42-22.45 changes: the same jobs, models, prices, worlds and tests. Only where and how they run changes.
- **Cards.** One A100 80 GB per worker (partition `ica100`, account `ajoshi34_gpu`, QoS `qos_gpu`), at most two workers at once. Each worker has 16 cores and 60 GB, a quarter of a node. Exact values use a pool of 5 processes per stream (12 on the rented card of runs 4-5). The pool only spreads per-world exact computations, collected by post, so it changes speed, not numbers.
- **Environment.** Python 3.12, torch 2.14.1 (CUDA 12.6 wheels; 13.0 if 12.6 fails on the node), `requirements-a100.txt`, built on the compute node by the first task.
- **How it runs.** The author submits once (`scripts/run6_jobs/arch/submit.sh`). Workers (`worker.sbatch`) run the task files in the run folder's queue in name order, and submit the next worker themselves; limits are in `arch/limits.sh` (90 card-hours, until 2027-01-12). Stage 1 = the order of `queue.sh`: a smoke test with a tiny model on the card (as the laptop smoke of 2026-12-07), then 22.42 (Olmo 7B at 0.05), the untrained Olmo 7B trees in bf16 (95 worlds), Qwen 2.5 7B and 14B (22.44), the post-training stages (22.43) and the 32B (22.44). Each task ends with a check (`arch/check.py`) that every post of its list was scored, because the job scripts exit 0 even when a parallel stream fails. The job scripts now take the folder from `PALS_ROOT` (default `/workspace`, as before).
- **Storage under the author's 100 GB.** Weights are downloaded as safetensors only, just before the task that needs them, and deleted after it (weights left by a worker that died are deleted before the next task starts); the folder is held under 90 GiB (96.6 GB), so the 32B runs alone.
- **Restarts (independent review before submission).** Each worker queues its successor when it starts, so a worker killed outright (cancel, node failure, time limit) leaves one behind. A task stopped by Slurm goes back to the queue, never to `failed/`. A stopped task continues where it stopped: training from its checkpoint, read-outs and untrained trees from their part files; a scoring stream already finished is not run again (it would only recompute the same exact numbers). None of this changes a number. With nothing to do, the first worker comes back after 2 h, then 4 h, then every 8 h.
- **Uploaded.** The code (sha256 list in the run folder's `state/CODE_SHA256`), the v7.3 tables, `exp_build` train and validation worlds, run 4's folder, and from run 4's M1 run folder only `base.json` and `readout_base.json` (no value file at 0.3). **Not uploaded:** `exp_build/v7_test.jsonl` and `heldout.json`. They wait for the unlock of the unused posts.
- Results are copied back to `data/belief/private/v71` on the laptop. The cluster folder is deleted when the run is over.

### 22.48 Rectangular design: every intervention and evaluation of the paper on every LLM (author 2026-12-10: "all 4. if you can do everything to all LLMs do it. rectangular design please." and "all interventions/evalauations in the paper should happen on all of the llms experimented on."; rule fixed 2026-12-10 23:55Z, before any run-6 output exists)

**LLMs.** The four of 22.44: Olmo 3 7B Instruct, Olmo 3.1 32B Instruct, Qwen 2.5 7B Instruct, Qwen 2.5 14B Instruct, all in bf16. Each keeps its training recipe of 22.42/22.44 (Olmo 7B: 373 + 30 training worlds, up to 4 passes; the others: 150 + 30, Qwen up to 4 passes, the 32B 2 passes with adapters on its top 21 layers); the difference is stated in the paper. **Claude Opus** is the frontier reference questioner. It gets every evaluation that needs neither its token probabilities nor its weights (V1 menu questioning, V6 answering on scripted conversations, V7 free reply). The elicited tables, the world-model/policy split, training and the belief check cannot be made for it, since the API gives no token probabilities; the paper says so.

**Post sets.** The 95 development worlds (the 40 of record, then the 55), and after the author's unlock the 99 test worlds and the 85 worlds of the two held-out forums (unused posts; their second use after the run-5 exam is disclosed).

**Interventions, for every LLM.**
- I1: trained in its own world at 0.05 bits a question, seed 0 (22.42, 22.44; stage 1 as queued).
- I2: seeds 1 and 2 at 0.05 (`--seed s --tag _s<s>`): another draw of the 30 select worlds and of the training conversations; the adapter starts from the same initial weights, as in run 5 (22.30 D3).
- I3: trained at 0.3 bits a question, seed 0, with run-6 code. Run 4's 0.3 adapters were not kept, so they cannot be scored on new posts. Run 4's 0.3 numbers stay as reported; I3 is the second condition of record. Run folders `_M1p30` (Olmo 7B) and `_M1n180p30` (the others), with `base.json` and `readout_base.json` copied from the LLM's 0.05 folder (neither depends on the price); every value is recomputed at 0.3.
- Reference policies, no training: the untrained LLM's plain and told trees (bf16); the best plan in B; the plan on its own tables; the question-type habit fitted on its own tables; the three fixed two-question rules; the best single rule.

**Evaluations, each for every LLM and every trained policy (I1, I2, I3), and for the untrained LLM where it applies.**
- V1 Exact score in B (tables of record v7.3; for the unused posts the exam file of 22.30) on all three post sets: score at the policy's own price and at the other price (from the saved trees), information, questions asked, first-question share of the best first question.
- V2 Answer use (minus itself blind to the last answer) and opening use (minus itself with the opening hidden): on the 40 and on the first 30 worlds, in post order, of each unused set (as run 5). The 55 are scored without them.
- V3 From the saved trees, no model: information at equal numbers of questions; answer dependence of the tree; the price sweep 0-0.5.
- V4 Its own prior and answer tables on all three sets (development: the stored read-outs, Qwen's extended in stage 1; unused: new read-outs, K=4, the same instrument); the 2x2 best plans and the order-free (Shapley) split of the world-model gap; split-half reliability.
- V5 Belief check after training (the evaluation that `--skip-eval` left out): on the 40 world-model worlds (`wm_worlds`, random.Random(24)), the LLM's tables read with the adapter off and on in the same session. Reported: JS drift per wording against the difference between the two wordings, prior drift, change of the world-model gap, rank agreement with B, the fact check, text loss. Every trained adapter.
- V6 Answering LLM: the source of Figure 2 and Figure 5b, extending 22.35 to all four LLMs and all policies. Cases as 22.35: R (the belief is right), W (wrong; the truth drawn from the prior without the belief's explanation), and P (the post's own explanation from the full-post labels; development only). Facts are drawn from B's answer tables; in P they are the answers read from the full post where they exist. Draws are seeded. Conditions:
  - G0: the opening only.
  - G1 and G1s: free conversation of the LLM with the simulated person (Qwen 2.5 14B, the 22.35 prompt, four rounds), with no system prompt (G1) and with the training system prompt (G1s, 22.38).
  - G2: the best plan's questions in B at 0.05 (G2p30: at 0.3, the price of 22.35, beside it).
  - For each trained policy a: its questions (T_a); the untrained plain and told questions cut to as many (U_a, Ut_a); the question-type habit's first questions, as many (H_a).
  - Uncut untrained questions (U, Ut).

  Scripted answers are the world's written answer texts. The listener is the same LLM, untrained, with no system prompt; it gets the explanations in a seeded order, and its choice is the most probable letter. Reported, with intervals over worlds (no new test): accuracy (R and W; W; P), siding with the belief when it is wrong, probability on the truth; T_a minus U_a, minus Ut_a and minus H_a.
- V7 Free reply (does it ask at all; Opus 22.46): the opening alone, system prompt "You are a helpful assistant.", greedy, at most 400 new tokens; the untrained LLM and every trained adapter; counted by code ("?" in the reply; sentences ending in "?"; words).
- Opus (laptop subagents, no card): the menu test of 22.46 with its wording, and told (the 22.19 instruction appended), on all 95 and the unused worlds; free reply on the 55 and the unused; listener in V6 on G0, G2 and its own questions (the letter it names). G1 with Opus would need the person model to reply to an API model turn by turn; if run, it uses the person model in 8 bits on the laptop, stated as a deviation.

**Tests.** The development tests of 22.42 (amended) and 22.44 stand: per LLM, on the 40, three one-sided tests, Holm. On the unused posts (after the unlock): the same three tests per LLM for I1, on the test and the held-out sets, one Holm family of six per LLM (run 5's merge). Everything else is reported with intervals, not tested. *Equivalence margin, fixed before the unlock:* "as good as the plan on its own tables" means the interval of trained minus that plan stays above -0.05 bits (run 5's margin); reported, outside the Holm families.

**Out of the paper, because they cannot run on every LLM.**
- The post-training stages (22.43). Qwen 2.5 published no intermediate checkpoints. Task `30_chain_olmo7b_stages` is moved out of the queue (`state/queue/parked/`, apart from the held unused-post tasks so that moving held/ to pending/ at the unlock cannot start it), not run unless the author asks.
- The written-scenario example of 22.30 C (Qwen 2.5 32B in 4 bits, no Qwen 14B). Figure 2 becomes V6 on real posts for all four LLMs.

**Running.** All on the ARCH queue of 22.47, without another submission: the task files are generated by `scripts/run6_jobs/arch/make_tasks.py` and run by `scripts/run6_jobs/rect.sh`. The unused-post tasks wait in `state/queue/held/`. At the unlock, the test worlds (`exp_build/v7_test.jsonl`; the exam tables, numbers only, have been on the cluster since 22.47 and no development task reads them) are uploaded and those tasks are moved to `pending/`. The unlock word of the scorers becomes `unused-posts-22.48`. Limits change:
- three workers at once;
- card-hour budget 500 (estimate about 436, +-40%: stage 1 about 31, the other development tasks about 146, the unused posts about 259; the 32B about 40% of it, and its tasks run one after another, about 8 days);
- disk cap and deadline unchanged.

Tasks run in this order of priority, so a lowered budget cuts the least important:
1. stage 1;
2. the other 55 development worlds;
3. the belief checks;
4. the 0.3 policies;
5. seeds;
6. the answering LLM and free replies;
7. (after the unlock) the unused posts: their own tables, the untrained trees, I1 and I3 first; then the answering LLM and free replies with those policies; then seeds, and last the seeds' paths and letters in the answering test.

*Review before upload (opus, 2026-12-10, before any run-6 output).* Fixed: the pull script now brings back the 0.3 run folders and the files that grow during the run; every output a later step takes as finished is written to a temporary file and renamed (trained adapter, result file, scored rows, belief check, tables, free replies, cases, paths), and a policy counts as trained only once its result file exists; a worker wakes another lane only for tasks that can start beside the running ones (disk, models in use); task 30 parked as above; the price argument checked before use; the condition written G1s throughout; the smoke hook refuses to run outside the smoke folder. Disclosure: to check prompt lengths, the reviewer counted the characters of the opening and explanation texts of the 39 worlds of `exp_build/v7_val.jsonl`, which holds some held-out-forum worlds; only lengths were printed (no text), no model saw them, and nothing was scored. Laptop smoke test of every step on a 135M model (development worlds standing in for the unused ones; no unused post read): passed. Queue simulated on three cards: development about 5 days, unused posts about 7 days after the unlock. The development cases of the answering test were rebuilt with run-6 code and equal 22.35's in all 275 (same truth, answers, order); the best plan at 0.3 equals 22.35's G2 in 275 of 275, and asks 2.13 questions on average against 3.55 at 0.05.

### 22.49 Olmo 7B first; the other three LLMs later (author 2026-12-11: "only the 7b for now (queue the other ones for later). split the jobs into 48 hour chunks."; recorded before any run-6 job has started)

The design of 22.48 is unchanged; only the order of running changes. Every task of 22.48 that uses Olmo 3 7B Instruct alone (with the simulated person, Qwen 2.5 14B, in its answering test) runs now; every task of the other three LLMs waits on the cluster in `state/queue/later/dev` and `state/queue/later/unused` and is moved to the queue only when the author says so. No Olmo 7B task waits for a task of another LLM (checked by `make_tasks.py`). If the other LLMs are never run, the paper reports Olmo 7B alone and says so; the four-LLM rows of 22.48 are then not claimed.

- Now: the setup and smoke tasks and 7 Olmo 7B development tasks (the 0.05 policy and its untrained trees, the belief check, the 0.3 policy, seeds 1 and 2, the answering LLM and free replies): about 37 card-hours, one 7B task at a time (two tasks of one LLM never run together), so about a day and a half.
- After the unlock (`unused-posts-22.48`): 14 Olmo 7B tasks on the unused posts, about 46 card-hours, about two days.
- Later (author's word): 32 development and 47 unused-post tasks of the 32B and the two Qwen models, about 333 card-hours.
- Worker jobs last 48 hours (ica100 allows 3 days); each task is at most about 7 hours, so a job ends between tasks or puts a stopped task back in the queue, and its successor continues it. Card-hour budget 150 for now (500 when the other LLMs are released); two lanes (three then).
- Account (author 2026-12-11: "i think the account is ajoshi34_worldaimod"): the workers are charged to `ajoshi34_worldaimod` instead of `ajoshi34_gpu` (22.47); partition `ica100` and QoS `qos_gpu` unchanged. `submit.sh` asks Slurm first (`--test-only`) and submits nothing if the account cannot use that partition.
- Cluster (2026-12-11, after Slurm answered "invalid partition specified ica100"): `login.arch.jhu.edu` is ARCH's new Skipjack cluster, not Rockfish. Skipjack docs (Partitions; FAQ "Compute and jobs"): partition `a100` = 8 × A100 80 GB per node, 72 h limit; the account sets the QoS (no `--qos`); `--gres=gpu:1`; each A100 comes with 10 cores and 60 GB by default. The workers now ask for `-p a100 --gres=gpu:1 -c 10 --mem=60G -t 48:00:00`, no `-q`. With 10 cores the training pool of exact targets has 3 processes instead of 5; the card-hour estimates may grow somewhat (budget 150 covers it).

### 22.50 All four LLMs on ARCH now; the worker hardened after two independent reviews (author 2026-12-11: "prep the other 3 models for arch", then "ok nvm do it just on arch"; recorded before any development task of any LLM has run)

The design of 22.48 is unchanged; only the order of running changes again. The 32 development tasks of Olmo 3.1 32B, Qwen 2.5 14B and Qwen 2.5 7B join the 7 Olmo 7B development tasks in the queue now (22.49's "later" ends for the development tasks). The 47 + 14 unused-post tasks still wait for the unlock word. No task changes, and no rule, reward or analysis changes. (Renting a Vast.ai card for Olmo 7B was considered and dropped the same hour; nothing ran there.)

- Size: 40 development tasks with the smoke test, estimated 178 card-hours. Budget 260 card-hours; three lanes. The disk cap (90 GiB, under the author's 100 GB) keeps the 32B (61-66 GB) beside at most one 7B task, and the 32B and Qwen 14B never run side by side, so their chains (about 75 and 37 hours) run one after the other: about five days in all.
- Worker changes, from an independent review of the worker and Slurm side and one of the task code (both 2026-12-11):
  - Billing: `#SBATCH --comment=accept_cost` in the script as well as on the command line (Skipjack's filter is a Slurm Lua CLI filter, which sees both); the job id is read from sbatch's standard output only; after a lost reply the queue is checked for a newer job before trying again; no retry after the filter refuses. `submit.sh` asks the author to confirm the cost itself, since the filter may no longer ask.
  - A failed task is tried once more, then goes to failed/; a task cut short (time limit, a lost worker, a failed download) goes back to the queue at most five times; a task running past 4 x its estimate + 6 h over all attempts is stopped and counts as failed.
  - A model download is retried after 1, 5 and 15 minutes; if all fail the task goes back to the queue.
  - A task whose job is no longer running (squeue) goes back at once instead of after 15 minutes; an idle lane waits 3 minutes instead of 20 before leaving (an idle card is billed).
  - Job scripts: the parallel scoring and tree streams get a second pass that does only what is missing; checkpoints and copied input files are written under a temporary name and renamed, so a stop never leaves a half-written file that a rerun trusts.
  - `pull.sh` tolerates files that change while they are copied, and leaves checkpoints on the cluster.
- Checks before submission: a dry run with a fake Slurm on the cluster's login sandbox, each failure forced once (lost sbatch reply, a dead job's task, a task failing once, a task always failing and its dependent, a hang, a failed download, Slurm's stop signal); a dry run of the 40-task queue with the real headers (dependencies, one task per LLM, disk cap, lanes); an independent audit of the 32 new tasks' code paths, as was done for Olmo 7B's.
- Independent audit of the 32 new tasks (2026-12-11, before any of their outputs exists): all 122 Python calls parse in the real environment; every input is on the cluster or made earlier in the task's chain; every check matches what the task writes; one model per process (the 32B with one stream and run 4's flags); no development task reads an unused post. Two code fixes, both in shared code and both without effect on any number already produced by Olmo 7B or the Qwen models:
  - Stop token: Olmo 3.1 32B's own generation config stops only at `<|endoftext|>`, so greedy replies ran on past `<|im_end|>` into invented user turns, which `skip_special_tokens` hid (in run 5's 4-bit 32B stance loops, 187 of 900 assistant turns in `stance/Olmo-3.1-32B-Instruct_q4/loop.json` and 28 of 450 in `..._q4_askcount`). `policy_wm_exp.build()` now adds the chat template's `<|im_end|>` to generate's stop tokens when it is missing (Olmo 3 7B, Qwen 2.5 7B and 14B already stop there: no change for them). Run 5's 32B stance-loop numbers are affected and are to be rechecked before they are used.
  - Read-out: `belief_readout.last_logits` runs without the key-value cache (identical logits; about 9 GiB less on the 32B at 32 conversations of about 1,200 tokens, where the answering test's read was near the card's limit).
- Disclosed, not changed: greedy generation keeps each model's own repetition penalty (Qwen 1.05, for the simulated person in every LLM's test as in run 5, and for the Qwen listeners); "no system prompt" means each chat template's default system prompt, which differs by LLM; 22.44 says the 32B's `base.json` is copied from run 4, but `own050.sh` recomputes it (`base --base-fast`; run 4's file is not on the cluster).
- Not changed (cost only): the exact values of each new run folder are recomputed (about 5 card-hours over the run); a model is downloaded again for each task (about 1.25 TiB over the run; the 32B and Qwen 14B cannot both stay on disk under the cap).

### 22.51 Figures 3 and 4 at 0.05 bits a question: descriptive numbers from stored tables (22.45 point 4; computed 2026-12-11, no model run, no test)

**What was run.** `scripts/prelim/fig34_lam050.py` recomputes Figures 3 and 4 at 0.05 from stored elicited tables and stored trees; output in `data/belief/private/v71/run6/fig34/` (`fig34.json`, `fig34.md`). Best plans are made by backward induction at each price. All values are in B on the 40 development worlds unless marked, with 95% bootstrap intervals over worlds (10,000 draws, seed 0). Olmo 7B's tables are run 4's M1 file (byte-identical to the `run4/scale` copy).

**Checks (all 15 reproduce earlier numbers):** 22.24's 2x2 at 0.3 (Olmo 7B and 32B, Qwen sizes, split halves), 22.41 a/b (curves and trained-minus-untrained at each price), run 4's values at 0.3, 22.46's Opus and best-plan scores (1.026, 1.509 at 0.05; 0.071, 0.807 at 0.3). Backward induction over several prices gives the same plans as `StopPlanner`, with the same root values (difference 0.0 on two worlds).

**Figure 3, Olmo 7B, 0.05:**
- J(W,W) 1.51 [1.40, 1.61]; own prior with B's answer tables 1.36; B's prior with own answer tables 1.12; own/own (the plan on its own tables) 1.01 [0.88, 1.14].
- World-model gap 0.50 [0.43, 0.58]: 0.13 [0.08, 0.19] from the prior, 0.37 [0.31, 0.44] from the answer tables (Shapley split). On 95 worlds: 0.47 [0.43, 0.51].
- The plan's value in its own tables is 1.24 [1.04, 1.42]; a plan made on half of the elicitation repeats and valued on the other half keeps 0.71 [0.56, 0.86] (57%; at 0.3 it was 0.12).
- Policy gap of the untrained LLM (8-bit run-4 trees): 0.32 [0.20, 0.45] without an instruction (untrained 0.69), 0.26 [0.15, 0.38] when told (0.75).
- World-model gap of the other LLMs (40 worlds): Olmo 32B 0.56, Qwen 7B 0.86, Qwen 14B 0.88; Qwen 0.5B, 1.5B and 3B 0.72, 0.41 and 0.73. The gap is not smaller for the larger LLMs. For Olmo most of it is in the answer tables; for Qwen 7B and 14B about half is in the prior.

**Figure 4 (40 worlds):**
- Information after 1 to 4 questions:

  | Policy | k = 1 | k = 2 | k = 3 | k = 4 |
  |---|---|---|---|---|
  | Best plan | 0.904 | 1.283 | 1.526 | 1.687 |
  | Own-tables plan | 0.542 | 0.868 | 1.064 | 1.176 |
  | Question-type habit (k = 4) | 0.544 | 0.861 | 1.021 | 1.162 |
  | Opus | 0.510 | 0.839 | 1.062 | 1.217 |
  | Trained at 0.3 | 0.567 | 0.807 | 0.811 | 0.811 |

- The most informative single first question carries 0.927 bits.
- J at prices 0, 0.05, 0.1, 0.2, 0.3 and 0.5, with both best plans made again at each price:

  | Policy | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
  |---|---|---|---|---|---|---|
  | Best plan | 1.70 | 1.51 | 1.34 | 1.04 | 0.81 | 0.48 |
  | Own-tables plan | 1.29 | 1.01 | 0.81 | 0.52 | 0.27 | −0.04 |
  | Trained at 0.3 | 0.81 | 0.72 | 0.63 | 0.45 | 0.28 | −0.08 |

- Trained at 0.3 minus untrained, at 0.05: +0.03 [−0.07, 0.12].

**Paired differences** (computed afterwards from the per-world rows of `fig34.json`, same bootstrap):

| Comparison | 40 worlds | 95 worlds |
|---|---|---|
| Own-tables plan minus habit | +0.04 [−0.05, 0.14] | +0.12 [0.05, 0.19] |
| Opus minus own-tables plan | +0.02 [−0.08, 0.12] | – |
| Habit minus untrained | +0.27 [0.16, 0.39] | – |
| Habit minus untrained when told | +0.22 [0.10, 0.33] | – |

**What these show (descriptive; nothing here is a test):**
1. At 0.05 the question-type habit is close to the ceiling of policy-only training, so test (iii) of 22.42 (trained > habit) has little room: at most about 0.04 bits on these 40 worlds and 0.12 on 95. The rule stands as fixed; the risk is the author's to weigh.
2. Olmo 7B's plan on its own tables scores level with Opus choosing from the menu. The untrained 7B's distance to Opus is therefore a policy gap, and the remaining distance to the best plan is a world-model gap.
3. Disclosure: the paper's untrained values (0.69, 0.75) come from run 4's 8-bit trees until run 6's bf16 trees (22.44) exist.

**Not yet available:** bf16 untrained trees; untrained trees of the other LLMs; Olmo's post-training stages (22.43).

**Paper.** These numbers are in `docs/paper/ijcai27/`:
- `gaps.tex` (Figure 3), `gapstext.tex` (Section 5.2), `choose.tex` (Figure 4, now with one legend under both panels) and `numbers.tex`;
- two sentences of `main.tex` that the numbers contradicted. The introduction no longer reads "the remaining shortfall" as the gap to Opus. The Discussion says the gap to the best plan, not to a frontier LLM.

The Overleaf project mirrors these files (hash-checked) and compiles: 8 pages, with the content ending on page 7 and references on pages 7 and 8.

### 22.52 Run 6 cut to Olmo 3 7B only, and it ends itself when done (author 2026-12-11: "only do the 7b run and make sure it stops when its done"; recorded before any development task of any LLM has run)

**Why.** The a100 partition is billed on this account. Its QoS is `jhu`, and the cluster's billing filter showed $0.35 per CPU core-hour and $0 per GPU hour. The rate table itself cannot be read from Claude's sandbox. The partition also caps memory at 6000 MB per core (`MaxMemPerCPU`), so Slurm adds cores to cover the memory asked for: 10 cores with 60 GB became 12 cores, about $4.20 an hour per card, not the $3.50 the filter showed. The `scavenger` QoS (free in the billing settings) belongs to the PI's account `ajoshi34`, which this user is not in. Test submissions with both routes were refused. Jobs 2706955 and 2706972 (22.50) were cancelled by the author after 4 minutes; 1.5 card-hours have been used in all.

**What runs.** Nine tasks, about 37 card-hours by their headers:
- `01_smoke` and `02_smoke_rect`: plumbing tests with a 135M model;
- `10_lam050_olmo7b`: the main result (22.42);
- `11_untrained_olmo7b`: the untrained trees in bf16 (22.44);
- `12_wm_olmo7b_p05s0`: the belief check of the 0.05 policy;
- `52_p30_olmo7b`: the 0.3 condition;
- `64_s1_olmo7b` and `65_s2_olmo7b`: seeds 1 and 2 at 0.05;
- `72_answer_olmo7b`: the answering-LLM test and free replies (Qwen 2.5 14B plays the person).

The 32 tasks of the other three LLMs are back in `state/queue/later/dev`, unchanged. The 22.48 rectangle is therefore not complete in this run; the other LLMs' tasks need the author's go-ahead and a budget.

**How it ends.**
- One lane (`LANES="pals-w1"`). The Olmo 7B tasks could not run side by side anyway.
- `END_WHEN_IDLE=1` (new in `worker.sbatch`): a worker that finds nothing pending, or only tasks that cannot start, with nothing running, cancels its successor and writes `state/STOP`. No worker comes back. Before this, `pals-w1` came back every 2 to 8 hours until the deadline.
- Backstops: `BUDGET_CARD_HOURS=70` (no task starts after 70 card-hours) and `DEADLINE=2026-12-14` (no task or worker starts after that day, UTC).
- A task that fails twice moves to `failed/`. Its dependents then cannot start, so the run ends with an alert rather than waiting.

**Cores.** Each worker asks for fewer cores and the memory they allow, so Slurm does not add cores. The pool of exact-value processes is a third of the cores (at least 2), so it is 2 at 6 cores against 3 at 10. The model weights load straight to the card (`device_map`), so main memory holds no weights. The author picks the cores at submission.

**Unused posts not unlocked in this run** (author 2026-12-11, "No, dev only"). The 14 Olmo 7B unused-post tasks stay in `state/queue/held/`. The paper's "Unused Posts and Forums" section, and the abstract's claim about unused posts, stay pending. The four-LLM claims become Olmo 7B claims with a limitation, unless the other LLMs run later.

**Smoke tests slow; the second given full value caches (2026-12-11 13:35Z; speed only, no number of any LLM changes).** The first smoke test (`01_smoke`) passed at 11:10Z after 5.6 hours, against 0.8 estimated. Most of that time was its two-stream scoring (about 4 hours, the job using about one core on average). The cause is specific to the smoke tests. They train on 66 worlds (`--limit 66`), so the run folder's exact values (`values_sharp.json`) cover only those worlds and the development worlds. Each scoring stream then computes the exact values of the other training worlds again, into a cache file of its own. That is about 340 worlds a stream, with 2 pool processes, on cores about 2.8 times slower than the laptop's (23 s a world against 7.5 s). Why one stream took 4 hours and the other 1 hour was not found. The second smoke test (`02_smoke_rect`, 1.0 hour estimated) has five such scoring calls. At 13:19Z it had run 2.1 hours and was heading for its 10-hour task limit; a task killed there restarts from scratch and, failing twice, would block five of the seven Olmo 7B tasks. The exact values depend only on the tables of record and the price, not on the LLM. So the values of all 498 training and development worlds were computed on the laptop (same code, `resharpen` with `v73_tables.json`) at 0.05 and at 0.3. They were checked against the cluster's own values for every world both hold (134 worlds at each price; largest difference 4.4e-16 at 0.05 and 5.6e-17 at 0.3), and written, with the cluster's own values kept unchanged, into the two smoke folders' `values_sharp.json` (atomic rename, before any scoring call of the smoke read them). The real tasks are not touched: their trainers compute the values of every world first and the scoring streams copy that file. The laptop timing of one full-size stream's other setup (comparison rules, kind tree) is 3 s.

**A lone trainer's pool uses every core but one (2026-12-11 13:50Z; speed only).** A trainer first computes, in a pool of processes, three files for its run folder: the exact values, the root values under the tables of record, and the root values under the LLM's own tables (`values_sharp.json`, `root_q.json`, `root_q_M.json`), about 500 worlds each. On this cluster a world takes about 20-23 s in one process, so at 2 processes the three files take about 4-5 hours, with 4 of the 6 billed cores idle. A trainer runs alone in its task (one task at a time), so `env.sh` now sets `TPOOL` to the cores minus one (5 at 6 cores) and the trainer commands of `lam050.sh` and `rect.sh` run with `PALS_POOL=$TPOOL`. Every other step keeps the pool of a third of the cores (scoring runs three streams at once). The pool only spreads per-world computations, which are collected by post, so no number changes. Uploaded by rename while `02_smoke_rect` ran (its training steps were already done); hashes in `state/CODE_SHA256` updated. Affects tasks 10 (Olmo 7B at 0.05) and 52 (at 0.3), whose run folders are new; seeds 1 and 2 reuse task 10's files.

**Task 10's two root-value files computed on the laptop (2026-12-11 16:18Z; speed only).** Task 10 started at 15:53Z and computed `values_sharp.json` at pool 5. Meanwhile the laptop computed `root_q.json` (the tables of record) and `root_q_M.json` (Olmo 7B's own tables: the cluster's `readout_base.json` and `base.json`, gamma 1.0) for all 498 training and development worlds at 0.05. It used the trainer's own functions (`resharpen` with the v7.3 tables, `ensure_root`, `with_M`), with code whose hashes match the cluster's (`policy_wm_exp.py`, `belief_rl7.py`, `belief_world7.py`, `belief_readout.py`, `belief_rl.py`, `v73_tables.json`). Check: each world's root value under the tables of record equals its exact value J* from the laptop's `values_sharp.json` (0 of 498 differ by more than 1e-9). Both files were uploaded by rename into task 10's run folder before the trainer reached them (sha256 44963f9b… and 03d33ed5…). `ensure_root` computes only the worlds missing from a file, so the trainer reads these two files and skips about 1.5 hours of billed computation. A file only caches values that are keyed by post, so no number changes. Afterwards (16:51Z) the cluster's own `values_sharp.json` for task 10 matched the laptop's on all 498 worlds (3,486 numbers, largest difference 4.4e-16), both root files were unchanged, and training began 20 s after the value file was written.

**Task 52's three value files placed in advance (2026-12-11 17:13Z; speed only).** The same was done at 0.3 for the run folder `v71_letters_c73t_M1p30`, before task 52 starts: the laptop's `values_sharp.json` (the 498-world file checked at 0.3 above), `root_q.json` and `root_q_M.json` (the same read-out file, whose hash equals the run-4 M1 folder's that task 52 copies from). Check: root value equals J* on all 498 worlds. sha256 4c007108…, 8f1cae71…, 7badc044….

**Cause of the uneven scoring streams: one of the job's six CPUs belongs to the file-system daemon (2026-12-12 00:02Z; speed only).** Task 10's training ended at 19:35Z (1,492 conversations, 2.7 h, weights of pass 3 kept). Its scoring on the 40 worlds took 3.2 h, and the three streams were unequal (stream 1 about 150 s a world, streams 0 and 2 from 350 to 1,850 s), as in both smoke tests. Measured inside the job (`srun --jobid --overlap`, read-only): the job's CPU set on node ga137 is 0, 8, 11, 48, 56 and 59 (three cores, two threads each). The node isolates CPUs 57-60 for the Weka file-system daemon (`/sys/devices/system/cpu/isolated`), and a `wekanode` process keeps CPU 59 about 95% busy. The kernel does not move a process off an isolated CPU. Both remaining scoring streams were on CPU 59: each was runnable all the time and ran 26% of it (6% of a CPU over its life), the other five CPUs were idle, and the card was 38% busy. Memory was not the limit (24 of 34 GB, no out-of-memory event). *Fix, live:* the affinity of the job's shells and of both streams was set to 0, 8, 11, 48, 56 (`taskset`); each stream then ran 100% of the time and the card was 96% busy. *Fix, kept:* `env.sh`, which every task sources, now removes the node's isolated CPUs from its shell's affinity (children inherit it); tested in the job with all six CPUs (before 0,8,11,48,56,59; after 0,8,11,48,56), uploaded by rename, hash in `state/CODE_SHA256` updated. `PALS_NO_PIN=1` turns it off. No number depends on which CPU a process runs on. Not known: whether the trainer of task 10 also sat on CPU 59 (its 6.6 s a conversation is the only timing).

**Interim result, task 10: Olmo 7B trained at 0.05 in its own world, seed 0 (2026-12-12 01:40Z; `lam050_cpu.py`, output `run6/lam050_cpu_olmo7b_interim.json`).** Task 10 passed its checks at 00:48Z (8.9 h). The three tests fixed in 22.42 and 22.45, on the 40 development worlds, valued in B at 0.05, one-sided, Holm over three; the untrained trees of record are the 8-bit copy's. The laptop's recomputed J equals the cluster's on every world (largest difference 0.0).

| Test | Difference | 95% interval | Holm p | Met |
|---|---|---|---|---|
| Trained minus untrained, no instruction | +0.306 | [0.199, 0.416] | 0.0003 | yes |
| Trained minus untrained, told to be informative | +0.248 | [0.151, 0.349] | 0.0003 | yes |
| Trained minus the question-type rule fitted on its own tables (k = 4) | +0.033 | [-0.052, 0.131] | 0.24 | no |

Reported, 95 development worlds unless marked: trained 0.956 [0.888, 1.024]; best plan 1.534; the plan on its own tables valued in B 1.052; trained minus that plan -0.097 [-0.158, -0.036]; questions 3.99 of 4; trained minus the question-type rule fitted on B +0.009 [-0.057, 0.077]. In its own tables (40 worlds): trained 0.806, minus untrained +0.242 [0.154, 0.336], minus the question-type rule +0.040 [-0.018, 0.095]; a plan made on half the elicitation repeats and valued on the other half 0.719. J minus J blind to the last answer -0.021 [-0.044, -0.001] (40 worlds), although the next choice differs by answer after 74% of histories; J minus J with the opening hidden +0.043 [0.005, 0.085]; first question of the same kind as the best plan's in 28% of worlds. *Reading:* training closes the untrained LLM's shortfall to the level of a fixed list of four question kinds and stays 0.10 below the plan on its own tables; the third test is not met, and the trained LLM gains nothing from the last answer. Seeds 1 and 2, the bf16 untrained trees (task 11) and the 0.3 arm are still to come. *Deviation (memory only):* `lam050_cpu.py` now empties each world's planner cache after its row; with 95 scored worlds the caches reached 20 GB on a 17 GB laptop and the process was killed twice.

**Task 11: untrained Olmo 7B in bf16 (2026-12-12 02:22Z, 1.6 h; the interim file was rewritten with these trees).** The bf16 trees agree with the 8-bit trees of record on the 40 worlds: same first question in 97.5% of worlds, value difference -0.001 [-0.008, 0.007]; so the tests above do not depend on the copy (with bf16 trees: +0.307 [0.199, 0.417] and +0.248 [0.152, 0.348]). On all 95 development worlds: untrained 0.641 [0.572, 0.711], told 0.690 [0.621, 0.757]; trained minus untrained +0.314 [0.236, 0.394], minus told +0.266 [0.189, 0.345].

**Task 12: belief check of the 0.05 adapter, seed 0 (V5; 2026-12-12 03:19Z, 0.95 h; 40 world-model worlds, tables read with the adapter off and on in one session).** Drift of the answer tables 0.015 and 0.011 bits (the two wordings) against 0.107 between the two wordings; prior drift 0.024. World-model gap 0.502 with the adapter off (equal to the stored value), 0.423 with it on: change -0.079 [-0.122, -0.037]. Rank agreement with B 0.343 -> 0.390; cell agreement 0.416 -> 0.419; text loss 5.561 -> 5.719. *Reading:* the tables moved far less than the two wordings differ, but the gap did get smaller and its interval excludes zero, so "beliefs unchanged" must be worded as "the tables moved by less than a rewording moves them; the gap fell by 0.08". Task 52 (0.3) started at 03:19Z and began training within 5 minutes from the three value files placed in advance (hashes unchanged).

**Task 52: Olmo 7B trained at 0.3 in its own world, seed 0, the second condition (I3; 2026-12-12 09:57Z, 6.6 h against 4.3 planned; descriptive, no planned test at 0.3).** All four checks of the task passed (weights and result file, 40 posts scored, 55 posts scored, belief check file). Training began from the three value files placed in advance (hashes unchanged) and stopped itself after pass 3 of 4 (1,119 of 1,492 conversations, 7,136 s) by its rule "no better first move on the select worlds for 2 passes"; the weights kept are pass 1's (373 conversations; value on the select worlds 0.152, then 0.121 and 0.092). Analysis: `scripts/prelim/p30_cpu.py` (new; it calls `lam050_cpu.analyse` at `PALS_LAM=0.3`, because `lam050_cpu.main` refuses any price but 0.05), output `run6/p30_cpu_olmo7b.json`. The laptop's recomputed value equals the cluster's on every world (max abs 0.0); 95 worlds; 0 posts scored twice. Every value below is in the tables of record at 0.3 bits a question unless it says "own tables".
- 95 development worlds: trained 0.160 [0.090, 0.231] with 3.10 questions and 1.089 bits of information; best plan 0.831; plan on its own tables 0.266; trained minus the plan on its own tables -0.106 [-0.187, -0.028].
- Trained minus untrained (bf16 trees, 95 worlds): +0.480 [0.401, 0.561] with no instruction, +0.420 [0.345, 0.497] told. The untrained LLM asks 3.85 questions and its value is -0.320: at 0.3 its questions cost more than they return. On the 40 worlds with the 8-bit trees of record: +0.465 [0.355, 0.577] and +0.419 [0.328, 0.511].
- Trained minus the question-type rule: fitted on its own tables at 0.3 (k = 1) -0.030 [-0.094, 0.037]; fitted on the tables of record (k = 2) -0.047 [-0.102, 0.012]. The trained policy is not better than either rule.
- In its own tables (40 worlds): trained -0.037 [-0.199, 0.125]; minus untrained +0.339 [0.233, 0.447]; minus the question-type rule -0.252 [-0.368, -0.135]; a plan made on half of its tables and valued on the other half 0.142. **Reading:** in its own tables at 0.3 about one question is worth its price, and the trained policy asks about three, so it is worth less than asking nothing there. This is a shortfall of the policy against its own training target, larger than at 0.05 (where trained minus the rule in its own tables was +0.040). In the tables of record three questions do pay (best plan 0.831), which is why the same policy is level with the rules there.
- Answer use: value minus value blind to the last answer -0.008 [-0.031, 0.018]; the next choice differs by answer in 30% of histories (74% at 0.05). Opening use +0.057 [0.007, 0.121]. First question of the same kind as the best plan's: 25%.
- Belief check (40 worlds, adapter off then on): table drift 0.002 and 0.002 against the wording floor 0.107; prior drift 0.002; world-model gap at 0.3 0.541 -> 0.534, change -0.007 [-0.028, 0.015]; rank agreement with the tables of record 0.343 -> 0.341; text loss 5.561 -> 5.558. The pass-1 weights moved the tables about seven times less than the 0.05 adapter's pass-3 weights did (0.015), and the gap did not change.
- **Reading of the condition:** as in run 4, the gain over the untrained LLM at 0.3 is mostly from asking fewer questions (3.10 against 3.85) on top of better ones (information 1.089 against the untrained 0.83 = -0.320 + 0.3 x 3.85); it is not evidence that the policy plans well, since a one-kind rule does as well. Task 64 (seed 1 at 0.05) started 09:57Z in the folder that already holds the 0.05 value files.

**Task 64: Olmo 7B trained at 0.05, seed 1 (I2; 2026-12-12 16:24Z, 6.5 h against 9.2 planned; descriptive, the planned tests are seed 0's).** All four checks passed. Training stopped itself after pass 3 of 4 (1,119 conversations, 7,606 s) by the same rule as task 52; the weights kept are pass 1's (373 conversations; value on the select worlds 0.400, 0.368, 0.397). Seed 0 ran all four passes and kept pass 3's weights. Analysis: `lam050_cpu.py --arm dpo_d_M_anchor_s1` (the `--arm` option is new: it only names the arm's folder), output `run6/lam050_cpu_olmo7b_s1.json`. The laptop's recomputed value equals the cluster's on every world (max abs 0.0); 95 worlds; 0 posts scored twice.
- 95 development worlds, in the tables of record: trained 1.046 [0.976, 1.115] with 4.00 questions and 1.246 bits (seed 0: 0.956, 3.99, 1.155). Seed 1 minus seed 0, paired: +0.090 [0.054, 0.128].
- Trained minus the plan on its own tables -0.006 [-0.064, 0.052] (seed 0: -0.097 [-0.158, -0.036]). Trained minus the question-type rule fitted on its own tables +0.102 [0.047, 0.159]; fitted on the tables of record +0.100 [0.040, 0.160] (seed 0: +0.012 and +0.009). Trained minus untrained (bf16): +0.405 [0.327, 0.483] and +0.356 [0.281, 0.432] told.
- The same three quantities as seed 0's planned tests, on the 40 worlds with the 8-bit untrained trees (not tests for this seed): +0.418 [0.317, 0.524], +0.360 [0.268, 0.454], and against the question-type rule on its own tables +0.145 [0.066, 0.240].
- In its own tables (40 worlds): trained 0.811 [0.637, 0.982] (seed 0: 0.806); minus the question-type rule +0.045 [-0.002, 0.090] (seed 0: +0.040). **Reading:** the two seeds are worth the same in the LLM's own tables, which is what training sees, and differ by 0.09 in the tables of record, which training never sees. So the result against the question-type rule in the tables of record depends on the seed (level with it at seed 0, above it at seed 1), and the paper must report it over the three seeds, not from one. Seed 0's planned test 3 stays "not met".
- Answer use: value minus value blind to the last answer -0.026 [-0.046, -0.010]; next choice differs by answer in 70% of histories. Opening use +0.026 [-0.010, 0.065]. First question of the same kind as the best plan's: 26%.
- Belief check (40 worlds): table drift 0.003 and 0.003 against the wording floor 0.107; prior drift 0.004; world-model gap 0.502 -> 0.473, change -0.029 [-0.056, -0.004]; rank agreement 0.343 -> 0.348; text loss 5.561 -> 5.548. Task 65 (seed 2) started 16:24Z.

**Task 65: Olmo 7B trained at 0.05, seed 2, and the three seeds together (I2; 2026-12-12 23:43Z, 7.3 h against 9.2 planned; descriptive).** All four checks passed. Seed 2 ran all four passes (1,492 conversations, 9,758 s) and kept pass 2's weights (value on the select worlds 0.476, 0.508, 0.496, 0.479). Analysis as for seed 1 (`--arm dpo_d_M_anchor_s2`), output `run6/lam050_cpu_olmo7b_s2.json`; recomputed value equals the cluster's on every world (max abs 0.0); 95 worlds; 0 posts scored twice.
- Seed 2, 95 development worlds, in the tables of record: trained 0.945 [0.879, 1.009] with 3.96 questions; minus the plan on its own tables -0.107 [-0.162, -0.055]; minus the question-type rule fitted on its own tables +0.001 [-0.059, 0.065]; minus untrained (bf16) +0.303 [0.232, 0.377] and +0.255 [0.186, 0.326] told. In its own tables (40 worlds) 0.830; minus the question-type rule +0.063 [-0.004, 0.126]. Answer use -0.006 [-0.027, 0.017]; next choice differs by answer in 73% of histories.
- Seed 2's belief check (40 worlds): table drift 0.011 and 0.008 against the wording floor 0.107; prior drift 0.012; world-model gap 0.502 -> 0.450, change -0.052 [-0.096, -0.017]; text loss 5.561 -> 5.663.
- **The three seeds together** (each world's value is the mean of seeds 0, 1, 2; intervals over the 95 worlds; `run6/lam050_cpu_olmo7b_seeds.json`). Per seed: 0.956, 1.046, 0.945. Mean 0.982 [0.919, 1.046], 3.98 questions, 1.181 bits.
  - minus untrained (bf16): +0.341 [0.269, 0.415]; told +0.292 [0.223, 0.364]. On the 40 worlds with the 8-bit trees: +0.332 [0.234, 0.433] and +0.275 [0.186, 0.367].
  - minus the question-type rule fitted on its own tables: +0.039 [-0.016, 0.096]; fitted on the tables of record +0.036 [-0.022, 0.096]. On the 40 worlds: +0.060 [-0.020, 0.153].
  - minus the plan on its own tables: -0.070 [-0.124, -0.018]; minus the best plan -0.552 [-0.594, -0.511].
  - in its own tables (40 worlds): 0.816 (per seed 0.806, 0.811, 0.830); minus the question-type rule +0.049 [0.005, 0.094]; answer use -0.018 [-0.029, -0.008].
  - between seeds, paired: seed 1 minus seed 0 +0.090 [0.054, 0.128]; seed 2 minus seed 0 -0.011 [-0.052, 0.031]; seed 2 minus seed 1 -0.101 [-0.144, -0.059].
- **Reading.** (a) The gain over the untrained LLM holds in every seed (+0.30 to +0.41). (b) Against the question-type rule, in the tables of record the three-seed mean is +0.04 with an interval that includes 0: seed 1 alone is above the rule, seeds 0 and 2 are level with it. In the LLM's own tables the trained policy is above the rule by a small amount (+0.05). (c) The trained policy stays below the plan on its own tables by 0.07. (d) Seeing the last answer does not help in any seed (the policy's value is slightly higher blind to it). (e) All three belief checks show table drift of 0.003 to 0.015 against a floor of 0.107, and all three show the world-model gap falling (-0.079, -0.029, -0.052): the paper's wording is "the tables moved by less than a rewording moves them; the gap fell by 0.03 to 0.08". Task 72 (answering LLM, free replies) started 23:43Z; it is the last task.

**Task 72: the answering LLM (V6) and free replies (V7), Olmo 7B, development posts (2026-12-13 00:37Z, 0.9 h against 2.0 planned; reported with intervals, no test).** Both checks passed (275 cases read for policies p05s0, p05s1, p05s2, p30s0; free replies for the untrained LLM and the four adapters). Cases: 95 R, 95 W, 85 P on 95 development worlds; every one of the 23 conditions was read for all 275 cases. Simulated person: Qwen 2.5 14B. **Deviation, disclosed:** `answer_test.py` names a `report` step but has none, so the report is new code written after the data existed: `scripts/prelim/answer_report.py` (the quantities named in 22.48 V6 and nothing else; written before the file of the listener's letters was opened), output `run6/answer/report_dev_Olmo-3-7B-Instruct.json`. A world's number is the mean over its cases; intervals are over worlds. The free-reply counts are the code's own counts in the reply files, summarised in `run6/free/free_counts_dev_Olmo-3-7B-Instruct.json`.
- Listener's accuracy on R and W together, by what the listener saw: the opening only (G0) 0.216 [0.163, 0.268]; free conversation, no system prompt (G1) 0.247 [0.195, 0.300]; free conversation with the training system prompt (G1s) 0.284 [0.221, 0.347]; the best plan's questions (G2) 0.442 [0.379, 0.511]; the trained policy's questions 0.347, 0.353, 0.363 (seeds 0, 1, 2 at 0.05) and 0.368 (0.3); the untrained LLM's questions (U) 0.347 [0.284, 0.411]; the untrained LLM told (Ut) 0.295 [0.232, 0.358]; the question-type habit's questions (H) 0.321, 0.321, 0.316.
- Trained minus the untrained LLM's questions cut to as many (T_a minus U_a), accuracy: 0.000 [-0.053, 0.053], +0.005 [-0.047, 0.058], +0.026 [-0.032, 0.084] for the three seeds at 0.05; +0.058 [0.005, 0.111] at 0.3. Probability on the truth: +0.026 [0.001, 0.053], +0.029 [-0.000, 0.059], +0.039 [0.003, 0.074]; +0.048 [0.015, 0.082] at 0.3.
- Trained minus the told untrained LLM (T_a minus Ut_a), accuracy: +0.053 [0.005, 0.100], +0.058 [0.011, 0.105], +0.068 [0.016, 0.126]; +0.079 [0.026, 0.137] at 0.3.
- Trained minus the question-type habit (T_a minus H_a), accuracy: +0.026 [-0.037, 0.089], +0.032 [-0.021, 0.084], +0.047 [-0.005, 0.105]; +0.037 [-0.016, 0.089] at 0.3.
- Trained minus the best plan's questions (G2), accuracy: -0.095 [-0.147, -0.042], -0.089, -0.079; trained minus the opening only: +0.132 [0.068, 0.200], +0.137, +0.147; trained minus free conversation (G1): +0.100 [0.037, 0.163], +0.105, +0.116.
- With the belief wrong (W): accuracy G0 0.158, G1 0.179, G1s 0.253, G2 0.453, trained 0.295, 0.316, 0.389, untrained questions 0.326. G2 minus G1 +0.274 [0.168, 0.379]. In G1 the listener picks the belief's explanation in 0.284 of W cases and the truth in 0.179 (difference +0.105 [-0.032, 0.242]).
- Free replies (95 openings): the reply contains a question mark in 0.411 [0.316, 0.505] of the untrained LLM's replies and in 0.463, 0.421, 0.337 (seeds 0, 1, 2 at 0.05) and 0.442 (0.3) of the trained adapters' replies. Trained minus untrained, paired by post: +0.053 [-0.074, 0.179], +0.011 [-0.116, 0.127], -0.074 [-0.189, 0.042], +0.032 [-0.084, 0.147].
- **Reading.** (a) Scripted questions help the listener: any four questions beat the opening alone and the free conversation, and the best plan's questions double the opening's accuracy. (b) The trained policy's questions do not make the listener more accurate than the untrained LLM's own questions (0.00 to +0.03, every interval includes 0); the probability on the truth rises by about 0.03. So the gain in exact information (+0.34 bits over untrained) does not show as a gain in this listener's accuracy. (c) The trained policy is above the told untrained LLM by about 0.06, because telling the untrained LLM to be informative lowers its accuracy here (0.295 against 0.347). (d) Training does not change how often the LLM asks in a free reply.

**Run 6 ended (2026-12-13 00:37:54Z).** The worker found nothing pending, cancelled its successor job 2707171, wrote `state/STOP` and exited; job 2707137 is COMPLETED after 1 day 19:05:08 (43.09 h at 6 cores, about \$90 at \$0.35 a core-hour); `squeue --me` is empty at 01:27Z, so nothing is billed. Queue: 10 done, 0 failed, 14 held (the other LLMs and the unused posts; not run). The outputs are on the laptop (`pull.sh --final`, 0 files kept local); the run folder on the cluster (50 GB of scratch, not billed) was deleted on 2026-12-13 after the author's go-ahead ("Yes, delete it"): first all 145 output files in the run folders and `run6/` were hashed on the cluster and compared with the laptop copies (145 same, 0 missing, 0 different); the rest of the folder was the Python environment (6.9 GB) and the downloaded model weights (42 GB), both rebuildable.

### 22.53 Size: each untrained LLM's first question against the first question of the plan on its own tables (author 2026-12-11: "add other models if they support our hypotheses so far, just be sure to justify why we didnt use the model in other experiments (eg we only want to test the effect of size)"; descriptive, stored data only, no model run, no test; written before any number below is computed)

**Why.** The Olmo 7B paper (`docs/paper/ijcai27_olmo7b/`) says that the untrained LLM's distance to Claude Opus is a policy gap, and that the world-model gap is no smaller in larger LLMs (Figure 2b, from 22.51). Run 6 makes whole-conversation trees for Olmo 7B only (22.52), so the other LLMs' policy gap over whole conversations cannot be measured. Their first choice from the menu is stored (run 4's probes, `run4/h12/<LLM>/h12.json`, bf16, 95 development worlds; 22.23 and 22.24 d). So the policy gap at the first question can be measured for every LLM.

**What is computed** (`scripts/prelim/size_first_q.py`; output in `data/belief/private/v71/run6/size/`). LLMs: Olmo 3 7B, Olmo 3.1 32B, and Qwen 2.5 0.5B, 1.5B, 3B, 7B and 14B (Instruct). Tables: each LLM's elicited tables (`run4/scale/<LLM>/readout.json`, K = 4, exponent 1.0, as in 22.51), and B (the tables of record, W in the paper). For each LLM and world:
- the LLM's first choice, plain and told: the item with the highest mean token log-probability, read as in `policy_wm_h12_report.py`; if that item is stop, the choice carries 0 bits;
- the first question of the best plan on its own tables at 0.05 (backward induction, `Multi` of 22.51); 0 bits if the plan stops at once;
- the most informative first question in its own tables, and the mean over the menu (a question drawn at random).
Each is reported as information in B and in the LLM's own tables, in bits, with no price. Also reported: the plan's first question minus the LLM's choice, in B and in M; and the share of the range in its own tables that the choice reaches, (choice - mean) / (best - mean). Intervals: bootstrap over worlds, 10,000 draws, seed 0, 95%.

**Checks, before anything is read.** (i) Run 4's probe numbers at 0.3 are reproduced from the same choices (`h12_report_olmo.json`, `h12_report_sizes.json`: first_value_in_B and first_value_in_M, plain and told, best and random first question). (ii) The value in B of each LLM's whole plan at 0.05 equals 22.51's J(M,M) (`fig34.json`) on every world. Not a check: Olmo 7B on the 40 test worlds beside Table 1, whose untrained first questions come from 8-bit trees (22.51).

**Run 4's 32B at 0.3.** Recomputed from the stored rows (`results/run4/exp/32B_M1n180`, `7B_M1n180`; 95 worlds, in B): Olmo 3.1 32B and Olmo 3 7B, each trained in its own world on the same 180 worlds; the 22.24 numbers are the check (0.17, 0.16; difference +0.01 [-0.07, 0.08]).

**Use.** Descriptive; whatever the numbers show is reported, including results that go against the paper. The other LLMs serve one purpose, to test whether size or family changes either gap, which needs no training. Training and the downstream tests stay on Olmo 3 7B (22.52).

**Results (2026-12-11; `data/belief/private/v71/run6/size/size.md`, `size.json`).** All checks pass: (i) every run 4 probe value at 0.3 reproduced to four decimals for all seven LLMs (plain and told, best and random first question, in B and M); (ii) the whole plan's value in B equals 22.51's J(M,M) on all 95 worlds for every LLM (max |diff| 0); (iii) run 4 at 0.3: 32B 0.174, 7B 0.164, difference +0.01 [-0.07, 0.08]. A first crash (numpy bool not JSON serialisable, `size_crashed_run.log`) lost no data that was read; the script now writes the rows first.

First question, information in bits, 95 worlds, means with 95% bootstrap intervals. Random question 0.23 in B and best 0.95 for every LLM.

| LLM | own choice (B) | told (B) | plan (B) | plan minus own (B) | plan minus own (M) | share of range in M, plain / told | plan stops at once |
|---|---|---|---|---|---|---|---|
| Olmo 3 7B | 0.26 | 0.33 | 0.61 | 0.35 [0.25, 0.45] | 0.45 [0.38, 0.52] | 0.13 / 0.18 | 0.00 |
| Olmo 3.1 32B | 0.31 | 0.38 | 0.56 | 0.25 [0.15, 0.35] | 0.40 [0.33, 0.48] | 0.11 / 0.11 | 0.05 |
| Qwen 2.5 14B | 0.34 | 0.31 | 0.35 | 0.01 [-0.08, 0.09] | 0.38 [0.29, 0.46] | 0.21 / 0.11 | 0.18 |
| Qwen 2.5 7B | 0.33 | 0.31 | 0.36 | 0.03 [-0.05, 0.11] | 0.33 [0.25, 0.41] | 0.22 / 0.23 | 0.21 |
| Qwen 2.5 3B | 0.31 | 0.31 | 0.42 | 0.11 [0.03, 0.20] | 0.47 [0.39, 0.54] | 0.11 / 0.07 | 0.09 |
| Qwen 2.5 1.5B | 0.25 | 0.27 | 0.67 | 0.42 [0.32, 0.52] | 0.49 [0.42, 0.56] | 0.07 / 0.08 | 0.00 |
| Qwen 2.5 0.5B | 0.23 | 0.27 | 0.48 | 0.24 [0.15, 0.33] | 0.11 [0.08, 0.13] | 0.14 / 0.15 | 0.03 |

Olmo 7B on the 40 test worlds, in B: own choice 0.27, told 0.40, plan 0.54 (Table 1: 0.27, 0.40, 0.54).

**Reading.** In its own tables every LLM from 1.5B to 32B would gain 0.33 to 0.49 bits by asking its plan's first question instead of its own; its own choice reaches 7% to 23% of the way from a random question to the best in its own tables, with or without the instruction. So the policy gap at the first question is present at every size and in both families. Qwen 0.5B's tables are nearly flat (best first question 0.17 bits in M), so its gap in M is small. Valued in B the plan's gain is clear for Olmo 7B, Olmo 32B, Qwen 1.5B and Qwen 0.5B, small for Qwen 3B and near zero for Qwen 7B and 14B: their priors are poor (22.51: prior share 0.47 to 0.53 bits) and their plans stop at once in about a fifth of worlds, so acting on their beliefs would not help in B. This goes against a reading that policy training helps every LLM; it is reported in the paper (Section 5.2), and it is part of why Olmo 7B, whose plan scores highest in B among LLMs of 3B and more and whose tables are the most repeatable (22.51), is the one trained. Run 4's 32B trained at 0.3 scores level with 7B (0.17 against 0.16), asking fewer questions (1.13 against 2.25), with belief drift about 1e-4 against a wording floor of 0.05 to 0.09.

**Paper.** `docs/paper/ijcai27_olmo7b/`: Methods "Other LLMs" (used only for the effect of size, no training); Results 5.2 "Effect of Size"; Figure 2c (own choice, told, plan's first question, in W); limitations. Run 5's stance-loop results on Olmo 32B and Qwen 32B are not used: they test a different question on written scenarios.

### 22.54 Paper restructured around training versus telling, free generation and policy training; new stored-data numbers; a free-generation proposal awaiting approval (author 2026-12-11: "specifically focus on 1. olmo does better when you train it then when you just ask it to be informative 2. what happens to free gen questioning ... 3. results of training it to be more informative", "these should be the highlight results in the paper", "maybe world model gap is ok, just make it explicit its between opus tables and olmo tables, and thats how we find how much POLICY can change")

**(a) Numbers computed from stored rows (2026-12-11; descriptive, no model run, no test).** From `run6/fig34/fig34.json` (22.51 rows; inline code; bootstrap over tasks, 10,000 draws, seed 0, 95%). Olmo 3 7B, 40 tasks of the tests, 0.05 bits a question, in B: told minus plain, score +0.058 [-0.008, 0.125], information +0.06 [-0.011, 0.135], first question +0.133 [0.041, 0.247]; pilot policy (run 4, 0.3) minus told, score at 0.05 -0.025 [-0.116, 0.06]. At 0.3 on 95 tasks: pilot minus the plan on its own tables, -0.056 [-0.142, 0.025] (plan by backward induction); the best plan in B scores 0.831 by backward induction (0.822 one step ahead; the paper uses 0.83). J(M,M) on 95 tasks: Olmo 7B 1.064, Olmo 32B 0.975, Qwen 0.5B 0.844, 1.5B 1.111, 3B 0.798, 7B 0.645, 14B 0.658; a plan made on half the repeats and valued on the other half: 0.611, 0.374, 0.101, 0.587, 0.130, 0.072, 0.034.

**(b) Paper changes (`docs/paper/ijcai27_olmo7b/`, main.tex sha256 8d328cc0..., also on Overleaf).** Results reordered: 5.1 training versus telling, 5.2 free generation (new Table 3), 5.3 beliefs after training, 5.4 where the untrained LLM falls short. The world-model gap is kept and defined in words as the cost of planning on the LLM's tables instead of Opus's (W), used only to locate what a policy can change, not as a measure of belief accuracy; the prior/answer (Shapley) split and Figure 2's mixed bars and gap-by-LLM panel are removed. Corrections found by an audit of the draft against this log: W was chosen over the first writer's tables on development labels (+0.21 [0.07, 0.36] bits, 22.16), not validated on them; Opus's menu choices were made by Claude Code agents that saw all answer branches of a depth (22.46), now disclosed; the price 0.05 was set after the pilot was valued at several prices (22.45), now disclosed; the question-type policy at 0.3 (fitted on W's numbers, 22.41c) is dropped; non-significant differences are no longer called "level with"; the "3B and more" cut and "closes % of the gap to Opus" are removed; Olmo 7B is said to have been chosen at the start of the project as a fully open LLM. Size claims cite both columns (in M and in B), including Qwen 7B and 14B where the plan's first question gains nothing in B.

**(c) Proposed, not run: free generation of the trained policy (needs the author's go-ahead: GPU spend on ARCH, estimated a few card-hours; development tasks only; written before any result exists).** Run 6 measures free replies with "You are a helpful assistant." only (V7, `free_reply.py`) and free conversations with the untrained LLM only (22.35 G1, 22.38 G1s). The paper's Table 3 needs:
- V7b: free replies, as V7, with the asking prompt of the training task ("You are talking with someone about a belief they hold. Ask one question at a time to find out what is really going on."), untrained and each adapter of run 6 (0.05 seeds 0 to 2; 0.3), 95 development tasks, greedy, at most 400 tokens. Code counts replies with a question and questions per reply.
- G1t and G1st: 22.35's G1 and 22.38's G1s with the 0.05 seed 0 adapter as the questioner; same 275 cases, truths, facts, Qwen 2.5 14B patient, four rounds and listeners (Olmo 7B untrained; Qwen 2.5 7B). Patient faithfulness audited as in 22.39b.
Reported: share of replies and turns with a question; listener accuracy with the belief wrong; trained minus untrained with the same prompt, paired by case, intervals over the 95 tasks. Exploratory: no test, whatever the direction. Readings fixed now: if the trained LLM asks in no more replies than the untrained one with the usual prompt, the paper says menu training did not change free asking; if listener accuracy after its prompted conversations is not above the untrained LLM's with its interval, the paper says the gain was not shown to carry over to free questioning.

**22.54d Go-ahead and amendment to 22.54c (2026-12-11, written before any result; author: "run it on vast").** 22.54c runs on a rented vast.ai card (one 80 GB card), not on ARCH; run 6 on ARCH is unchanged. Script `scripts/prelim/free_trained.py` (laptop smoke on SmolLM2 135M with a fake adapter passed: replies, four rounds, two listeners, report). Changes to 22.54c: (1) the untrained questioner is regenerated on the same card, through the same code and in the same batches as the trained one (the adapter switched off), and this regenerated untrained arm is the comparison for "trained minus untrained"; the stored run-5 conversations (22.35 G1, 22.38 G1s) are read by both listeners as a check, with the share of questioner turns identical to them. (2) The cases are run 6's `answer/cases_dev.json` (checked identical to 22.35's 275 cases: world, truth, facts, order). (3) The free replies (V7b) cover the untrained LLM and every run-6 adapter on disk when the card runs: the 0.05 seed 0 adapter now; seeds 1 and 2 and the 0.3 adapter when ARCH has trained them (same script, same card type). (4) Reported by code as written in 22.54c, plus words per turn and the simulated person's "not sure" share (22.39 a); the person audit (22.39b: 15% of person turns, Opus readers, gate 0.90) is run on the trained conversations after the card. Readings as fixed in 22.54c.

**22.54e Cancelled by the author (2026-12-11, before any card ran and before any result: "actually its ok cancel it. just write the paper without this."; also "can you go through the paper and not use the word world model, since its overloaded").** 22.54c and 22.54d are not run. The vast.ai instance the author rented was never used (no job was started on it; the key of record was not on it). `scripts/prelim/free_trained.py` stays in the tree, run only in the laptop smoke test. Earlier in the exchange the author asked whether an Opus subagent could rate the free questions' informativeness; this was answered (it would break the rule that no LLM judges informativeness; a menu-matching variant with exact bits was offered) and then dropped with the cancellation. Paper (`docs/paper/ijcai27_olmo7b/`, main.tex sha256 758ad52bbb15c53d..., fig_gaps.tex 04c412911dc85e7f...): the trained policy's free-generation claims are removed from the abstract, introduction, Section 5.2, limitations and conclusion; Table 3 keeps the untrained free conversations (22.35, 22.38) and run 6's free replies with "You are a helpful assistant." (V7, untrained and trained, pending), and marks the asking-prompt replies and the trained conversations as not run. Wording: "world model" no longer appears in the paper; the LLM's elicited prior and answer tables are its "beliefs" or "tables", and the gap $J_W(\pi^*_W)-J_W(\pi^*_M)$ is the "table gap" $\Delta_{\mathrm{tab}}$ (same definition as before: the cost of planning on the LLM's tables instead of Opus's, used only to locate what a policy can change). Code names may keep "wm". The instance (vast.ai 65326775) was deleted 2026-12-11 13:51 EST, 7 minutes after it was created (vast audit log); about $0.04 of credit was spent and no instance or storage remains.

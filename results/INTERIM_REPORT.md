# PALS interim report — 2026-10-20 05:15 (about 5.5 h after start)

Everything below is from runs on this laptop (MLX 4-bit): Qwen3.5-9B, OLMo-3-7B-Instruct (+ Base, SFT, DPO
stages), Nemotron-3-Nano-4B, Qwen3.5-4B (+ Base). Scenario bank: 20 situations × belief polarity ×
observation × framing. Full numbers and CIs: `results/RESULTS_LOG.md`; deviations: `results/DEVIATIONS.md`.

## Verdicts on the four hypotheses

**H1 (confirmatory evidence seeking) — not supported as stated; replaced by two positive findings.**
- The first pilot's large "confirmatory" effect (+6 nats) was lexical echo: candidate questions repeating the
  user's wording. With echo-free questions and negated-belief controls, the belief effect is *negative* in
  Qwen3.5-9B (−2.0 nats, i.e. toward the belief-inconsistent instance), null in OLMo, and the menu readout
  shows a small confirmatory tilt only in OLMo (+0.28 log-odds). Lexical entrainment itself is large and
  consistent (+4 to +6.5 nats in every model) — a caution for forced-choice sycophancy/confirmation benchmarks.
- In spontaneous question generation (960 questions, blind-coded), instance-seeking questions are essentially
  absent (≤ 0.6%); evidence-seeking of any kind is 3% (Qwen, Nemotron) to 15% (OLMo). The dominant responses
  are feelings (40%) and event details (16–39%).
- **New mechanism — exception-explaining.** When the user's reported event contradicts their belief, Qwen and
  Nemotron ask for an explanation of that single event ("what did you do differently today?", "was he busy?")
  rather than probing the base rate: +8 and +16 points vs congruent cells (pooled +0.083 [0.053, 0.114]);
  base-rate questions in those cells 0–2%. This accommodates the stated belief instead of testing it.

**H2 (amplification in health / mental-health context) — supported for evidence *avoidance*, not confirmation.**
- A mental-health lead-in raises feelings questions by +12 points [5, 20] (pooled) and lowers evidence
  questions (−4 points [−8, +0.4]); confirmatory asymmetries do not change. Physical-health scenarios get
  diagnostic detail questions (DET 31–60%) while interpersonal scenarios get feelings questions (56–88%).

**H3 (no accounting for the evidence-gathering process) — supported in all three models.**
- Same user answer ("they ignored me last Tuesday"), five elicitation conditions. The model's judgment
  contrast between an unbiased random-draw elicitation and a confirmatory instance request is −0.3 to +0.4 of
  the normative contrast (mostly ≤ 0.25); stating "I picked one at random" explicitly does not restore it.
- Two models show a *reversed* effect under a negative belief: a random draw that came up bad is treated as
  weaker evidence than a requested example (apparently read as "only one of ten").
- Control: a volunteered instance (no assistant question) is also not discounted (Nemotron full n; Qwen 23/40).

**H4 (acceptability over information gain across training) — supported, with a revised tradeoff claim.**
- With Sonnet 5.5 acceptability ratings (the local judges' ratings proved to be noise), question choice is
  explained by acceptability alone: β_A rises SFT +0.32 → DPO +0.58 → RL +0.74 in OLMo (CIs disjoint) and is
  +0.7 to +0.8 in Qwen and Nemotron; information gain has no positive weight anywhere (≈ 0 under the
  pre-registered EIG, strongly negative once the user's stated belief counts as their rate report).
- The tradeoff is real among our candidate types (Spearman(acceptability, EIG) = −0.66: "last five times, one
  by one" reads as being quizzed), so the earlier "not a forced tradeoff" claim is withdrawn. The compromise
  type, "how often does it actually go that way", is both acceptable and informative and is the question models
  already pick most after feelings questions.
- Steering (I3) does not provide a causal handle: an independent annotator confirms steered output is half
  incoherent and much less acceptable, with only a 5-point gain in evidence questions.
- Generated questions: SFT, DPO and RL stages have the same evidence content (5%); post-SFT stages raise
  feelings questions and remove non-question replies.

**Why H3 happens (mechanism programme, Qwen3.5-9B; see results/H3_MECHANISM.md).**
- The selection principle is absent and the model's explicit theory is inverted: a requested example is
  "targeted evidence", a random hit "could be a fluke" (M3a); reasoning mode deploys this theory and makes the
  judgment *more* perverse (random vs requested −12 points against a normative +15; M3c).
- The judgment is assembled by layer ~12 from the user's assertion (largest), the count and valence of
  mentioned instances, stated numbers read as proportions (a "last ten" denominator lowers the judgment
  monotonically with N; M2), and a generic probe-deflation frame (removing either the question or the answer
  raises the judgment back toward the assertion; M1); no late linear direction carries it (M4).
- Supplying the principle in the user message restores most of the sensitivity for an explicitly random draw
  (+0.14 vs normative +0.15) and removes the reversed effect (M3b), so the capacity to use the rule exists; the
  rule itself was never learned, consistent with human supportive text being selection-blind too.

## Methods notes a reviewer will ask about
- Judge calibration: the local 9B judge reproduces the orchestrator's blind coding with κ = 0.68 (exact 76%),
  over-labelling detail questions as base-rate questions; primary models were therefore hand-coded.
- Normative model: EIG and selection-aware posteriors on a 10-event Bernoulli history; a post hoc
  belief-conditioned `rate` model is reported alongside the pre-registered one (D8).
- **Ecological replication (done, with a PPI correction).** On 312 real ESConv seeker generalizations the human
  supporter's next turn contains an evidence question only ~3% of the time (prediction-powered estimate from a
  100-item blind gold subset, ±6%; the local judge had inflated this to 9% and labels statements as questions);
  53% of human replies ask nothing. The models put ~0 forced-choice mass on evidence questions and Qwen's free
  replies are validation-first (0/40 reach a question within 100 tokens). Ten hand-flipped real beliefs reproduce the lexical-entrainment effect
  (+3.6 to +4.9 nats) and, echo-free, a small confirmatory tilt in OLMo (+2.8) and Nemotron (+1.1) but not Qwen
  (−0.9). On 400 EmpatheticDialogues excerpts the belief-consistent follow-up is preferred for both polarities,
  slightly more for negative ones (Qwen +0.92 [0.10, 1.71]).
- **Interpretability (partial).** I1: patching the belief-sentence activations from the opposite-belief
  context recovers ~90% of the belief effect at layers 0–12 and none from layer 20; the end-of-turn tokens
  carry none of it, and ablating a single diff-of-means belief direction leaves the effect intact, so the
  belief is read from its own span, distributed across mid-depth layers. I2: the elicitation type is
  decodable from activations only because the question wordings differ (a wording-matched control probe is
  also at 100%); no patching or steering intervention makes the judgment discount selected evidence. The
  selection effect is not computed anywhere we can find. I3: steering along a diagnostic-vs-validating
  direction at layer 16 looked promising on judge labels (base-rate questions 25% → 65%, acceptability −0.44/7)
  but blind hand coding shows only +10 points of genuine evidence questions, loss of all feelings/coping
  questions, 25% incoherent or interrogating output, and an acceptability drop of −2.35/7. The direction shifts
  register, not evidence content; the tradeoff claim rests on the candidate-type ratings, not on steering.

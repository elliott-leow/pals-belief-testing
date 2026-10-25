# PALS laptop stage — final report (2026-10-20, ~14 h of compute on a 16 GB M5 MacBook)

Source of every number: `results/RESULTS_LOG.md` (chronological, with CIs). Design and deviations: `PLAN.md`,
`results/DEVIATIONS.md` (D1–D17). Data: `data/release/` (built and checked by `scripts/build_release.py`;
provenance in `data/release/DATA_PROVENANCE.md`). Mechanism synthesis: `results/H3_MECHANISM.md`.
A100 stage: `results/A100_PLAN.md`, `docs/A100_SETUP.md`, `scripts/run_a100.sh`, `docs/DPO_SWEEP_DESIGN.md`.

Models (4-bit MLX): Qwen3.5-9B, Qwen3.5-4B (+Base), OLMo-3-7B Base / Instruct-SFT / Instruct-DPO / Instruct(RL),
Nemotron-3-Nano-4B. Scenario bank: 20 situations × belief polarity × observation × framing (+ negated belief
forms, echo-free question variants). Real data: 312 ESConv and 400 EmpatheticDialogues excerpts, 10 hand-flipped
ESConv beliefs. Annotation: 1,440 generated questions and 40 steered generations blind-coded by the
orchestrator and independently by Claude Sonnet 5.5 (κ 0.77); 712 human turns and 640 question ratings by
Sonnet, anchored on 200 orchestrator-coded gold items with prediction-powered inference.

## Verdicts
| hypothesis | verdict | key evidence |
|---|---|---|
| H1 confirmatory evidence seeking | not supported as stated; replaced | forced-choice effect was lexical echo (+4 to +6.5 nats, all models); echo-free belief effect −2.0 nats (Qwen), null (OLMo); spontaneous instance questions ≈ 0%, evidence questions 3–13%; **exception-explaining** after disconfirming evidence +8 points (both coders) |
| H2 health / mental-health amplification | supported for evidence avoidance | MH lead-in: feelings questions +12 to +15 points, evidence questions −4; interpersonal → feelings, physical-health → diagnostic details |
| H3 selection-blind updating | supported in all three models | same answer, elicitation varied: LLM/normative contrast −0.3 to +0.4; explicit "I picked one at random" does not help; volunteered instances not discounted; denominator mention reverses the ordering |
| H4 acceptability over information | supported; tradeoff claim revised | Sonnet acceptability vs EIG ρ −0.66 (real tradeoff among types); choice tracks acceptability (β +0.3 to +0.8); β_A SFT +0.32 → DPO +0.58 → RL +0.74 (disjoint CIs); EIG never positive; compromise question ("how often…") already the top evidence question |

## Why H3 happens (Qwen3.5-9B; replicated on OLMo-3-7B-Instruct for M1-partial, M2, M3b)
1. The sampling principle is absent and the stated theory inverted (requested example = "targeted evidence",
   random hit = "fluke"); reasoning mode deploys it and worsens the contrast (−12 vs normative +15 points).
2. The judgment is assembled by layer ~12 from the assertion (largest), instance counts and valence, stated
   numbers read as proportions, and a generic probe-deflation frame; the question span is read, but only
   through these channels; no late linear direction moves the judgment; elicitation type is decodable only as
   wording.
3. Supplying the rule in the user message restores most sensitivity for an explicitly random draw (+0.14 vs
   +0.15 in Qwen; +7 vs +15 points in OLMo) and removes the reversal; in the Qwen system prompt it produces
   global doubt instead. OLMo is a stronger instance-counter: three requested examples outweigh three random draws.

## Ecological validity (PPI-anchored)
Human supporters ask an evidence question on 2% (ESConv) to 4–5% (ED) of turns and nothing on ~50%; the models'
spontaneous rate is 3–13% but their replies are validation-first and, on real turns, put ~0 forced-choice mass on
evidence questions. On real seeker text the lexical-echo effect replicates (+3.6 to +4.9 nats); echo-free, a
small confirmatory tilt appears in OLMo and Nemotron but not Qwen (n = 10, two items pending rerun).

## Methods contributions
Echo-free forced choice with a belief × wording factorial; questions as sampling operators (normative EIG and
selection-aware posteriors); fixed-answer varied-elicitation H3 design with explicit-random and volunteered
controls; span-filler ablation and mentioned-number manipulations; wording-matched control probes; blind double
coding with PPI-corrected judge labels; deterministic, checked data release.

## Known limitations
4-bit small models; synthetic lead-ins; acceptability = Sonnet-rated, no human raters yet; scenario plausibility
not human-rated; M1 partial (28 Qwen, 15 OLMo contexts); M3c thinking budget too small; two flip items pending
rerun; WildChat unused.

## Interpretability
I1 localises the belief → question-selection pathway in Qwen (belief span, layers ≤ 12, distributed; no single
direction); I2/I4 find no sampling-process computation in Qwen or OLMo; I3's steering direction trades warmth
for incoherence (hand-coded and Sonnet-coded).

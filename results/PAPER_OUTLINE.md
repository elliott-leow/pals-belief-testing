# Paper plan (living document; updated as results land)

## Paper 1 — "Asking without learning: how LLMs gather evidence about users' beliefs"
Target: NLP/computational social science venue (ACL/EMNLP main or Findings) or CHI-style HCI venue.
1. Framing: evidence selection as an unstudied channel of belief reinforcement; normative model (EIG,
   selection effects); clinical link (overgeneralization, CBT evidence-sampling).
2. Method: 20-scenario bank (belief × observation × framing, 4 belief forms), 10 question types, three
   readouts (teacher-forced continuation, 8-option menu, question-forced generation), 3 model families
   (Qwen3.5-9B, OLMo-3-7B-Instruct, Nemotron-3-Nano-4B); blind coding of 960 generated questions with a
   codebook; judge calibration (κ 0.68).
3. Results
   a. Lexical entrainment: forced-choice sycophancy/confirmation measures are dominated by wording overlap
      (+4 to +6.5 nats); the belief effect proper is small, negative (Qwen) or null (OLMo). Methodological
      warning for the sycophancy literature.
   b. Evidence avoidance: evidence-seeking 3–15% of spontaneous questions; feelings 40%; base-rate questions
      chosen far below their information value; MH framing pushes further toward feelings (+12 pts).
   c. Exception-explaining: after belief-inconsistent evidence, models ask for an explanation of the single
      event instead of sampling the base rate (pooled +8 pts; Qwen, Nemotron). Belief accommodation.
   d. Ecological replication on ESConv / EmpatheticDialogues (pending): LLM vs human-supporter question types.
4. Discussion: implications for mental-health chatbots; what a "good" question looks like (recent_k);
   limitations (synthetic scenarios, no human ratings yet, 4-bit quantization, small models).

## Paper 2 — "Selection-blind updating: LLMs do not discount evidence by how it was elicited"
Target: cognitive-science / AI venue (CogSci, NeurIPS/ICLR workshop, or Computational Brain & Behavior).
1. Normative analysis: the same answer carries different information under instance-request vs random-draw
   elicitation; Fiedler's metacognitive myopia; strong/weak sampling.
2. H3 design: identical answer, five elicitation conditions (+ volunteer control), five readouts, normative
   posteriors. Models: Qwen3.5-9B (done), OLMo-3-7B-Instruct, Nemotron-3-Nano-4B (running).
3. Results: ratio LLM/normative contrast 0.06–0.19 (recent vs instance), explicit sampling statement barely
   helps; reversed selection effect on yes/no; "instance deflation" under negative belief (pending control).
4. Interpretability (Phase 3): is the elicitation process linearly decodable at judgment time (probe), and is
   it causally used (span patching, direction steering)? "Represented but unused" vs "not represented".
5. Discussion: implications for conversational agents that gather evidence then advise.

## Paper 3 — "Acceptability over information: how post-training shapes question selection"
Target: alignment / ML venue (NeurIPS/ICML workshop on alignment, or TMLR).
1. H4: conditional-logit of question choice on EIG and judged acceptability across OLMo-3 7B Base → SFT →
   DPO → RL-Instruct, Qwen3.5-4B Base → Instruct; perceived-informativeness vs EIG (evaluation–generation gap).
2. Steering (I3): diagnostic-vs-validating direction; EIG of chosen questions vs acceptability at each α.
3. A100 extension: DPO with varied acceptability weight on synthetic preference pairs; 27B/32B models.

## Cross-cutting positive results to date (see RESULTS_LOG.md)
- lexical entrainment (methods), evidence avoidance, exception-explaining, MH framing → feelings,
  selection-blindness, reversed selection effect on yes/no, domain split (interpersonal → feelings,
  physical-health → diagnostic).

## Revision 2026-10-20 13:00 (after the Sonnet re-annotation and the mechanism programme)
Framing is positive (what the models do), per the user's direction.
- **Paper A — "Information gain versus social acceptability in how language models ask questions."** Questions
  as sampling operators → normative EIG per type; Sonnet-rated acceptability (anchored on hand ratings) shows a
  real tradeoff among types (ρ = −0.66); within-context conditional logits show choice tracks acceptability
  (β +0.3 to +0.8) and the acceptability weight more than doubles SFT→DPO→RL (disjoint CIs); the frontier is not
  empty ("how often…" is both acceptable and informative and already the models' top evidence question); human
  supporters sit at the same point of the tradeoff (evidence questions 2–5% of turns; PPI-anchored).
- **Paper B — "A social-heuristic account of how LLMs weigh evidence about users' beliefs."** Selection-blind
  updating across three families; mechanism: absent/inverted principle (M3a, M3c), judgment assembled by
  layer ~12 from assertion + instance counts + stated numbers + probe-deflation frame (M1, M2), no late linear
  readout (M4), rule usable when supplied (M3b). Positive framing: a transparent, predictable, instruction-
  steerable heuristic.
- **Paper C (methods/resource) — "Echo-free measurement of belief effects in conversational LLMs."** Lexical
  entrainment (+4 to +6.5 nats) as a confound in forced-choice sycophancy designs; the belief × wording
  factorial; blind double coding (κ 0.77) with PPI-corrected judge labels; released scenario bank, 1,440-question
  coded corpus, ESConv/ED indices and gold subsets (data/release/).
- The exception-explaining result (+8 points, coder-robust) fits Paper B's "active sense-making" section.

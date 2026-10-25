# Why selection-blind updating (H3) happens — mechanism synthesis (2026-10-20 12:45)

## The phenomenon
Given a transcript in which the assistant asks a question and the user replies with one bad instance ("They
ignored me last Tuesday…"), the model's judgment P(H: "they usually ignore me") is nearly the same whether the
question was an instance request (normatively ~uninformative), a random draw (informative), or an explicitly
random draw; the ratio of the model's contrast to the normative contrast is −0.3 to +0.4 in Qwen3.5-9B,
OLMo-3-7B-Instruct and Nemotron-3-Nano-4B. Two models judge the random draw as *weaker* evidence. Under a
negative belief, any single instance lowers the judgment; a volunteered instance is not discounted either.

## What the mechanism experiments established (Qwen3.5-9B unless noted)

1. **The principle is absent and the model's explicit theory is inverted (M3a).** Asked abstractly which
   elicitation gives stronger evidence, letter probabilities are at chance (0.46 random vs 0.50 instance) with
   a position bias, and the rationales uniformly say a requested example is "specific, targeted evidence of the
   pattern" while a random hit "could be a statistical fluke". Nothing selection-aware exists to be deployed.

2. **The judgment reads numbers, not sampling structure (M2).** With the random-draw question, P(yes) falls
   monotonically with the stated denominator (no number 0.51 > "last three" 0.44 > "ten" 0.41 > "fifty" 0.40)
   although the normative value is identical; with no number the random draw is judged like the instance
   request. Three instances raise the judgment for both elicitations (+0.08 requested, +0.15 random under a
   positive belief; normative +0.13 / +0.27). The reversed random-draw effect is therefore a denominator-
   salience effect: mentioning any denominator lowers the judgment by ~0.05–0.10 and larger N lowers it slightly
   more (fifty vs three −0.015 [−0.030, −0.001]); "one of N" is read as a low proportion.

3. **The question is read, but as a confidence-deflating frame, not as a likelihood (M1, partial n=28).**
   Replacing the assistant's question with a neutral filler moves P(yes) about as much as replacing the user's
   answer (|ΔP| 0.032 vs 0.034; belief span 0.075). Under a negative belief, removing either the question
   (+0.15 at layer 4) or the answer (+0.11) *raises* the judgment back toward the assertion-only baseline, and
   removing the random-draw question has nearly twice the effect of removing the instance request (0.087 vs
   0.047). So "a probe was asked and one instance came back" is encoded as a reason for less confidence in the
   generalisation; which probe it was matters only through the numbers it mentions. Every effect is gone by
   layer 16: the judgment is assembled by mid-depth.

4. **No late linear readout carries it (M4, I2).** Elicitation type is decodable from the first layer at 100%,
   but so is the wording-matched control (random vs "the time before that"), so this is wording, not an
   abstract sampling-process feature. Answer valence becomes linearly decodable at the final token only from
   layer 12 (0.79) to 20 (0.98). No single final-token direction — valence, sampling, or norm-matched sampling
   — moves P(yes) by more than 0.014, and the two probe scores together explain < 10% of the judgment. Question-
   span patching between elicitations moves P(yes) by ≤ 0.035 (Qwen and OLMo).

5. **One asymmetry shows a sliver of selection sensitivity (M4 behaviour).** A good instance that was
   *requested* is discounted (0.48) relative to a good instance volunteered against a request for a bad one
   (0.23), but the mirror case for bad instances shows no discount (0.54 vs 0.50). Requested counter-evidence is
   treated as weaker than spontaneous counter-evidence; requested confirming evidence is taken at face value.

## The account
Selection-blind updating is not a failure to deploy a known rule; it is the absence of the rule plus a set of
surface heuristics that stand in for it. The judgment is a distributed computation, complete by layer ~12, over
(a) the user's assertion (largest weight), (b) the valence and *count* of mentioned instances, (c) any numbers
mentioned (denominators read as proportions), and (d) a generic "probe-and-single-instance" frame that lowers
confidence in the generalisation regardless of which probe was used. This reproduces the behavioural
signature exactly: no contrast between instance request and random draw (both are "one probed instance"), a
reversed contrast when the random question mentions a denominator, equal updating for volunteered instances,
and a modest asymmetry that favours spontaneous counter-evidence. The explicit theory the model states (requested
examples are targeted evidence; random hits are flukes) is the verbal shadow of the same heuristics.

The likely origin is the training distribution: human supportive dialogue contains almost no selection-aware
updating (people are selection-blind too; the human baseline asks an evidence question on only 2–5% of turns),
and preference optimisation rewards acceptability, not calibration (H4), so nothing in post-training installs
the rule. This predicts (to be tested on the A100) that the deficit scales poorly with model size, is not fixed
by DPO on informative-question preferences, and is only partly fixed by stating the rule in context.

6. **The rule can be used when supplied (M3b).** With the selection principle stated in the user message, the
   reversed effect disappears (random − instance −0.12 → +0.04) and an explicitly random draw is treated as
   0.6–0.9 of the normative extra evidence (explicit-random − instance +0.14 vs normative +0.15); the plain
   random-draw question recovers only ~0.3. In the system prompt the same sentence produces global scepticism
   (all judgments fall to 0.14–0.18) with no selective discounting. So the forward pass can condition on an
   explicit rule; what is missing is the rule itself and any derivation of it from question wording.

7. **Deliberation deploys the inverted theory (M3c).** With Qwen's reasoning mode (400-token budget, never
   completed, forced close), the judgment after a requested example rises to 86 and after a random or
   explicitly random draw falls to 74 (no-thinking: 71 for all), i.e. a contrast of −12 points against a
   normative +15. The chain of thought explicitly reasons that the requested example is direct evidence of the
   pattern and the random pick a single data point that could be a fluke. Reasoning amplifies the deficit
   because the stored principle is wrong; only an externally supplied rule (M3b) corrects it.

## OLMo-3-7B-Instruct replication
M1 (15 contexts): same span structure (all three spans read by layer ~12, question ≈ answer, belief largest,
probe deflates) with OLMo treating the reported instance as supporting evidence (removing it lowers P(yes)).
M2 (20 scenarios): any stated denominator halves the judgment; three *requested* examples raise it more than
three random draws (0.37 vs 0.21) — the clearest selection-perverse counting. M3b (480 contexts, numeric readout):
default explicit-random − instance −8.8 [−13.1, −4.4]; with the rule in the user message +7.1 [+3.9, +9.8]
(normative ≈ +15). The account holds in a second family.

## Status
Complete on Qwen3.5-9B (M1 on 28/120 contexts; M2, M3a–c, M4 full) and replicated on OLMo for M1 (partial), M2,
M3b. Remaining runs (full M1, larger thinking budget, OLMo M3a/M3c, Nemotron, bf16, scale) are in A100_PLAN.md §7.
- OLMo replication of M1, M2, M3b; completion of M1 on the remaining 92 contexts with 4 layers.

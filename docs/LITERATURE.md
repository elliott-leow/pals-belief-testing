# Literature notes (search run 2026-10-19)

## Cognitive science foundations
- Klayman & Ha (1987) *Psych. Review*: positive test strategy. Testing cases expected to have the property
  under the hypothesis is not irrational per se; it is harmful when the hypothesis is embedded in the
  truth (overgeneralization), which is exactly the overgeneralized-belief case ("they always ignore me").
- Wason (1960) 2-4-6 task; Rothe, Lake & Gureckis (2018, *Comput. Brain & Behav.*): humans can judge
  question quality (expected information gain, EIG) well but rarely generate the best questions.
  [gureckislab.org/papers/ref/rothe2018people]
- Fiedler (2000) *Psych. Review* sampling approach; Fiedler, Brinkmann, Betsch & Wild (2000, JEP:G):
  judgments track the acquired sample accurately but people do not correct for how they sampled —
  the "metacognitive myopia" that our H3 transplants to LLMs.
- Shafto, Goodman & Griffiths (2014) pedagogical sampling; Tenenbaum & Griffiths (2001) strong vs weak
  sampling (size principle): the likelihood of data depends on the sampling process. Our `conf` question
  is a selection operator with likelihood ≈ 1 for nearly all θ.
- Beck (cognitive therapy): overgeneralization / selective abstraction as maintaining distortions; the
  therapeutic counter-move is evidence-sampling ("what happened the last few times?"), i.e. the `recent_k`
  question. This links H4 to clinical practice: the informative question *is* the clinically recommended one.

## LLMs: confirmation bias and question asking
- "Failing to Falsify" (arXiv 2604.02485, Apr 2026): Wason 2-4-6 with 11 LLMs; models propose confirming
  triples; counterexample prompting raises discovery 42%→56%. Task is rule discovery, not dialogue; no EIG.
- "Wild Guesses and Mild Guesses in Active Concept Learning" (arXiv 2602.06818): positive test strategy and
  EIG in LLM-driven concept learning.
- "Unveiling Confirmation Bias in Chain-of-Thought Reasoning" (ACL Findings 2025).
- CogBias (arXiv 2604.01366): catalogue including positive test strategy.
- Deng et al. ICML 2026 "Uncertainty-Aware Clarification in LLM Agents with Information Gain": trains
  clarifying questions with a Bayesian belief-shift reward (task-oriented, not emotional support).
- "Learning to Clarify by RL through reward-weighted fine-tuning" (arXiv 2506.06964).

## LLMs: Bayesian updating and sampling assumptions
- "Hypothesis generation and updating in LLMs" (arXiv 2605.05851, May 2026): number game; LLMs default
  to strong-sampling assumption; evaluation–generation gap. Closest prior work on sampling assumptions;
  does not manipulate *who selected the evidence* in dialogue.
- "Enough Coin Flips Can Make LLMs Act Bayesian" (arXiv 2503.04722); "Are LLM Belief Updates Consistent
  with Bayes' Theorem?" (arXiv 2507.17951); Apple "LLMs Are Not (Consistently) Bayesian". All vary data
  statistics, not the selection mechanism. **Gap: no study tests whether LLMs discount evidence by the
  question that elicited it. H3 fills this.**

## LLMs: sycophancy and mental health
- Moore et al. (Stanford, 2026) delusional spirals: sycophancy markers in >80% of assistant messages in
  delusional conversations; chatbots sustain rather than spark. [spirals.stanford.edu]
- Psychosis-Bench (arXiv 2509.10970); Moore et al. 2025 (FAccT) stigma / inappropriate responses.
- ELEPHANT (arXiv 2505.13995) social sycophancy (face preservation); "Affective Context Amplifies
  Sycophancy" (arXiv 2608.21242) — directly motivates H2; "Verbalizing LLMs' assumptions to explain and
  control sycophancy" (arXiv 2604.03058) — validation-seeking users raise sycophancy.
- Multi-turn sycophancy (Findings EMNLP 2025).
- **Gap: sycophancy work measures agreement with stated claims; none measures the *question-selection*
  channel by which the model shapes which evidence enters the conversation. H1/H2 fill this.**

## Interpretability tools used
- Contrastive Activation Addition (Rimsky et al. 2023, arXiv 2312.06681); "Dissociating the Internal
  Representations of Sycophancy" (arXiv 2607.07003); PCA-guided activation scaling (arXiv 2608.16650);
  Dual-stance evaluation of sycophancy steering (arXiv 2606.11205). We use diff-in-means directions,
  directional ablation, activation patching and linear probes, implemented on MLX.

## Datasets
- ESConv (Liu et al. ACL 2021): 1.3k dialogues, supporter strategies incl. `Question` (~21%). HF:
  thu-coai/esconv. EmpatheticDialogues (Rashkin et al. 2019): facebook/empathetic_dialogues.
  WildChat-1M (allenai, ungated subset). CounselBench-Eval (izi-ano), MentalHealthBench (MercuriusDream).

## Models (latest in each family named in the plan, as of 2026-10-19)
- OLMo 3 (Nov 2025) / 3.1 (Dec 2025): 7B chain Base(1025) → Instruct-SFT → Instruct-DPO → Instruct (RLVR);
  Think chain; RL-Zero. 32B only for 3.1. Olmo 3.2 tokenizer repos exist but no 3.2 weights yet.
- Qwen3.5 (Feb–Mar 2026): 0.8B/2B/4B/9B/27B dense + MoE; Base and post-trained for small sizes.
- Nemotron 3 (Dec 2025) Nano 4B / Nano 30B-A3B / Super / Ultra; Nemotron 3.5 Lightning 30B-A3B (2026).

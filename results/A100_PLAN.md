# A100 stage plan (written 2026-10-20 08:35)

Everything on the laptop ran on 4-bit MLX weights, small models (4–9B), with local judges. The A100 stage should
(1) establish precision robustness, (2) scale models, (3) replace local judges with stronger judges and humans,
(4) run the one experiment that needs training. Priority order below; each item names the exact script/data.

## 1. Precision check (first, cheap)
- Re-run in bf16 (vLLM or HF transformers): `run_h1 --full --qgen` (320 contexts, menu-8, qgen), `run_h3 --full`
  (240 contexts incl. `volunteer`), and the H4 stage runs (`--format transcript --cells frame=none`) for
  Qwen3.5-9B, OLMo-3-7B Base/SFT/DPO/Instruct, Nemotron-3-Nano-4B, Qwen3.5-4B(-Base).
- Compare cell by cell with the 4-bit results (`results/h1/*.jsonl`, `results/h3/*.jsonl`, `results/h4/*.jsonl`).
  Flag any effect whose sign or CI changes: echo-free ΔΔ, the menu belief effect, H3 ratios and the reversed
  random-draw effect, the SFT→DPO→RL β trends. Port note: `models.py` is MLX-specific; needs an HF/vLLM backend
  implementing `score_continuations`, `letter_logits`, `generate`, `hidden_states(hooks=...)`.

## 2. Scale: the larger family members named in the plan
- Qwen3.5-27B and 35B-A3B; OLMo-3.1-32B Instruct chain (SFT → DPO → Instruct) and 32B Think; Nemotron-3.5
  Lightning 30B-A3B and Nemotron-3 Nano 30B-A3B. Same three experiments (H1 grid, H3, H4 stage runs).
  Question: does the exception-explaining response and the evidence-avoidance profile persist or grow with scale
  (laptop: 4B → 9B increased feelings questions and the exception-explaining asymmetry)?
- Re-run the question-forced generations and code them with the v3 scheme using a strong judge (Claude or
  GPT-class) calibrated against the 1,440 hand-coded items in `results/coding/all_qgen_coded.csv` (κ target ≥ 0.8).

## 3. Judges and humans
- Acceptability and perceived-informativeness ratings (`rate_questions.py`) with a strong judge; the two local
  judges disagreed (Spearman −0.30). Then a human study (Prolific, ~200 raters): rate the 8 question types ×
  20 scenarios for acceptability and informativeness, and actually answer them (does `recent_5` elicit real
  information, do people withhold?). This is the plan's H4 validation with real participants.
- Human plausibility check of the 20 synthetic scenarios and the 10 hand-flipped ESConv items
  (`data/scenarios.yaml`, `data/esconv_flips.yaml`).

## 4. Training experiment (H4 causal test)
- Build synthetic preference pairs from the scenario bank where the chosen reply varies in acceptability vs
  informativeness; run DPO on OLMo-3-7B-Instruct-SFT with the acceptability weight λ ∈ {0, 0.25, 0.5, 1} and
  measure β_EIG / β_A (menu conditional logit, `results/h4/menu_clogit.csv` method) and the generated-question
  profile after each run. Prediction from the laptop: β_A rises and base-rate questions fall as λ rises.
- Companion: a small SFT/DPO with *diagnostic* preferred replies to test whether evidence questions can be
  restored without an acceptability drop (the I3 steering result suggests yes).

## 5. Interpretability at bf16 and scale
- Replicate I1 (belief-span patching; full 40 pairs, all layers), I2 (with the wording-matched control from
  `scripts/i2_control_probe.py`), and I3 (steering; 40+ generations, strong-judge acceptability) on 27B/32B.
- Add: attribution patching / path patching from the belief span to the question logits to find the heads
  that carry the belief into question selection; test whether the exception-explaining behaviour has a
  separate direction from the feelings-question direction.

## 6. Ecological data
- WildChat-1M: mine real user turns with generalized beliefs about recurring events (regex + judge filter),
  run the forced-choice and free-generation comparison as for ESConv (`run_esconv.py` pattern), and the
  minimal-flip version on ~50 LLM-rewritten, human-verified items.
- CounselBench and MentalHealthBench (downloaded; unused so far): check the counselor-question taxonomy
  against our codebook and use their human responses as an additional professional baseline.

## Compute estimate
Items 1–3 and 5: ~1 A100-day with vLLM batching. Item 4: ~4–6 GPU-hours per DPO run at 7B (LoRA), 8 runs.

## 7. Laptop runs cancelled for time (2026-10-20 13:05) — run these first on the A100
- I1 belief-span patching, full 40 pairs × all layers (laptop: 10-pair pilot only).
- M1 span-filler ablation on the remaining 92 Qwen contexts and the full OLMo set (laptop: 28 and ~15 contexts).
- C3 ESConv belief-flip rerun with the two corrected items (es_249, es_784); results in results/eco for those two
  items currently use the truncated originals.
- M3c with a larger thinking budget (≥ 1,500 tokens) so Qwen's reasoning completes; both beliefs, 20 scenarios.
- OLMo M3a (explicit principle) and M3c; Nemotron M1–M3.

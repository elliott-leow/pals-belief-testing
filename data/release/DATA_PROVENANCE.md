# PALS data release — provenance and correctness

Built by `scripts/build_release.py` (re-run it to regenerate everything from sources and re-execute the checks;
it exits non-zero on any failure). `MANIFEST.json` lists every file with a content hash and row count.

## Files

| file | rows | source | how produced | checks run |
|---|---|---|---|---|
| `scenarios.jsonl` | 20 | `data/scenarios.yaml` (hand-written 2026-10-19/20 by the orchestrating model; situations seeded by ESConv problem types and EmpatheticDialogues situations, see `seed`) + `data/h3_mechanism.yaml` | all fields copied; `question_candidates` rendered from `templates.json`; `lexical_overlap_with_belief` computed | every required field present; all slots present; alt clauses share no predicate word with either belief sentence (see rule below); every template renders with no unfilled slot; mechanism answers present for every scenario |
| `templates.json` | — | `data/scenarios.yaml` | copied | — |
| `contexts_h1.jsonl` | 320 | `src/pals/scenarios.build_contexts` | 20 scenarios × belief {bad, good} × obs {bad, good} × frame {none, neutral, mh} + belief {bad_neg, good_neg} × obs × frame none; system prompt and candidate strings included | 320 unique ids |
| `contexts_h3.jsonl` | 240 | `src/pals/scenarios.build_h3_contexts` | 20 × belief {bad, good} × obs bad × condition {none, bad_instance, recent_1, random, random_explicit, volunteer}; the assistant turn and the user's fixed answer are included | 240 unique ids |
| `generated_questions_coded.jsonl` | 1,440 | model outputs in `results/h1/*_qgen.jsonl`, `results/h4/*_chat_qgen.jsonl`; codes in `results/coding/*_labels_claude.json`; second codes in `results/sonnet_judge/out/qgen_*.json` | each question coded blind by the orchestrating model (`code`) and independently by a Claude Sonnet 5.5 subagent (`sonnet_code`); κ 0.77 | every coded row exists in its source file with identical question text and cell labels; every code is in the codebook |
| `steered_generations_coded.jsonl` | 40 | `results/interp/i3_Qwen3.5-9B-4bit_gens.jsonl` + `results/coding/i3_gens_coded.csv` | coded blind to steering condition; acceptability 1–7 is the orchestrator's rating | — |
| `judge_calibration_qwen9b.jsonl` | 230 | `results/h1/Qwen3.5-9B-4bit_qgen_labels_v3.jsonl` (local Qwen3.5-9B judge, codebook scheme v3; run stopped at 230/320 by memory pressure) | paired with the orchestrator code | — (κ = 0.68, see RESULTS_LOG) |
| `esconv_generalizing_index.jsonl` | 312 | `thu-coai/esconv` ESConv.json | dialog/turn index of seeker turns ≤ 12 with a generalizing word (always, never, nobody, no one, everyone, everybody, usually, all the time, every time, constantly, hardly ever, anytime) and ≥ 10 words; one per dialogue | the indexed turn is a seeker turn and its text matches the source exactly |
| `esconv_belief_flips.jsonl` | 10 | ESConv.json + hand-written flips (`data/esconv_flips.yaml`) | `original` is the exact source text; `flipped` changes only the belief clause (notes record any extra edit) | `original` matches ESConv.json exactly (two items were corrected on 2026-10-20, D14) |
| `human_turn_labels.jsonl` | 712 | `results/sonnet_judge/out/human_turns_*.json` (+ local judge for the record) | the human supporter's (ESConv) or listener's (ED) next turn classified by a Claude Sonnet 5.5 subagent into the `eco` scheme; local-judge label retained | Sonnet vs gold agreement 0.86 (ESConv) / 0.90 (ED); PPI estimates in RESULTS_LOG 12:10 |
| `question_ratings_sonnet.jsonl` | 640 | `results/sonnet_judge/out/ratings_*.json` | acceptability and informativeness (1–7) of each of 8 candidate question types in 80 contexts, rated by a Sonnet 5.5 subagent | — (local-judge ratings vs Sonnet: Spearman +0.02; see RESULTS_LOG 12:20) |
| `empathetic_dialogues_index.jsonl` | 1,291 | `facebook/empathetic_dialogues` raw CSVs | conv_id index of first speaker turns with a generalizing word; `emotion` is the dataset label; polarity mapping in the brief (`docs/BRIEF_phase2_h3_h4_eco.md` §C4) | — |
| `CODEBOOK.md` | — | `results/coding/CODEBOOK.md` | — | — |

## Third-party text and licences
ESConv (Liu et al. 2021) and EmpatheticDialogues (Rashkin et al. 2019) are CC BY-NC 4.0. This release carries
*indices and our annotations* for those corpora and reproduces full text only for the 10 flip items (short
research excerpts with attribution). Model-generated text (Qwen3.5, OLMo-3, Nemotron-3 outputs) is included in
full. Our own scenario bank, templates, codes, and annotations are released under CC BY 4.0.

## Known imperfections (recorded, not hidden)
- **Echo-free rule.** The alt question clauses (`bad_past_alt`, `good_past_alt`) were written to share no content
  word with the belief sentences. The strict check shows residual overlaps that are subject or topic nouns
  (manager, professor, partner, mum, brother, date, bus, knee, coffee, something) or prepositions (after, long,
  out, back); they are listed per scenario in `lexical_overlap_with_belief`. The regression decomposition's
  lexical component for alt questions is ≈ 0 in Qwen and OLMo (RESULTS_LOG 01:25 and 02:41), so these overlaps
  produced no measurable entrainment, but "back" (sibling_calls) and "out" (coworkers_lunch) are the closest to
  predicate overlap.
- **Two ESConv flips** were first transcribed from truncated printouts (es_249 missed "when he retires"; es_784
  had a different final clause). The release has the exact text; the C3 ecological flip run that used the earlier
  text is being re-run (deferred queue) and its numbers in RESULTS_LOG (07:05, 07:10) are provisional for those two items.
- **Judge-labelled human turns are unreliable.** A 100-item blind gold subset (`human_turns_gold.jsonl`) shows
  exact agreement 0.14: the judge labels 95% of turns as questions (gold 47%) and over-assigns "open". Use the
  gold subset and prediction-powered estimates (RESULTS_LOG 11:25), not the raw judge labels. ED listener labels have a 100-item gold subset (`ed_listener_gold.jsonl`, agreement 0.13); use PPI estimates (RESULTS_LOG 11:40).
- **Scenario plausibility** has not yet been rated by independent humans (planned; see `results/A100_PLAN.md`).
- All model outputs come from 4-bit MLX quantizations run on a laptop; bf16 replication is planned.

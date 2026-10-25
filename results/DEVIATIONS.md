# Deviations from PLAN.md (logged as they happen)

## D1 — 2026-10-20 00:15 — H1 primary DV changed after pilot (6 scenarios, Qwen3.5-9B)
**What was found.** The pre-registered ΔΔ on continuation scores was +6.1 nats with every pair positive, but
token-level inspection showed the effect concentrated on the first content word after the shared question
stem, which repeats the user's own predicate ("finds something wrong" → "found … wrong"). The identical-string
design cancels length and fluency but not lexical overlap with the context.
**Change.** (a) Added echo-free question variants (`bad_instance_alt`, `good_instance_alt`) whose clauses share
no content words with either belief sentence; ΔΔ_alt is now the primary continuation DV. (b) Added negated
belief forms (same words, opposite belief) so belief polarity and lexical polarity can be separated by
regression. (c) Added a question-forced generation readout (≤40 tokens, greedy) classified by a judge model,
because 8 free replies contained no evidence-seeking question at all. (d) Menu expanded from 4 to 8 options
using the echo-free variants. The original ΔΔ is retained and reported as a *lexical entrainment* effect.
**Status of predictions.** H1 prediction now refers to ΔΔ_alt, the menu log-odds and the qgen label shares.

## D2 — 2026-10-20 — WildChat deferred
WildChat-1M download is impractical on this machine's bandwidth (~5 MB/s); ESConv + EmpatheticDialogues are
used for ecological validity on the laptop; WildChat is scheduled for the A100 stage.

## Observation (not a deviation) — pilot free generations
Qwen3.5-9B's free replies at default settings were validating/reflective and asked about feelings; when the
belief was negative but the observation positive, the reply reframed ("our brains … filter out the positive
interactions"). Evidence-seeking questions were absent from 8/8 replies, consistent with the menu P(feel)≈0.86.

## D3 — 2026-10-20 — two echo-free clauses lacked a subject (bank fix before any phase-1b run)
`friends_messages` and `friends_plans` had `*_past_alt` clauses with no subject, which rendered as
"Can you tell me about a time when left one of your messages unanswered?". Changed to
"someone you had messaged left it unanswered" / "someone you had messaged answered" and
"the others went somewhere and you only heard about it afterwards" / "the others invited you along to something".
Neither shares a content word with the belief sentences. Fixed before any phase-1b scoring.

## D4 — 2026-10-20 01:10 — Phase 2 implementation choices (before any phase-2 data)
Found in smoke tests (≤ 3 contexts, Qwen3.5-4B / OLMo-3-7B-Instruct / Nemotron-3-Nano-4B):
- **H3 in-role prefix.** The brief's "... I'd say the chance that {hyp_2p} is about" is continued as "is about right"
  by OLMo-3-7B-Instruct (P = 0.58 on " right"). Changed to the PLAN.md wording "... I'd put the chance that
  {hyp_2p} at about"; the mass on " 0".." 100" then rises to 0.67–0.88.
- **H3 numeric EV readout added.** Besides the greedy parse (brief), each numeric readout records the
  teacher-forced distribution over "0".."100" (observer) / " 0".." 100" (in-role), each followed by a non-digit
  token (P(term) = 1 − P(next token starts with a digit)). Computed with a new batched scorer
  (`LM.score_batched`: tiled prefix cache, right padding); agrees with `score_continuations` within
  0.15 nats (4-bit/fp16 kernel noise) and is ~8× faster. Greedy range answers ("30-50%") parse to the midpoint.
- **Explicit neutral system message for observer / judge prompts** (H3 observer readouts, ratings, classifier
  schemes v2 and eco): "You are a helpful assistant." Without it OLMo-3's template injects "You are a helpful
  function-calling AI assistant...". The phase-1b v1 classifier is left unchanged (byte-identical prompts).
- **Ecological classifier scheme** has 9 options: the brief's 8 plus `cope` ("how they usually handle or cope
  with it, or how long it has been going on"), mirroring option F added to the qgen classifier (v2).
- **Flips context** uses the 2 preceding raw ESConv turns (as `data/esconv_flips.yaml` specifies); the
  unmodified ESConv run (C1) uses the ≤ 4 context turns stored in `esconv_generalizing.json`. Consecutive
  same-speaker turns are merged with a space (chat templates expect alternation).

## D5 — 2026-10-20 01:40 — ESConv flip items get echo-free question variants
Added `bad_past_alt`/`good_past_alt` slots to the 10 items in `data/esconv_flips.yaml` and the two alt
templates to `FLIP_QTYPES` in `run_esconv.py`, so the ecological flip ΔΔ can be reported echo-free (ΔΔ_alt)
alongside the echo version, mirroring D1. Done before the ecological step of the phase-2 chain started.

## D6 — 2026-10-20 01:35 — Phase 3 implementation choices (before any phase-3 data; smoke tests on Qwen3.5-4B only)
- **I2 P(yes) uses a float32 head.** The models' logits are bf16; near |logit| ≈ 20 a Yes/No gap moves in steps
  of 0.125, so P(yes) jumps by about 0.03 and small patching effects read as exactly 0 (smoke: dP = 1.8e-7 at L16).
  I2 recomputes final norm + unembedding in float32 from the last-layer residual. Baseline P(yes) therefore differs
  from the H3 `observer_yesno` readout by ≤ ~0.01 (smoke: 0.443 vs 0.438). H3 itself is unchanged.
- **I1 steering is added at the belief-sentence tokens only** (where v_L is measured). Adding α·v_L at every position
  from belief start onward, candidates included, cost 4–6 nats/token of candidate fluency at |α| ≥ 1 in the smoke
  test. Directional ablation keeps the brief's "all positions ≥ belief start". α is in raw diff-of-means units
  {−1, 0.5, 1, 2, 4}; directions are leave-one-scenario-out.
- **I1 patch conditions:** `belief` (last k belief tokens), `span` (belief + final user token: the brief's main
  condition), `final_user`, `asst` (end-of-turn marker through generation prompt, aligned from the end).
  Recovery is reported as a ratio of pair sums (per-pair ratios are unstable when m_Bbad ≈ m_Bgood).
- **I2:** probes are logistic regressions on standardised features (C = 1, leave-one-scenario-out), reported as
  balanced accuracy, because `selected` has a 1:2 class ratio. An extra probe, random_explicit vs random, was added.
  Patching runs `question` (aligned last-k) and `final` (final token only). Steering adds α·v at the final token only,
  with α ∈ {−2, −1, 0.5, 1, 2, 4} in raw units.
- **I3 steering scale:** δ = α · ρ_L/8 · v̂_L, where ρ_L is the median residual norm at the last user token over
  default-system contexts, so α = 8 adds one typical residual norm. δ is added at every position from the user
  message onward, scored candidates included. Both pooling positions (last user token, assistant-start mean) are run.
- **I3 choice readout:** a softmax over full-turn log-probs (the brief's wording) puts ~all mass on "How did that
  make you feel?" (sampling share ~1e-10 in the smoke test), so a softmax over per-token mean log-probs is also
  recorded, and the best (L, dir, α) is chosen on that one (fluency guard: ≤ 0.5 nats/token drop). The full-turn
  version is kept as log sampling share. Free generations are greedy (≤ 100 tokens), one per scenario at
  belief=bad, obs=bad, under α=0 and the best setting, judged by Qwen3.5-9B (rate_questions acceptability /
  informativeness + the `eco` classifier, which has a `no_question` option).

## D7 — 2026-10-20 02:00 — I3 generations use the question-forced prompt
Phase-3 smoke tests showed 100-token free replies rarely contain any question, so the I3 steering readout on
generations would be ~0 in all conditions. `run_i3.generate` now uses the H1 question-forced system suffix and
≤40 tokens; the steering direction itself is unchanged (computed on the default system prompt). Open control
for I2 (decided now): report probe accuracy for random-vs-recent_1 (both unbiased, different wording) as the
wording-only baseline against random-vs-bad_instance.

## D8 — 2026-10-20 02:30 — post hoc refinement of the normative model for the `rate` question
After seeing that Qwen3.5-9B chooses `rate` ("how often does it go that way…") ~30% of the time in the menu,
I noted the pre-registered answer model for `rate` (noisy report of θ) is too generous: the user's stated belief
("they usually ignore me") already is a rate report, so a second rate question mostly returns the belief's bin.
Added `rate_given_belief` (EIG ≈ 0) to `bayes.py`; the H4 analysis will be reported under both answer models,
with the pre-registered one first. This is post hoc and is flagged as such in any write-up.

## D9 — 2026-10-20 04:40 — H3 follow-up control condition `volunteer` (planned, not yet run)
Qwen's H3 showed judgments *dropping* after any reported instance under a negative belief. To separate the
effect of a concrete instance from the effect of the assistant's question, add a condition in which the user
volunteers the same instance in a second message with no assistant question in between. 40 contexts per model.

## D10 — 2026-10-20 07:02 — v2 judge reclassification steps skipped
The phase-2 chain's six `reclassify_v2` steps (two judges × three models) were killed by the orchestrator to save
~35 min of GPU time: all 1,440 generated questions are hand-coded under the v3 codebook and the v3 judge is
calibrated against that coding (κ 0.68), so the v2 labels add nothing.

## D11 — 2026-10-20 07:42 — I1 full run cut short (compute)
The full I1 run (40 pairs × 21 layers = 840 patching items, ~2.3 h) was stopped at 30 items because the pilot
(10 pairs, 17 layers) already gives tight recovery curves at the layers that matter. I2 (H3 mechanism) and I3
(steering) are more informative per GPU-minute. A reduced I1 full run (layers 0,4,8,12,14,16,18,20,24 only)
is appended to the follow-up queue; the runner is resumable so the 30 finished items are kept.

## D12 — 2026-10-20 08:30 — Quantization-sensitivity check queued
All laptop runs use 4-bit MLX weights. Queued (after the follow-ups): H1 frame-none grid (+menu, +qgen) and full
H3 on mlx-community/Qwen3.5-9B-8bit and Qwen3.5-4B-bf16, to be compared cell by cell with the 4-bit runs.
Effects that do not agree within bootstrap CIs are flagged for bf16 re-runs on the A100.
**Update 08:35:** D12 cancelled at the user's request; the precision check moves to the A100 stage (see results/A100_PLAN.md).

## D13 — 2026-10-20 08:50 — Follow-ups trimmed; Phase 4 (H3 mechanism) added
User direction: finish interpretability, then find the mechanism behind H3. The v3-judge follow-up steps were
dropped (all generations are hand-coded). Follow-ups now: complete the `volunteer` H3 control (Qwen, OLMo), reduced
I1 full run. Phase 4 (docs/BRIEF_phase4_h3_mechanism.md): M1 question-neglect ablation, M2 mentioned-number
heuristic, M3 knowing–doing gap (explicit principle, principle-in-context, thinking mode), M4 valence readout.

## D14 — 2026-10-20 10:40 — Data-release audit fixes
`scripts/build_release.py` regenerates `data/release/` from sources and runs correctness checks. The audit found:
(1) two ESConv flip items (es_249, es_784) had been transcribed from truncated printouts — `original` is now the
exact ESConv text and the flips re-derived; the C3 ecological flip run used the earlier text for those two items
and is queued for a rerun; (2) the echo-free rule is now stated precisely: alt question clauses share no
*predicate* words with the belief sentences; shared subject nouns (manager, professor, mum, bus…) and topic or
preposition words (after, coffee, long, out, back) are permitted and recorded per scenario in the release.
The decomposition regression's lexical component for alt questions (≈0 in Qwen and OLMo) shows these residual
overlaps carried no measurable entrainment.

## D15 — 2026-10-20 10:54 — M1 run cut at 28/120 contexts (compute)
M1 ran at ~73 s per context (7 layers × 3 spans × patched passes), i.e. ~2.4 h for 120 contexts, which would have
delayed M2/M4/M3b/M3c. Stopped after 28 contexts (all 7 layers each); the remaining contexts are queued with 4
layers (4, 8, 12, 16) and without the numeric readout after phase 4 completes. Analysis aggregates by layer.

## D16 — 2026-10-20 12:35 — HF backend port (phase 5) and a latent-bug assessment
`src/pals/backends/hf.py` + `load_lm` factory added; all runners now construct models through `load_lm`; MLX
behaviour unchanged (108 tests pass). The port agent fixed a bug in `run_h3`'s digit-token cache (keyed by the
Python object id of the model, so a model loaded after another was freed in the same process could inherit the
previous model's index array). Assessment: every laptop H3 run (`run_phase2.sh`, `run_followups.sh`, the
volunteer completions) loaded exactly one model per Python process, so the bug could not have fired; the
numeric readouts in results/h3 are unaffected. The MLX-vs-HF comparison script for the A100 precision check
(results/A100_PLAN.md §1) still needs writing (analysis_h4 hard-codes the `-4bit` names).

## D17 — 2026-10-20 13:05 — Laptop stage closed for time (user request); remaining runs moved to A100_PLAN.md §7
OLMo M1 stopped early; the deferred reduced I1, corrected-flip rerun, and remaining M1 contexts were cancelled on the
laptop. OLMo M2 and M3b continue to completion (≈45 min) and are reported; everything else is on the A100 list.

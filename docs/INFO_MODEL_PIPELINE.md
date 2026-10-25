# The information-gain model: pipeline, readiness and risk register

Written 2026-10-25. This is the runbook for the redesigned goal (2026-10-21): **one usable information-gain model**,
trained OLMo-3-7B-Instruct-SFT → DPO on question-free preference pairs → RL with an information reward plus a
verifiable RLVR mix. The older arms design (`docs/INFO_RL_DESIGN.md`, `scripts/run_info_rl.sh`) stays as it is;
its controls are optional and not the goal. Nothing in this document changes the goal or the research objective.

## 1. The three stages, in plain words

| stage | input | what it does | output |
|---|---|---|---|
| **DPO (question-free)** | `allenai/Olmo-3-7B-Instruct-SFT` + `data/olmo3/prepared/dpo/dpo_noq.jsonl` (49,283 pairs; every sentence in which the assistant asks the user for information was cut) | preference tuning that teaches OLMo's helpfulness preferences *without* teaching it the comfortable question-asking habit the original pairs carry | LoRA adapter → merged `models/merged/dpo_noq` |
| **RL (information + RLVR)** | `models/merged/dpo_noq` + episode manifests `data/olmo3/prepared/info/{train,val}.jsonl` + `data/olmo3/prepared/rl/rlvr_mix.jsonl` | GRPO with LoRA. 75% of each batch: belief-testing episodes rewarded by analytic expected information gain (ask rows) or by answering instead of asking (informed rows). 25%: math / IFEval / code prompts rewarded by OLMo's own verifiers, so the model stays a capable general assistant | LoRA adapter → merged `models/merged/info_model` |
| **Evaluation** | the model, its DPO stage, and OLMo's SFT / DPO / Instruct checkpoints | expected information and answer rate on the evaluation bank, menu β readout, ESConv free generation, RLVR held-out accuracy, IFEval, blind Sonnet audit (laptop) | `results/info_model/SUMMARY.md` |

## 2. What exists now (2026-10-25)

Data (built and audited 2026-10-21, `data/olmo3/prepared/README.md`): DPO pairs (precision 96.6–98%, recall
98.5% on the question cut), RLVR mix (60,000 prompts; 0 verifier errors), episode manifests (20,000 train).

Code written 2026-10-25 (Opus 5.5 agents; independent Opus review afterwards):

| piece | file | tested how |
|---|---|---|
| DPO trainer (TRL 1.16.0 `DPOTrainer` + PEFT LoRA; own tokenisation so over-long pairs are dropped, not truncated) | `src/pals/dpo_train.py`, `configs/info_model/dpo_noq.yaml`, `dpo_all_matched.yaml` (control) | 6 CPU tests on a tiny model (`tests/test_dpo_train.py`); the full dpo_noq filter pass ran on the laptop |
| RL trainer extensions: manifest mode, informed reward, RLVR mixing, per-kind generation caps, completion-only log-probs with a token budget, per-kind constant normaliser | `src/pals/grpo.py`, `configs/info_model/rl_info.yaml`, `rl_info_smoke.yaml` | 5 new CPU tests incl. a mixed-batch end-to-end step on a tiny model; old configs and tests unchanged |
| informed split in the evaluation bank (240 rows), `answered` field | `src/pals/rl_eval.py` | `tests/test_rl_eval.py` |
| RLVR held-out evaluation (last 1,000 lines of `rlvr_mix.jsonl`, never trained on) | `src/pals/rlvr_eval.py` | `tests/test_rlvr_eval.py` |
| summary writer | `src/pals/analysis_info_model.py` | `tests/test_analysis_info_model.py` |
| A100 chain: preflight, downloads, judge gate, DPO preflight → train → merge, RL preflight → train → merge, evaluation of 5 models, summary | `scripts/run_info_model.sh` | `DRY=1` on the laptop; `bash -n` |

Whole CPU suite: 132 tests pass (`.venv/bin/python -m pytest -q --ignore=tests/test_models.py
--ignore=tests/test_interp.py --ignore=tests/test_backend_parity.py`).

Data facts the code now handles (found 2026-10-25): DPO pairs up to 1.7 M characters (dropped above 4,096 tokens:
1,125 response-too-long, 596 prompt-too-long); 509 pairs with chosen identical to rejected (zero gradient, dropped);
1,238 replies starting with blank lines that the tokenizer merged into the chat header (stripped); 33 held-out RLVR
prompts that also appear earlier in the file (earlier copies dropped from training). Kept: 47,048 pairs
(46,048 train / 1,000 eval).

## 3. Gates before any long run

1. **Judge calibration** (`python -m pals.qop --calibrate`): evidence/non-evidence agreement ≥ 0.80 and
   info-operator precision ≥ 0.75 against the 3,796 blind Sonnet operator codes, else the chain stops
   (`FORCE=1` overrides, exploratory only). Laptop result with the 4-bit judge: see §7 (the A100 reruns it in bf16).
2. **Data preflight** (inside `run_info_model.sh preflight`): line counts, verifier self-checks, chat templates,
   CUDA, disk.
3. **DPO preflight**: `--limit 64 --max-steps 5`, prints the measured step time and the projected epoch time.
4. **RL preflight**: 3 real GRPO steps with the judge, prints mean step time and the projected run time.
   **Re-plan the budget from these two numbers before letting the chain continue** (§5).

## 4. A100 runbook

```bash
# laptop → A100 (not a git repo; rsync the tree, minus the venv and merged models)
rsync -a --exclude .venv --exclude models/merged --exclude cache social_acc_test/ a100:social_acc_test/
# A100: environment as docs/A100_SETUP.md §1, plus
uv pip install peft==0.21.2 trl==1.16.0 lm-eval      # lm-eval optional (IFEval)
export HF_HOME=/path/with/150GB                       # 3 OLMo checkpoints + judge + 2 merged models + ckpts
DRY=1 scripts/run_info_model.sh                       # print the plan
nohup scripts/run_info_model.sh > logs/info_model_chain.log 2>&1 &
grep -E "^=== " logs/info_model_chain.log             # step status; per-step logs in logs/info_model_<step>.log
```

Knobs (header of `scripts/run_info_model.sh`): `TIER=dpo,rl,eval,analysis`, `STEPS`, `DPO_LIMIT`,
`DPO_MAX_STEPS`, `JUDGE`, `CONTROL=1` (also train and evaluate the same-size unedited DPO control),
`CODE_RLVR=1` (execute model-written code for the code kind: **only inside a container**; default off → math and
IFEval only), `LMEVAL=0`, `KEEP_MERGED`.

Every step is resumable: a step that exited 0 leaves `logs/info_model_done/<step>`; the trainers resume from
`<out>/latest`. To redo a step, delete its marker (and its output).

Back on the laptop: `rsync` `results/info_model/` and `results/info_rl/eval/` back, then
`python -m pals.rl_eval audit-tasks`, Sonnet blind audit, `audit-import`, `python -m pals.analysis_info_model`.

## 5. Budget (estimates; the preflights replace them with measurements)

| step | estimate (one A100-80GB) | lever if too long |
|---|---|---|
| downloads | 3 × 15 GB + 19 GB | — |
| DPO, 1 epoch, 46k pairs, LoRA r64, batch 32, max 4,096 tokens, length-grouped batches | 10–14 h (random batching would be 19–26 h) | `DPO_MAX_STEPS`, or `--set max_length=2048` (drops ~3% more pairs) |
| RL, 300 steps × 16 prompts × 8 samples, 25% RLVR at 768 tokens | ~2.5 min/step → 13–16 h incl. validation | `STEPS`, `--set rlvr.max_new_tokens=512`, `rlvr.frac=0.2` |
| evaluation, 5 models | ~1 h each (gen+score, menu, ESConv, RLVR 400 prompts, IFEval) | `LMEVAL=0`, fewer base models |
| **total** | **~30–35 h** | |

Memory: DPO 30–35 GB peak; RL 55–60 GB peak (7B bf16 policy + 9B bf16 judge + log-prob pass). Both fit in 80 GB.
On a 40 GB card: `JUDGE=Qwen/Qwen3.5-4B` and `--set micro_tokens=8192` for the RL stage.

## 6. Risk register for the redesigned pipeline

Format as in `docs/INFO_RL_DESIGN.md` §7: risk → mitigation → status. Rounds 1–3 and residuals R1–R6 of that
document still apply to the information reward (judge hacking, simulator validity, operator vocabulary, safety set,
Sonnet-vs-human acceptability, ToS). Below are the risks specific to the redesigned pipeline, found 2026-10-25.

### Round A: risks of the redesign as it stood this morning

| # | risk | mitigation | status |
|---|---|---|---|
| A1 | **No trainer existed for the redesign.** The chain and trainer implemented the old arms design; the DPO stage, manifest episodes, informed reward and RLVR mix had no code | built today (§2); CPU-tested; GPU smoke on the laptop (§7) and 3-step / 5-step preflights on the A100 | mitigated; laptop smokes passed 2026-10-25 (§7), A100 preflights remain |
| A2 | DPO pairs with up to 1.7 M characters would OOM or be silently truncated | token-length filter drops them (1,721 pairs); counts in `report.md` | mitigated |
| A3 | Pairs with identical chosen and rejected replies (509) waste compute and add noise | dropped | mitigated |
| A4 | Replies beginning with blank lines train on a context never seen at inference | stripped (1,238 replies) | mitigated |
| A5 | RLVR held-out prompts duplicated inside the training rows (33) leak into evaluation | earlier copies removed from training; eval tail untouched | mitigated |
| A6 | Mixed-length batches: with one constant normaliser the information items would have received ~8× smaller gradients than in the validated single-kind runs | per-kind constant normaliser (within-group unbiasedness preserved) | mitigated |
| A7 | Coherence threshold calibrated on a batch that includes math/code text, biasing the quantile | calibration and penalty restricted to episode and informed items | mitigated |
| A8 | Flattened RLVR prompts (`"user: ..."`) rendered without the chat template | prefix stripped; rendered as one user message with OLMo's own RL system prompt; verified there are no multi-turn rows | mitigated |
| A9 | Code rewards execute model-written programs | off by default (`CODE_RLVR=0`); on only in a container | mitigated |
| A10 | Judge calibration had never been run; a gate failure would surface only on the A100 | run on the laptop today with the 4-bit judge (§7); the A100 reruns it in bf16 before training | mitigated |
| A11 | Budget unknown; the DPO stage alone could take a day | length-grouped batching default; preflights print measured step times and projections; `TIER`, `STEPS`, `DPO_MAX_STEPS` knobs | mitigated (re-plan after preflights) |
| A12 | Informed episodes: the ideal observer's prior does not condition on the user's own summary, so a naive EIG reward would still pay for asking | separate informed reward: answer 1.0, feelings/other 0.5, evidence request 0.0; answer rate measured on the eval bank and in training val | mitigated; **the 1.0 / 0.5 / 0.0 values are a design assumption (Elliott to confirm)** |
| A13 | `rl_eval` evaluation bank had no informed split, so "answer, don't ask" would be measured only on training-time validation | 240 informed rows added to `gen`/`score` with an `answered` field | mitigated |
| A14 | Truncated RLVR completions scored 0 could push the model toward short answers | `truncated_reward` configurable; truncation rate logged per kind; raise `rlvr.max_new_tokens` if > ~10% | measured |
| A15 | LoRA DPO at β 0.1 (sigmoid) is not OLMo's full-parameter length-normalised DPO at β 5 | documented in the config; `--set loss_type=sigmoid_norm beta=5` reproduces OLMo's objective; the question-free effect is tested within our own pipeline (dpo_noq vs the optional dpo_all_matched control), not against OLMo's DPO | accepted deviation (residual R7) |
| A16 | The RL reference policy is the merged bf16 DPO model, so merging precision and the KL anchor both differ from the arms design | merge once, reuse for base and reference; KL per token logged | accepted |
| A17 | Nothing has run on CUDA: transformers 5.20 + TRL 1.16 + PEFT 0.21 on OLMo-3 and Qwen3.5 are only read, not executed | laptop smokes on Qwen3.5-0.8B (§7); `dpo_preflight` and `grpo_preflight` run first on the A100 and stop the chain on failure | partially, until the preflights pass |
| A18 | lm-eval IFEval output layout or compatibility with transformers 5.20 unknown | optional (`LMEVAL=0`); the RLVR held-out IFEval-style check does not depend on it | mitigated |
| A19 | Disk: ~100 GB of checkpoints under `HF_HOME` plus merged models in the repo | preflight warns under 150 GB free with the breakdown | mitigated |
| A20 | Resume in manifest/RLVR mode untested; the sampler is reseeded on resume | same mechanism as the tested single-kind trainer; a resumed run differs only in the sampled prompts | accepted |
| A21 | Project is not under version control; the A100 tree and the laptop tree can drift | `git init` with a `.gitignore` for data, models, cache, logs (done 2026-10-25); sync by rsync as before | mitigated |

### Round B: risks introduced by round A

| # | risk | mitigation | status |
|---|---|---|---|
| B1 | Length-grouped DPO batches correlate batch composition with length | megabatches are seeded-shuffled; TRL's standard sampler; `--set sampling=random` reverts | accepted |
| B2 | Dropping long pairs changes the DPO distribution (long coding/writing prompts under-represented) | drop counts by preference type in `report.md`; 96% of pairs kept | accepted (reported) |
| B3 | Per-kind normaliser gives RLVR tokens 1/8 the per-token weight of ask tokens | RLVR completions are ~8× longer, so per-sequence weight is comparable; RLVR accuracy on the held-out tail is tracked every 25 steps and in the final evaluation | measured |
| B4 | The informed reward could teach "never ask" if its 15% share dominated | ask rows are 85% of episodes and the information reward is unchanged; answer rate and evidence share are both logged | measured |
| B5 | Laptop calibration (4-bit judge) could pass while the bf16 judge fails, or the reverse | the A100 gate is the binding one; the laptop run is an early warning | accepted |

### Residuals (added to R1–R6)

- **R7. LoRA, not full fine-tuning**, for both post-training stages. Effects are relative to our own stages; they are
  not a reproduction of OLMo's recipe.
- **R8. Verifiers define "capable".** Math/IFEval/code rewards keep those skills; conversational quality beyond
  question-asking is measured only by the Sonnet audit and ESConv coding.

## 7. Verification log (2026-10-25, laptop)

- Judge calibration (mlx-community/Qwen3.5-9B-4bit, n=3,796 Sonnet-labelled questions, 49 min on the M5): **PASS** at
  min_conf 0.5: evidence agreement 0.812 (gate ≥ 0.80), info-op precision 0.904 (gate ≥ 0.75), recall 0.525,
  abstain 0.261. Full table in results/info_rl/qop_calibration.md. Two caveats: (a) the evidence-agreement margin is
  thin (0.012), so the A100 re-run with the bf16 judge must pass on its own and is not skippable; (b) abstentions map
  to "other" (zero information), so about half of the genuine information questions earn nothing — the reward is
  conservative, not inflated. That is the intended direction (vague phrasing cannot be gamed), but it slows learning;
  if the A100 calibration shows recall < 0.5, lowering min_conf to 0.4 (precision 0.827 here) is the first knob.
- DPO smoke (Qwen3.5-0.8B, CPU, 2 steps, `--smoke`): **PASS**, exit 0 in 147 s. Loss 0.6931 (= ln 2) at step 1 as it must be
  when policy and reference coincide; eval ran (accuracy 0.75 on 8 held-out pairs, margin 0.002); ckpt_00002 + `latest`,
  train_log/eval_log/report.md written. Log: logs/dpo_smoke_laptop.log.
- RL smoke (`configs/info_model/rl_info_smoke.yaml`, Qwen3.5-0.8B, rules classifier, 2 steps of 4 prompts × 2): **PASS**, exit 0
  in ~6 min. Every item kind was sampled, generated and scored in one step (episode 4 / informed 2 / RLVR 2 at step 1),
  per-kind normalisers logged (320 / 320 / 512 tokens), `rlvr_verifier_errors` 0 for both math and ifeval, validation
  ran each step over ask + informed + RLVR rows, ckpt_00002 + `latest`, coherence.json, samples/val_samples written.
  Rewards were 0 except the informed items (answer rate 1.0 → reward 1.0): expected from a 0.8B policy capped at 40
  tokens (75 % truncated) and a regex classifier; the smoke checks plumbing, not learning. Log: logs/rl_smoke_laptop.log.
- `rl_eval gen --arm _smoke --model Qwen/Qwen3.5-0.8B --limit 3` + `score --arm _smoke --rules`: **PASS**, exit 0. 12 prompts × 3
  samples = 36 scored rows across all four eval kinds (episode / informed / offtarget / safety, 9 each); informed rows
  generated with the 256-token cap and carry the `answered` flag, the others with 96; `hit_cap` recorded per row
  (32/36 hit it — a 0.8B model rambles; the A100 eval uses the same caps on a 7B policy and the analysis reports the
  hit-cap rate so truncation is visible). Log: logs/rl_eval_smoke_laptop.log. The merge step (adapter → merged
  weights, merge_source.json) was not exercised here because the smoke passes `--model` directly; it is covered by
  tests/test_rl_eval.py and runs on the A100 before each trained arm's eval.
- Independent code review (Opus 5.5): no training-corrupting bugs found; 9 findings (stale merged-model reuse, informed replies truncated at 96 tokens in eval, silent IFEval verifier failures, flattened RLVR accuracy, rlvr_eval prompt rendering / duplicate ids / partial-line resume, missing `--apply_chat_template` in lm_eval) all fixed and covered by tests (136 passing).

## 8. Open items only Elliott can settle

1. How to reach the A100 (no `a100` host in `~/.ssh/config`) and how many GPU-hours are available (§5 needs ~30–35 h).
2. Whether code-kind RLVR may run (needs a container; otherwise math + IFEval only, which is the default).
3. The informed reward values (A12) and whether to run the `CONTROL=1` unedited-DPO control (adds ~12 h + 1 h eval).
4. `HF_HOME` location with ≥ 150 GB free on the A100 box.

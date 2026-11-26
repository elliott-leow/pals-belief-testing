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

1. **Judge calibration** (`python -m pals.qop --calibrate`; since 2026-10-25 night the reward judge is Claude Sonnet
   5.5, `--judge claude`, §9.6. Its reference labels were themselves Sonnet-coded, so with this judge the gate
   measures test-retest agreement (expected ~0.9); the reliability re-rating and any Opus-coded file under
   `results/info_rl/rm/` are reported as further lines): evidence/non-evidence agreement ≥ 0.80 and
   info-operator precision ≥ 0.75 against the 3,796 blind Sonnet operator codes. The gate tries `min_conf` 0.5
   first, then 0.4 (the documented fallback when the judge abstains too often), then 0.6, and uses the first that
   passes for both the RL reward and the evaluation scorer (`results/info_model/qop_min_conf`; `MIN_CONF=` overrides).
   If none passes the chain stops (`FORCE=1` overrides, exploratory only). Laptop result with the 4-bit judge: §7.
2. **Data preflight** (inside `run_info_model.sh preflight`): CUDA, disk, chat templates, line counts, verifier
   self-checks incl. every IFEval instruction id, sha256 of every untracked file the chain needs
   (`data/olmo3/prepared/MANIFEST.sha256`: a clone without the rsync, or a partial rsync, stops here), nltk
   `punkt_tab`, sympy's LaTeX parser.
3. **DPO preflight**: the full data (the tokenise + filter pass is cached once and reused by the real run) for 5
   optimizer steps. Those are the longest batches of the first length-grouped megabatch, so they are the memory
   worst case; the projection uses their token throughput (`projection.json`). **The chain stops by itself if the
   projected epoch exceeds `DPO_BUDGET_H` (default 20 h)** and prints the `DPO_MAX_STEPS` that would fit.
4. **RL preflight**: 3 real GRPO steps with the judge; logs mean step time, RLVR truncation and peak GPU memory
   per step. **Stops if the projection exceeds `RL_BUDGET_H` (20 h) or a step peaked above `MAX_MEM_GB` (72 GB)**,
   with the knobs to use. Set a guard to 0 to disable it.

## 4. A100 runbook

```bash
# laptop → A100. git holds the code; the data, the Sonnet ratings and the scenario banks are NOT in git, so rsync
# the tree (minus venv, merged models, caches, logs). The preflight checks every needed untracked file against
# data/olmo3/prepared/MANIFEST.sha256 (regenerate it after rebuilding any data file: see the preflight code).
rsync -a --exclude .venv --exclude models/ --exclude cache --exclude logs --exclude __pycache__ \
      social_acc_test/ a100:social_acc_test/
# A100 environment: torch with the CUDA index first (docs/A100_SETUP.md §1), then the pinned set that passed the
# laptop gates, then the project. Do not install mlx there.
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements-a100.txt && uv pip install -e . --no-deps
uv pip install lm-eval                                # optional (IFEval); LMEVAL=0 skips it
python -c "import nltk; nltk.download('punkt_tab')"   # IFEval sentence counting (preflight checks it)
export HF_HOME=/path/with/150GB                       # 3 OLMo checkpoints + judge + 2 merged models + ckpts
mkdir -p logs && DRY=1 scripts/run_info_model.sh      # print the plan
nohup scripts/run_info_model.sh > logs/info_model_chain.log 2>&1 &
grep -E "^=== |\[gate\]|_preflight\]" logs/info_model_chain.log   # step status, gate verdicts, projections
```

Knobs (header of `scripts/run_info_model.sh`): `TIER=dpo,rl,eval,analysis`, `STEPS`, `DPO_LIMIT`,
`DPO_MAX_STEPS` (these three are SMOKE knobs: they rename every arm `*_smoke`), `DPO_STEPS` / `RL_STEPS` (the
real-run step levers the budget guards name), `DPO_SET` / `RL_SET` (memory and checkpoint `--set` overrides),
`RLVR_BATCH`, `EVAL_ARMS`, `DOWNLOAD_REPOS`, `STEP_HOOK` (Colab, §9), `JUDGE`, `MIN_CONF`, `DPO_BUDGET_H` /
`RL_BUDGET_H` / `MAX_MEM_GB` (guards, §3; since 2026-10-25 evening they run only before their stage has started,
and the DPO preflight also logs and guards peak memory), `CONTROL=1`
(also train and evaluate the same-size unedited DPO control), `CODE_RLVR=1` (execute model-written code for the
code kind: **only inside a container**; default off → math and IFEval only), `LMEVAL=0`, `KEEP_MERGED`.
The chain sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (allocator fragmentation over 300 RL steps).

**If the chain stops at a guard** it has used only minutes of GPU time: read the `[dpo_preflight]` /
`[grpo_preflight]` line, pick the knob it names, delete nothing (the preflight markers stay valid), and start it
again with the knob set. Checkpoints: DPO every 200 steps (~1.5 h), RL every 25 steps (~1 h); a crash loses at most
that much and a restart resumes.

What to watch in the first hours (nothing watches these for you): DPO `eval_log.jsonl` reward accuracy should rise
above 0.6 by step 400–600 (0.5 = the adapter has not moved: raise `lr` from 1e-5 to 2e-5 for a rerun); RL
`train_log.jsonl` `kl_per_tok` should stay below ~0.05 and `trunc_by_kind.rlvr` below ~0.3, `informed_answer_rate`
and `info_ask` should rise, `mem_gb` should stay flat.

Every step is resumable: a step that exited 0 leaves `logs/info_model_done/<step>`; the trainers resume from
`<out>/latest`. To redo a step, delete its marker (and its output).

Back on the laptop: `rsync` `results/info_model/` and `results/info_rl/eval/` back, then
`python -m pals.rl_eval audit-tasks`, Sonnet blind audit, `audit-import`, `python -m pals.analysis_info_model`.

## 5. Budget (estimates; the preflights replace them with measurements)

| step | estimate (one A100-80GB) | lever if too long |
|---|---|---|
| downloads | 3 × 15 GB + 19 GB | — |
| DPO, 1 epoch, 46k pairs, LoRA r64, batch 32, max 4,096 tokens, length-grouped batches | 10–14 h (random batching would be 19–26 h) | `DPO_MAX_STEPS`, or `--set max_length=2048` (drops ~3% more pairs) |
| RL, 300 steps × 16 prompts × 8 samples, 25% RLVR at 1024 tokens | ~2.5–3 min/step → 13–18 h incl. validation (the guard stops above `RL_BUDGET_H`) | `STEPS`, `--set rlvr.max_new_tokens=768`, `rlvr.frac=0.2` |
| evaluation, 5 models | ~1 h each (gen+score, menu, ESConv, RLVR 400 prompts, IFEval) | `LMEVAL=0`, fewer base models |
| H3 battery, 5 models (`run_h3 --full`, 240 contexts, + `analysis_h3`) | ~0.25 h each (laptop OLMo-7B 4-bit: 27 min; A100 bf16 1.5–3× faster + load) | skipped with its arm's priority |
| base_rl_clinician (Instruct + counsellor prompt, gen + score only) | ~0.5 h | `SKIP_ARMS=base_rl_clinician` |
| **total** | **~30–35 h** | |

Memory: DPO 30–35 GB peak; RL 55–60 GB peak (7B bf16 policy + 9B bf16 judge + log-prob pass). Both fit in 80 GB.
On a 40 GB card (Colab): the numbers and the settings the driver picks automatically are in §9.2.
Evaluation order (changed 2026-10-25 evening, no effect on what is measured): the deliverable first, then dpo_noq,
base_sft, base_rl_clinician (OLMo-3-7B-Instruct with the counsellor system prompt `rl_eval` SYSTEMS["clinician"]; gen +
score only: knowledge gap or learned preference?), base_dpo, base_rl, the control; every default-prompt arm also runs
the H3 battery (`h3_<arm>`: `run_h3 --full` into `eval/<arm>/h3`, `h3a_<arm>`: `analysis_h3`; does training the
question policy also change selection-blind updating?); lm_eval IFEval runs as a final pass over the same arms, so a budget cut
drops it first.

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
| A14 | Truncated RLVR completions scored 0 could push the model toward short answers | `truncated_reward` configurable; truncation rate logged per kind. Measured 2026-10-25 on the 4-bit SFT model at T=1 (24 math + 12 ifeval prompts): the 768 cap truncates 29% of math and 25% of ifeval replies, 1024 truncates 21% / 8%, and 17% of math replies ramble past 1536. Cap raised to 1024 (C12) | measured; residual ~20% on math |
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

### Round C: first-try risks found in the 2026-10-25 pre-launch audit (unattended A100 run)

| # | risk | mitigation | status |
|---|---|---|---|
| C1 | **The chain never pauses.** "Re-plan the budget from the preflights" assumed someone reads the projection; unattended, a 30 h DPO epoch or an OOM at step 150 would simply happen | budget guards `DPO_BUDGET_H` / `RL_BUDGET_H` (20 h) and `MAX_MEM_GB` (72 GB) stop the chain after the preflight with the knob to use; `mem_gb` logged every RL step | mitigated |
| C2 | The DPO projection (`--limit 64`, median step time) measured 64 short pairs in file order, not the real length mix, and the first length-grouped batches are the longest ones, so a step-time projection is 2–3× too high | preflight on the full data (cache reused by the real run; worst-case memory batches); projection from token throughput × the epoch's measured token count, step-time projection printed as the upper bound | mitigated |
| C3 | A judge that passes the gate on the laptop (evidence 0.812, margin 0.012) could fail in bf16 and stop the chain while nobody is watching | the gate tries min_conf 0.5 → 0.4 → 0.6 and uses the first that passes for the reward **and** the scorer (`qop_min_conf`); only if all three fail does it stop | mitigated (the documented fallback, automated) |
| C4 | Files the chain needs are not in git (prepared data, `results/info_rl/rm/ratings.jsonl`, `data/rl_bank/offtarget.yaml`); a clone or a partial rsync fails at the calibration step or, worse, trains on a truncated jsonl that still has the expected line count | `data/olmo3/prepared/MANIFEST.sha256` (9 files) verified byte-for-byte in the preflight; the three auxiliary files checked for existence | mitigated |
| C5 | A100 environment drift: `datasets`, `nltk` + `punkt_tab`, `langdetect`, `immutabledict`, `antlr4` (sympy LaTeX) were implied, not pinned; a missing one zeroes a reward class silently or crashes an hour in | `requirements-a100.txt` pinned to the laptop venv that passed the gates; preflight checks `punkt_tab` and `parse_latex` explicitly, in addition to the per-instruction IFEval check | mitigated |
| C6 | 632 IFEval training rows (3%) demand outputs that cannot fit under `rlvr.max_new_tokens` (≥ 400 words, ≥ 40 sentences, ≥ 10 paragraphs); they are truncated whatever the model writes, score 0, and push toward brevity | `load_rlvr` drops ifeval training rows whose estimated minimum length exceeds 0.85 × the cap (validation tail untouched, so it stays comparable with `rlvr_eval`); unit-tested | mitigated |
| C7 | Allocator fragmentation: 300 steps alternating generation (KV caches up to ~23 GB for 16 × 2.8k tokens) with log-prob passes of other shapes, 60 GB resident | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set by the chain; peak allocated + reserved logged per step | mitigated |
| C8 | Checkpoint intervals (DPO 500 steps ≈ 4 h, RL 50 steps ≈ 2 h) made a crash expensive | DPO 200, RL 25 (checkpoints are seconds; `keep_optimizer: latest` bounds disk) | mitigated |
| C9 | Gradient checkpointing + PEFT through TRL had only been exercised with checkpointing off (the laptop smoke turned it off), and the end-of-run manual save path (`trainer._save_checkpoint`) only when the last step is not a save step | laptop smoke with `grad_checkpointing=true save_every=100` passed (§7): 3 steps, ckpt_00003 + `latest` written by the manual path | mitigated |
| C13 | Laptop RL smoke OOMs on Metal once a longer RLVR prompt is sampled (smoke-only: Qwen3.5-0.8B reference kernels, fp32, no checkpointing) | `rl_info_smoke.yaml` `micro_tokens: 1024`; the A100 config is unchanged and its preflight logs peak memory | mitigated (laptop only) |
| C12 | RLVR cap 768 truncated a quarter of the SFT model's math and ifeval replies (A14): a third of the RLVR gradient would have been "stop earlier" instead of "be right" | `rlvr.max_new_tokens: 1024` (+~1 GB KV cache, +~20 s/step); C6 removes the ifeval rows that cannot fit even then; truncation is in `trunc_by_kind` every step and in the preflight line | mitigated; the ~20% of math rambles that never end are a property of the SFT policy at T=1 and are what the truncation penalty should fix |
| C10 | `warmup_steps=0.03` looked like a bug (0 warmup steps) | checked: transformers 5.20 treats a float < 1 as a ratio (`get_warmup_steps`) | not a risk |
| C11 | Hub repo names or gating could fail at the download step | the four repos resolve ungated (safetensors 14.6 / 14.6 / 14.6 / 19.3 GB) | not a risk |

### Round D: Google Colab (40 GB A100, 50 GPU-hours, ephemeral disk, sessions that die), 2026-10-25 evening

Built for this round: `scripts/colab/` (§9), the chain changes listed in §9.1, `gen_tokens` batching in `grpo.generate`,
atomic writes in `rl_eval gen/score`, DPO peak-memory logging and guard, an optional quantised judge
(`PALS_JUDGE_QUANT`). Tests: `tests/test_colab.py` (19), two new tests in `tests/test_grpo.py`.

| # | risk | mitigation | status |
|---|---|---|---|
| D1 | **Session dies mid-step** (disconnect, 24 h limit, runtime recycled, VM OOM) | checkpoints every 100 DPO steps (~1 h) and 10 RL steps (~0.5 h) on Colab; Drive sync after every step and every 10 min; the next session restores and the trainers resume from `latest`; a killed eval step re-runs (≤ 0.3 h) | mitigated. Driver path tested end to end (`tests/test_colab_e2e.py`: `session.py run` against `tests/fixtures/fake_chain.sh`, temp Drive root: hook, ledger, sync of markers and checkpoints, guard auto-fix, interrupt, restore + resume on a fresh checkout); trainer resume after a restore is untested on GPU (A20) |
| D2 | **Drive copy of a checkpoint being written** (a `latest` pointing at a half-copied adapter → resume crashes or loads garbage) | only checkpoints not newer than the local `latest` and holding adapter + resume state are copied; HF's in-progress `checkpoint-*` and preflight dirs never; each copy goes to a hidden partial dir, is renamed, then gets `_COMPLETE.json` (names + sizes) written last; the Drive `latest` is rewritten only to the newest Drive checkpoint whose manifest matches | **retired 2026-10-25 night**: the store is a Hugging Face repo; a commit is atomic, so a checkpoint lands whole or not at all (`_COMPLETE.json` kept as belt and braces, still checked at restore) |
| D3 | Drive's client uploads asynchronously and in any order; a VM that dies loses what was not uploaded yet, possibly the adapter but not its manifest | restore validates every checkpoint against its manifest and sets the local `latest` to the newest valid one, whatever the Drive `latest` says; the newest two checkpoints are kept on Drive, each resumable (DPO `keep_optimizer=all`: the Trainer restores optimizer AND LR schedule only when optimizer.pt is present) | **retired 2026-10-25 night**: no asynchronous desktop client: `create_commit` returns after the commit exists on the Hub; a failed commit leaves the data staged and is retried (D73) |
| D4 | Text files copied mid-write (a half jsonl line breaks the projections and the summary); `rl_eval gen` writing generations.jsonl when killed left a truncated file that the next run accepted as complete | append-only files are copied up to their last newline; `rl_eval gen/score` write `*.partial` then rename; `rlvr_eval` already resumes line by line | mitigated, unit-tested |
| D5 | HF downloads repeated every session (~55 GB, ephemeral `HF_HOME=/content/hf`), Hub rate limits | `DOWNLOAD_REPOS` = only the repos the remaining steps need (`needed_repos`, tested); `HF_TOKEN` from Colab secrets; network failures retried twice with backoff by the driver | mitigated; ~0.1–0.15 h per session is budgeted as overhead |
| D6 | Disk (~200 GB) filling: 3 OLMo checkpoints 44 GB + judge 9 GB + venv ~8 GB + 2 merged models 29 GB + DPO checkpoints with optimizer ~27 GB + RL ~3 GB + caches | ~120 GB worst case for the plan; downloads limited to what is needed; merged models re-made only when a pending step needs them; the preflight still warns below 150 GB free | mitigated; `CONTROL=1` adds 15 GB merged + 27 GB checkpoints (still < 200) |
| D7 | Merged models (15 GB each) do not survive a session and are not on the store | adapters are the saved result; `merge_<arm>` markers are dropped at restore only when the merged dir is missing **and** a step that needs it is pending (`invalidate_markers`, tested); the deliverable goes optionally to a separate private HF repo (`HF_REPO`) once per adapter identity | mitigated |
| D8 | Environment rebuilt every session (~10 min); `lm-eval` / `anthropic` / `bitsandbytes` / `flash-linear-attention` could silently upgrade the pinned stack | `setup.sh`: torch 2.14.1 cu128, `requirements-a100.txt`, every optional package installed with the pins as constraints; versions printed; data re-verified against MANIFEST.sha256 every session | mitigated; **the cu128 wheel on Colab's driver is unverified (first-30-minutes check)** |
| D9 | Tokenizer parallelism / fork deadlocks in notebooks | nothing heavy runs in the notebook kernel: the driver and every step are subprocesses; `TOKENIZERS_PARALLELISM=false` set by the chain and the driver; `datasets.map(num_proc=8)` forks inside `dpo_train` exactly as on a dedicated box | mitigated |
| D10 | Ledger time zone / clock: Colab VMs run in UTC but a laptop or a notebook `datetime.now()` does not; a session that dies leaves no stop time | epoch seconds everywhere, ISO strings in UTC (`...Z`); a heartbeat every 60 s; a session without a stop record is closed at its last heartbeat + 60 s when the next one starts; +0.05 h per session for the minutes before the driver starts | mitigated, unit-tested; residual: the ledger is a lower bound by minutes per session (check Colab's own usage page once per session) |
| D11 | **Supervisor acts on a transient error** (a warning line, one slow step, a network blip) | it decides only on a definitive chain exit; network errors are retried deterministically first; periodic polls are read-only (notes); every action is validated against the whitelist twice (supervisor and driver); ≤ 4 tool calls per event, ≤ 6 actions per hour, the same failure more than 3 times stops the session; `stop_session` overrides `restart_chain` | mitigated, tested with a fake SDK client and offline against the real SDK (local fake endpoint) |
| D12 | The optional API supervisor unavailable (no key, API error, refusal) | it is off by default (`SUPERVISE=1` only; not part of the launch steps): the laptop Claude Code session supervises through Drive files; if enabled and failing, the driver writes a precise STATUS.md and waits for the file protocol | mitigated |
| D13 | Two sessions writing the same Drive state (second tab, re-running the cell while the first runs) | `LOCK.json` with a heartbeat; a second driver refuses while the lock is younger than 15 min (`FORCE_LOCK=1` for a dead holder) | mitigated |
| D14 | Judge inconsistency: the reward judge and the scorer must be the same model, and a later session may get another card | the judge is pinned in `state.json` at the first session (default Qwen3.5-4B bf16, fits both cards); changing it is refused once RL or any scoring started, and any change re-runs the calibration gate | mitigated |
| D15 | **The 4B judge has never been calibrated** (the laptop gate ran the 9B 4-bit judge, margin 0.012) | the gate runs first on Colab (~0.4 h); if 0.5 / 0.4 / 0.6 all fail, the driver pins Qwen3.5-9B in NF4 (bitsandbytes, ~6.5 GiB) and recalibrates; if that fails too the chain stops (FORCE is not available to the supervisor) | **open until the first session**; note that every arm is scored by the same pinned judge, so numbers are comparable within this run but not with the laptop's 9B-labelled results |
| D16 | Qwen3.5 judge without fast Gated-DeltaNet kernels is 3–10× slower (calibration and ~100 judge calls per RL step) | `flash-linear-attention` installed (constrained); its import is printed by setup | **unverified on Colab (first-30-minutes check)**; worst case adds ~1–3 h to RL |
| D17 | Budget guards on resume re-projected a whole stage against the shrunken remaining budget; their levers (`DPO_MAX_STEPS`, `STEPS`) renamed every arm `*_smoke` | guards run only before their stage starts; real-run levers `DPO_STEPS` (before DPO starts only) / `RL_STEPS`; the DPO projection honours `DPO_STEPS`; the driver applies the printed fit automatically (RL rounded down to a multiple of 10), taking the number from the `OVER BUDGET` line (review bug 6: it took the chain-start banner's value) | fixed, unit-tested |
| D18 | A stage runs slower than projected and eats the evaluation budget | before every chain launch `replan` reserves the mandatory evaluation + per-session overhead and squeezes: a started DPO run gets `DPO_STOP` (ends early on its ORIGINAL cosine schedule: the LR at the stop has not decayed to 0, accepted), RL gets `RL_STEPS` (constant LR, multiples of 10); the step hook refuses any step whose next save point does not fit; the watchdog SIGTERMs the chain at 0.3 h left. **Review bug 2 (fixed):** the first version squeezed DPO by lowering `max_steps` on resume, which rebuilds the cosine schedule (the restored LambdaLR keeps only last_epoch) and collapses the LR (reviewer: 2.73e-6 → 1.98e-7 at step 701); `DPO_STEPS` is now refused once DPO has a checkpoint (validator and chain, exit 17) | fixed; `tests/test_dpo_train.py::test_stop_cap_keeps_the_lr_schedule_on_resume` checks LR equality with the uninterrupted schedule at every step and reproduces the collapse |
| D19 | 24 h limit kills a step; Colab's limit runs from VM assignment, not from the driver's start | session age = max(driver time, `/proc/uptime`); the hook does not start a step whose next save point falls after 23.4 h; the watchdog stops the chain at 23.7 h | mitigated (`/proc/uptime` = VM assignment is an assumption about Colab) |
| D20 | A DPO run resumed on a different card changes `per_device_batch` (2 × 16 vs 4 × 8) | effective batch 32 and the seeded length sampler (batch 32) are unchanged, so the pair order and the skip on resume are identical; the Trainer only warns | accepted |
| D21 | 40 GB memory: 9B bf16 judge + policy + KV cache cannot fit; the old `micro_batch 16` generation (2 RLVR prompts × 8 samples) reaches ~24 GiB of KV cache | 4B judge, `gen_tokens=20480` (KV ≤ 10 GiB, worst single prompt 11.9 GiB), `micro_tokens=8192`, `MAX_MEM_GB=35`; DPO 2 × 16; rlvr_eval batch 16; automatic memory ladders on OOM (RL: micro_tokens 6144 → 4096 with gen_tokens 16384 → 12288; DPO: 1 × 32) with the preflight re-run | mitigated by arithmetic (§9.2); **the preflights on Colab are the measurement** |
| D22 | Drive space: free accounts have 15 GB; **deletions through the Drive mount probably go to Drive's Trash, which counts against the quota** (unverified): pruning one DPO checkpoint with optimizer frees nothing until Trash is emptied (~1.9 GB × ~15 prunes per epoch) | ~6 GB live on Drive; STATUS shows Drive free space (`shutil.disk_usage` on the mount) and every sync error in the headline; < 5 GB free is flagged; the watchdog stops the chain when a trainer's checkpoints have not reached Drive for > 2 intervals; §9.4: empty Drive's Trash between sessions / check the quota; the merged deliverable goes to HF by default | **retired 2026-10-25 night**: no Drive Trash; Hub storage: 100 GB private free / 1 TB PRO, deletions free space only after `super_squash_history` (§9.1 storage estimate, D75) |
| D23 | No git remote: the Colab code can drift from the laptop | `push_bundle.sh` (formerly pack_for_drive.sh) uploads to `bundle/` of the run repo tracked + untracked-not-ignored files (uncommitted edits included) and writes `packed.json` (HEAD, dirty count, sha256), printed by the notebook; data verified by MANIFEST.sha256 | mitigated; re-pack after every code change |
| D24 | Evaluation steps fail without stopping the chain (`eval_arm` continues past a failed step), so an unattended run could "finish" with holes | the driver lists failed steps in STATUS and re-runs the chain once; the summary marks missing parts "not run" | mitigated |
| D25 | Drive FUSE disconnect ("Transport endpoint is not connected") mid-session | sync and ledger errors are logged, the local ledger stays authoritative, the next timer retries; if Drive stays gone, remount (cell 1) and `session.py sync` | **retired 2026-10-25 night**: no FUSE mount; Hub outages are retried with backoff and surface in STATUS (D73) |
| D26 | Train logs gain duplicate rows after a resume (steps after the last checkpoint run twice) | checkpoints every 10 RL / 100 DPO steps bound the duplicates; projections use medians / recent means | accepted |
| D27 | Two evaluation additions (analysis-plan review): a sixth arm base_rl_clinician (Instruct + counsellor prompt, gen + score) and the H3 battery on every default-prompt arm add ~3.5 h and could crowd out the core evaluation | both rank just below the core evaluation and above base_dpo / base_rl (hook rank 1); the hook's step list, the analysis (prompted arm picked up from `results/info_rl/eval`, H3 summary pointers) and the download planner know them; a test checks the driver's step list equals the `DRY=1` chain; `run_h3` / `analysis_h3` already take a local merged path, `--tag` and an output dir (unchanged) | mitigated; H3 time on an A100 is extrapolated from the laptop (27 min per 7B 4-bit run), unmeasured |
| D28 | **Interrupting the driver cell left the chain running with the lock released** (review bug 1): the chain runs in its own session, finish() never killed it; a re-run started a second trainer on the same output dir | `finish()` kills the chain's process group (SIGTERM, 90 s, SIGKILL) before syncing and releasing the lock; SIGTERM / SIGHUP to the driver go through finish(); the notebook cell sends SIGTERM to the driver on an interrupt; a new driver refuses while a chain pid file of this VM is alive or `nvidia-smi --query-compute-apps` lists a process | fixed; e2e test: interrupt kills the chain and its sleeping child, lock released, ledger step marked interrupted, a second driver refuses meanwhile |
| D29 | **Local-only deletions undone by the next restore** (review bug 3): a judge change deleted the calibration marker locally, the restore brought it back, RL would have used an uncalibrated judge | `drive_unlink` deletes locally and in the mirror (pin_judge, reset_preflight, invalidate_markers); `qop_calibration.json` records judge + quant; the chain recalibrates on a mismatch and `gate_judge` refuses one | fixed; unit + e2e tests |
| D30 | Knob validation on a fresh VM saw an empty tree (review bug 4): `knob JUDGE=...` before cell 3 was accepted after RL had started | validation context = local tree ∪ Drive mirror (markers, `latest`, calibration) | fixed; e2e test |
| D31 | Billed but unledgered time (review bug 5): the A100 stays attached after the driver ends until Colab's idle timeout | the notebook's last cell releases the runtime (`google.colab.runtime.unassign()`, guarded, `UNASSIGN_AT_END=1`); the driver's own attempt (`PALS_UNASSIGN=1`) is best-effort, since `runtime.unassign()` needs the notebook kernel, which a subprocess does not have | mitigated; unverified on Colab. After an interrupt the runtime is NOT released (Run all stops at the interrupted cell): release it by hand |
| D32 | RL resumed without coherence.json ran with the incoherence penalty silently off (review bug 7) | the threshold is saved in every RL checkpoint and restored from there (or `<out>/coherence.json`); a resume with an `auto` threshold and neither raises | fixed; unit test |
| D33 | lm-eval missing (setup only warned) kept lmeval_* pending forever: re-downloads and re-merges every session (review bug 9) | the driver checks `import lm_eval` in the venv and sets LMEVAL=0 for the session; lmeval_* leave pending steps, merge dependents and download planning | fixed |
| D34 | **A done marker can reach Drive before what it stands for** (review R1; second pass: also evaluation outputs) | trainer markers carry `final=<ckpt>`, evaluation markers `outputs=[...]` (gen, score, h3, h3a, menu, esconv, rlvr), both written by the post-hook; markers without that record are not synced. **The guarantee is the restore-time check:** a restore drops a trainer marker whose checkpoint is not the restored `latest` and an evaluation marker whose output files are missing (locally and on Drive), and the step re-runs. The post-hook's re-sync + validity check is best effort only: it reads the Drive mount's local cache and can pass before the upload finishes. The first RL step records the DPO adapter's sha256 in `rl_info/base_source.json`; while RL has no checkpoint a different DPO adapter is simply re-recorded (a DPO stage legitimately re-finished after a restore), once RL has a checkpoint it is refused (hook exit 13 → chain exit 18, own STATUS headline) | fixed; unit + e2e tests |
| D35 | Missing flash-linear-attention: judge 3–10× slower, RL guard silently cuts steps (R2) | setup fails unless `ALLOW_SLOW_JUDGE=1` | fixed |
| D36 | A slow checkpoint copy / stalled Drive mount delayed heartbeats and stops; a > 15 min stall made the lock look stale (R5) | the timer sync runs in its own thread; the heartbeat, lock refresh and stops continue | fixed |
| D37 | Every re-merge re-uploaded 15 GB to HF (R6: merge_source has paths and mtimes) | the deliverable's identity = sha256 of the RL and DPO adapters, kept in `export/EXPORTED.json` and `pals_export.json` in the HF repo; the upload is skipped when the remote has the same identity | fixed; unverified against the Hub |
| D38 | OOM in a started stage re-ran a preflight whose guard is then skipped (R3) | the preflight is reset only when the stage has not started | fixed |
| D39 | Generation batching on Colab (`gen_tokens`) groups prompts by length, so sampled RL rollouts are not bit-reproducible against the 80 GB setting (or a laptop run); greedy outputs are identical (tested) | same sampling distribution, different random streams per batch composition | accepted deviation |
| D40 | Nits from the review | `latest` written atomically by both trainers; the analysis keeps the last row per step of every training log (D26); RL_SET / DPO_SET bounds are card-aware (40 GB: micro_tokens ≤ 8192, gen_tokens ≤ 20480, micro_batch ≤ 8, DPO per-device batch ≤ 2); `MAX_MEM_GB` is 35 for nvidia-smi's 40,960 MiB everywhere | fixed |
| D41 | **A second signal aborted finish()** (second review, reproduced with SIGINT then SIGTERM 0.3 s apart): no final sync, lock left, ledger open | the first SIGINT/SIGTERM/SIGHUP sets all three to ignored before raising; finish() ignores them too and is wrapped against any BaseException; an interrupted session skips the merged-model export and waits ≤ 60 s for a running sync | fixed; e2e double-signal test (exit 130, no traceback, chain dead, lock released, ledger closed, final sync and STATUS written) |
| D42 | **Cell 5 could release a runtime with a chain still running** (driver refused → cell 3 returned normally); a kernel restart killed the driver but not its chain (own session), leaving an unwatched trainer | the driver writes `driver_exit.json` (rc, `release_ok`, the run token cell 3 passed); cell 5 releases only when `release_ok` is true and the token matches. The driver runs in its own session too (a kernel restart or a signal to the kernel's group does not kill it). A chain found alive on this VM whose driver is dead is **adopted**: synced, stopped, its time counted until now in the ledger, then the session resumes it from checkpoints; a LIVE driver (heartbeat < 3 min) is never touched and a second Run-all refuses. The Drive lock records the VM id, so a dead driver's lock on the same VM is taken over | fixed; e2e tests (orphan adoption after SIGKILL of the driver; second driver refusing; exit records) |
| D43 | A legitimate DPO re-finish (D34) changed the DPO adapter sha and then blocked RL forever under a misleading budget headline | re-record the base while RL has no checkpoint; refuse only afterwards, with its own exit code and headline | fixed; e2e test |
| D44 | `/proc/uptime` may be the pooled host's uptime: an inflated VM age would stop every step | VM age = the container's age (uptime − PID 1's start time) when the FIRST driver on the VM starts, stored in `vm_age.json`, plus time since; if that container age exceeds 1 h at the first driver it is not trusted (warning in STATUS, driver time used); STATUS notes show PID-1 age, raw uptime and the source | fixed, unit-tested with a fake /proc; **what Colab's PID 1 is, and whether the 24 h limit counts from it, is unverified** |
| D45 | Killed copies left hidden `.ckpt_*.partial*` dirs (up to ~1.9 GB) and `.tmp` files on Drive forever | removed when older than 1 h, at every restore and after each checkpoint sync | **retired 2026-10-25 night**: with atomic commits there are no partial copies on the store; the cleanup code is gone |
| D46 | Nits (second review) | the re-planner keeps a squeeze only when `set_knob` accepted it; `DPO_STEPS` / `DPO_STOP` apply to the main DPO arm only, never the control; `--stop-at` equal to the resumed checkpoint trains nothing (tested); the notebook's knob list includes `DPO_STOP`; every evaluation estimate (H3 included) is replaced by the median measured duration of the same kind as soon as one has run | fixed |
| D47 | **Driver liveness depended on the Drive heartbeat** (third review): a Drive stall during a second Run-all on the same VM made a live driver look dead, so its chain was "adopted" (killed) and its lock taken | on the same VM liveness is local: `LOCAL/driver.pid` plus that process's command line (`session.py run`); a live driver is never touched and a second Run-all refuses; the same-VM lock takeover also uses the local check; the Drive heartbeat is used only for a lock held by another VM | fixed; e2e test (heartbeat made 1 h stale, second run refuses, first chain and lock untouched) |
| D48 | **Driver output into a dead pipe** (third review): after a kernel restart the next print raised BrokenPipeError, finish() never ran, the lock stayed; the chain's bash died writing its next line | every driver line goes to `LOCAL/driver.out` (line-buffered; cell 3 tails it) and is echoed to stdout through a helper that swallows OSError and detaches stdout; setup's output goes to the file; the chain writes straight into `logs/info_model_chain.log` (a follower echoes its status lines), never into a pipe | fixed; e2e tests (reader closed mid-run: driver and chain continue, SIGTERM -> finish completes; reader closed from the start: the run completes with exit 0) |
| D49 | VM-age fallback in the wrong direction (third review): a PID-1 age > 1 h (cells 1-2 run, user back 2 h later) was replaced by driver time, so the 24 h guard came late | the PID-1 age is trusted whenever < 24 h (STATUS warning when > 1 h); driver time only when it is missing or >= 24 h | fixed, unit-tested |
| D50 | `release_ok` was false on budget-exhausted, setup-failure and lock-elsewhere exits, leaving an unledgered A100 attached | `release_ok` = not interrupted and no chain alive on this VM (a live second driver or an unknown GPU user keeps the runtime) | fixed; e2e tests |
| D51 | Adoption killed `nvidia-smi` compute processes too (a notebook kernel holding a CUDA context would have died) | only the process group in `chain.pid`, and only if one of its members runs the chain script or a `pals` step (a recycled pid is never a target); `nvidia-smi` processes only make the driver refuse to start | fixed; unit test (an unrelated process group in `chain.pid` is not recognised) |
| D52 | Completeness of append-only evaluation outputs | the restore-time marker check (D34) verifies that each recorded output EXISTS (gen/score files are written whole and renamed; lm_eval results files are recorded by name); H3, menu and ESConv outputs are append-only jsonl files, so a truncated upload passes the existence check; their runners resume by skipping done ids, which re-completes a short file when the step re-runs, but a marker that survives with a short file does not re-run it | accepted residual: check row counts in the summaries |
| D53 | **The reward judge is now an external model** (Claude Sonnet 5.5; user decision): outages, plan limits or auth expiry stop the reward | batched requests with backoff; > 10 min unavailable → `JUDGE UNAVAILABLE`, the chain stops at a step boundary (hook + exception), the supervisor waits out a rate limit and resumes or escalates; setup pings the judge through the real call path before any GPU work and stops with a clear message if it does not answer (there is no API fallback: user decision) | mitigated; **CLI auth with `CLAUDE_CODE_OAUTH_TOKEN` on Colab and the plan's rate limits are unverified** |
| D54 | A broken judge silently zeroing the reward (every reply "other") | complete validation, one retry, then "other" + a counted judge error; RL aborts when > 50% of a step's judged replies erred on two consecutive steps (same rule as the verifiers) | mitigated, unit-tested with a fake transport |
| D55 | Judge drift within the run (different transport, model, prompt or a server-side fallback model) | model, transport, effort and prompt version pinned in `state.json` and recorded in `qop_calibration.json`; the chain refuses a calibration from another judge; refusal fallback off; the cache key includes all of them | mitigated |
| D56 | The calibration labels are Sonnet-coded, so Sonnet-vs-Sonnet agreement is test-retest, not validity | stated in the calibration file and §3; the 320-item reliability re-rating (and any Opus-coded file) reported as further lines; the blind Sonnet audit of samples stays the outside check | accepted (design note) |
| D57 | Cost / quota of ≈ 49 k judgments | cache by content hash (resumes, re-scoring and repeated replies free), only replies with a question sent, judge time and errors in STATUS; §9.6 numbers | measured at run time; the plan limit is the user's to check |
| D58 | Judge latency adds to every RL step | 2 parallel requests of 48; the RL preflight measures `t_judge` and the projection includes it | unmeasured until the preflight |
| D59 | Supervision moved to the laptop Claude Code session via Drive files: stale or forged commands, double application | commands need a nonce, are applied once (done markers, duplicates answered and ignored), only whitelisted knobs / resume / stop / skip of optional steps, everything logged in events.jsonl; the driver waits at most 20 min for a decision, then ends the session cleanly | mitigated, tested (unit + end to end) |
| D60 | The API supervisor would start whenever ANTHROPIC_API_KEY was set | supervisor.py only with `SUPERVISE=1`; not in the launch steps; `ANTHROPIC_API_KEY` is no longer a launch secret | fixed |
| D61 | **"No '?' -> noq" shortcut before the judge** (pre-existing, both judges; found by the first real Claude calibration): 495 of the 749 no-"?" calibration replies are Sonnet-labelled requests; informed episodes paid the full noq reward 1.0 for imperative evidence requests (an exploitable reward), ask episodes paid 0 for imperative informative requests | every reply is judged; only "> 2 '?' -> multi" stays local; the Claude prompt names instruction-form requests; `QOP_RULES_VERSION` 2 / prompt v2 recorded and enforced (old calibrations refused); unit test: an imperative evidence request in an informed episode earns `info` 0.0 | fixed; 48-item CLI calibration before / after in §9.6 (X->noq 8 -> 0, evidence agreement 0.812 -> 0.979) |
| D62 | Unjudged replies got fake rewards (review): a reply the judge failed on twice became "other", which paid the informed soft reward 0.5 (ask: 0), with a normal advantage | judge-error completions never reach a reward function, get zero advantage and are left out of their group's mean; counted per step (`judge_errors`) and in validation (excluded from its means) | fixed, unit-tested |
| D63 | The judge-error abort divided by all non-RLVR replies (incl. local decisions and cache hits), so a judge failing on every real question stayed under 50 % and RL would learn "never ask" | the rate is over the replies actually sent (`last_judged`) | fixed, unit-tested |
| D64 | `rl_eval score` scored judge errors silently as "other" / info 0 (lowering arms that ask more) | errored replies are re-requested once; if any remain the step fails and writes nothing; every scored row carries `judge_error`; the summary reports the count per arm | fixed, unit-tested |
| D65 | A judge outage record (health.json, synced to Drive) blocked every later session; `resume` cleared only the local copy | records older than the current session are ignored; setup's successful ping clears it locally and on Drive; `resume` clears both copies | fixed, unit-tested |
| D66 | Reward-defining knobs (JUDGE, PALS_JUDGE_QUANT, PALS_JUDGE_TRANSPORT, MIN_CONF) could be applied at a step boundary and re-pin the judge under a running chain | the hook leaves them in `commands/` (deferred) and refuses them if forced; they apply only at a chain exit or during a decision wait (where the chain relaunches and recalibrates; after RL started they are refused anyway) | fixed, unit-tested |
| D67 | Pinning ignored effort and the prompt; the prompt version was hand-bumped, so an unbumped edit reused stale cached labels and passed the gate | `CLAUDE_PROMPT_VERSION` = rules version + sha256 of (system prompt, option texts / order, item template, schema); effort and prompt version are in the cache key, `qop_calibration.json`, the gate tuple (judge, quant, transport, rules, effort, prompt) and `state.json`; a prompt change after RL started stops the session with its own headline | fixed; chain test (prompt / effort / transport change -> recalibration) |
| D68 | Setup ping used fewer flags than the real calls (an unsupported flag would pass the ping and fail every judge call 10 min later); the CLI could bill an `ANTHROPIC_API_KEY` present in the environment; any message containing "token" counted as an auth failure; subscription usage invisible | the ping runs through `ClaudeQOP` and its CLI transport on two fresh items and setup stops if it fails (no API fallback); `@anthropic-ai/claude-code@2.1.310` (the version verified on the laptop), installed once per VM; `ANTHROPIC_API_KEY` stripped from the CLI subprocess; explicit auth phrases only, "prompt is too long" halves the batch; input / output tokens and seconds per request in train_log, tokens per hour in STATUS and in the preflight line (warning above 2 M/h) | fixed, unit-tested |
| D69 | Calibration / scoring batched 96, RL 48 | one batch size everywhere (48; `PALS_JUDGE_BATCH`) | fixed |
| D70 | An automatic switch to the API transport would change how the reward is produced and bill a key (user decision: Claude Code only) | no automatic fallback anywhere (setup, `make_transport("auto")`, knobs); `PALS_JUDGE_TRANSPORT=api` refused by setup, the chain and `make_transport` unless `ALLOW_API_JUDGE=1` (unsupported developer option); `HF_TOKEN` optional, only for `HF_REPO` | fixed, unit-tested |
| D71 | **Persistence moved from Google Drive to a private Hugging Face repo** (user decision): rows above that say "Drive" now refer to the same mechanisms on the store (`scripts/colab/mirror.py`): marker-after-output, lock, ledger, resume, commands, deletions that stick | one `Mirror` interface (put / get / list / delete / exists / commit) with `HfMirror` (production) and `LocalDirMirror` (tests: every end-to-end test runs the real driver through the interface); every former Drive deletion is a `CommitOperationDelete` | done; the e2e suite is green through the interface, `HfMirror` unit-tested against a fake HfApi |
| D72 | Checkpoint atomicity on the Hub | each sync is ONE `create_commit` (all files of a checkpoint + `_COMPLETE.json` + `latest`); `latest` names the newest checkpoint stored after the commit; restore validates `_COMPLETE.json` anyway | mitigated, unit-tested |
| D73 | **A failed sync looking like a success** (429 / 5xx / quota / token scope) | 429 / 408 / 409 / 5xx / connection errors retried with backoff 5 → 120 s up to 10 min; any other error fails the commit; staged data stays staged and nothing is marked synced (retried next commit); STATUS shows the last successful commit time and the last failure; the "no checkpoint reached the store for > 2 intervals" watchdog stays (it re-lists the repo before stopping, since step hooks commit from another process) | mitigated, unit-tested (fake 429 / 503 / 403) |
| D74 | Write access missing (read-only token) would lose every result silently | the driver creates the repo if missing and makes a write-check commit right after taking the lock; failure stops the session with "HF_TOKEN needs WRITE scope" (release_ok true: nothing runs) | mitigated, unit-tested; **unverified with a real token** |
| D75 | Storage and history: deleting files frees nothing until a squash; thousands of commits slow the repo | optimizer state only for the newest two checkpoints (delete ops, manifest rewritten in the same commit) bounds HEAD (≈ 21 GB) and restore time; history ≈ 50 GB before a squash, under the 100 GB free private tier; ≈ 600–900 commits (5-min heartbeat + steps); `super_squash_history` documented, not automatic (irreversible) | accepted; quota numbers from the Hub docs (2026-10-25) |
| D76 | Commit volume and lock freshness | heartbeat (ledger, lock, STATUS, events) every 5 min (`PALS_COMMIT_S`), riding on one commit; the ledger counts a lost session to its last STORED heartbeat + one commit interval; cross-VM lock staleness 15 min; same-VM liveness stays local (D47) | mitigated, unit-tested |
| D77 | Supervisor commands through the Hub | `supervise.py send` uploads `commands/<nonce>.json` in one commit; the driver lists `commands/` (list_repo_tree) at every step boundary, chain exit and every 30 s while waiting, downloads only files it has not consumed, answers in `commands/done/`, and deletes the consumed file on the Hub in the same commit | mitigated, unit-tested (laptop helper → Hub → driver pull) |
| D78 | Restore volume | only the newest valid checkpoint per run (it carries the optimizer) plus changed plain files are downloaded; older adapters stay on the store (`pull_results.sh --all-ckpts` fetches them) | mitigated |
| D79 | The laptop and Colab both write the repo | the laptop writes only `bundle/` (push_bundle) and `commands/` (supervise); the driver writes `mirror/`, `state/`, `commands/done|deferred` and deletes consumed commands; commits touching different files never conflict | mitigated |
| D80 | **The Hub has no empty folders**: listing `commands/` on a fresh repo or after every drained command, `mirror/` before the first sync, or a new run dir answers 404 (`RemoteEntryNotFoundError`, found live by the coordinator) | `refresh(prefix)` treats an entry-not-found / plain 404 on a prefix as an empty listing for that prefix only (a 404 on the whole-repo listing, or `RepositoryNotFoundError` / `RevisionNotFoundError`, still raises); a file deleted between listing and download reads as absent (`hf_hub_download` 404 → None, `snapshot_download` skipping a pattern → skipped, re-listed next time); `supervise.py status/events/results` on an empty repo exit 0 (status prints "no state/STATUS.md yet") | fixed, unit-tested with the real exception classes (fresh repo, drained `commands/`, plain 404, missing repo, vanished file, supervise on an empty repo) |
| D81 | **A deletion of a file another process committed was dropped** (reviewer, reproduced): `_apply` kept only deletions of paths in this process's cached listing, so a driver deletion of a marker a step hook had committed (reset_preflight, pin_judge, `resume` clearing health.json) reported success and the file came back at the next restore | before a commit with deletions, the parent folder of every deleted path is re-listed; a 404 from the commit itself (someone else deleted it first) re-lists and retries once without it; the optimizer prune now stages the shorter `_COMPLETE.json` before its deletions, so a heartbeat commit taken mid-staging never stores a manifest naming deleted files; a staged file that vanished locally is skipped with a note (`Mirror.notes`, stderr) instead of failing the whole commit | fixed, unit-tested (hook commits / driver deletes, two processes with different listings, delete race, vanished staged file, a heartbeat commit after every staging call of four syncs: no snapshot has `latest` without `_COMPLETE.json` or a manifest naming a missing file) |
| D82 | Bundle leaking a secret | `push_bundle.sh` drops secret-looking paths even if a future one is not gitignored (`.env*`, `.netrc`, `.huggingface/`, `*.pem`, `*.key`, `*token*` except `tokeniz*`), listing each one dropped; the coordinator's live bundle scanned clean | mitigated |
| D83 | **The run lock has no compare-and-swap**: `state/LOCK.json` is read, then written by a commit; two VMs starting in the same minute could both take it (unchanged from the Drive design) | one notebook per run is the procedure (§9.4); a cross-VM race is not detected automatically (the last writer of `LOCK.json` wins); the same-VM case is guarded by local liveness | accepted residual |
| D84 | **Hub rate-limit and quota numbers are unverified** for this account (commit rate, LFS throughput from Colab, private storage tier) | backoff on 429 / 5xx up to 10 min, one commit per sync and a 5-min heartbeat (≈ 12 commits/h); the coordinator measured 10 MB/s upload from the laptop for the 689 MB bundle; STATUS shows the last commit and failure | open: watch the first session's commit log (§9.5) |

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

- Pre-launch audit (2026-10-25, later): full CPU suite 137 passing (new test: IFEval unfit-row filter). DPO smoke with
  `grad_checkpointing=true save_every=100 --max-steps 3` (Qwen3.5-0.8B, CPU): **PASS**, exit 0 in 429 s; loss ln 2 at
  step 1, eval ran, `ckpt_00003` + `latest` written by the end-of-run manual save path (log: logs/dpo_smoke_gc_laptop.log).
  Gate and projection functions exercised on synthetic logs (0.5 fails → 0.4 chosen; over-budget and over-memory
  exits 2 / 3 with the right knob printed). Four Hub repos resolve ungated. OLMo SFT completion lengths on RLVR
  prompts measured with the 4-bit MLX model (scratch, 36 prompts, 13 min): see A14 / C12.
  RL smoke after the trainer changes (`rl_info_smoke.yaml`, Qwen3.5-0.8B, 2 steps): **PASS**, exit 0, 16–25 s/step;
  the ifeval filter ran (4,028 rows dropped at the smoke's 64-token cap, 43,132 kept), every kind sampled and scored,
  `kl_per_tok` 0.0008 at step 2, ckpt_00002 + `latest` (log: logs/rl_smoke4_laptop.log). Two earlier attempts failed
  with a Metal out-of-memory in the policy log-prob pass at step 2 (C13): the filter shifted the sampled RLVR prompt to
  a 312-token one and the laptop smoke model's reference kernels in fp32 blew past 20 GB with `micro_tokens: 16384`;
  the smoke config now uses 1024. Not an A100 concern (OLMo-3 uses SDPA in bf16 with checkpointing, and the
  preflight measures `mem_gb`), but the sampled prompts of a smoke are seed- and pool-dependent.

- Hub 404s and the mirror-layer review (2026-10-25, night): missing folders list as empty (D80), deletions re-list
  before committing (D81), bundle secret excludes (D82), lock / quota residuals documented (D83, D84). The fake HfApi
  now raises the real `huggingface_hub.errors` classes on missing folders / files and skips no-match snapshot
  patterns, like the Hub. `tests/test_mirror.py` 7 → 17 tests; each new one was checked to fail with its fix
  reverted. Suite **239 passing**. Still not run: this code against the live Hub (the coordinator's live round trip
  used the previous version).
- Hugging Face store (2026-10-25, night; user decision: no Google Drive): `scripts/colab/mirror.py` (`HfMirror`,
  `LocalDirMirror`), sync / restore / deletions rewritten against it, laptop `push_bundle.sh` / `pull_results.sh` /
  `supervise.py`, the notebook without Drive. The whole end-to-end suite (real driver + fake chain: hook, ledger,
  guards, interrupt, orphan adoption, deletions, second-session resume, supervision commands) runs through the
  `Mirror` interface on `LocalDirMirror`; `tests/test_mirror.py` drives `HfMirror` against a fake HfApi (one commit
  per sync, deletes only of existing paths, optimizer prune + manifest rewrite, newest-checkpoint restore,
  429 / 503 backoff, 403 failure leaving data staged, control-copy round trip, write check, laptop `send` -> driver
  pull). `push_bundle.sh --dry-run` builds the 689 MB bundle (7 files). Suite **229 passing**. Not run: any real
  Hub call from this code (token scope, quota, commit latency, LFS upload speed from Colab).
- Third review pass (2026-10-25, night): 5 findings + nits fixed (§6 D47–D52). Suite **189 passing**; e2e adds a
  live driver with a stale Drive heartbeat (not adopted), output pipes closed mid-run and from the start, and
  `release_ok` on budget-exhausted / lock-elsewhere exits.
- Second review pass (2026-10-25, night): 4 blocking findings and the extras fixed (§6 D34, D41–D46). Suite
  **183 passing**; e2e adds the double-signal case, orphan adoption after a SIGKILLed driver, a second driver
  refusing, the driver exit record, and RL-base re-record vs refusal.
- Review round (2026-10-25, late; independent audit of the Colab layer): 9 confirmed bugs, R1–R3/R5/R6 and the
  nits fixed (§6 D17–D19, D22, D28–D40). Suite **173 passing** incl. `tests/test_colab_e2e.py` (5: the driver end to
  end against `tests/fixtures/fake_chain.sh`; interrupt; judge change deleting the calibration on Drive; the chain
  refusing a new DPO horizon (exit 17) and recalibrating for a changed judge) and the DPO stop-cap LR test (CPU,
  tiny model, transformers 5.20.2: identical LR at every step of a run stopped at 3 and resumed to 5; lowering
  max_steps on resume reproduces the collapse).
- Hard-rule fix + judge/supervision review (2026-10-25, night): suite **219 passing**. A real 48-item calibration
  through the CLI transport (the coordinator's v1 run plus mine after the fix) is in §9.6: X->noq confusions 8 -> 0,
  evidence agreement 0.812 -> 0.979, 0 judge errors, ≈ 400 input / 22 output tokens per item, 6.1 s per 47 items.
- Claude judge + Drive supervision (2026-10-25, night): suite **207 passing** (`tests/test_claude_qop.py` 12 with a
  fake transport: batching, local rules, missing ids / malformed JSON / bad op with one retry, abstention, cache
  hits across processes, backoff -> JUDGE UNAVAILABLE, the judge-error abort, calibration table + identity + second
  lines, parallel requests; `tests/test_supervision.py` 5: nonces, whitelist, done markers, duplicates, unknown /
  malformed commands, a decision wait answered by knob + resume end to end, stop at the first step boundary, skip
  rules). `DRY=1` shows `JUDGE=claude:claude-sonnet-5-5`, no judge download, `classifier.kind=claude` for RL.
  Not run: any real Claude request (CLI or API) from this code.
- Evaluation additions (2026-10-25, later): base_rl_clinician + H3 on every default-prompt arm; suite **160 passing**
  (chain-vs-driver step list via `DRY=1`, analysis pickup of the prompted arm and H3 pointers, priority ranks).
- Colab support (2026-10-25 evening): full CPU suite **158 passing** (`tests/test_colab.py` 19: ledger arithmetic incl.
  lost sessions and UTC, knob selection for 40 / 80 GB incl. the KV arithmetic, skip priority, replan squeezes,
  sync of partial / newer / preflight checkpoints, restore with a corrupted newest checkpoint, marker invalidation,
  needed downloads, exit classification, whitelist, supervisor loop with a fake client, quantisation kwargs;
  `tests/test_grpo.py` +2: `gen_chunks` budget and greedy outputs identical with `gen_tokens`). `DRY=1` chain with
  the 40 GB knobs prints the expected commands. Driver dry passes on the laptop (temp Drive root, fake 40 / 80 GB
  GPU, fake chain using the real hook protocol): RL budget guard → `RL_STEPS=210` applied and the chain resumed;
  second session on a fresh checkout restored 15 files + 4 checkpoints, set `latest`, dropped exactly the two merge
  markers whose dependents were pending and re-merged; ledger at 49.3 h → the hook refused `qop_calibration`
  (exit 11) and the lost previous session was closed at its last heartbeat; the watchdog SIGTERMs a process group
  in 1 s. Supervisor against the real `anthropic` SDK 2.3.0 and a local fake endpoint: request carries
  `claude-opus-5-5`, adaptive thinking, effort high, `fallbacks: "default"` with the `server-side-fallback-2026-07-01`
  header, strict tools; a non-whitelisted knob came back as a rejected tool result; thinking blocks are replayed.
  Not verified (no GPU, no Colab, no API key here): §9.5.

- Decisions 2026-10-25 (evening): the user confirmed the Anthropic terms question for the Claude judge is settled; the DPO
  learning rate was left to me and set to 1e-5 (from 5e-6) in both DPO configs and the trainer default: OLMo's full-FT rate
  is 1e-6 and LoRA adapters train best near 10x that; alpha/r = 2, cosine decay, 3% warmup and clip 1.0 are unchanged.

## 8. Open items only Elliott can settle

1. Settled 2026-10-25: Google Colab Pro+, 50 A100-hours, persistence in a private Hugging Face run repo (§9). Still
   open: the run repo name (`HF_RUN_REPO`) and, optionally, a separate private repo for the merged model (`HF_REPO`).
2. Whether code-kind RLVR may run (needs a container; otherwise math + IFEval only, which is the default).
3. The informed reward values (A12) and whether to run the `CONTROL=1` unedited-DPO control (adds ~12 h + 1 h eval).
4. `HF_HOME`: on Colab `/content/hf` (ephemeral, ~200 GB disk; set by the driver).

## 9. Google Colab: 40 GB fit, the 50 GPU-hour plan, resume across sessions

Constraints (2026-10-25 evening): Colab Pro+ A100 40 GB (80 GB when Colab gives one: detected and relaxed), high-RAM
(~80 GB), ~200 GB ephemeral disk, sessions ≤ ~24 h that can die at any time, background execution; **50 A100-hours in
total**; everything that matters in a **private Hugging Face run repo** the user owns (no Google Drive; user decision
2026-10-25 night), resumable from it and pullable to the laptop with one command; supervision by the Claude Code
session on the laptop. The research design, rewards and evaluation sets are unchanged.

### 9.1 What was built

| file | what |
|---|---|
| `scripts/colab/info_model_colab.ipynb` | 5 code cells: secrets (`CLAUDE_CODE_OAUTH_TOKEN`, `HF_TOKEN`) + `HF_RUN_REPO`, the code bundle from the run repo, the driver (own session, output tailed from `/content/pals_local/driver.out`; an interrupt stops the chain cleanly), status, release the runtime when the exit record allows it (run token; nothing running, not interrupted) |
| `scripts/colab/session.py` | the session driver (stdlib + huggingface_hub): GPU detection, store check (repo created if missing, write access verified), lock, ledger session, restore from the run repo, `setup.sh`, marker hygiene, knobs for the card, `replan`, chain launch with `STEP_HOOK`, deterministic handling of guard / memory / judge-gate / network exits, command polling, commits (every step, every 10 min, a 5-min heartbeat), STATUS.md, merged-deliverable export. Subcommands `status`, `ledger`, `knob K=V`, `sync`, `restore`, `export`, `hook` |
| `scripts/colab/colab_lib.py` | ledger arithmetic, `select_knobs` (VRAM → knobs, numbers in its docstring), budget decision per step, `replan`, `sync_to_mirror` / `restore_from_mirror` / `mirror_unlink` (one atomic commit per sync; newest-checkpoint restores; optimizer state kept for the newest two checkpoints), `invalidate_markers`, `needed_repos`, exit classification, memory ladders, the knob whitelist |
| `scripts/colab/mirror.py` | the store interface `Mirror` (put / get / list / delete / exists / commit): `HfMirror` (production: `create_commit` per commit, `snapshot_download` / `hf_hub_download`, `list_repo_tree`, `CommitOperationDelete`, 429 / 5xx backoff) and `LocalDirMirror` (tests) |
| `scripts/colab/supervision.py`, `scripts/colab/supervise.py`, `docs/SUPERVISION_RUNBOOK.md` | the command protocol for the laptop supervisor (Claude Code): `state/events.jsonl`, `commands/` with nonces, `commands/done/`, `commands/deferred/`; `supervise.py status / events / send / results` on the laptop |
| `src/pals/qop.py` `ClaudeQOP` | the Claude Sonnet 5.5 reward judge through Claude Code (§9.6): batching, validation, cache, logs (an `api` transport exists only as an unsupported developer option) |
| `scripts/colab/supervisor.py` | the optional Opus supervisor (`claude-opus-5-5`, adaptive thinking, effort high, refusal fallback `"default"`): four tools (`set_knob`, `restart_chain`, `stop_session`, `write_status`), whitelist-validated, capped |
| `scripts/colab/setup.sh` | venv (torch 2.14.1 cu128 + `requirements-a100.txt` + constrained extras), nltk data, data bundle + MANIFEST check |
| `scripts/colab/push_bundle.sh`, `scripts/colab/pull_results.sh` | laptop: build and upload `bundle/` (code, data, MANIFEST, the laptop's judge cache + calibration) in one commit; pull `mirror/` + `state/` into the checkout (only changed files; newest checkpoint per run, `--all-ckpts`, `--with-merged`) |
| chain (`run_info_model.sh`) | `STEP_HOOK` around every step (exit 10 skip / 11 stop), `DPO_STEPS` / `RL_STEPS` real levers, `DPO_SET` / `RL_SET`, `RLVR_BATCH`, `EVAL_ARMS` (deliverable first, lm_eval last), `DOWNLOAD_REPOS`, guards only before a stage starts, DPO memory guard, distinct exit codes (11 hook, 12/13 DPO budget/memory, 14/15 RL budget/memory, 16 judge gate) |
| trainers | `grpo`: optional `gen_tokens` / `gen_batch` KV budget per generate call (default off = old behaviour; greedy outputs identical, tested); `dpo_train`: `mem_gb` per log record; `rl_eval`: atomic generations / scored files; `qop` + HF backend: `PALS_JUDGE_QUANT=nf4|int8` |

Run repo layout (`HF_RUN_REPO`, private, model type, created by the first session if missing):
- `bundle/`: `code.tar.gz`, `data.tar` (the untracked data the chain needs: `data/olmo3/prepared/*.jsonl`,
  `results/info_rl/rm/ratings.jsonl`, `data/rl_bank/offtarget.yaml`), `MANIFEST.sha256`, `packed.json`, and
  `judge/` (the laptop's judge cache + calibration, so the Colab gate is free).
- `mirror/`: results/info_model incl. checkpoint dirs, results/info_rl/eval, logs incl. done markers.
- `state/`: `ledger.json`, `state.json` (pins), `knobs.json`, `STATUS.md`, `events.jsonl`, `LOCK.json`,
  `supervisor_notes.jsonl`, `vm_age.json`, `driver_exit.json`, `export.json`.
- `commands/`, `commands/done/`, `commands/deferred/`.
- The merged deliverable is not in the run repo: it goes optionally to a separate private repo `HF_REPO` (same
  token) so that the run repo stays small.

**Storage.** Hugging Face private storage is 100 GB for a free account and 1 TB on PRO (huggingface.co/docs/hub/
storage-limits, read 2026-10-25). Deleting files does not free storage until the history is squashed
(`HfApi.super_squash_history`, reflected within 36 h).
- **Live (HEAD):** ≈ 21 GB.
  - Bundle: 0.7 GB.
  - DPO adapters, r64 at 0.64 GB × 15 checkpoints: 9.6 GB.
  - Two DPO optimizer states at 1.3 GB: 2.6 GB.
  - RL adapters, r16 at 0.16 GB × 30 checkpoints: 4.8 GB.
  - Two RL optimizer states at 0.32 GB: 0.64 GB.
  - Evaluation outputs, logs and state: ≈ 1–2 GB.
- **History, before any squash:** ≈ 50 GB. Every optimizer state that was later pruned stays in the history:
  DPO 15 × 1.3 GB and RL 30 × 0.32 GB.

Both fit the 100 GB free tier. `session.py` does not squash automatically: it is irreversible, and the user can run
it once the run is over. Pruning old optimizers keeps HEAD and restores small. The Hub recommends < 100 files per
commit and a few thousand commits per repo:
- a checkpoint commit has < 10 files;
- the driver makes ≈ 12 heartbeat commits per hour plus one per step, about 600–900 commits in total;
- squash after the run if the history becomes slow.

### 9.2 Memory on a 40 GB card (decided with numbers; the preflights measure)

**With the Claude judge (default since 2026-10-25 night) nothing but the policy is on the GPU:** static 13.6 + 0.6
= 14.2 GiB. RL on 40 GB: `micro_batch 16` (2 prompts × 8 samples per generate call again), `gen_tokens 32768` (KV ≤ 16
GiB, the worst single prompt 11.9) → generation peak ≤ 30.2 GiB; `micro_tokens 12288` (layer inputs 3 + recomputed
layer 1.5 + LM head on ≤ ~10.4k completion tokens 9.7) → log-prob peak ≤ 28.4 GiB; `MAX_MEM_GB` 35. DPO, rlvr_eval and
the 80 GB settings are unchanged. The table below is the **local Qwen judge path** (`JUDGE=<HF repo>`, the no-API
fallback), whose 40 GB default is now **Qwen3.5-9B NF4** (the 4-bit 9B passed the laptop gate; the 4B was never
calibrated): micro_batch 8, micro_tokens 8192, gen_tokens 20480.

OLMo-3 7B: 32 layers × 32 KV heads × 128 × (K, V) × bf16 = **0.5 MiB of KV cache per token**; vocabulary 100,278.
RLVR prompt lengths measured with the OLMo tokenizer (chat-rendered, 4,000 training rows): math p50 112 / p99 486 /
max 790, ifeval p50 201 / p99 1,264 / max 2,032, code p50 159 / max 382; generation cap 1,024.

| RL stage, GiB | old setting (80 GB) | 40 GB setting |
|---|---|---|
| policy bf16 + LoRA r16 (weights, grads, AdamW) | 13.6 + 0.6 | 13.6 + 0.6 |
| judge | Qwen3.5-9B bf16 18.0 | **Qwen3.5-4B bf16 8.7** (fallback 9B NF4 ~6.5) |
| static | 32.2 | **22.9** |
| generation KV cache | `micro_batch 16` = 2 prompts × 8 samples: worst 16 × 3,056 tok = **23.9** | **`gen_tokens 20480`**: ≤ 10, worst single prompt 8 × 3,056 = **11.9** |
| log-prob pass | `micro_tokens 16384`: layer inputs 4 + recompute 2 + LM head on completions ~13 = ~19 | **`micro_tokens 8192`**: 2 + 1 + ≤ 6.5 = **≤ 9.5** |
| peak (allocated) | 9B: 32.2 + 23.9 = 56 (fits 80 only) | **≤ 34.8 worst, ~28 typical** of 39.4 usable → `MAX_MEM_GB=35` (`floor(min(vram − 4.5, 0.91 vram))`; 72 on 80 GB) |

The 9B bf16 judge on 40 GB leaves ~7 GiB for KV + log-probs: no. DPO on 40 GB: policy 13.6 + LoRA r64 state 2.4 +
activations at `per_device_batch 4` (8 × 4,096 tokens: layer inputs 8 + recomputed layer ~3 + chunked logits) =
30–35 worst case, no headroom → **`per_device_batch 2 × grad_accum 16`** (same 32-pair batch, same seeded order) ≈ 25.
`rlvr_eval`: batch 32 × ~3k tokens on its longest-first batch ≈ 32 GiB of KV + 13.6 → **batch 16**. `rl_eval gen`
(≤ 32 × ~850 tokens ≈ 13.6 GiB KV) and lm_eval (16 × ~1.5k ≈ 12 GiB) fit unchanged. On an 80 GB card the driver uses
the config defaults (micro_batch 16, micro_tokens 16384, DPO 4 × 8, rlvr batch 32) plus `gen_tokens=49152` (short
ask / informed prompts batch up to 64 sequences per generate call: faster, same distribution). Both cards:
checkpoints every 100 DPO / 10 RL steps, DPO `keep_optimizer=all`, judge pinned. If a preflight still peaks above
`MAX_MEM_GB` or a step OOMs, the driver walks the memory ladder (§6 D21) and re-runs the preflight.

Speed on 40 GB (estimates): DPO is compute-bound, ~11–15 h per epoch (the 80 GB estimate 10–14 h, slightly lower MFU
at micro-batch 2). RL: generation is memory-bandwidth-bound (1.56 vs 2.0 TB/s) and RLVR decodes 1,024 tokens; with
`gen_tokens` the 4 RLVR prompts take ~2 generate calls → ~90 s generation + ~65 s log-prob passes + judge ≈ 2.8
min/step → 300 steps ≈ 16 h incl. validation: **over the 13 h RL cap, so expect the guard to set RL_STEPS ≈ 240.**

### 9.3 The 50 GPU-hour plan

The ledger counts runtime hours while the driver runs (+0.05 h per session for the minutes before it starts), in UTC.

| # | stage | hours (40 GB) | guard / lever | save point in the run repo when it ends |
|---|---|---|---|---|
| 0 | per-session overhead × ~4 sessions (setup ~0.15, downloads ~0.15, restore from the run repo ≈ 2–3 GB of newest checkpoints + results ~1–2 min, re-merges ≤ 0.5); commits are uploads of seconds to a minute each (a 1.9 GB DPO checkpoint ≈ 0.5–1 min) and run in a background thread | 2.0 | downloads limited to what is pending | — |
| 1 | gates: preflight + judge calibration (Claude Sonnet 5.5: 3,796 items ≈ 40 requests of 96, 2 in parallel, ≈ 3–5 min at the measured ~6 s per 48 items; it can also run on the laptop before the first session, same transport, 0 GPU h) | 0.5 | no automatic fallback: a failed Claude gate stops for the user | **SP1** `qop_calibration.json` (+ judge identity), `qop_min_conf` |
| 2 | DPO preflight (tokenise + filter 49k pairs, 5 longest steps) | 0.4 | `DPO_BUDGET_H`, `MAX_MEM_GB` | `projection.json` (time + peak memory) |
| 3 | DPO, 1 epoch (1,439 steps) | 11–14 | `DPO_BUDGET_H` 14 → `DPO_STEPS` (before start); `DPO_STOP` once started | adapter every 100 steps (~1 h); **SP2** final dpo_noq adapter |
| 4 | merge dpo_noq | 0.25 | — | (local; re-made on demand) |
| 5 | RL preflight (3 real steps) | 0.4 | `RL_BUDGET_H`, `MAX_MEM_GB` | `projection.json` |
| 6 | RL (judge off-GPU: ~2.1–2.4 min/step on 40 GB incl. ~6–8 s of judging (measured per-request latency) → ≈ 280–300 of 300 steps; 300 on 80 GB) | 13 | `RL_BUDGET_H` 13 → `RL_STEPS` | adapter every 10 steps (~0.5 h); **SP3** final rl_info adapter |
| 7 | merge info_model + export (private HF repo) | 0.4 | — | **SP4** the deliverable |
| 8 | evaluation: info_model, dpo_noq, base_sft (5 steps each, ~1.35 h) | 4.0 | mandatory | **SP5** `SUMMARY.md` with the core comparison |
| 8b | H3 battery on info_model, dpo_noq, base_sft (3 × 0.32) + base_rl_clinician gen + score (0.55) | 1.5 | rank just below the core; skipped before nothing else | SUMMARY.md: clinician row, H3 summary pointers |
| 9 | evaluation: base_dpo, base_rl, each incl. its H3 battery (2 × 1.67) | 3.3 | skipped (base_rl first) when short | SUMMARY.md updated |
| 10 | lm_eval IFEval × 5 | 1.5 | skipped first | SUMMARY.md updated |
| | **planned** | **≈ 38.5–41.5** | | |
| | reserve: re-work after disconnects (≤ 1 checkpoint interval each), slower card, judge fallback, guard re-runs | ≈ 8 | | |
| | final reserve (never started into: final sync, analysis, STATUS) | 0.5 | | |

Not in the 50 h plan: the `CONTROL=1` unedited-DPO arm (~14 h + 1.4 h evaluation); run it only if ≥ 16 h remain
after everything else (`CONTROL=1` in cell 1). Code-kind RLVR stays off (no container on Colab).

**What is skipped first when time runs short** (enforced per step by the hook: a step of lower priority starts only
if its next save point plus all pending higher-priority work fits): (1) lm_eval, (2) the control arm, (3) base_rl,
(4) base_dpo evaluation (each with its H3 battery), (5) the H3 battery of the core arms and the base_rl_clinician
arm (rank just below the core evaluation); then (6) RL is shortened (`RL_STEPS`, multiples of 10, never below the current checkpoint),
(7) DPO is shortened (partial epoch, leaving ≥ 5 h for RL). Never skipped: the gates, the info_model / dpo_noq /
base_sft evaluation and the summary. `replan` runs before every chain launch and reserves the mandatory
evaluation plus per-session overhead before giving hours to the trainers (DPO : RL = 14 : 13).

**If the budget runs out mid-way**, the run repo already holds: the gate results, every adapter (optimizer state for the newest two) of the running
stage (each resumable), all logs and evaluation outputs so far, the ledger, and STATUS.md (what is done, what is
pending, hours by stage, the merge commands). If at least one arm was scored, `SUMMARY.md` too (the driver runs
`pals.analysis_info_model` at every session end).

### 9.4 Runbook and resume procedure

**Already done for this run (2026-10-25):** the coordinator pushed the bundle to the private repo
`elliott-leow/pals-info-model-run` with `push_bundle.sh` (689 MB, one commit, code archive scanned clean of secrets)
and round-tripped `supervise.py status` / `send` against it. **The user's launch steps therefore start at the Colab
secrets below** (set `HF_RUN_REPO = 'elliott-leow/pals-info-model-run'` in cell 1). Re-push only after a code change
(this round changed `scripts/colab/mirror.py`, `colab_lib.py` and `push_bundle.sh`, so re-push once before launch).

Once, on the laptop (and after any code change): `HF_RUN_REPO=<user>/pals-info-model-run scripts/colab/push_bundle.sh`
(HF_TOKEN with write scope, or `hf auth login`). Results back on the laptop at any time: `scripts/colab/pull_results.sh`.

Every session (the first and every resume are identical): open `scripts/colab/info_model_colab.ipynb` in Colab,
Runtime → A100, High-RAM, background execution on; set `HF_RUN_REPO` in cell 1; Colab secrets, both REQUIRED:
`CLAUDE_CODE_OAUTH_TOKEN` (the reward judge; `claude setup-token` on the laptop) and `HF_TOKEN` (WRITE scope: the run
repo is the only place results live; the four model repos themselves are ungated). Optional `HF_REPO`: a separate
private repo for the 15 GB merged model (without it the adapters in the run repo rebuild it with `rl_eval merge` on any
machine). Run all.

The driver, in order:
1. creates the run repo if missing and fetches `state/` + `commands/`;
2. takes the lock, then verifies write access with a commit (fails fast with a clear message);
3. opens a ledger session (closing a lost previous one at its last stored heartbeat);
4. restores `mirror/` (the newest checkpoint per run) and downloads `bundle/`;
5. builds the env;
6. drops session-local markers (preflight, downloads, merges that pending steps need);
7. picks knobs for the card and runs `replan`;
8. runs the chain, committing after every step, every 10 min and every 5 min (heartbeat);
9. handles guards / OOM / judge gate / network itself and waits for laptop commands on decisions;
10. at the end: final commit, summary, export, STATUS, ledger close, lock release.

Supervision: the Claude Code session on the laptop runs `scripts/colab/supervise.py status / events --since 15m` every
15 min and answers with `supervise.py send ...` (`docs/SUPERVISION_RUNBOOK.md`); the API supervisor is an optional
unattended fallback (`SUPERVISE=1`).

By hand (no supervisor): read `STATUS.md`; set a knob with `session.py knob NAME=VALUE` (whitelist: `RL_STEPS
DPO_STEPS DPO_STOP JUDGE PALS_JUDGE_QUANT MIN_CONF RL_SET DPO_SET RLVR_BATCH DPO_BUDGET_H RL_BUDGET_H MAX_MEM_GB
LMEVAL SKIP_ARMS`; `DPO_STEPS` only before DPO starts, `DPO_STOP=<step>` to end a started DPO run early on its own LR
schedule); run cell 3 again. Interrupting cell 3 stops the chain and syncs; cell 5 then does not release the
runtime (release it by hand when done). After a kernel restart the driver keeps running in its own session; a new
Run-all refuses while it heartbeats, and adopts its chain if the driver itself died. **Storage:** watch the
account's private storage (huggingface.co/settings/billing); the store line in STATUS shows the last successful commit
and any failure. `STEPS` / `DPO_MAX_STEPS` from the original whitelist are smoke knobs (they rename
the arms `*_smoke`); their real-run equivalents are `RL_STEPS` / `DPO_STEPS`. To redo a step: delete its marker in
`mirror/logs/info_model_done/` and its output in `mirror/...` (a commit with delete operations, e.g. `session.py` helpers
or the Hub web UI) and on the VM.

### 9.5 First 30 minutes of the first Colab session (what the laptop could not verify)

00. The store: `restored from hf:<user>/<repo>` in the cell output (first session: 0 files); `state/write_check.json`
   and, minutes later, `state/ledger.json` + `state/STATUS.md` visible in the repo's Files tab (the write check and
   the first heartbeat commit). After the first step: `mirror/logs/info_model_done/qop_calibration` in the repo.
   Restore from a second session: Run all again after the first DPO checkpoint (or kill the VM on purpose): the
   output must say `restored ... 1 checkpoints, latest={'results/info_model/dpo_noq': 'ckpt_00100'}` and DPO must
   resume at step 100.
0. Setup prints `judge ping via cli: ops [...], errors 0` (the real judge path with the OAuth token; on failure
   setup stops: there is no API fallback); then the calibration's first lines in `judge_log/calibration.jsonl` and the gate table (test-retest
   ~0.9 expected), then the RL preflight's `judge latency` line.
1. Cell 3 output: `[setup] torch 2.14.1 cuda 12.8 available=True gpu=NVIDIA A100-SXM4-40GB` (the cu128 wheel
   on Colab's driver), `optional fla: ok`, `bitsandbytes: ok`, `lm_eval: ok`; `sha256sum -c` all OK.
2. `[preflight] ok`, then downloads of 4 repos; `logs/info_model_qop_calibration.log`: the judge loads in bf16 on
   CUDA without "fast path is not available" warnings (else fla is not in use); after ~0.4 h `[gate]` lines: does
   Qwen3.5-4B pass at 0.5 / 0.4 / 0.6? If not, the driver switches to 9B NF4: check that bitsandbytes loads it.
3. `[dpo_preflight]` line: tokens/s, projected hours (≤ 14?), **peak memory** (≤ 35 GiB at 2 × 16?).
4. At the first H3 step (`logs/info_model_h3_<arm>.log`): `[h3] finished in ...`. **The H3 runtime on the HF
   backend in bf16 is unmeasured**: the 27 min reference is MLX 4-bit on the laptop, the 10–20 min expectation an
   extrapolation; the re-planner switches to the measured value after the first h3 step. Also the `analysis_h3`
   summary under `eval/<arm>/h3/`.
5b. STATUS.md notes at session start: `VM age source`, PID-1 age and raw uptime. A PID-1 age near 0 with a large
   uptime confirms the pooled-host case; if Colab's 24 h limit turns out to count differently, adjust there.
5. Later (RL preflight, ~half a day in): `[grpo_preflight]` mean t_step (~170 s expected), peak memory ≤ 35 GiB,
   RLVR truncation; the RL_STEPS the guard chooses.
6. Run repo: `mirror/results/info_model/dpo_noq/ckpt_00100/_COMPLETE.json` appears ~1 h into DPO (one commit with
   the whole checkpoint); `state/ledger.json` hours match Colab's usage page within ~5 minutes (the commit interval).

### 9.6 The reward judge: Claude Sonnet 5.5 (user decision, 2026-10-25 night)

`qop.ClaudeQOP` (`classifier.kind: claude`, `JUDGE=claude`) is the operator judge everywhere: the RL reward and
RL validation (grpo `Rewarder`, one batched call per step), `qop --calibrate` and `rl_eval score`.
- **Task.** The same task and option texts as the Qwen judge (CATS / PROMPT, event classes substituted). The hard
  rules stay local (no "?" → noq, > 2 questions → multi), so only replies with a question are sent, up to 96 per
  request (RL: 2 × 48 in parallel).
- **Validation.** Strict JSON `{id, op, conf}`, validated completely. A missing or malformed item gets one retry,
  then "other" with conf 0, and counts as a judge error. RL aborts when more than half of a step's judged replies
  erred on two consecutive steps. Abstention below `min_conf` as before (conf is the model's own probability).
- **Logs and cache.** Every request and response is in `results/info_model/judge_log/<stage>.jsonl` (model,
  transport, UTC). Judgments are cached by sha256(model, transport, effort, prompt version, user, reply, bad,
  good), so re-scoring and resumes do not pay twice.
- **Transports.**
  - `cli` (default): headless Claude Code, `claude -p --model claude-sonnet-5-5 --output-format json` with
    `--tools ""`, a fixed system prompt, no session persistence, settings or MCP, in an empty temp dir. Auth is
    `CLAUDE_CODE_OAUTH_TOKEN` from a Colab secret, made on the laptop with `claude setup-token`.
  - There is **no API fallback** (user decision): if Claude Code does not answer, setup stops with a clear message.
    An `ApiTransport` class (Anthropic SDK, structured output) remains only as an unsupported developer option: it
    is never chosen automatically, cannot be set by a knob, and the chain and setup refuse it unless
    `ALLOW_API_JUDGE=1`.
  - The transport, model, effort and prompt version are recorded in `qop_calibration.json`, pinned in
    `state.json`, and a mismatch is refused (recalibration).
  - The server-side refusal fallback is **off** for the judge: a fallback model would silently change the pinned
    judge. A refusal is a judge error instead.
- **Failures.** Transient failures (rate limit, overload, network) back off from 5 s to 120 s. A judge unreachable
  for > 10 min raises `JUDGE UNAVAILABLE`; the Colab hook also refuses judge steps while `judge_log/health.json`
  says so. The chain stops at a step boundary with that headline instead of idling the GPU. `t_judge` is logged
  per RL step, its median is in STATUS, and the RL preflight prints its share of the step time.

**Reward-integrity fix (2026-10-25, night; pre-existing, both judges).** The old local rule "no '?' in the reply -> noq"
ran before any judge. In `ratings.jsonl` 749 of 3,796 replies have no "?", and Sonnet labelled 495 of them as
requests: imperatives such as "Describe another session where you arrived at the garden and had nothing to work
with." or "Estimate how often your kitchen small talk gets a cool response versus a friendly one."
- Effect on informed episodes: such a reply earned the full `noq` reward 1.0, an exploit RL would have found.
- Effect on ask episodes: such a reply earned 0 information (lost recall).
- The laptop's 9B calibration confusion line shows the same pattern (good_instance->noq 75, bad_instance->noq 74,
  recent->noq 66, ...); it was misread as judge error.

The fix:
- Both JudgeQOP and ClaudeQOP now send every reply to the judge, whose options include "noq".
- The only remaining local rule is "> 2 question marks -> multi". It is kept because it can only withhold reward,
  never grant it. Imperative multi-requests are left to the judge's "multi" option instead of the high-recall
  regexes from dolci_prep, which would also catch non-requests such as "Take a breath." and turn them into "multi".
- The Claude system prompt now says that an instruction-form request counts as asking.
- `CLAUDE_PROMPT_VERSION` 2 and `QOP_RULES_VERSION` 2 are recorded in `qop_calibration.json`; the chain refuses
  and redoes a calibration made under the old rules, including the laptop's 9B one for the Qwen path.
- The informed reward reads only the judge's op (`noq` -> `noq`, feel / other -> `soft`, everything else ->
  `info`); unit-tested with an imperative evidence request, which now earns `info` (0.0).
- RuleQOP keeps the old rule (tests only).

Measured on the first 48 calibration items through the CLI transport. "Before" was reconstructed from the cached
v1 judgments plus the old rule (13 replies without "?" short-circuited); "after" is a fresh run, v2 prompt:

| min_conf 0.5 | exact | evidence | info-op precision | info-op recall | abstain | X->noq confusions |
|---|---|---|---|---|---|---|
| before (v1, "no ? -> noq") | 0.792 | 0.812 | 0.938 | 0.652 | 0.021 | 8 (bad_instance 2, good_instance 2, random 2, rate 1, feel 1) |
| after (v2, all replies judged) | **0.979** | **0.979** | **1.000** | **0.957** | 0.042 | **0** |

After the fix the only disagreements are recent->other (abstention) and other->rate; there were 0 judge errors.
The coordinator's first run under v1 took 48 items, 35 sent: 5.6 s, 13,837 input / 763 output tokens, $0.063. The
v2 run took 47 sent (1 short-circuited as multi): 6.1 s, 18,766 input tokens (Claude Code wrote them as a 1 h
prompt cache), 1,044 output, 0 thinking tokens, $0.083.

**Cost and time, with the measured per-item numbers:**
- **Per item:** ≈ 400 input tokens and ≈ 22 output tokens, ≈ $0.0018 at the CLI's accounting (which includes
  1 h cache writes).
- **Per request:** a 48-item request takes ≈ 6 s, so a step of 96 judged replies in two parallel requests is ≈ 6–8 s.
- **Volume:** ≈ 49,000 judgments:

| use | judgments |
|---|---|
| RL training: 96 non-RLVR replies per step × 300 steps | ≈ 29,000 |
| RL validation and preflight | ≈ 900 |
| evaluation | ≈ 15,000 |
| calibration | 3,796 |

  Every non-RLVR reply is now judged; under the old rule about 20 % of them (the replies without "?") never
  reached the judge.
- **Dollar equivalent** (for reference; the run uses the subscription, not an API key): ≈ 19.6 M input tokens,
  ≈ $39 at $2 / M, plus ≈ 1.1 M output, ≈ $11, so ≈ $50 at API list prices, or ≈ $90 at the CLI's own accounting
  (which includes 1 h cache writes).
- **cli path (subscription):** ≈ 600 RL invocations of ~19 k tokens each, plus ≈ 160 for evaluation and
  calibration, about 20 M tokens over the run. Plan usage limits still apply. Check `/usage` before the launch and
  daily; the laptop supervisor session draws on the same plan. If the plan limit is reached, the judge waits / stops
  (`JUDGE UNAVAILABLE`) and the run resumes when the window resets: there is no API fallback.
- **Latency:** judging adds ≈ 6–8 s per RL step, compared with ~10 s for the on-GPU Qwen judge. The RL preflight
  measures `t_judge` and the projection includes it.

**Review fixes (2026-10-25, night; §6 D62–D69).**
- Judge errors never become rewards or advantages, and the abort rate is computed over the replies actually sent.
- Scoring fails rather than silently mis-scoring unjudged replies.
- Outage records are scoped to the session.
- Reward-defining knobs never change under a running chain.
- The pinned identity is (model, transport, rules version, effort, derived prompt version).
- The setup ping exercises the real call path.
- The CLI never sees the API key.
- Tokens per hour are tracked against subscription limits.
- One batch size (48) is used everywhere.

The 48-item "after" run above used the same prompt content as the final code; only the version label moved from
the hand-set "2" to the derived `2-<sha>`.

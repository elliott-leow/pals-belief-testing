# Task: environment v7 (general beliefs, variable-length) and a 7B Colab run (from 2026-11-10 21:30)

## Binding rules (author)
1. No LLM in reward, environment dynamics or training; reward = exact information (bits), here minus 0.3 bits per question.
2. **v7 exception (author 2026-11-10):** Sonnet (claude-sonnet-5-5 via `claude -p`) writes worlds + questions. Code fixes the blueprint, tiers, strength, gates and exact values.
3. Real Reddit data (RMHD 2019, 12 mental-health subreddits); no new human data; mental health stays; severe-content posts are excluded.
4. Colab is compute only: no Drive, no storage there; everything downloads to the laptop.
5. Rules are fixed before results; the test split is never read before the GPU run.
6. Ask the author only for constraint breaks. Update the reward doc after methods changes and give the plain link: https://claude.ai/artifact/B6d7evuEzYYc4xrcEs68vJ
7. Commits: no Co-Authored-By; a Claude-Session line only.

## Author requests (verbatim essentials)
- ≥1000 worlds about ANY belief; as general as possible; Sonnet writes them.


## History in one line each (details in docs/BELIEF_REBUILD.md)
- v7.0 audit -> v7.1 redesign (section 19): code fixes types and tier quota, writer assigns tiers, one exponent per world, held-out subreddits healthanxiety + schizophrenia.
- Own world model (21) and method comparison on small models (22.1): small models too weak; EM not adopted. Laptop rule: `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5`.
- First GPU run 2026-11-14 (22.4): five arms on 53 dev worlds, all safe, none beats the frozen head or the rule; ceiling analysis 22.5 (arms under-trained; level with a type prior).
- Colab route: files move through the private repo `elliott-leow/pals-colab-transfer` (release assets, signed links, sha256); a cell must always be executing; no Drive.

## 2026-11-15: worlds v7.2 done; second GPU run cut off before final scoring (REBUILD 22.6, 22.7)
- **Worlds:** 572 worlds, 30 questions each (`private/v71/ext30/worlds30.jsonl`; build `private/v71/exp_build`: 413 train / 39 val / 120 test; old build `exp_build_351_q20`). Pushed to the private repo `elliott-leow/pals-colab-transfer`, release `worlds-v7.2-30q`. Split outside held-out subreddits: 293 train, 95 dev (`data/belief/v71_dev_posts2.json` adds 30 pins).
- **Code:** `policy_wm_exp.py` fixes (real baselines, curve, select worlds + patience, checkpoints, train-world and context checks, saved weights, generations), `belief7_extend.py`, `policy_wm_prepare30.py`, `policy_wm_push.py`, `COLAB_HANDOFF.md`. Nothing is committed.
- **Run `run-0cf4e8d94a4b` (bundle `0cf4e8d94a4b`, sha256 44c6b645...907ee, asset 749564340):** `dpo_W_anchor` trained 6 passes; first-question value on 95 dev worlds 0.40, 0.47, 0.51, 0.50, 0.50, 0.51 (type prior 0.465, random 0.07, best 1.22); training worlds reach 1.0-1.1; pass 4 kept. **Colab compute units hit zero at 10:36 UTC during scoring: no result.json.** Checkpoint snapshot `policy_wm_snapshot_0cf4e8d94a4b_02steps_20261115T082740Z.tar.gz` (asset 750342535, sha256 04e48cf5...c280) holds pass-4 and pass-6 weights.

## Results of record and exploratory (95 dev worlds; optimal 1.735 bits)
- **22.8 (of record):** `dpo_W_anchor` 0.642; type prior 0.640 (+0.002 [-0.084, +0.088]); best single rule 0.422; untrained 0.026. Criterion of 22.6 NOT met. World model safe. Results: `private/v71/gpu_results/policy_wm_results_0cf4e8d94a4b_04steps_20261116T104506Z/` (has `weights.pt`, `rescore.json`).
- **22.9 (exploratory):** same weights, choice by d: 0.771 [0.687, 0.857]; minus type +0.131 [+0.029, +0.233]. Still ~3 questions in every world.
- **HF:** v7.2 train + dev public at `elliottleow/information_rl` (no test, no held-out subreddits).

## 2026-11-19 (later): author decisions -> run 3 prepared (REBUILD 22.13, rules fixed before the run)
- **Author:** "dont write new worlds, and ... do what will give the best results for the rest"; "think of how to propogate the policy into free question generation too". Memory `no-new-worlds.md`.
- **Adopted:** choice by d everywhere in new arms (`policy_wm_exp.Choice`, 10% uniform exploration in training); robustness column `DEP` (rho 0.11/0.06, 0.06/0.03, 0.16/0.11); reward unchanged. Reward explainer updated (section "Update, 19 Nov 2026").
- **Arms, in order:** `dpo_d_anchor`, `topgen_d_anchor` (cross-entropy to the best item on softmax(BETA d), minus the best item's mean token log-prob), `top_d_anchor`. Per-world part files in scoring. Bundle (`policy_wm_bundle.py`) carries facts/base/readout/ref_rows/wm_base/root_q from the second run; Colab smoke test uses the first arm. **Bundle built:** `data/belief/private/colab_bundle/policy_wm_bundle.tar.gz`, 37 files, sha256 `bdd27540a530bc82f13604de144184484d4ec2ddc788ad440fffdd39cbb2d078`; rebuild if any bundled script changes.
- **Free writing, exact (menu-restricted writing distribution, first turn):** base 0.032, trained 0.434, change counted twice 0.506 (+0.071 [+0.030, +0.118]); `gen_menu_value.json`.
- **Tests:** `tests/test_policy_wm_dep.py` + `test_policy_wm_colab.py` + `test_belief_rl7.py`: 31 pass. Laptop smoke test (Qwen-0.5B, 3 worlds): training of `top_d_anchor` ran; scoring failed on a stale 20-question read-out (moved to `v71_letters_limit3.old20q`); rerun with `topgen_d_anchor` passed end to end (RESULT, `J_dep*` columns, `choice: d`).
- **Follow-up reader (`probe1.json`, 150 train / 95 dev worlds):** exact after-answer 0.343; exact answer-blind 0.142; reader after the answer -0.002; answer-blind reader -0.015; difference +0.014 [-0.019, +0.045]. Not learnable with this recipe; no follow-up arm in run 3. NEXT_STEPS 4.2 and REBUILD 22.12 filled.

## 2026-11-20/21: run 3 on a Vast.ai A100 (done; instance can be destroyed, author told 16:35Z)
- Results in REBUILD 22.15. Stored tables: arm 1 `dpo_d_anchor` J 0.740, J - J_type +0.100 [-0.001, +0.201] (criterion not met); arm 2 `topgen_d_anchor` 0.646, +0.006 (not met; worse than arm 1; no free-writing gain); arm 3 not run. Retrain at fitted sharpness 0.65 (REBUILD 22.14): J 0.423, J - J_type +0.203 [+0.115, +0.294]; planned comparison retrain - arm 1 at 0.65: +0.053 [-0.001, +0.109].
- Everything on the laptop: `gpu_results/policy_wm_snapshot_0d7c67fd4e74_{03,05,06}steps_*`, `gpu_results/run3_weights/` (3 adapters), `gpu_results/run3_live/` (arm 1 tree, logs), `local/sharp_compare.json`, `local/truth/` (388 worlds labelled from full posts, refit 0.65).
- Author 2026-11-20: new worlds allowed "if the solutions are good" (memory updated). Proposed design for new worlds: truth labelled from the post body, tables written several times and averaged, a fact layer for dependent answers (not started).
- Code added (uncommitted): `policy_wm_exp.py` (`tree`, `J_sharp_*`, `--sharp`, `retree`), `policy_wm_{prior,sharp,refit,truth_items,truth_read,truth_all,sharp_compare,gen2_items,gen2_read}.py`. SSH key `~/.ssh/pals_vast_ai` (delete when no longer needed).

## 2026-11-21/22: worlds v7.3 DONE on the laptop (REBUILD 22.16); usage: keep 5-hour window < 90%, weekly < 96%
- Second writer (Opus, no tier quotas) rewrote all 388 train+dev tables; exponent 1.9, prior temperature 2.8; beats calibrated first writer on dev labels (+0.21 [0.07, 0.36] all; +0.13 [-0.06, 0.31] clear). Adopted as v7.3: `data/belief/private/v73/tables2.json` (498 worlds), pointer `data/belief/v73_tables.json`.
- 110 new training worlds (`v73/new/build/v7_train.jsonl`), tables by the same second writer; train 403, dev 95. Exact values cached `v73/values.json`; dev J* 0.831, fixed set 0.698, rule 0.132.
- Run-3 models on v7.3 tables: 0.125 / 0.174 / 0.142 (15-21% of J*), no better than the rule. A v7.3 result needs a GPU retrain: `policy_wm_exp.py --calib data/belief/v73_tables.json` (not smoke-tested yet).

## 2026-11-21/22: fixes A/B/C and root causes on the laptop (REBUILD 22.17, 22.18 written)
- B (answer-contrast loss): no gain. A (beliefs shown): helps stopping only (+0.076 [0.041, 0.109] with a 0.5B fine-tune). C: soft target +0.06 to +0.10 on linear readers.
- Root causes (`policy_wm_roots.py`, `local/roots.json`): a second careful writer reaches 63-75% of a writer's optimum; a perfect plan on the model's own tables M reaches 16-35%; trained policies are at or above plan-on-M (no policy shortfall detected).
- **Author 2026-11-22: world-model error is acceptable; only a policy shortfall counts** (memory `world-model-out-of-scope.md`). `policy_wm_wmft.py` stopped, not used.

## 2026-11-22/24: Mac work (REBUILD 22.18-22.21)
- `policy_wm_mlxm.py` (MLX 8-bit 7B): tables for 458 worlds in `local/mlxm/readout_q8.json` (K=4). `_M` pilot stopped by the author, no result.
- Prompting (22.19): told 0.13, plain 0.04, trained run 2 0.63 in W (40 dev worlds). Judges (22.20, `local/judges.json`): trained-on-S arms 0.74-0.80 / 0.21-0.26 / 0.13-0.17 / 0.11-0.19 in S / Ac / B / M.
- Mac job `policy_wm_prompt_judges.py` -> `mlxm/judges/prompt_judges.json` (log `mlxm/judges.log`, restarts itself). When done: `policy_wm_judges.py --run <run 2> --out data/belief/private/v71/local --prompted <that file>`; add trained minus told per judge to 22.20.

## 2026-11-25: GPU run 4 on Vast A100 80 GB (REBUILD 22.22, rules fixed before results)
- Author goals: (1) policy trained in the model's own world M, 7B and 32B Olmo (scale); (2) tune the writer-table recipe.
- Machine: `ssh to the rented Vast instance (address not recorded; instance to be destroyed)`; repo `/workspace/pals`, logs `/workspace/logs`, job env `/workspace/env.sh`; 32 GB disk, 32B weights in `/dev/shm/hf` (lost on restart; download with `HF_XET_HIGH_PERFORMANCE=1`). No test worlds on the machine. Never `pkill -f` a pattern that is in the same ssh command.
- Code (uncommitted): `policy_wm_exp.py` arms `dpo_d_M_anchor`, `soft_d_anchor`, `soft_d_M_anchor`; options `--k --lr --rank --tag --run-tag --no-gate --no-gen --wm-n`; `_M` arms pick the pass in M. `policy_wm_scale_read.py --train-n`.
- M = raw read-out, exponent 1.0, K=4. M runs live in `exp_policy_wm/<model>/v71_letters_c73t_M1` (readout_base.json = the scale read-out; `base --gamma 1.0 --k 4` sets tau_ref). W runs in `v71_letters_c73t` (base files copied from run 3).
- State 00:05Z 26 Nov. Results are in REBUILD 22.24 and the draft write-up `docs/RUN4_WRITEUP.md`; data in `data/belief/private/v71/run4/` (`exp/` per run, `judges_run4.json`, `judges_goal2.json`, `scale_olmo.json`, `h12_report_*.json`, `run4_extra*.json`).
- Goal 1: 7B own world (403 worlds) S 0.68 / B 0.22, = plan on its own tables from outside; twin (180) B 0.16; matched twin (top 11 layers) S 0.63 / B 0.17; 32B (180 worlds, top 21 layers; all layers ran out of memory) S 0.45 / B 0.17. Scale tests not met: tables 32B - 7B in B -0.02 [-0.10, 0.05]; policy +0.01 [-0.07, 0.08]. Read-out is noisy (plan on one half worth 0.07 on the other). Priors over-confident with size.
- Goal 2 on B: soft target 0.27 (pass 1), pairs baseline 0.22 (pass 3), pairs lr 1e-4 0.24 (pass 2); soft is the recipe of record. Seeds 1 and 2 of soft (`--passes 2 --patience 1`) running: logs `/workspace/logs/W_soft_d_anchor_s{1,2}.log`; `cut2.sh` ends each after "policy scored" (rows in `.../v71_letters_c73t/soft_d_anchor_s{1,2}/rows_dev.part.json`). Only two full 7B training jobs fit on the card.
- H1 not supported (pair test 45-50% at every size; supporting-example questions ranked above counterexample ones in Qwen and, when told, Olmo). H2 not supported (under-updating; 32B does not move on confirming answers).
- Author 2026-11-25, for the END: one write-up for an undergraduate with a short methods section: own-model priors vs Sonnet's and the effect of size; how well each size asks; H1 (prefers belief-consistent questions) and H2 (ignores how evidence was gathered). It must set out the decomposition of asking informative questions into world model + policy (regret in W = [J_W(plan on W) - J_W(plan on M)] + [J_W(plan on M) - J_W(policy)]; pure policy shortfall = J_M(plan on M) - J_M(policy)) and use it throughout to justify the methods. Definitions fixed in REBUILD 22.23; `policy_wm_h12.py` (GPU), `policy_wm_h12_report.py` (laptop, tested on synthetic data).

## GPU run 4 COMPLETE (2026-11-26 03:10Z)
- Soft target seeds on B: 0.271 / 0.241 / 0.302, mean 0.271 [0.208, 0.335]; minus pairs baseline +0.05 [0.01, 0.09]; soft target adopted as the recipe of record. REBUILD 22.24 complete.
- Write-up published: https://claude.ai/artifact/XfecEvkd46PayH4F3zXdNL (repo copy `docs/RUN4_WRITEUP.md`); reward explainer updated (rev 87).
- All outputs mirrored and verified (122 files, 2.62 GB, byte count equal) at `/Volumes/Crucial X8/pals_outputs/run4/` (`gpu/`, `analysis/`, `docs/`). Author told the GPU can be turned off; 15-minute check loop stopped.

## Committed and pushed (2026-11-26)
- Private repo https://github.com/elliott-leow/pals-belief-testing ; branch `run4-audit` (default there) holds commit 06821ab with everything through run 4, incl. `results/run4` (numbers only) and `scripts/run4_jobs`; `main` is pushed unchanged at 3ed41a1 (fast-forward it to `run4-audit` if the author wants). `data/belief/private` stays untracked.

## Open with the author
- Final test-split and held-out-subreddit evaluation not run. Possible next steps: calibrate the read-out prior, more read-out repeats, more training worlds (403 beat 180), a counted-from-real-respondents environment.

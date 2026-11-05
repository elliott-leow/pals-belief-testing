# GPU runbook: belief-testing experiments on environment v5.1

These are the steps Claude runs once the author provides an SSH host. They follow `docs/BELIEF_EVAL_PROTOCOL.md` (amendments 2-3).

## 1. Machine
- **GPU:** one A100 80 GB or H100 80 GB.
- **Host:** 16+ CPU cores, 64 GB RAM, 150 GB persistent disk.
- **System:** Ubuntu 22.04 with a CUDA 12 driver.
- **Network:** outbound internet, for Hugging Face downloads.

## 2. Setup (about 30 min)
```
git clone <repo> && cd social_acc_test        # or rsync the working tree
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-a100.txt && pip install -e . --no-deps
rsync -a <laptop>:data/belief/private/ data/belief/private/   # texts, salt, datasets (author-approved copy)
sha256sum -c data/belief/FREEZE_v5_1.sha256                    # code matches the frozen version
huggingface-cli download allenai/Olmo-3-7B-Instruct            # about 15 GB
```

## 3. Smoke test on the GPU (about 10 min), before any real run
```
pytest -q tests/test_belief_world5.py tests/test_belief_rl.py
python scripts/prelim/belief_rl_train.py --model <OLMo path> --arm A --out runs/smoke_A --max-episodes 8 --ckpt-every 8 --smoke
python scripts/prelim/belief_rl_train.py --model <OLMo path> --arm belief --out runs/smoke_bel --max-episodes 8 --ckpt-every 8 --smoke
```

Check two things:
- the seconds per episode (expected about 2-6 s for arm A on an A100);
- that `test_results.json` is written.

Then fix the run order below from the measured speed.

## 4. The single-run plan (protocol amendment 5)
```
M=allenai/Olmo-3-7B-Instruct
python scripts/prelim/belief_rl_train.py --model $M --arm A --seed 0 --out runs/A_s0 --cand-chunk 8 --max-hours <H_A>
python scripts/prelim/belief_rl_train.py --model $M --arm B --seed 0 --out runs/B_s0 --cand-chunk 8 --max-hours <H_B>
```

**Set the hours from the §3 smoke test's measured seconds per episode.** The projection from exact token counts is:
- Arm A: 2-4 s/episode on an A100 (4-8 h for 7,100 episodes; about 2 h on an H100);
- Arm B: 0.4-0.7 s/episode (about 1 h).

**Memory:** about 20 GB at most with chunking.
- GPU: watch `live_mb` and `pool_mb` in each `ep` line. Live memory should stay flat; it did on the laptop (570-596 MB for 200 episodes).
- The trainer sets `expandable_segments` for the CUDA pool and empties it after each checkpoint.
- Host RAM: `--enc-cache` defaults to 300,000 states on CUDA. That keeps the frozen-base scores of all 255k training states, about 5.3 GB, so later passes skip the base-model pass for states already seen.

**Evaluation time comes on top of `--max-hours`:**
- each checkpoint scores 220 validation worlds;
- the final test covers 1,950 worlds, about 1-2 h (estimate).

Time both on the §3 smoke run.

**After the time limit:** training stops cleanly, the final weights are scored on validation, and the best checkpoint is tested once.

**Results:** `runs/*/test_results.json`, whose `criteria` entry gives pass or fail for criteria (a)-(d) with intervals.

The extra arms, if budget ever allows: B seeds 1-2, belief, A_belief, A_contrast.

## 5. What gets reported
The protocol's §5 criteria (a)-(d), per arm, with cluster-bootstrap intervals:
- η;
- η_adapt;
- diagnostic regret against the fixed follow-up and against greedy;
- the unseen-problem subset;
- H1/H3 slopes and asymmetries, for the model and π_ref;
- H2 total variation against the Method B target;
- exploratory robustness sets.

Belief arms also report belief KL.

## 6. Local evidence that the pipeline works (laptop, Qwen2.5-0.5B, fp32 on Apple MPS)
See docs/BELIEF_REBUILD.md §17 for the small local training runs and their results.

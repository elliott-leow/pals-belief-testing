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

## 4. Runs (protocol arms; seeds 0, 1, 2 for A and B)
```
for s in 0 1 2; do python scripts/prelim/belief_rl_train.py --model <OLMo> --arm A --seed $s --out runs/A_s$s; done
for s in 0 1 2; do python scripts/prelim/belief_rl_train.py --model <OLMo> --arm B --seed $s --out runs/B_s$s; done
python scripts/prelim/belief_rl_train.py --model <OLMo> --arm belief     --seed 0 --out runs/belief_s0
python scripts/prelim/belief_rl_train.py --model <OLMo> --arm A_belief   --seed 0 --out runs/Abelief_s0
python scripts/prelim/belief_rl_train.py --model <OLMo> --arm A_contrast --seed 0 --out runs/Acontrast_s0
```
Each run writes:
- `meta.json`;
- `checkpoints.jsonl` (validation only);
- `best/` (LoRA, heads and τ_ref);
- `test_results.json`, the single test evaluation.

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

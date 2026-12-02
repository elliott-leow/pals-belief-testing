#!/bin/bash
# Laptop check of every stance script of run 5 on a tiny model (CPU): plumbing only, the text is meaningless.
cd "$(dirname "$0")/../.." || exit 1
S=data/belief/private/v71/run5/smoke/stance; M=Qwen/Qwen2.5-0.5B-Instruct; export PYTHONPATH=src HF_HUB_OFFLINE=1; P=.venv/bin/python
C="--backend hf --device cpu --model $M --out $S --bs 4"
$P scripts/prelim/stance_why.py gen $C --limit 6 2>&1 | tail -1
$P scripts/prelim/stance_tier2.py gen $C --limit 5 2>&1 | tail -1
$P scripts/prelim/stance_real.py gen $C --limit 2 2>&1 | tail -1
for i in 1 2 3 4; do $P scripts/prelim/stance_loop.py listener $C --limit 3 2>&1 | tail -1; $P scripts/prelim/stance_loop.py person $C --sim $M 2>&1 | tail -1; done
$P scripts/prelim/stance_loop.py listener $C --limit 3 2>&1 | tail -1

#!/bin/bash
# GPU run 6, in order, on one 80 GB card (docs/BELIEF_REBUILD.md 22.42-22.44). Jobs run one after another (7B scoring
# uses three streams; two 7B jobs at once could exceed the card during scoring). Each job continues where it stopped.
# Before: cp scripts/run6_jobs/env.sh /workspace/env.sh; data/belief/private uploaded (worlds, v7.3 tables, run4/scale
# read-outs, run4/dev40_posts.json, run4/dev55_posts.json, the run-4 M1 folder's base.json and readout_base.json).
source /workspace/env.sh; export PALS_SHM_32B=1; L=/workspace/logs; mkdir -p $L
for M in $M7 $Q7 $Q14 allenai/Olmo-3-7B-Instruct-SFT allenai/Olmo-3-7B-Instruct-DPO; do
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$M')" >> $L/dl.log 2>&1 || { echo "DOWNLOAD FAILED $M" >> $L/queue.log; exit 1; }
done
HF_HOME=/dev/shm/hf python -c "from huggingface_hub import snapshot_download; snapshot_download('$M32')" >> $L/dl.log 2>&1 || { echo "DOWNLOAD FAILED $M32" >> $L/queue.log; exit 1; }
q() { echo "START $* $(date -u)" >> $L/queue.log; bash "$@"; echo "END $1 exit $? $(date -u)" >> $L/queue.log; }
q scripts/run6_jobs/lam050.sh                                            # 22.42 + amendment: Olmo 7B at 0.05
q scripts/run6_jobs/untrained.sh $M7 $D40 3                              # 22.44: Olmo 7B untrained trees, bf16
q scripts/run6_jobs/untrained.sh $M7 $D55 3
q scripts/run6_jobs/own050.sh $Q7 extend 4 3                             # 22.44: Qwen 2.5 7B
q scripts/run6_jobs/own050.sh $Q14 extend 4 2                            # 22.44: Qwen 2.5 14B
q scripts/run6_jobs/chain.sh                                             # 22.43: Olmo 7B SFT and DPO stages
q scripts/run6_jobs/own050.sh $M32 data/belief/private/v71/run4/scale/Olmo-3.1-32B-Instruct/readout.json 2 1 --cand-chunk 4 --ctx-n 0 --train-eval-n 4 --wm-n 12 --lora-top 21   # 22.44: 32B, alone
echo "QUEUE DONE $(date -u)" >> $L/queue.log

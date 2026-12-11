#!/bin/bash
# REBUILD 22.43: Olmo 3 7B's post-training stages, evaluation only (nothing is trained). For Instruct-SFT and
# Instruct-DPO: the fact check and letters read-out of their own prior and answer tables (K=4; 95 development worlds
# + run 4's 30 fitting worlds), then their first-question preference (root only). Instruct comes from run 4.
# Analysis on the laptop: scripts/prelim/chain_cpu.py.
source ${PALS_ROOT:-/workspace}/pals/scripts/run6_jobs/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$PALS_ROOT/logs/chain; mkdir -p $LOG; R=data/belief/private/v71/run6
for M in allenai/Olmo-3-7B-Instruct-SFT allenai/Olmo-3-7B-Instruct-DPO; do
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$M', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.py','*.jinja','tokenizer*'])" >> $LOG/download.log 2>&1 || { echo "DOWNLOAD FAILED $M" >> $LOG/chain.log; exit 1; }
done
export HF_HUB_OFFLINE=1
for M in allenai/Olmo-3-7B-Instruct-SFT allenai/Olmo-3-7B-Instruct-DPO; do
  N=$(basename $M)
  [ -f $R/scale/$N/timing.json ] || python scripts/prelim/policy_wm_scale_read.py --model $M --device cuda --out $R/scale --k 4 >> $LOG/read_$N.log 2>&1 || { echo "READ FAILED $N" >> $LOG/chain.log; exit 1; }
  python scripts/prelim/policy_wm_h12.py --model $M --device cuda --out $R/h12 --root-only >> $LOG/root_$N.log 2>&1 || { echo "ROOT FAILED $N" >> $LOG/chain.log; exit 1; }
  echo "STAGE DONE $N $(date -u)" >> $LOG/chain.log
done
echo "CHAIN DONE $(date -u)" >> $LOG/chain.log

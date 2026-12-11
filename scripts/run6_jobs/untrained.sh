#!/bin/bash
# REBUILD 22.44: the untrained LLM's trees in bf16 (plain and told), for one model, on a list of development worlds,
# in parallel streams. The trees do not depend on the price; rows carry values at 0.05 (the 0.3 values come from the
# trees on the laptop).   usage: untrained.sh MODEL POSTS_JSON STREAMS
source ${PALS_ROOT:-/workspace}/pals/scripts/run6_jobs/env.sh; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PALS_LAM=0.05
MODEL=$1; POSTS=$2; S=$3; N=$(basename $MODEL); LOG=$PALS_ROOT/logs/untrained; mkdir -p $LOG
[ "$MODEL" = "$M32" ] && [ -n "${PALS_SHM_32B:-}" ] && export HF_HOME=/dev/shm/hf
U=data/belief/private/v71/run6/untrained/$N/untrained_lam050_$(basename $POSTS .json)_shard   # _meta.json is written last
for pass in 1 2; do   # pass 2 reruns only a stream that died (finished shards are skipped)
for k in $(seq 0 $((S - 1))); do
  [ -f ${U}${k}of${S}_meta.json ] || python scripts/prelim/policy_wm_untrained.py --model $MODEL --posts $POSTS --shard $k/$S >> $LOG/${N}_$(basename $POSTS .json)_$k.log 2>&1 &
done; wait; done
echo "UNTRAINED $N $(basename $POSTS) DONE $(date -u)" >> $LOG/done.log

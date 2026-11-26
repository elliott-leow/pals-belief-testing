# usage: w.sh ARM TAG [extra options]   one writer-table (v7.3) training run of the 7B; restarts continue from the last finished pass
source /workspace/env.sh; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARM=$1; TAG=$2; shift 2
for i in 1 2 3; do
  $X train --arm $ARM --tag "$TAG" --model $M7 $C --passes 4 --accum 4 --no-gen "$@" >> /workspace/logs/W_$ARM$TAG.log 2>&1 && break
  echo "RESTART $i $(date -u)" >> /workspace/logs/W_$ARM$TAG.log; sleep 20
done

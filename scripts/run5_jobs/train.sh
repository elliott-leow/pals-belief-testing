# usage: train.sh ARM TAG [more options]   one 7B training run on the tables of record (v7.3); restarts continue from the last finished pass
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
ARM=$1; TAG=$2; shift 2
case "$*" in *--hint*) while pgrep -f "run5_jobs/(variants|stance|guess|bridge)" > /dev/null; do sleep 30; done;; esac      # a hint arm needs 46-49 GB: it waits for any stance job to leave the card
for i in 1 2 3; do
  $X train --arm $ARM --tag "$TAG" --model $M7 $C --passes 2 --patience 1 --accum 4 --no-gen --no-facts --no-ref "$@" >> $LOG/W_$ARM$TAG.log 2>&1 && break
  echo "RESTART $i $(date -u)" >> $LOG/W_$ARM$TAG.log; sleep 20
done

#!/bin/bash
# REBUILD 22.44: one model trained in its own world at 0.05 bits a question (run 4's dpo_d_M_anchor, 180 training
# worlds), scored on the 40 worlds (with --ablind and the opening hidden), then its untrained trees on the same 40.
#   usage: own050.sh MODEL READOUT_JSON PASSES STREAMS [extra train options]
# READOUT_JSON: the model's own tables for the 95 development + 180 training worlds (275). For a Qwen model, pass
# "extend": the scale-test read-out (125 worlds, run4/scale) is copied and extended to 275 first.
# Never copies values_sharp.json or root_q*.json (values at 0.3).
source ${PALS_ROOT:-/workspace}/pals/scripts/run6_jobs/env.sh; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PALS_LAM=0.05
MODEL=$1; RD=$2; PASSES=$3; S=$4; shift 4
[ "$MODEL" = "$M32" ] && [ -n "${PALS_SHM_32B:-}" ] && export HF_HOME=/dev/shm/hf
N=$(basename $MODEL); LOG=$PALS_ROOT/logs/own050_$N; mkdir -p $LOG
if [ "$RD" = "extend" ]; then
  E=data/belief/private/v71/run6/scale/$N; mkdir -p $E
  if [ ! -f $E/readout.json ] || [ "$(python -c "import json;print(len(json.load(open('$E/readout.json'))))")" -lt 275 ]; then
    [ -f $E/readout.part.json ] || cp data/belief/private/v71/run4/scale/$N/readout.json $E/readout.part.json
    [ -f $E/facts.json ] || cp data/belief/private/v71/run4/scale/$N/facts.json $E/facts.json
    python scripts/prelim/policy_wm_scale_read.py --model $MODEL --device cuda --out data/belief/private/v71/run6/scale --k 4 --train-n 180 >> $LOG/read.log 2>&1 || { echo "READ FAILED" >> $LOG/own.log; exit 1; }
  fi
  RD=$E/readout.json
fi
O=data/belief/private/v71/exp_policy_wm/$N/v71_letters_c73t_M1n180_lam050; mkdir -p $O
if [ ! -f $O/base.json ]; then
  [ -f $O/readout_base.json ] || cp $RD $O/readout_base.part.json
  $X base --model $MODEL $C --run-tag _M1n180 --gamma 1.0 --k 4 --base-fast >> $LOG/own.log 2>&1 || { echo "BASE FAILED" >> $LOG/own.log; exit 1; }
fi
if [ ! -f $O/dpo_d_M_anchor/result.json ]; then
  for i in 1 2 3; do
    $X train --arm dpo_d_M_anchor --model $MODEL $C --run-tag _M1n180 --no-gate --k 4 --passes $PASSES --accum 4 --no-gen --no-facts --no-ref --skip-eval "$@" >> $LOG/own.log 2>&1 && break
    echo "RESTART $i $(date -u)" >> $LOG/own.log; sleep 20
  done
fi
[ -f $O/dpo_d_M_anchor/result.json ] || { echo "TRAINING FAILED $(date -u)" >> $LOG/own.log; exit 1; }
SC="python scripts/prelim/policy_wm_final.py --model $MODEL --run v71_letters_c73t_M1n180_lam050 --arm dpo_d_M_anchor --split dev --ablind --cand-chunk 4"
F=$O/dpo_d_M_anchor/final_dev_posts$(basename $D40 .json)_shard   # a stream already scored is not scored again after a restart
for k in $(seq 0 $((S - 1))); do [ -f ${F}${k}of$S.json ] || $SC --posts $D40 --shard $k/$S >> $LOG/score40_$k.log 2>&1 & done; wait
echo "SCORED 40 $(date -u)" >> $LOG/own.log
bash scripts/run6_jobs/untrained.sh $MODEL $D40 $S
echo "OWN050 $N DONE $(date -u)" >> $LOG/own.log

#!/bin/bash
# REBUILD 22.42: Olmo 3 7B trained in its own world at 0.05 bits a question (recipe of run 4's dpo_d_M_anchor), then
# exact scoring under the tables of record on the development worlds in three parallel streams: the 40 worlds that
# have the untrained LLM's trees first (the tests of 22.42 and its amendment; with --ablind and the opening hidden),
# then the other 55.
# Needs on the instance: data/belief/private (worlds, v7.3 tables, run4/dev40_posts.json, run4/dev55_posts.json) and,
# from the run-4 M1 folder, ONLY base.json and readout_base.json (they do not depend on the price).
# Never copy values_sharp.json, root_q.json or root_q_M.json into the new folder: they hold values at 0.3.
source ${PALS_ROOT:-/workspace}/pals/scripts/run6_jobs/env.sh; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PALS_LAM=0.05
MODEL=${LAM_MODEL:-$M7}; PASSES=${LAM_PASSES:-4}; ST=${LAM_STREAMS:-3}   # defaults = the design; overrides only for the smoke test
E=data/belief/private/v71/exp_policy_wm/$(basename $MODEL); M1=$E/v71_letters_c73t_M1; O=$E/v71_letters_c73t_M1_lam050
LOG=$PALS_ROOT/logs/lam050_$(basename $MODEL); mkdir -p $O $LOG
for f in base.json readout_base.json; do [ -f $O/$f ] || { cp $M1/$f $O/$f.tmp && mv $O/$f.tmp $O/$f; } || { echo "MISSING $M1/$f" >> $LOG/train.log; exit 1; }; done   # copy then rename
if [ ! -f $O/dpo_d_M_anchor/result.json ]; then
  for i in 1 2 3; do                                  # restarts continue from the trainer's checkpoint
    PALS_POOL=$TPOOL $X train --arm dpo_d_M_anchor --model $MODEL $C --run-tag _M1 --no-gate --k 4 --passes $PASSES --accum 4 --no-gen --no-facts --no-ref --skip-eval >> $LOG/train.log 2>&1 && break
    echo "RESTART $i $(date -u)" >> $LOG/train.log; sleep 20
  done
fi
[ -f $O/dpo_d_M_anchor/result.json ] || { echo "TRAINING FAILED $(date -u)" >> $LOG/train.log; exit 1; }
S="python scripts/prelim/policy_wm_final.py --model $MODEL --run v71_letters_c73t_M1_lam050 --arm dpo_d_M_anchor --split dev --cand-chunk 4"
F=$O/dpo_d_M_anchor/final_dev_posts                    # a stream already scored is not scored again after a restart
for pass in 1 2; do for k in $(seq 0 $((ST - 1))); do [ -f ${F}$(basename $D40 .json)_shard${k}of$ST.json ] || $S --ablind --posts $D40 --shard $k/$ST >> $LOG/score40_$k.log 2>&1 & done; wait; done   # pass 2: a stream that died, once more   # 22.42 amendment: answer-blind and opening hidden on the 40
echo "SCORED 40 $(date -u)" >> $LOG/train.log
for pass in 1 2; do for k in $(seq 0 $((ST - 1))); do [ -f ${F}$(basename $D55 .json)_shard${k}of$ST.json ] || $S --no-noctx --posts $D55 --shard $k/$ST >> $LOG/score55_$k.log 2>&1 & done; wait; done
echo "LAM050 DONE $(date -u)" >> $LOG/train.log

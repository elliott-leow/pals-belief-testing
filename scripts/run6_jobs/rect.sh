#!/bin/bash
# REBUILD 22.48: the steps of the rectangular design (every LLM, every policy, every evaluation). One call = one step.
# Every step skips what is finished and continues what was stopped, so a task can be run again after a restart.
#   rect.sh train     MODEL RUNTAG LAM SEED PASSES SRC [train options]   dpo_d_M_anchor (seed 0) or dpo_d_M_anchor_s<SEED>;
#                     SRC: a run folder to copy base.json and readout_base.json from, or - (they are already there)
#   rect.sh score     MODEL RUN ARM SEED STREAMS LAM SPLIT POSTS [scorer options]   POSTS: a JSON list of posts, or -
#   rect.sh untrained MODEL SPLIT POSTS STREAMS                           the untrained trees (plain, told); POSTS: dev only
#   rect.sh wmcheck   MODEL RUNTAG LAM TAG [options]                      the belief check of dpo_d_M_anchor<TAG> (TAG: - or _s1 ...)
#   rect.sh readout   MODEL SPLIT                                         its own tables on an unused split
#   rect.sh cases     SETS [UNLOCK]                                       answering LLM: the cases of the unused sets (no model)
#   rect.sh apaths    MODEL [UNLOCK]                                      answering LLM: the paths of every policy (no model)
#   rect.sh talk      MODEL WHO [UNLOCK]                                  answering LLM: one half-round (WHO listener or person)
#   rect.sh talk4     MODEL [UNLOCK]                                      the four rounds (when the LLM and the person fit together)
#   rect.sh aread     MODEL [UNLOCK]                                      answering LLM: the listener's letters
#   rect.sh free      MODEL SETS [UNLOCK]                                 free replies of the untrained LLM and every adapter
# UNLOCK: the author's word for the unused posts (policy_wm_final.UNLOCK), given only by the tasks held until the unlock.
# Smoke tests only (02_smoke_rect): RECT_LIMIT=n (train and wmcheck on the first n worlds, folders _limit<n>); RECT_EXTRA and
# RECT_FREE_EXTRA (options for the answering-LLM and free-reply scripts); PALS_EXAM_CALIB (the tables of the unused splits);
# PALS_SMOKE_UNUSED=1 (policy_wm_final.load: development worlds stand in for the unused ones); PALS_DEVICE (laptop: cpu).
set -o pipefail
source ${PALS_ROOT:-/workspace}/pals/scripts/run6_jobs/env.sh
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V=data/belief/private/v71; EX=${PALS_EXAM_CALIB:-data/belief/v73_exam_tables.json}; DEV=${PALS_DEVICE:-cuda}; LOGD=${RECT_LOGD:-$PALS_ROOT/logs/rect}; mkdir -p $LOGD
lt() { case $1 in 0.05) echo _lam050 ;; 0.3) echo "" ;; *) echo "price $1 is not one of the design (0.05, 0.3)" >&2; exit 2 ;; esac; }
LIM=""; LIMARG=""; [ -n "${RECT_LIMIT:-}" ] && { LIM=_limit$RECT_LIMIT; LIMARG="--limit $RECT_LIMIT"; }
cmd=$1; shift
case $cmd in train|wmcheck) PRICE=$3 ;; score) PRICE=$6 ;; *) PRICE=0.05 ;; esac          # checked here: lt runs in a subshell
case $PRICE in 0.05|0.3) ;; *) echo "price $PRICE is not one of the design (0.05, 0.3)"; exit 2 ;; esac

case $cmd in
train)
  MODEL=$1 RT=$2 LAM=$3 SEED=$4 PASSES=$5 SRC=$6; shift 6; export PALS_LAM=$LAM; N=$(basename $MODEL)
  O=$V/exp_policy_wm/$N/v71_letters_c73t$RT$(lt $LAM)$LIM; TAG=""; [ "$SEED" != 0 ] && TAG=_s$SEED; LOG=$LOGD/train_${N}$RT$(lt $LAM)$TAG.log; mkdir -p $O
  if [ "$SRC" != - ]; then for f in base.json readout_base.json; do [ -f $O/$f ] || { cp $SRC/$f $O/$f.tmp && mv $O/$f.tmp $O/$f; } || { echo "MISSING $SRC/$f" | tee -a $LOG; exit 1; }; done; fi   # copy then rename: a stop mid-copy leaves no half file
  for f in base.json readout_base.json; do [ -f $O/$f ] || { echo "MISSING $O/$f" | tee -a $LOG; exit 1; }; done
  if [ ! -f $O/dpo_d_M_anchor$TAG/result.json ]; then
    for i in 1 2 3; do                                  # restarts continue from the trainer's checkpoint
      PALS_POOL=$TPOOL $X train --arm dpo_d_M_anchor ${TAG:+--tag $TAG} --seed $SEED --model $MODEL $C --run-tag $RT --no-gate --k 4 --passes $PASSES --accum 4 --no-gen --no-facts --no-ref --skip-eval $LIMARG "$@" >> $LOG 2>&1 && break
      echo "RESTART $i $(date -u)" >> $LOG; sleep 20
    done
  fi
  [ -f $O/dpo_d_M_anchor$TAG/result.json ] || { echo "TRAINING FAILED $(date -u)" | tee -a $LOG; exit 1; }
  echo "TRAINED $N $RT $LAM seed $SEED $(date -u)" >> $LOG ;;
score)
  MODEL=$1 RUN=$2 ARM=$3 SEED=$4 ST=$5 LAM=$6 SPLIT=$7 POSTS=$8; shift 8; export PALS_LAM=$LAM; N=$(basename $MODEL)
  D=$V/exp_policy_wm/$N/$RUN/$ARM; [ -f $D/result.json ] || { echo "NO ADAPTER $D"; exit 1; }
  S="python scripts/prelim/policy_wm_final.py --model $MODEL --run $RUN --arm $ARM --seed $SEED --split $SPLIT --cand-chunk 4 --device $DEV"
  [ "$SPLIT" != dev ] && S="$S --calib $EX --unlock ${PALS_UNLOCK:?the unused posts need the unlock word}"
  P=""; STEM=""; [ "$POSTS" != - ] && { P="--posts $POSTS"; STEM=_posts$(basename $POSTS .json); }
  for pass in 1 2; do  # pass 2 reruns only a stream that died (finished shards are skipped)
  for k in $(seq 0 $((ST - 1))); do
    [ -f $D/final_${SPLIT}${STEM}_shard${k}of$ST.json ] || $S $P --shard $k/$ST "$@" >> $LOGD/score_${N}_${RUN}_${ARM}_${SPLIT}${STEM}_$k.log 2>&1 &
  done; wait; done
  echo "SCORED $N $RUN $ARM $SPLIT$STEM $(date -u)" >> $LOGD/done.log ;;
untrained)
  MODEL=$1 SPLIT=$2 POSTS=$3 ST=$4; export PALS_LAM=0.05; N=$(basename $MODEL)
  if [ "$SPLIT" = dev ]; then STEM=$(basename $POSTS .json); ARGS="--posts $POSTS"
  else STEM=$SPLIT; ARGS="--split $SPLIT --unlock ${PALS_UNLOCK:?the unused posts need the unlock word} --calib $EX"; fi
  U=$V/run6/untrained/$N/untrained_lam050_${STEM}_shard                 # _meta.json is written last
  for pass in 1 2; do  # pass 2 reruns only a stream that died (finished shards are skipped)
  for k in $(seq 0 $((ST - 1))); do
    [ -f ${U}${k}of${ST}_meta.json ] || python scripts/prelim/policy_wm_untrained.py --model $MODEL $ARGS --device $DEV --shard $k/$ST >> $LOGD/untrained_${N}_${STEM}_$k.log 2>&1 &
  done; wait; done
  echo "UNTRAINED $N $STEM $(date -u)" >> $LOGD/done.log ;;
wmcheck)
  MODEL=$1 RT=$2 LAM=$3 TAG=$4; shift 4; export PALS_LAM=$LAM; N=$(basename $MODEL); [ "$TAG" = - ] && TAG=""
  O=$V/exp_policy_wm/$N/v71_letters_c73t$RT$(lt $LAM)$LIM
  [ -f $O/dpo_d_M_anchor$TAG/wmcheck.json ] || $X wmcheck --arm dpo_d_M_anchor ${TAG:+--tag $TAG} --model $MODEL $C --run-tag $RT --no-gate --k 4 --wm-n 40 $LIMARG "$@" >> $LOGD/wmcheck_${N}$RT$(lt $LAM)$TAG.log 2>&1
  [ -f $O/dpo_d_M_anchor$TAG/wmcheck.json ] || { echo "WMCHECK FAILED $N $RT $LAM $TAG"; exit 1; } ;;
readout)
  MODEL=$1 SPLIT=$2; N=$(basename $MODEL)
  [ -f $V/run6/unused_read/$N/readout_$SPLIT.json ] || python scripts/prelim/policy_wm_scale_read.py --model $MODEL --device $DEV --out $V/run6/unused_read --k 4 --no-facts \
    --split $SPLIT --unlock ${PALS_UNLOCK:?the unused posts need the unlock word} >> $LOGD/readout_${N}_$SPLIT.log 2>&1 ;;
cases)
  export PALS_LAM=0.05; python scripts/prelim/answer_test.py cases --sets $1 ${2:+--unlock $2} --device $DEV ${RECT_EXTRA:-} >> $LOGD/answer_cases.log 2>&1 ;;
apaths)
  export PALS_LAM=0.05; python scripts/prelim/answer_test.py paths --model $1 ${2:+--unlock $2} --device $DEV ${RECT_EXTRA:-} >> $LOGD/answer_$(basename $1).log 2>&1 ;;
talk)
  export PALS_LAM=0.05; python scripts/prelim/answer_test.py talk --model $1 --who $2 ${3:+--unlock $3} --device $DEV ${RECT_EXTRA:-} >> $LOGD/answer_$(basename $1).log 2>&1 ;;
talk4)
  export PALS_LAM=0.05
  for r in 1 2 3 4; do for who in listener person; do
    python scripts/prelim/answer_test.py talk --model $1 --who $who ${2:+--unlock $2} --device $DEV ${RECT_EXTRA:-} >> $LOGD/answer_$(basename $1).log 2>&1 || exit 1
  done; done ;;
aread)
  export PALS_LAM=0.05; python scripts/prelim/answer_test.py read --model $1 ${2:+--unlock $2} --device $DEV ${RECT_EXTRA:-} >> $LOGD/answer_$(basename $1).log 2>&1 ;;
free)
  export PALS_LAM=0.05; python scripts/prelim/free_reply.py --model $1 --sets $2 ${3:+--unlock $3} --device $DEV ${RECT_FREE_EXTRA:-} >> $LOGD/free_$(basename $1).log 2>&1 ;;
*) echo "unknown step $cmd"; exit 2 ;;
esac

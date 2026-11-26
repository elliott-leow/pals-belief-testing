# usage: m.sh MODEL RUNTAG READOUT_JSON PASSES [extra train options]
# Policy trained in the model's own world (REBUILD 22.22): exponent 1.0, K=4; base files, then the arm. Restarts continue.
source /workspace/env.sh; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=$1; RT=$2; RD=$3; PASSES=$4; shift 4
[ "$MODEL" = "$M32" ] && export HF_HOME=/dev/shm/hf
N=$(basename $MODEL); O=data/belief/private/v71/exp_policy_wm/$N/v71_letters_c73t$RT; W=data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t
LOG=/workspace/logs/M_${N}$RT.log; mkdir -p $O
[ -f $O/values_sharp.json ] || cp $W/values_sharp.json $O/          # the writer's tables are the same in every run folder
[ -f $O/root_q.json ] || { [ -f $W/root_q.json ] && cp $W/root_q.json $O/; }
if [ ! -f $O/base.json ]; then
  [ -f $O/readout_base.json ] || cp $RD $O/readout_base.part.json
  $X base --model $MODEL $C --run-tag $RT --gamma 1.0 --k 4 --base-fast >> $LOG 2>&1 || exit 1
fi
for i in 1 2 3; do
  $X train --arm dpo_d_M_anchor --model $MODEL $C --run-tag $RT --no-gate --k 4 --passes $PASSES --accum 4 --no-gen --no-facts --no-ref "$@" >> $LOG 2>&1 && break
  echo "RESTART $i $(date -u)" >> $LOG; sleep 20
done

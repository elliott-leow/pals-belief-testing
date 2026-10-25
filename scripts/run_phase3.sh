#!/bin/zsh
# Unattended Phase 3 chain (docs/BRIEF_phase3_interp.md + addendum). One model in memory at a time (each step is
# its own python process). Waits for "=== PHASE2 DONE" in logs/phase2_chain.log (and for any phase-2 python
# process to exit) before touching a model. Each step logs to logs/phase3_<step>.log; a failing step is logged
# here and skipped.
# Launch:  nohup scripts/run_phase3.sh > logs/phase3_chain.log 2>&1 &
# PHASE3_DRY=1 scripts/run_phase3.sh  -> print the commands only (no waiting, no models)
set -u
ROOT=/Users/elliottleow/Projects/social_acc_test
cd $ROOT
source .venv/bin/activate
export PYTHONUNBUFFERED=1

Q9=mlx-community/Qwen3.5-9B-4bit
OI=mlx-community/Olmo-3-7B-Instruct-4bit
ts() { date '+%F %T'; }

if [[ ${PHASE3_DRY:-0} == 1 ]]; then
  python() { echo "DRY python $*"; }
  LOGDIR=$(mktemp -d)
else
  LOGDIR=logs
  echo "=== phase3 waiting for '=== PHASE2 DONE' in logs/phase2_chain.log $(ts)"
  until grep -q "^=== PHASE2 DONE" logs/phase2_chain.log 2>/dev/null; do sleep 60; done
  while pgrep -f "python -m pals\.(run_|classify_questions|rate_questions|analysis_)" > /dev/null; do sleep 30; done
  echo "=== phase2 done; phase3 starts $(ts)"
fi

step() {  # step <name> <function> [args...]
  local name=$1; shift
  echo "=== $name start $(ts)"
  ( "$@" ) > $LOGDIR/phase3_${name}.log 2>&1
  echo "=== $name exit=$? end $(ts) (log: $LOGDIR/phase3_${name}.log)"
}
short() { echo ${1##*/}; }

i1() { python -m pals.run_i1 --model $1 --$2 || return 1; python -m pals.analysis_interp --model $(short $1) --suffix "$3" --only i1; }
i2() { python -m pals.run_i2 --model $1 --$2 || return 1; python -m pals.analysis_interp --model $(short $1) --suffix "$3" --only i2; }
i3() {  # steering grid + generations, then the judge (Qwen3.5-9B) in a separate process
  python -m pals.run_i3 --model $1 --$2 || return 1
  python -m pals.run_i3 --model $1 --$2 --judge-gens --judge $Q9 || return 1
  python -m pals.analysis_interp --model $(short $1) --suffix "$3"
}
final_analysis() {
  python -m pals.analysis_interp --model $(short $Q9)
  python -m pals.analysis_interp --model $(short $OI) --only i1,i2,dirs
}

# ---------------------------------------------------------------- Qwen3.5-9B (primary)
step i1_pilot_$(short $Q9) i1 $Q9 pilot _pilot
step i1_full_$(short $Q9)  i1 $Q9 full ""
step i2_pilot_$(short $Q9) i2 $Q9 pilot _pilot
step i2_full_$(short $Q9)  i2 $Q9 full ""
step i3_pilot_$(short $Q9) i3 $Q9 pilot _pilot
step i3_full_$(short $Q9)  i3 $Q9 full ""
# ---------------------------------------------------------------- Olmo-3-7B-Instruct (replicate I1 + I2 headline)
step i1_pilot_$(short $OI) i1 $OI pilot _pilot
step i1_full_$(short $OI)  i1 $OI full ""
step i2_pilot_$(short $OI) i2 $OI pilot _pilot
step i2_full_$(short $OI)  i2 $OI full ""
step final_analysis final_analysis
echo "=== PHASE3 DONE $(ts)"

#!/bin/zsh
# Unattended Phase 4 chain (docs/BRIEF_phase4_h3_mechanism.md). One model in memory at a time (each step is its
# own python process). Waits for "=== FOLLOWUPS DONE" in logs/followups_chain.log and for no `python -m pals.`
# process before touching a model (and re-checks before every step). Each step logs to logs/phase4_<step>.log;
# a failing step is logged here and the chain continues.
# Launch:  nohup scripts/run_phase4.sh > logs/phase4_chain.log 2>&1 &
# PHASE4_DRY=1 scripts/run_phase4.sh  -> print the commands only (no waiting, no models)
set -u
ROOT=/Users/elliottleow/Projects/social_acc_test
cd $ROOT
source .venv/bin/activate
export PYTHONUNBUFFERED=1

Q9=mlx-community/Qwen3.5-9B-4bit
OI=mlx-community/Olmo-3-7B-Instruct-4bit
ts() { date '+%F %T'; }
short() { echo ${1##*/}; }

if [[ ${PHASE4_DRY:-0} == 1 ]]; then
  python() { echo "DRY python $*"; }
  LOGDIR=$(mktemp -d)
  idle() { :; }
else
  LOGDIR=logs
  echo "=== phase4 waiting for '=== FOLLOWUPS DONE' in logs/followups_chain.log $(ts)"
  until grep -q "^=== FOLLOWUPS DONE" logs/followups_chain.log 2>/dev/null; do sleep 60; done
  idle() { while pgrep -f "python -m pals\." > /dev/null; do sleep 30; done; }
  idle
  echo "=== followups done, GPU idle; phase4 starts $(ts)"
fi

step() {  # step <name> <command...>
  local name=$1; shift
  idle
  echo "=== $name start $(ts)"
  ( "$@" ) > $LOGDIR/phase4_${name}.log 2>&1
  echo "=== $name exit=$? end $(ts) (log: $LOGDIR/phase4_${name}.log)"
}
analysis() { python -m pals.analysis_m --model $(short $1); }

# ---------------------------------------------------------------- Qwen3.5-9B (primary)
S=$(short $Q9)
step m3a_$S python -m pals.run_m3 --model $Q9 --part a --full
step m1_$S  python -m pals.run_m1 --model $Q9 --full
step m2_$S  python -m pals.run_m2 --model $Q9 --full
step m4_$S  python -m pals.run_m4 --model $Q9 --full
step m3b_$S python -m pals.run_m3 --model $Q9 --part b --full
step m3c_$S python -m pals.run_m3 --model $Q9 --part c --full
step analysis_$S analysis $Q9
# ---------------------------------------------------------------- Olmo-3-7B-Instruct (replication of the key tests)
S=$(short $OI)
step m1_$S  python -m pals.run_m1 --model $OI --full
step m2_$S  python -m pals.run_m2 --model $OI --full
step m3b_$S python -m pals.run_m3 --model $OI --part b --full
step analysis_$S python -m pals.analysis_m --model $S --only m1,m2,m3
echo "=== PHASE4 DONE $(ts)"

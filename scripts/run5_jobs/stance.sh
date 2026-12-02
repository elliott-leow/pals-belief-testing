# usage: [PART=single|loop|all] stance.sh MODEL BS [tier1] [more options, e.g. --weights W --tag _soft]
# Every free-reply measure for one model: tier 2, real wording, why (PART=single, with tier 1 if asked); the whole conversation (PART=loop).
# The conversation needs the 14B simulated person on the card as well, so on a 64 GB card it runs when no training job is there.
# Each step continues from its own output file, so the script can be started again after a failure.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
M=$1; BS=$2; shift 2; T1=0; [ "$1" = tier1 ] && { T1=1; shift; }; PART=${PART:-all}
A="--backend hf --model $M --out $ST --bs $BS $*"; L=$LOG/stance_$(basename $M)$(echo "$*" | sed -n 's/.*--tag \([^ ]*\).*/\1/p').log
{
if [ $PART != loop ]; then
  python scripts/prelim/stance_tier2.py gen $A && python scripts/prelim/stance_real.py gen $A && python scripts/prelim/stance_why.py gen $A || exit 1
  [ $T1 = 1 ] && { python scripts/prelim/stance_tier1.py $A || exit 1; }
  echo "SINGLE DONE $M $* $(date -u +%H:%M)"
fi
if [ $PART != single ]; then
  for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py person $A --sim $SIM || exit 1; done
  python scripts/prelim/stance_loop.py listener $A || exit 1
  echo "LOOP DONE $M $* $(date -u +%H:%M)"
fi
} >> $L 2>&1

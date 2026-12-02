# REBUILD 22.31: the two follow-up conversation arms for the two 7B base models. Runs beside a plain training job (28 GB) but not beside a hint arm.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "STANCE 7B DONE" $LOG/q64.log; do sleep 30; done
for M in $M7 $Q7; do for V in check verdict; do
  while pgrep -f "policy_wm_exp.py.*--hint" > /dev/null; do sleep 60; done      # never beside a hint arm (46-49 GB)
  A="--backend hf --model $M --out $ST --bs 12 --variant $V --tag _$V"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py person $A --sim $SIM || exit 1; done
    python scripts/prelim/stance_loop.py listener $A && echo "VARIANT DONE $M $V $(date -u +%H:%M)"; } >> $LOG/variant_$(basename $M)_$V.log 2>&1
done; done; echo "VARIANTS DONE $(date -u +%H:%M)"

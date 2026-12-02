# The 32B models at 8 bits (22.30 amendment), alone on the card, after q64.sh has finished: every free-reply measure (A, B, C), the forced
# best guess, the scripted count question (22.32 c) and the askcount arm (22.32 a). Start: nohup bash scripts/run5_jobs/q32.sh > /workspace/logs/q32.log 2>&1 &
J=/workspace/pals/scripts/run5_jobs; source $J/env.sh; export HF_HUB_OFFLINE=1 PALS_BITS=4

for M in $M32 $Q32; do
  B="--backend hf --model $M --out $ST --bs 12 --tag _q4"; L=$LOG/q32_$(basename $M).log
  PART=single bash $J/stance.sh $M 12 --tag _q4; echo "SINGLE 32B DONE $M $(date -u +%H:%M)"
  python scripts/prelim/stance_count.py gen $B >> $L 2>&1; echo "COUNT 32B DONE $M $(date -u +%H:%M)"
  PART=loop bash $J/stance.sh $M 12 --tag _q4; python scripts/prelim/stance_loop.py guess $B >> $L 2>&1; echo "LOOP 32B DONE $M $(date -u +%H:%M)"
  A="--backend hf --model $M --out $ST --bs 12 --variant askcount --tag _q4_askcount"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py person $A --sim $SIM || break; done
    python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py guess $A; } >> $L 2>&1; echo "ASKCOUNT 32B DONE $M $(date -u +%H:%M)"
done; echo "Q32 DONE $(date -u)"

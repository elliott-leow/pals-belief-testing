# REBUILD 22.31 amendment: the forced best guess for every finished conversation folder. usage: guess.sh  (waits for the variants to finish, then runs all)
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "VARIANTS DONE" $LOG/variants.log; do sleep 30; done
W4=$RUN/soft_d_anchor/weights.pt
g() { while pgrep -f "policy_wm_exp.py.*--hint" > /dev/null; do sleep 60; done; python scripts/prelim/stance_loop.py guess --backend hf --out $ST --bs 16 "$@" >> $LOG/guess.log 2>&1; }
for M in $M7 $Q7; do g --model $M; g --model $M --variant check --tag _check; g --model $M --variant verdict --tag _verdict; done
g --model $M7 --weights $W4 --tag _soft; echo "GUESS ALL DONE $(date -u +%H:%M)" >> $LOG/guess.log

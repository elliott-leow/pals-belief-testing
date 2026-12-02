# Two more seeds of the reader's-notes recipe (22.30 D3; seed 0 passed: J 0.544, +0.273 over the run-4 soft target). Each alone on the card. After q64.sh.
J=/workspace/pals/scripts/run5_jobs; source $J/env.sh
until grep -q "Q64 DONE" $LOG/q64.log; do sleep 60; done
bash $J/train.sh soft_d_anchor _hintS_s1 --hint S --ctx-n 0 --seed 1; echo "SEED 1 DONE $(date -u +%H:%M)"
bash $J/train.sh soft_d_anchor _hintS_s2 --hint S --ctx-n 0 --seed 2; echo "SEEDS DONE $(date -u +%H:%M)"

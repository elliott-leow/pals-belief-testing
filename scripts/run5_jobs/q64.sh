# GPU run 5 on the 64 GB card (22.30 amendment). Start: nohup bash scripts/run5_jobs/q64.sh > /workspace/logs/q64.log 2>&1 &
# Measured: plain training arm 28 GB, hint arms 46-49 GB (alone on the card), 7B stance 19 GB, the 14B person 29 GB.
J=/workspace/pals/scripts/run5_jobs; source $J/env.sh; W4=$RUN/soft_d_anchor/weights.pt
# 1. the kind head start (D1, seed 0), beside every free-reply measure of the three 7B variants (A, B, C, D4)
bash $J/train.sh softk_d_anchor "" --ctx-n 40 &
( PART=single bash $J/stance.sh $M7 16 tier1; PART=single bash $J/stance.sh $Q7 16 tier1; PART=single bash $J/stance.sh $M7 16 --weights $W4 --tag _soft
  PART=loop bash $J/stance.sh $M7 12; PART=loop bash $J/stance.sh $Q7 12; PART=loop bash $J/stance.sh $M7 12 --weights $W4 --tag _soft; echo "STANCE 7B DONE $(date -u +%H:%M)" ) &
wait; echo "STAGE 1 DONE $(date -u +%H:%M)"
# 2. the reader's notes in the prompt (D3), then the settling test (D2); each alone
bash $J/train.sh soft_d_anchor _hintS --hint S --ctx-n 12; echo "STAGE 2 DONE $(date -u +%H:%M)"
bash $J/train.sh soft_d_anchor _hintB --hint B --ctx-n 0; echo "STAGE 3 DONE $(date -u +%H:%M)"
echo "Q64 DONE $(date -u)"      # the 32B models, the extra seeds and the new adapter in conversation are started by hand after a speed test

# GPU run 5 in order (docs/BELIEF_REBUILD.md 22.30). Start with: nohup bash scripts/run5_jobs/queue.sh > /workspace/logs/queue.log 2>&1 &
# Card plan (80 GB): two 7B training jobs at a time; a 7B stance job fits beside one training job; a 32B model runs alone.
J=/workspace/pals/scripts/run5_jobs; source $J/env.sh
bash $J/smoke.sh; grep -q "SMOKE OK" $LOG/smoke.log || { echo "smoke failed: stop"; exit 1; }
# 1. training, pair 1: the kind head start (seed 0) and the first writer's reading in the prompt
bash $J/train.sh softk_d_anchor "" --ctx-n 40 & bash $J/train.sh soft_d_anchor _hintS --hint S --ctx-n 12 & wait
# 2. the trained model of run 4 in free conversation, beside the settling test
bash $J/train.sh soft_d_anchor _hintB --hint B --ctx-n 0 &
bash $J/stance.sh $M7 16 tier1; bash $J/stance.sh $Q7 16 tier1; bash $J/stance.sh $M7 16 --weights $RUN/soft_d_anchor/weights.pt --tag _soft; wait
# 3. two more seeds of the kind head start only if seed 0 passed its rule (22.30 D1); then the new model in free conversation
python $J/gate.py && { bash $J/train.sh softk_d_anchor _s1 --seed 1 --ctx-n 40 & bash $J/train.sh softk_d_anchor _s2 --seed 2 --ctx-n 40 & wait; }
[ -f $RUN/softk_d_anchor/weights.pt ] && bash $J/stance.sh $M7 16 --weights $RUN/softk_d_anchor/weights.pt --tag _softk
# 4. the 32B models, alone on the card
bash $J/stance.sh $M32 6 tier1; bash $J/stance.sh $Q32 6 tier1
echo "QUEUE DONE $(date -u)"       # part E (the final exam) is not in this queue: it needs the author's go-ahead after the results above

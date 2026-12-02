# Ten minutes on the GPU before anything of record: every script once, on a few items. The outputs go to a smoke folder.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; S=/workspace/smoke; A="--backend hf --model $M7 --out $S --bs 4"
{
python scripts/prelim/stance_tier2.py gen $A --limit 8 && python scripts/prelim/stance_real.py gen $A --limit 4 && python scripts/prelim/stance_why.py gen $A --limit 8 || exit 1
for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A --limit 4 && python scripts/prelim/stance_loop.py person $A --sim $SIM || exit 1; done
python scripts/prelim/stance_loop.py listener $A --limit 4 && python scripts/prelim/stance_tier1.py $A --limit 2 || exit 1
python scripts/prelim/stance_tier2.py gen $A --limit 8 --weights $RUN/soft_d_anchor/weights.pt --tag _soft || exit 1
for t in "softk_d_anchor _smk" "soft_d_anchor _smkS --hint S" "soft_d_anchor _smkB --hint B"; do set -- $t; ARM=$1; TAG=$2; shift 2
  $X train --arm $ARM --tag $TAG --model $M7 $C --limit 3 --passes 1 --no-facts --no-gen --no-ref --wm-n 2 --ctx-n 1 "$@" || exit 1; done
echo "SMOKE OK $(date -u +%H:%M)"
} > $LOG/smoke.log 2>&1

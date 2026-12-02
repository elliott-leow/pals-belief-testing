# REBUILD 22.32 deviation: Qwen 7B askcount again with the person prompt that states the total. After bridge_count.sh.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "COUNT ALL DONE" $LOG/count.log 2>/dev/null; do sleep 30; done
mv $ST/Qwen2.5-7B-Instruct_askcount $ST/Qwen2.5-7B-Instruct_askcount_v1
A="--backend hf --model $Q7 --out $ST --bs 12 --variant askcount --tag _askcount"
{ for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py person $A --sim $SIM || exit 1; done
  python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py guess $A && echo "FIX DONE $(date -u +%H:%M)"; } >> $LOG/variant_Qwen2.5-7B-Instruct_askcount2.log 2>&1

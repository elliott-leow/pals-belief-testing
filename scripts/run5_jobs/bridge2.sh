# REBUILD 22.32 (b), the other trained adapters: the two further seeds of the soft target and the two pairs-loss runs of run 4, and the kind head start (from its checkpoint).
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "FIX DONE" $LOG/variant_Qwen2.5-7B-Instruct_askcount2.log 2>/dev/null; do sleep 30; done
python scripts/prelim/policy_wm_bridge.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor_s1 --arm soft_d_anchor_s2 --arm dpo_d_anchor --arm dpo_d_anchor_lr1 --arm softk_d_anchor --untrained-from $RUN/bridge.json --out $RUN/bridge2.json > $LOG/bridge2.log 2>&1
echo "BRIDGE2 ALL DONE $(date -u +%H:%M)" >> $LOG/bridge2.log

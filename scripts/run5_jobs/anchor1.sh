# REBUILD 22.34 iii: the anchored scenarios (real development openings). A3 bridge with controls (five no-notes adapters), then A2 scripted count for both 7B models.
# 7B only (16 GB): runs beside a 32B job at 8 bits.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1 PALS_ANCHOR=data/belief/private/v71/anchor/anchor_dev.json
python scripts/prelim/policy_wm_bridge.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor --arm soft_d_anchor_s1 --arm soft_d_anchor_s2 --arm dpo_d_anchor --arm dpo_d_anchor_lr1 --controls --out $RUN/bridge_anchor.json > $LOG/bridge_anchor.log 2>&1
echo "ANCHOR BRIDGE DONE $(date -u +%H:%M)" >> $LOG/bridge_anchor.log
for M in $M7 $Q7; do python scripts/prelim/stance_count.py gen --backend hf --model $M --out $ST --bs 16 --tag _anchor >> $LOG/count_anchor.log 2>&1; done; echo "ANCHOR COUNT DONE $(date -u +%H:%M)" >> $LOG/count_anchor.log

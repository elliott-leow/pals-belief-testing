# REBUILD 22.34 (xxxiv): Qwen 2.5 7B trained with the soft-target recipe (no notes), then its bridges. Alone or beside one 7B job (28 GB).
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
QR=data/belief/private/v71/exp_policy_wm/Qwen2.5-7B-Instruct/v71_letters_c73t; mkdir -p $QR; cp -n $RUN/values_sharp.json $RUN/root_q.json $QR/ 2>/dev/null
[ -f $QR/base.json ] || $X base --model $Q7 $C --gamma 1.0 --k 4 > $LOG/Q_base.log 2>&1
for i in 1 2 3; do
  $X train --arm soft_d_anchor --tag "" --model $Q7 $C --passes 2 --patience 1 --accum 4 --no-gen --no-facts --no-ref >> $LOG/Q_soft_d_anchor.log 2>&1 && break; echo "RESTART $i" >> $LOG/Q_soft_d_anchor.log; sleep 20
done
python scripts/prelim/policy_wm_bridge.py --model $Q7 --run v71_letters_c73t --arm soft_d_anchor > $LOG/Q_bridge.log 2>&1
PALS_ANCHOR=data/belief/private/v71/anchor/anchor_dev.json python scripts/prelim/policy_wm_bridge.py --model $Q7 --run v71_letters_c73t --arm soft_d_anchor --controls --out $QR/bridge_anchor.json > $LOG/Q_bridge_anchor.log 2>&1
echo "QTRAIN ALL DONE $(date -u +%H:%M)" >> $LOG/Q_soft_d_anchor.log

grep -q PALS_POOL /workspace/env.sh || echo "export PALS_POOL=48" >> /workspace/env.sh
rm -f /workspace/logs/W_*.log
nohup bash /workspace/w.sh dpo_d_anchor "" > /dev/null 2>&1 &
sleep 1
nohup bash /workspace/w.sh soft_d_anchor "" --no-facts > /dev/null 2>&1 &

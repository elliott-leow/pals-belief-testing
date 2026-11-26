# The seeds are needed only up to their scored development worlds; each is ended once "policy scored" is logged.
cut() {
  until grep -q "^policy scored$" "$1" 2>/dev/null; do sleep 30; done
  pkill -f "$2"; sleep 2; pkill -f "$3"; echo "CUT $1 $(date -u)" >> /workspace/logs/cut_tail.log
}
cut /workspace/logs/W_soft_d_anchor_s1.log "w.sh soft_d_anchor _s1" "arm soft_d_anchor --tag _s1" &
cut /workspace/logs/W_soft_d_anchor_s2.log "w.sh soft_d_anchor _s2" "arm soft_d_anchor --tag _s2" &
wait
echo "ALL SEEDS SCORED $(date -u)" >> /workspace/logs/cut_tail.log

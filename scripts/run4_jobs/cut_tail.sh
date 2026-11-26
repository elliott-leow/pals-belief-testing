# The two goal-2 runs are needed only up to their scored development worlds (rows_dev.part.json holds every choice);
# their remaining side checks (training worlds, table re-read, reference measures) take over an hour each, so each
# run is ended once "policy scored" is logged and its slot goes to a seed.
cut() {  # cut LOG LOOP_PATTERN PY_PATTERN
  until grep -q "^policy scored$" "$1"; do sleep 30; done
  pkill -f "$2"; sleep 2; pkill -f "$3"; echo "CUT $1 $(date -u)" >> /workspace/logs/cut_tail.log
}
cut /workspace/logs/W_dpo_d_anchor.log "w.sh dpo_d_anchor  --no-facts" "arm dpo_d_anchor --tag  --model" &
cut /workspace/logs/W_dpo_d_anchor_lr1.log "w.sh dpo_d_anchor _lr1" "arm dpo_d_anchor --tag _lr1" &
wait

#!/bin/bash
# GPU run 6 on the ARCH Skipjack cluster (login.arch.jhu.edu): the one command the author runs, on a login node.
#   bash /home/jhu/eleow1/scratch_ajoshi34/eleow1/pals_run6/pals/scripts/run6_jobs/arch/submit.sh
# It checks the run folder, asks Slurm whether the request is valid (sbatch --test-only; nothing is queued if not) and
# submits ONE worker, pals-w1: one 80 GB A100 (Skipjack partition a100; QoS: the account's own, so no -q; account
# ajoshi34_worldaimod, author 2026-12-11), 10 cores and 60 GB (Skipjack's default per A100), 48 h (the author's chunk;
# a100 allows 72 h). The workers then run the task queue in state/queue/ and submit each other (worker.sbatch), one card each, at most as many as LANES in state/limits.sh.
# Override any setting on the command line, e.g.  ACCT=ajoshi34_gpu bash .../submit.sh
# Watch:  squeue -u $USER -n pals-w1,pals-w2,pals-w3 ;  tail <run>/state/worker.log ;  cat <run>/state/ALERT
# Stop:   touch <run>/state/STOP   (no new task or worker)   or   scancel -n pals-w1,pals-w2,pals-w3   (at once, queued successors too)
set -euo pipefail
A=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); RUN=$(cd "$A/../../../.." && pwd); S=$RUN/state
PART=${PART:-a100}; QOS=${QOS:-}; ACCT=${ACCT:-ajoshi34_worldaimod}; CPUS=${CPUS:-10}; MEM=${MEM:-60G}; TIME=${TIME:-48:00:00}
[ -d "$RUN/pals/src/pals" ] || { echo "no code in $RUN/pals: the upload is missing"; exit 1; }
ls $S/queue/pending/*.task > /dev/null 2>&1 || { echo "no task in $S/queue/pending"; exit 1; }
if squeue -h -u "$USER" -n pals-w1,pals-w2,pals-w3 -o %i | grep -q .; then
  echo "run-6 workers are already queued or running; nothing submitted:"; squeue -u "$USER" -n pals-w1,pals-w2,pals-w3; exit 1
fi
mkdir -p $S/queue/{pending,running,done,failed} $S/hb $RUN/logs/slurm $RUN/logs/tasks
cp $A/worker.sbatch $S/worker.sbatch; [ -f $S/limits.sh ] || cp $A/limits.sh $S/limits.sh   # an edited state/limits.sh is kept
echo "PART=$PART; QOS=$QOS; ACCT=$ACCT; CPUS=$CPUS; MEM=$MEM; TIME=$TIME" > $S/slurm.sh
ARGS=(-J pals-w1 --dependency=singleton --chdir="$RUN" -p "$PART" ${QOS:+-q "$QOS"} -A "$ACCT" --gres=gpu:1 -c "$CPUS" --mem="$MEM"
      -t "$TIME" --requeue --signal=B:USR1@900 -o "$RUN/logs/slurm/%x_%j.out" --export=ALL)
clean() {       # the same minimal environment the workers use for their successors: nothing of this login shell leaks in
  env -i HOME="$HOME" USER="$USER" LOGNAME="${LOGNAME:-$USER}" PATH="$PATH" LANG=C.UTF-8 ${SLURM_CONF:+SLURM_CONF="$SLURM_CONF"} PALS_ROOT="$RUN" "$@"
}
echo "run folder $RUN; tasks: $(ls $S/queue/pending | tr '\n' ' ')"
echo "asking Slurm whether the request is valid (nothing is queued by this) ..."
if ! clean sbatch --test-only "${ARGS[@]}" $S/worker.sbatch; then
  echo; echo "Slurm refused the request; nothing was submitted. Your accounts, partitions and QoS:"
  sacctmgr -nP show assoc user="$USER" format=account,partition,qos 2>/dev/null | head -20 || true
  echo "Partitions (name, time limit, GPUs):"; sinfo -h -o "%P %l %G" 2>/dev/null | sort -u | head -20 || true
  echo "Rerun with the right names, e.g.:  ACCT=<account> PART=<partition> bash $0"; exit 1
fi
source $S/limits.sh                                       # the author confirms the cost here: worker.sbatch carries
echo                                                      # --comment=accept_cost, so Skipjack may not ask on its own
echo "This queues billed GPU jobs on account $ACCT: one 80 GB A100 per worker, at most $(echo $LANES | wc -w | tr -d ' ') at once,"
echo "$TIME each, resubmitting themselves until the queue is empty, $BUDGET_CARD_HOURS card-hours are used (state/limits.sh,"
echo "$(cat $S/hb/* 2>/dev/null | awk '{s += $2 - $1} END {printf "%.1f", s / 3600}') used so far) or $DEADLINE is reached."
if [ "${PALS_YES:-}" != 1 ]; then
  a=""; read -r -p "Proceed? [y/N] " a < /dev/tty || true
  [ "$a" = y ] || [ "$a" = Y ] || { echo "Nothing submitted."; exit 1; }
fi
J=$(clean sbatch --parsable "${ARGS[@]}" $S/worker.sbatch)
echo "$(date -u +%FT%TZ) [submit.sh] submitted pals-w1 as job $J ($PART, $ACCT, $CPUS cpus, $MEM, $TIME)" | tee -a $S/worker.log
echo "Done. Watch with:  squeue -u $USER -n pals-w1,pals-w2,pals-w3   and   tail -f $S/worker.log"

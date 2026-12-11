#!/bin/bash
#SBATCH --comment=accept_cost
# GPU run 6 worker on the ARCH Skipjack cluster (docs/BELIEF_REBUILD.md 22.42-22.49): one 80 GB A100 (partition a100).
#
# Runs the task files in <run>/state/queue/pending, one at a time, in name order (near the end of the job, a task whose
# "# hours:" fits in the time left goes first). A task starts when the tasks on its "# after:" line are in done/, no
# running task uses one of its "# models:", and the run folder stays under DISK_CAP_GB with its "# disk_gb:" added. The
# worker downloads the task's models into <run>/hf (safetensors only; retried after 1, 5, 15 min) before it and deletes
# them after it. Exit 0 -> done/; another exit, or running past 4 x its "# hours:" + 6 h (all attempts together) ->
# tried once more, then failed/ (and state/ALERT); stopped by a signal, the time limit or a lost worker -> back to
# pending/ (every job script continues where it stopped), at most five times, then failed/. Counters: state/count/.
#
# Continuity: at start each worker queues its own successor (same name, --dependency=singleton, so it waits behind this
# job). At the end the successor is kept (time limit: it starts at once; killed by Slurm: left as it is), moved later
# (pals-w1 with nothing to do: SLEEP_HOURS, doubling to 8 h while it stays idle) or cancelled (the other lanes of LANES
# with nothing to do; STOP; deadline; budget). A worker that starts a task starts or wakes the other lanes while more
# tasks are ready than workers. With END_WHEN_IDLE=1 in limits.sh a worker that finds the queue done (or stuck) with nothing
# running ends the run instead: it cancels its successor and writes state/STOP, so no worker comes back (REBUILD 22.52).
# Stop: touch <run>/state/STOP (no new task or worker; a running task finishes), or scancel -n pals-w1,pals-w2,pals-w3 (at once,
# queued successors included; the running task goes back to the queue).
set -u
RUN=${PALS_ROOT:?PALS_ROOT is not set}; S=$RUN/state; Q=$S/queue; L=$RUN/logs; A=$RUN/pals/scripts/run6_jobs/arch
ID=${SLURM_JOB_ID:?not in a Slurm job}; NAME=${SLURM_JOB_NAME:-pals-w1}
mkdir -p $Q/pending $Q/running $Q/done $Q/failed $S/hb $L/tasks $L/slurm
source $S/limits.sh; source $S/slurm.sh                 # limits; PART QOS ACCT CPUS MEM TIME (written by submit.sh)
unset HF_HUB_CACHE HF_HUB_OFFLINE TRANSFORMERS_CACHE HF_DATASETS_CACHE HF_TOKEN_PATH PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
export PALS_ROOT=$RUN PALS_VENV=$RUN/venv HF_HOME=$RUN/hf HF_HUB_DISABLE_TELEMETRY=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
CPU=${SLURM_CPUS_PER_TASK:-16}; export PALS_POOL=$(( CPU / 3 > 2 ? CPU / 3 : 2 )) OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ME=${USER:-$(id -un)}; T0=$(date +%s); SIG=""; FINAL=""; SUCC=""; ESC=1

log() { echo "$(date -u +%FT%TZ) [$NAME $ID] $*" >> $S/worker.log; }
alert() { echo "$(date -u +%FT%TZ) [$NAME $ID] $*" >> $S/ALERT; log "ALERT $*"; }
hb() { echo "$T0 $(date +%s) $NAME" > $S/hb/$ID.$T0; }                    # card time of this job (start, now)
used_hours() { cat $S/hb/* 2>/dev/null | awk '{s += $2 - $1} END {printf "%.2f", s / 3600}'; }
last_beat() { cat $S/hb/$1.* 2>/dev/null | awk '{print $2}' | sort -n | tail -1; }
hdr() { sed -n "s/^# $2: *//p" "$1" | head -1; }
ntask() { case $1 in pending) ls $Q/pending/*.task ;; running) ls $Q/running/*.task.j* ;; esac 2>/dev/null | wc -l; }
tsec() {        # a Slurm time limit (M, M:S, H:M:S, D-H, D-H:M, D-H:M:S) in seconds
  awk -v t="$1" 'BEGIN { d = 0; if (i = index(t, "-")) { d = substr(t, 1, i - 1); t = substr(t, i + 1); n = split(t, a, ":"); s = a[1] * 3600 + (n > 1 ? a[2] * 60 : 0) + (n > 2 ? a[3] : 0) }
    else { n = split(t, a, ":"); s = (n == 3 ? a[1] * 3600 + a[2] * 60 + a[3] : (n == 2 ? a[1] * 60 + a[2] : a[1] * 60)) } print d * 86400 + s }'
}
trap 'SIG=USR1; log "time limit in 15 minutes"' USR1
trap 'SIG=${SIG:-TERM}; log "terminated"' TERM

# this job's end: from Slurm (right after a requeue too), else from TIME. Wind down 20 min before it.
E=$(squeue -h -j $ID -o %e 2>/dev/null | head -1); END_S=""
[[ "$E" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T ]] && END_S=$(date -d "$E" +%s 2>/dev/null)
{ [ -n "$END_S" ] && [ "$END_S" -gt "$T0" ]; } || END_S=$(( T0 + $(tsec "$TIME") ))
SELF_END=$(( END_S - 1200 ))
near_end() { [ $(date +%s) -gt $SELF_END ] && SIG=${SIG:-USR1}; }

stopping() {
  if [ -e $S/STOP ]; then echo "STOP file"
  elif [ "$(date -u +%F)" \> "$DEADLINE" ]; then echo "past the deadline $DEADLINE"
  elif awk -v u="$(used_hours)" -v b="$BUDGET_CARD_HOURS" 'BEGIN {exit !(u >= b)}'; then echo "card-hour budget reached ($(used_hours) of $BUDGET_CARD_HOURS)"
  fi
}

reserved() { local s=0 f d; for f in $Q/running/*.task.j*; do [ -e "$f" ] || continue; d=$(hdr "$f" disk_gb); s=$(( s + ${d:-0} )); done; echo $s; }
disk_now() {    # GiB of the run folder: measured, or measured without hf/ plus what running tasks reserved, whichever is larger
  local total base res; total=$(du -s -BG $RUN 2>/dev/null | awk '{print $1 + 0}'); base=$(du -s -BG --exclude=hf $RUN 2>/dev/null | awk '{print $1 + 0}'); res=$(reserved)
  echo $(( base + res > total ? base + res : total ))
}
in_use() { local f x; for f in $Q/running/*.task.j*; do [ -e "$f" ] || continue; for x in $(hdr "$f" models); do [ "$x" = "$1" ] && return 0; done; done; return 1; }
deps_done() { local d; for d in $(hdr "$1" after); do [ -e $Q/done/$d.task ] || return 1; done; return 0; }
n_ready() {     # pending tasks that could start now side by side: dependencies done, models free, disk enough (as pick)
  local f n=0 m ok d used seen=""; used=$(disk_now)
  for f in $(ls $Q/pending/*.task 2>/dev/null | sort); do deps_done "$f" || continue; ok=1
    for m in $(hdr $f models); do in_use $m && ok=0; case " $seen " in *" $m "*) ok=0 ;; esac; done
    d=$(hdr $f disk_gb | awk '{print $1 + 0}'); [ $ok = 1 ] && [ $(( used + d )) -le $DISK_CAP_GB ] || continue
    used=$(( used + d )); seen="$seen $(hdr $f models)"; n=$((n + 1))
  done; echo $n
}
clean_models() {  # weights no running task needs (left by a worker that died before deleting them)
  local d m f keep
  for d in $HF_HOME/hub/models--*; do [ -e "$d" ] || continue; keep=0
    for f in $Q/running/*.task.j*; do [ -e "$f" ] || continue; for m in $(hdr "$f" models); do [ "$d" = "$HF_HOME/hub/models--${m//\//--}" ] && keep=1; done; done
    [ $keep = 0 ] && rm -rf "$d" && log "deleted leftover weights $(basename $d)"
  done
  [ "$(ntask running)" = 0 ] && rm -rf $HF_HOME/xet
  return 0
}

pick() {        # claims the first task that can start (first pass: only tasks that fit in the time left); prints its path
  local f t m ok pass used left
  clean_models; used=$(disk_now); left=$(( SELF_END - $(date +%s) ))
  for pass in fit any; do
    for f in $(ls $Q/pending/*.task 2>/dev/null | sort); do
      t=$(basename $f .task); deps_done $f || continue; ok=1
      [ $pass = fit ] && awk -v h="$(hdr $f hours)" -v l=$left 'BEGIN {exit !(h * 3600 * 1.25 > l)}' && continue
      for m in $(hdr $f models); do in_use $m && { ok=0; break; }; done
      [ $ok = 1 ] && [ $(( used + $(hdr $f disk_gb | awk '{print $1 + 0}') )) -le $DISK_CAP_GB ] || continue
      mv $f $Q/running/$t.task.j$ID 2>/dev/null && { echo $Q/running/$t.task.j$ID; return; }
    done
  done
}
locked() {      # one worker at a time decides what to start (mkdir is atomic on the shared file system)
  local rc; until mkdir $S/pick.lock 2>/dev/null; do
    [ $(( $(date +%s) - $(stat -c %Y $S/pick.lock 2>/dev/null || date +%s) )) -gt 300 ] && rmdir $S/pick.lock 2>/dev/null
    sleep 3; done
  "$@"; rc=$?; rmdir $S/pick.lock 2>/dev/null; return $rc
}
bump() { mkdir -p $S/count; local n=$(( $(cat $S/count/$1 2>/dev/null || echo 0) + 1 )); echo $n > $S/count/$1; echo $n; }
back() {        # file, task, why: a task that was cut short goes back to the queue; the sixth time it fails instead (returns 1)
  local n; n=$(bump ${2%.task}.stop)
  if [ $n -ge 6 ]; then mv "$1" $Q/failed/$2 2>/dev/null && alert "task ${2%.task} cut short $n times ($3): moved to failed/; see logs/tasks/${2%.task}.log"; return 1
  else mv "$1" $Q/pending/$2 2>/dev/null && log "requeued $2 ($3; $n of 5)"; fi
}
recover() {     # a running task whose worker is gone goes back to the queue
  local f j b b2 age alive alive_ok=0
  alive=$(squeue -h -u "$ME" -t RUNNING,COMPLETING,CONFIGURING -o %i 2>/dev/null) && printf '%s\n' "$alive" | grep -qx "$ID" && alive_ok=1   # trusted only if it lists this job
  for f in $Q/running/*.task.j*; do [ -e "$f" ] || continue
    j=${f##*.j}; b=$(basename ${f%.j*})
    if [ "$j" = "$ID" ]; then back "$f" "$b" "this job was restarted by Slurm"; continue; fi
    b2=$(last_beat $j); age=$(( $(date +%s) - ${b2:-0} ))
    if [ $alive_ok = 1 ] && ! printf '%s\n' "$alive" | grep -qx "$j"; then back "$f" "$b" "job $j is no longer running"
    elif [ $age -gt $(( STALE_MINUTES * 60 )) ]; then back "$f" "$b" "worker $j silent for $age s"; fi
  done
}

submit() {      # lane, begin -> prints the job id. A minimal environment, so nothing of this job leaks into the next. Retries.
  # --comment=accept_cost: Skipjack asks "[BILLING] ... Proceed? [y/N]" on every submission; a job has no terminal to answer,
  # and Skipjack's docs (Job_Submission, "Cost Confirmation") say scripts that submit without a terminal add this comment.
  # The author confirms the cost once, at the terminal, when running submit.sh.
  # The job id is read from sbatch's stdout only (--parsable: "id" or "id;cluster"); the filter's messages go to stderr.
  local out err i jid before new; err=$S/sbatch_err.$ID
  command -v sbatch > /dev/null || { alert "no sbatch on $(hostname): $1 not submitted; run submit.sh again when this job ends"; return 1; }
  before=$( { echo $ID; squeue -h -u "$ME" -n "$1" -o %i 2>/dev/null; } | sort -n | tail -1)
  for i in 1 2 3 4 5; do
    out=$(cd $RUN && env -i HOME="$HOME" USER="$ME" LOGNAME="$ME" PATH="$PATH" LANG=C.UTF-8 ${SLURM_CONF:+SLURM_CONF="$SLURM_CONF"} PALS_ROOT="$RUN" \
      sbatch --parsable -J "$1" --dependency=singleton --begin="$2" --comment=accept_cost -p "$PART" ${QOS:+-q "$QOS"} -A "$ACCT" --gres=gpu:1 -c "$CPUS" \
        --mem="$MEM" -t "$TIME" --requeue --signal=B:USR1@900 -o "$L/slurm/%x_%j.out" --export=ALL $S/worker.sbatch < /dev/null 2> $err)
    jid=$(printf '%s\n' "$out" | grep -E '^[0-9]+(;.*)?$' | tail -1); jid=${jid%%;*}
    if [ -n "$jid" ]; then log "submitted $1 (begin $2): job $jid"; rm -f $err; echo $jid; return 0; fi
    log "sbatch for $1 failed (try $i of 5): $(printf '%s ' "$out"; grep -v -E 'rates\.lua|^\[BILLING\]|^ +(CPU|GPU) hours|^ +Total' $err | tr '\n' ' ' | cut -c1-400)"
    { printf '%s' "$out" | grep -q -i cancel || grep -q -i cancel $err 2> /dev/null; } && break   # the billing filter refused: trying again cannot help
    new=$(squeue -h -u "$ME" -n "$1" -o %i 2>/dev/null | sort -n | tail -1)
    if [ -n "$new" ] && [ "$new" -gt "$before" ] 2>/dev/null; then log "submitted $1 (begin $2): job $new (found in the queue; sbatch's output was lost)"; echo $new; return 0; fi
    [ $i -lt 5 ] && sleep 60
  done
  alert "could not submit $1 in 5 tries; if squeue -n pals-w1,pals-w2,pals-w3 shows no worker, run submit.sh again"; return 1
}
spawn() {       # more tasks ready than workers: start the other lane (or wake it if it sleeps)
  command -v squeue > /dev/null || return 0
  local lane ready st j; ready=$(n_ready)
  for lane in $LANES; do
    [ $ready -gt 0 ] || break; [ "$lane" = "$NAME" ] && continue
    st=$(squeue -h -u "$ME" -n "$lane" -o "%i %T" 2>/dev/null) || continue          # squeue failed: do nothing
    if [ -z "$st" ]; then submit $lane now > /dev/null
    elif ! echo "$st" | grep -q RUNNING; then
      j=$(echo "$st" | head -1 | awk '{print $1}'); scontrol update JobId=$j StartTime=now >> $S/worker.log 2>&1 && log "woke $lane (job $j)"
    else continue; fi
    ready=$((ready - 1))
  done
}

watch_bg() {    # runs "$@" in its own session, writes the heartbeat; stopped by a signal or the time limit -> 200; past CAP_S s -> 124
  setsid "$@" < /dev/null & local pid=$! i rc t0=$(date +%s) over=0
  while kill -0 $pid 2>/dev/null; do
    hb; near_end; [ -n "$SIG" ] && break
    [ -n "${CAP_S:-}" ] && [ $(( $(date +%s) - t0 )) -gt $CAP_S ] && { over=1; break; }
    sleep 10 & wait $! 2>/dev/null
  done
  if { [ -n "$SIG" ] || [ $over = 1 ]; } && kill -0 $pid 2>/dev/null; then
    kill -TERM -- -$pid 2>/dev/null; for i in $(seq 90); do kill -0 $pid 2>/dev/null || break; sleep 1; done
    kill -KILL -- -$pid 2>/dev/null; wait $pid 2>/dev/null; [ $over = 1 ] && [ -z "$SIG" ] && return 124; return 200
  fi
  wait $pid; rc=$?
  [ -n "$SIG" ] && [ $rc != 0 ] && return 200          # Slurm's TERM reached the task itself (cancel, preemption, limit)
  return $rc
}

nap() {         # sleeps $1 s in 10 s steps, writing the heartbeat; returns early on a signal or near the end of the job
  local x; for x in $(seq $(( $1 / 10 ))); do hb; near_end; [ -n "$SIG" ] && return 0; sleep 10 & wait $! 2>/dev/null; done; return 0
}
run_task() {
  local tf=$1 t log m rc=0 i why spent t1; CAP0=0; t=$(basename ${tf%.j*} .task); log=$L/tasks/$t.log; rm -f $S/idle.$NAME
  echo "===== $(date -u +%FT%TZ) job $ID ($NAME) on $(hostname): $t" >> $log; log "start $t"
  for m in $(hdr $tf models); do
    for i in 1 5 15 0; do watch_bg $RUN/venv/bin/python $A/dl.py "$m" >> $log 2>&1; rc=$?; { [ $rc = 0 ] || [ $rc = 200 ] || [ $i = 0 ]; } && break
      nap $(( i * 60 )); [ -n "$SIG" ] && { rc=200; break; }; done
    [ $rc = 0 ] || { [ $rc != 200 ] && rc=201; break; }                # 201: the download failed four times
  done
  if [ $rc = 0 ]; then
    CAP0=$(awk -v h="$(hdr $tf hours)" 'BEGIN {printf "%d", ((h > 0 ? h : 1) * 4 + 6) * 3600}')   # 4 x its estimate + 6 h, over all attempts
    spent=$(cat $S/count/$t.secs 2>/dev/null || echo 0); CAP_S=$(( CAP0 - spent )); [ $CAP_S -lt 60 ] && CAP_S=60
    t1=$(date +%s); watch_bg bash $tf >> $log 2>&1; rc=$?; CAP_S=""
    mkdir -p $S/count; echo $(( spent + $(date +%s) - t1 )) > $S/count/$t.secs
  fi
  for m in $(hdr $tf models); do rm -rf $HF_HOME/hub/models--${m//\//--}; done      # before the task leaves running/
  [ "$(ntask running)" -le 1 ] && rm -rf $HF_HOME/xet
  echo "===== $(date -u +%FT%TZ) exit $rc" >> $log
  if [ $rc = 0 ]; then mv $tf $Q/done/$t.task; log "done $t"
  elif [ $rc = 200 ]; then back $tf $t.task "stopped by the time limit or a signal"
  elif [ $rc = 201 ]; then back $tf $t.task "model download failed" && alert "task $t: model download failed four times; back in the queue: logs/tasks/$t.log"
  else
    why="exit $rc"; [ $rc = 124 ] && why="ran past its cap of $(( CAP0 / 3600 )) h in all"
    if [ "$(bump $t.fail)" -lt 2 ]; then mv $tf $Q/pending/$t.task; alert "task $t failed ($why); trying it once more: logs/tasks/$t.log"
    else mv $tf $Q/failed/$t.task; alert "task $t failed again ($why): moved to failed/; logs/tasks/$t.log"; fi
  fi
}

hb
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>&1 | head -1)
log "start on $(hostname): card [$GPU], $CPU cpus, ${SLURM_MEM_PER_NODE:-?} MB, ends $(date -u -d @$END_S +%FT%TZ), $(used_hours) card-hours used so far; sbatch $(command -v sbatch || echo MISSING), squeue $(command -v squeue || echo MISSING)"
if [ "$(echo "$GPU" | awk -F', *' '{print $2 + 0}')" -lt $MIN_GPU_MIB ]; then
  alert "card [$GPU] is smaller than $MIN_GPU_MIB MiB: nothing run, no worker submitted (check PART in state/slurm.sh)"; hb; exit 0
fi
if [ -z "$(stopping)" ]; then                            # the successor waits behind this job (singleton)
  SUCC=$(squeue -h -u "$ME" -n "$NAME" -t PENDING -o %i 2>/dev/null | head -1)
  if [ -n "$SUCC" ]; then log "successor $SUCC is already queued"; else SUCC=$(submit "$NAME" now); fi
fi
IDLE0=$(date +%s)
while :; do
  hb; near_end
  r=$(stopping); if [ -n "$r" ]; then log "stopping: $r"; FINAL=stop; break; fi
  [ -n "$SIG" ] && break
  recover
  t=$(locked pick)
  if [ -n "$t" ]; then spawn; run_task "$t"; IDLE0=$(date +%s); [ -n "$SIG" ] && break; continue; fi
  np=$(ntask pending); nr=$(ntask running)
  if [ $np = 0 ]; then log "nothing pending"; FINAL=sleep; break; fi
  if [ $nr = 0 ]; then alert "$np pending task(s) cannot start and none is running (failed dependency, or disk): $(cd $Q/pending && ls *.task | tr '\n' ' ')"; FINAL=sleep; break; fi
  if [ $(( $(date +%s) - IDLE0 )) -gt $(( IDLE_MINUTES * 60 )) ]; then log "waited $IDLE_MINUTES min for blocked tasks"; FINAL=sleep; ESC=0; break; fi
  sleep 60 & wait $! 2>/dev/null
done
hb
if [ "$FINAL" = stop ]; then
  [ -n "$SUCC" ] && scancel $SUCC && log "successor $SUCC cancelled (stopping)"
elif [ "$SIG" = TERM ]; then
  log "terminated by Slurm: successor ${SUCC:-none} left as it is"
elif [ "$SIG" = USR1 ]; then
  if [ -n "$SUCC" ]; then log "time limit: successor $SUCC continues at once"; else submit "$NAME" now > /dev/null; fi
elif [ "$FINAL" = sleep ] && [ "${END_WHEN_IDLE:-0}" = 1 ] && [ $ESC = 1 ] && [ "$(ntask running)" = 0 ]; then   # REBUILD 22.52
  [ -n "$SUCC" ] && scancel $SUCC && log "successor $SUCC cancelled"     # queue done (or stuck) and nothing running: the run ends
  echo "$(date -u +%FT%TZ) the run ended (job $ID): queue done or stuck, END_WHEN_IDLE=1; remove this file before submit.sh" > $S/STOP
  log "queue done or stuck and nothing running (END_WHEN_IDLE=1): STOP written, no worker comes back"
elif [ "$FINAL" = sleep ]; then
  if [ "$NAME" = "${LANES%% *}" ]; then                 # the first lane comes back; idle wakes space out to 8 h
    n=0; [ $ESC = 1 ] && { n=$(( $(cat $S/idle.$NAME 2>/dev/null || echo 0) + 1 )); echo $n > $S/idle.$NAME; }
    h=$SLEEP_HOURS; for i in $(seq 2 $n); do h=$(( h * 2 )); [ $h -ge 8 ] && { h=8; break; }; done
    if [ -n "$SUCC" ] && scontrol update JobId=$SUCC StartTime=now+${h}hours >> $S/worker.log 2>&1; then log "successor $SUCC wakes in $h h"
    else [ -n "$SUCC" ] && scancel $SUCC; submit "$NAME" now+${h}hours > /dev/null; fi
  elif [ -n "$SUCC" ]; then scancel $SUCC && log "nothing for $NAME: successor $SUCC cancelled"; fi
fi
log "end; $(used_hours) card-hours used in all"

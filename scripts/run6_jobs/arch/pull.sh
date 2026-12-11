#!/bin/bash
# GPU run 6 on the ARCH cluster: copy the outputs back to the laptop (run from the repository root, on the laptop).
#   bash scripts/run6_jobs/arch/pull.sh            # outputs so far; never overwrites a local file that differs
#   bash scripts/run6_jobs/arch/pull.sh --final    # the same, then lists what may be deleted on the cluster (deletes nothing)
# What comes back: every run folder of run 6 (exp_policy_wm/*/v71_letters_c73t_*: 0.05 and 0.3, adapters included), run6/
# (untrained trees, read-outs of the post-training stages and of the Qwen models, first-question preferences), and the
# queue, worker log and task logs into data/belief/private/v71/run6/arch/. Not copied: the environment and model weights.
set -euo pipefail
R=$(git rev-parse --show-toplevel); V=$R/data/belief/private/v71
T=$(mktemp -d "${TMPDIR:-/tmp}/pals_pull.XXXXXX"); trap 'rm -rf "$T"' EXIT
C=${PALS_CLUSTER_RUN:-/home/jhu/eleow1/scratch_ajoshi34/eleow1/pals_run6}   # the run folder on the cluster (real path; the sandbox shows it as is)
"$R/remote.sh" 'cd '"$C"' && { tar -cf - --warning=no-file-changed --ignore-failed-read --exclude="*.tmp" --exclude="*/ckpt" $(ls -d pals/data/belief/private/v71/exp_policy_wm/*/v71_letters_c73t_* pals/data/belief/private/v71/run6 state logs 2>/dev/null); [ $? -le 1 ]; }' | tar -xf - -C "$T"
[ -d "$T/state" ] || { echo "nothing came back from the cluster"; exit 1; }
mkdir -p "$T/pals/data/belief/private/v71"
conflicts=0
while IFS= read -r f; do                                   # a file that exists here with other content is kept and reported
  dst=$V/${f#$T/pals/data/belief/private/v71/}
  if [ -e "$dst" ] && ! cmp -s "$f" "$dst"; then
    case "$f" in *.part.json|*/result.json|*/final_*.json|*/untrained_*.json|*/readout*.json|*/h12_root*.json|*/timing*.json|*/facts.json|*/weights.pt|*/ckpt/*|*/wmcheck.json|*/wm_read_*.json|*/run6/answer/*|*/run6/free/*|*/run6/unused_read/*) cp "$f" "$dst" ;;  # outputs that grow while a job runs
      *) echo "KEPT LOCAL (differs from the cluster): $dst"; conflicts=$((conflicts + 1)) ;; esac
  elif [ ! -e "$dst" ]; then mkdir -p "$(dirname "$dst")"; cp "$f" "$dst"; fi
done < <(find "$T/pals/data/belief/private/v71" -type f)
mkdir -p "$V/run6/arch"; rsync -a "$T/state" "$T/logs" "$V/run6/arch/"
echo "copied into $V ($conflicts kept local); queue: done $(ls "$T/state/queue/done" 2>/dev/null | wc -l | tr -d ' '), pending $(ls "$T/state/queue/pending" 2>/dev/null | wc -l | tr -d ' '), running $(ls "$T/state/queue/running" 2>/dev/null | wc -l | tr -d ' '), failed $(ls "$T/state/queue/failed" 2>/dev/null | wc -l | tr -d ' ')"
if [ "${1:-}" = "--final" ]; then
  echo "Everything is copied. On the cluster, after the author's go-ahead: rm -rf $C (inside ./remote.sh)"
fi

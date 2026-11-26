#!/bin/bash
# The section-22 GPU run (docs/BELIEF_REBUILD.md 22.2), in order; finished steps are skipped, so it can be restarted.
# Usage: bash scripts/prelim/policy_wm_gpu.sh [HF_MODEL] [PASSES]
# Environment (all optional; the Colab driver sets them from the bundle's manifest, REBUILD 22.6):
#   ARMS="dpo_W_anchor head_frozen"     arms to run, in this order (default: all seven)
#   ARM_PASSES="dpo_W_anchor:7 head_frozen:4"   passes per arm (default PASSES); training ends earlier by --patience
#   ACCUM=2  episodes per optimiser step      EVAL_CHUNK=32  candidates per chunk while scoring
#   GAMMA=4.0  use this sharpness exponent and read the world model of 40 development worlds only (skips the preview)
#   READOUT=letters  the read-out (default: the one with the higher fact-check AUC)
set -euo pipefail
M=${1:-allenai/Olmo-3-7B-Instruct}; PASSES=${2:-6}; export PYTHONPATH=src
P="python scripts/prelim/policy_wm_exp.py --cand-chunk 8"; D=data/belief/private/v71/exp_policy_wm/$(basename "$M")
ARMS=${ARMS:-"head_frozen distill_W dpo_W distill_M dpo_M distill_W_anchor dpo_W_anchor"}
EXTRA="--accum ${ACCUM:-4}"; [ -n "${EVAL_CHUNK:-}" ] && EXTRA="$EXTRA --eval-chunk $EVAL_CHUNK"
passes() { local n=$2; for kv in ${ARM_PASSES:-}; do [ "${kv%%:*}" = "$1" ] && n=${kv##*:}; done; echo "$n"; }
compare() {  # compare OUT_DIR PASSES ARGS...: steps 1-3 for one world set and read-out
  local O=$1 N=$2; shift 2
  mkdir -p "$O"; [ -f "$O/root_q.json" ] || { [ -f data/belief/private/v71/exp_build/root_q.json ] && cp data/belief/private/v71/exp_build/root_q.json "$O/root_q.json"; } || true
  [ -n "${GAMMA:-}" ] || [ -f "$O/preview.json" ] || $P preview --model "$M" --device cuda "$@"   # 1: the section-21 rules on 12 training worlds (only the _M arms need it)
  [ -f "$O/base.json" ] || $P base --model "$M" --device cuda ${GAMMA:+--gamma $GAMMA} ${EVAL_CHUNK:+--eval-chunk $EVAL_CHUNK} "$@"   # 2: the base world model, tau_ref, sharpness
  for ARM in $ARMS; do
    [ -f "$O/$ARM/result.json" ] || $P train --arm "$ARM" --passes "$(passes "$ARM" "$N")" $EXTRA --model "$M" --device cuda "$@" 2>&1 | tee -a "$O/$ARM.log"
  done
  $P report --model "$M" "$@" | tee "$O/report.txt"
}
[ -f "$D/facts.json" ] || $P facts --model "$M" --device cuda                       # 0: is the read-out a valid instrument
read -r R VALID <<< "$(python -c "
import json; f = json.load(open('$D/facts.json')); ok = lambda k: f[k]['within_question_auc'] >= 0.85 and f[k]['info_fact_questions'] >= 5.0 * f[k]['info_small_talk']
print(max(('letters', 'text'), key=lambda k: f[k]['within_question_auc']), int(ok('letters') or ok('text')))")"
R=${READOUT:-$R}   # READOUT overrides the higher-AUC choice (2026-11-13: letters; the text read-out is swamped by answer wording on v7.1, REBUILD 22.4)
compare "$D/v71_$R" "$PASSES" --readout "$R"
if [ "$VALID" = 0 ]; then                                                           # neither person-framed read-out is valid: the stated fallback
  echo "letters and text both fail the fact check: repeating on the simple worlds with the direct read-out"
  compare "$D/simple_direct" 3 --world-set simple --readout direct
fi
tar czf policy_wm_results.tar.gz "$D"; echo "download policy_wm_results.tar.gz"

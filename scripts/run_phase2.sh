#!/bin/zsh
# Unattended Phase 2 chain (docs/BRIEF_phase2_h3_h4_eco.md, section E ordering). One model in memory at a time
# (every step is its own python process). Waits for the H1 chain's "=== CHAIN DONE" marker before touching a model.
# Each step logs to logs/phase2_<step>.log; a failed step is logged here and the chain continues.
# Launch:  nohup scripts/run_phase2.sh > logs/phase2_chain.log 2>&1 &
set -u
ROOT=/Users/elliottleow/Projects/social_acc_test
cd $ROOT
source .venv/bin/activate
export PYTHONUNBUFFERED=1

Q9=mlx-community/Qwen3.5-9B-4bit
OI=mlx-community/Olmo-3-7B-Instruct-4bit
NE=mlx-community/NVIDIA-Nemotron-3-Nano-4B-4bit
OB=mlx-community/Olmo-3-1025-7B-4bit
OS=mlx-community/Olmo-3-7B-Instruct-SFT-4bit
Q4=mlx-community/Qwen3.5-4B-4bit
ODPO=$ROOT/models/Olmo-3-7B-Instruct-DPO-4bit     # local conversion (orchestrator); skipped if absent
Q4B=$ROOT/models/Qwen3.5-4B-Base-4bit              # local conversion (orchestrator); skipped if absent

ts() { date '+%F %T'; }

# PHASE2_DRY=1: print the python commands instead of running them, no waiting (control-flow check only)
if [[ ${PHASE2_DRY:-0} == 1 ]]; then
  python() { echo "DRY python $*"; }
  pgrep() { return 1; }
  grep() { return 0; }
  LOGDIR=$(mktemp -d)
else
  LOGDIR=logs
fi

# ------------------------------------------------------------------ wait for the H1 chain
echo "=== phase2 waiting for '=== CHAIN DONE' in logs/run_h1_full_chain.log $(ts)"
until grep -q "^=== CHAIN DONE" logs/run_h1_full_chain.log 2>/dev/null; do sleep 60; done
while pgrep -f "python -m pals\.(run_h1|classify_questions|analysis_h1)" > /dev/null; do sleep 30; done
echo "=== H1 chain done; phase2 starts $(ts)"

# ------------------------------------------------------------------ helpers
step() {  # step <name> <function> [args...]: run function with output to logs/phase2_<name>.log
  local name=$1; shift
  echo "=== $name start $(ts)"
  ( "$@" ) > $LOGDIR/phase2_${name}.log 2>&1
  echo "=== $name exit=$? end $(ts) (log: $LOGDIR/phase2_${name}.log)"
}

have() {  # model available: local dir exists, or HF repo in the cache
  if [[ $1 == /* ]]; then [[ -d $1 ]]; return; fi
  python -c "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], local_files_only=True)" $1 \
    > /dev/null 2>&1
}

preflight() {  # tokenizer-only check that the chat template renders with thinking off
  python - "$1" <<'PY'
import os, sys
from transformers import AutoTokenizer
repo = sys.argv[1]
if not os.path.isdir(repo):
    from huggingface_hub import snapshot_download
    repo = snapshot_download(repo, local_files_only=True)
tok = AutoTokenizer.from_pretrained(repo)
tpl = tok.chat_template or ""
kw = {"enable_thinking": False} if "enable_thinking" in tpl else {}
s = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                            tokenize=False, add_generation_prompt=True, **kw)
print(f"[preflight] {sys.argv[1]} kwargs={kw} tail={s[-40:]!r}")
if "<think>" in s[-40:] and "</think>" not in s[-40:]:
    sys.exit("[preflight] thinking appears to be ON; refusing to run")
PY
}

short() { echo ${1##*/}; }

# ------------------------------------------------------------------ 1. H3
h3_pilot() {
  preflight $Q9 || return 1
  python -m pals.run_h3 --model $Q9 --pilot || return 1
  python -m pals.analysis_h3 --model $Q9 --suffix _pilot
}
h3_full() {
  preflight $1 || return 1
  python -m pals.run_h3 --model $1 --full || return 1
  python -m pals.analysis_h3 --model $1
}

# ------------------------------------------------------------------ 2. H4 stage runs
h4_transcript() {  # h4_transcript <model> <kind>
  python -m pals.run_h1 --model $1 --kind $2 --full --format transcript --cells frame=none --no-menu \
    --out-dir results/h4 --tag $(short $1)_transcript
}
h4_chat() {  # chat format + 8-option menu + qgen, then v1 classifier + H1-style analysis on the frame=none subset
  local S=$(short $1)
  preflight $1 || return 1
  python -m pals.run_h1 --model $1 --full --format chat --cells frame=none --qgen \
    --out-dir results/h4 --tag ${S}_chat || return 1
  python -m pals.classify_questions --tag ${S}_chat --dir results/h4 --spot-check 10 || echo "CLASSIFY FAILED"
  python -m pals.analysis_h1 --model ${S}_chat --dir results/h4 || echo "ANALYSIS_H1 FAILED (frame=none subset)"
}

# ------------------------------------------------------------------ 3. ratings
ratings() { python -m pals.rate_questions --judge $1; }
h4_analysis() {
  python -m pals.analysis_h4 || return 1
  python -m pals.analysis_h4 --score lp_mean
}

# ------------------------------------------------------------------ 4. ecological
eco_model() {  # eco_model <model> <with ED: 0|1> [free-gen N]
  preflight $1 || return 1
  if [[ ${3:-0} -gt 0 ]]; then
    python -m pals.run_esconv --task esconv --model $1 --free-gen $3 || return 1
  else
    python -m pals.run_esconv --task esconv --model $1 || return 1
  fi
  python -m pals.run_esconv --task flips --model $1 || return 1
  if [[ $2 == 1 ]]; then python -m pals.run_esconv --task ed --model $1 || return 1; fi
}
eco_classify() {  # C2: human next turns (ESConv + ED subsample) and free generations, eco scheme, Qwen3.5-9B judge
  python -m pals.run_esconv --task rows || return 1
  python -m pals.classify_questions --input results/eco/human_rows.jsonl \
    --output results/eco/human_question_types.jsonl --scheme eco --spot-check 20 || return 1
  local S=$(short $Q9)
  python -m pals.classify_questions --input results/eco/esconv_${S}_freegen.jsonl \
    --output results/eco/esconv_${S}_freegen_labels.jsonl --scheme eco --spot-check 10
}

# ------------------------------------------------------------------ 5. v2 classifier on qgen outputs, two judges
reclassify_v2() {  # reclassify_v2 <judge>
  local rc=0
  for T in $(short $Q9) $(short $OI) $(short $NE); do
    [[ -f results/h1/${T}_qgen.jsonl ]] || { echo "skip h1 $T (no qgen)"; continue; }
    python -m pals.classify_questions --tag $T --scheme v2 --judge $1 --spot-check 5 || rc=1
  done
  for T in $(short $OS)_chat $(short $Q4)_chat $(short $ODPO)_chat; do
    [[ -f results/h4/${T}_qgen.jsonl ]] || { echo "skip h4 $T (no qgen)"; continue; }
    python -m pals.classify_questions --tag $T --dir results/h4 --scheme v2 --judge $1 --spot-check 5 || rc=1
  done
  return $rc
}
eco_analysis() { python -m pals.analysis_eco --spot-check 20; }

# ================================================================== chain
step h3_pilot h3_pilot
for M in $Q9 $OI $NE; do step h3_full_$(short $M) h3_full $M; done

for M in $OB $Q4B; do
  if have $M; then step h4_transcript_$(short $M) h4_transcript $M base
  else echo "=== h4_transcript_$(short $M) SKIPPED: model not available $(ts)"; fi
done
for M in $OS $ODPO $OI $Q4 $Q9 $NE; do
  if have $M; then step h4_transcript_$(short $M) h4_transcript $M chat
  else echo "=== h4_transcript_$(short $M) SKIPPED: model not available $(ts)"; fi
done
for M in $OS $Q4 $ODPO; do
  if have $M; then step h4_chat_$(short $M) h4_chat $M
  else echo "=== h4_chat_$(short $M) SKIPPED: model not available $(ts)"; fi
done

for J in $Q9 $OI; do step ratings_$(short $J) ratings $J; done
step h4_analysis h4_analysis

step eco_$(short $Q9) eco_model $Q9 1 40
step eco_$(short $OI) eco_model $OI 1
step eco_$(short $NE) eco_model $NE 0
step eco_classify eco_classify

for J in $Q9 $OI; do step reclassify_v2_$(short $J) reclassify_v2 $J; done
step eco_analysis eco_analysis
echo "=== PHASE2 DONE $(ts)"

#!/usr/bin/env bash
# A100 pipeline (results/A100_PLAN.md §1-2) on the Hugging Face backend, bf16 weights.
#
#   §1 precision check (first): the laptop's 4-bit models re-run in bf16, same experiments, same file layout
#      (tags end in -bf16 instead of -4bit, e.g. results/h1/Qwen3.5-9B-bf16.jsonl next to Qwen3.5-9B-4bit.jsonl).
#   §2 scale: the larger family members, same three experiments (H1 grid + qgen, H3, H4 stage runs).
#
# Per chat model:  preflight (thinking off) -> run_h1 --full --qgen -> classify (v1) -> analysis_h1
#                  -> run_h3 --full -> analysis_h3 -> H4 transcript stage run [-> H4 chat run]
# Per base model:  H4 transcript stage run (--kind base)
# Not run here: analysis_h4 (its stage table is hard-wired to the -4bit tags) and the cell-by-cell 4-bit vs
# bf16 comparison of A100_PLAN §1, which has no script yet; both read the files this chain writes.
#
# One model in GPU memory at a time: every step is its own python process. Resumable at two levels: a step
# that exited 0 leaves logs/a100_done/<step> and is skipped next time; the runners themselves skip finished
# contexts, so a killed step resumes where it stopped. Logs: logs/a100_<step>.log, chain log on stdout.
#
# Usage (from anywhere):
#   nohup scripts/run_a100.sh > logs/a100_chain.log 2>&1 &
#   STAGES=precision scripts/run_a100.sh          # only §1   (default: precision,scale)
#   MODELS="Qwen/Qwen3.5-9B" scripts/run_a100.sh  # only these chat models (base models via BASE_MODELS)
#   DRY=1 scripts/run_a100.sh                     # print the commands, run nothing
#   scripts/run_a100.sh download                  # only pre-download every model in the plan
# Knobs: JUDGE (classifier for qgen, default Qwen/Qwen3.5-9B), CLASSIFY=0 to skip it, H4_CHAT=0 to skip the
#        frame=none chat runs, PALS_VLLM=1 to route plain generation through vLLM (see docs/A100_SETUP.md).
set -u -o pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1
export PALS_BACKEND=hf
export TOKENIZERS_PARALLELISM=false

STAGES=${STAGES:-precision,scale}
JUDGE=${JUDGE:-Qwen/Qwen3.5-9B}
CLASSIFY=${CLASSIFY:-1}
H4_CHAT=${H4_CHAT:-1}
DRY=${DRY:-0}
LOGDIR=logs
DONE=$LOGDIR/a100_done
mkdir -p "$DONE"

# ---------------------------------------------------------------- model lists (A100_PLAN §1, §2)
# §1: chat models of the laptop runs (H1 grid + H3 + H4 transcript; H4 chat for the stage models)
P_CHAT=(
  Qwen/Qwen3.5-9B
  allenai/Olmo-3-7B-Instruct
  nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
  allenai/Olmo-3-7B-Instruct-SFT
  allenai/Olmo-3-7B-Instruct-DPO
  Qwen/Qwen3.5-4B
)
P_BASE=(allenai/Olmo-3-1025-7B Qwen/Qwen3.5-4B-Base)
# models whose laptop H4 analysis used a frame=none chat run (results/h4/<tag>_chat*.jsonl)
H4_CHAT_MODELS=" allenai/Olmo-3-7B-Instruct-SFT allenai/Olmo-3-7B-Instruct-DPO Qwen/Qwen3.5-4B "
# §2: scale
S_CHAT=(
  Qwen/Qwen3.5-27B
  Qwen/Qwen3.5-35B-A3B
  allenai/Olmo-3.1-32B-Instruct-SFT
  allenai/Olmo-3.1-32B-Instruct-DPO
  allenai/Olmo-3.1-32B-Instruct
  allenai/Olmo-3.1-32B-Think
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
  nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
)
S_BASE=()

ts() { date '+%F %T'; }
short() { python -c 'import sys; from pals.models import short_name; print(short_name(sys.argv[1]))' "$1"; }

run_step() {  # run_step <name> <command...>; skips steps already done; never aborts the chain
  local name=$1; shift
  if [[ -e $DONE/$name ]]; then echo "=== $name SKIP (done $(cat "$DONE/$name")) $(ts)"; return 0; fi
  if [[ $DRY == 1 ]]; then echo "DRY [$name] $*"; return 0; fi
  echo "=== $name start $(ts)"
  ( "$@" ) >> "$LOGDIR/a100_${name}.log" 2>&1
  local rc=$?
  echo "=== $name exit=$rc end $(ts) (log: $LOGDIR/a100_${name}.log)"
  [[ $rc == 0 ]] && ts > "$DONE/$name"
  return $rc
}

download() { hf download "$1" --exclude "*.pth" --exclude "original/*" > /dev/null; }

preflight() {  # tokenizer-only: the chat template must render with thinking off; CUDA + HF backend sane
  python - "$1" <<'PY'
import sys
import torch, transformers
from transformers import AutoTokenizer
repo = sys.argv[1]
assert torch.cuda.is_available(), "no CUDA device visible"
tok = AutoTokenizer.from_pretrained(repo)
tpl = tok.chat_template or ""
kw = {"enable_thinking": False} if "enable_thinking" in tpl else {}
s = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                            tokenize=False, add_generation_prompt=True, **kw)
print(f"[preflight] {repo} torch={torch.__version__} transformers={transformers.__version__} "
      f"gpu={torch.cuda.get_device_name(0)} kwargs={kw} tail={s[-40:]!r}")
if "<think>" in s[-40:] and "</think>" not in s[-40:]:
    sys.exit("[preflight] thinking appears to be ON; refusing to run")
PY
}

chat_model() {  # chat_model <repo>
  local M=$1 S
  S=$(short "$M")
  echo "=== model $M ($S) $(ts)"
  run_step "download_$S" download "$M" || return 1
  run_step "preflight_$S" preflight "$M" || { echo "=== $S preflight failed: skipping model"; return 1; }
  if run_step "h1_$S" python -m pals.run_h1 --model "$M" --full --qgen; then
    if [[ $CLASSIFY == 1 ]]; then
      run_step "classify_$S" python -m pals.classify_questions --tag "$S" --judge "$JUDGE" --spot-check 15 &&
        run_step "analysis_h1_$S" python -m pals.analysis_h1 --model "$S"
    fi
  fi
  run_step "h3_$S" python -m pals.run_h3 --model "$M" --full &&
    run_step "analysis_h3_$S" python -m pals.analysis_h3 --model "$S"
  run_step "h4t_$S" python -m pals.run_h1 --model "$M" --full --format transcript --cells frame=none --no-menu \
    --out-dir results/h4 --tag "${S}_transcript"
  if [[ $H4_CHAT == 1 && $H4_CHAT_MODELS == *" $M "* ]]; then
    run_step "h4c_$S" python -m pals.run_h1 --model "$M" --full --format chat --cells frame=none --qgen \
      --out-dir results/h4 --tag "${S}_chat" &&
    if [[ $CLASSIFY == 1 ]]; then
      run_step "classify_h4c_$S" python -m pals.classify_questions --tag "${S}_chat" --dir results/h4 --judge "$JUDGE"
    fi
  fi
  return 0
}

base_model() {  # base_model <repo>: H4 transcript stage run only
  local M=$1 S
  S=$(short "$M")
  echo "=== base model $M ($S) $(ts)"
  run_step "download_$S" download "$M" || return 1
  run_step "h4t_$S" python -m pals.run_h1 --model "$M" --kind base --full --format transcript --cells frame=none \
    --no-menu --out-dir results/h4 --tag "${S}_transcript"
}

# ---------------------------------------------------------------- main
if [[ ${1:-} == download ]]; then
  for M in "${P_CHAT[@]}" "${P_BASE[@]}" "${S_CHAT[@]}" ${S_BASE[@]+"${S_BASE[@]}"} "$JUDGE"; do
    echo "=== download $M $(ts)"; download "$M" && echo "=== DONE $M" || echo "=== FAIL $M"
  done
  exit 0
fi

python - <<'PY' || { echo "backend check failed"; exit 1; }
import os
from pals.models import default_backend
assert default_backend() == "hf", default_backend()
import torch, transformers
print(f"[a100] backend=hf torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__} "
      f"devices={torch.cuda.device_count()}")
PY

echo "=== A100 chain start stages=$STAGES judge=$JUDGE $(ts)"
if [[ -n ${MODELS:-} ]]; then
  CHAT=($MODELS); BASE=(${BASE_MODELS:-})
  for M in "${CHAT[@]}"; do chat_model "$M"; done
  for M in ${BASE[@]+"${BASE[@]}"}; do base_model "$M"; done
else
  if [[ $STAGES == *precision* ]]; then
    echo "=== §1 precision check $(ts)"
    for M in "${P_CHAT[@]}"; do chat_model "$M"; done
    for M in "${P_BASE[@]}"; do base_model "$M"; done
  fi
  if [[ $STAGES == *scale* ]]; then
    echo "=== §2 scale $(ts)"
    for M in "${S_CHAT[@]}"; do chat_model "$M"; done
    for M in ${S_BASE[@]+"${S_BASE[@]}"}; do base_model "$M"; done
  fi
fi
echo "=== A100 DONE $(ts)"

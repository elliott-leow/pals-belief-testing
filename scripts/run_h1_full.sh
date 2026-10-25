#!/bin/zsh
# Unattended H1/H2 full grid (BRIEF_phase1b_echo_fix.md §5.2). One model in memory at a time.
# Per model: run_h1 --full --qgen (resumes any pilot rows) -> classifier (Qwen3.5-9B judge) -> analysis_h1.
# A failure on one model is logged and the chain moves on. Launch:
#   nohup scripts/run_h1_full.sh > logs/run_h1_full_chain.log 2>&1 &
set -u
ROOT=/Users/elliottleow/Projects/social_acc_test
cd $ROOT
source .venv/bin/activate
export PYTHONUNBUFFERED=1
MODELS=(mlx-community/Qwen3.5-9B-4bit mlx-community/Olmo-3-7B-Instruct-4bit mlx-community/NVIDIA-Nemotron-3-Nano-4B-4bit)
NEEDS_DOWNLOAD_GUARD=(mlx-community/NVIDIA-Nemotron-3-Nano-4B-4bit)

preflight() {  # tokenizer-only check that the chat template renders with thinking off
  python - "$1" <<'PY'
import sys
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
repo = sys.argv[1]
tok = AutoTokenizer.from_pretrained(snapshot_download(repo, local_files_only=True))
tpl = tok.chat_template or ""
kw = {"enable_thinking": False} if "enable_thinking" in tpl else {}
s = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                            tokenize=False, add_generation_prompt=True, **kw)
tail = s[-40:]
print(f"[preflight] {repo} kwargs={kw} tail={tail!r}")
if "<think>" in tail and "</think>" not in tail:
    sys.exit("[preflight] thinking appears to be ON; refusing to run")
PY
}

for M in $MODELS; do
  S=${M##*/}
  LOG=logs/run_h1_full_${S}.log
  echo "=== $M start $(date '+%F %T')"
  if (( ${NEEDS_DOWNLOAD_GUARD[(Ie)$M]} )); then
    if ! grep -q "^DONE $M " logs/download_models.log; then
      echo "=== $M SKIPPED: download not DONE in logs/download_models.log $(date '+%F %T')"
      continue
    fi
  fi
  (
    preflight $M || { echo "PREFLIGHT FAILED"; exit 1; }
    python -m pals.run_h1 --model $M --full --qgen || { echo "RUN FAILED"; exit 1; }
    python -m pals.classify_questions --tag $S --spot-check 15 || { echo "CLASSIFY FAILED"; exit 1; }
    python -m pals.analysis_h1 --model $M || { echo "ANALYSIS FAILED"; exit 1; }
  ) > $LOG 2>&1
  echo "=== $M exit=$? end $(date '+%F %T') (log: $LOG)"
done
echo "=== CHAIN DONE $(date '+%F %T')"

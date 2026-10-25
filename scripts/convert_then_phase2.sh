#!/bin/zsh
# Wait for the H1 chain, convert bf16 checkpoints to 4-bit MLX while nothing else is on the GPU, then start phase 2.
cd /Users/elliottleow/Projects/social_acc_test
source .venv/bin/activate
ts() { date '+%F %T' }
echo "=== convert waiting for CHAIN DONE $(ts)"
until grep -q "^=== CHAIN DONE" logs/run_h1_full_chain.log 2>/dev/null; do sleep 30; done
convert_one() {  # $1 = HF repo, $2 = local output dir
  if [[ -d $2 && -f $2/config.json ]]; then echo "=== $2 exists, skip $(ts)"; return; fi
  if ! python -c "from huggingface_hub import snapshot_download as s; s('$1', local_files_only=True)" >/dev/null 2>&1; then echo "=== $1 not downloaded, skip $(ts)"; return; fi
  echo "=== converting $1 -> $2 $(ts)"
  rm -rf $2.tmp
  if python -m mlx_lm convert --hf-path $1 --mlx-path $2.tmp -q --q-bits 4 --q-group-size 64 > logs/convert_$(basename $2).log 2>&1; then mv $2.tmp $2; echo "=== DONE $2 $(ts)"; else echo "=== FAIL $2 $(ts) (see logs/convert_$(basename $2).log)"; fi
}
convert_one Qwen/Qwen3.5-4B-Base models/Qwen3.5-4B-Base-4bit
convert_one allenai/Olmo-3-7B-Instruct-DPO models/Olmo-3-7B-Instruct-DPO-4bit
echo "=== CONVERSIONS DONE $(ts)"
exec scripts/run_phase2.sh

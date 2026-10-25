#!/bin/zsh
# Quantization-sensitivity check: 8-bit Qwen3.5-9B and bf16 Qwen3.5-4B vs their 4-bit runs (H1 frame-none grid + H3).
cd /Users/elliottleow/Projects/social_acc_test
source .venv/bin/activate
export PYTHONUNBUFFERED=1
ts() { date '+%F %T' }
for m in mlx-community/Qwen3.5-9B-8bit mlx-community/Qwen3.5-4B-bf16; do
  echo "=== download $m start $(ts)"; uvx --from huggingface_hub hf download "$m" > logs/download_quant_$(basename $m).log 2>&1 && echo "=== DONE download $m $(ts)" || echo "=== FAIL download $m $(ts)"
done
until grep -q "^=== FOLLOWUPS DONE" logs/followups_chain.log 2>/dev/null; do sleep 60; done
while pgrep -f "python -m pals\." >/dev/null; do sleep 30; done
for m in mlx-community/Qwen3.5-9B-8bit mlx-community/Qwen3.5-4B-bf16; do
  S=${m##*/}
  echo "=== h1_$S start $(ts)"; python -m pals.run_h1 --model $m --full --qgen --cells frame=none --tag quant > logs/quant_h1_$S.log 2>&1; echo "=== exit=$? end $(ts)"
  echo "=== h3_$S start $(ts)"; python -m pals.run_h3 --model $m --full > logs/quant_h3_$S.log 2>&1; echo "=== exit=$? end $(ts)"
  python -m pals.analysis_h3 --model $m > logs/quant_h3_analysis_$S.log 2>&1
done
echo "=== QUANT CHECK DONE $(ts)"

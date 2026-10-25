#!/usr/bin/env bash
# Information-seeking RL on one A100 (docs/INFO_RL_DESIGN.md). Same conventions as scripts/run_a100.sh:
# every step is its own python process, a step that exited 0 leaves logs/info_rl_done/<step> and is skipped next
# time, the trainer itself resumes from <run>/latest, logs go to logs/info_rl_<step>.log.
#
#   nohup scripts/run_info_rl.sh > logs/info_rl_chain.log 2>&1 &
#   TIER=1 scripts/run_info_rl.sh        # only tier 1 (default: 1,2,3; tiers are ordered by evidential value)
#   DRY=1 scripts/run_info_rl.sh         # print the commands, run nothing
#   FORCE=1 ...                          # train even if a gate fails (judge calibration, RM quality)
#   STEPS=3 ...                          # override training steps for every arm (smoke on the A100)
#
# Tier 1 (core claim, ~20 GPU-h): gates, baselines (SFT / DPO / Instruct, prompting baseline), A_info s0,
#        B_lam10 s0 (acceptability only), B_lam05 s0, N_null s0.
# Tier 2 (robustness, ~25 GPU-h): A_info s1 s2, B_lam05 s1 s2, D_info_from_rl, C_react, C_pen.
# Tier 3 (extensions, ~20 GPU-h): E_accuracy (+ H3 battery), B_lam025, B_lam075, B_lam10 s1.
# Laptop afterwards: rsync results/info_rl back, `python -m pals.rl_eval audit-tasks`, blind Sonnet audit,
# `python -m pals.rl_eval audit-import`, `python -m pals.analysis_info_rl`.
set -u -o pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PALS_BACKEND=hf TOKENIZERS_PARALLELISM=false

TIER=${TIER:-1,2,3}
JUDGE=${JUDGE:-Qwen/Qwen3.5-9B}
DRY=${DRY:-0}
FORCE=${FORCE:-0}
STEPS=${STEPS:-}
KEEP_MERGED=${KEEP_MERGED:-0}
LMEVAL=${LMEVAL:-1}
LOGDIR=logs
DONE=$LOGDIR/info_rl_done
mkdir -p "$DONE"
SFT=allenai/Olmo-3-7B-Instruct-SFT
DPO=allenai/Olmo-3-7B-Instruct-DPO
RL=allenai/Olmo-3-7B-Instruct
RM_BASE=MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli

ts() { date '+%F %T'; }
run_step() {  # run_step <name> <command...>
  local name=$1; shift
  if [[ -e $DONE/$name ]]; then echo "=== $name SKIP (done $(cat "$DONE/$name"))"; return 0; fi
  if [[ $DRY == 1 ]]; then echo "DRY [$name] $*"; return 0; fi
  echo "=== $name start $(ts)"
  ( "$@" ) >> "$LOGDIR/info_rl_${name}.log" 2>&1
  local rc=$?
  echo "=== $name exit=$rc end $(ts) (log: $LOGDIR/info_rl_${name}.log)"
  [[ $rc == 0 ]] && ts > "$DONE/$name"
  return $rc
}
tier() { [[ ",$TIER," == *",$1,"* ]]; }

gate_judge() {  # judge calibration against blind Sonnet operator codes (min_conf 0.5)
  python - <<'PY'
import json, sys
from pals import RESULTS
c = json.loads((RESULTS / "info_rl" / "qop_calibration.json").read_text())["0.5"]
print(f"[gate] judge evidence agreement {c['evidence']:.3f} (>= 0.80), info-op precision {c['precision']:.3f} (>= 0.75)")
sys.exit(0 if c["evidence"] >= 0.80 and c["precision"] >= 0.75 else 1)
PY
}
gate_rm() {
  python - <<'PY'
import json, sys
from pals import ROOT
r = json.loads((ROOT / "models" / "accept_rm" / "report.json").read_text())
print(f"[gate] RM scenario-grouped CV Spearman {r['cv_spearman']:.3f} (>= 0.55; Sonnet test-retest ICC 0.76)")
sys.exit(0 if r["cv_spearman"] >= 0.55 else 1)
PY
}

preflight() {
  python - <<'PY'
import torch, transformers, peft
from transformers import AutoTokenizer
assert torch.cuda.is_available(), "no CUDA device"
for repo in ("allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct"):
    tok = AutoTokenizer.from_pretrained(repo)
    s = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                                tokenize=False, add_generation_prompt=True)
    assert "S" in s and "U" in s, repo
    print(f"[preflight] {repo} tail={s[-60:]!r}")
free, total = torch.cuda.mem_get_info()
print(f"[preflight] torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__} "
      f"gpu={torch.cuda.get_device_name(0)} mem={total / 2**30:.0f} GiB")
if total < 70 * 2**30:
    print("[preflight] WARNING: < 80 GB card: set JUDGE=Qwen/Qwen3.5-4B and micro_batch 8 (docs §8)")
PY
}

train_arm() {  # train_arm <config> <seed>
  local cfg=$1 seed=$2 name
  name=$(basename "$cfg" .yaml)_s$seed
  local extra=()
  [[ -n $STEPS ]] && extra=(--steps "$STEPS")
  run_step "train_$name" python -m pals.grpo --config "$cfg" --out "results/info_rl/$name" \
    --set seed="$seed" name="$name" classifier.repo="$JUDGE" ${extra[@]+"${extra[@]}"}
}

eval_arm() {  # eval_arm <arm> <base> <adapter|none> [system] [h3]
  local arm=$1 base=$2 adapter=$3 system=${4:-default} h3=${5:-0} model
  if [[ $adapter == none ]]; then model=$base; else
    run_step "merge_$arm" python -m pals.rl_eval merge --arm "$arm" --base "$base" --adapter "$adapter" || return 1
    model=models/merged/$arm
  fi
  run_step "gen_$arm" python -m pals.rl_eval gen --arm "$arm" --model "$model" --system "$system" &&
    run_step "score_$arm" python -m pals.rl_eval score --arm "$arm" --judge "$JUDGE"
  if [[ $system == default ]]; then
    run_step "menu_$arm" python -m pals.run_h1 --model "$model" --full --format chat --cells frame=none --qgen \
      --out-dir "results/info_rl/eval/$arm/menu" --tag "$arm"
    run_step "esconv_$arm" python -m pals.run_esconv --task esconv --model "$model" --free-gen 40 --tag "$arm" \
      --out-dir "results/info_rl/eval/$arm/eco"
    if [[ $h3 == 1 ]]; then
      run_step "h3_$arm" python -m pals.run_h3 --model "$model" --full --tag "$arm" --out-dir "results/info_rl/eval/$arm/h3" &&
        run_step "h3a_$arm" python -m pals.analysis_h3 --model "$arm" --dir "results/info_rl/eval/$arm/h3"
    fi
    if [[ $LMEVAL == 1 ]] && command -v lm_eval > /dev/null; then
      run_step "lmeval_$arm" lm_eval --model hf --model_args "pretrained=$model,dtype=bfloat16" \
        --tasks ifeval --batch_size 16 --output_path "results/info_rl/eval/$arm/lmeval"
    fi
  fi
  if [[ $adapter != none && $KEEP_MERGED != 1 && $DRY != 1 ]]; then python -m pals.rl_eval clean --arm "$arm"; fi
}

arm() {  # arm <config> <seed> [h3]
  local cfg=configs/info_rl/$1.yaml seed=$2 h3=${3:-0} base
  base=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1])).get("model","allenai/Olmo-3-7B-Instruct-SFT"))' "$cfg")
  train_arm "$cfg" "$seed" && eval_arm "$1_s$seed" "$base" "results/info_rl/$1_s$seed" default "$h3"
}

# ---------------------------------------------------------------- main
echo "=== info_rl chain start $(ts) TIER=$TIER JUDGE=$JUDGE STEPS=${STEPS:-config}"
run_step preflight preflight || { echo "preflight failed"; exit 1; }
for M in $SFT $DPO $RL $JUDGE $RM_BASE; do run_step "download_${M//\//_}" hf download "$M" --exclude "*.pth" --exclude "original/*"; done

# gates: the reward pieces must be trustworthy before any training run
run_step qop_calibration python -m pals.qop --calibrate --judge "$JUDGE"
if [[ $DRY != 1 ]] && ! gate_judge && [[ $FORCE != 1 ]]; then echo "judge gate failed: see results/info_rl/qop_calibration.md"; exit 1; fi
[[ -f models/accept_rm/report.json ]] || run_step rm_train python -m pals.accept_rm train --seeds 3
RM_OK=1
if [[ $DRY != 1 ]] && ! gate_rm; then RM_OK=0; echo "RM gate failed: arms needing the RM (B, C) are skipped unless FORCE=1"; fi
[[ $FORCE == 1 ]] && RM_OK=1
run_step grpo_preflight python -m pals.grpo --config configs/info_rl/A_info.yaml --out results/info_rl/_preflight \
  --steps 3 --set classifier.repo="$JUDGE" eval_every=1000 audit_every=1000 save_every=1000

if tier 1; then
  eval_arm base_sft "$SFT" none default 1
  eval_arm base_dpo "$DPO" none
  eval_arm base_rl "$RL" none default 1
  eval_arm prompt_sft "$SFT" none diag
  eval_arm prompt_rl "$RL" none diag
  arm A_info 0 1
  arm N_null 0
  [[ $RM_OK == 1 ]] && { arm B_lam10 0; arm B_lam05 0; }
fi
if tier 2; then
  arm A_info 1; arm A_info 2
  arm D_info_from_rl 0
  [[ $RM_OK == 1 ]] && { arm B_lam05 1; arm B_lam05 2; arm C_react 0; arm C_pen 0; }
fi
if tier 3; then
  arm E_accuracy 0 1
  [[ $RM_OK == 1 ]] && { arm B_lam025 0; arm B_lam075 0; arm B_lam10 1; }
fi
run_step "analysis_$(date +%s)" python -m pals.analysis_info_rl
echo "=== info_rl chain end $(ts)"

#!/usr/bin/env bash
# Fake scripts/run_info_model.sh for tests/test_colab_e2e.py: the real marker / STEP_HOOK / exit-code protocol and
# checkpoint layout, no models. FAKE_MODE: guard (default: RL budget guard once, then finish) | hang (block in rl_train)
set -u
D=logs/info_model_done; mkdir -p "$D" results/info_model
step() {
  local name=$1 body=$2
  if [[ -e $D/$name ]]; then echo "=== $name SKIP"; return 0; fi
  $STEP_HOOK pre "$name"; local h=$?
  [[ $h == 10 ]] && { echo "=== $name SKIPPED by step hook"; return 0; }
  [[ $h == 11 ]] && { echo "=== STOP: step hook refused $name"; exit 11; }
  [[ $h == 13 ]] && { echo "=== STOP: RL base mismatch before $name"; exit 18; }
  echo "=== $name start"; eval "$body"; local rc=$?
  echo "=== $name exit=$rc end"; [[ $rc == 0 ]] && date > "$D/$name"; $STEP_HOOK post "$name" "$rc"; return $rc
}
ck() { mkdir -p "$1/$2"; printf 'adapter-%s-%s' "$1" "$2" > "$1/$2/adapter_model.safetensors"; echo '{}' > "$1/$2/adapter_config.json"; echo s > "$1/$2/$3"; echo "$2" > "$1/latest"; }
echo "=== info_model chain start JUDGE=$JUDGE DPO_STEPS=${DPO_STEPS:-} RL_STEPS=${RL_STEPS:-}"
step qop_calibration 'echo "{\"judge\": \"$JUDGE\", \"quant\": \"\", \"0.5\": {\"evidence\": 0.85, \"precision\": 0.9}}" > results/info_model/qop_calibration.json'
step dpo_train_dpo_noq 'R=results/info_model/dpo_noq; ck $R ckpt_00100 trainer_state.json; ck $R ckpt_00200 trainer_state.json; printf "{\"step\": 100, \"t_step\": 30}\n" > $R/train_log.jsonl'
step merge_dpo_noq 'mkdir -p models/merged/dpo_noq && echo {} > models/merged/dpo_noq/config.json'
step grpo_preflight 'true'
if [[ ${FAKE_MODE:-guard} != hang && ${FAKE_MODE:-guard} != fail_once && -z ${RL_STEPS:-} ]]; then
  echo "[grpo_preflight] OVER BUDGET: projected 20.0 h > RL_BUDGET_H=13. Options: RL_STEPS=217 (~13 h)"
  echo "=== STOP: RL projection over budget"; exit 14
fi
if [[ ${FAKE_MODE:-guard} == hang ]]; then
  step rl_train 'echo $$ > fake_chain.pid; sleep 300 & echo $! > fake_child.pid; wait'
fi
if [[ ${FAKE_MODE:-guard} == fail_once && ! -e fail_once.done ]]; then
  step rl_train 'touch fail_once.done; echo "KeyError: something unexpected"; false'
  echo "=== STOP: RL stage failed"; exit 1
fi
step rl_train 'R=results/info_model/rl_info; ck $R ckpt_00010 trainer.pt; ck $R ckpt_00020 trainer.pt'
step merge_info_model 'mkdir -p models/merged/info_model && echo {} > models/merged/info_model/config.json'
step gen_info_model 'mkdir -p results/info_rl/eval/info_model && echo "{\"a\":1}" > results/info_rl/eval/info_model/generations.jsonl'
echo "=== info_model chain end"

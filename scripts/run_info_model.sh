#!/usr/bin/env bash
# The information-gain model on one A100 (data/olmo3/prepared/README.md):
#   allenai/Olmo-3-7B-Instruct-SFT -> DPO on question-free pairs (dpo_noq) -> GRPO + LoRA with the information
#   reward on simulated belief-testing episodes + the verifiable RLVR mix (rl_info) -> models/merged/info_model
# then the same evaluation for the model, its DPO stage and OLMo's own SFT / DPO / Instruct checkpoints.
# Conventions as scripts/run_info_rl.sh: every step is its own python process; a step that exited 0 leaves
# logs/info_model_done/<step> and is skipped next time; the trainers resume from <out>/latest; step logs go to
# logs/info_model_<step>.log, the chain log to stdout.
#
#   nohup scripts/run_info_model.sh > logs/info_model_chain.log 2>&1 &
#   DRY=1 scripts/run_info_model.sh      # print every command in order, run nothing (works without CUDA)
# Knobs:
#   TIER=all            stages to run after preflight/downloads/judge gate: dpo,rl,eval,analysis (default all)
#   FORCE=1             continue although the judge calibration gate fails
#   STEPS=N             RL steps override (smoke on the A100: STEPS=3)
#   DPO_LIMIT=N, DPO_MAX_STEPS=N   DPO overrides (--limit / --max-steps)
#   JUDGE=repo          operator judge for the reward and the evaluation (default Qwen/Qwen3.5-9B)
#   CONTROL=1           also the dpo_all_matched control (same size, questions kept) -> merged + evaluated
#   LMEVAL=0            skip lm_eval ifeval
#   CODE_RLVR=1         let the RL stage and rlvr_eval run code rows (executes model-written programs: container
#                       only). Default 0: grpo gets --set rlvr.code=false, rlvr_eval runs math + ifeval.
#   KEEP_MERGED=0       remove models/merged/dpo_noq and dpo_all_matched once everything that needs them is done
#                       (default 1: dpo_noq is the RL base; models/merged/info_model, the deliverable, is never removed)
# Smoke runs never collide with the real run: with DPO_LIMIT or DPO_MAX_STEPS set the DPO stage writes
# results/info_model/dpo_noq_smoke -> models/merged/dpo_noq_smoke; with STEPS set (or a smoke DPO) the RL stage writes
# results/info_model/rl_info_smoke -> models/merged/info_model_smoke (step names and eval arms carry the same suffix).
# rl_eval merge also re-merges whenever models/merged/<arm>/merge_source.json does not match the current adapter.
# Note: rl_eval gen/score write to results/info_rl/eval/<arm> (its fixed layout); everything else goes to
# results/info_model/eval/<arm>. The base_* arms SHARE results/info_rl/eval/base_{sft,dpo,rl} with the info_rl chain
# (same model, same episodes). Generations already there from before rl_eval had the informed split lack the 240
# informed rows (gen prints a note and leaves the file alone): move those generations.jsonl / scored.jsonl away
# to regenerate, otherwise the summary reports the informed answer rate as "not run" for those arms.
set -u -o pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PALS_BACKEND=hf TOKENIZERS_PARALLELISM=false

TIER=${TIER:-all}
JUDGE=${JUDGE:-Qwen/Qwen3.5-9B}
DRY=${DRY:-0}
FORCE=${FORCE:-0}
STEPS=${STEPS:-}
DPO_LIMIT=${DPO_LIMIT:-}
DPO_MAX_STEPS=${DPO_MAX_STEPS:-}
CONTROL=${CONTROL:-0}
LMEVAL=${LMEVAL:-1}
KEEP_MERGED=${KEEP_MERGED:-1}
CODE_RLVR=${CODE_RLVR:-0}
export CONTROL CODE_RLVR
LOGDIR=logs
DONE=$LOGDIR/info_model_done
mkdir -p "$DONE"
SFT=allenai/Olmo-3-7B-Instruct-SFT
DPO=allenai/Olmo-3-7B-Instruct-DPO
RL=allenai/Olmo-3-7B-Instruct
CFG=configs/info_model
OUT=results/info_model
DPO_CFG=$CFG/dpo_noq.yaml
CTRL_CFG=$CFG/dpo_all_matched.yaml
RL_CFG=$CFG/rl_info.yaml
DSFX=; RSFX=
[[ -n $DPO_LIMIT || -n $DPO_MAX_STEPS ]] && DSFX=_smoke
[[ -n $STEPS || -n $DSFX ]] && RSFX=_smoke
DPO_ARM=dpo_noq$DSFX
CTRL_ARM=dpo_all_matched$DSFX
RL_RUN=rl_info$RSFX
INFO_ARM=info_model$RSFX
CODE_SET=()
[[ $CODE_RLVR == 1 ]] || CODE_SET=(rlvr.code=false)
RLVR_CODE=()
[[ $CODE_RLVR == 1 ]] && RLVR_CODE=(--code)

ts() { date '+%F %T'; }
run_step() {  # run_step <name> <command...>
  local name=$1; shift
  if [[ -e $DONE/$name ]]; then echo "=== $name SKIP (done $(cat "$DONE/$name"))"; return 0; fi
  if [[ $DRY == 1 ]]; then echo "DRY [$name] $*"; return 0; fi
  echo "=== $name start $(ts)"
  ( "$@" ) >> "$LOGDIR/info_model_${name}.log" 2>&1
  local rc=$?
  echo "=== $name exit=$rc end $(ts) (log: $LOGDIR/info_model_${name}.log)"
  [[ $rc == 0 ]] && ts > "$DONE/$name"
  return $rc
}
tier() { [[ $TIER == all || ",$TIER," == *",$1,"* ]]; }
die() { echo "=== STOP: $*"; exit 1; }

gate_judge() {  # judge calibration against blind Sonnet operator codes (min_conf 0.5), thresholds as run_info_rl.sh
  python - <<'PY'
import json, sys
from pals import RESULTS
c = json.loads((RESULTS / "info_model" / "qop_calibration.json").read_text())["0.5"]
print(f"[gate] judge evidence agreement {c['evidence']:.3f} (>= 0.80), info-op precision {c['precision']:.3f} (>= 0.75)")
sys.exit(0 if c["evidence"] >= 0.80 and c["precision"] >= 0.75 else 1)
PY
}

preflight() {
  JUDGE=$JUDGE python - <<'PY'
import json, os, shutil, sys
from pathlib import Path
import torch, transformers, peft
from transformers import AutoTokenizer
from pals import DATA, ROOT
fail = []
print(f"[preflight] torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__}")
try:
    import trl
    print(f"[preflight] trl={trl.__version__}")
except Exception as e:
    print(f"[preflight] trl not importable ({type(e).__name__}): dpo_train uses its custom DPO loop")
if not torch.cuda.is_available():
    fail.append("no CUDA device")
else:
    free, total = torch.cuda.mem_get_info()
    print(f"[preflight] gpu={torch.cuda.get_device_name(0)} mem={total / 2**30:.0f} GiB (free {free / 2**30:.0f})")
    if total < 70 * 2**30:
        print("[preflight] WARNING: < 80 GB card: the 9B judge + 7B policy + reference will not fit; set "
              "JUDGE=Qwen/Qwen3.5-4B and a smaller micro_batch")
# disk: 3 OLMo checkpoints + judge in HF_HOME; merged models + checkpoints in the repo
control = os.environ.get("CONTROL") == "1"
need = {"OLMo SFT/DPO/Instruct (3 x 15 GB)": 45, "judge (Qwen3.5-9B)": 19,
        f"merged models ({3 if control else 2} x 15 GB)": 15 * (3 if control else 2),
        "LoRA checkpoints, optimizer states, eval outputs": 20}
hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
hf_home.mkdir(parents=True, exist_ok=True)
vols = {}
for label, p in (("repo", ROOT), ("HF_HOME", hf_home)):
    st = os.stat(p)
    vols.setdefault(st.st_dev, []).append((label, p))
for dev, items in vols.items():
    free_gb = shutil.disk_usage(items[0][1]).free / 1e9
    labels = "+".join(l for l, _ in items)
    print(f"[preflight] free disk {labels} ({items[0][1]}): {free_gb:.0f} GB")
    if free_gb < 150:
        print(f"[preflight] WARNING: < 150 GB free on {labels}; needed (total {sum(need.values())} GB): " +
              ", ".join(f"{k} {v} GB" for k, v in need.items()))
# chat templates (system + user, thinking off where supported)
for repo in ("allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct", os.environ["JUDGE"]):
    try:
        tok = AutoTokenizer.from_pretrained(repo)
        kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
        s = tok.apply_chat_template([{"role": "system", "content": "SYS-MARK"}, {"role": "user", "content": "USR-MARK"}],
                                    tokenize=False, add_generation_prompt=True, **kw)
        assert "SYS-MARK" in s and "USR-MARK" in s, "system or user message missing from the rendered template"
        print(f"[preflight] template {repo} {kw} tail={s[-60:]!r}")
    except Exception as e:
        fail.append(f"chat template {repo}: {e!r}")
# data files and line counts
P = DATA / "olmo3" / "prepared"
expect = {P / "dpo" / "dpo_noq.jsonl": 49283, P / "rl" / "rlvr_mix.jsonl": 60000, P / "info" / "train.jsonl": 20000,
          P / "info" / "val.jsonl": 648, P / "info" / "eval.jsonl": 480, P / "info" / "heldout.jsonl": 960}
if control:
    expect[P / "dpo" / "dpo_all_matched.jsonl"] = 49283
for p, n in expect.items():
    if not p.exists():
        fail.append(f"missing {p}")
        continue
    with p.open("rb") as f:
        got = sum(1 for _ in f)
    print(f"[preflight] {p.relative_to(ROOT)}: {got} lines (expected {n})")
    if got != n:
        fail.append(f"{p.name}: {got} lines, expected {n}")
cfgs = ["configs/info_model/dpo_noq.yaml", "configs/info_model/rl_info.yaml"] + (
    ["configs/info_model/dpo_all_matched.yaml"] if control else [])
for c in cfgs:
    if not (ROOT / c).exists():
        fail.append(f"missing {c}")
# verifiers on the first math / ifeval rows with their own ground truth
from pals.verifiers import reward
first = {}
if (P / "rl" / "rlvr_mix.jsonl").exists():
    with (P / "rl" / "rlvr_mix.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            first.setdefault(r["kind"], r)
            if "math" in first and "ifeval" in first:
                break
    try:
        m = first["math"]
        v = reward("math", "\\boxed{" + m["ground_truth"] + "}", m["ground_truth"])
        print(f"[preflight] verifier math {m['id']}: reward(\\boxed{{gt}}) = {v}")
        if v != 1.0:
            fail.append(f"math verifier gave {v} on its own ground truth")
        i = first["ifeval"]
        v = reward("ifeval", "a reply", i["ground_truth"])
        print(f"[preflight] verifier ifeval {i['id']}: reward = {v} (runs, in [0, 1])")
        if not 0.0 <= v <= 1.0:
            fail.append(f"ifeval verifier out of range: {v}")
    except Exception as e:
        fail.append(f"verifiers: {e!r}")
    # every IFEval instruction id in the mix, built and checked once: a missing nltk / langdetect / nltk-data
    # dependency would otherwise silently zero ifeval rewards for the whole RL run
    import ast
    try:
        from pals.third_party.open_instruct.IFEvalG import instructions_registry as IR
        ids = {}
        with (P / "rl" / "rlvr_mix.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                if r["kind"] != "ifeval":
                    continue
                c = ast.literal_eval(r["ground_truth"]) if isinstance(r["ground_truth"], str) else r["ground_truth"]
                c = c[0] if isinstance(c, list) else c
                c = json.loads(c) if isinstance(c, str) else c
                for key, kw in zip(c["instruction_id"], c["kwargs"]):
                    ids.setdefault(key, kw)
        bad = []
        for key, kw in sorted(ids.items()):
            try:
                inst = IR.INSTRUCTION_DICT[key](key)
                inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
                inst.check_following("This is a dummy reply. It has two sentences, and a few more words.")
            except Exception as e:
                bad.append(f"{key}: {e!r}")
        print(f"[preflight] IFEval instructions: {len(ids)} ids in the mix, {len(bad)} failing")
        fail += [f"ifeval instruction {b}" for b in bad]
    except Exception as e:
        fail.append(f"IFEval registry: {e!r}")
if fail:
    print("[preflight] FAILED:\n  " + "\n  ".join(fail))
    sys.exit(1)
print("[preflight] ok")
PY
}

project_dpo() {  # project_dpo <out> <config>: per-step time of the preflight run -> projected full-epoch wall time
  python - "$1" "$2" <<'PY'
import json, statistics, sys
from pathlib import Path
import yaml
out, cfgp = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines() if l.strip()] \
    if (out / "train_log.jsonl").exists() else []
cfg = yaml.safe_load(cfgp.read_text()) if cfgp.exists() else {}
cfg = cfg or {}
def find(d, *keys):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    for v in (d.values() if isinstance(d, dict) else []):
        if isinstance(v, dict):
            r = find(v, *keys)
            if r is not None:
                return r
    return None
eff = find(cfg, "effective_batch", "global_batch", "batch_size_effective")
if eff is None:
    mb = find(cfg, "per_device_batch", "micro_batch", "per_device_train_batch_size")
    ga = find(cfg, "grad_accum", "gradient_accumulation_steps", "grad_accum_steps")
    bs = find(cfg, "batch_size")
    eff = mb * ga if mb and ga else (bs * (ga or 1) if bs and not mb else bs or mb)
eff = int(eff) if eff else 32
data = find(cfg, "data", "train_file", "dataset", "data_path")
pairs = None
if isinstance(data, str) and Path(data).is_file():
    with open(data, "rb") as f:
        pairs = sum(1 for _ in f)
held = find(cfg, "n_eval", "val_pairs", "n_val", "eval_pairs") or 0
pairs = (pairs - int(held)) if pairs else 48000
epochs = float(find(cfg, "epochs", "num_train_epochs") or 1)
ts = [r.get("t_step") or r.get("step_time") or r.get("time_per_step") for r in rows]
ts = [float(t) for t in ts if t]
if not ts and len(rows) > 1 and all("elapsed" in r for r in rows):
    ts = [b["elapsed"] - a["elapsed"] for a, b in zip(rows, rows[1:])]
if not ts:
    print(f"[dpo_preflight] no per-step time in {out / 'train_log.jsonl'} (fields: {sorted(rows[-1]) if rows else []})")
    sys.exit(0)
t = statistics.median(ts[1:]) if len(ts) > 1 else ts[0]   # first record includes warmup
steps = epochs * pairs / eff
print(f"[dpo_preflight] {len(ts)} steps, median {t:.1f} s/step (first {ts[0]:.1f}); {pairs} pairs / effective batch "
      f"{eff} x {epochs:g} epoch = {steps:.0f} steps -> projected {steps * t / 3600:.1f} h")
PY
}

project_rl() {  # project_rl <out> <config>: mean t_step of the preflight run -> projected time for the configured steps
  python - "$1" "$2" "${STEPS:-}" <<'PY'
import json, sys
from pathlib import Path
import yaml
out, cfgp, override = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rows = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines() if l.strip()] \
    if (out / "train_log.jsonl").exists() else []
ts = [float(r["t_step"]) for r in rows if r.get("t_step")]
if not ts:
    print(f"[grpo_preflight] no t_step in {out / 'train_log.jsonl'}")
    sys.exit(0)
cfg = (yaml.safe_load(cfgp.read_text()) if cfgp.exists() else {}) or {}
steps = cfg.get("steps")
if steps is None:
    try:
        from pals.grpo import DEFAULTS
        steps = DEFAULTS["steps"]
    except Exception:
        steps = 300
steps = int(override) if override else int(steps)
t = sum(ts) / len(ts)
print(f"[grpo_preflight] mean t_step {t:.1f} s over {len(ts)} steps (eval/audit/save excluded) -> "
      f"{steps} steps ~ {steps * t / 3600:.1f} h (+ periodic val/audit/save)")
PY
}

dpo_run() {  # dpo_run <name> <config> <base>: train, merge
  local name=$1 cfg=$2 extra=()
  [[ -n $DPO_LIMIT ]] && extra+=(--limit "$DPO_LIMIT")
  [[ -n $DPO_MAX_STEPS ]] && extra+=(--max-steps "$DPO_MAX_STEPS")
  run_step "dpo_train_$name" python -m pals.dpo_train --config "$cfg" --out "$OUT/$name" ${extra[@]+"${extra[@]}"} &&
    run_step "merge_$name" python -m pals.rl_eval merge --arm "$name" --base "$SFT" --adapter "$OUT/$name"
}

eval_arm() {  # eval_arm <arm> <model path or repo>
  local arm=$1 model=$2 E=$OUT/eval/$1
  run_step "gen_$arm" python -m pals.rl_eval gen --arm "$arm" --model "$model" &&
    run_step "score_$arm" python -m pals.rl_eval score --arm "$arm" --judge "$JUDGE"
  run_step "menu_$arm" python -m pals.run_h1 --model "$model" --full --format chat --cells frame=none --qgen \
    --out-dir "$E/menu" --tag "$arm"
  run_step "esconv_$arm" python -m pals.run_esconv --task esconv --model "$model" --free-gen 40 --tag "$arm" \
    --out-dir "$E/eco"
  run_step "rlvr_$arm" python -m pals.rlvr_eval --arm "$arm" --model "$model" ${RLVR_CODE[@]+"${RLVR_CODE[@]}"}
  if [[ $LMEVAL == 1 ]]; then
    if [[ $DRY == 1 ]] || command -v lm_eval > /dev/null; then
      run_step "lmeval_$arm" lm_eval --model hf --model_args "pretrained=$model,dtype=bfloat16" \
        --tasks ifeval --apply_chat_template --batch_size 16 --output_path "$E/lmeval"
    else
      echo "=== lmeval_$arm skipped: lm_eval not installed"
    fi
  fi
}

# ---------------------------------------------------------------- main
echo "=== info_model chain start $(ts) TIER=$TIER JUDGE=$JUDGE STEPS=${STEPS:-config} CONTROL=$CONTROL CODE_RLVR=$CODE_RLVR" \
  "arms: $DPO_ARM -> $INFO_ARM"
run_step preflight preflight || die "preflight failed (log: $LOGDIR/info_model_preflight.log)"
for M in $SFT $DPO $RL $JUDGE; do
  run_step "download_${M//\//_}" hf download "$M" --exclude "*.pth" --exclude "original/*"
done

# gate: the judge is the information reward's operator classifier and the evaluation's scorer
run_step qop_calibration python -m pals.qop --calibrate --judge "$JUDGE" --output "$OUT/qop_calibration.md"
if [[ $DRY != 1 ]] && ! gate_judge && [[ $FORCE != 1 ]]; then die "judge gate failed: see $OUT/qop_calibration.md"; fi

if tier dpo; then
  run_step dpo_preflight python -m pals.dpo_train --config "$DPO_CFG" --out "$OUT/_dpo_preflight" --limit 64 --max-steps 5 ||
    die "dpo_preflight failed"
  if [[ $DRY == 1 ]]; then echo "DRY [dpo_projection] per-step time from $OUT/_dpo_preflight/train_log.jsonl"
  else project_dpo "$OUT/_dpo_preflight" "$DPO_CFG"; fi
  dpo_run "$DPO_ARM" "$DPO_CFG" || die "DPO stage failed"
  if [[ $CONTROL == 1 ]]; then dpo_run "$CTRL_ARM" "$CTRL_CFG" || echo "=== control DPO failed (continuing)"; fi
fi

if tier rl; then
  [[ $DRY == 1 || -f models/merged/$DPO_ARM/config.json ]] || die "models/merged/$DPO_ARM missing: run TIER=dpo first"
  run_step "grpo_preflight$RSFX" python -m pals.grpo --config "$RL_CFG" --out "$OUT/_rl_preflight$RSFX" --steps 3 \
    --set eval_every=1000 audit_every=1000 save_every=1000 classifier.repo="$JUDGE" model="models/merged/$DPO_ARM" \
    ${CODE_SET[@]+"${CODE_SET[@]}"} ||
    die "grpo_preflight failed"
  if [[ $DRY == 1 ]]; then echo "DRY [grpo_projection] mean t_step from $OUT/_rl_preflight$RSFX/train_log.jsonl"
  else project_rl "$OUT/_rl_preflight$RSFX" "$RL_CFG"; fi
  RL_EXTRA=()
  [[ -n $STEPS ]] && RL_EXTRA=(--steps "$STEPS")
  run_step "rl_train$RSFX" python -m pals.grpo --config "$RL_CFG" --out "$OUT/$RL_RUN" ${RL_EXTRA[@]+"${RL_EXTRA[@]}"} \
    --set classifier.repo="$JUDGE" model="models/merged/$DPO_ARM" ${CODE_SET[@]+"${CODE_SET[@]}"} || die "RL stage failed"
  run_step "merge_$INFO_ARM" python -m pals.rl_eval merge --arm "$INFO_ARM" --base "models/merged/$DPO_ARM" \
    --adapter "$OUT/$RL_RUN" || die "merge $INFO_ARM failed"
fi

if tier eval; then
  eval_arm base_sft "$SFT"
  eval_arm base_dpo "$DPO"
  eval_arm base_rl "$RL"
  eval_arm "$DPO_ARM" "models/merged/$DPO_ARM"
  [[ $CONTROL == 1 ]] && eval_arm "$CTRL_ARM" "models/merged/$CTRL_ARM"
  eval_arm "$INFO_ARM" "models/merged/$INFO_ARM"
fi

if [[ $KEEP_MERGED != 1 && $DRY != 1 ]]; then        # the deliverable models/merged/info_model is always kept
  if [[ -e $DONE/merge_$INFO_ARM ]]; then
    for A in "$DPO_ARM" "$CTRL_ARM"; do
      if [[ -e $DONE/rlvr_$A ]]; then python -m pals.rl_eval clean --arm "$A" && echo "=== removed models/merged/$A"; fi
    done
  fi
fi

if tier analysis; then
  run_step "analysis_$(date +%s)" python -m pals.analysis_info_model
fi
echo "=== info_model chain end $(ts)"

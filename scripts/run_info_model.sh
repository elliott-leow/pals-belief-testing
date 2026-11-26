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
#   JUDGE=claude        operator judge for the reward and the evaluation: "claude" (default; Claude Sonnet 5.5 via
#                       headless Claude Code, CLAUDE_CODE_OAUTH_TOKEN; PALS_JUDGE_TRANSPORT=api is an unsupported
#                       developer option refused unless ALLOW_API_JUDGE=1), "claude:<model>", or a HF repo (local Qwen)
#   CONTROL=1           also the dpo_all_matched control (same size, questions kept) -> merged + evaluated
#   LMEVAL=0            skip lm_eval ifeval
#   CODE_RLVR=1         let the RL stage and rlvr_eval run code rows (executes model-written programs: container
#                       only). Default 0: grpo gets --set rlvr.code=false, rlvr_eval runs math + ifeval.
#   KEEP_MERGED=0       remove models/merged/dpo_noq and dpo_all_matched once everything that needs them is done
#                       (default 1: dpo_noq is the RL base; models/merged/info_model, the deliverable, is never removed)
#   MIN_CONF=0.5        judge abstention threshold for the RL reward and the evaluation scorer. Default: chosen by the
#                       calibration gate, the first of 0.5 / 0.4 / 0.6 that passes both thresholds (0.4 is the
#                       documented fallback when the bf16 judge abstains too often; results/info_model/qop_min_conf)
#   DPO_BUDGET_H=20     stop before the DPO stage when the preflight projects more hours than this for one epoch
#   RL_BUDGET_H=20      stop before the RL stage when the preflight projects more hours than this
#   MAX_MEM_GB=72       stop before the RL stage when a preflight step peaked above this (set 0 to disable any guard)
#                       The three guards run only BEFORE their stage has started (no <out>/latest yet); a resumed stage
#                       is budgeted by its checkpoints and, on Colab, by the ledger (scripts/colab).
#   DPO_STEPS=N         REAL partial DPO epoch (--max-steps N, no _smoke suffix): the lever the DPO budget guard names.
#                       It sets the LR schedule's horizon, so it is refused once the DPO run has a checkpoint.
#   DPO_STOP=N          end a STARTED DPO run at step N on its original LR schedule (--stop-at; budget squeeze)
#   RL_STEPS=N          REAL RL step count (--steps N, no _smoke suffix): the lever the RL budget guard names
#   DPO_SET="k=v ..."   extra --set overrides for dpo_preflight + dpo_train (memory / checkpoint knobs only, e.g.
#                       "per_device_batch=2 grad_accum=16 save_every=100"; effective batch must stay 32)
#   RL_SET="k=v ..."    extra --set overrides for grpo_preflight + rl_train (e.g. "micro_batch=8 micro_tokens=8192
#                       gen_tokens=20480 save_every=10")
#   RLVR_BATCH=32       rlvr_eval --batch (16 on a 40 GB card: 32 x ~3k tokens of KV cache does not fit)
#   EVAL_ARMS="..."     arms to evaluate, in this order (default: deliverable first, then dpo_noq, base_sft,
#                       base_rl_clinician (Instruct + counsellor system prompt: gen + score only), base_dpo, base_rl,
#                       control last); lm_eval runs as a final pass over the default-prompt arms
#   DOWNLOAD_REPOS="."  repos to pre-download (default: SFT, DPO, Instruct and the judge)
#   STEP_HOOK=cmd       called as `cmd pre <step>` before each step (exit 10 = skip the step, 11 = stop the chain,
#                       13 = stop: RL base mismatch -> chain exit 18)
#                       and `cmd post <step> <rc>` after it (Colab: ledger + Drive sync). Unset: no hook.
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
# the RL step alternates generation (large KV caches) with log-prob passes of different shapes for 300 steps;
# expandable segments stop the allocator fragmenting into a late OOM
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

TIER=${TIER:-all}
MIN_CONF=${MIN_CONF:-}
DPO_BUDGET_H=${DPO_BUDGET_H:-20}
RL_BUDGET_H=${RL_BUDGET_H:-20}
MAX_MEM_GB=${MAX_MEM_GB:-72}
JUDGE=${JUDGE:-claude}               # the reward judge: Claude Sonnet 5.5 (qop.ClaudeQOP); a HF repo = local Qwen judge
[[ $JUDGE == claude ]] && JUDGE=claude:claude-sonnet-5-5
JUDGE_IS_CLAUDE=0; [[ $JUDGE == claude:* ]] && JUDGE_IS_CLAUDE=1
export PALS_JUDGE_TRANSPORT=${PALS_JUDGE_TRANSPORT:-cli} PALS_JUDGE_EFFORT=${PALS_JUDGE_EFFORT:-medium}
JUDGE_TRANSPORT=""; [[ $JUDGE_IS_CLAUDE == 1 ]] && JUDGE_TRANSPORT=$PALS_JUDGE_TRANSPORT
if [[ $JUDGE_IS_CLAUDE == 1 && $PALS_JUDGE_TRANSPORT != cli && ${ALLOW_API_JUDGE:-0} != 1 && ${DRY:-0} != 1 ]]; then
  echo "=== STOP: the reward judge runs through Claude Code only (PALS_JUDGE_TRANSPORT=cli); '$PALS_JUDGE_TRANSPORT' is"
  echo "    an unsupported developer option (ALLOW_API_JUDGE=1)"
  exit 1
fi
if [[ $JUDGE_IS_CLAUDE == 1 ]]; then      # grpo classifier settings for the RL reward / validation
  JUDGE_SET=(classifier.kind=claude classifier.model="${JUDGE#claude:}" classifier.transport="$PALS_JUDGE_TRANSPORT"
             classifier.effort="$PALS_JUDGE_EFFORT")
  JUDGE_REPO=""                           # nothing to download, nothing on the GPU
else
  JUDGE_SET=(classifier.kind=judge classifier.repo="$JUDGE")
  JUDGE_REPO=$JUDGE
fi
DRY=${DRY:-0}
FORCE=${FORCE:-0}
STEPS=${STEPS:-}
DPO_LIMIT=${DPO_LIMIT:-}
DPO_MAX_STEPS=${DPO_MAX_STEPS:-}
CONTROL=${CONTROL:-0}
LMEVAL=${LMEVAL:-1}
KEEP_MERGED=${KEEP_MERGED:-1}
CODE_RLVR=${CODE_RLVR:-0}
DPO_STEPS=${DPO_STEPS:-}
DPO_STOP=${DPO_STOP:-}
RL_STEPS=${RL_STEPS:-}
DPO_SET=${DPO_SET:-}
RL_SET=${RL_SET:-}
RLVR_BATCH=${RLVR_BATCH:-32}
STEP_HOOK=${STEP_HOOK:-}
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
read -r -a DPO_SET_ARR <<< "$DPO_SET"
read -r -a RL_SET_ARR <<< "$RL_SET"
DPO_STEP_ARGS=()
[[ -n $DPO_STEPS ]] && DPO_STEP_ARGS=(--max-steps "$DPO_STEPS")
SFX_NOTE=""
[[ -n $DSFX || -n $RSFX ]] && SFX_NOTE=" (SMOKE arms: DPO_LIMIT / DPO_MAX_STEPS / STEPS set; use DPO_STEPS / RL_STEPS for real runs)"

ts() { date '+%F %T'; }
run_step() {  # run_step <name> <command...>
  local name=$1; shift
  if [[ -e $DONE/$name ]]; then echo "=== $name SKIP (done $(cat "$DONE/$name"))"; return 0; fi
  if [[ $DRY == 1 ]]; then echo "DRY [$name] $*"; return 0; fi
  if [[ -n $STEP_HOOK ]]; then
    $STEP_HOOK pre "$name"
    local hrc=$?
    if [[ $hrc == 10 ]]; then echo "=== $name SKIPPED by step hook (budget / priority) $(ts)"; return 0; fi
    if [[ $hrc == 11 ]]; then echo "=== STOP: step hook refused to start $name (budget or session cap) $(ts)"; exit 11; fi
    if [[ $hrc == 13 ]]; then echo "=== STOP: RL base mismatch before $name (see the [hook] line) $(ts)"; exit 18; fi
  fi
  echo "=== $name start $(ts)"
  ( "$@" ) >> "$LOGDIR/info_model_${name}.log" 2>&1
  local rc=$?
  echo "=== $name exit=$rc end $(ts) (log: $LOGDIR/info_model_${name}.log)"
  [[ $rc == 0 ]] && ts > "$DONE/$name"
  [[ -n $STEP_HOOK ]] && $STEP_HOOK post "$name" "$rc"
  return $rc
}
started() { [[ -f $1/latest ]]; }   # a trainer output dir with a checkpoint: the stage has started
tier() { [[ $TIER == all || ",$TIER," == *",$1,"* ]]; }
die() { echo "=== STOP: $1"; exit "${2:-1}"; }   # exit codes: 1 failure, 11 hook stop, 12/13 DPO budget/memory guard, 14/15 RL budget/memory guard, 16 judge gate

gate_judge() {  # judge calibration against blind Sonnet operator codes, thresholds as run_info_rl.sh. Tries min_conf
  # 0.5, then 0.4 (documented fallback: more recall), then 0.6 (more precision); writes the first that passes to
  # $OUT/qop_min_conf. Exit 1 when none passes.
  JUDGE=$JUDGE python - "$OUT" <<'PY'
import json, os, sys
from pathlib import Path
out = Path(sys.argv[1])
cal = json.loads((out / "qop_calibration.json").read_text())
claude = os.environ.get("JUDGE", "").startswith("claude:")
want = (os.environ.get("JUDGE", ""), "" if claude else os.environ.get("PALS_JUDGE_QUANT", ""),
        os.environ.get("PALS_JUDGE_TRANSPORT", "cli") if claude else "")
got = (cal.get("judge"), cal.get("quant", ""), cal.get("transport", ""))
from pals.qop import CLAUDE_PROMPT_VERSION, QOP_RULES_VERSION
if claude and (cal.get("effort"), cal.get("prompt_version")) != (os.environ.get("PALS_JUDGE_EFFORT", "medium"),
                                                                  CLAUDE_PROMPT_VERSION):
    print(f"[gate] calibration made with effort {cal.get('effort')} / prompt {cal.get('prompt_version')}, the judge now "
          f"uses {os.environ.get('PALS_JUDGE_EFFORT', 'medium')} / {CLAUDE_PROMPT_VERSION}: refusing (stale calibration)")
    sys.exit(1)
if cal.get("rules_version") != QOP_RULES_VERSION:
    print(f"[gate] calibration made under judge rules v{cal.get('rules_version')}, the code uses v{QOP_RULES_VERSION}: "
          f"refusing (stale calibration)")
    sys.exit(1)
if got != want:
    print(f"[gate] calibration was made with judge {got}, the chain uses {want}: refusing (stale calibration)")
    sys.exit(1)
chosen = None
for mc in ("0.5", "0.4", "0.6"):
    c = cal[mc]
    ok = c["evidence"] >= 0.80 and c["precision"] >= 0.75
    print(f"[gate] min_conf {mc}: evidence agreement {c['evidence']:.3f} (>= 0.80), info-op precision "
          f"{c['precision']:.3f} (>= 0.75), recall {c['recall']:.3f} -> {'PASS' if ok else 'fail'}")
    if ok and chosen is None:
        chosen = mc
if chosen is None:
    sys.exit(1)
(out / "qop_min_conf").write_text(chosen)
print(f"[gate] judge min_conf for the reward and the scorer: {chosen}")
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
judge = os.environ["JUDGE"]
if judge.startswith("claude:"):
    import shutil as _sh
    tr = os.environ.get("PALS_JUDGE_TRANSPORT", "cli")
    if tr == "cli" and not _sh.which("claude"):
        fail.append("JUDGE=claude with PALS_JUDGE_TRANSPORT=cli but no `claude` executable (setup installs it)")
    if tr == "cli" and not (os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")):
        print("[preflight] WARNING: no CLAUDE_CODE_OAUTH_TOKEN in the environment; the CLI must be logged in")
    if tr == "api" and not os.environ.get("ANTHROPIC_API_KEY"):
        fail.append("JUDGE=claude with PALS_JUDGE_TRANSPORT=api but no ANTHROPIC_API_KEY")
    print(f"[preflight] judge {judge} via {tr} (off-GPU)")
for repo in ("allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct") + (() if judge.startswith("claude:") else (judge,)):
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
# files the chain needs that git does not track (rsync'd from the laptop): present and byte-identical to the laptop
# copies listed in data/olmo3/prepared/MANIFEST.sha256 (a clone without the rsync, or a partial rsync, stops here)
import hashlib
manifest = DATA / "olmo3" / "prepared" / "MANIFEST.sha256"
if manifest.exists():
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        want, rel = line.split()[0], line.split()[-1]
        p = ROOT / rel
        if "dpo_all_matched" in rel and not control:
            continue
        if not p.exists():
            fail.append(f"missing {rel} (rsync it from the laptop; not in git)")
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""):
                h.update(blk)
        if h.hexdigest() != want:
            fail.append(f"{rel}: sha256 differs from the laptop copy (partial or stale rsync)")
    print(f"[preflight] manifest {manifest.relative_to(ROOT)} checked")
else:
    print("[preflight] WARNING: no MANIFEST.sha256; untracked data files not verified")
for rel in ("results/info_rl/rm/ratings.jsonl", "data/rl_bank/offtarget.yaml", "data/scenarios.yaml"):
    if not (ROOT / rel).exists():
        fail.append(f"missing {rel} (needed by the judge calibration / RL sampler / evaluation)")
# verifier dependencies that fail late and silently otherwise: nltk sentence data (ifeval), antlr for sympy's
# LaTeX parser (math equivalence fallback)
try:
    import nltk
    nltk.data.find("tokenizers/punkt_tab")
    print("[preflight] nltk punkt_tab present")
except LookupError:
    fail.append("nltk punkt_tab missing: python -c \"import nltk; nltk.download('punkt_tab')\"")
try:
    from sympy.parsing.latex import parse_latex
    parse_latex(r"\frac{1}{2}")
    print("[preflight] sympy parse_latex works (antlr4 runtime present)")
except Exception as e:
    print(f"[preflight] WARNING: sympy parse_latex unavailable ({type(e).__name__}); math equivalence falls back to "
          f"string normalisation only. pip install antlr4-python3-runtime==4.11.1")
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

project_dpo() {  # project_dpo <out> <config> <budget_h> [<max_mem_gb>]: preflight run (full data, 5 steps) -> projected epoch time.
  # Exit 2 when the projection exceeds the budget. Two projections are printed: (a) token throughput x the epoch's
  # tokens (used for the budget: the preflight's batches are the LONGEST of the first length-grouped megabatch, so
  # their per-step time is not typical, but their tokens/s is); (b) median step time x steps, an upper bound.
  python - "$1" "$2" "$3" "${4:-0}" <<'PY'
import json, os, statistics, sys
from pathlib import Path
import yaml
out, cfgp, budget, max_mem = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
rows = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines() if l.strip()] \
    if (out / "train_log.jsonl").exists() else []
cfg = (yaml.safe_load(cfgp.read_text()) if cfgp.exists() else {}) or {}
eff = int(cfg.get("per_device_batch", 4)) * int(cfg.get("grad_accum", 8))
epochs = float(cfg.get("epochs") or 1)
stats = json.loads((out / "data_stats.json").read_text()) if (out / "data_stats.json").exists() else {}
n_train = int(stats.get("n_train") or 46048)
mt = stats.get("mean_tokens") or {"prompt": 255, "chosen": 559, "rejected": 396}
epoch_tokens = n_train * (2 * mt["prompt"] + mt["chosen"] + mt["rejected"]) * epochs   # real (unpadded) tokens
ts = [float(r["t_step"]) for r in rows if r.get("t_step")]
toks = [float(r["tokens"]) for r in rows if r.get("tokens") is not None]
if len(ts) < 2:
    print(f"[dpo_preflight] fewer than 2 logged steps in {out / 'train_log.jsonl'}; cannot project")
    sys.exit(0)
steps = epochs * n_train / eff
t_med = statistics.median(ts[1:])                       # first record includes warmup / compile
upper_h = steps * t_med / 3600
proj = {"steps": steps, "median_t_step": t_med, "upper_bound_h": round(upper_h, 2), "epoch_tokens": epoch_tokens}
line = (f"[dpo_preflight] {len(ts)} steps, median {t_med:.1f} s/step (first {ts[0]:.1f}); {n_train} pairs / effective "
        f"batch {eff} x {epochs:g} epoch = {steps:.0f} steps -> upper bound {upper_h:.1f} h (longest batches)")
if len(toks) >= 2 and toks[-1] > toks[0]:
    tps = (toks[-1] - toks[0]) / sum(ts[1:len(toks)])   # real tokens per second over steps 2..n
    pad = 1.25                                          # padding + lower MFU on the shorter typical batches
    proj_h = epoch_tokens * pad / tps / 3600
    proj.update(tokens_per_s=round(tps), projected_h=round(proj_h, 2))
    line += f"; throughput {tps:,.0f} tok/s x {epoch_tokens / 1e6:.0f}M tokens x {pad} -> projected {proj_h:.1f} h"
else:
    proj_h = upper_h
    proj["projected_h"] = round(upper_h, 2)
mems = [float(r["mem_gb"]) for r in rows if r.get("mem_gb") is not None]
proj["peak_mem_gb"] = max(mems) if mems else None
if mems:
    line += f"; peak memory allocated {max(mems)} GB"
(out / "projection.json").write_text(json.dumps(proj, indent=1))
print(line)
if max_mem > 0 and mems and max(mems) > max_mem:
    print(f"[dpo_preflight] MEMORY: a step peaked at {max(mems)} GB > MAX_MEM_GB={max_mem:g}. Options: "
          f"DPO_SET=\"per_device_batch=1 grad_accum=32\" (same effective batch), or MAX_MEM_GB=0 to run anyway")
    sys.exit(3)
cap = int(os.environ.get("DPO_STEPS") or 0)            # a partial epoch already chosen: budget only those steps
if 0 < cap < steps:
    print(f"[dpo_preflight] DPO_STEPS={cap}: {cap / steps:.0%} of the epoch -> {proj_h * cap / steps:.1f} h")
    full_h, proj_h = proj_h, proj_h * cap / steps
else:
    full_h = proj_h
if budget > 0 and proj_h > budget:
    fit = int(budget / full_h * steps)
    print(f"[dpo_preflight] OVER BUDGET: projected {proj_h:.1f} h > DPO_BUDGET_H={budget:g}. Options: DPO_STEPS={fit} "
          f"(partial epoch, ~{budget:g} h), DPO_BUDGET_H=0 to run anyway, or check that bf16 / SDPA are active")
    sys.exit(2)
PY
}

project_rl() {  # project_rl <out> <config> <budget_h> <max_mem_gb>: mean t_step and peak memory of the preflight steps
  # -> projected time for the configured steps. Exit 2 over budget, 3 over the memory ceiling.
  python - "$1" "$2" "${STEPS:-${RL_STEPS:-}}" "$3" "$4" <<'PY'
import json, sys
from pathlib import Path
import yaml
out, cfgp, override, budget, max_mem = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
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
ev = int(cfg.get("eval_every", 25))
proj_h = steps * t * 1.15 / 3600                       # +15% for validation / audit / checkpoint time
tj = [float(r["t_judge"]) for r in rows if r.get("t_judge") is not None]
mems = [r["mem_gb"] for r in rows if r.get("mem_gb") is not None]
resv = [r["mem_reserved_gb"] for r in rows if r.get("mem_reserved_gb") is not None]
trunc = [r.get("trunc_by_kind", {}).get("rlvr") for r in rows]
trunc = [x for x in trunc if x is not None]
print(f"[grpo_preflight] mean t_step {t:.1f} s over {len(ts)} steps -> {steps} steps ~ {proj_h:.1f} h incl. val every {ev}"
      f"; peak memory allocated {max(mems) if mems else '?'} GB, reserved {max(resv) if resv else '?'} GB"
      f"; RLVR truncation {sum(trunc) / len(trunc):.0%}" if trunc else "")
if tj:
    print(f"[grpo_preflight] judge latency: mean t_judge {sum(tj) / len(tj):.1f} s of {t:.1f} s per step "
          f"({sum(tj) / len(tj) / t:.0%}; included in the projection)")
jin = [float(r["judge_in_tokens"]) for r in rows if r.get("judge_in_tokens") is not None]
if jin:
    tph = sum(jin) / len(jin) / t * 3600
    warn = float(__import__("os").environ.get("PALS_JUDGE_TOKENS_PER_H_WARN", "2000000"))
    print(f"[grpo_preflight] judge tokens: {sum(jin) / len(jin):,.0f} input tokens per step -> {tph:,.0f} per hour"
          + (f"  WARNING: above {warn:,.0f}/h: a Claude subscription's usage limits may stop the judge; check /usage "
             f"or use the api transport" if tph > warn else ""))
(out / "projection.json").write_text(json.dumps({"steps": steps, "mean_t_step": t, "projected_h": round(proj_h, 2),
                                                 "mean_t_judge": round(sum(tj) / len(tj), 1) if tj else None,
                                                 "peak_mem_gb": max(mems) if mems else None,
                                                 "peak_reserved_gb": max(resv) if resv else None}, indent=1))
if max_mem > 0 and mems and max(mems) > max_mem:
    print(f"[grpo_preflight] MEMORY: a step peaked at {max(mems)} GB > MAX_MEM_GB={max_mem:g}; the longest RLVR prompts "
          f"would OOM later. Options: RL_SET=\"micro_batch=8 micro_tokens=8192 gen_tokens=20480\" (slower), "
          f"JUDGE=Qwen/Qwen3.5-4B, rlvr.max_new_tokens=512, or MAX_MEM_GB=0 to run anyway")
    sys.exit(3)
if budget > 0 and proj_h > budget:
    fit = int(budget / proj_h * steps)
    print(f"[grpo_preflight] OVER BUDGET: projected {proj_h:.1f} h > RL_BUDGET_H={budget:g}. Options: RL_STEPS={fit} "
          f"(~{budget:g} h), --set rlvr.max_new_tokens=512, or RL_BUDGET_H=0 to run anyway")
    sys.exit(2)
PY
}

dpo_run() {  # dpo_run <name> <config> <base>: train, merge
  local name=$1 cfg=$2 extra=()
  [[ -n $DPO_LIMIT ]] && extra+=(--limit "$DPO_LIMIT")
  [[ -n $DPO_MAX_STEPS ]] && extra+=(--max-steps "$DPO_MAX_STEPS")
  if [[ $name == "$DPO_ARM" ]]; then        # DPO_STEPS / DPO_STOP are levers of the main arm, never of the control
    [[ -z $DPO_MAX_STEPS && -n $DPO_STEPS ]] && extra+=("${DPO_STEP_ARGS[@]}")
    [[ -n $DPO_STOP ]] && extra+=(--stop-at "$DPO_STOP")
  fi
  if [[ $DRY != 1 && ! -e $DONE/dpo_train_$name ]] && started "$OUT/$name" && [[ -f $OUT/$name/config.yaml ]]; then
    # a started run keeps its LR horizon: lowering max_steps on resume rebuilds the cosine schedule (LR collapse)
    local was want=${DPO_MAX_STEPS:--1}
    [[ $name == "$DPO_ARM" && -z $DPO_MAX_STEPS ]] && want=${DPO_STEPS:--1}
    was=$(sed -n 's/^max_steps: *//p' "$OUT/$name/config.yaml" | head -1)
    if [[ -n $was && $was != "$want" ]]; then
      die "dpo_train_$name started with max_steps=$was; now $want requested. Changing the horizon of a resumed run collapses its LR: unset DPO_STEPS / DPO_MAX_STEPS back to $was and use DPO_STOP=<step> to end early" 17
    fi
  fi
  [[ ${#DPO_SET_ARR[@]} -gt 0 ]] && extra+=(--set "${DPO_SET_ARR[@]}")
  run_step "dpo_train_$name" python -m pals.dpo_train --config "$cfg" --out "$OUT/$name" ${extra[@]+"${extra[@]}"} &&
    run_step "merge_$name" python -m pals.rl_eval merge --arm "$name" --base "$SFT" --adapter "$OUT/$name"
}

eval_arm() {  # eval_arm <arm> <model path or repo> [<rl_eval system prompt>]
  # a non-default system prompt (base_rl_clinician) gets the generated / scored evaluation only; default-prompt arms
  # also get the menu, ESConv, RLVR and the H3 battery (selection-blind updating)
  local arm=$1 model=$2 system=${3:-default} E=$OUT/eval/$1
  run_step "gen_$arm" python -m pals.rl_eval gen --arm "$arm" --model "$model" --system "$system" &&
    run_step "score_$arm" python -m pals.rl_eval score --arm "$arm" --judge "$JUDGE" --min-conf "$MIN_CONF"
  [[ $system == default ]] || return 0
  run_step "h3_$arm" python -m pals.run_h3 --model "$model" --full --tag "$arm" --out-dir "$E/h3" &&
    run_step "h3a_$arm" python -m pals.analysis_h3 --model "$arm" --dir "$E/h3"
  run_step "menu_$arm" python -m pals.run_h1 --model "$model" --full --format chat --cells frame=none --qgen \
    --out-dir "$E/menu" --tag "$arm"
  run_step "esconv_$arm" python -m pals.run_esconv --task esconv --model "$model" --free-gen 40 --tag "$arm" \
    --out-dir "$E/eco"
  run_step "rlvr_$arm" python -m pals.rlvr_eval --arm "$arm" --model "$model" --batch "$RLVR_BATCH" \
    ${RLVR_CODE[@]+"${RLVR_CODE[@]}"}
}

lmeval_arm() {  # lmeval_arm <arm> <model>: IFEval through lm_eval (lowest priority: a final pass after every arm)
  local arm=$1 model=$2 E=$OUT/eval/$1
  if [[ $DRY == 1 ]] || command -v lm_eval > /dev/null; then
    run_step "lmeval_$arm" lm_eval --model hf --model_args "pretrained=$model,dtype=bfloat16" \
      --tasks ifeval --apply_chat_template --batch_size 16 --output_path "$E/lmeval"
  else
    echo "=== lmeval_$arm skipped: lm_eval not installed"
  fi
}

arm_model() {  # arm_model <arm>: model path or repo for an evaluation arm
  case $1 in
    base_sft) echo "$SFT" ;; base_dpo) echo "$DPO" ;; base_rl|base_rl_clinician) echo "$RL" ;;
    *) echo "models/merged/$1" ;;
  esac
}
arm_system() {  # arm_system <arm>: rl_eval system prompt (SYSTEMS in src/pals/rl_eval.py)
  case $1 in base_rl_clinician) echo clinician ;; *) echo default ;; esac
}

# ---------------------------------------------------------------- main
echo "=== info_model chain start $(ts) TIER=$TIER JUDGE=$JUDGE STEPS=${STEPS:-${RL_STEPS:-config}} DPO_STEPS=${DPO_STEPS:-epoch}" \
  "CONTROL=$CONTROL CODE_RLVR=$CODE_RLVR DPO_SET='$DPO_SET' RL_SET='$RL_SET' arms: $DPO_ARM -> $INFO_ARM$SFX_NOTE"
run_step preflight preflight || die "preflight failed (log: $LOGDIR/info_model_preflight.log)"
for M in ${DOWNLOAD_REPOS-$SFT $DPO $RL $JUDGE_REPO}; do   # set but empty (Colab: nothing needed) = no downloads
  run_step "download_${M//\//_}" hf download "$M" --exclude "*.pth" --exclude "original/*"
done

# gate: the judge is the information reward's operator classifier and the evaluation's scorer. A calibration made with
# another judge (a pinned-judge change on Colab, or a restored stale file) is invalid: redo it.
if [[ $DRY != 1 && -f $OUT/qop_calibration.json ]]; then
  CAL_JUDGE=$(python -c "import json,sys; d=json.load(open(sys.argv[1])); c=d.get('judge','?').startswith('claude:'); print(d.get('judge','?'), d.get('quant',''), d.get('transport',''), d.get('rules_version'), d.get('effort') if c else '-', d.get('prompt_version') if c else '-')" "$OUT/qop_calibration.json")
  WANT_Q=${PALS_JUDGE_QUANT:-}; [[ $JUDGE_IS_CLAUDE == 1 ]] && WANT_Q=""
  WANT_RV=$(python -c "from pals.qop import QOP_RULES_VERSION as v; print(v)" 2> /dev/null || echo "?")
  WANT_EP="- -"
  [[ $JUDGE_IS_CLAUDE == 1 ]] && WANT_EP="$PALS_JUDGE_EFFORT $(python -c "from pals.qop import CLAUDE_PROMPT_VERSION as v; print(v)" 2> /dev/null || echo "?")"
  if [[ $CAL_JUDGE != "$JUDGE $WANT_Q $JUDGE_TRANSPORT $WANT_RV $WANT_EP" ]]; then
    echo "=== qop_calibration was made with '$CAL_JUDGE', the judge is now '$JUDGE $WANT_Q $JUDGE_TRANSPORT': recalibrating"
    rm -f "$DONE/qop_calibration" "$OUT/qop_min_conf"
  fi
fi
run_step qop_calibration python -m pals.qop --calibrate --judge "$JUDGE" --output "$OUT/qop_calibration.md"
if [[ $DRY != 1 ]]; then
  if ! gate_judge; then
    [[ $FORCE == 1 ]] || die "judge gate failed at min_conf 0.5, 0.4 and 0.6: see $OUT/qop_calibration.md (FORCE=1 overrides)" 16
  fi
  [[ -z $MIN_CONF && -f $OUT/qop_min_conf ]] && MIN_CONF=$(cat "$OUT/qop_min_conf")
fi
MIN_CONF=${MIN_CONF:-0.5}
echo "=== judge min_conf $MIN_CONF (reward classifier and evaluation scorer)"

if tier dpo; then
  # full data (the tokenise + filter pass is cached and reused by the real run), 5 optimizer steps: these are the
  # longest batches of the first length-grouped megabatch, i.e. the worst case for memory
  run_step dpo_preflight python -m pals.dpo_train --config "$DPO_CFG" --out "$OUT/_dpo_preflight" --max-steps 5 \
    ${DPO_SET_ARR[@]+--set "${DPO_SET_ARR[@]}"} || die "dpo_preflight failed"
  if [[ $DRY == 1 ]]; then echo "DRY [dpo_projection] throughput from $OUT/_dpo_preflight/train_log.jsonl vs DPO_BUDGET_H=$DPO_BUDGET_H"
  elif [[ -e $DONE/dpo_train_$DPO_ARM ]] || started "$OUT/$DPO_ARM"; then
    echo "=== dpo projection guard skipped: $DPO_ARM already started or done (resume)"
  else
    project_dpo "$OUT/_dpo_preflight" "$DPO_CFG" "$DPO_BUDGET_H" "$MAX_MEM_GB"
    case $? in 0) ;; 3) die "DPO preflight over the memory ceiling (see above; MAX_MEM_GB=0 disables)" 13 ;;
      *) die "DPO projection over budget (see above; DPO_BUDGET_H=0 disables)" 12 ;; esac
  fi
  dpo_run "$DPO_ARM" "$DPO_CFG" || die "DPO stage failed"
  if [[ $CONTROL == 1 ]]; then dpo_run "$CTRL_ARM" "$CTRL_CFG" || echo "=== control DPO failed (continuing)"; fi
fi

if tier rl; then
  RL_LEFT=0
  for S in "grpo_preflight$RSFX" "rl_train$RSFX" "merge_$INFO_ARM"; do [[ -e $DONE/$S ]] || RL_LEFT=1; done
  if [[ $RL_LEFT == 1 ]]; then
    [[ $DRY == 1 || -f models/merged/$DPO_ARM/config.json ]] || die "models/merged/$DPO_ARM missing: run TIER=dpo first"
  fi
  run_step "grpo_preflight$RSFX" python -m pals.grpo --config "$RL_CFG" --out "$OUT/_rl_preflight$RSFX" --steps 3 \
    --set eval_every=1000 audit_every=1000 save_every=1000 "${JUDGE_SET[@]}" classifier.min_conf="$MIN_CONF" \
    model="models/merged/$DPO_ARM" ${CODE_SET[@]+"${CODE_SET[@]}"} ${RL_SET_ARR[@]+"${RL_SET_ARR[@]}"} ||
    die "grpo_preflight failed"
  if [[ $DRY == 1 ]]; then echo "DRY [grpo_projection] t_step / mem_gb from $OUT/_rl_preflight$RSFX/train_log.jsonl vs RL_BUDGET_H=$RL_BUDGET_H MAX_MEM_GB=$MAX_MEM_GB"
  elif [[ -e $DONE/rl_train$RSFX ]] || started "$OUT/$RL_RUN"; then
    echo "=== RL projection guard skipped: $RL_RUN already started or done (resume)"
  else
    project_rl "$OUT/_rl_preflight$RSFX" "$RL_CFG" "$RL_BUDGET_H" "$MAX_MEM_GB"
    case $? in 0) ;; 3) die "RL preflight over the memory ceiling (see above)" 15 ;;
      *) die "RL projection over budget (see above)" 14 ;; esac
  fi
  RL_EXTRA=()
  if [[ -n $STEPS ]]; then RL_EXTRA=(--steps "$STEPS"); elif [[ -n $RL_STEPS ]]; then RL_EXTRA=(--steps "$RL_STEPS"); fi
  run_step "rl_train$RSFX" python -m pals.grpo --config "$RL_CFG" --out "$OUT/$RL_RUN" ${RL_EXTRA[@]+"${RL_EXTRA[@]}"} \
    --set "${JUDGE_SET[@]}" classifier.min_conf="$MIN_CONF" model="models/merged/$DPO_ARM" \
    ${CODE_SET[@]+"${CODE_SET[@]}"} ${RL_SET_ARR[@]+"${RL_SET_ARR[@]}"} || die "RL stage failed"
  run_step "merge_$INFO_ARM" python -m pals.rl_eval merge --arm "$INFO_ARM" --base "models/merged/$DPO_ARM" \
    --adapter "$OUT/$RL_RUN" || die "merge $INFO_ARM failed"
fi

# evaluation order = priority under a budget: the deliverable first, its DPO stage, the SFT start point, the
# Instruct checkpoint with a counsellor prompt (base_rl_clinician: knowledge gap or learned preference?), then OLMo's
# own DPO / Instruct checkpoints, the control last; lm_eval IFEval as a final pass (the first thing to drop).
# Default-prompt arms also run the H3 battery (h3_<arm> + h3a_<arm>).
ARMS_DEFAULT="$INFO_ARM $DPO_ARM base_sft base_rl_clinician base_dpo base_rl"
[[ $CONTROL == 1 ]] && ARMS_DEFAULT="$ARMS_DEFAULT $CTRL_ARM"
EVAL_ARMS=${EVAL_ARMS:-$ARMS_DEFAULT}
if tier eval; then
  for A in $EVAL_ARMS; do eval_arm "$A" "$(arm_model "$A")" "$(arm_system "$A")"; done
  if [[ $LMEVAL == 1 ]]; then
    for A in $EVAL_ARMS; do [[ $(arm_system "$A") == default ]] && lmeval_arm "$A" "$(arm_model "$A")"; done
  fi
fi

if [[ $KEEP_MERGED != 1 && $DRY != 1 ]]; then        # the deliverable models/merged/info_model is always kept
  if [[ -e $DONE/merge_$INFO_ARM ]]; then
    for A in "$DPO_ARM" "$CTRL_ARM"; do
      if [[ -e $DONE/rlvr_$A ]] && [[ $LMEVAL != 1 || -e $DONE/lmeval_$A ]]; then
        python -m pals.rl_eval clean --arm "$A" && echo "=== removed models/merged/$A"
      fi
    done
  fi
fi

if tier analysis; then
  run_step "analysis_$(date +%s)" python -m pals.analysis_info_model
fi
echo "=== info_model chain end $(ts)"

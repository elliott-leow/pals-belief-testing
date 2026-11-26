#!/usr/bin/env bash
# Colab environment for scripts/run_info_model.sh (called by session.py run; idempotent within a session).
#   - project venv at $REPO/.venv (run_info_model.sh activates it): torch 2.14.1 cu128, requirements-a100.txt (the
#     pins that passed the laptop gates), the project, optional lm-eval / anthropic / bitsandbytes / fast kernels,
#     every optional package installed with the pins as constraints so nothing drifts underneath
#   - nltk punkt_tab, HF cache on the ephemeral disk (HF_HOME=/content/hf), untracked data from the run repo's bundle,
#     verified byte-for-byte against data/olmo3/prepared/MANIFEST.sha256
# Env: REPO, PALS_BUNDLE (the bundle/ files the driver downloaded from the run repo), PALS_STATE (the control copy of
#      state/), LMEVAL (1), SUPERVISE, FAST_KERNELS (1: flash-linear-attention for the Qwen3.5 judge;
#      its absence is fatal unless ALLOW_SLOW_JUDGE=1)
set -euo pipefail
REPO=${REPO:-/content/social_acc_test}
PALS_BUNDLE=${PALS_BUNDLE:-/content/pals_local/bundle}
PALS_STATE=${PALS_STATE:-/content/pals_local/hub_ctrl/state}
VENV=$REPO/.venv
PY=$VENV/bin/python
export HF_HOME=${HF_HOME:-/content/hf} NLTK_DATA=${NLTK_DATA:-/content/nltk_data} UV_LINK_MODE=copy
cd "$REPO"
STAMP=/content/.pals_setup_$(sha256sum requirements-a100.txt | cut -c1-12)
step() { echo "[setup $(date -u +%H:%M:%S)] $*"; }

if [[ ! -f $STAMP ]]; then
  step "uv + venv (python 3.12)"
  python3 -m pip install -q uv
  uv venv --python 3.12 "$VENV"
  step "torch 2.14.1 (cu128)"
  uv pip install --python "$PY" -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu128
  step "pinned requirements"
  uv pip install --python "$PY" -q -r requirements-a100.txt
  uv pip install --python "$PY" -q -e . --no-deps
  C=(-c requirements-a100.txt)
  if [[ ${LMEVAL:-1} == 1 ]]; then
    step "lm-eval (optional; constrained to the pins)"
    uv pip install --python "$PY" -q "${C[@]}" lm-eval || echo "[setup] WARNING: lm-eval failed to install: LMEVAL steps will be skipped"
  fi
  if [[ ${SUPERVISE:-0} == 1 ]]; then       # optional unattended API supervisor only (off by default)
    step "anthropic SDK (supervisor)"
    uv pip install --python "$PY" -q "${C[@]}" anthropic || echo "[setup] WARNING: anthropic SDK failed: supervisor off"
  fi
  step "bitsandbytes (only used for the NF4 judge fallback)"
  uv pip install --python "$PY" -q "${C[@]}" bitsandbytes || echo "[setup] WARNING: bitsandbytes failed: NF4 judge fallback unavailable"
  if [[ ${FAST_KERNELS:-1} == 1 ]]; then
    step "flash-linear-attention (Qwen3.5 Gated-DeltaNet kernels for the judge; without it the judge runs 3-10x slower)"
    uv pip install --python "$PY" -q "${C[@]}" flash-linear-attention || echo "[setup] WARNING: fla failed: slow judge"
  fi
  "$PY" -c "import nltk; nltk.download('punkt_tab', download_dir='$NLTK_DATA', quiet=True)"
  touch "$STAMP"
else
  step "venv already built this session ($STAMP)"
fi

# ---- the reward judge: Claude Sonnet 5.5 through headless Claude Code (cli). No automatic API fallback. ----------
# pinned judge / transport from the store (state/state.json) if a session already pinned them, else cell 1's env
read -r PIN_JUDGE PIN_TR < <(python3 - "$PALS_STATE/state.json" <<'PY2'
import json, os, sys
try:
    st = json.load(open(sys.argv[1]))
except Exception:
    st = {}
print(st.get("judge") or os.environ.get("JUDGE") or "claude", st.get("judge_transport") or os.environ.get("PALS_JUDGE_TRANSPORT") or "cli")
PY2
)
mkdir -p /content/pals_local
rm -f /content/pals_local/judge_ping_ok
if [[ $PIN_JUDGE == claude* ]]; then
  MODEL=${PIN_JUDGE#claude:}; [[ $MODEL == claude ]] && MODEL=claude-sonnet-5-5
  USE_TR=$PIN_TR
  if [[ $USE_TR == cli ]]; then
    if [[ ! -d /content ]]; then
      echo "[setup] not on Colab: Claude Code is not installed by this script"; exit 6
    fi
    CC_VERSION=${CLAUDE_CODE_VERSION:-2.1.310}     # the version whose flags were verified on the laptop
    if ! claude --version 2> /dev/null | grep -q "^$CC_VERSION"; then          # once per VM
      step "Node + Claude Code $CC_VERSION (headless judge transport)"
      if ! node -e 'process.exit(parseInt(process.versions.node) >= 18 ? 0 : 1)' 2> /dev/null; then
        curl -fsSL https://deb.nodesource.com/setup_20.x | bash - > /dev/null && apt-get install -y -qq nodejs > /dev/null
      fi
      npm install -g --silent "@anthropic-ai/claude-code@$CC_VERSION"
    fi
  fi
  # the ping goes through the REAL judge path (qop.ClaudeQOP + its transport, exact flags) on two fresh items,
  # so a flag the CLI rejects fails here, before any GPU work, not 10 minutes into the chain
  judge_ping() {
    PALS_JUDGE_TRANSPORT=$1 "$PY" - "$MODEL" "$1" <<'PY3'
import os, sys, tempfile, time
from pals.qop import ClaudeQOP, CLAUDE_PROMPT_VERSION
q = ClaudeQOP(model=sys.argv[1], min_conf=0.0, transport=sys.argv[2], batch=2, log_dir=tempfile.mkdtemp(),
              stage="ping", max_wait_s=120)
stamp = time.strftime("%H%M%S")
out = q.classify_many([{"user": f"My boss usually ignores my emails ({stamp}).", "reply": "How often does that happen?"},
                       {"user": f"I keep missing the bus ({stamp}).", "reply": "Describe the last three mornings."}])
bad = [o for o in out if o.get("judge_error")]
print(f"[setup] judge ping via {sys.argv[2]}: ops {[o['op'] for o in out]}, errors {len(bad)}, usage {q.usage}")
open("/content/pals_local/judge_prompt_version", "w").write(CLAUDE_PROMPT_VERSION)
sys.exit(1 if bad else 0)
PY3
  }
  if [[ $USE_TR == cli ]] && ! judge_ping cli; then
    echo "[setup] FATAL: the reward judge (Claude Sonnet 5.5 through Claude Code) does not answer. There is no API"
    echo "        fallback. Check the CLAUDE_CODE_OAUTH_TOKEN Colab secret (make it on the laptop with"
    echo "        'claude setup-token'), the plan's usage limits (/usage), then run the notebook again."
    exit 5
  fi
  if [[ $USE_TR == api ]]; then      # unsupported developer option: pinned explicitly AND ALLOW_API_JUDGE=1
    if [[ ${ALLOW_API_JUDGE:-0} != 1 ]]; then
      echo "[setup] FATAL: the judge is pinned to the api transport, which is not supported for this run (the reward"
      echo "        judge is Claude Code only). Set ALLOW_API_JUDGE=1 only for a deliberate developer test."
      exit 5
    fi
    "$PY" -c "import anthropic" 2> /dev/null || uv pip install --python "$PY" -q -c requirements-a100.txt anthropic
    judge_ping api || { echo "[setup] FATAL: the api judge transport does not answer"; exit 5; }
  fi
  # a working judge clears any outage record of an earlier session (locally here; the driver deletes it on the store)
  rm -f "$REPO/results/info_model/judge_log/health.json"
  touch /content/pals_local/judge_ping_ok
  # the laptop's judge cache (bundle/judge/cache.jsonl) makes the calibration gate free when nothing newer is restored
  if [[ -f $PALS_BUNDLE/judge/cache.jsonl && ! -f $REPO/results/info_model/judge_log/cache.jsonl ]]; then
    mkdir -p "$REPO/results/info_model/judge_log" && cp "$PALS_BUNDLE/judge/cache.jsonl" "$REPO/results/info_model/judge_log/"
    echo "[setup] judge cache from the laptop installed ($(wc -l < "$REPO/results/info_model/judge_log/cache.jsonl") judgments)"
  fi
  echo "$USE_TR" > /content/pals_local/judge_transport
fi

step "data: untracked files from the run repo's bundle/, verified against MANIFEST.sha256"
if ! (cd "$REPO" && sha256sum --quiet -c data/olmo3/prepared/MANIFEST.sha256 2>/dev/null); then
  tar -xf "$PALS_BUNDLE/data.tar" -C "$REPO"
fi
(cd "$REPO" && sha256sum -c data/olmo3/prepared/MANIFEST.sha256) || { echo "[setup] DATA CHECK FAILED"; exit 3; }

step "checks"
"$PY" - <<'PY'
import importlib, os, torch, transformers, peft, trl
print(f"[setup] torch {torch.__version__} cuda {torch.version.cuda} available={torch.cuda.is_available()} "
      f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}")
print(f"[setup] transformers {transformers.__version__} peft {peft.__version__} trl {trl.__version__}")
for m in ("fla", "bitsandbytes", "lm_eval", "anthropic"):
    try:
        importlib.import_module(m)
        print(f"[setup] optional {m}: ok")
    except Exception as e:
        print(f"[setup] optional {m}: missing ({type(e).__name__})")
import nltk
nltk.data.find("tokenizers/punkt_tab")
assert torch.cuda.is_available() or os.environ.get("FAKE_GPU"), "no CUDA device"
try:
    import fla  # noqa: F401  Gated-DeltaNet kernels of the Qwen3.5 judge
except Exception as e:
    if os.environ.get("ALLOW_SLOW_JUDGE") != "1":
        raise SystemExit(f"[setup] FATAL: flash-linear-attention is not importable ({type(e).__name__}): the Qwen3.5 "
                         "judge would run 3-10x slower and the RL budget guard would silently cut RL steps. Fix the "
                         "install, or set ALLOW_SLOW_JUDGE=1 in cell 1 to accept it knowingly.")
    print("[setup] WARNING: no flash-linear-attention, ALLOW_SLOW_JUDGE=1: slow judge accepted")
PY
df -h /content | tail -1 | awk '{print "[setup] /content disk: "$4" free of "$2}'

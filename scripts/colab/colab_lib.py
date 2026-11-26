"""Colab support for scripts/run_info_model.sh: GPU-hours ledger, knob selection from the detected card, budget
decisions per step, crash-safe store sync / restore (scripts/colab/mirror.py), marker hygiene across sessions. Standard library only (it runs
under Colab's system python before the project venv exists). Tested in tests/test_colab.py.

Times: every timestamp is epoch seconds (time.time(), UTC-based, independent of the VM's time zone) with an ISO-8601
UTC string beside it for humans ("...Z"). Hours are wall-clock runtime hours while a session driver is alive: that is
what Colab bills for an attached A100, idle or not.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

# ---------------------------------------------------------------- budget constants (docs/INFO_MODEL_PIPELINE.md §9)
BUDGET_H = 50.0          # total A100 hours for the whole project
FINAL_RESERVE_H = 0.5    # never start work that would eat this: final sync, analysis, STATUS
SESSION_CAP_H = 23.4     # Colab Pro+ sessions end around 24 h; stop starting steps before that
HEARTBEAT_S = int(os.environ.get("PALS_HEARTBEAT_S", "60"))   # local ledger heartbeat
COMMIT_S = int(os.environ.get("PALS_COMMIT_S", "300"))         # heartbeat / lock / STATUS / events commit to the store
LOST_PAD_S = COMMIT_S + HEARTBEAT_S       # a lost session counts to its last STORED heartbeat + this
SESSION_PAD_H = 0.05     # runtime billed before the driver starts (connect, secrets, bootstrap cell), per session
SESSION_OVERHEAD_H = 0.4 # setup + downloads + re-merges each new session costs (estimate; the ledger measures it)
PLAN_DPO_H = 14.0        # stage caps of the 50 h plan (40 GB card)
PLAN_RL_H = 13.0
RL_MIN_H = 5.0           # an RL stage shorter than this is not worth starting; DPO is squeezed to leave it
DPO_EPOCH_STEPS = 1439   # 46,048 pairs / 32
RL_STEPS_DESIGN = 300
DPO_SAVE_EVERY = 100     # Colab checkpoint intervals (DPO_SET / RL_SET save_every), see select_knobs
RL_SAVE_EVERY = 10

CORE_ARMS = ("info_model", "dpo_noq", "base_sft")
CLINICIAN_ARM = "base_rl_clinician"   # Instruct + counsellor system prompt: gen + score only, no H3 / menu / lm_eval
EVAL_KINDS = ("gen", "score", "menu", "esconv", "rlvr")
H3_KINDS = ("h3", "h3a")              # run_h3 battery + analysis_h3, every default-prompt arm
PROMPT_KINDS = ("gen", "score")       # system-prompt arms
# hours per step on a 40 GB A100 (estimates; replaced by ledger measurements of the same step name when available)
EST_H = {"preflight": 0.05, "download": 0.1, "qop_calibration": 0.4, "dpo_preflight": 0.4, "merge": 0.25,
         "grpo_preflight": 0.4, "gen": 0.3, "score": 0.25, "menu": 0.3, "esconv": 0.2, "rlvr": 0.3, "lmeval": 0.3,
         "h3": 0.3, "h3a": 0.02, "analysis": 0.02, "dpo_train": PLAN_DPO_H, "rl_train": PLAN_RL_H}
# skip priority: rank 0 = mandatory; higher ranks are skipped first when the budget runs short
# rank 1: the H3 battery of the core arms and the base_rl_clinician arm (just below the core evaluation)
RANK = {"mandatory": 0, "core_extra": 1, "base_dpo": 2, "base_rl": 3, "control": 4, "lmeval": 5}

# judges: bf16 weight sizes (GiB, safetensors on the Hub incl. any non-text weights: upper bounds)
JUDGE_DEFAULT = "claude"                 # Claude Sonnet 5.5 via headless Claude Code (or the API): off-GPU
JUDGE_QWEN = ("Qwen/Qwen3.5-9B", "nf4")  # the local no-API path on 40 GB: the 4-bit 9B passed the laptop gate
JUDGE_FALLBACK = JUDGE_QWEN              # (kept for the Qwen path: a failed Qwen3.5-4B gate moves here)
JUDGE_TRANSPORTS = ("cli",)              # api: unsupported developer option, never selectable by knobs
JUDGE_GIB = {("claude", ""): 0.0, ("Qwen/Qwen3.5-4B", ""): 8.7, ("Qwen/Qwen3.5-9B", ""): 18.0, ("Qwen/Qwen3.5-9B", "nf4"): 6.5,
             ("Qwen/Qwen3.5-9B", "int8"): 10.5, ("Qwen/Qwen3.5-4B", "nf4"): 3.5}


def utc(ts: float | None = None) -> str:
    return _dt.datetime.fromtimestamp(time.time() if ts is None else ts, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a unique temp file in the same directory + os.replace (atomic on POSIX
    for a single file): a reader sees the old or the new content, never a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}_{threading.get_ident()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def file_lock(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------- ledger (pure functions on a dict + IO class)
def new_ledger(budget_h: float = BUDGET_H) -> dict:
    return {"version": 1, "budget_h": budget_h, "sessions": [], "steps": [], "time_note":
            "epoch seconds; *_utc strings are UTC; hours = runtime wall clock while the driver ran (+ pads)"}


def session_hours(s: dict, now: float) -> float:
    end = s["end"] if s.get("end") is not None else now
    return max(0.0, end - s["start"]) / 3600 + s.get("pad_h", 0.0)


def used_hours(led: dict, now: float) -> float:
    return sum(session_hours(s, now) for s in led["sessions"])


def remaining_hours(led: dict, now: float) -> float:
    return led["budget_h"] - used_hours(led, now)


def close_lost_sessions(led: dict, now: float, orphan_alive: bool = False) -> list[str]:
    """Sessions without an end record died (runtime recycled, disconnect, OOM-killed VM): end them at their last
    stored heartbeat + one commit interval (the most they can have run unrecorded). orphan_alive: the dead driver's chain
    is still running on this VM (adopted now), so its GPU time ran until `now`: count it."""
    lost = []
    for s in led["sessions"]:
        if s.get("end") is None:
            s["end"] = now if orphan_alive else min(now, s["last"] + LOST_PAD_S)
            s["end_utc"] = utc(s["end"])
            s["end_reason"] = ("lost driver, orphaned chain adopted: counted until now" if orphan_alive else
                               "lost: no stop record (counted to the last stored heartbeat + one commit interval)")
            lost.append(s["id"])
    for st in led["steps"]:
        if st.get("end") is None and st["session"] in lost:
            st["end"], st["rc"] = next(s["end"] for s in led["sessions"] if s["id"] == st["session"]), "lost"
    return lost


def start_session(led: dict, sid: str, gpu: str, vram_gib: float, now: float, pad_h: float = SESSION_PAD_H,
                  orphan_alive: bool = False) -> dict:
    close_lost_sessions(led, now, orphan_alive)
    s = {"id": sid, "gpu": gpu, "vram_gib": round(vram_gib, 1), "start": now, "start_utc": utc(now), "last": now,
         "last_utc": utc(now), "end": None, "pad_h": pad_h, "step": None}
    led["sessions"].append(s)
    return s


def _session(led: dict, sid: str) -> dict:
    for s in led["sessions"]:
        if s["id"] == sid:
            return s
    raise KeyError(f"session {sid} not in ledger")


def heartbeat(led: dict, sid: str, now: float, step: str | None = None) -> None:
    s = _session(led, sid)
    if s.get("end") is None:
        s["last"], s["last_utc"] = now, utc(now)
        if step is not None:
            s["step"] = step


def end_session(led: dict, sid: str, now: float, reason: str) -> None:
    s = _session(led, sid)
    if s.get("end") is None:
        s["last"], s["last_utc"] = now, utc(now)
        s["end"], s["end_utc"], s["end_reason"] = now, utc(now), reason
    for st in led["steps"]:
        if st["session"] == sid and st.get("end") is None:
            st["end"], st["rc"] = now, "interrupted"


def step_start(led: dict, sid: str, step: str, now: float) -> None:
    led["steps"].append({"step": step, "session": sid, "start": now, "start_utc": utc(now), "end": None, "rc": None})
    heartbeat(led, sid, now, step)


def step_end(led: dict, sid: str, step: str, rc, now: float) -> None:
    for st in reversed(led["steps"]):
        if st["step"] == step and st["session"] == sid and st.get("end") is None:
            st["end"], st["end_utc"], st["rc"] = now, utc(now), rc
            st["hours"] = round((now - st["start"]) / 3600, 3)
            break
    heartbeat(led, sid, now, None)


def hours_by_stage(led: dict, now: float) -> dict:
    out: dict[str, float] = {}
    for st in led["steps"]:
        end = st["end"] if st.get("end") is not None else now
        k = stage_of(st["step"])
        out[k] = out.get(k, 0.0) + (end - st["start"]) / 3600
    accounted = sum(out.values())
    out["overhead (setup, idle, between steps)"] = max(0.0, used_hours(led, now) - accounted)
    return {k: round(v, 2) for k, v in out.items()}


def measured_step_h(led: dict, step: str) -> float | None:
    """Duration of the last successful run of `step` (any session), for estimates of steps that repeat per session.
    Evaluation steps fall back to the median measured duration of the same kind on other arms (e.g. the first
    measured h3_* step replaces the laptop-extrapolated H3 estimate for every arm)."""
    for st in reversed(led["steps"]):
        if st["step"] == step and st.get("rc") == 0 and st.get("hours") is not None:
            return st["hours"]
    m = re.match(r"^(gen|score|menu|esconv|rlvr|lmeval|h3a|h3)_", step)
    if m:
        hs = sorted(st["hours"] for st in led["steps"] if st.get("rc") == 0 and st.get("hours") is not None
                    and re.match(rf"^{m.group(1)}_", st["step"]) and not (m.group(1) == "h3" and st["step"].startswith("h3a_")))
        if hs:
            return hs[len(hs) // 2]
    return None


class Ledger:
    """The ledger file: master copy local (under a file lock: the driver's heartbeat thread and the chain's step hook
    write it concurrently), written to the control copy state/ledger.json, which every commit pushes to the store (the
    cross-session source of truth)."""

    def __init__(self, local: Path, drive: Path | None, budget_h: float = BUDGET_H, clock=time.time):
        self.local, self.drive, self.budget_h, self.clock = Path(local), Path(drive) if drive else None, budget_h, clock
        self.lock = self.local.with_name(self.local.name + ".lock")
        self.warn: list[str] = []

    def load(self) -> dict:
        d = read_json(self.local)
        if d is None and self.drive is not None:
            d = read_json(self.drive)
        if d is None:
            d = new_ledger(self.budget_h)
        d["budget_h"] = self.budget_h
        return d

    def save(self, d: dict) -> None:
        text = json.dumps(d, indent=1)
        atomic_write_text(self.local, text)
        if self.drive is not None:
            try:
                atomic_write_text(self.drive, text)
            except OSError as e:              # keep going, the local copy is authoritative
                self.warn.append(f"{utc()} ledger control-copy write failed: {e!r}")

    def update(self, fn) -> dict:
        with file_lock(self.lock):
            d = self.load()
            fn(d, self.clock())
            self.save(d)
            return d

    def snapshot(self) -> dict:
        with file_lock(self.lock):
            return self.load()


# ---------------------------------------------------------------- step classes, estimates, budget decision
def arm_of(step: str) -> str | None:
    m = re.match(r"^(gen|score|menu|esconv|rlvr|lmeval|h3a|h3)_(.+)$", step)
    return m.group(2) if m else None


def stage_of(step: str) -> str:
    if step == "preflight" or step.startswith("download_"):
        return "setup"
    if step == "qop_calibration":
        return "gate"
    if "dpo_all_matched" in step:
        return "control"
    if step.startswith("dpo_"):
        return "dpo"
    if step.startswith(("grpo_preflight", "rl_train")):
        return "rl"
    if step.startswith("merge_"):
        return "merge"
    if step.startswith("analysis"):
        return "analysis"
    if step.startswith("lmeval_"):
        return "lmeval"
    arm = arm_of(step)
    if arm is not None:
        if arm == CLINICIAN_ARM:
            return "eval_clinician"
        if step.startswith("h3"):
            return "eval_h3"
        return "eval_core" if arm.replace("_smoke", "") in CORE_ARMS else "eval_extra"
    return "other"


def rank_of(step: str) -> int:
    if step.startswith("lmeval_"):
        return RANK["lmeval"]
    if "dpo_all_matched" in step:
        return RANK["control"]
    arm = arm_of(step)
    if arm in ("base_dpo", "base_rl"):
        return RANK[arm]
    if arm == CLINICIAN_ARM or (arm is not None and step.startswith("h3")):
        return RANK["core_extra"]
    return RANK["mandatory"]


def est_h(step: str, led: dict | None = None, prog: dict | None = None) -> float:
    """Full remaining duration of `step` (trainers: the rest of the stage from their progress)."""
    if prog is not None:
        if step.startswith("dpo_train_") and "dpo_all_matched" not in step:
            return prog.get("dpo", {}).get("remaining_h", EST_H["dpo_train"])
        if step.startswith("rl_train"):
            return prog.get("rl", {}).get("remaining_h", EST_H["rl_train"])
    if step.startswith("dpo_train_"):
        return EST_H["dpo_train"]
    if led is not None:
        m = measured_step_h(led, step)
        if m is not None:
            return m
    for k in ("download", "merge", "gen", "score", "menu", "esconv", "rlvr", "lmeval", "h3a", "h3", "analysis"):
        if step.startswith(k):
            return EST_H[k]
    return EST_H.get(step.replace("_smoke", ""), 0.3)


def need_h(step: str, led: dict | None = None, prog: dict | None = None) -> float:
    """Hours until the step reaches its next save point: a whole step, or one checkpoint interval of a trainer."""
    if prog is not None and step.startswith("dpo_train_"):
        return prog.get("dpo", {}).get("ckpt_interval_h", 1.2)
    if prog is not None and step.startswith("rl_train"):
        return prog.get("rl", {}).get("ckpt_interval_h", 0.6)
    return est_h(step, led, prog)


def pre_step_decision(step: str, remaining_h: float, session_h: float, pending: list[str], led: dict | None = None,
                      prog: dict | None = None, reserve_h: float = FINAL_RESERVE_H,
                      session_cap_h: float = SESSION_CAP_H) -> tuple[str, str]:
    """('go'|'skip'|'stop', reason) for a step about to start. pending = steps not done yet, in chain order.
    - stop when the session would hit Colab's cap before the step's next save point (reconnect and resume);
    - mandatory step: stop when its save point does not fit in the remaining budget;
    - optional step (rank r > 0): skip when its save point plus everything of higher priority (rank < r) still
      pending does not fit: lm_eval goes first, then the control arm, then base_rl, then base_dpo."""
    if step.startswith("analysis"):
        return "go", "analysis is always run"
    n = need_h(step, led, prog)
    if session_h + n > session_cap_h:
        return "stop", (f"session cap: {session_h:.1f} h elapsed + {n:.2f} h to the next save point > "
                        f"{session_cap_h} h; reconnect a new session to resume")
    avail = remaining_h - reserve_h
    r = rank_of(step)
    if r == 0:
        if n > avail:
            return "stop", f"budget: {n:.2f} h to the next save point > {avail:.2f} h left (after {reserve_h} h reserve)"
        return "go", f"{n:.2f} h <= {avail:.2f} h left"
    ahead = sum(est_h(p, led, prog) for p in pending if p != step and rank_of(p) < r)
    if n + ahead > avail:
        return "skip", (f"budget priority: {n:.2f} h + {ahead:.2f} h of higher-priority work pending > "
                        f"{avail:.2f} h left")
    return "go", f"{n:.2f} h + {ahead:.2f} h pending <= {avail:.2f} h left"


# ---------------------------------------------------------------- the chain's step list (mirrors run_info_model.sh)
def chain_steps(judge_repos: list[str], control: bool = False, lmeval: bool = True,
                eval_arms: list[str] | None = None) -> list[str]:
    """Step names in chain order for the real (non-smoke) run."""
    s = ["preflight"] + [f"download_{r.replace('/', '_')}" for r in judge_repos] + ["qop_calibration",
         "dpo_preflight", "dpo_train_dpo_noq", "merge_dpo_noq"]
    if control:
        s += ["dpo_train_dpo_all_matched", "merge_dpo_all_matched"]
    s += ["grpo_preflight", "rl_train", "merge_info_model"]
    arms = eval_arms or default_arms(control)
    for a in arms:
        s += arm_steps(a)
    if lmeval:
        s += [f"lmeval_{a}" for a in arms if a != CLINICIAN_ARM]
    return s


def default_arms(control: bool = False) -> list[str]:
    """Evaluation arms in chain (= priority) order, as run_info_model.sh ARMS_DEFAULT."""
    return list(CORE_ARMS) + [CLINICIAN_ARM, "base_dpo", "base_rl"] + (["dpo_all_matched"] if control else [])


def arm_steps(arm: str) -> list[str]:
    """Steps of one arm in eval_arm order (gen, score, then h3 + h3a, menu, esconv, rlvr; prompt arms gen + score)."""
    if arm == CLINICIAN_ARM:
        return [f"{k}_{arm}" for k in PROMPT_KINDS]
    return [f"{k}_{arm}" for k in ("gen", "score") + H3_KINDS + ("menu", "esconv", "rlvr")]


def done_steps(repo: Path) -> set[str]:
    d = Path(repo) / "logs" / "info_model_done"
    return {p.name for p in d.iterdir()} if d.exists() else set()


# ---------------------------------------------------------------- knob selection from VRAM
def select_knobs(vram_gib: float, judge: str | None = None, judge_quant: str = "") -> dict:
    """Card-dependent knobs. With the default Claude judge (off-GPU) the 40 GB RL setting is micro_batch 16,
    micro_tokens 12288, gen_tokens 32768 (numbers in the code below and docs §9.2); the Qwen-judge numbers follow.
    Numbers (GiB; OLMo-3 7B: 32 layers x 32 KV heads x 128 dims x K,V x bf16 = 0.5 MiB of KV
    cache per token; vocab 100,278):

    RL, 40 GB card (39.4 GiB usable):
      policy bf16 13.6 + LoRA r16 weights/grads/AdamW 0.6 + judge (Qwen3.5-4B bf16 8.7) = 22.9 static.
      generation, gen_tokens 20480: KV <= 20480 x 0.5 MiB = 10 GiB, worst single prompt (ifeval max 2,032-token prompt
        + 1,024 new) x 8 samples = 24.4k tokens = 11.9 GiB -> peak <= 34.8, typical (prompt p50 112-201) ~28.
        The old setting (micro_batch 16 -> 2 prompts x 8 samples) reaches 16 x 3,056 x 0.5 MiB = 23.9 GiB -> 46.8: OOM.
      log-prob pass, micro_tokens 8192: checkpointed layer inputs 8192 x 4096 x 2 B x 32 = 2 GiB, one recomputed layer
        ~1 GiB, LM head on completion tokens only (<= ~7k of the 8,192) x 100,278 x (2 + 4 + 4 B) <= 6.5 GiB
        -> peak <= 32.4. micro_tokens 16384 doubles all three -> ~42: OOM.
      Qwen3.5-9B bf16 judge (18 GiB) leaves 40 - 32.2 static = ~7 GiB for KV + log-probs: does not fit; 9B in NF4
        (~6.5 GiB) fits like the 4B and is the fallback when the 4B judge fails the calibration gate.
      MAX_MEM_GB (allocated) = floor(min(vram - 4.5, 0.91 vram)) = 35 for nvidia-smi's 40,960 MiB (40.0 GiB),
      72 (80 GB).
    DPO, 40 GB card: policy 13.6 + LoRA r64 (160M params: weights, grads, AdamW) 2.4 + activations with checkpointing
      at per_device_batch 4 (8 x 4096 tokens: layer inputs 8 GiB + recomputed layer ~3 GiB + TRL chunked logits) ->
      30-35 GiB worst case = no headroom; per_device_batch 2 x grad_accum 16 (same 32-pair batch) -> ~25 GiB.
    rlvr_eval: batch 32 x (prompt + 1,024) tokens of KV on the longest-first batch ~32 GiB + 13.6 -> batch 16 on 40 GB.
    80 GB card: config defaults (micro_batch 16, micro_tokens 16384) plus gen_tokens 49152 (16 x 3,072: the old
      worst case, but short ask/informed prompts batch up to 64 sequences), DPO batch 4 x 8, rlvr batch 32.
    Both: checkpoints every 100 DPO steps / 10 RL steps (Colab sessions can die at any time; a checkpoint costs
      seconds), DPO keep_optimizer=all (the Trainer resumes optimizer AND LR scheduler only from a checkpoint that
      has optimizer.pt; the store keeps it for the newest two, either must be resumable; ~1.3 GB each, ~19 GB local disk for
      a full epoch) and the judge pinned for the whole project (reward and scorer must be the same judge, and a later
      session may get a different card)."""
    judge = judge or JUDGE_DEFAULT
    jg = JUDGE_GIB.get((judge, judge_quant), 0.0 if judge.startswith("claude") else 18.0)
    k = {"JUDGE": judge, "PALS_JUDGE_QUANT": judge_quant, "MAX_MEM_GB": str(int(min(vram_gib - 4.5, 0.91 * vram_gib)))}
    if vram_gib < 30:
        raise ValueError(f"{vram_gib:.0f} GiB GPU: below the 40 GB minimum of this plan")
    if vram_gib < 70 and jg == 0.0:
        # judge off-GPU (Claude): static 14.2 GiB; generation gen_tokens 32768 (KV <= 16 GiB) -> <= 30.2;
        # log-prob micro_tokens 12288 (layer inputs 3 + recompute 1.5 + LM head <= 9.7) -> <= 28.4; micro_batch 16
        k.update(card="A100-40GB", DPO_SET=f"per_device_batch=2 grad_accum=16 save_every={DPO_SAVE_EVERY} keep_optimizer=all",
                 RL_SET=f"micro_batch=16 micro_tokens=12288 gen_tokens=32768 gen_batch=64 save_every={RL_SAVE_EVERY}",
                 RLVR_BATCH="16")
    elif vram_gib < 70:
        k.update(card="A100-40GB", DPO_SET=f"per_device_batch=2 grad_accum=16 save_every={DPO_SAVE_EVERY} keep_optimizer=all",
                 RL_SET=f"micro_batch=8 micro_tokens=8192 gen_tokens=20480 gen_batch=64 save_every={RL_SAVE_EVERY}",
                 RLVR_BATCH="16")
        static = 13.6 + 0.6 + jg
        if static + 11.9 > vram_gib - 4.0:
            k["rl_blocked"] = (f"judge {judge} {judge_quant or 'bf16'} ({jg} GiB) + policy leaves no room for the RL KV "
                               f"cache on a {vram_gib:.0f} GiB card: get an 80 GB card for the RL stage")
    else:
        k.update(card="A100-80GB", DPO_SET=f"save_every={DPO_SAVE_EVERY} keep_optimizer=all",
                 RL_SET=f"gen_tokens=49152 gen_batch=64 save_every={RL_SAVE_EVERY}", RLVR_BATCH="32")
    return k


def merge_set(base: str, override: str) -> str:
    """Merge two "k=v k=v" strings; keys in override win."""
    d = dict(kv.split("=", 1) for kv in base.split() if "=" in kv)
    d.update(dict(kv.split("=", 1) for kv in override.split() if "=" in kv))
    return " ".join(f"{k}={v}" for k, v in d.items())


# ---------------------------------------------------------------- trainer progress -> estimates
def _jsonl(p: Path) -> list[dict]:
    out = []
    try:
        for line in Path(p).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def ckpt_step(run_dir: Path) -> int:
    name = (Path(run_dir) / "latest").read_text().strip() if (Path(run_dir) / "latest").exists() else ""
    m = re.match(r"ckpt_(\d+)$", name)
    return int(m.group(1)) if m else 0


def trainer_progress(repo: Path, knobs: dict) -> dict:
    """Remaining hours and checkpoint interval of the DPO and RL stages from their logs (defaults before any data)."""
    out_dir = Path(repo) / "results" / "info_model"
    prog = {}
    # DPO: per-step time from the run's own log (median), else the preflight projection, else the plan
    d = out_dir / "dpo_noq"
    ts = sorted(float(r["t_step"]) for r in _jsonl(d / "train_log.jsonl")[1:] if r.get("t_step"))
    pj = read_json(out_dir / "_dpo_preflight" / "projection.json", {}) or {}
    if ts:
        t = ts[len(ts) // 2]
    elif pj.get("projected_h") and pj.get("steps"):
        t = pj["projected_h"] * 3600 / pj["steps"]
    else:
        t = PLAN_DPO_H * 3600 / DPO_EPOCH_STEPS
    target = int(knobs.get("DPO_STEPS") or DPO_EPOCH_STEPS)
    if knobs.get("DPO_STOP"):
        target = min(target, int(knobs["DPO_STOP"]))
    cur = ckpt_step(d)
    save = int(dict(kv.split("=", 1) for kv in knobs.get("DPO_SET", "").split() if "=" in kv).get("save_every", DPO_SAVE_EVERY))
    prog["dpo"] = {"t_step_s": round(t, 1), "ckpt": cur, "target": target, "save_every": save,
                   "remaining_h": round(max(0, target - cur) * t / 3600 * 1.06, 2),   # +6% evaluation every 200 steps
                   "ckpt_interval_h": round(save * t / 3600, 2)}
    r = out_dir / "rl_info"
    ts = [float(x["t_step"]) for x in _jsonl(r / "train_log.jsonl") if x.get("t_step")]
    pr = read_json(out_dir / "_rl_preflight" / "projection.json", {}) or {}
    t = (sum(ts[-20:]) / len(ts[-20:])) if ts else (pr.get("mean_t_step") or PLAN_RL_H * 3600 / 1.15 / RL_STEPS_DESIGN)
    target = int(knobs.get("RL_STEPS") or RL_STEPS_DESIGN)
    cur = ckpt_step(r)
    save = int(dict(kv.split("=", 1) for kv in knobs.get("RL_SET", "").split() if "=" in kv).get("save_every", RL_SAVE_EVERY))
    prog["rl"] = {"t_step_s": round(t, 1), "ckpt": cur, "target": target, "save_every": save,
                  "remaining_h": round(max(0, target - cur) * t * 1.15 / 3600, 2),
                  "ckpt_interval_h": round(save * t * 1.15 / 3600, 2)}
    return prog


def replan(remaining_h: float, pending: list[str], prog: dict, knobs: dict, led: dict | None = None) -> dict:
    """Budget guards and stage squeezes from the ledger, before each chain launch. Returns {"env": {...guards},
    "knobs": {...sticky changes}, "notes": [...]}. Mandatory non-trainer work (merges, core evaluation, gates) and a
    per-session overhead are reserved first; DPO and RL share the rest 14 : 13 as in the plan."""
    env, newk, notes = {}, {}, []
    dpo_step, rl_step = "dpo_train_dpo_noq", "rl_train"
    core = sum(est_h(p, led) for p in pending if rank_of(p) == 0 and p not in (dpo_step, rl_step))
    train_left = (prog["dpo"]["remaining_h"] if dpo_step in pending else 0) + \
                 (prog["rl"]["remaining_h"] if rl_step in pending else 0)
    sessions_left = max(1, math.ceil((core + train_left) / 22))
    avail = remaining_h - FINAL_RESERVE_H - core - sessions_left * SESSION_OVERHEAD_H
    dpo_started = prog["dpo"]["ckpt"] > 0
    rl_started = prog["rl"]["ckpt"] > 0
    rl_avail = avail
    if dpo_step in pending:
        if not dpo_started:
            dpo_b = max(0.25, min(PLAN_DPO_H, avail * PLAN_DPO_H / (PLAN_DPO_H + PLAN_RL_H)))
            env["DPO_BUDGET_H"] = f"{dpo_b:.2f}"
            rl_avail = avail - min(prog["dpo"]["remaining_h"], dpo_b)
        else:
            allowed = max(0.0, avail - RL_MIN_H)
            if prog["dpo"]["remaining_h"] > allowed + 1e-9:
                t, save, cur = prog["dpo"]["t_step_s"], prog["dpo"]["save_every"], prog["dpo"]["ckpt"]
                steps = cur + int(allowed * 3600 / 1.06 / t) // save * save
                steps = max(cur, min(steps, prog["dpo"]["target"]))
                if steps < prog["dpo"]["target"]:
                    # DPO_STOP, never DPO_STEPS: the run ends early on its ORIGINAL cosine schedule (its LR has not
                    # decayed to 0 at the stop: accepted); changing max_steps on resume would collapse the LR
                    newk["DPO_STOP"] = str(max(steps, L_MIN_STOP))
                    notes.append(f"DPO squeezed: stop at step {steps} on the original LR schedule (partial epoch, LR "
                                 f"not annealed to 0): {prog['dpo']['remaining_h']:.1f} h left > {allowed:.1f} h "
                                 f"available before RL")
                rl_avail = avail - allowed
            else:
                rl_avail = avail - prog["dpo"]["remaining_h"]
    if rl_step in pending:
        if not rl_started:
            env["RL_BUDGET_H"] = f"{max(0.25, min(PLAN_RL_H, rl_avail)):.2f}"
            if rl_avail < RL_MIN_H:
                notes.append(f"only {rl_avail:.1f} h for RL (< {RL_MIN_H} h): the RL guard will cut RL_STEPS hard")
        elif prog["rl"]["remaining_h"] > rl_avail + 1e-9:
            t, save, cur = prog["rl"]["t_step_s"], prog["rl"]["save_every"], prog["rl"]["ckpt"]
            steps = cur + int(max(0.0, rl_avail) * 3600 / 1.15 / t) // save * save
            steps = max(cur, min(steps, prog["rl"]["target"]))
            if steps < prog["rl"]["target"]:
                newk["RL_STEPS"] = str(steps)
                notes.append(f"RL squeezed to {steps} steps: {prog['rl']['remaining_h']:.1f} h left > {rl_avail:.1f} h")
    notes.append(f"replan: remaining {remaining_h:.1f} h, reserved core work {core:.1f} h + {sessions_left} session(s) "
                 f"overhead, available to trainers {avail:.1f} h")
    return {"env": env, "knobs": newk, "notes": notes}


# ---------------------------------------------------------------- store sync (atomic commits) and restore
CKPT_RE = re.compile(r"^ckpt_(\d+)$")
SKIP_NAMES = ("__pycache__",)
SKIP_SUFFIX = (".partial", ".pyc")
REQUIRED_CKPT = ("adapter_model.safetensors", "adapter_config.json")
RESUME_FILES = ("trainer.pt", "trainer_state.json")      # grpo / TRL DPO
SYNC_ROOTS = ("results/info_model", "results/info_rl/eval", "logs")
APPEND_SUFFIX = (".jsonl", ".log")


def _skip(p: Path) -> bool:
    n = p.name
    return (n in SKIP_NAMES or n.endswith(SKIP_SUFFIX) or n.startswith("checkpoint-") or ".tmp" in n
            or n.startswith(".") or n == "_COMPLETE.json.partial")


def ckpt_complete_local(d: Path, latest_name: str | None) -> bool:
    """A local checkpoint dir may be copied when it is not newer than `latest` (the trainers write `latest` only
    after the checkpoint is complete; a dir newer than it is being written) and has the adapter + resume state."""
    m = CKPT_RE.match(d.name)
    if not m or latest_name is None or not CKPT_RE.match(latest_name):
        return False
    if int(m.group(1)) > int(CKPT_RE.match(latest_name).group(1)):
        return False
    return all((d / f).exists() for f in REQUIRED_CKPT) and any((d / f).exists() for f in RESUME_FILES)


MIRROR_PREFIX = "mirror/"
OPT_FILES = ("optimizer.pt", "trainer.pt")   # optimizer state: on the store only for the newest KEEP_OPT ckpts per run
KEEP_OPT = 2
_CKPT_FILE = re.compile(r"^(mirror/.+)/(ckpt_\d+)/([^/]+)$")


def _manifest(mirror, rel_dir: str, files: dict | None = None) -> dict | None:
    """The `_COMPLETE.json` of a stored checkpoint (cached by its size), or None."""
    files = mirror.files(rel_dir + "/") if files is None else files
    key = f"{rel_dir}/_COMPLETE.json"
    if key not in files:
        return None
    cache = mirror.__dict__.setdefault("_manifest_cache", {})
    if cache.get(key, (None,))[0] != files[key]:
        cache[key] = (files[key], mirror.read_json(key))
    man = cache[key][1]
    return man if isinstance(man, dict) and isinstance(man.get("files"), dict) else None


def ckpt_valid(mirror, rel_dir: str, files: dict | None = None) -> bool:
    """A stored checkpoint is valid when its `_COMPLETE.json` lists files that are all present with their sizes.
    On the Hub a commit is atomic, so this is belt and braces; on the local store it is the guarantee."""
    files = mirror.files(rel_dir + "/") if files is None else files
    man = _manifest(mirror, rel_dir, files)
    return bool(man) and all(files.get(f"{rel_dir}/{n}") == sz for n, sz in man["files"].items())


def _prefix_bytes(src: Path) -> bytes:
    """An append-only text file (jsonl / log) up to its last newline: a line being written is never copied half."""
    data = Path(src).read_bytes()
    cut = data.rfind(b"\n")
    return data[: cut + 1] if cut >= 0 else b""


class SyncState:
    """Local record of what was last committed (size, mtime_ns per relative path); marked only after a commit
    succeeded, so a failed sync is retried, never mistaken for a success."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.d = read_json(self.path, {}) or {}

    def changed(self, rel: str, st: os.stat_result) -> bool:
        return self.d.get(rel) != [st.st_size, st.st_mtime_ns]

    def mark(self, rel: str, st: os.stat_result) -> None:
        self.d[rel] = [st.st_size, st.st_mtime_ns]

    def save(self) -> None:
        atomic_write_text(self.path, json.dumps(self.d))


def sync_to_mirror(repo: Path, mirror, state: SyncState, keep_opt: int = KEEP_OPT,
                   roots: tuple = SYNC_ROOTS, message: str = "sync") -> dict:
    """Stage everything that changed under `roots` and write it in ONE commit (plus changed control files).
    - plain files: when changed (append-only text up to its last newline); trainer / eval done markers only once the
      post-hook recorded what they stand for;
    - checkpoints (ckpt_NNNNN beside a `latest`, not under "_" preflight dirs): every complete local checkpoint is
      stored with its adapter; optimizer state (optimizer.pt / trainer.pt) only for the newest `keep_opt` per run
      (older ones are pruned by delete operations, their `_COMPLETE.json` rewritten in the same commit); each new
      checkpoint carries `_COMPLETE.json`, and `latest` names the newest checkpoint stored after the commit.
    Returns counts; `committed` False (with the error) when the commit failed: nothing is marked as synced then."""
    repo = Path(repo)
    stats = {"files": 0, "ckpts": 0, "pruned": 0, "errors": [], "committed": False}
    files = mirror.files(MIRROR_PREFIX)
    marks = []
    for root in roots:
        base = repo / root
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dp = Path(dirpath)
            dirnames[:] = [d for d in dirnames if not _skip(Path(d)) and not CKPT_RE.match(d)]
            rel_dir = str(dp.relative_to(repo))
            latest = (dp / "latest").read_text().strip() if (dp / "latest").exists() else None
            if latest is not None and not dp.name.startswith("_"):
                try:
                    _sync_run(dp, MIRROR_PREFIX + rel_dir, latest, mirror, files, keep_opt, stats)
                except OSError as e:
                    stats["errors"].append(f"{rel_dir}: {e!r}")
            for fn in filenames:
                f = dp / fn
                if _skip(f) or fn == "latest":
                    continue
                if dp.name == "info_model_done" and (fn in TRAINER_RUNS or fn in _EVAL_MARKER_NAMES(fn)):
                    try:
                        t = f.read_text()
                        if "final=" not in t and "outputs=" not in t:
                            continue
                    except OSError:
                        continue
                rel = str(f.relative_to(repo))
                try:
                    st = f.stat()
                    if not state.changed(rel, st):
                        continue
                    if fn.endswith(APPEND_SUFFIX):
                        mirror.put_bytes(MIRROR_PREFIX + rel, _prefix_bytes(f))
                    else:
                        mirror.put_file(MIRROR_PREFIX + rel, f)
                    marks.append((rel, st))
                    stats["files"] += 1
                except OSError as e:
                    stats["errors"].append(f"{rel}: {e!r}")
    ok = mirror.commit(message)
    stats["committed"] = ok
    if ok:
        for rel, st in marks:
            state.mark(rel, st)
        state.save()
    else:
        stats["errors"].append(mirror.last_error or "commit failed")
    return stats


def _sync_run(dp: Path, remote_dir: str, latest: str, mirror, files: dict, keep_opt: int, stats: dict) -> None:
    num = lambda n: int(CKPT_RE.match(n).group(1))                 # noqa: E731
    local = sorted((p for p in dp.iterdir() if p.is_dir() and CKPT_RE.match(p.name)), key=lambda p: num(p.name))
    good = {p.name: p for p in local if ckpt_complete_local(p, latest)}
    stored = {m.group(2) for k in files if (m := _CKPT_FILE.match(k)) and m.group(1) == remote_dir}
    valid = {n for n in stored if ckpt_valid(mirror, f"{remote_dir}/{n}", files)}
    names = sorted(set(good) | valid, key=num)
    keep = set(names[-keep_opt:])
    new_latest = None
    for name in names:
        rd = f"{remote_dir}/{name}"
        if name in good and name not in valid:                     # a new checkpoint: upload it whole
            p = good[name]
            want = {f.name: f.stat().st_size for f in p.iterdir() if f.is_file() and not _skip(f)
                    and f.name != "_COMPLETE.json" and (name in keep or f.name not in OPT_FILES)}
            for n in want:
                mirror.put_file(f"{rd}/{n}", p / n)
            mirror.put_bytes(f"{rd}/_COMPLETE.json", json.dumps({"files": want, "synced_utc": utc()}).encode())
            stats["ckpts"] += 1
            new_latest = name
        elif name in valid and name not in keep:                   # stored: drop optimizer state of old ones
            man = _manifest(mirror, rd, files) or {"files": {}}
            opt = [n for n in man["files"] if n in OPT_FILES]
            if opt:
                # the shorter manifest is staged BEFORE the deletions, so a commit taken mid-staging (the
                # heartbeat thread) never stores a manifest naming files it has already deleted
                kept = {n: sz for n, sz in man["files"].items() if n not in OPT_FILES}
                mirror.put_bytes(f"{rd}/_COMPLETE.json", json.dumps({"files": kept, "synced_utc": utc(),
                                                                       "pruned": opt}).encode())
                for n in opt:
                    mirror.delete(f"{rd}/{n}")
                stats["pruned"] += 1
    if names:
        target = names[-1]
        if new_latest or f"{remote_dir}/latest" not in files:
            mirror.put_bytes(f"{remote_dir}/latest", target.encode())


def restore_from_mirror(mirror, repo: Path, state: SyncState | None = None) -> dict:
    """Copy the store's mirror/ into a fresh checkout. Files already present locally are left alone. For every run
    dir only the NEWEST valid checkpoint is downloaded (it carries the optimizer state; older ones keep only their
    adapters, on the store); the local `latest` is set to it whatever the stored `latest` says. Restored files are
    recorded in `state` so the next sync does not re-upload them."""
    repo = Path(repo)
    stats = {"files": 0, "ckpts": 0, "invalid_ckpts": [], "latest": {}}
    files = mirror.files(MIRROR_PREFIX)
    plain, runs = [], {}
    for rel in files:
        m = _CKPT_FILE.match(rel)
        if m:
            runs.setdefault(m.group(1), set()).add(m.group(2))
        elif not rel.endswith("/latest") and not Path(rel).name.startswith("."):
            plain.append(rel)
    stats["files"] = mirror.download(plain, repo, strip=MIRROR_PREFIX)
    for rd, names in runs.items():
        for name in sorted(names, key=lambda n: -int(CKPT_RE.match(n).group(1))):
            d = f"{rd}/{name}"
            if not ckpt_valid(mirror, d, files):
                stats["invalid_ckpts"].append(d[len(MIRROR_PREFIX):])
                continue
            man = _manifest(mirror, d, files)
            local_run = repo / rd[len(MIRROR_PREFIX):]
            if not (local_run / name).exists():
                part = local_run / f".{name}.restore"
                shutil.rmtree(part, ignore_errors=True)
                part.mkdir(parents=True)
                mirror.download([f"{d}/{n}" for n in man["files"]] + [f"{d}/_COMPLETE.json"], part, strip=d + "/")
                os.replace(part, local_run / name)
                stats["ckpts"] += 1
            if not (local_run / "latest").exists():
                atomic_write_text(local_run / "latest", name)
                stats["latest"][rd[len(MIRROR_PREFIX):]] = name
            break
    if state is not None:
        for rel in plain:
            p = repo / rel[len(MIRROR_PREFIX):]
            if p.exists():
                state.mark(rel[len(MIRROR_PREFIX):], p.stat())
        state.save()
    return stats


def mirror_unlink(repo: Path, mirror, rel: str, commit: bool = True) -> None:
    """Delete a file or directory locally AND on the store (a local-only deletion would come back with the next
    restore). The store deletion is a delete operation in a commit (immediately unless commit=False)."""
    p = Path(repo) / rel
    try:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists() or p.is_symlink():
            p.unlink()
    except OSError:
        pass
    if mirror is not None:
        mirror.delete(MIRROR_PREFIX + rel)
        if commit:
            mirror.commit(f"delete {rel}")


def merge_dependents(arm: str, lmeval: bool = True) -> list[str]:
    """Steps that need models/merged/<arm> on local disk (the merged weights are not kept on the store)."""
    deps = [f"{k}_{arm}" for k in ("gen", "h3", "menu", "esconv", "rlvr") + (("lmeval",) if lmeval else ())]
    if arm.startswith("dpo_noq"):
        sfx = arm[len("dpo_noq"):]
        deps += [f"grpo_preflight{sfx}", f"rl_train{sfx}", f"merge_info_model{sfx}"]
    return deps


TRAINER_RUNS = {"dpo_train_dpo_noq": "dpo_noq", "dpo_train_dpo_all_matched": "dpo_all_matched", "rl_train": "rl_info"}


def record_trainer_marker(repo: Path, step: str) -> str | None:
    """After a trainer step exits 0: write its final checkpoint name into its done marker, so a restore can tell
    whether that checkpoint reached the store (a marker can be uploaded before the checkpoint it stands for)."""
    run = TRAINER_RUNS.get(step)
    if run is None:
        return None
    rd = Path(repo) / "results" / "info_model" / run
    m = Path(repo) / "logs" / "info_model_done" / step
    if not (rd / "latest").exists() or not m.exists():
        return None
    name = (rd / "latest").read_text().strip()
    atomic_write_text(m, f"{m.read_text().strip()} final={name}\n")
    return name


EVAL_OUTPUTS = {"gen": "results/info_rl/eval/{a}/generations.jsonl", "score": "results/info_rl/eval/{a}/scored.jsonl",
                "h3": "results/info_model/eval/{a}/h3/{a}.jsonl", "h3a": "results/info_model/eval/{a}/h3/{a}_summary.md",
                "menu": "results/info_model/eval/{a}/menu/{a}.jsonl",
                "esconv": "results/info_model/eval/{a}/eco/esconv_{a}.jsonl", "rlvr": "results/info_model/eval/{a}/rlvr.json"}


def _EVAL_MARKER_NAMES(fn: str) -> set:
    m = re.match(r"^(gen|score|h3a|h3|menu|esconv|rlvr|lmeval)_(.+)$", fn)
    return {fn} if m else set()


def record_eval_marker(repo: Path, step: str) -> list[str] | None:
    """After an evaluation step exits 0: write the output files it produced into its done marker; a restore drops
    the marker when one of them is missing (the marker reached the store, the output did not)."""
    m = re.match(r"^(gen|score|h3a|h3|menu|esconv|rlvr|lmeval)_(.+)$", step)
    mk = Path(repo) / "logs" / "info_model_done" / step
    if not m or not mk.exists():
        return None
    if m.group(1) == "lmeval":                # lm_eval names its results file itself: record what it wrote
        d = Path(repo) / "results" / "info_model" / "eval" / m.group(2) / "lmeval"
        outs = sorted(str(f.relative_to(repo)) for f in d.rglob("results*.json")) if d.exists() else []
    else:
        rel = EVAL_OUTPUTS[m.group(1)].format(a=m.group(2))
        outs = [rel] if (Path(repo) / rel).exists() else []
    atomic_write_text(mk, f"{mk.read_text().strip()} outputs={json.dumps(outs)}\n")
    return outs


def outputs_of(marker: Path) -> list[str] | None:
    mm = re.search(r"outputs=(\[.*\])", marker.read_text()) if marker.exists() else None
    try:
        return json.loads(mm.group(1)) if mm else None
    except ValueError:
        return None


def final_ckpt_of(marker: Path) -> str | None:
    mm = re.search(r"final=(ckpt_\d+)", marker.read_text()) if marker.exists() else None
    return mm.group(1) if mm else None


def invalidate_markers(repo: Path, extra_needed: set[str] = frozenset(), lmeval: bool = True,
                       mirror=None) -> list[str]:
    """After restoring a new session: drop the markers whose effect lived on the ephemeral disk or never became
    durable (locally and on the store, so the next restore does not bring them back).
    - preflight, download_*: environment / HF cache;
    - trainer markers whose recorded final checkpoint is not the restored `latest` (the marker reached the store,
      the checkpoint did not): the stage resumes and re-finishes from the newest valid checkpoint;
    - merge_<arm>: when models/merged/<arm> is missing locally AND a step that needs it is not done yet
      (merge_info_model first, because re-merging it needs models/merged/dpo_noq again).
    `extra_needed`: arms needed for other reasons (e.g. the HF export of info_model)."""
    repo = Path(repo)
    dd = repo / "logs" / "info_model_done"
    if not dd.exists():
        return []
    removed = []

    def drop(name):                       # staged; one commit at the end
        mirror_unlink(repo, mirror, f"logs/info_model_done/{name}", commit=False)
        removed.append(name)

    for p in list(dd.iterdir()):
        if p.name == "preflight" or p.name.startswith("download_"):
            drop(p.name)
    for step, run in TRAINER_RUNS.items():
        fin = final_ckpt_of(dd / step)
        latest = repo / "results" / "info_model" / run / "latest"
        if fin and (not latest.exists() or latest.read_text().strip() != fin):
            drop(step)
    for p in list(dd.iterdir()):
        outs = outputs_of(p)
        if outs and any(not (repo / o).exists() for o in outs):
            drop(p.name)                      # the evaluation output never reached the store: redo it
    done = done_steps(repo)
    arms = sorted((n[len("merge_"):] for n in done if n.startswith("merge_")),
                  key=lambda a: 0 if a.startswith("info_model") else 1)
    for arm in arms:
        if (repo / "models" / "merged" / arm / "config.json").exists():
            continue
        if arm in extra_needed or any(d not in done for d in merge_dependents(arm, lmeval)):
            drop(f"merge_{arm}")
            done.discard(f"merge_{arm}")
    if removed and mirror is not None:
        mirror.commit("drop session-local / non-durable markers")
    return removed


def needed_repos(repo: Path, judge: str, arms: list[str], lmeval: bool = True) -> list[str]:
    """HF repos the remaining steps need on this session's (ephemeral) disk, so a late session does not download
    55 GB it never uses."""
    done = done_steps(repo)
    sft, dpo, rl = "allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-3-7B-Instruct"

    def pending(arm):
        steps = [s for s in arm_steps(arm) if not s.startswith(("score_", "h3a_"))]   # these need no model
        if lmeval and arm != CLINICIAN_ARM:
            steps.append(f"lmeval_{arm}")
        return arm in arms and any(s not in done for s in steps)

    out = []
    if any(s not in done for s in ("dpo_preflight", "dpo_train_dpo_noq", "merge_dpo_noq")) or pending("base_sft"):
        out.append(sft)
    if pending("base_dpo"):
        out.append(dpo)
    if pending("base_rl") or pending(CLINICIAN_ARM):
        out.append(rl)
    judge_steps = ["qop_calibration", "grpo_preflight", "rl_train"] + [f"score_{a}" for a in arms]
    if any(s not in done for s in judge_steps) and not str(judge).startswith("claude"):   # Claude: nothing to download
        out.append(judge)
    return out


# ---------------------------------------------------------------- chain exit interpretation (deterministic part)
NET_ERR = re.compile(r"(ConnectionError|ReadTimeout|ConnectTimeout|HTTPError: 5\d\d|50[234] Server Error|"
                     r"Temporary failure in name resolution|RemoteDisconnected|IncompleteRead|LocalEntryNotFoundError|"
                     r"Connection reset by peer|xet.*(error|Error))")
OOM_ERR = re.compile(r"(CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED)")


def failing_step(chain_log_tail: str) -> str | None:
    m = None
    for m in re.finditer(r"^=== (\S+) exit=(\d+)", chain_log_tail, re.M):
        pass
    return m.group(1) if m and m.group(2) != "0" else None


def classify_exit(rc: int, chain_tail: str, step_tail: str) -> dict:
    """What the driver can decide without judgment. kind: done | hook_stop | dpo_budget | dpo_mem | rl_budget |
    rl_mem | judge_gate | oom | network | unknown; plus parsed values."""
    if rc == 0:
        return {"kind": "done"}
    if rc == 11:
        return {"kind": "hook_stop"}
    if rc == 12:
        m = re.findall(r"OVER BUDGET.*?DPO_STEPS=(\d+)", chain_tail)   # the guard line, not the start banner
        return {"kind": "dpo_budget", "fit": int(m[-1]) if m else None}
    if rc == 13:
        return {"kind": "dpo_mem"}
    if rc == 14:
        m = re.findall(r"OVER BUDGET.*?RL_STEPS=(\d+)", chain_tail)
        return {"kind": "rl_budget", "fit": int(m[-1]) if m else None}
    if rc == 17:
        return {"kind": "dpo_horizon"}
    if rc == 18:
        return {"kind": "rl_base_mismatch"}
    if rc == 15:
        return {"kind": "rl_mem"}
    if rc == 16:
        return {"kind": "judge_gate"}
    step = failing_step(chain_tail)
    if "JUDGE UNAVAILABLE" in step_tail or "JUDGE UNAVAILABLE" in chain_tail:
        return {"kind": "judge_unavailable", "step": step}
    if "JUDGE ERRORS:" in step_tail:
        return {"kind": "judge_errors", "step": step}
    if OOM_ERR.search(step_tail):
        return {"kind": "oom", "step": step}
    if NET_ERR.search(step_tail) or NET_ERR.search(chain_tail):
        return {"kind": "network", "step": step}
    return {"kind": "unknown", "step": step}


RL_MEM_LADDER = [{"micro_tokens": "6144", "gen_tokens": "16384"}, {"micro_tokens": "4096", "gen_tokens": "12288"}]
DPO_MEM_LADDER = [{"per_device_batch": "2", "grad_accum": "16"}, {"per_device_batch": "1", "grad_accum": "32"}]


def next_mem_setting(cur_set: str, ladder: list[dict]) -> str | None:
    """The first ladder rung that lowers memory below the current --set string; None when exhausted."""
    cur = dict(kv.split("=", 1) for kv in cur_set.split() if "=" in kv)
    for rung in ladder:
        if any(k not in cur or int(cur[k]) > int(v) if k != "grad_accum" else False for k, v in rung.items()):
            return merge_set(cur_set, " ".join(f"{k}={v}" for k, v in rung.items()))
    return None


# ---------------------------------------------------------------- knob whitelist (human, auto-guards and supervisor)
SET_RULES = {
    "RL_SET": {"micro_batch": (4, 16), "micro_tokens": (2048, 16384), "gen_tokens": (4096, 65536),
               "gen_batch": (8, 128), "save_every": (5, 25), "rlvr.max_new_tokens": (512, 1024)},
    "DPO_SET": {"per_device_batch": (1, 8), "grad_accum": (4, 32), "save_every": (50, 200), "eval_batch": (1, 4)},
}
SET_RULES_40 = {"RL_SET": {"micro_batch": (4, 8), "micro_tokens": (2048, 8192), "gen_tokens": (4096, 20480)},
                "DPO_SET": {"per_device_batch": (1, 2)}}
L_MIN_STOP = 100
SKIPPABLE_ARMS = ("base_rl", "base_dpo", "dpo_all_matched", "base_rl_clinician")
KNOB_NAMES = ("RL_STEPS", "DPO_STEPS", "DPO_STOP", "JUDGE", "PALS_JUDGE_QUANT", "PALS_JUDGE_TRANSPORT", "MIN_CONF", "RL_SET", "DPO_SET", "RLVR_BATCH",
              "DPO_BUDGET_H", "RL_BUDGET_H", "MAX_MEM_GB", "LMEVAL", "SKIP_ARMS")


def _int(v):
    try:
        return int(str(v).strip())
    except ValueError:
        return None


def validate_knob(name: str, value: str, ctx: dict) -> tuple[bool, str, str]:
    """(ok, normalised value, reason). The whitelist: run-length, memory and guard knobs only; nothing that changes
    a reward, a dataset, an evaluation set or the model recipe. ctx: done (set of step markers), vram_gib, rl_started,
    dpo_started, calibration (qop_calibration.json dict)."""
    v = str(value).strip()
    rl_started = ctx.get("rl_started", False)
    if name not in KNOB_NAMES:
        return False, v, f"{name} is not a whitelisted knob ({', '.join(KNOB_NAMES)})"
    if name == "RL_STEPS":
        n = _int(v)
        if n is None or not 10 <= n <= RL_STEPS_DESIGN:
            return False, v, f"RL_STEPS must be an integer in 10..{RL_STEPS_DESIGN} (the design's 300 is the maximum)"
        return True, str(n), "ok"
    if name == "DPO_STEPS":
        n = _int(v)
        if ctx.get("dpo_started"):
            return False, v, ("DPO_STEPS sets the LR schedule's horizon and the DPO run has started: changing it now "
                              "collapses the LR; use DPO_STOP=<step> to end the run early on its own schedule")
        if n is None or not 100 <= n <= DPO_EPOCH_STEPS:
            return False, v, f"DPO_STEPS must be an integer in 100..{DPO_EPOCH_STEPS} (one epoch is the maximum)"
        return True, str(n), "ok"
    if name == "DPO_STOP":
        n = _int(v)
        if n is None or not max(L_MIN_STOP, ctx.get("dpo_ckpt", 0)) <= n <= DPO_EPOCH_STEPS:
            return False, v, (f"DPO_STOP must be an integer in {max(L_MIN_STOP, ctx.get('dpo_ckpt', 0))}.."
                              f"{DPO_EPOCH_STEPS} (not below the current checkpoint)")
        return True, str(n), "ok"
    if name in ("JUDGE", "PALS_JUDGE_QUANT", "PALS_JUDGE_TRANSPORT"):
        if name == "PALS_JUDGE_TRANSPORT" and v != "cli":
            return False, v, "the reward judge runs through Claude Code only (cli); there is no API transport for this run"
        if rl_started or any(s.startswith("score_") for s in ctx.get("done", ())):
            return False, v, "the judge is fixed once RL or any scoring has started (reward and scorer must match)"
        if name == "JUDGE" and v not in {j for j, _ in JUDGE_GIB} and not v.startswith("claude:"):
            return False, v, f"judge must be one of {sorted({j for j, _ in JUDGE_GIB})}"
        if name == "PALS_JUDGE_QUANT" and v not in ("", "nf4", "int8"):
            return False, v, "PALS_JUDGE_QUANT must be '', nf4 or int8"
        return True, v, "ok"
    if name == "MIN_CONF":
        if rl_started:
            return False, v, "MIN_CONF is fixed once RL has started"
        c = (ctx.get("calibration") or {}).get(v)
        if v not in ("0.4", "0.5", "0.6"):
            return False, v, "MIN_CONF must be 0.4, 0.5 or 0.6 (the gate's candidates)"
        if not c or not (c.get("evidence", 0) >= 0.80 and c.get("precision", 0) >= 0.75):
            return False, v, f"min_conf {v} did not pass the calibration gate"
        return True, v, "ok"
    if name in SET_RULES:
        rules = dict(SET_RULES[name])
        if ctx.get("vram_gib", 40) < 70:          # card-aware: nothing above the 40 GB setting's memory budget
            rules.update(SET_RULES_40.get(name, {}))
        kv = dict(x.split("=", 1) for x in v.split() if "=" in x)
        if not kv or len(kv) != len(v.split()):
            return False, v, f"{name} takes 'key=int ...' with keys {sorted(rules)}"
        for k, x in kv.items():
            n = _int(x)
            if k not in rules or n is None or not rules[k][0] <= n <= rules[k][1]:
                return False, v, f"{name}: {k}={x} outside the whitelist {rules.get(k, 'not allowed')}"
        if name == "RL_SET" and "rlvr.max_new_tokens" in kv and rl_started:
            return False, v, "rlvr.max_new_tokens is fixed once RL has started"
        if name == "DPO_SET" and ("per_device_batch" in kv or "grad_accum" in kv):
            if int(kv.get("per_device_batch", 0)) * int(kv.get("grad_accum", 0)) != 32:
                return False, v, "DPO_SET must set per_device_batch and grad_accum together with product 32"
        return True, " ".join(f"{k}={kv[k]}" for k in kv), "ok"
    if name == "RLVR_BATCH":
        n = _int(v)
        return (True, str(n), "ok") if n is not None and 4 <= n <= 64 else (False, v, "RLVR_BATCH in 4..64")
    if name in ("DPO_BUDGET_H", "RL_BUDGET_H"):
        try:
            x = float(v)
        except ValueError:
            x = -1
        cap = PLAN_DPO_H if name == "DPO_BUDGET_H" else PLAN_RL_H
        if not 0.25 <= x <= cap + 6:
            return False, v, f"{name} in 0.25..{cap + 6} h (0 would disable the guard: not allowed here)"
        return True, f"{x:.2f}", "ok"
    if name == "MAX_MEM_GB":
        n = _int(v)
        vram = ctx.get("vram_gib", 40)
        if n is None or not 20 <= n <= vram - 2:
            return False, v, f"MAX_MEM_GB in 20..{vram - 2:.0f}"
        return True, str(n), "ok"
    if name == "LMEVAL":
        return (True, v, "ok") if v in ("0", "1") else (False, v, "LMEVAL is 0 or 1")
    if name == "SKIP_ARMS":
        arms = v.split()
        if any(a not in SKIPPABLE_ARMS for a in arms):
            return False, v, f"only {SKIPPABLE_ARMS} may be skipped (the core arms {CORE_ARMS} never)"
        return True, " ".join(arms), "ok"
    return False, v, "unhandled"


PREFLIGHT_DIRS = {"rl": ("grpo_preflight", "_rl_preflight"), "dpo": ("dpo_preflight", "_dpo_preflight")}


def reset_preflight(repo: Path, kind: str, mirror=None) -> None:
    """Make a stage's preflight re-run (after a memory knob change): drop its marker and its output dir (its
    train_log would otherwise keep the old peak, and the DPO preflight dir has a `latest` checkpoint), locally and
    on the store (one commit)."""
    marker, d = PREFLIGHT_DIRS[kind]
    mirror_unlink(repo, mirror, f"logs/info_model_done/{marker}", commit=False)
    mirror_unlink(repo, mirror, f"results/info_model/{d}", commit=False)
    if mirror is not None:
        mirror.commit(f"reset {kind} preflight")


def container_age_h(proc: Path = Path("/proc")) -> dict:
    """Ages in hours: `uptime` (/proc/uptime: possibly the HOST's uptime on pooled Colab hosts), `pid1` (this
    container's age = uptime - PID 1's start time; field 22 of /proc/1/stat is in clock ticks since boot).
    Missing values are None (not Linux)."""
    out = {"uptime": None, "pid1": None}
    try:
        up = float((proc / "uptime").read_text().split()[0])
        out["uptime"] = up / 3600
        stat = (proc / "1" / "stat").read_text()
        fields = stat[stat.rindex(")") + 2:].split()          # after "(comm) ": field 3 is fields[0]
        start_ticks = float(fields[22 - 3])
        out["pid1"] = max(0.0, up - start_ticks / os.sysconf("SC_CLK_TCK")) / 3600
    except (OSError, ValueError, IndexError):
        pass
    return out


def vm_age_h(fallback_h: float = 0.0, offset_h: float | None = None) -> float:
    """Age of this Colab VM in hours, for the ~24 h limit (which runs from VM assignment, not from the driver's
    start): `fallback_h` (driver time of this session) plus `offset_h`, the container's age when the FIRST driver on
    this VM started (session.py stores it; 0 when it looked implausible). Without an offset: the container age from
    PID 1 when available, never less than `fallback_h`."""
    if offset_h is not None:
        return fallback_h + offset_h
    a = container_age_h()["pid1"]
    return max(fallback_h, a) if a is not None else fallback_h


def ckpt_lag_s(repo: Path, mirror, run: str, now: float | None = None) -> float:
    """Seconds since the local `latest` of results/info_model/<run> was written, if that checkpoint is not yet a
    valid checkpoint on the store; 0 when the store has it (or there is no local checkpoint)."""
    loc = Path(repo) / "results" / "info_model" / run / "latest"
    if not loc.exists():
        return 0.0
    name = loc.read_text().strip()
    if ckpt_valid(mirror, f"{MIRROR_PREFIX}results/info_model/{run}/{name}"):
        return 0.0
    return max(0.0, (time.time() if now is None else now) - loc.stat().st_mtime)


def adapter_sha(run_dir: Path) -> str | None:
    """sha256 of the newest checkpoint's adapter weights of a trainer run (identity of the DPO base, the export)."""
    import hashlib
    run_dir = Path(run_dir)
    if not (run_dir / "latest").exists():
        return None
    f = run_dir / (run_dir / "latest").read_text().strip() / "adapter_model.safetensors"
    if not f.exists():
        return None
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()

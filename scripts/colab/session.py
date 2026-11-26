#!/usr/bin/env python3
"""Colab session driver for the information-gain model chain (scripts/run_info_model.sh).

    python3 scripts/colab/session.py run         # one Colab session: ledger, restore, setup, chain, sync, status
    python3 scripts/colab/session.py status      # print state/STATUS.md of the store
    python3 scripts/colab/session.py knob RL_STEPS=200 RL_SET="micro_tokens=6144"   # whitelisted overrides
    python3 scripts/colab/session.py sync | restore | ledger | export
    python3 scripts/colab/session.py hook pre|post <step> [rc]   # called by run_info_model.sh (STEP_HOOK)

Standard library only (plus huggingface_hub for the store): it runs under Colab's system python before the project
venv exists; heavy work (setup, chain, analysis, supervisor) runs as subprocesses in the venv. Persistence is a
private Hugging Face repo, HF_RUN_REPO (scripts/colab/mirror.py; created if missing; HF_TOKEN with WRITE scope):
    bundle/     code.tar.gz, data.tar, MANIFEST.sha256, judge/ (scripts/colab/push_bundle.sh, from the laptop)
    mirror/     results/info_model, results/info_rl/eval, logs  (committed after every step, every SYNC_MIN minutes)
    state/      ledger.json, state.json, knobs.json, STATUS.md, events.jsonl, LOCK.json, supervisor_notes.jsonl,
                vm_age.json, driver_exit.json, export.json   (committed every PALS_COMMIT_S = 300 s and with every sync)
    commands/   from the laptop supervisor (scripts/colab/supervise.py); commands/done/, commands/deferred/
Environment: HF_RUN_REPO, HF_TOKEN, REPO (/content/social_acc_test), BUDGET_H (50), SUPERVISE (0; 1 = the optional
unattended API supervisor), SUPERVISE_POLL_MIN (30), SYNC_MIN (10), CONTROL (0), LMEVAL (1), HF_REPO (optional:
push the merged deliverable to that separate private repo), SKIP_SETUP=1, FAKE_GPU="name:MiB" (dry tests without a
GPU), CHAIN_DRY=1 (DRY=1 chain), PALS_MIRROR=local:<dir> (tests: a directory as the store), FORCE_LOCK=1 (take
over a lock held by a session that is still heartbeating).
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_lib as L  # noqa: E402
import mirror as Mr  # noqa: E402
import supervision as SV  # noqa: E402

REPO = Path(os.environ.get("REPO", Path(__file__).resolve().parents[2]))

LOCAL = Path(os.environ.get("COLAB_LOCAL", "/content/pals_local"))
BUDGET = float(os.environ.get("BUDGET_H", L.BUDGET_H))
VENV_PY = REPO / ".venv" / "bin" / "python"
_M = None


def M() -> "Mr.Mirror":
    """The store (scripts/colab/mirror.py): a private Hugging Face repo (HF_RUN_REPO, token HF_TOKEN) or, in tests,
    a local directory (PALS_MIRROR=local:<dir>). Created lazily; the driver creates the repo if missing."""
    global _M
    if _M is None:
        spec = os.environ.get("PALS_MIRROR") or os.environ.get("HF_RUN_REPO")
        if spec and not spec.startswith("local:") and os.environ.get("PALS_MIRROR_CREATE") != "1":
            _M = Mr.HfMirror(spec[3:] if spec.startswith("hf:") else spec, os.environ.get("HF_TOKEN"), LOCAL,
                             create=False)
        else:
            _M = Mr.make_mirror(spec, LOCAL)
    return _M


def S(name: str) -> Path:
    """A state file in the control copy (pushed to the store's state/ by every commit)."""
    d = M().ctrl / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def CTRL() -> Path:
    return M().ctrl
CHAIN_LOG = REPO / "logs" / "info_model_chain.log"
MAX_RESTARTS = 8
SUPERVISOR_ACTIONS_PER_HOUR = 6


def out(line: str) -> None:
    """Driver output: appended to LOCAL/driver.out (what notebook cell 3 tails) and echoed to stdout. stdout may be
    a pipe to a notebook kernel that restarted: a write error there is swallowed and stdout is detached, so the
    driver (and finish()) never dies of a BrokenPipeError."""
    try:
        LOCAL.mkdir(parents=True, exist_ok=True)
        with open(LOCAL / "driver.out", "a", buffering=1) as f:
            f.write(line + "\n")
    except OSError:
        pass
    if os.environ.get("PALS_DRIVER_STDOUT", "1") == "1":
        try:
            print(line, flush=True)
        except (OSError, ValueError):
            try:
                sys.stdout = open(os.devnull, "w")      # never touch the dead pipe again (incl. at exit)
            except OSError:
                pass
            os.environ["PALS_DRIVER_STDOUT"] = "0"


def log(msg: str) -> None:
    line = f"[session {L.utc()}] {msg}"
    out(line)
    try:
        (REPO / "logs").mkdir(parents=True, exist_ok=True)
        with open(REPO / "logs" / f"colab_session_{os.environ.get('PALS_SESSION_ID', 'manual')}.log", "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def ledger() -> L.Ledger:
    return L.Ledger(LOCAL / "ledger.json", S("ledger.json"), BUDGET)


def sync_state() -> L.SyncState:
    return L.SyncState(LOCAL / "sync_state.json")


def do_sync(reason: str) -> dict:
    """Mirror to Drive. Errors are kept in LOCAL/sync_errors.json (STATUS headline), not only logged."""
    with L.file_lock(LOCAL / "sync.lock"):
        try:
            st = L.sync_to_mirror(REPO, M(), sync_state(), message=f"sync: {reason}")
        except OSError as e:
            st = {"errors": [repr(e)]}
    errs = L.read_json(LOCAL / "sync_errors.json", []) or []
    if st.get("errors"):
        log(f"sync ({reason}) errors: {st['errors'][:3]}")
        errs = (errs + [f"{L.utc()} {reason}: {e}" for e in st["errors"][:3]])[-20:]
    elif errs and reason != "timer-check":
        errs = errs + [f"{L.utc()} {reason}: ok (errors above are resolved if nothing newer failed)"]
        errs = errs[-20:]
    try:
        L.atomic_write_text(LOCAL / "sync_errors.json", json.dumps(errs))
    except OSError:
        pass
    return st


def store_line() -> str:
    m = M()
    return (f"store {m.describe()}; last successful commit {m.last_ok_utc or 'none in this process'}"
            + (f"; LAST COMMIT FAILED: {m.last_error}" if m.last_error else ""))


def sync_problems() -> list[str]:
    errs = L.read_json(LOCAL / "sync_errors.json", []) or []
    recent = [e for e in errs[-5:] if not e.endswith("errors above are resolved if nothing newer failed)")]
    if errs and errs[-1].endswith("nothing newer failed)"):
        recent = []
    out = [f"Drive sync errors: {recent[-1]}"] if recent else []
    if M().last_error:
        out.append(f"store commit failed: {M().last_error}")
    return out


# ---------------------------------------------------------------- knobs and pins
def load_knobs() -> dict:
    return L.read_json(S("knobs.json"), {"overrides": {}}) or {"overrides": {}}


def set_knob(name: str, value: str, by: str, reason: str, ctx: dict | None = None) -> tuple[bool, str]:
    ok, val, why = L.validate_knob(name, value, ctx or context())
    if not ok:
        return False, why
    k = load_knobs()
    if name in ("DPO_SET", "RL_SET") and name in k["overrides"]:
        val = L.merge_set(k["overrides"][name]["value"], val)
    k["overrides"][name] = {"value": val, "by": by, "reason": reason, "utc": L.utc()}
    L.atomic_write_text(S("knobs.json"), json.dumps(k, indent=1))
    log(f"knob {name}={val} ({by}: {reason})")
    if name in ("JUDGE", "PALS_JUDGE_QUANT", "PALS_JUDGE_TRANSPORT"):
        j, q, tr = _pinned_with(name, val)
        pin_judge(j, q, reason=f"{by}: {reason}", transport=tr)
    return True, val


def _pinned_with(name: str, val: str) -> tuple[str, str, str]:
    st = L.read_json(S("state.json"), {}) or {}
    cur = [st.get("judge", L.JUDGE_DEFAULT), st.get("judge_quant", ""), st.get("judge_transport", "cli")]
    cur[{"JUDGE": 0, "PALS_JUDGE_QUANT": 1, "PALS_JUDGE_TRANSPORT": 2}[name]] = val
    return tuple(cur)


def pin_judge(judge: str, quant: str, reason: str, transport: str | None = None) -> None:
    """The judge is pinned for the whole project (reward and scorer must match, and later sessions may get another
    card): model / repo, quantisation and, for the Claude judge, the transport (cli | api). Changing any of them
    invalidates the calibration gate, which then re-runs for the new judge."""
    st = L.read_json(S("state.json"), {}) or {}
    transport = transport or st.get("judge_transport") or "cli"
    if (st.get("judge"), st.get("judge_quant", ""), st.get("judge_transport", "cli")) == (judge, quant, transport) \
            and "judge" in st:
        return
    pv = (LOCAL / "judge_prompt_version").read_text().strip() if (LOCAL / "judge_prompt_version").exists() else None
    st.update(judge=judge, judge_quant=quant, judge_transport=transport, judge_pinned_utc=L.utc(), judge_reason=reason,
              judge_effort=os.environ.get("PALS_JUDGE_EFFORT", "medium"), judge_prompt_version=pv)
    L.atomic_write_text(S("state.json"), json.dumps(st, indent=1))
    for rel in ("logs/info_model_done/qop_calibration", "results/info_model/qop_min_conf",
                "results/info_model/qop_calibration.json", "results/info_model/qop_calibration.md"):
        L.mirror_unlink(REPO, M(), rel, commit=False)   # locally AND on the store: a restore must not bring it back
    M().commit(f"judge pinned: {judge} {quant} {transport}")
    log(f"judge pinned: {judge} {quant or ('' if judge.startswith('claude') else 'bf16')} "
        f"{('via ' + transport) if judge.startswith('claude') else ''} ({reason}); calibration gate will re-run")


def context() -> dict:
    """Knob-validation context from the local tree AND the Drive mirror: on a fresh VM (knob set before cell 3)
    the local tree is empty, and a judge change after RL started must still be refused."""
    m = M()
    pre = L.MIRROR_PREFIX + "logs/info_model_done/"
    done = L.done_steps(REPO) | {Path(k).name for k in m.files(pre)}
    vram = float(os.environ.get("PALS_VRAM_GIB", "40"))

    def stored_ckpt(run):
        t = m.read_text(f"{L.MIRROR_PREFIX}results/info_model/{run}/latest") or ""
        mm = re.match(r"ckpt_(\d+)$", t.strip())
        return int(mm.group(1)) if mm else 0

    ck = lambda run: max(L.ckpt_step(REPO / "results" / "info_model" / run), stored_ckpt(run))   # noqa: E731
    cal = (L.read_json(REPO / "results" / "info_model" / "qop_calibration.json")
           or m.read_json(f"{L.MIRROR_PREFIX}results/info_model/qop_calibration.json") or {})
    return {"done": done, "vram_gib": vram, "rl_started": ck("rl_info") > 0 or "rl_train" in done,
            "dpo_started": ck("dpo_noq") > 0 or "dpo_train_dpo_noq" in done, "dpo_ckpt": ck("dpo_noq"),
            "calibration": cal}


def effective_env(vram: float) -> dict:
    """Card knobs (select_knobs with the pinned judge) overlaid with knobs.json overrides."""
    st = L.read_json(S("state.json"), {}) or {}
    base = L.select_knobs(vram, st.get("judge"), st.get("judge_quant", ""))
    env = {k: v for k, v in base.items() if k not in ("card", "rl_blocked")}
    env["PALS_JUDGE_TRANSPORT"] = st.get("judge_transport", "cli")
    env["PALS_JUDGE_EFFORT"] = st.get("judge_effort", "medium")
    for name, o in load_knobs()["overrides"].items():
        v = o["value"]
        if name in ("DPO_SET", "RL_SET"):
            env[name] = L.merge_set(env.get(name, ""), v)
        elif name == "SKIP_ARMS":
            env["SKIP_ARMS"] = v
        else:
            env[name] = v
    env["CONTROL"] = os.environ.get("CONTROL", "0")
    env["LMEVAL"] = env.get("LMEVAL", os.environ.get("LMEVAL", "1"))
    if env["LMEVAL"] == "1" and os.environ.get("PALS_LMEVAL_AVAILABLE") == "0":
        env["LMEVAL"] = "0"             # not installed: drop lmeval_* from pending, dependents and downloads
    skip = set(env.pop("SKIP_ARMS", "").split())
    arms = [a for a in L.default_arms(env["CONTROL"] == "1") if a not in skip]
    env["EVAL_ARMS"] = " ".join(arms)
    env["_card"], env["_rl_blocked"] = base["card"], base.get("rl_blocked", "")
    return env


def pending_steps(env: dict) -> list[str]:
    judge_repos = [env["JUDGE"]]
    steps = L.chain_steps(judge_repos, env.get("CONTROL") == "1", env.get("LMEVAL", "1") == "1",
                          env["EVAL_ARMS"].split())
    done = L.done_steps(REPO)
    return [s for s in steps if s not in done and not s.startswith(("download_", "preflight"))]


# ---------------------------------------------------------------- GPU, lock
def detect_gpu() -> tuple[str, float]:
    fake = os.environ.get("FAKE_GPU")
    if fake:
        name, mib = fake.rsplit(":", 1)
        return name, float(mib) / 1024
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    name, mib = [x.strip() for x in out.split(",")]
    return name, float(mib) / 1024


def vm_id() -> str:
    """Identity of this VM (created by the first driver on it, kept on the ephemeral local disk)."""
    f = LOCAL / "vm_id"
    if not f.exists():
        L.atomic_write_text(f, uuid.uuid4().hex)
    return f.read_text().strip()


def take_lock(sid: str) -> None:
    """One driver per Drive state. A lock heartbeating within 15 min belongs to a live session elsewhere, unless it
    was written by a driver on THIS VM that has stopped heartbeating (it died; its orphaned chain was adopted)."""
    lk = L.read_json(S("LOCK.json"))
    # same VM: liveness is a LOCAL fact (driver.pid + its cmdline), never the Drive heartbeat (a Drive stall must
    # not make a live driver look dead); other VMs: the heartbeat is all we have
    same_vm_dead = bool(lk) and lk.get("vm") == vm_id() and other_driver_alive() is None
    if lk and lk.get("session") != sid and time.time() - lk.get("heartbeat", 0) < 15 * 60 \
            and os.environ.get("FORCE_LOCK") != "1" and not same_vm_dead:
        write_exit(2, chain_alive() is None, "Drive lock held by another session (another VM)")
        raise SystemExit(f"another session ({lk['session']}, heartbeat {L.utc(lk['heartbeat'])}) holds "
                         f"state/LOCK.json of {M().describe()}: two sessions on one store would corrupt it. Stop it first, "
                         f"or FORCE_LOCK=1 if it is dead.")
    L.atomic_write_text(S("LOCK.json"), json.dumps({"session": sid, "heartbeat": time.time(), "vm": vm_id()}))


# ---------------------------------------------------------------- status
def judge_time_line() -> str:
    rows = L._jsonl(REPO / "results" / "info_model" / "rl_info" / "train_log.jsonl")
    tj = sorted(float(r["t_judge"]) for r in rows if r.get("t_judge") is not None)
    ts = sorted(float(r["t_step"]) for r in rows if r.get("t_step") is not None)
    if not tj:
        return "not measured yet"
    tin = sum(float(r.get("judge_in_tokens") or 0) for r in rows)
    tsum = sum(float(r.get("t_step") or 0) for r in rows)
    rate = f"; ≈ {tin / tsum * 3600:,.0f} judge input tokens per hour" if tin and tsum else ""
    return (f"median t_judge {tj[len(tj) // 2]:.1f} s of median t_step {ts[len(ts) // 2]:.1f} s "
            f"(n={len(tj)}; errors {sum(int(r.get('judge_errors') or 0) for r in rows)}{rate})")


def write_status(sid: str, env: dict, notes: list[str], headline: str) -> None:
    led = ledger().snapshot()
    now = time.time()
    used, rem = L.used_hours(led, now), L.remaining_hours(led, now)
    prog = L.trainer_progress(REPO, env)
    done = L.done_steps(REPO)
    pend = pending_steps(env)
    by_stage = {}
    for s in L.chain_steps([env["JUDGE"]], env.get("CONTROL") == "1", env.get("LMEVAL", "1") == "1",
                           env["EVAL_ARMS"].split()):
        if s.startswith(("download_", "preflight")):
            continue
        st = L.stage_of(s)
        d, n = by_stage.get(st, (0, 0))
        by_stage[st] = (d + (s in done), n + 1)
    tail = []
    if CHAIN_LOG.exists():
        tail = [x for x in CHAIN_LOG.read_text(errors="replace").splitlines() if x.startswith("===") or "]" in x[:30]][-25:]
    sup = []
    sp = S("supervisor_notes.jsonl")
    if sp.exists():
        sup = sp.read_text().splitlines()[-8:]
    probs = sync_problems()
    if probs:
        headline = headline + " | WARNING: " + "; ".join(probs)

    lines = [f"# Information-gain model on Colab: status", "", f"Updated {L.utc(now)} by session `{sid}`. **{headline}**", "",
             f"- {store_line()}; sync errors: {len(L.read_json(LOCAL / 'sync_errors.json', []) or [])} recorded",
             f"- budget: **{used:.2f} h used of {led['budget_h']:.0f} h, {rem:.2f} h left** "
             f"(final reserve {L.FINAL_RESERVE_H} h); sessions so far: {len(led['sessions'])}",
             f"- card: {env.get('_card')}; judge: {env['JUDGE']} "
             f"{('via ' + env.get('PALS_JUDGE_TRANSPORT', 'cli')) if str(env['JUDGE']).startswith('claude') else (env.get('PALS_JUDGE_QUANT') or 'bf16')}"
             f" (pinned); RL judge time per step: {judge_time_line()}",
             f"- knobs: DPO_SET=`{env.get('DPO_SET')}` RL_SET=`{env.get('RL_SET')}` RL_STEPS={env.get('RL_STEPS', 'config 300')} "
             f"DPO_STEPS={env.get('DPO_STEPS', 'full epoch')} RLVR_BATCH={env.get('RLVR_BATCH')} MAX_MEM_GB={env.get('MAX_MEM_GB')}",
             f"- DPO: checkpoint step {prog['dpo']['ckpt']} / {prog['dpo']['target']} ({prog['dpo']['t_step_s']} s/step, "
             f"~{prog['dpo']['remaining_h']} h left); RL: step {prog['rl']['ckpt']} / {prog['rl']['target']} "
             f"({prog['rl']['t_step_s']} s/step, ~{prog['rl']['remaining_h']} h left)",
             "", "| stage | steps done |", "|---|---|"]
    lines += [f"| {k} | {d} / {n} |" for k, (d, n) in by_stage.items()]
    lines += ["", f"Next pending steps: {', '.join(pend[:6]) or 'none'}", "", "## Hours by stage (ledger)", ""]
    lines += [f"- {k}: {v} h" for k, v in L.hours_by_stage(led, now).items()]
    lines += ["", "## Notes", ""] + [f"- {n}" for n in notes[-15:]]
    if sup:
        lines += ["", "## Supervisor (last notes)", ""] + [f"- {json.loads(x).get('utc')}: {json.loads(x).get('note')}"
                                                          for x in sup if x.strip()]
    summ = REPO / "results" / "info_model" / "SUMMARY.md"
    lines += ["", "## Results", "",
              f"- summary: {'mirror/results/info_model/SUMMARY.md' if summ.exists() else 'not written yet (after the first evaluated arm)'}",
              "- adapters (the research result before merging): mirror/results/info_model/dpo_noq/ckpt_*, "
              "mirror/results/info_model/rl_info/ckpt_* (`latest` names the newest valid one)",
              "- merge on demand: `python -m pals.rl_eval merge --arm dpo_noq --base allenai/Olmo-3-7B-Instruct-SFT "
              "--adapter results/info_model/dpo_noq`, then `... --arm info_model --base models/merged/dpo_noq "
              "--adapter results/info_model/rl_info`",
              "", "## Chain log (last lines)", "", "```"] + tail + ["```", "",
              "To continue: open the notebook, run all cells (a new session resumes from the store)."]
    try:
        L.atomic_write_text(S("STATUS.md"), "\n".join(lines) + "\n")
    except OSError as e:
        log(f"status write failed: {e!r}")


# ---------------------------------------------------------------- hook (called by run_info_model.sh)
def cmd_hook(argv: list[str]) -> int:
    phase, step = argv[0], argv[1]
    sid = os.environ.get("PALS_SESSION_ID", "manual")
    hk = L.read_json(LOCAL / "hook_env.json", {}) or {}
    knobs = hk.get("knobs", {})
    led_io = ledger()
    if phase == "pre":
        flags: dict = {}
        # reward-defining knobs (judge, transport, quantisation, min_conf) never change under a running chain:
        # they stay in commands/ until the chain exits (or the driver waits for a decision)
        poll_commands()
        SV.process(CTRL(), lambda c: apply_command(c, flags, at_step=step), sid, where=f"before {step}",
                   defer=lambda c: c.get("cmd") == "knob" and c.get("name") in REWARD_KNOBS)
        M().commit(f"commands before {step}")
        if flags.get("stop"):
            print(f"[hook] {step}: stop (supervisor command: {flags['stop']})", flush=True)
            notes = L.read_json(LOCAL / "hook_notes.json", []) or []
            L.atomic_write_text(LOCAL / "hook_notes.json", json.dumps((notes + [f"{L.utc()} {step}: stopped by the supervisor ({flags['stop']})"])[-50:]))
            return 11
        if step in flags.get("skipped", ()):
            print(f"[hook] {step}: skip (supervisor command)", flush=True)
            return 10
        led = led_io.snapshot()
        now = time.time()
        rem = L.remaining_hours(led, now)
        try:
            sess = next(s for s in led["sessions"] if s["id"] == sid)
            sess_h = vm_age_now((now - sess["start"]) / 3600)
        except StopIteration:
            sess_h = vm_age_now(0.0)
        bad = judge_unhealthy(step, now, sess["start"] if "sess" in locals() and sess else 0.0)
        if bad:
            print(f"[hook] {step}: stop (JUDGE UNAVAILABLE: {bad})", flush=True)
            notes = L.read_json(LOCAL / "hook_notes.json", []) or []
            L.atomic_write_text(LOCAL / "hook_notes.json", json.dumps((notes + [f"{L.utc()} {step}: JUDGE UNAVAILABLE ({bad})"])[-50:]))
            return 11
        if step in ("grpo_preflight", "rl_train", "merge_info_model"):
            ok, why = check_rl_base()
            if not ok:
                print(f"[hook] {step}: RL BASE MISMATCH ({why})", flush=True)
                notes = L.read_json(LOCAL / "hook_notes.json", []) or []
                L.atomic_write_text(LOCAL / "hook_notes.json", json.dumps((notes + [f"{L.utc()} {step}: RL base mismatch ({why})"])[-50:]))
                return 13
        prog = L.trainer_progress(REPO, knobs)
        pend = [s for s in hk.get("chain", []) if s not in L.done_steps(REPO)]
        decision, why = L.pre_step_decision(step, rem, sess_h, pend, led, prog)
        print(f"[hook] {step}: {decision} ({why})", flush=True)
        if decision == "go":
            led_io.update(lambda d, t: L.step_start(d, sid, step, t))
            return 0
        notes = L.read_json(LOCAL / "hook_notes.json", []) or []
        notes.append(f"{L.utc()} {step}: {decision} ({why})")
        L.atomic_write_text(LOCAL / "hook_notes.json", json.dumps(notes[-50:]))
        return 10 if decision == "skip" else 11
    rc = argv[2] if len(argv) > 2 else "?"
    led_io.update(lambda d, t: L.step_end(d, sid, step, int(rc) if rc.lstrip("-").isdigit() else rc, t))
    led = led_io.snapshot()
    st = next((x for x in reversed(led["steps"]) if x["step"] == step and x["session"] == sid), {})
    SV.emit(CTRL(), "step_end", sid, step=step, rc=rc, hours=st.get("hours"),
            remaining_h=round(L.remaining_hours(led, time.time()), 2), stage=L.stage_of(step))
    fin = L.record_trainer_marker(REPO, step) if rc == "0" else None
    if rc == "0":
        L.record_eval_marker(REPO, step)
    do_sync(f"after {step}")
    if fin:     # best effort: this check reads the Drive mount's LOCAL cache, so it can pass before the upload ends.
        run = L.TRAINER_RUNS[step]                 # The guarantee is the restore-time check (invalidate_markers).
        for _ in range(2):
            if L.ckpt_valid(M(), f"{L.MIRROR_PREFIX}results/info_model/{run}/{fin}"):
                break
            do_sync(f"retry final checkpoint of {step}")
        else:
            print(f"[hook] WARNING: {run}/{fin} could not be committed to the store after 3 syncs (see sync "
                  f"errors in STATUS); if it never lands, the next session drops the {step} marker at restore and "
                  f"re-finishes the stage from the newest stored checkpoint", flush=True)
    return 0


JUDGE_STEPS = ("qop_calibration", "grpo_preflight", "rl_train", "score_")
REWARD_KNOBS = ("JUDGE", "PALS_JUDGE_QUANT", "PALS_JUDGE_TRANSPORT", "MIN_CONF")
HEALTH_REL = "results/info_model/judge_log/health.json"


def judge_unhealthy(step: str, now: float, session_start: float = 0.0, limit_s: float = 600.0) -> str | None:
    """A step that needs the Claude judge is not started while the judge has been unreachable for more than
    `limit_s` (results/info_model/judge_log/health.json, written by qop.ClaudeQOP): stop at the step boundary
    instead of idling the GPU. Records from before this session are ignored (an outage of an earlier session must
    not block this one; setup's ping also clears it), and a `resume` command clears it."""
    if not step.startswith(JUDGE_STEPS):
        return None
    h = L.read_json(REPO / HEALTH_REL) or {}
    since = h.get("unavailable_since")
    if since and since < session_start:
        return None
    if since and now - since > limit_s and (not h.get("last_ok") or h["last_ok"] < since):
        return f"unreachable for {(now - since) / 60:.0f} min; last error: {h.get('last_error', '?')[:160]}"
    return None


def check_rl_base() -> tuple[bool, str]:
    """RL must train on, and merge onto, the DPO adapter it started with. The first RL step records the sha256 of
    the DPO run's newest adapter in results/info_model/rl_info/base_source.json; later RL steps and merge_info_model
    refuse a different one (e.g. a restore that fell back to an older DPO checkpoint)."""
    sha = L.adapter_sha(REPO / "results" / "info_model" / "dpo_noq")
    f = REPO / "results" / "info_model" / "rl_info" / "base_source.json"
    rec = L.read_json(f) or M().read_json(f"{L.MIRROR_PREFIX}results/info_model/rl_info/base_source.json")
    if sha is None:
        return False, "no DPO adapter (results/info_model/dpo_noq/latest) to build the RL base from"
    dpo_latest = (REPO / "results" / "info_model" / "dpo_noq" / "latest").read_text().strip()
    rl_started = (REPO / "results" / "info_model" / "rl_info" / "latest").exists() or \
        M().exists(f"{L.MIRROR_PREFIX}results/info_model/rl_info/latest")
    if rec is None or (rec.get("dpo_adapter_sha256") != sha and not rl_started):
        # no RL checkpoint yet: nothing was trained on the old base (e.g. DPO re-finished after a restore and GPU
        # non-determinism gave a new adapter): record the current one
        L.atomic_write_text(f, json.dumps({"dpo_adapter_sha256": sha, "dpo_ckpt": dpo_latest, "utc": L.utc(),
                                           "replaced": rec}, indent=1))
        return True, "recorded" if rec is None else "re-recorded (no RL checkpoint yet)"
    if rec.get("dpo_adapter_sha256") != sha:
        return False, (f"RL base mismatch: rl_info was started on DPO {rec.get('dpo_ckpt')} (sha {rec.get('dpo_adapter_sha256', '')[:12]}), "
                       f"the restored DPO latest is {dpo_latest} (sha {sha[:12]}); restore that DPO checkpoint first")
    return True, "same DPO base"


# ---------------------------------------------------------------- the session
def kill_group(proc, reason: str, grace_s: int = 90) -> None:
    """SIGTERM the chain's process group (it runs in its own session), wait, then SIGKILL. Trainers lose at most the
    work since their last checkpoint, which the sync has already put on Drive."""
    if proc is None or proc.poll() is not None:
        return
    log(f"STOPPING CHAIN: {reason}")
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        for _ in range(grace_s):
            if proc.poll() is not None:
                break
            time.sleep(1)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:                                   # children that outlived bash (a python step) are in the same group
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def kill_pgid(pid: int, reason: str, grace_s: int = 90) -> None:
    """kill_group for a process group we did not start (an orphaned chain of a dead driver on this VM)."""
    log(f"STOPPING ORPHANED CHAIN (group {pid}): {reason}")
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 10)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        for _ in range(wait):
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(1)


def vm_age_now(driver_h: float) -> float:
    """VM age in hours for the ~24 h limit: time since the VM assignment recorded by the first driver on this VM
    (LOCAL/vm_age.json), else the driver's own time."""
    a = L.read_json(LOCAL / "vm_age.json") or {}
    if a.get("vm_assigned_at"):
        return max(driver_h, (time.time() - a["vm_assigned_at"]) / 3600)
    return driver_h


def record_vm_age(notes: list[str]) -> dict:
    """First driver on this VM: estimate when the VM was assigned. Container age from PID 1 (uptime minus PID 1's
    start; /proc/uptime alone may be the pooled host's uptime), trusted whenever it is < 24 h (a warning when > 1 h);
    driver time only when it is missing or >= 24 h."""
    f = LOCAL / "vm_age.json"
    a = L.read_json(f)
    if a:
        return a
    ages = L.container_age_h()
    now = time.time()
    pid1 = ages["pid1"]
    if pid1 is None or pid1 >= 24.0:
        src, off = (f"driver time ({'no /proc' if pid1 is None else f'container age {pid1:.1f} h >= 24 h: implausible'})",
                    0.0)
        if pid1 is not None:
            notes.append(f"WARNING: container age {pid1:.1f} h >= 24 h; using driver time for the 24 h limit "
                         f"(raw uptime {ages['uptime']})")
    else:
        # trusted whenever < 24 h: erring early (a VM idle since cells 1-2) is safe, erring late is a mid-step kill
        src, off = "container age (PID 1)", pid1
        if pid1 > 1.0:
            notes.append(f"WARNING: the VM was assigned {pid1:.1f} h before this first driver started; the 24 h "
                         f"limit counts from then (raw uptime {ages['uptime']})")
    a = {"vm_assigned_at": now - off * 3600, "source": src, "pid1_age_h": pid1, "uptime_h": ages["uptime"],
         "first_driver_utc": L.utc(now)}
    L.atomic_write_text(f, json.dumps(a, indent=1))
    try:
        L.atomic_write_text(S("vm_age.json"), json.dumps(a, indent=1))   # visible on the store (state/vm_age.json)
    except OSError:
        pass
    return a


class Watchdog(threading.Thread):
    """Heartbeat (ledger + lock) every minute; Drive sync every SYNC_MIN minutes in its own thread (a slow
    checkpoint copy or a stalled Drive mount never delays the heartbeat or the stops); hard stops: budget exhausted,
    the VM near Colab's ~24 h limit (age from /proc/uptime), or checkpoints not reaching Drive for more than two
    checkpoint intervals -> SIGTERM the chain's process group."""

    def __init__(self, sid: str):
        super().__init__(daemon=True)
        self.sid, self.proc, self.stop_reason, self._halt = sid, None, None, threading.Event()
        self.sync_s = float(os.environ.get("SYNC_MIN", "10")) * 60
        self.t_sync = time.time()
        self.sync_thread: threading.Thread | None = None
        self.t_commit = time.time()
        self.knobs: dict = {}

    def run(self):
        while not self._halt.wait(L.HEARTBEAT_S):
            try:
                self.tick()
            except Exception as e:          # the watchdog must never die
                log(f"watchdog error: {e!r}")

    def tick(self):
        d = ledger().update(lambda d, t: L.heartbeat(d, self.sid, t))
        try:
            L.atomic_write_text(S("LOCK.json"), json.dumps({"session": self.sid, "heartbeat": time.time(),
                                                            "vm": vm_id()}))
        except OSError as e:
            log(f"lock heartbeat failed: {e!r}")
        now = time.time()
        rem = L.remaining_hours(d, now)
        sess = next(s for s in d["sessions"] if s["id"] == self.sid)
        age_h = vm_age_now((now - sess["start"]) / 3600)
        if self.proc is not None and self.proc.poll() is None and self.stop_reason is None:
            reason = None
            if rem <= L.FINAL_RESERVE_H * 0.6:
                reason = f"budget exhausted ({rem:.2f} h left)"
            elif age_h >= L.SESSION_CAP_H + 0.3:
                reason = f"VM age {age_h:.1f} h: Colab's ~24 h limit is near"
            else:
                prog = L.trainer_progress(REPO, self.knobs)
                for run, key in (("dpo_noq", "dpo"), ("rl_info", "rl")):
                    lag = L.ckpt_lag_s(REPO, M(), run, now)
                    if lag > 0 and isinstance(M(), Mr.HfMirror):
                        M().refresh()              # a step hook (another process) may have committed it
                        lag = L.ckpt_lag_s(REPO, M(), run, now)
                    limit = max(1800.0, 2 * prog[key]["ckpt_interval_h"] * 3600)
                    if lag > limit:
                        reason = (f"checkpoints of {run} have not reached Drive for {lag / 3600:.1f} h (> 2 intervals): "
                                  f"Drive full or unreachable; fix Drive (quota, Trash), then re-run the session")
                        break
            if reason:
                self.stop_reason = reason
                kill_group(self.proc, reason)
        if now - self.t_sync >= self.sync_s and (self.sync_thread is None or not self.sync_thread.is_alive()):
            self.t_sync = now
            self.sync_thread = threading.Thread(target=do_sync, args=("timer",), daemon=True)
            self.sync_thread.start()
        elif now - self.t_commit >= L.COMMIT_S and (self.sync_thread is None or not self.sync_thread.is_alive()):
            # heartbeat commit: ledger, lock, STATUS, events (control files) ride on one small commit every 5 min
            self.t_commit = now
            self.sync_thread = threading.Thread(target=M().commit, args=("heartbeat",), daemon=True)
            self.sync_thread.start()

    def kill(self, reason: str):
        self.stop_reason = reason
        kill_group(self.proc, reason)

    def halt(self):
        self._halt.set()


def cmdline(pid: int) -> str:
    """Command line of a process ("" if it does not exist): /proc on Linux, `ps` elsewhere."""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        pass
    try:
        r = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def group_cmdlines(pgid: int) -> list[str]:
    """Command lines of every live member of process group `pgid`."""
    try:
        r = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,command="], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return [cmdline(pgid)]
    outl = []
    for line in r.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] == str(pgid):
            outl.append(parts[2])
    return outl


def other_driver_alive() -> int | None:
    """pid of ANOTHER driver (`session.py run`) alive on this VM, from LOCAL/driver.pid and its command line."""
    try:
        pid = int((LOCAL / "driver.pid").read_text().strip())
    except (OSError, ValueError):
        return None
    if pid == os.getpid():
        return None
    c = cmdline(pid)
    return pid if "session.py" in c and " run" in f" {c}" else None


def chain_alive() -> int | None:
    """Process group of a chain started by a driver on this VM that is still running: the group recorded in
    LOCAL/chain.pid, only if one of its members is really our chain (bash running the chain script, or a pals step)
    -- a recycled pid never makes an unrelated process a kill target."""
    try:
        pid = int((LOCAL / "chain.pid").read_text().strip())
    except (OSError, ValueError):
        return None
    script = Path(os.environ.get("CHAIN_SCRIPT") or "run_info_model.sh").name
    for c in group_cmdlines(pid):
        if script in c or "-m pals." in c or "pals/" in c:
            return pid
    return None


def gpu_busy() -> list[str]:
    """Compute processes on the GPU (another trainer still running); empty without nvidia-smi or with FAKE_GPU."""
    if os.environ.get("FAKE_GPU"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [x.strip() for x in out.splitlines() if x.strip()]


def colab_unassign() -> bool:
    """Release the Colab runtime (stops billing). Works only where google.colab can reach the kernel; the notebook
    calls it in its own cell. No-op elsewhere."""
    try:
        from google.colab import runtime  # type: ignore
        runtime.unassign()
        return True
    except Exception:
        return False


def run_chain(env_over: dict, wd: Watchdog) -> tuple[int, str]:
    """The chain writes straight into logs/info_model_chain.log (never into a pipe whose reader can disappear); a
    follower echoes its status lines into the driver output."""
    env = dict(os.environ)
    env.update({k: v for k, v in env_over.items() if not k.startswith("_")})
    env["STEP_HOOK"] = f"{sys.executable} {Path(__file__).resolve()} hook"
    env["DRY"] = "1" if os.environ.get("CHAIN_DRY") == "1" else env.get("DRY", "0")
    CHAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    start = CHAIN_LOG.stat().st_size if CHAIN_LOG.exists() else 0
    chain = os.environ.get("CHAIN_SCRIPT") or str(REPO / "scripts" / "run_info_model.sh")   # tests: a fake
    with open(CHAIN_LOG, "a") as f:
        p = subprocess.Popen(["bash", chain], cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True)
    wd.proc = p
    L.atomic_write_text(LOCAL / "chain.pid", str(p.pid))
    pos = start
    keys = ("===", "[hook]", "[gate]", "[dpo_preflight]", "[grpo_preflight]", "DRY [")
    while True:
        done = p.poll() is not None
        try:
            with open(CHAIN_LOG, "r", errors="replace") as fh:
                fh.seek(pos)
                chunk = fh.read()
                pos = fh.tell()
        except OSError:
            chunk = ""
        for line in chunk.splitlines():
            if line.startswith(keys):
                out(line[:240])
        if done:
            break
        time.sleep(1)
    rc = p.wait()
    wd.proc = None
    (LOCAL / "chain.pid").unlink(missing_ok=True)
    tail = CHAIN_LOG.read_text(errors="replace")[start:][-20000:]
    return rc, tail


def step_log_tail(step: str | None) -> str:
    if not step:
        return ""
    p = REPO / "logs" / f"info_model_{step}.log"
    return p.read_text(errors="replace")[-12000:] if p.exists() else ""


def supervise(event: dict) -> list[dict]:
    """Ask the optional Opus supervisor (scripts/colab/supervisor.py, venv python) for actions on an event."""
    if os.environ.get("SUPERVISE", "0") != "1":     # optional unattended fallback; default: the file protocol
        return []
    ev = LOCAL / f"event_{int(time.time())}.json"
    L.atomic_write_text(ev, json.dumps(event, indent=1))
    try:
        out = subprocess.run([str(VENV_PY), str(REPO / "scripts" / "colab" / "supervisor.py"), "--event", str(ev),
                              "--drive", str(M().ctrl / "state")], capture_output=True,
                             text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"supervisor unavailable: {e!r}")
        return []
    if out.returncode != 0:
        log(f"supervisor exit {out.returncode}: {out.stderr[-800:]}")
        return []
    try:
        return json.loads(out.stdout.strip().splitlines()[-1]).get("actions", [])
    except (ValueError, IndexError):
        log(f"supervisor output unparsable: {out.stdout[-400:]}")
        return []


def supervisor_budget_ok() -> bool:
    """Hard cap on supervisor actions per hour (counted from supervisor_notes.jsonl)."""
    p = S("supervisor_notes.jsonl")
    if not p.exists():
        return True
    now = time.time()
    n = 0
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") == "action" and now - r.get("t", 0) < 3600:
            n += 1
    return n < SUPERVISOR_ACTIONS_PER_HOUR


def note_supervisor(kind: str, note: str) -> None:
    p = S("supervisor_notes.jsonl")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps({"t": time.time(), "utc": L.utc(), "kind": kind, "note": note}) + "\n")


def poll_thread(sid: str, wd: Watchdog, stop: threading.Event, env_ref: dict) -> None:
    """Read-only supervisor polls while the chain runs: health notes only (no knob changes, no restarts: decisions
    are taken only on a definitive chain exit, never on a transient line in a log)."""
    every = float(os.environ.get("SUPERVISE_POLL_MIN", "30")) * 60
    while not stop.wait(every):
        if wd.proc is None or not env_ref:
            continue
        acts = supervise({"kind": "poll", "readonly": True, **digest(sid, env_ref, None, "")})
        for a in acts:
            if a.get("tool") == "write_status":
                note_supervisor("note", a.get("note", "")[:2000])


def digest(sid: str, env: dict, step: str | None, chain_tail: str) -> dict:
    led = ledger().snapshot()
    now = time.time()
    ctx = context()
    return {"session": sid, "utc": L.utc(now), "used_h": round(L.used_hours(led, now), 2),
            "done": sorted(ctx["done"]), "vram_gib": ctx["vram_gib"], "calibration": ctx["calibration"],
            "remaining_h": round(L.remaining_hours(led, now), 2), "card": env.get("_card"),
            "knobs": {k: v for k, v in env.items() if not k.startswith("_")},
            "overrides": load_knobs()["overrides"], "progress": L.trainer_progress(REPO, env),
            "pending": pending_steps(env)[:12], "chain_tail": chain_tail[-6000:] or
            (CHAIN_LOG.read_text(errors="replace")[-6000:] if CHAIN_LOG.exists() else ""),
            "failing_step": step, "step_log_tail": step_log_tail(step)[-6000:],
            "train_tail": {n: "\n".join((REPO / "results" / "info_model" / n / "train_log.jsonl").read_text()
                                        .splitlines()[-3:]) if (REPO / "results" / "info_model" / n / "train_log.jsonl").exists() else ""
                           for n in ("dpo_noq", "rl_info")}}


def cmd_run() -> int:
    sid = os.environ.get("PALS_SESSION_ID") or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:4]
    os.environ["PALS_SESSION_ID"] = sid
    if Path("/content").is_dir():                 # Colab: caches on the ephemeral local disk, not on Drive
        os.environ.setdefault("HF_HOME", "/content/hf")
        os.environ.setdefault("NLTK_DATA", "/content/nltk_data")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    LOCAL.mkdir(parents=True, exist_ok=True)
    try:                                          # the store: create the private repo if missing, fetch state/
        os.environ["PALS_MIRROR_CREATE"] = "1"
        M()
        os.environ.pop("PALS_MIRROR_CREATE", None)
        M().pull_ctrl(("state/", "commands/"))
    except Exception as e:
        write_exit(2, True, f"store unavailable: {e!r}")
        raise SystemExit(f"cannot reach the store ({os.environ.get('HF_RUN_REPO') or os.environ.get('PALS_MIRROR')}): "
                         f"{e!r}. Check HF_RUN_REPO and that HF_TOKEN has WRITE scope.")
    gpu, vram = detect_gpu()
    os.environ["PALS_VRAM_GIB"] = f"{vram:.1f}"
    notes: list[str] = []
    other = other_driver_alive()
    if other:
        # a LIVE driver on this VM (local pid + cmdline check; no Drive involved): this is a second Run-all
        write_exit(2, False, f"another driver (pid {other}) is running on this VM")
        raise SystemExit(f"another driver (pid {other}) is running on this VM right now; not touching its chain. "
                         f"Watch it with: tail -f {LOCAL / 'driver.out'}")
    old = chain_alive()
    orphan = old is not None
    if orphan:
        # the previous driver died (kernel restart, crash) but its chain kept running in its own session: adopt it
        # = sync what it produced, stop exactly that process group, account its time, continue (resumes it)
        log(f"orphaned chain found (process group {old}): syncing, stopping it, resuming from checkpoints")
        do_sync("orphan adopt")
        kill_pgid(old, "adopted by a new driver")
        (LOCAL / "chain.pid").unlink(missing_ok=True)
        do_sync("orphan stopped")
        notes.append("an orphaned chain of a dead driver was adopted (synced, stopped, resumed from checkpoints)")
    busy = gpu_busy()
    if busy:
        # something we did not start holds the GPU (e.g. a notebook kernel with a CUDA context): never a kill
        # target; refuse, and do not release the runtime either (the user is using it)
        write_exit(2, False, f"GPU in use by processes this driver did not start: {busy}")
        raise SystemExit(f"the GPU is in use by processes this driver did not start ({busy}); free it (restart the "
                         f"notebook kernel if it holds CUDA memory) and re-run")
    L.atomic_write_text(LOCAL / "driver.pid", str(os.getpid()))
    take_lock(sid)
    try:
        M().verify_write()                        # fail fast: a read-only token would lose every result
    except Exception as e:
        write_exit(2, True, f"store not writable: {e!r}")
        raise SystemExit(f"the store {M().describe()} is not writable ({e!r}): HF_TOKEN needs WRITE scope")
    age = record_vm_age(notes)
    notes.append(f"VM age source: {age['source']}; PID-1 age {age['pid1_age_h']} h, raw uptime {age['uptime_h']} h, "
                 f"first driver on this VM {age['first_driver_utc']}")
    led = ledger().update(lambda d, t: L.start_session(d, sid, gpu, vram, t, orphan_alive=orphan))
    rem = L.remaining_hours(led, time.time())
    log(f"session {sid}: {gpu} {vram:.1f} GiB; ledger {L.used_hours(led, time.time()):.2f} h used, {rem:.2f} h left")
    SV.emit(CTRL(), "session_start", sid, gpu=gpu, vram_gib=round(vram, 1), used_h=round(L.used_hours(led, time.time()), 2),
            remaining_h=round(rem, 2))
    wd = Watchdog(sid)
    wd.start()

    def _on_signal(signum, frame):        # SIGINT / SIGTERM (the notebook cell's interrupt) -> finally: finish()
        for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sg, signal.SIG_IGN)  # the first signal wins; a second one cannot abort finish()
        raise KeyboardInterrupt(f"signal {signum}")
    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, _on_signal)
    headline = "running"
    interrupted = False
    rc_out = 1
    env: dict = {}
    try:
        if rem <= L.FINAL_RESERVE_H:
            headline = f"budget exhausted ({rem:.2f} h left): nothing started"
            return 0
        st = L.restore_from_mirror(M(), REPO, sync_state())
        log(f"restored from {M().describe()}: {st['files']} files, {st['ckpts']} checkpoints, latest={st['latest']}"
            + (f", INVALID (skipped): {st['invalid_ckpts']}" if st["invalid_ckpts"] else ""))
        if os.environ.get("SKIP_SETUP") != "1":
            bundle = LOCAL / "bundle"                        # the laptop's bundle: data.tar, MANIFEST, judge cache
            M().download([r for r in M().files("bundle/") if not r.endswith("code.tar.gz")], bundle, strip="bundle/")
            os.environ["PALS_BUNDLE"], os.environ["PALS_STATE"] = str(bundle), str(M().ctrl / "state")
            log("setup (scripts/colab/setup.sh) ...")
            with open(LOCAL / "driver.out", "a") as so:      # not the notebook pipe (it can close under us)
                r = subprocess.run(["bash", str(REPO / "scripts" / "colab" / "setup.sh")], cwd=REPO, stdout=so,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if r.returncode != 0:
                headline = f"setup failed (exit {r.returncode}); see the cell output"
                return 1
            if (LOCAL / "judge_ping_ok").exists():          # a working judge clears an old outage record everywhere
                L.mirror_unlink(REPO, M(), HEALTH_REL)
        lm = subprocess.run([str(VENV_PY), "-c", "import lm_eval"], capture_output=True) if VENV_PY.exists() else None
        if os.environ.get("SKIP_SETUP") != "1" and (lm is None or lm.returncode != 0):
            os.environ["PALS_LMEVAL_AVAILABLE"] = "0"
            notes.append("lm-eval is not installed: LMEVAL=0 for this session (IFEval via lm_eval skipped)")
        state = L.read_json(S("state.json"), {}) or {}
        if "judge" not in state:
            j = os.environ.get("JUDGE") or L.JUDGE_DEFAULT
            q = os.environ.get("PALS_JUDGE_QUANT", "")
            if (j, q) == ("Qwen/Qwen3.5-9B", "") and vram < 70:
                q = "nf4"                   # the local 9B path on a 40 GB card is the 4-bit judge
            tr = (LOCAL / "judge_transport").read_text().strip() if (LOCAL / "judge_transport").exists() else \
                os.environ.get("PALS_JUDGE_TRANSPORT", "cli")      # setup.sh records what actually works here
            pin_judge(j, q, "first session default", transport=tr)
        elif str(state.get("judge", "")).startswith("claude") and state.get("judge_prompt_version") and \
                (LOCAL / "judge_prompt_version").exists() and \
                (LOCAL / "judge_prompt_version").read_text().strip() != state["judge_prompt_version"] and context()["rl_started"]:
            headline = (f"JUDGE PROMPT CHANGED after RL started: pinned {state['judge_prompt_version']}, the code has "
                        f"{(LOCAL / 'judge_prompt_version').read_text().strip()}; the reward would change mid-training. "
                        f"Restore the judge code (qop.py) of the pinned version, or decide with the user")
            return 1
        elif str(state.get("judge", "")).startswith("claude") and (LOCAL / "judge_prompt_version").exists() and \
                (LOCAL / "judge_prompt_version").read_text().strip() != state.get("judge_prompt_version"):
            # the judge prompt changed before RL started: re-pin it; the chain refuses the old calibration and redoes it
            state["judge_prompt_version"] = (LOCAL / "judge_prompt_version").read_text().strip()
            L.atomic_write_text(S("state.json"), json.dumps(state, indent=1))
            notes.append(f"judge prompt version re-pinned to {state['judge_prompt_version']} (before RL): recalibration")
        elif str(state.get("judge", "")).startswith("claude") and (LOCAL / "judge_transport").exists() and \
                (LOCAL / "judge_transport").read_text().strip() != state.get("judge_transport", "cli"):
            notes.append(f"WARNING: the pinned judge transport is {state.get('judge_transport')} but this VM can "
                         f"only use {(LOCAL / 'judge_transport').read_text().strip()}: the calibration gate will refuse "
                         f"the mismatch; fix the CLAUDE_CODE_OAUTH_TOKEN secret (the judge runs through Claude Code only)")
        export_needed = {"info_model"} if (os.environ.get("HF_REPO") and os.environ.get("HF_TOKEN")) \
            and not S("export.json").exists() else set()
        removed = L.invalidate_markers(REPO, export_needed, effective_env(vram)["LMEVAL"] == "1", M())
        log(f"session-local markers dropped: {removed}")
        restarts, retries, seen, retried_failed = 0, {}, {}, False
        poll_stop = threading.Event()
        env_ref: dict = {}
        threading.Thread(target=poll_thread, args=(sid, wd, poll_stop, env_ref), daemon=True).start()
        while restarts <= MAX_RESTARTS:
            env = effective_env(vram)
            env_ref.clear(), env_ref.update(env)
            wd.knobs = env
            pend = pending_steps(env)
            if not pend:
                headline = "all steps done"
                break
            if env["_rl_blocked"] and any(s in pend for s in ("grpo_preflight", "rl_train")):
                if "dpo_train_dpo_noq" in pend or "merge_dpo_noq" in pend:
                    env["TIER"] = "dpo"
                    notes.append(f"RL blocked on this card ({env['_rl_blocked']}); running DPO only")
                else:
                    headline = f"RL blocked on this card: {env['_rl_blocked']}"
                    break
            led = ledger().snapshot()
            prog = L.trainer_progress(REPO, env)
            plan = L.replan(L.remaining_hours(led, time.time()), pend, prog, env, led)
            for k, v in plan["knobs"].items():
                ok, why = set_knob(k, v, "auto-replan", "ledger squeeze")
                if ok:
                    env[k] = why                  # set_knob returns the normalised value
                else:
                    notes.append(f"replan wanted {k}={v} but it was rejected: {why}")
            for k, v in plan["env"].items():          # guards: min(ledger-derived value, any override)
                env[k] = f"{min(float(v), float(env[k])):.2f}" if k in env else v
            notes += plan["notes"]
            env["DOWNLOAD_REPOS"] = " ".join(L.needed_repos(REPO, env["JUDGE"], env["EVAL_ARMS"].split(),
                                                            env.get("LMEVAL", "1") == "1"))
            L.atomic_write_text(LOCAL / "hook_env.json", json.dumps({"knobs": env, "chain": L.chain_steps(
                [env["JUDGE"]], env["CONTROL"] == "1", env.get("LMEVAL", "1") == "1", env["EVAL_ARMS"].split())}))
            write_status(sid, env, notes, "chain running")
            log(f"launching chain (restart {restarts}); pending {len(pend)} steps; guards DPO_BUDGET_H="
                f"{env.get('DPO_BUDGET_H')} RL_BUDGET_H={env.get('RL_BUDGET_H')}; downloads: {env['DOWNLOAD_REPOS']}")
            rc, tail = run_chain(env, wd)
            notes += (L.read_json(LOCAL / "hook_notes.json", []) or [])[-5:]
            do_sync("chain exit")
            if wd.stop_reason:
                headline = f"stopped by the driver: {wd.stop_reason}"
                break
            c = L.classify_exit(rc, tail, step_log_tail(L.failing_step(tail)))
            log(f"chain exit {rc}: {c}")
            led_now = ledger().snapshot()
            SV.emit(CTRL(), "chain_exit", sid, rc=rc, exit=c, remaining_h=round(L.remaining_hours(led_now, time.time()), 2),
                    pending=pending_steps(effective_env(vram))[:8], hook_note=((L.read_json(LOCAL / "hook_notes.json", []) or [None])[-1]))
            flags: dict = {}
            poll_commands()
            SV.process(CTRL(), lambda cm: apply_command(cm, flags), sid, where="chain exit")
            M().commit("commands at chain exit")
            if flags.get("stop"):
                headline = f"stopped by a supervisor command: {flags['stop']}"
                break
            sig = (c["kind"], c.get("step"))
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] > 3:
                headline = f"the same failure occurred {seen[sig]} times ({c}); stopping for a human"
                break
            if c["kind"] == "done":
                left = pending_steps(effective_env(vram))
                if not left:
                    headline = "chain finished: every step done"
                else:
                    failed = [s for s in left if f"=== {s} exit=" in tail and f"=== {s} exit=0" not in tail]
                    headline = (f"chain finished with {len(left)} steps not done: failed {failed or 'none'}; the rest "
                                f"skipped by the budget priority (see notes)")
                    if failed:
                        notes.append(f"evaluation steps failed (the chain continues past them): {failed}; read "
                                     f"logs/info_model_<step>.log")
                        if not retried_failed:          # one more pass: transient failures (network, OOM) recover
                            retried_failed = True
                            notes.append("re-running the chain once for the failed steps")
                            restarts += 1
                            continue
                break
            if c["kind"] in ("judge_unavailable", "judge_errors"):
                headline = ("JUDGE UNAVAILABLE: the Claude judge could not be reached for > 10 min; the chain stopped "
                            "at a step boundary (GPU not idled). Check the token / API key / plan limits, then resume"
                            if c["kind"] == "judge_unavailable" else
                            "JUDGE ERRORS: the judge returned invalid answers on two consecutive RL steps; see "
                            "results/info_model/judge_log/")
                if await_decision(sid, headline, c, notes):
                    restarts += 1
                    continue
                break
            if c["kind"] == "rl_base_mismatch":
                headline = ("RL BASE MISMATCH: RL has checkpoints trained on a different DPO adapter than the one "
                            "restored now; see notes (restore the DPO checkpoint named in rl_info/base_source.json)")
                break
            if c["kind"] == "dpo_horizon":
                headline = ("DPO horizon change refused (resumed DPO run): unset the DPO_STEPS override "
                            "(knobs.json) and use DPO_STOP")
                if await_decision(sid, headline, c, notes):
                    restarts += 1
                    continue
                break
            if c["kind"] == "hook_stop":
                headline = "stopped before a step that would not reach its save point (budget or session cap): " + \
                           ((L.read_json(LOCAL / "hook_notes.json", []) or ["?"])[-1])
                break
            handled = auto_fix(c, env, notes)
            if not handled:
                if c["kind"] == "network" and retries.get(sig, 0) < 2:
                    retries[sig] = retries.get(sig, 0) + 1
                    wait = 60 * 3 ** (retries[sig] - 1)
                    notes.append(f"network error in {c.get('step')}: retry {retries[sig]} after {wait} s")
                    time.sleep(wait)
                    handled = True
                elif apply_supervisor(sid, env, c, tail, notes):
                    handled = True
            if not handled:
                headline = f"chain stopped: {c['kind']} at {c.get('step')}; needs a decision (see notes and the step log)"
                if await_decision(sid, headline, c, notes):
                    restarts += 1
                    continue
                break
            restarts += 1
        poll_stop.set()
        rc_out = 0
        return 0
    except KeyboardInterrupt as e:
        interrupted = True
        headline = f"interrupted ({e or 'KeyboardInterrupt'}): chain stopped, state synced; re-run the session to resume"
        rc_out = 130
        return 130
    finally:
        try:
            finish(sid, env or effective_env(vram), notes, headline, wd, interrupted)
        except BaseException as e:            # nothing may abort the end of a session silently
            log(f"finish error: {e!r}")
        # release whenever nothing runs and nobody interrupted: also budget exhausted, setup failure, a crash
        write_exit(rc_out, not interrupted and chain_alive() is None, headline)
        try:
            if (LOCAL / "driver.pid").read_text().strip() == str(os.getpid()):
                (LOCAL / "driver.pid").unlink()
        except OSError:
            pass


def auto_fix(c: dict, env: dict, notes: list[str]) -> bool:
    """Deterministic responses to the guards (the levers the guard lines name). True when a knob was changed."""
    k = c["kind"]
    if k == "dpo_budget" and c.get("fit"):
        fit = max(L.DPO_SAVE_EVERY, c["fit"] // L.DPO_SAVE_EVERY * L.DPO_SAVE_EVERY)
        ok, why = set_knob("DPO_STEPS", str(fit), "auto-guard", "DPO projection over DPO_BUDGET_H")
        notes.append(f"DPO budget guard -> DPO_STEPS={fit} ({'ok' if ok else why})")
        return ok
    if k == "rl_budget" and c.get("fit"):
        fit = c["fit"] // L.RL_SAVE_EVERY * L.RL_SAVE_EVERY
        if fit < 20:
            notes.append(f"RL budget guard fit {c['fit']} steps: too few to be worth running; stopping")
            return False
        ok, why = set_knob("RL_STEPS", str(fit), "auto-guard", "RL projection over RL_BUDGET_H")
        notes.append(f"RL budget guard -> RL_STEPS={fit} ({'ok' if ok else why})")
        return ok
    if k in ("rl_mem", "dpo_mem") or (k == "oom" and c.get("step")):
        step = c.get("step") or ""
        is_rl = k == "rl_mem" or step.startswith(("grpo", "rl_train"))
        is_dpo = k == "dpo_mem" or step.startswith("dpo_")
        if not (is_rl or is_dpo):
            return False
        name = "RL_SET" if is_rl else "DPO_SET"
        nxt = L.next_mem_setting(env.get(name, ""), L.RL_MEM_LADDER if is_rl else L.DPO_MEM_LADDER)
        if nxt is None:
            notes.append(f"{name}: memory ladder exhausted after {k} at {step}")
            return False
        over = {kv.split('=')[0]: kv.split('=')[1] for kv in nxt.split()}
        ladder_keys = {"micro_tokens", "gen_tokens"} if is_rl else {"per_device_batch", "grad_accum"}
        ok, why = set_knob(name, " ".join(f"{a}={b}" for a, b in over.items() if a in ladder_keys), "auto-oom",
                           f"{k} at {step}")
        notes.append(f"{k} at {step} -> {name} {nxt} ({'ok' if ok else why})")
        started = L.ckpt_step(REPO / "results" / "info_model" / ("rl_info" if is_rl else "dpo_noq")) > 0
        if ok and not started:    # the preflight must measure the new setting (its old log keeps the old peak);
            L.reset_preflight(REPO, "rl" if is_rl else "dpo", M())   # a started stage skips its guard anyway
        return ok
    if k == "judge_gate":
        st = L.read_json(S("state.json"), {}) or {}
        cur = (st.get("judge"), st.get("judge_quant", ""))
        if str(cur[0]).startswith("claude"):
            notes.append("the Claude judge failed the calibration gate: no automatic fallback (the reward judge is a "
                         "user decision); see results/info_model/qop_calibration.md")
            return False
        if cur == ("Qwen/Qwen3.5-4B", "") and not context()["rl_started"]:
            pin_judge(*L.JUDGE_FALLBACK, reason="Qwen3.5-4B failed the calibration gate at 0.5/0.4/0.6")
            notes.append("judge gate failed for Qwen3.5-4B -> Qwen3.5-9B NF4 (fallback; recalibrating)")
            return True
        notes.append(f"judge gate failed for {cur}: no further automatic fallback")
        return False
    return False


def poll_commands() -> None:
    """Fetch new command files from the store into the control copy (the supervisor uploads them to commands/)."""
    try:
        M().pull_ctrl(("commands/",))
    except Exception as e:                       # the store briefly unreachable: commands wait for the next poll
        log(f"command poll failed: {e!r}")


def apply_command(c: dict, flags: dict, at_step: str | None = None) -> tuple[bool, str]:
    """One supervisor command (docs/SUPERVISION_RUNBOOK.md). knob: whitelisted, validated like `session.py knob`;
    resume: clears a judge-unavailable record and lets a waiting driver relaunch the chain; stop: the chain stops at
    the next step boundary / the session ends; skip <step>: only optional steps (rank > 0: lm_eval, the control,
    base_rl / base_dpo, H3 of the core arms, the clinician arm), recorded as done with no outputs."""
    cmd = c["cmd"]
    if cmd == "knob" and at_step is not None and c.get("name") in REWARD_KNOBS:   # (normally deferred, see hook)
        return False, f"{c['name']} defines the reward: applied only at a chain exit, never under a running chain"
    if cmd == "knob":
        ok, msg = set_knob(c["name"], str(c["value"]), "supervisor-files", c.get("reason", ""))
        return ok, (f"set {c['name']}={msg} (takes effect at the next chain launch)" if ok else f"rejected: {msg}")
    if cmd == "resume":
        L.mirror_unlink(REPO, M(), HEALTH_REL)        # locally AND on the store (a restore must not bring it back)
        flags["resume"] = c.get("reason") or "resume"
        return True, "resume recorded (a waiting driver relaunches the chain; judge health record cleared)"
    if cmd == "stop":
        flags["stop"] = c.get("reason") or "stop"
        return True, "stop recorded: the chain stops at the next step boundary and the session ends"
    if cmd == "skip":
        step = c["step"]
        if L.rank_of(step) == 0:
            return False, (f"{step} is mandatory (gates, training, merges, core evaluation, analysis): not skippable; "
                           f"escalate to the user")
        steps = [step] + [pre + step.split("_", 1)[1] for pre in
                          ({"gen": ["score_"], "h3": ["h3a_"]}.get(step.split("_", 1)[0], []))]
        for st in steps:                   # gen_X also skips score_X, h3_X also h3a_X (they need its output)
            mk = REPO / "logs" / "info_model_done" / st
            L.atomic_write_text(mk, f"{L.utc()} skipped_by=supervisor reason={json.dumps(c.get('reason', ''))} outputs=[]\n")
            flags.setdefault("skipped", []).append(st)
        return True, f"{', '.join(steps)} marked as skipped (count as done; the summary shows them as not run)"
    return False, f"unknown command {cmd!r}"


def await_decision(sid: str, headline: str, c: dict, notes: list[str]) -> bool:
    """A chain exit that needs a decision: tell the supervisor (events.jsonl + STATUS headline) and wait up to
    SUPERVISOR_WAIT_MIN minutes (default 20; 0 = do not wait) for commands, polled every 30 s. True = resume
    (relaunch the chain with any knobs just set); False = end the session (stop command or no answer)."""
    wait = float(os.environ.get("SUPERVISOR_WAIT_MIN", "20")) * 60
    SV.emit(CTRL(), "decision_needed", sid, headline=headline, exit=c, wait_min=round(wait / 60, 1))
    if wait <= 0:
        return False
    try:
        L.atomic_write_text(S("STATUS.md"), f"# Waiting for a supervisor decision (up to {wait / 60:.0f} min)\n\n"
                            f"**{headline}**\n\nExit: `{json.dumps(c)}`\n\nAnswer with a command file in "
                            f"commands/ (docs/SUPERVISION_RUNBOOK.md): `resume`, `stop`, `knob`, `skip`.\n")
    except OSError:
        pass
    t0 = time.time()
    flags: dict = {}
    while time.time() - t0 < wait:
        poll_commands()
        SV.process(CTRL(), lambda cm: apply_command(cm, flags), sid, where="waiting for a decision")
        M().commit("commands while waiting")
        if flags.get("stop"):
            notes.append(f"supervisor: stop ({flags['stop']})")
            return False
        if flags.get("resume"):
            notes.append(f"supervisor: resume ({flags['resume']})")
            return True
        time.sleep(float(os.environ.get("SUPERVISOR_POLL_S", "30")))
    notes.append(f"no supervisor decision within {wait / 60:.0f} min: session ends (resume = run the notebook again)")
    return False


def apply_supervisor(sid: str, env: dict, c: dict, tail: str, notes: list[str]) -> bool:
    if not supervisor_budget_ok():
        notes.append("supervisor action cap reached for this hour")
        return False
    acts = supervise({"kind": "chain_exit", "readonly": False, "exit": c, **digest(sid, env, c.get("step"), tail)})
    restart = False
    for a in acts[:4]:
        tool = a.get("tool")
        if tool == "set_knob":
            ok, why = set_knob(a.get("name", ""), str(a.get("value", "")), "supervisor", a.get("reason", ""))
            note_supervisor("action", f"set_knob {a.get('name')}={a.get('value')}: {'ok' if ok else 'REJECTED ' + why}")
        elif tool == "restart_chain":
            restart = True
            note_supervisor("action", f"restart_chain: {a.get('reason', '')}")
        elif tool == "stop_session":
            note_supervisor("action", f"stop_session: {a.get('reason', '')}")
            notes.append(f"supervisor stopped the session: {a.get('reason', '')}")
            return False
        elif tool == "write_status":
            note_supervisor("note", a.get("note", "")[:2000])
    return restart


def write_exit(rc: int, release_ok: bool, headline: str) -> None:
    """The driver's outcome for the notebook: cell 5 releases the runtime only when release_ok is true AND the token
    matches the one cell 3 passed (a stale file from an earlier run never counts)."""
    rec = json.dumps({"rc": rc, "release_ok": bool(release_ok), "headline": headline, "utc": L.utc(),
                      "token": os.environ.get("PALS_RUN_TOKEN", "")})
    try:
        L.atomic_write_text(LOCAL / "driver_exit.json", rec)
    except OSError:
        pass
    try:                                       # also on the store (state/driver_exit.json), best effort
        if _M is not None:
            L.atomic_write_text(S("driver_exit.json"), rec)
            M().commit("driver exit")
    except Exception:
        pass


def finish(sid: str, env: dict, notes: list[str], headline: str, wd: Watchdog, interrupted: bool = False) -> None:
    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # a second interrupt must not abort the end of a session
        try:
            signal.signal(sg, signal.SIG_IGN)
        except (ValueError, OSError):        # not the main thread
            pass
    log(f"finishing: {headline}")
    kill_group(wd.proc, f"session ending ({headline})")      # never leave a chain running behind a released lock
    if wd.sync_thread is not None:
        wd.sync_thread.join(timeout=60 if interrupted else 1800)
    done = L.done_steps(REPO)
    if any(s.startswith("score_") for s in done) and VENV_PY.exists() and os.environ.get("CHAIN_DRY") != "1":
        subprocess.run([str(VENV_PY), "-m", "pals.analysis_info_model"], cwd=REPO, capture_output=True)
    if interrupted:
        notes.append("interrupted: merged-model export skipped (it runs at the end of the next normal session)")
    elif "merge_info_model" in done and (REPO / "models" / "merged" / "info_model" / "config.json").exists():
        try:
            export_merged()
        except Exception as e:
            notes.append(f"export failed: {e!r}")
    do_sync("final")
    ledger().update(lambda d, t: L.end_session(d, sid, t, headline))
    write_status(sid, env, notes, headline)
    SV.emit(CTRL(), "session_end", sid, headline=headline, interrupted=interrupted)
    wd.halt()
    lk = L.read_json(S("LOCK.json"), {}) or {}
    if lk.get("session") == sid and chain_alive() is None:
        S("LOCK.json").unlink(missing_ok=True)
    if not M().commit("session end"):             # STATUS, events, ledger, the lock release
        log(f"final commit failed: {M().last_error}")
    log(f"session {sid} closed. STATUS: state/STATUS.md of {M().describe()}")
    if os.environ.get("PALS_UNASSIGN") == "1" and colab_unassign():
        log("Colab runtime released")


def export_identity() -> dict:
    """What the merged deliverable is, independent of paths and mtimes: the sha256 of the RL adapter and of the DPO
    adapter it was trained on. A re-merge of the same adapters is the same deliverable (no second 15 GB upload)."""
    return {"rl_adapter_sha256": L.adapter_sha(REPO / "results" / "info_model" / "rl_info"),
            "dpo_adapter_sha256": L.adapter_sha(REPO / "results" / "info_model" / "dpo_noq")}


def export_merged() -> None:
    """The merged deliverable (~15 GB), optional: pushed to a separate private model repo HF_REPO (same HF_TOKEN),
    once per adapter identity (state/export.json, pals_export.json in that repo). The adapters are always in the run
    repo; without HF_REPO the merged model is rebuilt from them with `rl_eval merge`."""
    src = REPO / "models" / "merged" / "info_model"
    ident = export_identity()
    if not ident["rl_adapter_sha256"]:
        return
    ex = L.read_json(S("export.json"), {}) or {}
    if ex.get("identity") == ident:
        return
    repo_id = os.environ.get("HF_REPO")
    if repo_id and not os.environ.get("HF_TOKEN"):
        log(f"HF_REPO={repo_id} is set but HF_TOKEN is not: no push (the adapters on Drive rebuild the model)")
    if repo_id and os.environ.get("HF_TOKEN"):
        L.atomic_write_text(src / "pals_export.json", json.dumps(ident, indent=1))
        code = ("import json,os,sys; from huggingface_hub import HfApi, hf_hub_download; a=HfApi(token=os.environ['HF_TOKEN']); "
                "a.create_repo(sys.argv[1], private=True, exist_ok=True); want=json.load(open(sys.argv[3]))\n"
                "try:\n have=json.load(open(hf_hub_download(sys.argv[1], 'pals_export.json', token=os.environ['HF_TOKEN'])))\n"
                "except Exception:\n have=None\n"
                "if have == want: print('remote already has this deliverable')\n"
                "else: a.upload_folder(repo_id=sys.argv[1], folder_path=sys.argv[2], commit_message='info_model merged')")
        subprocess.run([str(VENV_PY), "-c", code, repo_id, str(src), str(src / "pals_export.json")], check=True)
        where = f"hf:{repo_id} (private)"
    else:
        return
    L.atomic_write_text(S("export.json"), json.dumps({"identity": ident, "where": where,
                                                                         "utc": L.utc()}, indent=1))
    log(f"merged deliverable exported to {where}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "run":
        return cmd_run()
    if cmd == "hook":
        return cmd_hook(rest)
    if cmd == "status":
        M().pull_ctrl(("state/",))
        p = S("STATUS.md")
        print(p.read_text() if p.exists() else f"no {p}")
        return 0
    if cmd == "sync":
        print(do_sync("manual"))
        return 0
    if cmd == "restore":
        print(L.restore_from_mirror(M(), REPO, sync_state()))
        return 0
    if cmd == "ledger":
        d = ledger().snapshot()
        now = time.time()
        print(json.dumps({"used_h": round(L.used_hours(d, now), 2), "remaining_h": round(L.remaining_hours(d, now), 2),
                          "by_stage": L.hours_by_stage(d, now),
                          "sessions": [{k: s.get(k) for k in ("id", "gpu", "start_utc", "end_utc", "end_reason")}
                                       for s in d["sessions"]]}, indent=1))
        return 0
    if cmd == "knob":
        rc = 0
        for kv in rest:
            name, val = kv.split("=", 1)
            ok, why = set_knob(name, val, "human", "session.py knob")
            print(f"{name}: {'set ' + why if ok else 'REJECTED: ' + why}")
            rc |= 0 if ok else 1
        return rc
    if cmd == "export":
        export_merged()
        return 0
    print(f"unknown command {cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())

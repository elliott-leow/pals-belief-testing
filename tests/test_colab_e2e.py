"""End-to-end: scripts/colab/session.py `run` against a fake chain (tests/fixtures/fake_chain.sh: the real marker /
STEP_HOOK / exit-code protocol, no models) with a temporary Drive root and a fake 40 GB GPU. Covers the hook, the
ledger, Drive sync of markers and checkpoints, a budget-guard auto-fix, an interrupt that must kill the chain's
process group before the lock is released, deletions reaching the Drive mirror, the knob validator reading Drive on a
fresh VM, and a second session resuming on a fresh checkout."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SESSION = ROOT / "scripts" / "colab" / "session.py"
FAKE = ROOT / "tests" / "fixtures" / "fake_chain.sh"


def env_for(tmp, name, drive, **kw):
    repo, local = tmp / f"repo_{name}", tmp / f"local_{name}"
    repo.mkdir(exist_ok=True)
    e = dict(os.environ, REPO=str(repo), PALS_MIRROR="local:" + str(drive), COLAB_LOCAL=str(local),
             FAKE_GPU="NVIDIA A100-SXM4-40GB:40960", SKIP_SETUP="1", CHAIN_SCRIPT=str(FAKE), SUPERVISE="0",
             SUPERVISOR_WAIT_MIN="0", SUPERVISOR_POLL_S="0.2",
             PALS_SESSION_ID=f"test-{name}")
    e.pop("ANTHROPIC_API_KEY", None)
    e.update(kw)
    return e, repo


def run(env, *args, timeout=120):
    return subprocess.run([sys.executable, str(SESSION), *args], env=env, capture_output=True, text=True,
                          timeout=timeout)


def alive_group(pid):
    try:
        os.killpg(pid, 0)
        return True
    except OSError:
        return False


def test_session_end_to_end(tmp_path):
    drive = tmp_path / "drive"
    mirror = drive / "mirror"
    # ---- session 1: guard exit -> RL_STEPS auto-fix -> finish
    env, repo = env_for(tmp_path, "s1", drive)
    r = run(env, "run")
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert "[hook] qop_calibration: go" in out and "knob RL_STEPS=210" in out and "chain exit 0" in out
    assert json.loads((drive / "state" / "knobs.json").read_text())["overrides"]["RL_STEPS"]["value"] == "210"
    m = mirror / "logs" / "info_model_done"
    assert {"qop_calibration", "dpo_train_dpo_noq", "rl_train", "merge_info_model"} <= {p.name for p in m.iterdir()}
    assert "final=ckpt_00200" in (m / "dpo_train_dpo_noq").read_text()
    assert (mirror / "results" / "info_model" / "rl_info" / "latest").read_text() == "ckpt_00020"
    assert (mirror / "results" / "info_model" / "rl_info" / "ckpt_00020" / "_COMPLETE.json").exists()
    assert json.loads((repo / "results" / "info_model" / "rl_info" / "base_source.json").read_text())["dpo_ckpt"] == "ckpt_00200"
    assert not (drive / "state" / "LOCK.json").exists()
    led = json.loads((drive / "state" / "ledger.json").read_text())
    assert led["sessions"][0]["end"] is not None and {s["step"] for s in led["steps"]} >= {"rl_train", "qop_calibration"}
    assert "store local:" in (drive / "state" / "STATUS.md").read_text()

    # ---- fresh VM, knob before cell 3: the validator must see RL started on Drive and refuse a judge change
    envk, _ = env_for(tmp_path, "k", drive)
    r = run(envk, "knob", "JUDGE=Qwen/Qwen3.5-9B")
    assert r.returncode == 1 and "REJECTED" in r.stdout and "fixed once RL" in r.stdout
    r = run(envk, "knob", "DPO_STEPS=1000")
    assert r.returncode == 1 and "DPO_STOP" in r.stdout

    # ---- session 2 on a fresh checkout: restore + resume (re-merge for the pending gen step), same DPO base
    env2, repo2 = env_for(tmp_path, "s2", drive)
    (mirror / "logs" / "info_model_done" / "gen_info_model").unlink()     # pretend gen was still pending
    r = run(env2, "run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "restored from local:" in r.stdout and "merge_info_model start" in r.stdout
    assert "dpo_train_dpo_noq SKIP" in r.stdout and "RL base mismatch" not in r.stdout
    assert (repo2 / "results" / "info_model" / "dpo_noq" / "latest").read_text().strip() == "ckpt_00200"
    led = json.loads((drive / "state" / "ledger.json").read_text())
    assert len(led["sessions"]) == 2 and all(s["end"] is not None for s in led["sessions"])

    # ---- a different DPO adapter on Drive than the one RL started on: RL-side steps refuse
    env3, repo3 = env_for(tmp_path, "s3", drive)
    a = mirror / "results" / "info_model" / "dpo_noq" / "ckpt_00200" / "adapter_model.safetensors"
    a.write_bytes(b"another adapter")
    man = json.loads((a.parent / "_COMPLETE.json").read_text())
    man["files"]["adapter_model.safetensors"] = a.stat().st_size
    (a.parent / "_COMPLETE.json").write_text(json.dumps(man))
    (mirror / "logs" / "info_model_done" / "gen_info_model").unlink()
    r = run(env3, "run")
    assert "RL base mismatch" in r.stdout


def test_judge_change_deletes_calibration_on_drive(tmp_path):
    drive = tmp_path / "drive"
    m = drive / "mirror"
    (m / "logs" / "info_model_done").mkdir(parents=True)
    (m / "logs" / "info_model_done" / "qop_calibration").write_text("t")
    (m / "results" / "info_model").mkdir(parents=True)
    (m / "results" / "info_model" / "qop_calibration.json").write_text('{"judge": "Qwen/Qwen3.5-4B"}')
    (m / "results" / "info_model" / "qop_min_conf").write_text("0.5")
    (drive / "state").mkdir(parents=True, exist_ok=True)
    (drive / "state" / "state.json").write_text('{"judge": "Qwen/Qwen3.5-4B", "judge_quant": ""}')
    env, repo = env_for(tmp_path, "j", drive)
    r = run(env, "knob", "JUDGE=Qwen/Qwen3.5-9B")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (m / "logs" / "info_model_done" / "qop_calibration").exists()
    assert not (m / "results" / "info_model" / "qop_calibration.json").exists()
    assert not (m / "results" / "info_model" / "qop_min_conf").exists()
    assert json.loads((drive / "state" / "state.json").read_text())["judge"] == "Qwen/Qwen3.5-9B"


def test_interrupt_kills_the_chain_before_releasing_the_lock(tmp_path):
    drive = tmp_path / "drive"
    env, repo = env_for(tmp_path, "int", drive, FAKE_MODE="hang")
    p = subprocess.Popen([sys.executable, str(SESSION), "run"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    child = repo / "fake_child.pid"
    t0 = time.time()
    while not child.exists() and time.time() - t0 < 60:
        time.sleep(0.2)
    assert child.exists(), "fake chain never reached rl_train"
    chain_pid = int((tmp_path / "local_int" / "chain.pid").read_text())
    sleeper = int(child.read_text())
    assert alive_group(chain_pid) and (drive / "state" / "LOCK.json").exists()
    # a second driver on the same VM refuses while the first one is alive (and does not touch its chain)
    env_b, _ = env_for(tmp_path, "int", drive, PALS_SESSION_ID="test-int-b", PALS_RUN_TOKEN="tb")
    r = run(env_b, "run")
    assert r.returncode != 0 and "another driver" in (r.stdout + r.stderr) and alive_group(chain_pid)
    rec = json.loads((tmp_path / "local_int" / "driver_exit.json").read_text())
    assert rec["release_ok"] is False and rec["token"] == "tb"          # cell 5 must not release the runtime
    p.send_signal(signal.SIGTERM)                 # what the notebook cell sends on an interrupt
    out, _ = p.communicate(timeout=150)
    assert p.returncode == 130, out
    assert not alive_group(chain_pid)
    with pytest.raises(OSError):
        os.kill(sleeper, 0)
    assert not (drive / "state" / "LOCK.json").exists()
    s = json.loads((drive / "state" / "ledger.json").read_text())["sessions"][0]
    assert s["end"] is not None and "interrupted" in s["end_reason"]
    assert any(st["step"] == "rl_train" and st["rc"] == "interrupted" for st in
               json.loads((drive / "state" / "ledger.json").read_text())["steps"])


def _chain_tree(tmp_path, max_steps_recorded):
    root = tmp_path / "tree"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "run_info_model.sh").write_text((ROOT / "scripts" / "run_info_model.sh").read_text())
    d = root / "logs" / "info_model_done"
    d.mkdir(parents=True)
    for m in ("preflight", "qop_calibration", "dpo_preflight"):
        (d / m).write_text("t")
    out = root / "results" / "info_model"
    (out / "dpo_noq").mkdir(parents=True)
    c = {"evidence": 0.9, "precision": 0.9, "recall": 0.5}
    (out / "qop_calibration.json").write_text(json.dumps({"judge": "J/x", "quant": "", "rules_version": 2,
                                                          "0.4": c, "0.5": c, "0.6": c}))
    (out / "dpo_noq" / "latest").write_text("ckpt_00700")
    (out / "dpo_noq" / "config.yaml").write_text(f"name: dpo_noq\nmax_steps: {max_steps_recorded}\n")
    return root


def run_chain_tree(root, **kw):
    env = dict(os.environ, TIER="dpo", JUDGE="J/x", DOWNLOAD_REPOS="", PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    env.pop("STEP_HOOK", None)
    env.update(kw)
    return subprocess.run(["bash", str(root / "scripts" / "run_info_model.sh")], cwd=root, env=env,
                          capture_output=True, text=True, timeout=120)


def test_chain_refuses_a_new_dpo_horizon_on_a_started_run(tmp_path):
    root = _chain_tree(tmp_path, -1)
    r = run_chain_tree(root, DPO_STEPS="1000")
    assert r.returncode == 17, r.stdout + r.stderr
    assert "collapses its LR" in r.stdout and "download_" not in r.stdout     # empty DOWNLOAD_REPOS: no downloads
    assert "dpo projection guard skipped" in r.stdout


def test_chain_recalibrates_when_the_judge_changed(tmp_path):
    root = _chain_tree(tmp_path, -1)
    stop = tmp_path / "stop_hook.sh"                 # refuse every step: nothing real (no model) is started
    stop.write_text("#!/bin/sh\nexit 11\n")
    stop.chmod(0o755)
    r = run_chain_tree(root, JUDGE="J/other", TIER="none", STEP_HOOK=str(stop))
    assert "recalibrating" in r.stdout and r.returncode == 11
    assert not (root / "logs" / "info_model_done" / "qop_calibration").exists()



def _start_hanging(tmp_path, name, drive, **kw):
    env, repo = env_for(tmp_path, name, drive, FAKE_MODE="hang", **kw)
    p = subprocess.Popen([sys.executable, str(SESSION), "run"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while not (repo / "fake_child.pid").exists() and time.time() - t0 < 60:
        time.sleep(0.2)
    assert (repo / "fake_child.pid").exists()
    return p, env, repo, int((tmp_path / f"local_{name}" / "chain.pid").read_text())


def test_double_signal_cannot_abort_finish(tmp_path):
    drive = tmp_path / "drive"
    p, env, repo, chain_pid = _start_hanging(tmp_path, "dbl", drive, PALS_RUN_TOKEN="t1")
    p.send_signal(signal.SIGINT)
    time.sleep(0.3)
    p.send_signal(signal.SIGTERM)                 # e.g. Jupyter signalling the group while cell 3 sends SIGTERM
    out, _ = p.communicate(timeout=150)
    assert p.returncode == 130, out
    assert "Traceback" not in out and not alive_group(chain_pid)
    assert not (drive / "state" / "LOCK.json").exists() and (drive / "state" / "STATUS.md").exists()
    s = json.loads((drive / "state" / "ledger.json").read_text())["sessions"][0]
    assert s["end"] is not None and "interrupted" in s["end_reason"]
    assert (drive / "mirror" / "logs" / "info_model_done" / "qop_calibration").exists()     # the final sync ran
    rec = json.loads((tmp_path / "local_dbl" / "driver_exit.json").read_text())
    assert rec == {**rec, "rc": 130, "release_ok": False, "token": "t1"}


def test_orphaned_chain_is_adopted(tmp_path):
    """Kernel restart: the driver dies, its chain (own session) keeps running. The next driver syncs it, stops it,
    accounts its time and resumes, instead of refusing (which let cell 5 release a runtime mid-step)."""
    drive = tmp_path / "drive"
    p, env, repo, chain_pid = _start_hanging(tmp_path, "orph", drive)
    p.kill()                                       # SIGKILL: no finish(), the chain is orphaned
    p.wait()
    assert alive_group(chain_pid)
    lk = json.loads((drive / "state" / "LOCK.json").read_text())         # the dead driver's lock, 10 min without heartbeat
    (drive / "state" / "LOCK.json").write_text(json.dumps({**lk, "heartbeat": time.time() - 600}))
    env2 = dict(env, PALS_SESSION_ID="test-orph-2", FAKE_MODE="guard", PALS_RUN_TOKEN="t2")
    r = run(env2, "run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "orphaned chain found" in r.stdout and not alive_group(chain_pid)
    led = json.loads((drive / "state" / "ledger.json").read_text())
    assert "orphaned chain adopted" in led["sessions"][0]["end_reason"]
    rec = json.loads((tmp_path / "local_orph" / "driver_exit.json").read_text())
    assert rec["rc"] == 0 and rec["release_ok"] is True and rec["token"] == "t2"


def test_rl_base_rerecorded_before_rl_checkpoints(tmp_path):
    """A DPO stage re-finished after a restore (new adapter sha) must not block an RL stage that has no checkpoint;
    once RL has checkpoints a different base is refused with its own exit code and headline."""
    drive = tmp_path / "drive"
    env, repo = env_for(tmp_path, "b1", drive)
    rl = repo / "results" / "info_model" / "rl_info"
    rl.mkdir(parents=True)
    (rl / "base_source.json").write_text(json.dumps({"dpo_adapter_sha256": "old", "dpo_ckpt": "ckpt_01439"}))
    r = run(env, "run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RL BASE MISMATCH" not in r.stdout and json.loads((rl / "base_source.json").read_text())["replaced"]
    # now RL has checkpoints: a different DPO base is refused
    env2, repo2 = env_for(tmp_path, "b2", drive)
    m = drive / "mirror"
    (m / "logs" / "info_model_done" / "gen_info_model").unlink()
    (m / "results" / "info_model" / "rl_info" / "base_source.json").write_text(
        json.dumps({"dpo_adapter_sha256": "different", "dpo_ckpt": "ckpt_00100"}))
    r = run(env2, "run")
    assert "RL BASE MISMATCH" in r.stdout and "chain exit 18" in r.stdout
    assert "RL BASE MISMATCH" in (drive / "state" / "STATUS.md").read_text()



def test_live_driver_with_stale_drive_heartbeat_is_not_adopted(tmp_path):
    """Liveness on the same VM is local (driver.pid + cmdline): a Drive stall (stale heartbeat) must not make a
    second Run-all adopt and kill a live driver's chain or take its lock."""
    drive = tmp_path / "drive"
    p, env, repo, chain_pid = _start_hanging(tmp_path, "live", drive)
    try:
        lk = json.loads((drive / "state" / "LOCK.json").read_text())
        (drive / "state" / "LOCK.json").write_text(json.dumps({**lk, "heartbeat": time.time() - 3600}))   # Drive "stalled"
        env2 = dict(env, PALS_SESSION_ID="test-live-2", PALS_RUN_TOKEN="t2")
        r = run(env2, "run")
        assert r.returncode != 0 and "another driver (pid" in (r.stdout + r.stderr)
        assert alive_group(chain_pid) and json.loads((drive / "state" / "LOCK.json").read_text())["session"] == "test-live"
        rec = json.loads((tmp_path / "local_live" / "driver_exit.json").read_text())
        assert rec["release_ok"] is False and rec["token"] == "t2"
    finally:
        p.send_signal(signal.SIGTERM)
        p.communicate(timeout=150)
    assert not alive_group(chain_pid)


def test_driver_survives_a_closed_output_pipe(tmp_path):
    """Kernel restart = the reader of the driver's stdout disappears. The driver and the chain must keep going,
    and finish() must complete (lock released, ledger closed, exit record written)."""
    drive = tmp_path / "drive"
    p, env, repo, chain_pid = _start_hanging(tmp_path, "pipe", drive)
    p.stdout.close()                                  # the notebook kernel is gone
    time.sleep(1.5)                                   # the driver keeps echoing chain lines into the dead pipe
    assert p.poll() is None and alive_group(chain_pid)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=150)
    assert p.returncode == 130
    assert not alive_group(chain_pid) and not (drive / "state" / "LOCK.json").exists()
    s = json.loads((drive / "state" / "ledger.json").read_text())["sessions"][0]
    assert s["end"] is not None and "interrupted" in s["end_reason"]
    out = (tmp_path / "local_pipe" / "driver.out").read_text()
    assert "finishing:" in out and "closed. STATUS" in out


def test_closed_pipe_from_the_start_runs_to_completion(tmp_path):
    drive = tmp_path / "drive"
    env, repo = env_for(tmp_path, "pipe2", drive, PALS_RUN_TOKEN="tp")
    p = subprocess.Popen([sys.executable, str(SESSION), "run"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    p.stdout.close()
    p.wait(timeout=150)
    assert p.returncode == 0
    assert "info_model chain end" in (repo / "logs" / "info_model_chain.log").read_text()
    rec = json.loads((tmp_path / "local_pipe2" / "driver_exit.json").read_text())
    assert rec["rc"] == 0 and rec["release_ok"] is True


def test_release_ok_when_nothing_runs(tmp_path):
    """Budget exhausted at start (also setup failure, lock on another VM): no chain, not interrupted -> release."""
    drive = tmp_path / "drive"
    (drive / "state").mkdir(parents=True)
    t = time.time()
    (drive / "state" / "ledger.json").write_text(json.dumps({"version": 1, "budget_h": 50, "steps": [], "sessions": [
        {"id": "old", "gpu": "x", "vram_gib": 40, "start": t - 50 * 3600, "last": t - 60, "end": t - 60,
         "pad_h": 0.0}]}))
    env, repo = env_for(tmp_path, "bud", drive, PALS_RUN_TOKEN="tb")
    r = run(env, "run")
    assert r.returncode == 0 and "budget exhausted" in r.stdout
    rec = json.loads((tmp_path / "local_bud" / "driver_exit.json").read_text())
    assert rec["release_ok"] is True and rec["token"] == "tb"
    # lock held by a live session on another VM: refused, nothing runs here -> release
    (drive / "state" / "LOCK.json").write_text(json.dumps({"session": "elsewhere", "heartbeat": time.time(), "vm": "other"}))
    env2, _ = env_for(tmp_path, "lock", drive, PALS_RUN_TOKEN="tl")
    r = run(env2, "run")
    assert r.returncode != 0
    rec = json.loads((tmp_path / "local_lock" / "driver_exit.json").read_text())
    assert rec["release_ok"] is True and rec["token"] == "tl"


def test_chain_recalibrates_when_the_claude_prompt_or_effort_changed(tmp_path):
    from pals.qop import CLAUDE_PROMPT_VERSION
    root = _chain_tree(tmp_path, -1)
    stop = tmp_path / "stop_hook.sh"
    stop.write_text("#!/bin/sh\nexit 11\n")
    stop.chmod(0o755)
    cal = root / "results" / "info_model" / "qop_calibration.json"
    c = {"evidence": 0.9, "precision": 0.9, "recall": 0.5}
    base = {"judge": "claude:claude-sonnet-5-5", "quant": "", "transport": "cli", "rules_version": 2,
            "effort": "medium", "prompt_version": CLAUDE_PROMPT_VERSION, "0.4": c, "0.5": c, "0.6": c}
    cal.write_text(json.dumps(base))
    r = run_chain_tree(root, JUDGE="claude", TIER="none", STEP_HOOK=str(stop), PALS_JUDGE_TRANSPORT="cli")
    assert "recalibrating" not in r.stdout, r.stdout                     # identical identity: kept
    for change in ({"prompt_version": "2-000000000000"}, {"effort": "low"}, {"transport": "api"}):
        (root / "logs" / "info_model_done" / "qop_calibration").write_text("t")
        cal.write_text(json.dumps({**base, **change}))
        r = run_chain_tree(root, JUDGE="claude", TIER="none", STEP_HOOK=str(stop), PALS_JUDGE_TRANSPORT="cli")
        assert "recalibrating" in r.stdout, (change, r.stdout)

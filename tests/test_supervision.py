"""The Drive file protocol between the Colab driver and the laptop supervisor (scripts/colab/supervision.py):
nonces, the command whitelist, done markers, duplicates, unknown / malformed commands ignored and logged; and, end to
end through session.py, a decision wait answered by resume, a stop at the next step boundary, a skip of an optional
step, and a rejected (non-whitelisted) knob."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "colab"))
import supervision as SV  # noqa: E402


def events(drive):
    return [json.loads(l) for l in (drive / "state" / "events.jsonl").read_text().splitlines()]


def test_commands_applied_once_with_done_markers(tmp_path):
    seen = []

    def apply(c):
        seen.append(c["cmd"])
        return (c["cmd"] != "knob" or c["name"] == "RL_STEPS"), "applied"

    SV.write_command(tmp_path, "knob", "n-000001", name="RL_STEPS", value="200", reason="guard")
    SV.write_command(tmp_path, "knob", "n-000002", name="lr", value="1e-3")
    SV.write_command(tmp_path, "resume", "n-000003")
    res = SV.process(tmp_path, apply, "s1", "test")
    assert [r["ok"] for r in res] == [True, False, True] and seen == ["knob", "knob", "resume"]
    assert not SV.pending_commands(tmp_path)                                   # command files consumed
    done = {p.name for p in (tmp_path / "commands" / "done").iterdir()}
    assert done == {"n-000001.json", "n-000002.json", "n-000003.json"}
    # the same nonce again: not applied, answered as a duplicate
    SV.write_command(tmp_path, "resume", "n-000003")
    res = SV.process(tmp_path, apply, "s1")
    assert res[0]["ok"] is False and "duplicate" in res[0]["message"] and seen.count("resume") == 1
    assert [e["kind"] for e in events(tmp_path)].count("command") == 4


def test_unknown_and_malformed_commands_are_ignored_and_logged(tmp_path):
    applied = []
    d = tmp_path / "commands"
    d.mkdir()
    (d / "a.json").write_text(json.dumps({"nonce": "zz-000001", "cmd": "rm -rf"}))
    (d / "b.json").write_text("{not json")
    (d / "c.json").write_text(json.dumps({"cmd": "stop"}))                      # no nonce
    (d / "d.json").write_text(json.dumps({"nonce": "zz-000002", "cmd": "skip"}))  # skip without a step
    old = time.time() - 600                                                    # (not a file still syncing)
    os.utime(d / "b.json", (old, old))
    res = SV.process(tmp_path, lambda c: applied.append(c) or (True, ""), "s")
    assert applied == [] and all(r["ok"] is False for r in res) and len(res) == 4
    msgs = " | ".join(r["message"] for r in res)
    assert "unknown command" in msgs and "unreadable" in msgs and "nonce" in msgs and "skip needs" in msgs
    assert len(list((d / "done").iterdir())) == 4 and not SV.pending_commands(tmp_path)


def test_apply_errors_do_not_escape(tmp_path):
    SV.write_command(tmp_path, "stop", "n-000009")
    res = SV.process(tmp_path, lambda c: 1 / 0, "s")
    assert res[0]["ok"] is False and "ZeroDivisionError" in res[0]["message"]


# ---------------------------------------------------------------- end to end through session.py
SESSION = ROOT / "scripts" / "colab" / "session.py"
FAKE = ROOT / "tests" / "fixtures" / "fake_chain.sh"


def env_for(tmp, name, drive, **kw):
    repo = tmp / f"repo_{name}"
    repo.mkdir(exist_ok=True)
    e = dict(os.environ, REPO=str(repo), PALS_MIRROR="local:" + str(drive), COLAB_LOCAL=str(tmp / f"local_{name}"),
             FAKE_GPU="A100:40960", SKIP_SETUP="1", CHAIN_SCRIPT=str(FAKE), SUPERVISE="0",
             PALS_SESSION_ID=f"sup-{name}", SUPERVISOR_WAIT_MIN="0", SUPERVISOR_POLL_S="0.2")
    e.update(kw)
    return e, repo


def test_decision_wait_resume_and_rejected_knob(tmp_path):
    """FAKE_MODE=fail: rl_train fails with an unclassified error -> the driver waits for a decision; the supervisor
    sets an allowed knob, tries a forbidden one, and resumes; the fake chain then succeeds."""
    drive = tmp_path / "drive"
    env, repo = env_for(tmp_path, "w", drive, FAKE_MODE="fail_once", SUPERVISOR_WAIT_MIN="1")

    def supervisor():
        t0 = time.time()
        while time.time() - t0 < 60:
            if (drive / "state" / "events.jsonl").exists() and any(e["kind"] == "decision_needed" for e in events(drive)):
                SV.write_command(drive, "knob", "sup-k-01", name="RL_SET", value="kl_beta=0", reason="nope")
                SV.write_command(drive, "knob", "sup-k-02", name="RL_STEPS", value="200", reason="fit")
                time.sleep(0.3)
                SV.write_command(drive, "resume", "sup-r-01", reason="transient")
                return
            time.sleep(0.2)

    th = threading.Thread(target=supervisor)
    th.start()
    r = subprocess.run([sys.executable, str(SESSION), "run"], env=env, capture_output=True, text=True, timeout=180)
    th.join()
    assert r.returncode == 0, r.stdout + r.stderr
    done = {p.stem: json.loads(p.read_text()) for p in (drive / "commands" / "done").glob("*.json")}
    assert done["sup-k-01"]["ok"] is False and "rejected" in done["sup-k-01"]["message"]
    assert done["sup-k-02"]["ok"] is True and done["sup-r-01"]["ok"] is True
    assert json.loads((drive / "state" / "knobs.json").read_text())["overrides"]["RL_STEPS"]["value"] == "200"
    kinds = [e["kind"] for e in events(drive)]
    assert "decision_needed" in kinds and kinds.count("chain_exit") >= 2 and kinds[-1] == "session_end"
    assert "step_end" in kinds and "rl_train exit=0" in (repo / "logs" / "info_model_chain.log").read_text()


def test_stop_at_step_boundary_and_skip_rules(tmp_path):
    drive = tmp_path / "drive"
    env, repo = env_for(tmp_path, "s", drive)
    SV.write_command(drive, "skip", "sup-s-01", step="qop_calibration")       # mandatory: refused
    SV.write_command(drive, "skip", "sup-s-02", step="lmeval_info_model")     # optional: allowed
    SV.write_command(drive, "stop", "sup-x-01", reason="user asked to pause")
    r = subprocess.run([sys.executable, str(SESSION), "run"], env=env, capture_output=True, text=True, timeout=180)
    done = {p.stem: json.loads(p.read_text()) for p in (drive / "commands" / "done").glob("*.json")}
    assert done["sup-s-01"]["ok"] is False and "mandatory" in done["sup-s-01"]["message"]
    assert done["sup-s-02"]["ok"] is True and "skipped_by=supervisor" in \
        (repo / "logs" / "info_model_done" / "lmeval_info_model").read_text()
    assert done["sup-x-01"]["ok"] is True
    log = (repo / "logs" / "info_model_chain.log").read_text()
    assert "stop (supervisor command" in log and "qop_calibration start" not in log    # stopped at the first boundary
    st = json.loads((drive / "state" / "ledger.json").read_text())["sessions"][0]
    assert st["end"] is not None


def test_unreadable_fresh_file_left_for_next_poll(tmp_path):
    d = tmp_path / "commands"
    d.mkdir()
    (d / "half.json").write_text('{"nonce": "x-0000')                       # still syncing
    assert SV.process(tmp_path, lambda c: (True, "")) == [] and (d / "half.json").exists()
    old = time.time() - 600
    os.utime(d / "half.json", (old, old))
    res = SV.process(tmp_path, lambda c: (True, ""))
    assert res and res[0]["ok"] is False and not (d / "half.json").exists()


def test_deferred_commands_stay_pending(tmp_path):
    SV.write_command(tmp_path, "knob", "d-000001", name="JUDGE", value="Qwen/Qwen3.5-9B")
    SV.write_command(tmp_path, "knob", "d-000002", name="RL_STEPS", value="200")
    applied = []
    SV.process(tmp_path, lambda c: applied.append(c["name"]) or (True, ""),
               defer=lambda c: c.get("name") in ("JUDGE", "MIN_CONF"))
    assert applied == ["RL_STEPS"] and [p.name for p in SV.pending_commands(tmp_path)] == ["d-000001.json"]
    SV.process(tmp_path, lambda c: (True, ""), defer=lambda c: c.get("name") == "JUDGE")    # seen again: no new event
    deferred = [e for e in events(tmp_path) if e["kind"] == "command_deferred"]
    assert len(deferred) == 1 and deferred[0]["nonce"] == "d-000001" and deferred[0]["name"] == "JUDGE"


def _session(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("COLAB_LOCAL", str(tmp_path / "local"))
    monkeypatch.setenv("PALS_MIRROR", "local:" + str(tmp_path / "drive"))
    monkeypatch.setenv("REPO", str(tmp_path / "repo"))
    import session as S
    return importlib.reload(S)


def test_reward_knobs_refused_at_a_step_boundary_and_skip_pairs(tmp_path, monkeypatch):
    S = _session(tmp_path, monkeypatch)
    flags = {}
    ok, msg = S.apply_command({"cmd": "knob", "name": "MIN_CONF", "value": "0.4"}, flags, at_step="rl_train")
    assert not ok and "chain exit" in msg
    ok, msg = S.apply_command({"cmd": "skip", "step": "gen_base_rl"}, flags)
    assert ok and set(flags["skipped"]) == {"gen_base_rl", "score_base_rl"}
    ok, _ = S.apply_command({"cmd": "skip", "step": "h3_info_model"}, flags)
    assert ok and {"h3_info_model", "h3a_info_model"} <= set(flags["skipped"])
    assert (tmp_path / "repo" / "logs" / "info_model_done" / "score_base_rl").exists()


def test_judge_health_record_scope(tmp_path, monkeypatch):
    S = _session(tmp_path, monkeypatch)
    h = tmp_path / "repo" / "results" / "info_model" / "judge_log" / "health.json"
    hm = tmp_path / "drive" / "mirror" / "results" / "info_model" / "judge_log" / "health.json"
    for f in (h, hm):
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps({"unavailable_since": 1000.0, "last_ok": None, "last_error": "429"}))
    assert S.judge_unhealthy("rl_train", now=5000.0, session_start=0.0)              # this session's outage
    assert S.judge_unhealthy("rl_train", now=5000.0, session_start=2000.0) is None   # an earlier session's record
    assert S.judge_unhealthy("gen_info_model", now=5000.0) is None                   # not a judge step
    ok, _ = S.apply_command({"cmd": "resume"}, {})
    assert ok and not h.exists() and not hm.exists()                                 # cleared locally AND on Drive

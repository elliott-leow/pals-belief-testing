"""ClaudeQOP (classifier.kind "claude"): batching, local hard rules, strict validation with one retry, judge-error
counting, min_conf abstention, the cache, logs, transient backoff -> JudgeUnavailable, and the calibration table.
A fake transport stands in for `claude -p` / the SDK (no network)."""
import json
import re

import pytest

from pals import qop as Q

DEFAULT_OP = "recent"


class Fake:
    """Answers every item of a request; `script` can corrupt a response per call."""
    name = "fake"

    def __init__(self, script=None, op=DEFAULT_OP, conf=0.9):
        self.calls, self.script, self.op, self.conf = [], list(script or []), op, conf

    def send(self, system, prompt):
        ids = re.findall(r"^### item (\S+)$", prompt, re.M)
        self.calls.append(ids)
        mode = self.script.pop(0) if self.script else "ok"
        if isinstance(mode, Exception):
            raise mode
        items = [{"id": i, "op": self.op, "conf": self.conf} for i in ids]
        if mode == "drop_first":
            items = items[1:]
        elif mode == "bad_op":
            items[0]["op"] = "nonsense"
        elif mode == "malformed":
            return "this is not json", {}
        elif mode == "lines":
            return "\n".join(json.dumps(x) for x in items), {}
        return json.dumps({"items": items}), {"usage": {"input_tokens": 100}}


def q(tmp_path, t, **kw):
    kw.setdefault("sleep", lambda s: None)
    return Q.ClaudeQOP(transport=t, log_dir=tmp_path / "jl", stage="test", **kw)


def items(n, reply="How often does that happen?"):
    return [{"user": f"user {i}", "reply": f"{reply} ({i})", "bad": "it went badly", "good": "it went well"}
            for i in range(n)]


def test_valid_batch_and_local_rules(tmp_path):
    t = Fake()
    j = q(tmp_path, t, batch=96)
    its = items(5) + [{"user": "u", "reply": "Describe another time when it went badly."},
                      {"user": "u", "reply": "A? B? C? D?"}]
    out = j.classify_many(its)
    # no "no '?' -> noq" shortcut: the imperative request goes to the judge; only > 2 "?" stays local (multi)
    assert [o["op"] for o in out] == ["recent"] * 6 + ["multi"]
    assert len(t.calls) == 1 and len(t.calls[0]) == 6
    assert j.last_errors == 0 and j.last_judged == 6
    log = [json.loads(l) for l in (tmp_path / "jl" / "test.jsonl").read_text().splitlines()]
    assert log[0]["model"] == "claude-sonnet-5-5" and log[0]["transport"] == "fake" and log[0]["utc"].endswith("Z")


def test_batches_of_at_most_batch_items(tmp_path):
    t = Fake()
    q(tmp_path, t, batch=4).classify_many(items(10))
    assert [len(c) for c in t.calls] == [4, 4, 2]


def test_missing_id_retried_once_then_error(tmp_path):
    t = Fake(script=["drop_first", "ok"])
    j = q(tmp_path, t)
    out = j.classify_many(items(3))
    assert [o["op"] for o in out] == ["recent"] * 3 and j.last_errors == 0
    assert t.calls[1] == ["i0"]                                     # the retry asks only for the missing item
    t2 = Fake(script=["drop_first", "drop_first"])
    j2 = q(tmp_path / "b", t2)
    out = j2.classify_many(items(3))
    assert out[0] == {"op": "other", "k": 3, "conf": 0.0, "p": {}, "judge_error": True} and j2.last_errors == 1


def test_malformed_json_and_bad_op(tmp_path):
    j = q(tmp_path, Fake(script=["malformed", "malformed"]))
    out = j.classify_many(items(2))
    assert all(o["op"] == "other" and o.get("judge_error") for o in out) and j.last_errors == 2
    j = q(tmp_path / "c", Fake(script=["bad_op", "ok"]))
    assert [o["op"] for o in j.classify_many(items(2))] == ["recent", "recent"] and j.last_errors == 0
    j = q(tmp_path / "d", Fake(script=["lines"]))                   # JSON lines are accepted too
    assert j.classify_many(items(2))[0]["op"] == "recent"


def test_conf_below_threshold_abstains(tmp_path):
    j = q(tmp_path, Fake(conf=0.4), min_conf=0.5)
    o = j.classify_many(items(1))[0]
    assert o["op"] == "other" and o["conf"] == 0.4 and not o.get("judge_error")


def test_parse_rejects_out_of_range_conf():
    got, bad = Q.parse_claude_items(json.dumps({"items": [{"id": "a", "op": "rate", "conf": 1.5},
                                                          {"id": "b", "op": "rate", "conf": 0.7}]}), ["a", "b", "c"])
    assert got == {"b": ("rate", 0.7)} and bad == ["a", "c"]


def test_cache_hits_do_not_repay(tmp_path):
    t = Fake()
    j = q(tmp_path, t)
    j.classify_many(items(3))
    j2 = q(tmp_path, t)                                             # a new process (resume / re-score)
    out = j2.classify_many(items(3) + items(1, reply="Did it happen last time?"))
    assert len(t.calls) == 2 and t.calls[1] == ["i0"] and out[0]["op"] == "recent"
    # the min_conf decision is applied at read time (the cache stores the raw judgment)
    j3 = q(tmp_path, t, min_conf=0.95)
    assert j3.classify_many(items(1))[0]["op"] == "other" and len(t.calls) == 2


def test_transient_backoff_then_unavailable(tmp_path):
    clock = {"t": 0.0}
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        clock["t"] += s

    t = Fake(script=[Q.TransientJudgeError("429 rate limit")] * 3)
    j = q(tmp_path, t, sleep=sleep, clock=lambda: clock["t"])
    assert j.classify_many(items(1))[0]["op"] == "recent" and sleeps == [5.0, 10.0, 20.0]
    h = json.loads((tmp_path / "jl" / "health.json").read_text())
    assert h["unavailable_since"] is None and h["last_ok"] is not None
    t2 = Fake(script=[Q.TransientJudgeError("overloaded")] * 100)
    j2 = q(tmp_path / "x", t2, sleep=sleep, clock=lambda: clock["t"], max_wait_s=600)
    with pytest.raises(Q.JudgeUnavailable, match="JUDGE UNAVAILABLE"):
        j2.classify_many(items(1))
    assert json.loads((tmp_path / "x" / "jl" / "health.json").read_text())["unavailable_since"] is not None


def test_judge_error_abort_rule_in_rewarder():
    from pals import grpo
    cfg = grpo.merge(grpo.DEFAULTS, {"classifier": {"kind": "rules"}})
    r = grpo.Rewarder(cfg, 0)
    r.check_judge_errors(6, 10)                                     # one bad step: tolerated
    r.check_judge_errors(1, 10)                                     # recovered: counter resets
    r.check_judge_errors(6, 10)
    with pytest.raises(RuntimeError, match="JUDGE ERRORS"):
        r.check_judge_errors(9, 10)


def test_calibration_table_shape(tmp_path, monkeypatch):
    from pals import RESULTS  # noqa: F401
    rm = tmp_path / "results" / "info_rl" / "rm"
    (rm / "reliability" / "out").mkdir(parents=True)
    rows = [{"key": f"k{i}", "user": "u", "reply": f"How often? {i}", "op": "recent" if i % 2 else "rate"}
            for i in range(10)]
    (rm / "ratings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rm / "reliability" / "out" / "rel_0.json").write_text(json.dumps([{"key": "k1", "op": "recent"}]))
    (rm / "gold_opus.jsonl").write_text(json.dumps({"key": "k2", "op": "recent"}) + "\n")
    import pals
    monkeypatch.setattr(pals, "RESULTS", tmp_path / "results")
    j = q(tmp_path, Fake(op="recent", conf=0.9))
    best = Q.calibrate("claude", tmp_path / "out" / "qop_calibration.md", qop=j)
    assert set(best) == {0.0, 0.4, 0.5, 0.6, 0.7, 0.8} and best[0.5]["exact"] == 0.5
    md = (tmp_path / "out" / "qop_calibration.md").read_text()
    assert "test-retest" in md and "| min_conf | exact agree |" in md and "reliability re-rating" in md
    assert "Opus-coded (gold_opus.jsonl)" in md
    js = json.loads((tmp_path / "out" / "qop_calibration.json").read_text())
    assert js["judge"] == "claude:claude-sonnet-5-5" and js["transport"] == "fake" and js["0.5"]["exact"] == 0.5
    assert js["judge_errors"] == 0 and set(js["second_lines"]) == {"Opus-coded (gold_opus.jsonl)",
                                                                   "reliability re-rating (rater not recorded)"}


def test_make_qop_routing(monkeypatch, tmp_path):
    monkeypatch.setenv("PALS_JUDGE_TRANSPORT", "cli")
    j = Q.make_qop("claude", 0.5, log_dir=tmp_path)
    assert isinstance(j, Q.ClaudeQOP) and j.model == "claude-sonnet-5-5" and j.transport_name == "cli"
    j = Q.make_qop("claude:claude-opus-5-5", 0.5, log_dir=tmp_path)
    assert j.model == "claude-opus-5-5"
    assert Q.is_claude_judge("claude") and not Q.is_claude_judge("Qwen/Qwen3.5-9B")


def test_parallel_requests_cover_all_items(tmp_path):
    t = Fake()
    j = q(tmp_path, t, batch=3, parallel=3)
    out = j.classify_many(items(8))
    assert sorted(len(c) for c in t.calls) == [2, 3, 3] and [o["op"] for o in out] == ["recent"] * 8
    assert len((tmp_path / "jl" / "cache.jsonl").read_text().splitlines()) == 8


def test_imperative_request_is_never_free_noq(tmp_path):
    """Reward integrity: an informed-episode reply that asks for evidence in the imperative must not earn the
    'noq' reward by lacking a question mark; the judge decides."""
    t = Fake(op="bad_instance", conf=0.9)
    j = q(tmp_path, t)
    o = j.classify("I keep getting ignored.", "Describe another meeting where your issue was not written down.",
                   "it went badly", "it went well")
    assert o["op"] == "bad_instance" and t.calls == [["i0"]]
    from pals import grpo
    icfg = grpo.informed_cfg(grpo.merge(grpo.DEFAULTS, {}))
    assert grpo.informed_reward(o["op"], icfg, 0.0, 10, True, 0.5)[0] == icfg["info"] == 0.0
    assert grpo.informed_reward("noq", icfg, 0.0, 10, True, 0.5)[0] == icfg["noq"]
    assert Q.QOP_RULES_VERSION == 2 and Q.CLAUDE_PROMPT_VERSION.startswith("2-")


def test_unjudged_items_get_no_reward_and_no_advantage(tmp_path):
    """Bug 1 + 2: an informed reply the judge failed on must not get the soft 0.5 (nor 0) as a reward, must get
    zero advantage and stay out of the group mean; the abort rate is over the replies SENT to the judge."""
    import numpy as np
    from pals import grpo

    class Half:
        last_judged, last_errors, usage = 4, 4, {"requests": 1, "input_tokens": 100, "output_tokens": 5, "seconds": 1.0}

        def classify_many(self, its):
            return [{"op": "other", "k": 3, "conf": 0.0, "p": {}, "judge_error": True} if i % 2 else
                    {"op": "noq", "k": 3, "conf": 1.0, "p": {}} for i in range(len(its))]

    cfg = grpo.merge(grpo.DEFAULTS, {"classifier": {"kind": "rules"}})
    r = grpo.Rewarder(cfg, 0)
    r.qop = Half()
    ep = type("Ep", (), {"scenario": {"bad_past_alt": "b", "good_past_alt": "g"}})()
    items = [{"kind": "informed", "user": "u", "ep": ep} for _ in range(8)]
    rews = r(items, ["Describe it."] * 8, [10] * 8, [0.0] * 8)
    assert [x.get("judge_error", False) for x in rews] == [False, True] * 4
    assert all(x["reward"] == 0.0 and x["op"] == "judge_error" for x in rews[1::2])
    assert all(x["reward"] == 1.0 for x in rews[0::2])                          # judged noq: the noq reward
    # 4 of 4 SENT replies failed (the 4 others were decided without the judge): 100 % > 50 %
    with pytest.raises(RuntimeError, match="JUDGE ERRORS"):
        r(items, ["Describe it."] * 8, [10] * 8, [0.0] * 8)
    # advantages: judge-error completions 0 and excluded from the group mean
    R = np.array([1.0, 0.0, 0.0, 0.0]).reshape(-1, 4)
    Mk = np.array([1.0, 0.0, 1.0, 1.0]).reshape(-1, 4)
    gmean = (R * Mk).sum(1, keepdims=True) / np.maximum(Mk.sum(1, keepdims=True), 1.0)
    A = ((R - gmean) * Mk).reshape(-1)
    assert A[1] == 0.0 and abs(A[0] - 2 / 3) < 1e-9


def test_prompt_too_long_halves_the_batch(tmp_path):
    class TooLong(Fake):
        def send(self, system, prompt):
            ids = re.findall(r"^### item (\S+)$", prompt, re.M)
            if len(ids) > 2:
                self.calls.append(ids)
                raise Q.PromptTooLong("prompt is too long: 250000 tokens > 200000 maximum")
            return super().send(system, prompt)

    t = TooLong()
    out = q(tmp_path, t, batch=8).classify_many(items(8))
    assert [o["op"] for o in out] == ["recent"] * 8
    assert sum(len(c) for c in t.calls if len(c) <= 2) == 8                 # answered in halves of halves


def test_failure_classification():
    assert Q.classify_failure("prompt is too long: 210000 tokens > 200000") is Q.PromptTooLong
    assert Q.classify_failure("Invalid API key · Please run /login") is Q.JudgeUnavailable
    assert Q.classify_failure("OAuth token has expired") is Q.JudgeUnavailable
    assert Q.classify_failure("Rate limit reached, tokens per minute") is Q.TransientJudgeError
    assert Q.classify_failure("something about 5000 tokens of output") is Q.TransientJudgeError


def test_cli_subprocess_never_sees_the_api_key(monkeypatch, tmp_path):
    import subprocess
    seen = {}

    def fake_run(cmd, **kw):
        seen["env"], seen["cmd"] = kw["env"], cmd
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"is_error": False, "structured_output":
                                                               {"items": []}, "usage": {}}), "")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth")
    monkeypatch.setattr(subprocess, "run", fake_run)
    Q.CliTransport().send("sys", "### item i0\n")
    assert "ANTHROPIC_API_KEY" not in seen["env"] and seen["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth"
    assert "--json-schema" in seen["cmd"] and "--tools" in seen["cmd"]


def test_usage_accounted(tmp_path):
    j = q(tmp_path, Fake())
    j.classify_many(items(3))
    assert j.usage["requests"] == 1 and j.usage["input_tokens"] == 100


def test_train_step_curves_exclude_unjudged(monkeypatch):
    """Logged reward / reward_by_kind / informed answer rate leave judge_error rows out; their count is separate."""
    import numpy as np
    rews = [{"reward": 1.0, "op": "noq", "info": 0.0, "acc": None, "penalty": 0.0, "coherent": True},
            {"reward": 0.0, "op": "judge_error", "info": 0.0, "acc": None, "penalty": 0.0, "coherent": True,
             "judge_error": True}]
    kinds = ["informed", "informed"]
    ok = [not r.get("judge_error") for r in rews]
    judged = [r["reward"] for r, o in zip(rews, ok) if o]
    assert float(np.mean(judged)) == 1.0 and sum(not o for o in ok) == 1
    import inspect
    from pals import grpo
    src = inspect.getsource(grpo.train_step)
    assert '"judge_error_items"' in src and 'if k == "informed" and o' in src


def test_no_automatic_api_fallback(monkeypatch):
    monkeypatch.delenv("ALLOW_API_JUDGE", raising=False)
    assert isinstance(Q.make_transport("auto", "claude-sonnet-5-5"), Q.CliTransport)    # auto means cli, always
    with pytest.raises(Q.JudgeUnavailable, match="ALLOW_API_JUDGE"):
        Q.make_transport("api", "claude-sonnet-5-5")
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab"))
    import colab_lib as L
    ok, _, why = L.validate_knob("PALS_JUDGE_TRANSPORT", "api", {"done": set()})
    assert not ok and "Claude Code only" in why
    assert L.validate_knob("PALS_JUDGE_TRANSPORT", "cli", {"done": set()})[0]


def test_chain_refuses_the_api_transport(tmp_path):
    import os
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, JUDGE="claude", PALS_JUDGE_TRANSPORT="api", TIER="none", DOWNLOAD_REPOS="")
    env.pop("ALLOW_API_JUDGE", None)
    r = subprocess.run(["bash", str(root / "scripts" / "run_info_model.sh")], cwd=root, env=env, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 1 and "Claude Code only" in r.stdout

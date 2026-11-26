"""The Colab hand-off of the section-22 run (docs/COLAB_HANDOFF.md): snapshots, continuing a run, the pinned split."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/prelim"))


def _driver(tmp_path, monkeypatch, files=("a.txt",)):
    spec = importlib.util.spec_from_file_location("policy_wm_colab", ROOT / "scripts/colab_belief/policy_wm_colab.py")
    C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
    P = tmp_path / "pals"; P.mkdir()
    for f in files:
        (P / f).write_text("content of " + f)
    man = {"created_utc": "t", "model": "org/Model-7B", "model_revision": "abc", "passes": 6,
           "files": {f: hashlib.sha256((P / f).read_bytes()).hexdigest() for f in files}}
    (P / "POLICY_WM_BUNDLE.json").write_text(json.dumps(man))
    for k, v in {"P": P, "MANIFEST": P / "POLICY_WM_BUNDLE.json", "LOG": P / "policy_wm_run.log", "OUT": tmp_path / "out", "UPLOADS": tmp_path}.items():
        monkeypatch.setattr(C, k, v)
    return C, P


def test_verify_names_changed_and_missing_files(tmp_path, monkeypatch):
    C, P = _driver(tmp_path, monkeypatch, files=("a.txt", "b.txt"))
    assert C.verify() == []
    (P / "a.txt").write_text("changed"); (P / "b.txt").unlink()
    assert sorted(C.verify()) == ["a.txt", "b.txt"]


def test_snapshot_round_trip_continues_a_run(tmp_path, monkeypatch):
    C, P = _driver(tmp_path, monkeypatch)
    d = C.run_dir(); assert d.name == "Model-7B"
    (d / "v71_text" / "dpo_W").mkdir(parents=True); (d / "v71_text_limit3" / "dpo_W_anchor").mkdir(parents=True)
    (d / "facts.json").write_text("{}"); (d / "v71_text" / "preview.json").write_text("{}"); (d / "v71_text" / "dpo_W" / "result.json").write_text("{}")
    (d / "v71_text_limit3" / "dpo_W_anchor" / "result.json").write_text("{}"); (d / "v71_text" / "readout_base.part.json").write_text("{}")
    C.LOG.write_text("\nSTART one\nep 25/100\nEXIT 1\n\nSTART two\nep 50/100\n")
    assert C.done_steps() == ["facts.json", "v71_text/dpo_W/result.json", "v71_text/preview.json"]          # smoke outputs are not steps
    assert C.last_exit() is None and C.progress() == "ep 50/100"                                           # only the latest start counts
    snap = C.pack("snapshot"); meta = C.read_meta(snap)
    assert meta["bundle_id"] == C.bundle_id() and len(meta["done"]) == 3 and "03steps" in snap.name
    assert "data/belief/private/v71/exp_policy_wm/Model-7B/v71_text/readout_base.part.json" in meta["files"] and "policy_wm_run.log" in meta["files"]
    # a new session: the bundle is unpacked again, the snapshot is uploaded next to it
    import shutil
    shutil.rmtree(P / "data"); C.LOG.unlink(); (tmp_path / snap.name).write_bytes(snap.read_bytes())
    assert C.restore(tmp_path) == snap.name and len(C.done_steps()) == 3 and C.LOG.exists()
    # the laptop checks a download and unpacks it apart from everything else
    C.unpack([snap])
    assert (P / "data/belief/private/v71/gpu_results" / snap.name.replace(".tar.gz", "") / "SNAPSHOT.json").exists()


def test_snapshot_of_another_bundle_is_refused(tmp_path, monkeypatch):
    C, P = _driver(tmp_path, monkeypatch)
    C.run_dir().mkdir(parents=True); (C.run_dir() / "facts.json").write_text("{}"); snap = C.pack("snapshot")
    (tmp_path / snap.name).write_bytes(snap.read_bytes())
    m = json.loads(C.MANIFEST.read_text()); m["created_utc"] = "another bundle"; C.MANIFEST.write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="another bundle"):
        C.restore(tmp_path)


def test_last_exit_reads_the_latest_start(tmp_path, monkeypatch):
    C, _ = _driver(tmp_path, monkeypatch)
    assert C.last_exit() is None
    C.LOG.write_text("\nSTART one\nEXIT 1\n\nSTART two\nRESULT x\nEXIT 0\n")
    assert C.last_exit() == 0


def test_base_readout_continues_from_its_part_file(tmp_path, monkeypatch):
    import policy_wm_exp as X
    calls = []

    def fake(rd, world, sentence, k):
        if len(calls) == 14 and not fake.second:
            raise RuntimeError("the session died")
        calls.append(sentence); return {"prior": np.array([0.5, 0.5]), "lik": [np.full((2, 2, 2), 0.5)]}
    fake.second = False
    monkeypatch.setattr(X.RO, "read_world", fake); monkeypatch.setattr(X.RO, "LetterReader", lambda *a: None)
    monkeypatch.setattr(X, "READOUT", "letters"); monkeypatch.setattr(X, "WORLD_SET", "v71")
    pol = SimpleNamespace(model=SimpleNamespace(), tok=None, device="cpu")
    recs = [{"post": f"p{i}", "sentence": f"s{i}", "hypotheses": [], "questions": []} for i in range(25)]; part = tmp_path / "part.json"
    with pytest.raises(RuntimeError):
        X.read_all(pol, recs, part=part)
    assert sorted(X.load_raw(part)) == sorted(f"p{i}" for i in range(10))            # written every 10 worlds
    fake.second = True; n = len(calls); out = X.read_all(pol, recs, part=part)
    assert len(out) == 25 and calls[n:] == [f"s{i}" for i in range(10, 25)]          # the first 10 are not read again


def test_development_worlds_are_fixed_by_sentence_id():
    import policy_wm_exp as X
    if not (X.DATA / "v7_train.jsonl").exists():
        pytest.skip("private worlds not present")
    pins = set(json.load(open(ROOT / "data/belief/v71_dev_posts.json"))["posts"]); train, dev = X.load_split("v71")
    assert len(pins) == 34 and pins <= {r["post"] for r in dev} and not pins & {r["post"] for r in train}
    assert not {r["sub"] for r in train + dev} & set(X.V7.HELD_OUT_SUBS)


# ---------------------------------------------------------------- fixes of 2026-11-14 (docs/BELIEF_REBUILD.md 22.5, 22.6)
def _toy(post, lik, types):
    """A world with 2 hypotheses; lik[q][h] = P(answer 0 | h)."""
    L = [[[x, 1 - x] for x in row] for row in lik]; p = np.array([0.5, 0.5])
    return {"post": post, "sub": "s", "hypotheses": [{"prior": 0.5}, {"prior": 0.5}], "lik": L, "r1": [X_info(p, np.array(l)) for l in L],
            "questions": [{"text": f"q{i}", "answers": [0, 1], "answer_texts": ["yes", "no"], "tags": [t, "moderate"]} for i, t in enumerate(types)]}


def X_info(p, L):
    from pals import belief_world7 as V7
    return float(V7.info(p, L))


def test_baselines_are_fixed_on_training_worlds_and_are_real_policies():
    import policy_wm_exp as X
    types = ["objective_record", "third_party", "open_ended", "cause_reason", "frequency", "counterexample"]
    sharp, flat = [0.95, 0.05], [0.5, 0.5]
    train = [_toy(f"t{i}", [sharp, flat, flat, flat, flat, flat], types) for i in range(4)]       # the record question tells all
    dev = [_toy("d0", [sharp, flat, flat, flat, flat, flat], types), _toy("d1", [flat, flat, flat, sharp, flat, flat], types)]
    b = X.baselines(train, dev)
    assert b["rule1"] == "record_then_others" and b["type_k"] == 1                              # chosen on the training worlds
    assert b["rows"]["d0"]["J_rule1"] > 0 > b["rows"]["d1"]["J_rule1"]                          # one fixed rule, not the best per world
    assert b["rows"]["d0"]["J_type"] > 0 > b["rows"]["d1"]["J_type"]
    assert X.static([3, 1])(()) == 3 and X.static([3, 1])(((3, 0),)) == 1 and X.static([3, 1])(((3, 0), (1, 1))) is None


def test_weights_round_trip_and_root_values_are_cached(tmp_path):
    import torch
    import policy_wm_exp as X
    pol = SimpleNamespace(model=torch.nn.Linear(3, 2), head=torch.nn.Linear(2, 1), device="cpu")
    pol.model.bias.requires_grad_(False); w = X.get_weights(pol); assert sorted(w) == ["head.bias", "head.weight", "model.weight"]
    with torch.no_grad():
        pol.model.weight.zero_(); pol.head.weight.fill_(7.0)
    X.set_weights(pol, w); assert torch.equal(pol.model.weight, w["model.weight"]) and torch.equal(pol.head.weight, w["head.weight"])
    recs = [_toy("a", [[0.9, 0.1], [0.5, 0.5]], ["frequency", "open_ended"]), _toy("b", [[0.5, 0.5], [0.8, 0.3]], ["frequency", "open_ended"])]
    X.ensure_root(recs, tmp_path / "root.json"); qv, v = recs[0]["_root_q"]
    assert int(np.argmax(qv)) == 0 and v == pytest.approx(max(qv)) and v > 0
    again = [dict(r, _root_q=None) for r in recs]; (tmp_path / "root.json").write_text(json.dumps({"a": [[1.0, 2.0], 2.0], "b": [[0.0, 0.0], 0.0]}))
    X.ensure_root(again, tmp_path / "root.json"); assert again[0]["_root_q"][1] == 2.0             # read from the file, not computed again


def test_the_policy_is_never_shown_answer_options():
    """Decisive questions have more answer options than the others (22.5), so option counts must stay out of the policy's input."""
    import policy_wm_exp as X
    from pals import belief_rl7 as R7
    if not (X.DATA / "v7_train.jsonl").exists():
        pytest.skip("private worlds not present")
    train, _ = X.load_split("v71")
    for r in train[:25]:
        shown = " ".join(m["content"] for m in R7.messages7(r, ()))
        unasked = {a for q in r["questions"] for a in q["answer_texts"] if len(a) > 12}
        assert not [a for a in unasked if a in shown]


def test_snapshot_leaves_out_finished_weights_and_keeps_a_running_checkpoint(tmp_path, monkeypatch):
    C, P = _driver(tmp_path, monkeypatch)
    d = C.run_dir(); (d / "v71_letters" / "dpo_W").mkdir(parents=True); (d / "v71_letters" / "distill_W" / "ckpt").mkdir(parents=True)
    (d / "v71_letters" / "dpo_W" / "result.json").write_text("{}"); (d / "v71_letters" / "dpo_W" / "weights.pt").write_text("big")
    (d / "v71_letters" / "distill_W" / "ckpt" / "last.pt").write_text("w"); (d / "v71_letters" / "distill_W" / "ckpt" / "state.json").write_text("{}")
    snap = set(C.read_meta(C.pack("snapshot"))["files"]); res = set(C.read_meta(C.pack("results"))["files"]); pre = "data/belief/private/v71/exp_policy_wm/Model-7B/v71_letters/"
    assert pre + "dpo_W/weights.pt" not in snap and pre + "dpo_W/weights.pt" in res and pre + "distill_W/ckpt/last.pt" in snap

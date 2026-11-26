import copy
import hashlib
import importlib.util
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from pals import belief_world7 as V7

ROOT = Path(__file__).resolve().parents[1]
SUBS = ['adhd', 'alcoholism', 'anxiety', 'autism', 'bipolarreddit', 'bpd', 'depression', 'healthanxiety', 'lonely', 'ptsd',
        'schizophrenia', 'socialanxiety']
LIMIT = "You've hit your session limit · resets 3:20am"


def _script(name):
    """Import scripts/prelim/<name>.py as module <name> (registered, so belief7_blind's import finds the same module)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/prelim" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def _brute_mi(p, Ls):
    tot = 0.0
    for ans in itertools.product(*[range(L.shape[1]) for L in Ls]):
        pa = p * np.prod([L[:, a] for L, a in zip(Ls, ans)], 0); s = pa.sum()
        tot += sum(x * np.log2(x / (s * pi)) for x, pi in zip(pa, p) if x > 0)
    return tot


def _world(seed=0, H=6, Q=8):
    rng = np.random.default_rng(seed); p = rng.dirichlet(np.ones(H))
    Ls = [rng.dirichlet(np.ones(int(rng.integers(2, 5))) * 0.7, size=H) for _ in range(Q)]
    return p, Ls


STAT, PRI = ["true", "partly", "false", "false", "partly", "false"], [20, 20, 15, 15, 15, 15]
PAIRS = [(0, 3), (1, 4), (2, 5), (0, 1), (2, 3), (4, 5)]


def _rows(tier, k):
    """Integer likelihood rows for 6 hypotheses with the tier's shape; k picks a branch pair."""
    if tier == "decisive":
        return [[85 if a == h % 4 else 5 for a in range(4)] for h in range(6)]
    if tier == "branch":
        i, j = PAIRS[k % 6]; return [[85, 15] if h == i else [15, 85] if h == j else [50, 50] for h in range(6)]
    if tier == "moderate":
        return [[60 if a == h % 3 else 20 for a in range(3)] for h in range(6)]
    if tier == "weak":
        return [[55, 45] if h % 2 else [45, 55] for h in range(6)]
    return [[50, 50] for _ in range(6)]


def _written(bp, wid="w"):
    """A valid writer reply for a v7.1 blueprint: controls weak, unrelated irrelevant, the other tiers in slot order."""
    types = [s["type"] for s in bp["slots"]]
    fixed = {i: "irrelevant" if t == "unrelated" else "weak" for i, t in enumerate(types)
             if t in ("unrelated", "feelings", "open_ended")}
    left = dict(bp["quota"])
    for t in fixed.values():
        left[t] -= 1
    rest = iter([t for t in V7.TIERS for _ in range(left[t])])
    tiers = [fixed.get(i) or next(rest) for i in range(len(types))]; qs = []; nb = 0
    for i, (ty, tr) in enumerate(zip(types, tiers)):
        rows = _rows(tr, nb); nb += tr == "branch"
        qs.append({"slot": i + 1, "type": ty, "tier": tr, "text": f"question {i}?",
                   "answers": [f"answer {a}" for a in range(len(rows[0]))], "lik": {f"H{h + 1}": r for h, r in enumerate(rows)}})
    hyps = [{"id": f"H{h + 1}", "text": f"h{h}", "status": s, "prior": x} for h, (s, x) in enumerate(zip(STAT, PRI))]
    return {"id": wid, "usable": True, "belief": "b", "domain": "other", "questions": qs, "hypotheses": hyps}


def _bp(d):
    """The first seeded v7.1 blueprint with decisive quota d."""
    return next(bp for s in range(100) if (bp := V7.blueprint(np.random.default_rng(s)))["quota"]["decisive"] == d)


def _sid(k):
    return hashlib.sha256(str(k).encode()).hexdigest()[:12]


def _sent(k, split="train", sub="adhd"):
    return {"id": _sid(k), "split": split, "sub": sub, "text": f"I think thing {k} is true.", "post": "p", "author": f"a{k}",
            "family": "belief_verb"}


def test_two_question_values_match_brute_force():
    p, Ls = _world()
    v = V7.exact_values(p, Ls)
    assert np.allclose(v["r1"], [_brute_mi(p, [L]) for L in Ls], atol=1e-9)
    fixed = max(_brute_mi(p, [Ls[i], Ls[j]]) for i in range(len(Ls)) for j in range(len(Ls)) if i != j)
    assert abs(v["fixed"] - fixed) < 1e-9 and v["adaptive"] >= v["fixed"] - 1e-12


def test_stop_planner_reduces_to_two_questions():
    p, Ls = _world(1)
    v = V7.exact_values(p, Ls); sp = V7.StopPlanner(p, Ls, 0.0, 2)
    assert abs(sp.Q(())[1] - v["adaptive"]) < 1e-9 and abs(sp.best_fixed_set()[0] - v["fixed"]) < 1e-9
    assert abs(sp.run(sp.optimal)[0] - v["adaptive"]) < 1e-9


def test_stop_planner_costs_and_stopping():
    p, Ls = _world(2)
    sp = V7.StopPlanner(p, Ls, 0.3, 4)
    J, info, n, cap = sp.run(sp.optimal)
    assert abs(J - (info - 0.3 * n)) < 1e-9 and J >= sp.best_fixed_set()[0] - 1e-9 and J >= sp.run(sp.greedy)[0] - 1e-9
    del sp
    assert abs(V7.StopPlanner(p, Ls, 100.0, 4).Q(())[1]) < 1e-12           # questions too costly: stop at once


def test_calibrate_one_exponent_per_world_and_decisive_cap():
    p, Ls = _world(3, H=6, Q=9); frac = lambda L: V7.info(p, L) / V7.H(p)  # noqa: E731
    tiers = ["decisive", "moderate", "weak", "branch", "irrelevant", "moderate", "moderate", "weak", "moderate"]
    Ls[0] = np.eye(6) * 0.75 + 0.25 / 6; Ls[4] = np.repeat(Ls[4][:1], 6, 0)
    nd = [k for k, t in enumerate(tiers) if t not in ("decisive", "irrelevant")]; seen = set()
    for w in (0.15, 0.4, 1.0, 3.0):                       # the writer's rows flattened (w < 1) or sharpened (w > 1)
        L2 = [L if t in ("decisive", "irrelevant") else V7._pow(L, w) for L, t in zip(Ls, tiers)]
        for seed in range(4):
            out, target, exps = V7.calibrate(p, L2, tiers, np.random.default_rng(seed))
            assert (target, exps) == V7.calibrate(p, L2, tiers, np.random.default_rng(seed))[1:]   # deterministic per seed
            b = exps[nd[0]]; best = max(frac(out[k]) for k in nd)
            assert V7.TOP_BAND[0] <= target <= V7.TOP_BAND[1] and all(exps[k] == b for k in nd)
            assert V7.EXP_LO <= b <= V7.EXP_HI * (1 + 1e-12)
            assert all(np.allclose(L, V7._pow(L0, e)) for L0, L, e in zip(L2, out, exps))
            if b >= V7.EXP_HI * (1 - 1e-9):
                assert best <= target + 1e-9; seen.add("EXP_HI")                 # target out of reach: closest value
            elif b <= V7.EXP_LO * (1 + 1e-9):
                assert best >= target - 1e-9; seen.add("EXP_LO")                # already sharper than the target: kept
            else:
                assert abs(best - target) < 1e-6; seen.add("hit")
            assert exps[4] == 1.0 and np.array_equal(out[4], L2[4]) and frac(out[4]) < 1e-12
            assert exps[0] <= b and (exps[0] == b or abs(frac(out[0]) - V7.DECISIVE_CAP) < 1e-6)
            if exps[0] < b:
                seen.add("cap")
    assert seen == {"EXP_HI", "EXP_LO", "hit", "cap"}
    assert V7.calibrate(p, [Ls[0], Ls[4]], ["decisive", "irrelevant"], np.random.default_rng(0))[2] == [1.0, 1.0]


def test_span_gate_counts_zero_information_that_rounds_negative():
    p = np.full(6, 1 / 6); liks = [np.eye(6)[:, :2] * 0.5 + 0.25, np.eye(6)]
    v = {"H0": V7.H(p), "r1": [-3e-16, 0.1, 0.5, 1.0, 1.5]}                # the first is an exact zero
    assert V7.gates({}, p, liks, v) == []


def test_span_gate_v71_rule():
    p = np.full(6, 1 / 6); liks = [np.eye(6)]; H0 = V7.H(p)
    span = lambda r1, d=False: [g.split(":")[0] for g in V7.gates({}, p, liks, {"H0": H0, "r1": r1}, d)]  # noqa: E731
    assert span([0.0, 0.1, 0.5, 1.0]) == []                                   # r1 / H0 = 0, 0.04, 0.19, 0.39
    assert span([0.0, 0.1, 0.5, 1.0], True) == ["span"]                       # a decisive world needs one at 0.5 or more
    assert span([0.0, 0.1, 0.5, 1.0, 1.4], True) == []
    assert span([0.1, 0.5, 1.0]) == ["span"]                                  # nothing below 0.02
    assert span([0.0, 0.1, 1.0]) == ["span"]                                  # only one in [0.02, 0.30)
    assert span([0.0, 0.1, 0.5, 0.7]) == ["span"]                             # best below 0.30
    assert "below 0.02 0, 0.02-0.30 2" in V7.gates({}, p, liks, {"H0": H0, "r1": [0.1, 0.5, 1.0]}, False)[0]


def test_blueprint_v71_structure_and_quota():
    ds = set()
    for s in range(50):
        bp = V7.blueprint(np.random.default_rng(s)); q = bp["quota"]
        assert bp["version"] == "7.1" and [b["slot"] for b in bp["slots"]] == list(range(1, 21))
        assert all(set(b) == {"slot", "type"} for b in bp["slots"])                   # no tiers: the writer assigns them
        types = [b["type"] for b in bp["slots"]]
        assert set(types) == set(V7.TYPES) and types.count("unrelated") == 1 and len(types) == 20
        assert q == {"decisive": q["decisive"], "branch": 6, "moderate": 6 - q["decisive"], "weak": 5, "irrelevant": 3}
        assert sum(q.values()) == 20 and list(q) == list(V7.TIERS); ds.add(q["decisive"])
        assert bp == V7.blueprint(np.random.default_rng(s))
    assert ds == {0, 1}


def test_parse_accepts_writer_tiers_and_checks_quota_and_controls():
    for d in (0, 1):
        bp = _bp(d); w = _written(bp)
        p, liks, err = V7.parse(w, bp)
        assert err == [] and len(liks) == 20 and abs(p.sum() - 1) < 1e-12
        for q, L in zip(w["questions"], liks):
            if q["tier"] == "irrelevant":
                assert np.allclose(L, p @ L) and V7.info(p, L) < 1e-12
        ix = {t: [i for i, q in enumerate(w["questions"]) if q["tier"] == t] for t in V7.TIERS}
        ctl = [i for i, q in enumerate(w["questions"]) if q["type"] in ("feelings", "open_ended")]
        unr = [i for i, q in enumerate(w["questions"]) if q["type"] == "unrelated"]
        free_weak = [i for i in ix["weak"] if i not in ctl]

        def err_after(*swaps, **sets):
            w2 = copy.deepcopy(w); qs = w2["questions"]
            for i, j in swaps:
                qs[i]["tier"], qs[j]["tier"] = qs[j]["tier"], qs[i]["tier"]
            for i, t in sets.get("set", []):
                qs[i]["tier"] = t
            return V7.parse(w2, bp)[2]
        assert err_after(set=[(free_weak[0], "moderate")]) == ["tier counts differ from quota"]
        assert err_after((ctl[0], ix["branch"][0])) == ["control question with a strong tier"]
        assert err_after((unr[0], free_weak[0])) == ["unrelated not irrelevant"]
        assert err_after(set=[(free_weak[0], "huge")]) == ["unknown tier", "tier counts differ from quota"]
        if d:
            assert err_after((ctl[1], ix["decisive"][0])) == ["control question with a strong tier"]
        w3 = copy.deepcopy(w); w3["questions"][0], w3["questions"][1] = w3["questions"][1], w3["questions"][0]
        assert "types differ from blueprint" in V7.parse(w3, bp)[2] or w3["questions"][0]["type"] == w3["questions"][1]["type"]
        w4 = copy.deepcopy(w); w4["questions"][2]["lik"]["H1"] = ["50", "50"]
        assert V7.parse(w4, bp)[2] == ["q3 H1: bad row"]


def test_held_out_subreddits_rule():
    assert V7.held_out_subs(SUBS) == V7.HELD_OUT_SUBS == ("healthanxiety", "schizophrenia")
    assert V7.held_out_subs(list(reversed(SUBS)) + SUBS[:3]) == V7.HELD_OUT_SUBS     # order and repeats do not matter


def _fake_reply(prompt):
    """A valid writer reply for every item in an author prompt (blueprints seeded by id, as belief7_author.bp_for)."""
    ids = re.findall(r"^id: (\w+)$", prompt, re.M)
    return json.dumps([_written(V7.blueprint(np.random.default_rng(int(i, 16))), i) for i in ids])


def test_author_limit_replies_are_never_stored_and_a_rerun_asks_only_the_rest(tmp_path, monkeypatch):
    A = _script("belief7_author"); monkeypatch.setattr(A, "cli_version", lambda: "test")
    sents = [_sent(k, "val" if k % 3 == 0 else "train") for k in range(9)] + [_sent(99, "test")]
    sp = tmp_path / "sentences.jsonl"; sp.write_text("".join(json.dumps(s) + "\n" for s in sents))
    out = tmp_path / "out"; argv = [str(sp), str(out), "--workers", "1", "--splits", "train,val"]
    calls = []

    def limited(prompt, model):
        calls.append(prompt); return _fake_reply(prompt) if len(calls) == 1 else LIMIT
    monkeypatch.setattr(A, "call", limited)
    assert A.main(argv) == 3 and len(calls) == 2 and "tiers to assign: decisive" in calls[0]      # the third batch is never asked
    raw = sorted((out / "raw").iterdir()); assert len(raw) == 1 and not any(A.is_limit(f.read_text()) for f in raw)
    rows = [json.loads(x) for x in open(out / "worlds.jsonl")]
    assert len(rows) == 9 and all(r["sentence"]["split"] != "test" for r in rows)
    assert Counter(r["errors"][0] if r["errors"] else "ok" for r in rows) == {"ok": 4, A.NOT_ASKED: 5}
    meta = json.loads((out / "author_meta.json").read_text())
    assert [meta[k] for k in ("blueprint_version", "splits", "workers", "not_asked_batches")] == ["7.1", ["train", "val"], 1, 2]
    kept = [s for s in sents if s["split"] in ("train", "val")]; random.Random(7).shuffle(kept)
    names = [j[0] for j in A.batches(kept, out / "raw")]
    assert raw[0].name == names[0] + ".txt"
    (out / "raw" / f"{names[2]}.txt").write_text(LIMIT)                    # a limit reply stored by v7.0 counts as absent
    calls.clear(); monkeypatch.setattr(A, "call", lambda prompt, model: calls.append(prompt) or _fake_reply(prompt))
    assert A.main(argv) == 0 and len(calls) == 2
    asked = {re.findall(r"^id: (\w+)$", c, re.M)[0] for c in calls}
    assert asked == {j[1][0][0]["id"] for j in A.batches(kept, out / "raw")[1:]}           # only the two missing batches
    rows = [json.loads(x) for x in open(out / "worlds.jsonl")]
    assert len(rows) == 9 and all(r["errors"] == [] for r in rows)
    assert sorted(f.name for f in (out / "raw").iterdir()) == sorted(n + ".txt" for n in names)
    assert not any(A.is_limit(f.read_text()) for f in (out / "raw").iterdir())


def test_author_other_writers_job_files_import_and_offline(tmp_path, monkeypatch):
    A = _script("belief7_author"); monkeypatch.setattr(A, "cli_version", lambda: "test")
    monkeypatch.setattr(A, "call", lambda prompt, model: pytest.fail("the CLI must not be called"))
    sents = [_sent(k, "train") for k in range(9)]; sp = tmp_path / "sentences.jsonl"; sp.write_text("".join(json.dumps(s) + "\n" for s in sents))
    out, jobs, sub = tmp_path / "out", tmp_path / "jobs", tmp_path / "sub"; sub.mkdir(); argv = [str(sp), str(out), "--workers", "1"]
    assert A.main(argv + ["--write-jobs", str(jobs)]) == 0 and not (out / "worlds.jsonl").exists()
    names = sorted(f.stem for f in jobs.iterdir()); assert len(names) == 3
    assert (jobs / f"{names[0]}.txt").read_text().startswith(A.PROMPT_PATH.read_text())           # the exact CLI prompt
    (sub / f"{names[0]}.txt").write_text(_fake_reply((jobs / f"{names[0]}.txt").read_text()))
    (sub / f"{names[1]}.txt").write_text(_fake_reply((jobs / f"{names[0]}.txt").read_text()))       # another batch's ids: refused
    assert A.main(argv + ["--import-dir", str(sub), "--offline"]) == 3
    rows = [json.loads(x) for x in open(out / "worlds.jsonl")]; n_ok = sum(r["errors"] == [] for r in rows)
    assert n_ok == len(re.findall(r"^id: ", (jobs / f"{names[0]}.txt").read_text(), re.M)) and all(r["errors"] in ([], [A.NOT_ASKED]) for r in rows)
    assert list(json.loads((out / "external_replies.json").read_text())) == [names[0]]
    assert sorted(f.name for f in (out / "raw").iterdir()) == [names[0] + ".txt"]
    assert A.main(argv + ["--write-jobs", str(tmp_path / "jobs2")]) == 0 and len(list((tmp_path / "jobs2").iterdir())) == 2


def test_author_item_text_and_limit_detection():
    A = _script("belief7_author")
    s = _sent(1); bp = A.bp_for(s["id"]); lines = A.item_text(3, s, bp).split("\n")
    assert lines[:5] == ["Item 3", f"id: {s['id']}", "subreddit: r/adhd", f"sentence: {s['text']}", "blueprint (slot, type):"]
    assert lines[5:25] == [f"{b['slot']} {b['type']}" for b in bp["slots"]]
    q = bp["quota"]
    assert lines[25:] == [f"tiers to assign: decisive {q['decisive']}, branch 6, moderate {q['moderate']}, weak 5, irrelevant 3"]
    assert A.is_limit("") and A.is_limit("  \n") and A.is_limit(LIMIT) and A.is_limit("Claude AI usage limit reached|1700000000")
    assert not A.is_limit('[{"id": "x", "text": "my session limit at work"}]') and not A.is_limit("Sorry, I cannot do that.")


def test_build_v71_records_heldout_and_report(tmp_path):
    B = _script("belief7_build")
    rows = []
    for k, (split, d) in enumerate([("train", 1), ("train", 0), ("val", 1), ("test", 0)]):
        bp = _bp(d); s = _sent(k, split, sub=SUBS[k])
        rows.append({"sentence": s, "blueprint": bp, "world": _written(bp, s["id"]), "errors": []})
    rows.append({"sentence": _sent(50), "blueprint": _bp(0), "world": None, "errors": ["not asked: limit"]})
    wp = tmp_path / "worlds.jsonl"; wp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    B.main([str(wp), str(tmp_path / "out"), "--workers", "1"])
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert json.loads((tmp_path / "out" / "heldout.json").read_text())["held_out_subreddits"] == list(V7.HELD_OUT_SUBS)
    assert rep["counts"]["kept"] == 4 and rep["counts"]["dropped"] == {"not asked": 1}
    assert rep["report_splits"] == ["train", "val"] and rep["counts"]["by_split"] == {"train": 2, "val": 1, "test": 1}
    assert rep["by_decisive"] == {"0": {"sentences": 2, "kept": 1, "dropped": {"not asked": 1}},
                                  "1": {"sentences": 2, "kept": 2, "dropped": {}}}           # train and val rows only
    we = rep["world_exponent"]; assert rep["calibrated_worlds"] == 3 and V7.EXP_LO <= we["p10"] <= we["p90"] <= V7.EXP_HI
    assert set(we) == {"median", "p10", "p90", "share_at_EXP_HI", "share_at_EXP_LO"} and rep["tier_order_kept"] > 0.5
    assert rep["written_r1_over_H0_by_tier_median"]["irrelevant"] == 0.0
    assert rep["calibrated_r1_over_H0_by_tier_median"]["irrelevant"] == 0.0
    assert 0 < rep["written_best_nondecisive_r1_over_H0_median"] < 1
    assert rep["diversity"]["decisive_is_best_first_share"] is not None and rep["variable_length"]["decisive_then_stop_share"] > 0
    vl = rep["variable_length"]["mean_questions_optimal_by_decisive"]; assert vl["with_decisive"] and vl["without_decisive"]
    recs = [json.loads(x) for x in open(tmp_path / "out" / "v7_train.jsonl")]
    assert [r["quota"]["decisive"] for r in recs] == [1, 0] and all(len(r["questions"]) == 20 and r["stop_values"] for r in recs)
    assert sum(1 for _ in open(tmp_path / "out" / "v7_test.jsonl")) == 1


def test_blind_check_agrees_with_itself(tmp_path, monkeypatch):
    A = _script("belief7_author"); Bl = _script("belief7_blind")
    rows = []
    for k in range(3):
        s = _sent(k); bp = A.bp_for(s["id"])
        rows.append({"sentence": s, "blueprint": bp, "world": _written(bp, s["id"]), "errors": []})
    rows.append({"sentence": _sent(7, "test"), "blueprint": None, "world": None, "errors": []})     # never sampled
    wp = tmp_path / "worlds.jsonl"; wp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    by_id = {r["sentence"]["id"]: r["world"] for r in rows[:3]}

    def fake(prompt, model):                                     # the blind writer returns the written rows, in shown order
        assert "tier" not in prompt.split("ITEMS")[1] and '"lik"' not in prompt.split("ITEMS")[1]
        out = []
        for sid in re.findall(r"^id: (\w+)$", prompt, re.M):
            qs = by_id[sid]["questions"]
            out.append({"id": sid, "lik": {str(k + 1): qs[j]["lik"] for k, j in enumerate(Bl.order_for(sid, len(qs)))}})
        return json.dumps(out)
    monkeypatch.setattr(Bl.A, "call", fake)
    assert Bl.main([str(wp), str(tmp_path / "out"), "--n", "3", "--workers", "1"]) == 0
    rep = json.loads((tmp_path / "out" / "blind.json").read_text())["summary"]
    assert rep["n_worlds"] == 3 and rep["spearman_median"] == 1.0 and rep["top1_agree_share"] == 1.0
    assert rep["blind_top_in_written_top3_share"] == 1.0

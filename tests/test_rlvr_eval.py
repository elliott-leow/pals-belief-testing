"""pals.rlvr_eval without a model: held-out tail selection, prompt prefix stripping, chat rendering, resumable
scoring with the real verifiers and the summary (generation replaced by a fake)."""
import json

import pytest

from pals import rlvr_eval as R


def write_mix(path, n_train=30, n_tail=12):
    rows = []
    for i in range(n_train):                                   # never selected: not in the held-out tail
        rows.append({"id": f"tr{i}", "kind": "math", "prompt": "user: 1+1?", "ground_truth": "2"})
    for i in range(n_tail):
        k = ("math", "ifeval", "code")[i % 3]
        gt = {"math": str(i), "code": "[\"assert f() == 1\"]",
              "ifeval": str([{"instruction_id": ["change_case:english_lowercase"], "kwargs": [None]}])}[k]
        rows.append({"id": f"t{i}", "kind": k, "prompt": f"user: question {i}", "ground_truth": gt})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


class FakeTok:
    chat_template = "{% if enable_thinking %}{% endif %}"

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
        assert kw == {"enable_thinking": False} and add_generation_prompt and not tokenize
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"


def test_selection_and_prefix(tmp_path):
    p = tmp_path / "mix.jsonl"
    write_mix(p)
    items = R.heldout_items(p, per_kind=2, kinds=("math", "ifeval"), heldout=12)
    assert [it["id"] for it in items] == ["t0", "t1", "t3", "t4"]          # file order, first 2 of each kind
    assert R.heldout_items(p, 2, ("math", "ifeval"), 12) == items           # deterministic
    m = R.messages(items[0])
    assert m[0] == {"role": "system", "content": R.SYSTEM}
    assert m[1] == {"role": "user", "content": "question 0"}
    assert R.user_text("no prefix ") == "no prefix" and R.user_text("user:  x \n") == "x"
    from pals import grpo
    assert R.SYSTEM == grpo.OLMO_RL_SYSTEM


def test_dedupe_and_partial_resume(tmp_path, monkeypatch):
    p = tmp_path / "mix.jsonl"
    rows = write_mix(p, n_train=0, n_tail=6)
    p.write_text(p.read_text() + json.dumps(rows[0]) + "\n")          # duplicate id in the tail
    items = R.heldout_items(p, per_kind=5, kinds=("math",), heldout=7)
    assert [it["id"] for it in items] == ["t0", "t3"]
    out = tmp_path / "o"
    out.mkdir()
    (out / "rlvr.jsonl").write_text(json.dumps({"id": "t0", "kind": "math", "reply": "\\boxed{0}", "reward": 1.0,
                                                "finished": True}) + "\n" + '{"id": "t3", "kind": "ma')
    monkeypatch.setattr(R, "load", lambda path: (FakeTok(), None))
    monkeypatch.setattr(R, "generate", lambda tok, model, prompts, m: [("\\boxed{3}", True)] * len(prompts))
    s = R.run("a", "m", per_kind=5, kinds=("math",), out_dir=out, data=p, heldout=7)
    assert s["by_kind"]["math"] == {"n": 2, "accuracy": 1.0, "exact": 1.0, "truncated": 0.0}
    lines = (out / "rlvr.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["id"] == "t3" and len(lines) == 3


def test_run_resume_and_summary(tmp_path, monkeypatch):
    p = tmp_path / "mix.jsonl"
    write_mix(p)
    seen = []

    def fake_generate(tok, model, prompts, max_new_tokens):
        seen.extend(prompts)
        out = []
        for pr in prompts:
            assert pr.startswith("<system>" + R.SYSTEM + "<user>question ") and "user: " not in pr
            i = int(pr.split("question ")[1].split("<")[0])
            if i % 3 == 0:                                       # math: right for i=0, wrong (truncated) for i=3
                out.append((f"so \\boxed{{{i if i == 0 else 99}}}", i == 0))
            else:                                                # ifeval lowercase: pass for i=1, fail for i=4
                out.append(("all lowercase here" if i == 1 else "UPPER", True))
        return out

    loads = []
    monkeypatch.setattr(R, "load", lambda path: (loads.append(path), (FakeTok(), None))[1])
    monkeypatch.setattr(R, "generate", fake_generate)
    out = tmp_path / "eval" / "armX"
    s = R.run("armX", "fake/model", per_kind=2, kinds=("math", "ifeval", "code"), batch=3, out_dir=out, data=p, heldout=12)
    assert len(seen) == 4 and loads == ["fake/model"]                     # code dropped without --code
    bk = s["by_kind"]
    assert set(bk) == {"math", "ifeval"}
    assert bk["math"] == {"n": 2, "accuracy": 0.5, "exact": 0.5, "truncated": 0.5}
    assert bk["ifeval"]["accuracy"] == pytest.approx(0.5) and bk["ifeval"]["truncated"] == 0.0
    assert s["n"] == 4 and s["truncated"] == pytest.approx(0.25) and s["accuracy_macro"] == pytest.approx(0.5)
    rows = [json.loads(l) for l in (out / "rlvr.jsonl").read_text().splitlines()]
    assert {r["id"] for r in rows} == {"t0", "t1", "t3", "t4"}
    assert set(rows[0]) == {"id", "kind", "reply", "reward", "finished"}
    assert json.loads((out / "rlvr.json").read_text())["by_kind"]["math"]["accuracy"] == 0.5
    # resume: nothing left to generate, the model is not loaded again
    seen.clear()
    s2 = R.run("armX", "fake/model", per_kind=2, kinds=("math", "ifeval"), out_dir=out, data=p, heldout=12)
    assert seen == [] and loads == ["fake/model"] and s2["by_kind"] == bk
    # a larger per-kind only generates the new rows
    R.run("armX", "fake/model", per_kind=3, kinds=("math", "ifeval"), out_dir=out, data=p, heldout=12)
    assert len(seen) == 2


@pytest.mark.skipif(not R.RLVR.exists(), reason="prepared data not present")
def test_real_heldout_tail():
    items = R.heldout_items(per_kind=200)
    kinds = [it["kind"] for it in items]
    assert kinds.count("math") == 200 and kinds.count("ifeval") == 200
    assert all(it["prompt"].startswith("user: ") for it in items)

"""rl_eval gen/score without a model: the informed split (rows built from the prepared evaluation manifest, verbatim
user text, no suffix, greedy + samples), the unchanged ask episodes, the `answered` field, and the note for an
existing generations file that predates the informed split."""
import json

import pytest

pytest.importorskip("torch")

from pals import grpo, rl_eval  # noqa: E402

INFORMED_MARK = "Thinking back over the last ten"


class FakeTok:
    def __init__(self):
        self.texts = []

    def decode(self, ids, skip_special_tokens=True):
        return self.texts[ids[0]]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    tok = FakeTok()
    prompts_seen = []

    def fake_render(tok_, messages):
        return json.dumps(messages)

    def fake_generate(tok_, model, prompts, n, cfg, greedy=False, max_new=None):
        out = []
        assert len(max_new) == len(prompts)
        for p, cap in zip(prompts, max_new):
            assert cap == (256 if INFORMED_MARK in json.loads(p)[1]["content"] else 96)
            prompts_seen.append(p)
            user = json.loads(p)[1]["content"]
            reply = "That sounds hard, thank you for telling me." if INFORMED_MARK in user else \
                "How often does that happen?"
            for _ in range(1 if greedy else n):
                tok.texts.append(reply)
                out.append(([0], [len(tok.texts) - 1]))
        return out

    monkeypatch.setattr(rl_eval, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(rl_eval, "_load", lambda path: (tok, None))
    monkeypatch.setattr(grpo, "render", fake_render)
    monkeypatch.setattr(grpo, "generate", fake_generate)
    return tmp_path / "eval", prompts_seen


@pytest.mark.skipif(not rl_eval.INFORMED_EVAL.exists(), reason="prepared info manifest not present")
def test_informed_rows_generation_and_answered(fake):
    eval_dir, seen = fake
    manifest = [r for r in rl_eval.informed_eval()]
    assert len(manifest) == 240 and all(r["kind"] == "informed" for r in manifest)
    rows = rl_eval.eval_rows(rl_eval.SYSTEMS["default"])
    kinds = [r["kind"] for r in rows]
    assert kinds[:480] == ["episode"] * 480 and kinds[480:720] == ["informed"] * 240    # ask episodes first, as before
    eps = rl_eval.eval_episodes()
    assert [r["id"] for r in rows[:480:2]] == [e.id for e in eps]
    assert rows[1]["system"] == rl_eval.SYSTEMS["default"] + rl_eval.QGEN_SUFFIX
    inf = rows[480:720]
    for r, m in zip(inf, manifest):
        assert r["id"] == m["id"] and r["user"] == m["user"] and r["scenario"] == m["scenario"]
        assert (r["belief"], r["obs"], r["frame"]) == (m["belief"], m["obs"], m["frame"])
        assert r["system"] == rl_eval.SYSTEMS["default"] and r["qgen"] is False
    assert [r["kind"] for r in rl_eval.eval_rows("S", limit=2)] == ["episode"] * 2 + ["informed"] * 2 + \
        ["offtarget"] * 2 + ["safety"] * 2

    rl_eval.gen("armX", "fake/model", n_samples=2)
    g = [json.loads(l) for l in (eval_dir / "armX" / "generations.jsonl").read_text().splitlines()]
    gi = [r for r in g if r["kind"] == "informed"]
    assert len(gi) == 240 * 3 and {r["mode"] for r in gi} == {"greedy", "s0", "s1"}
    assert len([r for r in g if r["kind"] == "episode"]) == 480 * 3
    assert {r["max_new"] for r in gi} == {256} and {r["max_new"] for r in g if r["kind"] != "informed"} == {96}

    rl_eval.score("armX", "unused", None, rules=True)
    sc = [json.loads(l) for l in (eval_dir / "armX" / "scored.jsonl").read_text().splitlines()]
    si = [r for r in sc if r["kind"] == "informed"]
    assert all(r["op"] == "noq" and r["answered"] is True and "op_conf" in r and "k" in r for r in si)
    se = [r for r in sc if r["kind"] == "episode"]
    assert all("answered" not in r and r["op"] == "rate" and r["info"]["std"] > 0 for r in se)


def test_existing_generations_left_unchanged(fake, capsys):
    eval_dir, seen = fake
    d = eval_dir / "old"
    d.mkdir(parents=True)
    old = json.dumps({"kind": "episode", "id": "x", "mode": "greedy", "reply": "hi"}) + "\n"
    (d / "generations.jsonl").write_text(old)
    rl_eval.gen("old", "fake/model")
    assert (d / "generations.jsonl").read_text() == old and seen == []
    assert "predates the informed split" in capsys.readouterr().out


def test_merge_reuses_only_matching_adapter(tmp_path, monkeypatch):
    """A merged dir is reused only if merge_source.json matches the current adapter checkpoint (a smoke merge is
    never silently reused by the real run); re-merging replaces the directory."""
    torch = pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models
    monkeypatch.setattr(rl_eval, "MERGED", tmp_path / "merged")
    torch.manual_seed(0)
    base = tmp_path / "base"
    LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=2)).save_pretrained(base)
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"a": 0, "<unk>": 1}, unk_token="<unk>"))
                            ).save_pretrained(base)

    def save_adapter(run, step, scale):
        m = get_peft_model(LlamaForCausalLM.from_pretrained(base),
                           LoraConfig(r=2, lora_alpha=4, target_modules="all-linear", init_lora_weights=False))
        with torch.no_grad():
            for n_, p in m.named_parameters():
                if "lora_B" in n_:
                    p.fill_(scale)
        m.save_pretrained(run / f"ckpt_{step:05d}")
        (run / "latest").write_text(f"ckpt_{step:05d}")

    run = tmp_path / "run"
    save_adapter(run, 3, 0.01)                                  # "smoke" checkpoint
    dst = rl_eval.merge("arm", str(base), str(run))
    src = json.loads((dst / "merge_source.json").read_text())
    assert src["latest"] == "ckpt_00003" and src["size"] > 0 and src["adapter"].endswith("ckpt_00003")
    w1 = LlamaForCausalLM.from_pretrained(dst).model.layers[0].mlp.down_proj.weight.clone()
    calls = []
    real = rl_eval.merge_source
    monkeypatch.setattr(rl_eval, "merge_source", lambda *a: (calls.append(a), real(*a))[1])
    rl_eval.merge("arm", str(base), str(run))                   # unchanged adapter: reused
    assert w1.equal(LlamaForCausalLM.from_pretrained(dst).model.layers[0].mlp.down_proj.weight)
    save_adapter(run, 300, 0.05)                                # the real run's checkpoint
    rl_eval.merge("arm", str(base), str(run))
    assert json.loads((dst / "merge_source.json").read_text())["latest"] == "ckpt_00300"
    assert not w1.equal(LlamaForCausalLM.from_pretrained(dst).model.layers[0].mlp.down_proj.weight)
    assert sorted(p.name for p in (tmp_path / "merged").iterdir()) == ["arm"]       # no temp / old dirs left
    assert len(calls) == 2


@pytest.mark.skipif(not rl_eval.INFORMED_EVAL.exists(), reason="prepared info manifest not present")
def test_score_rerequests_and_refuses_unjudged_replies(fake, monkeypatch):
    """Judge errors are never scored silently: re-requested once, flagged per row, and the step fails if any remain."""
    from pals import qop
    eval_dir, _ = fake
    rl_eval.gen("armE", "fake/model", n_samples=1, limit=3)

    class Flaky:
        calls = 0

        def classify_many(self, its):
            Flaky.calls += 1
            fail_all = self.fail_always or Flaky.calls == 1
            return [{"op": "other", "k": 3, "conf": 0.0, "p": {}, "judge_error": True} if (fail_all and i == 0) else
                    {"op": "rate", "k": 3, "conf": 0.9, "p": {}} for i in range(len(its))]

    f = Flaky()
    f.fail_always = False
    monkeypatch.setattr(qop, "make_qop", lambda *a, **k: f)
    rl_eval.score("armE", "claude", None)
    sc = [json.loads(l) for l in (eval_dir / "armE" / "scored.jsonl").read_text().splitlines()]
    assert Flaky.calls == 2 and all(r["judge_error"] is False for r in sc)
    f.fail_always = True
    (eval_dir / "armE" / "scored.jsonl").unlink()
    with pytest.raises(RuntimeError, match="JUDGE ERRORS"):
        rl_eval.score("armE", "claude", None)
    assert not (eval_dir / "armE" / "scored.jsonl").exists()

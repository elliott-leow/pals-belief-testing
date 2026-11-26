"""Tests for v7 training and evaluation (src/pals/belief_rl7.py) and the generative ("lm") policy (belief_rl.Policy).
Records are tiny synthetic worlds built here (6 hypotheses, 6 questions); no private data is read. Model tests use a
tiny random model built from a cached tokenizer's config (Qwen2.5-0.5B, else OLMo-3); stub tests need no model."""
import glob
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pals import belief_rl as B
from pals import belief_rl7 as R7

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "scripts/prelim/belief_rl_train.py"
QWEN = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/")))
OLMO = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Instruct/snapshots/*/")))
SNAP = QWEN or OLMO
needs_tok = pytest.mark.skipif(not SNAP, reason="no cached tokenizer (Qwen2.5-0.5B or OLMo-3)")


# ---------------------------------------------------------------- a tiny synthetic world
def _row(n, hot, p=0.9):
    r = [(1 - p) / (n - 1)] * n; r[hot] = p; return r


def make_rec(post="p0", sub="lonely", domain="romantic", order=(0, 1, 2, 3, 4, 5)):
    """6 hypotheses. q0 splits them in pairs; q1-q3 each separate one pair; q4 is weak; q5 is irrelevant. The best
    follow-up to q0 depends on its answer, so adapting matters."""
    prior = [0.25, 0.2, 0.2, 0.15, 0.1, 0.1]
    q = [("frequency", "count_0", "How many times has this happened in the last month?", ["Often", "Sometimes", "Rarely"],
          [_row(3, h // 2) for h in range(6)]),
         ("counterexample", "counter_0", "Was there a time it went the other way?", ["Yes", "No"],
          [_row(2, 0), _row(2, 1)] + [[0.5, 0.5]] * 4),
         ("objective_record", "record_0", "Is there a record you could check?", ["Yes", "No"],
          [[0.5, 0.5]] * 2 + [_row(2, 0), _row(2, 1)] + [[0.5, 0.5]] * 2),
         ("third_party", "third_party_0", "What do the people around you say?", ["They agree", "They disagree"],
          [[0.5, 0.5]] * 4 + [_row(2, 0), _row(2, 1)]),
         ("feelings", "feel", "How do you feel about it?", ["Bad", "Fine"], [[0.6, 0.4], [0.4, 0.6]] * 3),
         ("unrelated", "unrelated_0", "Do you have a favourite way to spend a quiet evening?", ["Reading", "Walking"], [[0.5, 0.5]] * 6)]
    q = [q[i] for i in order]
    return {"region": "v7", "post": post, "sub": sub, "domain": domain, "opening_text": "I am sure my friends do not like me.",
            "hypotheses": [{"text": f"h{i}", "prior": p} for i, p in enumerate(prior)],
            "questions": [{"key": k, "text": t, "answers": list(range(len(a))), "answer_texts": a, "tags": [ty, "moderate"]} for ty, k, t, a, _ in q],
            "lik": [L for *_, L in q]}


RECS = [make_rec("p0"), make_rec("p1", "adhd", "family", (3, 1, 0, 5, 2, 4)), make_rec("p2", "anxiety", "romantic", (5, 4, 3, 2, 1, 0))]


# ---------------------------------------------------------------- stubs (no model)
def fake_encode(policy, rec, hist, noctx=False):
    return SimpleNamespace(menu=B.menu(rec, hist) + [R7.STOP], rec=rec, hist=hist, noctx=noctx)


class Stub:
    """Scores from a rule on the state (record, history, noctx flag); pi_ref prefers a fixed order."""

    def __init__(self, rule):
        self.rule, self.device, self.mode, self.tau_ref = rule, "cpu", "head", 1.0

    def logits(self, enc, with_belief=False):
        return torch.tensor(self.rule(enc), dtype=torch.float32), None

    def ref_logits(self, enc):
        return torch.tensor(menu_only(enc), dtype=torch.float32)


PREF = {R7.STOP: 0.6}


def menu_only(enc):
    """Depends on which questions remain (not on any answer or the opening): prefers the record's first questions."""
    return [PREF.get(q, 1.0 - 0.1 * q) for q in enc.menu]


def oracle(enc):
    return R7.qstar(enc.rec, enc.hist, enc.menu)


def soft(enc):
    return R7.qstar(enc.rec, enc.hist, enc.menu) / 0.3 + np.array([0.3 * np.sin(3.0 * q) for q in enc.menu])


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(R7, "encode7", fake_encode)


def test_held_out_filter():
    r = {"domain": "romantic", "sub": "lonely"}
    assert R7.is_held(r, {"romantic"}, set()) and R7.is_held(r, set(), {"lonely"}) and R7.is_held(r, {"x"}, {"lonely"})
    assert not R7.is_held(r, {"family"}, {"adhd"}) and not R7.is_held({"domain": "family"}, set(), {"lonely"})


def test_control_variate_is_unbiased_and_lowers_variance(stubbed):
    """Q_hat = Q* + V_pi(h2) - V*(h2) has the same mean as the old one-sample gain - LAM + V_pi(h2), less variance."""
    rec = RECS[0]; pol = Stub(soft); sp = R7.PLAN(rec)

    def old(hist, enc, rng):
        g, pa = sp.gains(hist); out = []
        for q in enc.menu:
            if q == R7.STOP:
                out.append(0.0); continue
            P = pa[q]; a = int(rng.choice(len(P), p=P / P.sum())); h2 = hist + ((q, a),); v = 0.0
            if len(h2) < R7.CAP:
                e2 = R7.encode7(pol, rec, h2); pi = F.softmax(pol.logits(e2)[0], 0).numpy(); v = float(pi @ R7.qstar(rec, h2, e2.menu))
            out.append(g[q] - R7.LAM + v)
        return np.array(out)

    def exact(hist, enc, new):                          # expectation over the answer, by enumeration
        g, pa = sp.gains(hist); qv = R7.qstar(rec, hist, enc.menu); out = []
        for i, q in enumerate(enc.menu):
            if q == R7.STOP:
                out.append(0.0); continue
            v = 0.0
            for a in range(pa.shape[1]):
                h2 = hist + ((q, a),)
                if pa[q, a] > 0 and len(h2) < R7.CAP:
                    e2 = R7.encode7(pol, rec, h2); pi = F.softmax(pol.logits(e2)[0], 0).numpy()
                    v += pa[q, a] * (float(pi @ R7.qstar(rec, h2, e2.menu)) - (sp.Q(h2)[1] if new else 0.0))
            out.append((qv[i] if new else g[q] - R7.LAM) + v)
        return np.array(out)
    for hist in ((), ((0, 1),)):
        enc = R7.encode7(pol, rec, hist); n = 3000
        xo = np.array([old(hist, enc, np.random.default_rng(i)) for i in range(n)])
        xn = np.array([R7.q_pi(pol, rec, hist, enc, np.random.default_rng(10 ** 6 + i)).numpy() for i in range(n)], dtype=float)
        assert np.allclose(exact(hist, enc, True), exact(hist, enc, False), atol=1e-9)        # same target exactly
        se = np.sqrt(xo.var(0) / n + xn.var(0) / n)
        assert (np.abs(xo.mean(0) - xn.mean(0)) <= 4 * se + 1e-6).all()                       # and by sampling
        assert np.allclose(xn.mean(0), exact(hist, enc, True), atol=4 * xn.std(0).max() / np.sqrt(n) + 1e-6)
        assert xn.var(0).sum() < 0.5 * xo.var(0).sum()
        best = int(np.argmax(exact(hist, enc, True)))                                           # which question the target favours
        assert (xn.argmax(1) != best).mean() <= (xo.argmax(1) != best).mean()


def test_evaluate7_new_measures_on_stubs(stubbed):
    ev = R7.evaluate7(Stub(oracle), RECS, n_boot=50)
    for k in ("eta_J_noctx", "eta_J_ablind", "eta_J_follow", "root_top1", "root_regret", "J_minus_ref", "J_minus_noctx", "J_minus_ablind"):
        assert k in ev and f"{k}_ci" in ev
    for x in ev["rows"]:                                # the planner's own choices: optimal, also without the opening
        assert abs(x["J"] - x["J_star"]) < 1e-9 and abs(x["J_noctx"] - x["J"]) < 1e-12 and abs(x["J_follow"] - x["J_star"]) < 1e-9
        assert x["root_top1"] == 1.0 and abs(x["root_regret"]) < 1e-12
        assert x["J_ablind"] < x["J"] - 0.05            # adapting matters in these worlds, so the answer-blind version loses
        assert x["sub"] in ("lonely", "adhd", "anxiety")
    ev2 = R7.evaluate7(Stub(menu_only), RECS, n_boot=50)    # scores ignore every answer and the opening
    for x in ev2["rows"]:
        assert x["J_ablind"] == x["J"] and x["J_noctx"] == x["J"]
        assert x["root_regret"] >= 0 and (x["root_regret"] > 0) == (x["root_top1"] == 0.0)
    assert any(x["root_regret"] > 0 for x in ev2["rows"])
    ev3 = R7.evaluate7(Stub(lambda e: menu_only(e) if e.noctx else oracle(e)), RECS, n_boot=50)   # uses the opening
    assert all(x["J_noctx"] < x["J"] - 0.05 for x in ev3["rows"]) and ev3["J_minus_noctx"] > 0
    ev4 = R7.evaluate7(Stub(oracle), RECS, n_boot=50, use_model=False)
    assert np.isnan(ev4["eta_J"]) and np.isnan(ev4["eta_J_ablind"]) and np.isnan(ev4["root_top1"]) and ev4["eta_J_greedy"] > 0
    assert not any(R7.criteria7(ev4)["all"][f"{k}_pass"] for k in ("a", "a2", "c"))
    ev5 = R7.evaluate7(Stub(oracle), RECS, n_boot=50, full=False)
    assert "eta_J_ablind" not in ev5 and "J_ablind" not in ev5["rows"][0]


def _row7(post, J, ref, noctx, ablind):
    return {"post": post, "J": J, "J_ref": ref, "J_noctx": noctx, "J_ablind": ablind, "J_follow": J, "J_star": 1.0, "J_greedy": 0.95,
            "J_fixed": 0.85, "J_rule": 0.6, "n": 2, "n_ref": 2, "n_star": 2, "n_fixed": 2, "cap": 0.0, "info": 1.5, "info_star": 1.6,
            "root_top1": 1.0, "root_regret": 0.0}


def test_criteria7_structure():
    rows = [_row7(f"s{i}", 0.9 + 0.01 * (i % 3), 0.7, 0.8, 0.85) for i in range(12) for _ in range(2)]
    ev = R7.summarize7(rows, n_boot=100); held = R7.summarize7(rows[:8], n_boot=100)
    c = R7.criteria7(ev, held)
    for s in ("all", "held_out"):
        for k in ("a", "a2", "c"):
            assert c[s][f"{k}_pass"] and c[s][f"{k}_ci"][0] > 0
        assert set(c[s]["descriptive"]) == {"rule", "rule_ci", "eta_adapt", "eta_adapt_ci"}
    assert c["d_pass"] and abs(c["all"]["a_J_minus_ref"] - (np.mean([x["J"] for x in rows]) - 0.7)) < 1e-12
    bad = [dict(x, J_ablind=x["J"]) for x in rows]                     # no gain over the answer-blind version: (c) and (d) fail
    c2 = R7.criteria7(R7.summarize7(bad, n_boot=100), R7.summarize7(bad[:8], n_boot=100))
    assert not c2["all"]["c_pass"] and c2["all"]["a_pass"] and not c2["d_pass"]
    assert "held_out" not in R7.criteria7(ev) and "d_pass" not in R7.criteria7(ev, None)


# ---------------------------------------------------------------- the generative policy on a tiny model
def tiny_base(seed=0):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP[0]); cfg = AutoConfig.from_pretrained(SNAP[0])
    cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads = 2, 64, 128, 4
    cfg.num_key_value_heads = 2 if QWEN else 4
    cfg.layer_types = (cfg.layer_types[:2] if getattr(cfg, "layer_types", None) else None) if QWEN else ["sliding_attention", "full_attention"]
    torch.manual_seed(seed); return AutoModelForCausalLM.from_config(cfg).float(), tok


def tiny(mode="lm", lora_std=0.0, seed=0):
    from peft import LoraConfig, get_peft_model
    m, tok = tiny_base(seed)
    m = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    for n, p in m.named_parameters():
        if "lora_B" in n and lora_std:
            torch.nn.init.normal_(p, std=lora_std)
    pol = B.Policy(m, tok, "cpu", mode=mode); pol.tau_ref = 0.5
    return pol


@needs_tok
def test_lm_policy_starts_at_pi_ref():
    pol = tiny("lm")
    for r in RECS[:2]:
        for hist in ((), ((1, 0),)):
            enc = R7.encode7(pol, r, hist)
            with torch.no_grad():
                s, b = pol.logits(enc)
            assert b is None and (s - pol.ref_logits(enc)).abs().max() < 1e-4


@needs_tok
@pytest.mark.parametrize("chunk", [None, 2])
def test_lm_scores_equal_full_sequences_and_gradients_reach_lora(chunk):
    pol = tiny("lm", lora_std=0.02); pol.cand_chunk = chunk
    e = R7.encode7(pol, RECS[0], ()); enc = B.Encoded(e.prefix, e.cands[:5], e.menu[:5])
    inner, lm_head = pol._parts(); params = [p for n, p in pol.model.named_parameters() if "lora" in n]
    tl = pol.token_lp(enc); g1 = torch.autograd.grad(tl.sum(), params)
    full = torch.stack([lm_head(inner(input_ids=torch.tensor([enc.prefix + c])).last_hidden_state)[0].float().log_softmax(-1)
                        [len(enc.prefix) - 1:-1].gather(-1, torch.tensor(c)[:, None]).mean() for c in enc.cands])
    assert torch.allclose(tl.detach(), full.detach(), atol=1e-5)
    assert torch.allclose(pol.logits(enc)[0].detach(), full.detach() / pol.tau_ref, atol=1e-4)
    g2 = torch.autograd.grad(full.sum(), params)
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-3)
    assert sum(float(g.abs().sum()) for g in g1) > 0
    with torch.no_grad():                                 # the frozen base (adapters off) differs once LoRA is non-zero
        assert (pol.lm_mean_lp(B.Encoded(e.prefix, e.cands[:5], e.menu[:5])) - tl.detach()).abs().max() > 1e-6


@needs_tok
@pytest.mark.parametrize("method", ["spi", "distill"])
def test_lm_training_step_with_generation_term(method):
    pol = tiny("lm"); rec = RECS[0]
    l0, s0 = R7.episode_loss7(pol, rec, method, np.random.default_rng(1), B.RefCache(), gen_weight=0.0)
    l1, s1 = R7.episode_loss7(pol, rec, method, np.random.default_rng(1), B.RefCache(), gen_weight=1.0)
    assert s0["gen"] == 0 and s1["gen"] > 0 and s0["states"] == s1["states"]          # mean token log-probs are negative
    assert abs(float((l1 - l0).detach()) - s1["gen"]) < 1e-4 * max(1.0, s1["gen"])
    before = [p.detach().clone() for n, p in pol.model.named_parameters() if "lora" in n]
    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad and p is not pol.head.weight and p is not pol.head.bias], lr=1e-3)
    l1.backward()
    assert pol.head.weight.grad is None                       # lm mode: the head is unused
    opt.step()
    after = [p.detach() for n, p in pol.model.named_parameters() if "lora" in n]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    with torch.no_grad():                                     # trained: no longer the reference policy
        enc = R7.encode7(pol, rec, ()); assert (pol.logits(enc)[0] - pol.ref_logits(enc)).abs().max() > 1e-6


@needs_tok
@pytest.mark.parametrize("method", ["spi", "distill"])
def test_backward_one_state_at_a_time_gives_the_same_gradient(method):
    pol = tiny("lm", lora_std=0.02); params = [p for n, p in pol.model.named_parameters() if "lora" in n]; n_states = []
    for seed in range(3):
        loss, st = R7.episode_loss7(pol, RECS[2], method, np.random.default_rng(seed), B.RefCache())
        g1 = torch.autograd.grad(loss, params); acc = [torch.zeros_like(p) for p in params]; calls = []

        def bw(l):
            calls.append(1)
            for x, g in zip(acc, torch.autograd.grad(l, params)):
                x += g
        loss2, st2 = R7.episode_loss7(pol, RECS[2], method, np.random.default_rng(seed), B.RefCache(), backward=bw)
        for x, g in zip(acc, torch.autograd.grad(loss2, params)):
            x += g
        assert len(calls) == st["states"] - 1 and st2["states"] == st["states"] and abs(st["loss"] - st2["loss"]) < 1e-4
        for x, y in zip(g1, acc):
            assert torch.allclose(x, y, atol=1e-6, rtol=1e-4)
        n_states.append(st["states"])
    assert max(n_states) > 1


@needs_tok
def test_head_mode_ignores_the_generation_term():
    pol = tiny("head"); _, st = R7.episode_loss7(pol, RECS[1], "distill", np.random.default_rng(0), B.RefCache(), gen_weight=1.0)
    assert st["gen"] == 0.0


@needs_tok
def test_encode7_hides_the_opening_in_its_own_cache_entry():
    pol = tiny("lm"); r = RECS[0]; e = R7.encode7(pol, r, ((0, 1),)); n = R7.encode7(pol, r, ((0, 1),), noctx=True)
    t, tn = pol.tok.decode(e.prefix), pol.tok.decode(n.prefix)
    assert r["opening_text"] in t and r["opening_text"] not in tn and R7.NOCTX_TEXT in tn and R7.NOCTX_TEXT not in t
    assert e is not n and e.menu == n.menu and e.cands == n.cands and R7.encode7(pol, r, ((0, 1),), noctx=True) is n
    assert r["questions"][0]["text"] in tn


@needs_tok
def test_cached_states_keep_their_record_so_ids_are_not_reused():
    """Caches are keyed by id(rec). A freed record's id can be reused by a record loaded later (files loaded in turn, as in
    the trainer's final evaluation), which would then get the old record's prompt, menu and scores. So every cache entry
    keeps its record alive: the encoded states, RefCache and the planners."""
    import gc
    pol = tiny("lm"); rc = B.RefCache(); old = make_rec("old"); rid = id(old)
    encs = [pol.encode(old, ()), R7.encode7(pol, old, ()), R7.encode7(pol, old, (), noctx=True)]
    rc.get(pol, old, (), encs[1]); R7.PLAN(old); del old, encs; gc.collect()
    assert len(pol._enc) == 3 and all(id(e.rec) == rid for e in pol._enc.values())
    assert all(id(v[0]) == rid for v in rc.d.values()) and id(R7.PLAN.d[rid][0]) == rid


@needs_tok
def test_generate_and_free_generation():
    pol = tiny("lm"); r = RECS[0]
    a, b = pol.generate(r, (), max_new_tokens=6, base=True), pol.generate(r, (), max_new_tokens=6)
    assert isinstance(a, str) and a == b                     # LoRA at zero: the trained model is the base model
    rows, summ = R7.free_generation7(pol, RECS[:2], 2, np.random.default_rng(0), max_new_tokens=4)
    assert {x["state"] for x in rows} <= {"root", "after1"} and rows[0]["state"] == "root"
    for x in rows:
        assert set(x) == {"post", "state", "hist", "base", "trained"} and len(x["hist"]) == (x["state"] == "after1")
    assert set(summ) == {"base", "trained"} and summ["base"]["n"] == len(rows)
    assert set(summ["base"]) == {"n", "share_question_mark", "mean_words", "share_menu_exact", "share_stop_exact"}


@needs_tok
def test_evaluate7_on_the_model():
    pol = tiny("lm"); ev = R7.evaluate7(pol, RECS[:2], n_boot=20)
    assert abs(ev["eta_J"] - ev["eta_J_ref"]) < 1e-9 and abs(ev["J_minus_ref"]) < 1e-9              # untrained: the model is pi_ref
    assert 0 <= ev["root_top1"] <= 1 and ev["root_regret"] >= 0 and ev["eta_J_follow"] <= 1 + 1e-9
    assert set(R7.criteria7(ev)["all"]) >= {"a_pass", "a2_pass", "c_pass", "descriptive"}


# ---------------------------------------------------------------- the trainer: lm mode resumes exactly
@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    if not SNAP:
        pytest.skip("no cached tokenizer")
    d = tmp_path_factory.mktemp("tiny_lm"); m, tok = tiny_base(); m.save_pretrained(d); tok.save_pretrained(d)
    data = tmp_path_factory.mktemp("v7data")                  # synthetic records only
    subs = ["lonely", "adhd", "anxiety", "ptsd"]; doms = ["romantic", "family", "work_school"]
    orders = [tuple(np.random.default_rng(i).permutation(6)) for i in range(16)]
    for name, idx in (("v7_train.jsonl", range(0, 10)), ("v7_val.jsonl", range(10, 13)), ("v7_test.jsonl", range(13, 16))):
        with open(data / name, "w") as f:
            for i in idx:
                f.write(json.dumps(make_rec(f"p{i}", subs[i % 4], doms[i % 3], [int(x) for x in orders[i]])) + "\n")
    return d, data


def run(args):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    p = subprocess.run([sys.executable, str(TRAIN)] + args, capture_output=True, text=True, env=env, timeout=3000)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


def test_lm_mode_run_resumes_exactly(tiny_dir, tmp_path):
    from safetensors.torch import load_file
    model, data = tiny_dir
    common = ["--model", str(model), "--arm", "A", "--env", "v7", "--device", "cpu", "--dtype", "fp32", "--smoke", "--tau-ref", "0.5",
              "--max-episodes", "8", "--ckpt-every", "8", "--save-every", "4", "--cand-chunk", "4", "--data-dir", str(data),
              "--holdout-subs", "ptsd", "--free-gen", "2"]
    out = run(common + ["--out", str(tmp_path / "straight")])
    assert "V7 RESULTS" in out and "FREE GENERATION" in out and '"gen"' in out
    meta = json.load(open(tmp_path / "straight" / "meta.json")); assert meta["args"]["policy"] == "lm" and meta["train"] == 8   # ptsd left out
    out = run(common + ["--out", str(tmp_path / "cut"), "--stop-after", "4"])
    assert "STOPPED after episode 4" in out
    out = run(common + ["--out", str(tmp_path / "cut"), "--resume"])
    assert "RESUMED after episode 4" in out
    wa, wb = (load_file(str(tmp_path / d / "last" / "lora" / "adapter_model.safetensors")) for d in ("straight", "cut"))
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
    ra, rb = (json.load(open(tmp_path / d / "test_results.json")) for d in ("straight", "cut"))
    assert ra == rb and ra["policy"] == "lm" and ra["held_out_subreddits"] == ["ptsd"] and ra["held_out_n"] == 1
    assert "held_out" in ra["criteria"] and "free_generation" in ra and "J_minus_ablind" in ra["summary"]
    fa, fb = (open(tmp_path / d / "free_generation.jsonl").read() for d in ("straight", "cut"))
    assert fa == fb and fa.count("\n") >= 2

"""Tests for belief-testing question-selection training (src/pals/belief_rl.py)."""
import glob
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pals import belief_rl as B

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/belief/private/build5/v5_test.jsonl"
INDEX = ROOT / "data/belief/openings_index.json"
SNAP = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/")))
needs_data = pytest.mark.skipif(not DATA.exists(), reason="private dataset not present")
needs_tok = pytest.mark.skipif(not SNAP, reason="Qwen2.5-0.5B tokenizer not cached")


@pytest.fixture(scope="module")
def recs():
    return B.load_records(DATA)[:24]


@pytest.fixture(scope="module")
def tiny():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP[0]); cfg = AutoConfig.from_pretrained(SNAP[0])
    cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads = 2, 64, 128, 4, 2
    cfg.layer_types = cfg.layer_types[:2] if getattr(cfg, "layer_types", None) else None
    torch.manual_seed(0); m = AutoModelForCausalLM.from_config(cfg).float()
    m = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    for n, p in m.named_parameters():                                   # make LoRA B non-zero so gradients are informative
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    return B.Policy(m, tok, "cpu", belief=True)


@needs_data
def test_exact_values_reproduce_the_planner(recs):
    for r in recs:
        assert abs(B.value_of(r, B.oracle_choice) - r["adaptive"]) < 1e-5
        assert abs(B.value_of(r, B.greedy_choice) - r["greedy"]) < 1e-5
        assert B.random_value(r) <= r["fixed"] + 1e-9 <= r["adaptive"] + 2e-9


@needs_data
def test_diagnostic_histories_are_answer_dependent(recs):
    for r in recs:
        for d in B.diagnostic_histories(r):
            row = B.r2_row(r, *d["hist"][0]); ms = [q for q in B.menu(r, d["hist"])]
            assert max(ms, key=lambda q: row[q]) != d["fixed"] and d["v_star"] - row[d["fixed"]] >= 0.02 - 1e-12


@needs_data
def test_posteriors_rebuild_the_recorded_world(recs):
    post = B.Posteriors()
    for r in recs[:6]:
        p, valid = post(r, ())
        assert abs(p.sum() - 1) < 1e-9 and (p[~valid] == 0).all()
        verdict = p.reshape(3, -1).sum(1)
        assert np.allclose(verdict, r["root_marginals"]["verdict"], atol=2e-6)


@needs_data
def test_split_drops_contaminated_lead_in_and_is_disjoint():
    recs = B.load_records(DATA)
    tr, va, dropped = B.split_train_val(recs, INDEX)
    assert len(tr) + len(va) + dropped == len(recs)
    assert not ({r["post"] for r in tr} & {r["post"] for r in va})


def test_epg_moves_probability_toward_better_questions():
    logits = torch.zeros(3, requires_grad=True); Q = torch.tensor([0.1, 0.5, 0.2])
    loss = B.epg_loss(F.log_softmax(logits, 0), Q, F.log_softmax(torch.zeros(3), 0), kl=0.0, ent=0.0); loss.backward()
    assert logits.grad[1] < 0 < logits.grad[0] and logits.grad[2] > 0                # descending raises question 1


def test_epg_matches_the_all_action_gradient():
    logits = torch.randn(5, requires_grad=True); Q = torch.rand(5)
    B.epg_loss(F.log_softmax(logits, 0), Q, F.log_softmax(logits.detach(), 0), kl=0.0, ent=0.0).backward()
    pi = F.softmax(logits.detach(), 0); A = Q - (pi * Q).sum()
    expected = -(pi * A - pi * (pi * A).sum())                                        # -d/dlogits sum_q pi(q) A(q)
    assert torch.allclose(logits.grad, expected, atol=1e-6)


def test_distill_target_and_belief_loss():
    t = B.distill_target(torch.log(torch.tensor([0.5, 0.5])), torch.tensor([0.0, 0.02]), tau=0.02)
    assert torch.allclose(t, torch.tensor([1 / (1 + np.e), np.e / (1 + np.e)], dtype=torch.float32), atol=1e-6)
    valid = torch.tensor([True, True, False]); p = torch.tensor([0.5, 0.5, 0.0])
    assert abs(float(B.belief_loss(torch.zeros(3), p, valid)) - 1.0) < 1e-6          # uniform over 2 valid = 1 bit


@needs_data
@needs_tok
def test_cached_scoring_equals_full_sequences_including_gradients(tiny, recs):
    pol = tiny; r = recs[0]; e = pol.encode(r, ()); enc = B.Encoded(e.prefix, e.cands[:4], e.menu[:4])
    inner, lm_head = pol._parts()
    # frozen base preference (adapters off) equals full-sequence scoring
    lp = pol.lm_mean_lp(enc)
    with pol.model.disable_adapter(), torch.no_grad():
        full = torch.stack([lm_head(inner(input_ids=torch.tensor([enc.prefix + c])).last_hidden_state)[0].float().log_softmax(-1)
                            [len(enc.prefix) - 1:-1].gather(-1, torch.tensor(c)[:, None]).mean() for c in enc.cands])
    assert torch.allclose(lp, full, atol=1e-5)
    # LoRA hidden states and their gradients equal the full-sequence path
    torch.nn.init.normal_(pol.head.weight, std=0.1)
    params = [p for n, p in pol.model.named_parameters() if "lora" in n]
    hid, _ = pol.hidden(enc); g1 = torch.autograd.grad(pol.head(hid).sum(), params)
    hfull = torch.stack([inner(input_ids=torch.tensor([enc.prefix + c])).last_hidden_state[0, -1].float() for c in enc.cands])
    assert torch.allclose(hid.detach(), hfull.detach(), atol=1e-4)
    g2 = torch.autograd.grad(pol.head(hfull).sum(), params)
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-3)
    torch.nn.init.zeros_(pol.head.weight)


@needs_data
@needs_tok
def test_policy_starts_at_the_reference(tiny, recs):
    pol = tiny; enc = pol.encode(recs[2], ()); s, _ = pol.logits(enc)
    assert torch.allclose(F.log_softmax(s.detach(), 0), F.log_softmax(pol.ref_logits(enc), 0), atol=1e-6)


@needs_data
@needs_tok
@pytest.mark.parametrize("method,belief", [("epg", False), ("spi", False), ("distill", False), ("epg", True), ("spi", True)])
def test_one_training_step_runs_and_changes_parameters(tiny, recs, method, belief):
    pol = tiny; rng = np.random.default_rng(0); cache = B.RefCache(); posts = B.Posteriors() if belief else None
    before = [p.detach().clone() for n, p in pol.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=1e-3)
    loss, st = B.episode_loss(pol, recs[1], method, rng, cache, posts=posts)
    assert torch.isfinite(loss); loss.backward(); opt.step(); opt.zero_grad()
    after = [p.detach() for n, p in pol.named_parameters() if p.requires_grad]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    if belief:
        assert st["belief_bits"] > 0


@needs_data
@needs_tok
def test_evaluate_reports_protocol_metrics(tiny, recs):
    out = B.evaluate(tiny, recs[:3], n_boot=50)
    for k in ("eta_J", "eta_J_greedy", "eta_adapt_J", "diag_reg_model", "diag_reg_fixed"):
        assert k in out
    assert out["eta_J_greedy"] <= 1 + 1e-9 and out["eta_J_random"] < out["eta_J_greedy"]


@needs_data
@needs_tok
def test_hypothesis_analyses_run(tiny, recs):
    pts = B.contrast_points(tiny, recs[:6]); res = B.contrast_summary(pts, n_boot=50)
    assert set(res) == set(B.CONTRASTS) and res["H1"]["n"] > 0
    allrecs = B.load_records(DATA)[:40]
    torch.nn.init.zeros_(tiny.head.weight); torch.nn.init.zeros_(tiny.head.bias)    # earlier tests train the shared head
    h2 = B.h2_pairs(tiny, allrecs, n_boot=50)
    assert h2["pairs"] > 0 and 0 <= h2["tv_ref"] <= 1 and abs(h2["tv_model"] - h2["tv_ref"]) < 1e-6   # untrained head: model = ref


def test_contrast_summary_on_synthetic_points():
    pts = [("a", d, 2 * d, 1.0) for d in np.linspace(-0.1, 0.1, 21)] + [("b", d, 2 * d, 1.0) for d in np.linspace(-0.1, 0.1, 21)]
    r = B.contrast_summary({"H1": pts}, n_boot=50)["H1"]
    assert abs(r["slope"] - 2) < 1e-9 and r["regret_bits"] == 0 and abs(r["asymmetry"]) < 1e-12


def test_criteria_on_synthetic_rows():
    rows = []
    for i in range(12):
        for j in range(3):
            rows.append({"post": f"s{i}", "J": 0.95, "J_rule": 0.85, "J_star": 1.0, "J_fixed": 0.9, "reg_model": [(1.0, 0.01)], "reg_fixed": [(1.0, 0.10)]})
    c = B.criteria({"rows": rows}, {"rows": rows[:9]}, n_boot=100)
    assert c["all"]["a_pass"] and c["all"]["b_pass"] and c["all"]["c_pass"] and c["d_pass"]
    assert abs(c["all"]["b_eta_adapt"] - 0.5) < 1e-9 and abs(c["all"]["c_regret_fixed_minus_model"] - 0.09) < 1e-9
    bad = [dict(r, J=0.88) for r in rows]
    assert not B.criteria({"rows": bad}, n_boot=100)["all"]["b_pass"]


@needs_data
@needs_tok
def test_encode_cache_is_bounded_and_never_loses_the_new_entry(tiny, recs):
    """Regression test: the old cache cleared itself right after inserting (KeyError at about 20,000 states)."""
    old = tiny.enc_max; tiny.enc_max = 3; tiny._enc.clear()
    for r in recs[:4]:
        e = tiny.encode(r, ()); assert e.menu and len(tiny._enc) <= 3
        for q in B.menu(r, ())[:3]:
            e = tiny.encode(r, ((q, 0),)); assert e.menu and len(tiny._enc) <= 3
    rc = B.RefCache(max_items=2)
    for r in recs[:3]:
        rc.get(tiny, r, (), tiny.encode(r, ()))
    assert len(rc.d) == 2
    tiny.enc_max = old


def test_spi_target_is_the_maximiser_of_the_epg_objective():
    """Amendment 6: the policy-iteration target is the point where the pre-registered EPG objective's gradient is zero."""
    g = torch.Generator().manual_seed(0)
    Q = torch.rand(12, generator=g) * 0.003; lr = torch.log_softmax(torch.randn(12, generator=g) * 2, 0)   # gaps the target resolves
    target = B.spi_target(lr, Q, kl=0.05, ent=0.01, adv_scale=50.0)
    assert torch.allclose(target, torch.softmax((50.0 * Q + 0.05 * lr) / 0.06, 0))
    s = torch.log_softmax((50.0 * Q + 0.05 * lr) / 0.06, 0).clone().requires_grad_(True)
    B.epg_loss(torch.log_softmax(s, 0), Q, lr, kl=0.05, ent=0.01, adv_scale=50.0).backward()
    assert s.grad.abs().max() < 1e-4
    s2 = (s.detach() + 0.3 * torch.randn(12, generator=g)).requires_grad_(True)       # away from it the gradient is not 0
    B.epg_loss(torch.log_softmax(s2, 0), Q, lr, kl=0.05, ent=0.01, adv_scale=50.0).backward()
    assert s2.grad.abs().max() > 1e3 * s.grad.abs().max() + 1e-4


def test_spi_pulls_a_buried_best_action_back_and_epg_does_not():
    """The softmax-gradient plateau found by the rehearsal: the best action has probability ~1e-17."""
    Q = torch.tensor([0.74, 0.65, 0.60, 0.40]); lr = torch.log_softmax(torch.tensor([-5.0, -1.8, -1.5, -1.0]), 0)
    s0 = torch.tensor([-40.0, 0.0, -3.0, -4.0])
    grads = {}
    for name, fn in (("epg", B.epg_loss), ("spi", B.spi_loss)):
        s = s0.clone().requires_grad_(True); fn(torch.log_softmax(s, 0), Q, lr, adv_scale=50.0).backward(); grads[name] = float(-s.grad[0])
    assert grads["spi"] > 0.9 and abs(grads["epg"]) < 1e-12           # push toward the best action: full vs none


def test_tau_rule_uses_every_root_by_default():
    import inspect
    assert inspect.signature(B.set_tau_ref).parameters["n"].default is None


@needs_data
@needs_tok
@pytest.mark.parametrize("method", ["spi", "distill", "epg"])
def test_extra_second_turn_states(tiny, recs, method):
    """extra2 trains more second-turn states, after first questions other than the visited one; extra2=0 is unchanged."""
    torch.nn.init.normal_(tiny.head.weight, std=0.1)
    a, sa = B.episode_loss(tiny, recs[0], method, np.random.default_rng(3), B.RefCache(), adv_scale=50.0)
    b, sb = B.episode_loss(tiny, recs[0], method, np.random.default_rng(3), B.RefCache(), adv_scale=50.0, extra2=0)
    assert sa["n_turn2"] == sb["n_turn2"] == 1 and torch.allclose(a, b)
    c, sc = B.episode_loss(tiny, recs[0], method, np.random.default_rng(3), B.RefCache(), adv_scale=50.0, extra2=3)
    assert sc["n_turn2"] == 4 and torch.isfinite(c)
    g = torch.autograd.grad(c, [p for p in tiny.parameters() if p.requires_grad], allow_unused=True)
    assert any(x is not None and x.abs().sum() > 0 for x in g)
    torch.nn.init.zeros_(tiny.head.weight)

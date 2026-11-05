"""The training code on the real OLMo-3 architecture (a tiny model built from the cached OLMo-3-7B-Instruct config):
sliding-window and full-attention layers, the OLMo tokenizer and chat template, LoRA on all seven projections,
chunked candidate scoring, and bf16."""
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
SNAP = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Instruct/snapshots/*/")))
pytestmark = pytest.mark.skipif(not (SNAP and DATA.exists()), reason="OLMo config or private data missing")
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def tiny_olmo(dtype=torch.float32, seed=0):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP[0]); cfg = AutoConfig.from_pretrained(SNAP[0])
    cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads = 2, 64, 128, 4, 4
    cfg.layer_types = ["sliding_attention", "full_attention"]
    torch.manual_seed(seed); m = AutoModelForCausalLM.from_config(cfg).to(dtype)
    m = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=TARGETS))
    for n, p in m.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    return B.Policy(m, tok, "cpu", belief=True)


@pytest.fixture(scope="module")
def recs():
    return B.load_records(DATA)[:6]


@pytest.fixture(scope="module")
def pol():
    return tiny_olmo()


def full_reference(pol, enc):
    inner, lm_head = pol._parts()
    with pol.model.disable_adapter(), torch.no_grad():
        lp = torch.stack([lm_head(inner(input_ids=torch.tensor([enc.prefix + c])).last_hidden_state)[0].float().log_softmax(-1)
                          [len(enc.prefix) - 1:-1].gather(-1, torch.tensor(c)[:, None]).mean() for c in enc.cands])
    hid = torch.stack([inner(input_ids=torch.tensor([enc.prefix + c])).last_hidden_state[0, -1].float() for c in enc.cands])
    return lp, hid


def test_lora_attaches_to_all_seven_projections(pol):
    names = {n.split(".")[-4] for n, _ in pol.model.named_parameters() if "lora_A" in n}   # ...q_proj.lora_A.default.weight
    assert set(TARGETS) <= names


@pytest.mark.parametrize("chunk", [None, 2, 3])
def test_chunked_scoring_equals_full_sequences(pol, recs, chunk):
    pol.cand_chunk = chunk; e = pol.encode(recs[0], ()); enc = B.Encoded(e.prefix, e.cands[:5], e.menu[:5])
    lp_ref, hid_ref = full_reference(pol, enc)
    assert torch.allclose(pol.lm_mean_lp(enc), lp_ref, atol=1e-5)
    torch.nn.init.normal_(pol.head.weight, std=0.1)
    params = [p for n, p in pol.model.named_parameters() if "lora" in n]
    hid, _ = pol.hidden(enc); assert torch.allclose(hid.detach(), hid_ref.detach(), atol=1e-4)
    g1 = torch.autograd.grad(pol.head(hid).sum(), params); g2 = torch.autograd.grad(pol.head(hid_ref).sum(), params)
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-3)
    torch.nn.init.zeros_(pol.head.weight); pol.cand_chunk = None


def test_chat_template_and_history(pol, recs):
    r = recs[1]; e0 = pol.encode(r, ()); e1 = pol.encode(r, ((0, 0),))
    text = pol.tok.decode(e1.prefix)
    assert text.count("<|im_start|>assistant") == 2 and r["questions"][0]["text"] in text and len(e1.menu) == len(e0.menu) - 1


def test_bf16_scores_close_to_fp32(recs):
    p32, p16 = tiny_olmo(torch.float32), tiny_olmo(torch.bfloat16)
    e = p32.encode(recs[2], ()); enc32 = B.Encoded(e.prefix, e.cands[:6], e.menu[:6]); enc16 = B.Encoded(e.prefix, e.cands[:6], e.menu[:6])
    a, b = p32.lm_mean_lp(enc32), p16.lm_mean_lp(enc16)
    assert (a - b).abs().max() < 0.05 * a.abs().max()                                 # bf16 rounding only
    assert (torch.argsort(a) == torch.argsort(b)).float().mean() > 0.6


@pytest.mark.parametrize("method,belief", [("epg", False), ("spi", False), ("distill", False), ("epg", True), ("spi", True)])
def test_training_step_on_olmo(recs, method, belief):
    p = tiny_olmo(); p.cand_chunk = 4; rng = np.random.default_rng(0); posts = B.Posteriors() if belief else None
    before = [x.detach().clone() for x in p.parameters() if x.requires_grad]
    opt = torch.optim.AdamW([x for x in p.parameters() if x.requires_grad], lr=1e-3)
    loss, st = B.episode_loss(p, recs[3], method, rng, B.RefCache(), posts=posts, adv_scale=50.0)
    assert torch.isfinite(loss); loss.backward(); opt.step()
    assert any(not torch.equal(a, b.detach()) for a, b in zip(before, [x for x in p.parameters() if x.requires_grad]))


def test_policy_starts_at_reference_and_evaluates(pol, recs):
    enc = pol.encode(recs[4], ()); s, _ = pol.logits(enc)
    assert torch.allclose(F.log_softmax(s.detach(), 0), F.log_softmax(pol.ref_logits(enc), 0), atol=1e-6)
    out = B.evaluate(pol, recs[:2], n_boot=20)
    assert 0 <= out["eta_J"] <= 1.0 + 1e-9

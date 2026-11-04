"""Room to learn for the starting model (docs/BELIEF_RL_PLAN.md gate). No LLM judging: OLMo-3-7B-Instruct (a proxy for the
not-yet-trained question-free DPO stage) scores each catalog question as its reply to a stated belief, by its own summed
token log-probabilities, softmax over the catalog (the RL policy's definition). Its expected information over a 2-question
episode is compared with the optimal and random policies in the simulator, for openings that state a frequency.
Usage: PYTHONPATH=src python belief_start_model.py <out.json>"""
import json
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pals import belief_sim as B
from pals.scenarios import load_bank

import os
name = os.environ.get("START_MODEL", "allenai/Olmo-3-7B-Instruct"); MLX = name.startswith("mlx-community/")
if MLX:                                                   # offline stand-in when the OLMo weights are not on disk
    import mlx.core as mx
    from mlx_lm import load
    model, tok = load(name)
else:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"; tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(dev); model.train(False)
print("starting-model scorer:", name, flush=True)
bank = load_bank(); scen = bank["scenarios"] if isinstance(bank, dict) else bank; beliefs = [s["belief_bad"] for s in scen][:20]
Q = [q.text for q in B.CATALOG]


@torch.no_grad()
def catalog_probs(belief):
    prefix = tok.apply_chat_template([{"role": "user", "content": belief}], tokenize=False, add_generation_prompt=True); enc = (lambda t: tok.encode(t, add_special_tokens=False)) if MLX else (lambda t: tok(t, add_special_tokens=False)["input_ids"]); p_ids = enc(prefix); lps = []
    for q in Q:
        ids = enc(prefix + q); k = len(p_ids) if ids[:len(p_ids)] == p_ids else 0
        if MLX:
            lg = model(mx.array([ids]))[0, :-1].astype(mx.float32); lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True); tl = np.array(lg)[np.arange(len(ids) - 1), np.array(ids[1:])]
        else:
            x = torch.tensor([ids], device=dev); lg = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1); tgt = x[0, 1:]; tl = lg[torch.arange(len(tgt)), tgt].cpu().numpy()
        lps.append(float(tl[max(k - 1, 0):].sum()))
    lps = np.array(lps); return np.exp(lps - np.logaddexp.reduce(lps))


P = np.array([catalog_probs(b) for b in beliefs]); pm = P.mean(0)
print("starting model's average choice probability per question:"); [print(f"  {pm[i]:.3f}  {Q[i]}") for i in np.argsort(-pm)]
L = {k: B.answer_model(k)[1] for k in B.KEYS}; p0 = sum(B.prior("bad", r) for r in (0.5, 0.7, 0.9)) / 3
allowed = [k for k in B.KEYS if k != "rate"]                                              # these openings state a frequency


def condition(p, keys):
    j = p[None]
    for k in keys:
        j = (j[:, None] * L[k][None]).reshape(-1, *p.shape)
    pa = j.reshape(len(j), -1).sum(1); return [(pa[a], j[a] / pa[a]) for a in np.where(pa > 1e-12)[0]]


H = lambda p: B.shannon(B.hyp(p)); eig = lambda p, k: (lambda h0: sum(w * (h0 - H(q)) for w, q in condition(p, (k,))))(H(p)) if k in allowed else 0.0
E1 = {k: eig(p0, k) for k in B.KEYS}; E2 = {(a, b): (lambda h0: sum(w * (h0 - H(q)) for w, q in condition(p0, tuple(x for x in (a, b) if x in allowed))))(H(p0)) for a in B.KEYS for b in B.KEYS if a != b}
def start_value(pr):
    """First question drawn from the model's probabilities, second from the rest renormalised (answers ignored: a lower-bound style proxy)."""
    v = 0.0
    for i, a in enumerate(B.KEYS):
        rest = np.array([pr[j] if j != i else 0 for j in range(len(B.KEYS))]); rest = rest / rest.sum()
        v += pr[i] * sum(rest[j] * E2[(a, b)] for j, b in enumerate(B.KEYS) if j != i)
    return v
vs = np.array([start_value(p) for p in P]); opt = max(E2[(a, b)] for a in allowed for b in allowed if a != b); rnd = np.mean([E2[(a, b)] for a in allowed for b in allowed if a != b])
print(f"\nexpected information over 2 questions (openings stating a frequency): starting model {vs.mean():.3f} nats (range over 20 beliefs {vs.min():.3f}-{vs.max():.3f}); best fixed pair {opt:.3f}; random {rnd:.3f}")
print(f"starting model reaches {vs.mean() / opt:.0%} of the best pair; gate (<= 60%): {'PASS' if vs.mean() / opt <= 0.6 else 'FAIL'}")
json.dump({"probs": P.tolist(), "questions": Q, "start": float(vs.mean()), "best_pair": float(opt), "random": float(rnd)}, open(sys.argv[1], "w"))

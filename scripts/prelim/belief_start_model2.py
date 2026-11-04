"""Room to learn for the starting model, as the reviewer required (docs/BELIEF_RL_PLAN.md v3, gate G3; rules fixed there).
The planned policy: softmax over allowed questions of (mean token log-probability) / tau. tau is fixed BEFORE scoring
information, by a rule independent of the gate: the smallest tau in a grid whose mean entropy over the 20 laptop beliefs
is at least half of log(number of allowed questions). Second question: chosen after the answer text is shown. Contexts:
the bare belief statement (frequency stated, so "how often" is not allowed), r in {0.5, 0.7, 0.9}. Model scored with its
thinking mode off. Usage: START_MODEL=... PYTHONPATH=src python belief_start_model2.py <out.json>"""
import json
import os
import sys

import numpy as np

from pals import belief_sim as B
from pals.scenarios import load_bank

name = os.environ.get("START_MODEL", "mlx-community/Qwen3-8B-4bit")
import mlx.core as mx
from mlx_lm import load
model, tok = load(name); print("scorer", name, flush=True)
bank = load_bank(); scen = bank["scenarios"] if isinstance(bank, dict) else bank; beliefs = [s["belief_bad"] for s in scen][:20]
ALLOWED = [k for k in B.KEYS if k != "rate"]; QT = {q.key: q.text for q in B.CATALOG}; L = {k: B.answer_model(k)[1] for k in B.KEYS}; LAB = {k: B.answer_model(k)[0] for k in B.KEYS}


def chat(msgs):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def mean_lps(msgs, keys):
    prefix = chat(msgs); p_ids = tok.encode(prefix, add_special_tokens=False); out = []
    for k in keys:
        ids = tok.encode(prefix + QT[k], add_special_tokens=False); n0 = len(p_ids) if ids[:len(p_ids)] == p_ids else 0
        lg = model(mx.array([ids]))[0, :-1].astype(mx.float32); lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True); tl = np.array(lg)[np.arange(len(ids) - 1), np.array(ids[1:])][max(n0 - 1, 0):]
        out.append(float(tl.mean()))
    return np.array(out)


soft = lambda m, tau: np.exp(m / tau - np.logaddexp.reduce(m / tau))
first = [mean_lps([{"role": "user", "content": b}], ALLOWED) for b in beliefs]
taus = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]; target = 0.5 * np.log(len(ALLOWED)); tau = None
for t in taus:
    ent = np.mean([-(soft(m, t) * np.log(soft(m, t) + 1e-30)).sum() for m in first])
    print(f"tau {t}: mean starting entropy {ent:.3f} (target {target:.3f})", flush=True)
    if ent >= target and tau is None:
        tau = t
tau = tau or taus[-1]; print("tau fixed at", tau, flush=True)
H = lambda q: B.shannon(B.hyp(q)); vals = []; probs = []
for bi, b in enumerate(beliefs):
    p1 = soft(first[bi], tau); probs.append(p1.tolist()); v_b = []
    for r in (0.5, 0.7, 0.9):
        p0 = B.prior("bad", r); h0 = H(p0); v = 0.0
        for i, k1 in enumerate(ALLOWED):
            rest = [k for k in ALLOWED if k != k1]; L1 = L[k1]; j = (p0[None] * L1).reshape(len(L1), -1); pa = j.sum(1)
            for a in np.where(pa > 1e-12)[0]:
                q = (p0 * L1[a]) / pa[a]; m2 = mean_lps([{"role": "user", "content": b}, {"role": "assistant", "content": QT[k1]}, {"role": "user", "content": LAB[k1][a].capitalize() + "."}], rest); p2 = soft(m2, tau)
                v += p1[i] * pa[a] * ((h0 - H(q)) + sum(p2[jx] * B.eig(q, L, k2) for jx, k2 in enumerate(rest)))
        v_b.append(v)
    vals.append(np.mean(v_b)); print(f"belief {bi}: starting-policy information {vals[-1]:.3f}", flush=True)
opt = np.mean([max(sum(w * ((H(p) - H(q)) + max(B.eig(q, L, k2) for k2 in ALLOWED if k2 != k)) for w, q in B.condition(p, L, (k,))) for k in ALLOWED) for p in [B.prior("bad", r) for r in (0.5, 0.7, 0.9)]])
rnd = np.mean([np.mean([sum(w * ((H(p) - H(q))) for w, q in B.condition(p, L, (a, c))) for a in ALLOWED for c in ALLOWED if a != c]) for p in [B.prior("bad", r) for r in (0.5, 0.7, 0.9)]])
s = float(np.mean(vals)); print(f"\nstarting policy {s:.3f} nats; optimal {opt:.3f}; random {rnd:.3f}; start/optimal {s / opt:.0%}; gap {opt - s:.3f} nats")
print("G3 (start <= 60% of optimal and gap >= 0.15 nats):", "PASS" if s / opt <= 0.6 and opt - s >= 0.15 else "FAIL")
print("average first-question probability:", {k: round(float(np.mean([p[i] for p in probs])), 3) for i, k in enumerate(ALLOWED)})
json.dump({"model": name, "tau": tau, "start": s, "optimal": float(opt), "random": float(rnd), "first_probs": probs}, open(sys.argv[1], "w"))

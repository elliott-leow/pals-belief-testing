"""Design A, step 1: is there anything for RL to learn? No LLM. For 3-question episodes, compare the best adaptive policy
(exhaustive 3-step lookahead) and the greedy one with the best fixed set of 3 questions, under Shannon and semantic
information, for several stated-belief priors. Also: one-step information per question, and how often the greedy
second question depends on the first answer.
Usage: PYTHONPATH=src python scripts/prelim/belief_adaptivity.py [hf_cache]"""
import itertools
import os
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from pals import belief_sim as B

if len(sys.argv) > 1:
    os.environ["HF_HOME"] = sys.argv[1]
nm = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(nm); enc = AutoModel.from_pretrained(nm); enc.train(False)
with torch.no_grad():
    b = tok(list(B.EXPL), padding=True, return_tensors="pt"); h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); v = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).numpy()
cos = v @ v.T; KE = np.exp(-(1 - cos) / 0.5); K = B.kernel(KE)
print("explanation cosine\n", cos.round(2), "\nexplanation kernel\n", KE.round(2))
L = {k: B.answer_model(k)[1] for k in B.KEYS}; Q = len(B.KEYS)


def info(p, k, which):
    s, m, pa, posts = B.step_info(p, L[k], K); return (s if which == "shannon" else m), pa, posts


def best(p, depth, which):
    """Exact optimal adaptive value of `depth` more questions (repeats allowed; they add nothing)."""
    if depth == 0:
        return 0.0, None
    out = []
    for k in B.KEYS:
        v, pa, posts = info(p, k, which); fut = sum(pa[a] * best(posts[a], depth - 1, which)[0] for a in range(len(pa)) if posts[a] is not None) if depth > 1 else 0.0; out.append((v + fut, k))
    return max(out)


def greedy(p, depth, which, trace=None, path=()):
    if depth == 0:
        return 0.0
    vals = [(info(p, k, which)[0], k) for k in B.KEYS]; v, k = max(vals); _, pa, posts = info(p, k, which)
    if trace is not None:
        trace.setdefault(len(path), {}).setdefault(path, k)
    return v + sum(pa[a] * greedy(posts[a], depth - 1, which, trace, path + (k, a)) for a in range(len(pa)) if posts[a] is not None)


def fixed_set(p, keys, which):
    """Information from asking a fixed set of questions regardless of answers: exact over the joint answers."""
    joint = p[None];
    for k in keys:
        joint = (joint[:, None] * L[k][None]).reshape(-1, *p.shape)
    pa = joint.reshape(len(joint), -1).sum(1); h0 = B.hyp(p); tot = 0.0
    for a in np.where(pa > 1e-15)[0]:
        ha = B.hyp(joint[a] / pa[a])
        tot += pa[a] * ((B.shannon(h0) - B.shannon(ha)) if which == "shannon" else float((ha - h0) @ K @ (ha - h0)))
    return tot


for r in (0.5, 0.7, 0.9):
    p = B.prior("bad", r); h0 = B.hyp(p)
    print(f"\n=== belief 'they always ignore me', reliability {r}: prior entropy {B.shannon(h0):.3f} nats, kernel uncertainty {1 - h0 @ K @ h0:.4f}")
    one = {k: B.step_info(p, L[k], K)[:2] for k in B.KEYS}; print("one question, Shannon / semantic:", {k: (round(a, 3), round(m, 4)) for k, (a, m) in one.items()})
    for which in ("shannon", "semantic"):
        sets = sorted(((fixed_set(p, ks, which), ks) for ks in itertools.combinations(B.KEYS, 3)), reverse=True); fx, fks = sets[0]
        g = greedy(p, 3, which); tr = {}; greedy(p, 2, which, tr); ad, k1 = best(p, 3, which)
        seconds = set(tr.get(2, {}).values()); print(f"  {which}: best fixed set {fks} {fx:.4f}; greedy adaptive {g:.4f}; optimal adaptive {ad:.4f} (first {k1}); adaptive minus fixed {ad - fx:+.4f} ({(ad - fx) / fx:+.1%}); greedy second question by first answer {sorted(set(tr[2].values()))}; first {tr[0][()]}")

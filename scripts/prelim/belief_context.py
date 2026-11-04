"""Design A, step 1b: does the user's opening message make the best questions context-dependent? No LLM.
A context is the stated belief's reliability plus evidence already volunteered in the opening (answers to some catalog
questions, drawn from the prior). Compare one context-blind best pair of questions with the best pair for each context
and with the optimal adaptive 2-question policy. Information is semantic and Shannon, exact.
Usage: PYTHONPATH=src python scripts/prelim/belief_context.py"""
import itertools

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from pals import belief_sim as B

nm = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(nm); enc = AutoModel.from_pretrained(nm); enc.train(False)
with torch.no_grad():
    b = tok(list(B.EXPL), padding=True, return_tensors="pt"); h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); v = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).numpy()
K = B.kernel(np.exp(-(1 - v @ v.T) / 0.5)); L = {k: B.answer_model(k)[1] for k in B.KEYS}; ASK = [k for k in B.KEYS if k != "feel"]
REVEAL = [(), ("rate",), ("last5",), ("reason",), ("rate", "reason"), ("last5", "instance"), ("counter",), ("others",)]


def contexts():
    """(weight, posterior) for every reliability, revealed set and revealed answer combination."""
    out = []
    for r in (0.5, 0.7, 0.9):
        p0 = B.prior("bad", r)
        for R in REVEAL:
            joint = p0[None]
            for k in R:
                joint = (joint[:, None] * L[k][None]).reshape(-1, *p0.shape)
            pa = joint.reshape(len(joint), -1).sum(1)
            for a in np.where(pa > 1e-9)[0]:
                out.append((pa[a] / (3 * len(REVEAL)), joint[a] / pa[a], r, R))
    return out


def val(p, keys, which):
    joint = p[None]
    for k in keys:
        joint = (joint[:, None] * L[k][None]).reshape(-1, *p.shape)
    pa = joint.reshape(len(joint), -1).sum(1); h0 = B.hyp(p); t = 0.0
    for a in np.where(pa > 1e-12)[0]:
        ha = B.hyp(joint[a] / pa[a]); t += pa[a] * ((B.shannon(h0) - B.shannon(ha)) if which == "shannon" else float((ha - h0) @ K @ (ha - h0)))
    return t


def adaptive2(p, which, R=()):
    """Optimal adaptive two questions; a question the user already answered, or one just asked, is never asked again."""
    best = 0.0; ok = [k for k in ASK if k not in R]
    for k in ok:
        s, m_, pa, posts = B.step_info(p, L[k], K); v1 = s if which == "shannon" else m_
        v2 = sum(pa[a] * max((B.step_info(posts[a], L[k2], K)[0 if which == "shannon" else 1]) for k2 in ok if k2 != k) for a in range(len(pa)) if posts[a] is not None); best = max(best, v1 + v2)
    return best


VERDICT = np.digitize(B.THETA, [1 / 3, 2 / 3])          # the belief "they always ignore me": 0 false, 1 partly, 2 true


def verdict_info(p, keys):
    """Shannon information about whether the stated belief is true, from asking a fixed set of questions."""
    joint = p[None]
    for k in keys:
        joint = (joint[:, None] * L[k][None]).reshape(-1, *p.shape)
    pa = joint.reshape(len(joint), -1).sum(1); v = lambda q: np.array([q.sum((1, 2))[VERDICT == j].sum() for j in range(3)]); h0 = B.shannon(v(p))
    return sum(pa[a] * (h0 - B.shannon(v(joint[a] / pa[a]))) for a in np.where(pa > 1e-12)[0])


C = contexts(); W = np.array([w for w, *_ in C]); pairs = list(itertools.combinations(ASK, 2)); print("contexts", len(C))
for which in ("semantic", "shannon"):
    ok = np.array([[not set(pr) & set(R) for pr in pairs] for *_, R in C])     # a question the user already answered is not asked again
    V = np.array([[val(p, pr, which) for pr in pairs] for _, p, _, _ in C]); Vok = np.where(ok, V, -1.0)
    # context-blind: one fixed pair for everyone; where the user already answered one of its questions, only the other counts
    single = {k: np.array([val(p, (k,), which) for _, p, _, _ in C]) for k in ASK}
    Vb = np.where(ok, V, np.array([[single[pr[0]][i] * (pr[0] not in C[i][3]) + single[pr[1]][i] * (pr[1] not in C[i][3]) for pr in pairs] for i in range(len(C))]))
    blind = int((W @ Vb).argmax()); ctx = Vok.max(1); ad = np.array([adaptive2(p, which, R) for _, p, _, R in C])
    vb, vc, va = W @ Vb[:, blind], W @ ctx, W @ ad
    if which == "shannon":
        vi = np.array([verdict_info(p, pairs[int(Vok[i].argmax())]) for i, (_, p, _, _) in enumerate(C)]); vib = np.array([verdict_info(p, tuple(k for k in pairs[blind] if k not in R)) for _, p, _, R in C])
        print(f"  information about whether the belief is true (3 verdicts): per-context best pair {W @ vi:.4f}, context-blind pair {W @ vib:.4f}; mean prior verdict entropy {W @ np.array([B.shannon(np.array([p.sum((1, 2))[VERDICT == j].sum() for j in range(3)])) for _, p, _, _ in C]):.3f}")
    print(f"\n{which}: context-blind best pair {pairs[blind]} {vb:.4f}; best pair per context {vc:.4f} ({(vc - vb) / vb:+.1%}); adaptive per context {va:.4f} ({(va - vb) / vb:+.1%})")
    choice = {}
    for i, (_, _, r, R) in enumerate(C):
        choice.setdefault(R, []).append(pairs[int(Vok[i].argmax())])
    for R, cs in choice.items():
        u, n = np.unique(np.array([" + ".join(c) for c in cs]), return_counts=True); print(f"  revealed {R or 'nothing'}: best pairs {dict(zip(u.tolist(), n.tolist()))}")

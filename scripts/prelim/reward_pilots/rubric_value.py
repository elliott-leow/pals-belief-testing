"""Question values under a rubric's passes, and how far they agree between passes. Uses the frozen pilot evaluator; no LLM calls. Usage: rubric_value.py <S> <ids.json> <cap> name=path ..."""
import json
import os
import re
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quote_lib import load_posts

S_, idf, cap = sys.argv[1], sys.argv[2], int(sys.argv[3]); Pa = dict(x.split("=") for x in sys.argv[4:]); E = np.load(f"{S_}/cache/eval_state.npz"); w_a, w_f, T1, tau, s0, SS, yS = E["w_ans"], E["w_flag"], float(E["T1"]), float(E["tau"]), E["s0"], E["S"], E["yS"]
posts, _, _, _ = load_posts(f"{S_}/data/rmhd"); Q = json.load(open(f"{S_}/cache/cross_rmhd_q.json")); T = len(Q); isq = np.arange(T) < T - 4; pos = {int(i): a for a, i in enumerate(SS)}; St = {k: json.load(open(v)) for k, v in Pa.items()}; ids = [int(i) for i in json.load(open(idf)) if all(str(i) in v for v in St.values())]; n = len(ids); print("posts", n)
MASK = re.compile(r"\b(adhd|add|alcohol\w*|drink\w*|sober\w*|anxi\w*|autis\w*|aspergers?|asd|bipolar|manic|mania|bpd|borderline|depress\w*|health ?anxiety|hypochondri\w*|lonel\w*|ptsd|c-?ptsd|trauma\w*|schizo\w*|psychos\w*|social ?anxiety)\b", re.I); M = lambda t: MASK.sub("this", t)
dev = "mps" if torch.backends.mps.is_available() else "cpu"; nm = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(nm); enc = AutoModel.from_pretrained(nm).to(dev); enc.train(False); memo = {}
@torch.no_grad()
def emb(ts):
    miss = [t for t in set(ts) if t not in memo]
    for i in range(0, len(miss), 256):
        b = tok(miss[i:i + 256], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev); h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); v = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).cpu().numpy()
        for t, x in zip(miss[i:i + 256], v):
            memo[t] = x
    return np.array([memo[t] for t in ts])
lsmv = lambda z: z - np.logaddexp.reduce(z, axis=-1, keepdims=True); rows = np.array([pos[i] for i in ids]); yR = yS[rows]; s = s0[rows]; ix = np.arange(n)
def texts(v, i, j):
    x = v[str(i)].get(str(j), [])
    if not x:
        return []
    return [M(posts[i][1:][:40][k]) for k in x[:cap]] if isinstance(x[0], int) else [M(q) for q in x if q.strip() and q in " ".join(posts[i])][:cap]
def gains(st, rand=None):
    G = np.zeros((n, T)); A = np.zeros((n, T), bool); r = np.random.default_rng(9)
    for a, i in enumerate(ids):
        for j in range(T):
            t = texts(st, i, j)
            if not t:
                continue
            A[a, j] = True; v = emb(t if rand is None else [M(x) for x in r.choice(posts[i][1:], min(len(t), len(posts[i]) - 1), replace=False)]).mean(0); v = v / (np.linalg.norm(v) + 1e-9); e = tau * (v @ w_a.T + w_f) / T1; p = lsmv(s[a] + e); G[a, j] = p[yR[a]] - s[a, yR[a]]
    return G, A
Rs = {k: gains(v) for k, v in St.items()}; Rc = {k: gains(v, True) for k, v in St.items()}; idx = np.where(isq)[0]; qv = {k: Rs[k][0].mean(0)[isq] for k in Rs}; b = lambda f: (lambda u: f"[{np.percentile(u, 2.5):+.3f},{np.percentile(u, 97.5):+.3f}]")([f(np.random.default_rng(s_).integers(0, n, n)) for s_ in range(400)])
for k in Rs:
    G, A = Rs[k]; d = (G - Rc[k][0]); print(f"{k}: answered {A[:, isq].mean():.3f}; mean value {G[:, isq].mean():+.4f}; per answer {G[A & isq[None, :]].mean():+.3f}; negative rows of answered {np.mean(G[A & isq[None, :]] < 0):.3f}; content, quote minus random {d[A & isq[None, :]].mean():+.4f} {b(lambda i: d[i][A[i] & isq[None, :]].mean())}; top {[Q[idx[j]][:26] for j in np.argsort(-qv[k])[:4]]}; value tracks answer rate r {np.corrcoef(qv[k], A[:, isq].mean(0))[0, 1]:.2f}")
names = list(Rs)
for ii, x in enumerate(names):
    for y in names[ii + 1:]:
        jx, jy = idx[qv[x].argmax()], idx[qv[y].argmax()]; print(f"  {x},{y}: value r {np.corrcoef(qv[x], qv[y])[0, 1]:.3f} {b(lambda i: np.corrcoef(Rs[x][0][i].mean(0)[isq], Rs[y][0][i].mean(0)[isq])[0, 1])}; spearman {spearmanr(qv[x], qv[y]).statistic:.3f}; top of {x} on {y} ratio {Rs[y][0][:, jx].mean() / Rs[y][0][:, jy].mean():.3f}")

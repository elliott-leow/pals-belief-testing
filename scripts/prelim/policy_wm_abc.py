"""Laptop tests of three proposed fixes (docs/BELIEF_REBUILD.md 22.17). No GPU and no fine-tuning: readers of the frozen
base model's states stand in for the policy, as in 22.11-22.12.

  C  the training loss for the FIRST question (regret-oriented losses against the pair loss of the GPU arms)
  B  an answer-contrast loss for FOLLOW-UP questions (difference-in-differences across the answers to the same question)
  A  the same follow-up readers when the model was shown the explanations with their exact current odds (feats1_post)

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_abc.py c --run <RUN_DIR> --out data/belief/private/v71/local [--tables stored|s065|c73]
  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_abc.py b --run <RUN_DIR> --out ... [--feats feats1|feats1_post]
Every number is on the 95 development worlds; readers are fitted on training worlds only, weight decay by 4-fold
cross-validation over training worlds, repeated over REPS bootstrap resamples of the training worlds.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_probe as P  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

WDS = (1e-3, 1e-2, 1e-1)
REPS = 8
NEG = -1e9


def ci(x, n=5000, seed=0):
    x = np.asarray(x, float); b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def reader(kind, d):
    if kind == "linear":
        return torch.nn.Linear(d, 1, bias=False)
    return torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))


def fit(kind, F, loss, wd, steps=300, seed=0):
    torch.manual_seed(seed); net = reader(kind, F.shape[-1]); opt = torch.optim.AdamW(net.parameters(), lr=0.02 if kind == "linear" else 0.003, weight_decay=wd); net.train()
    for _ in range(steps):
        opt.zero_grad(); loss(net(F).squeeze(-1)).backward(); opt.step()
    net.train(False); return net


# ---------------------------------------------------------------- C: the first question
def loss_root(name, s, Q, M, tau=0.2):
    sm = s.masked_fill(~M, NEG); ls = torch.log_softmax(sm, -1)
    if name in ("pairs", "pairs_w", "pairs_top"):
        gap = Q[:, :, None] - Q[:, None, :]; ok = (gap >= 0.05) & M[:, :, None] & M[:, None, :]; l = -Fn.logsigmoid(s[:, :, None] - s[:, None, :])
        if name == "pairs_top":            # only pairs that involve the best question: the pairs that decide the pick
            best = Q.masked_fill(~M, NEG).argmax(1); ok = ok & (torch.arange(Q.shape[1])[None, :, None] == best[:, None, None])
        w = gap if name == "pairs_w" else torch.ones_like(gap); return (l * w * ok).sum() / (w * ok).sum()
    if name == "top":
        return -ls.gather(1, Q.masked_fill(~M, NEG).argmax(1, keepdim=True)).mean()
    if name == "soft":
        t = torch.softmax((Q / tau).masked_fill(~M, NEG), -1); return -(t * ls.masked_fill(~M, 0)).sum(1).mean()
    if name == "ev":
        return -(torch.softmax(sm, -1) * Q * M).sum(1).mean()
    if name == "regret":                  # expected regret of softmax(s) plus a small entropy bonus so the gradient does not vanish
        p = torch.softmax(sm, -1); best = Q.masked_fill(~M, NEG).max(1, keepdim=True).values; return (p * (best - Q) * M).sum(1).mean() + 0.02 * (p * ls.masked_fill(~M, 0)).sum(1).mean()
    qc = Q - (Q * M).sum(1, keepdim=True) / M.sum(1, keepdim=True); sc = s - (s * M).sum(1, keepdim=True) / M.sum(1, keepdim=True); return (((sc - qc) ** 2) * M).sum() / M.sum()


def test_c(a):
    out = Path(a.out); train, dev = X.load_split("v71"); tag = a.tables
    if tag != "stored":
        cal = json.load(open("data/belief/v73_calib.json")) if tag == "c73" else None
        X.resharpen(train + dev, 0.65, out / f"abc_values_{tag}.json", cal); rq = out / f"abc_root_{tag}.json"
    else:
        rq = Path(a.run) / "root_q.json"
    X.ensure_root(train + dev, rq); res = {"tables": tag, "reps": REPS, "best_possible_first": None}
    for key in ("base", "trained"):
        T, D = P.load(train, out / "feats", key), P.load(dev, out / "feats", key); Xt, _, mu, sd = P.design(T)
        _, _, Vt = np.linalg.svd(Xt[np.random.default_rng(0).choice(len(Xt), min(len(Xt), 6000), replace=False)], full_matrices=False)
        import policy_wm_objective as O
        V = Vt[:256].T.astype(np.float32); Ft, Qt, Mt = O.tens(T, V, mu, sd); Fd, Qd, Md = O.tens(D, V, mu, sd); pad = lambda W, n: np.array([np.pad(w["r1"], (0, n - len(w["r1"]))) for w in W])  # noqa: E731
        r1t, r1d = pad(T, Ft.shape[1]), pad(D, Fd.shape[1]); res["best_possible_first"] = round(float(np.mean([w["r1"].max() - R7.LAM for w in D])), 3); N = len(T); per = {}
        variants = [("pairs", None), ("pairs_w", None), ("pairs_top", None), ("reg", None), ("top", None), ("ev", None), ("regret", None)] + [("soft", t) for t in (0.05, 0.1, 0.2, 0.4)]
        for kind in ("linear", "mlp"):
            for name, tau in variants:
                lab = f"{key}|{kind}|{name}" + (f"@{tau}" if tau else ""); L = lambda F, Q, M: (lambda s: loss_root(name, s, Q, M, tau or 0.2))  # noqa: E731
                idx = np.random.default_rng(1).permutation(N); folds = np.array_split(idx, 4); cv = {}
                for wd in WDS:
                    v = []
                    for f in folds:
                        tr = np.setdiff1d(idx, f); net = fit(kind, Ft[tr], L(Ft[tr], Qt[tr], Mt[tr]), wd)
                        with torch.no_grad():
                            b = net(Ft[f]).squeeze(-1).masked_fill(~Mt[f], NEG).argmax(1).numpy()
                        v += list(r1t[f, b] - R7.LAM)
                    cv[wd] = float(np.mean(v))
                wd = max(cv, key=cv.get); rng = np.random.default_rng(7); vals = []; qs = []; best = []
                for rep in range(REPS):
                    s_ = np.arange(N) if rep == 0 else rng.integers(0, N, N); net = fit(kind, Ft[s_], L(Ft[s_], Qt[s_], Mt[s_]), wd, seed=rep)
                    with torch.no_grad():
                        b = net(Fd).squeeze(-1).masked_fill(~Md, NEG).argmax(1).numpy()
                    q = Qd.numpy(); vals.append(r1d[np.arange(len(D)), b] - R7.LAM); qs.append(q[np.arange(len(D)), b]); best.append(np.mean(q[np.arange(len(D)), b] >= np.where(Md.numpy(), q, NEG).max(1) - 1e-6))
                per[lab] = np.mean(vals, 0)
                res[lab] = {"wd": wd, "first_question_value": ci(per[lab]), "sd_over_resamples": round(float(np.std([v.mean() for v in vals])), 3), "value_with_best_play_after": round(float(np.mean(qs)), 3), "picks_best": round(float(np.mean(best)), 3)}
                print(lab, json.dumps(res[lab]), flush=True)
            for name, tau in variants[1:]:
                lab = f"{key}|{kind}|{name}" + (f"@{tau}" if tau else ""); res[lab]["minus_pairs"] = ci(per[lab] - per[f"{key}|{kind}|pairs"])
    json.dump(res, open(out / f"abc_c_{tag}.json", "w"), indent=1); print("C DONE", flush=True)


# ---------------------------------------------------------------- B and A: follow-up questions
def load1(recs, out, feats):
    """One entry per (world, best first question): the states after each answer, aligned by question."""
    G = []
    for r in recs:
        fs = sorted((out / feats).glob(f"{r['post']}_*.npz"))
        if len(fs) < 2:
            continue
        sp = R7.PLAN(r); zs = [np.load(f) for f in fs]; qs = sorted(set.intersection(*[set(int(q) for q in z["menu"] if q != R7.STOP) for z in zs])); F, Q, g, pa = [], [], [], []
        for z in zs:
            menu = [int(q) for q in z["menu"]]; hist = ((int(z["q1"]), int(z["ans"])),); F.append(z["base"][[menu.index(q) for q in qs]].astype(np.float32))
            Q.append(np.array(sp.Q(hist)[0])[qs]); g.append(np.array(sp.gains(hist)[0])[qs]); pa.append(float(z["pa"]))
        G.append({"post": r["post"], "F": np.stack(F), "Q": np.stack(Q), "g": np.stack(g), "pa": np.array(pa) / sum(pa)})
    return G


def tens1(G, V, mu, sd):
    A = max(x["F"].shape[0] for x in G); n = max(x["F"].shape[1] for x in G); F = np.zeros((len(G), A, n, V.shape[1]), np.float32); Q = np.zeros((len(G), A, n), np.float32); g = np.zeros_like(Q); pa = np.zeros((len(G), A), np.float32); M = np.zeros((len(G), A, n), bool)
    for i, x in enumerate(G):
        a_, k = x["F"].shape[:2]; f = x["F"] - x["F"].mean(1, keepdims=True); F[i, :a_, :k] = ((f - mu) / sd) @ V; Q[i, :a_, :k] = x["Q"]; g[i, :a_, :k] = x["g"]; pa[i, :a_] = x["pa"]; M[i, :a_, :k] = True
    return torch.tensor(F), torch.tensor(Q), torch.tensor(g), torch.tensor(pa), torch.tensor(M)


def loss_b(name, s, Q, pa, M, lam):
    """s, Q, M: [world, answer, question]. pairs: the GPU form inside each state. did: plus, for two answers a, a' and two
    questions i, j, -log sigmoid of [(s_ai - s_aj) - (s_a'i - s_a'j)] where the same difference of values is >= 0.05:
    a score that ignores the answer contributes nothing to this term. dreg: squared error on the part of the value
    that depends on the answer (centred over answers), plus the within-state squared error."""
    gap = Q[:, :, :, None] - Q[:, :, None, :]; ok = (gap >= 0.05) & M[:, :, :, None] & M[:, :, None, :]; ds = s[:, :, :, None] - s[:, :, None, :]
    base = (-Fn.logsigmoid(ds) * ok).sum() / ok.sum()
    if name == "pairs":
        return base
    if name == "did":
        dd = gap[:, :, None] - gap[:, None, :]; okd = (dd >= 0.05) & (M[:, :, None, :, None] & M[:, :, None, None, :] & M[:, None, :, :, None] & M[:, None, :, None, :])
        l = -Fn.logsigmoid(ds[:, :, None] - ds[:, None, :]); return base + lam * (l * okd).sum() / okd.sum().clamp(min=1)
    w = (pa[:, :, None] * M); m = lambda x: (x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1e-9)  # noqa: E731
    cq = lambda x: x - (x * M).sum(2, keepdim=True) / M.sum(2, keepdim=True).clamp(min=1)  # noqa: E731
    within = ((cq(s) - cq(Q)) ** 2 * M).sum() / M.sum(); across = (((s - m(s)) - (Q - m(Q))) ** 2 * M).sum() / M.sum()
    return within + lam * across if name == "dreg" else within


def value_b(s, g, pa, M, blind=False):
    """Net value of the pick per world; blind: the same reader with its scores averaged over the answers first."""
    if blind:
        s = ((s * pa[:, :, None] * M).sum(1, keepdim=True) / (pa[:, :, None] * M).sum(1, keepdim=True).clamp(min=1e-9)).expand_as(s)
    b = s.masked_fill(~M, NEG).argmax(2); v = g.gather(2, b[:, :, None]).squeeze(2) - R7.LAM; return ((v * pa).sum(1)).numpy(), b.numpy()


def test_b(a):
    out = Path(a.out); train, dev = X.load_split("v71"); X.ensure_root(train + dev, Path(a.run) / "root_q.json"); T, D = load1(train, out, a.feats), load1(dev, out, a.feats)
    Xc = np.concatenate([(x["F"] - x["F"].mean(1, keepdims=True)).reshape(-1, x["F"].shape[-1]) for x in T]); mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    _, _, Vt = np.linalg.svd(((Xc - mu) / sd)[np.random.default_rng(0).choice(len(Xc), min(len(Xc), 6000), replace=False)], full_matrices=False); res = {"feats": a.feats, "train_worlds": len(T), "dev_worlds": len(D), "reps": REPS}; per = {}
    for pcs in (64, 256):
        V = Vt[:pcs].T.astype(np.float32); Ft, Qt, gt, pt, Mt = tens1(T, V, mu, sd); Fd, Qd, gd, pd, Md = tens1(D, V, mu, sd); N = len(T)
        if "ceiling" not in res:
            res["ceiling"] = ci(value_b(Qd, gd, pd, Md)[0]); res["ceiling_answer_blind"] = ci(value_b(Qd, gd, pd, Md, blind=True)[0]); print("ceiling", res["ceiling"], "answer-blind ceiling", res["ceiling_answer_blind"], flush=True)
        for kind in ("linear", "mlp"):
            for name, lam in [("pairs", 0.0), ("reg", 0.0)] + [("did", x) for x in (0.5, 1.0, 3.0, 10.0)] + [("dreg", x) for x in (1.0, 3.0, 10.0)]:
                lab = f"pcs{pcs}|{kind}|{name}" + (f"@{lam}" if lam else ""); L = lambda Q, p, M: (lambda s: loss_b(name, s, Q, p, M, lam))  # noqa: E731
                idx = np.random.default_rng(1).permutation(N); folds = np.array_split(idx, 4); cv = {}
                for wd in WDS:
                    v = []
                    for f in folds:
                        tr = np.setdiff1d(idx, f); net = fit(kind, Ft[tr], L(Qt[tr], pt[tr], Mt[tr]), wd, steps=200)
                        with torch.no_grad():
                            v += list(value_b(net(Ft[f]).squeeze(-1), gt[f], pt[f], Mt[f])[0])
                    cv[wd] = float(np.mean(v))
                wd = max(cv, key=cv.get); rng = np.random.default_rng(7); vals, blinds, distinct = [], [], []
                for rep in range(REPS):
                    s_ = np.arange(N) if rep == 0 else rng.integers(0, N, N); net = fit(kind, Ft[s_], L(Qt[s_], pt[s_], Mt[s_]), wd, steps=200, seed=rep)
                    with torch.no_grad():
                        s = net(Fd).squeeze(-1); v, b = value_b(s, gd, pd, Md); vb, _ = value_b(s, gd, pd, Md, blind=True)
                    vals.append(v); blinds.append(vb); distinct.append(np.mean([len(set(b[i, :int((pd[i] > 0).sum())])) > 1 for i in range(len(D))]))
                per[lab] = np.mean(vals, 0); use = np.mean(vals, 0) - np.mean(blinds, 0)
                res[lab] = {"wd": wd, "value": ci(per[lab]), "sd_over_resamples": round(float(np.std([v.mean() for v in vals])), 3), "gain_from_using_the_answer": ci(use), "follow_up_changes_with_answer": round(float(np.mean(distinct)), 3)}
                print(lab, json.dumps(res[lab]), flush=True)
            for k in [k for k in per if k.startswith(f"pcs{pcs}|{kind}|") and not k.endswith("|pairs")]:
                res[k]["minus_pairs"] = ci(per[k] - per[f"pcs{pcs}|{kind}|pairs"])
    json.dump(res, open(out / f"abc_b_{a.feats}.json", "w"), indent=1); np.savez(out / f"abc_b_{a.feats}_per.npz", **{k.replace("|", "__"): v for k, v in per.items()}); print("B DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["b", "c"]); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--feats", default="feats1"); ap.add_argument("--tables", default="stored", choices=("stored", "s065", "c73")); a = ap.parse_args()
    torch.set_num_threads(4); {"b": test_b, "c": test_c}[a.cmd](a)

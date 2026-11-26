"""Does the training objective matter at fixed data? (docs/BELIEF_REBUILD.md 22.12; a laptop stand-in, no model trained.)

A linear scorer on the frozen model's states (the top PCS principal directions of the training worlds' states, centred
per world) is fitted to the training worlds' exact first-turn values with different losses, then picks the first
question on the 95 development worlds. The GPU arm's loss is "pairs": every pair of menu items whose values differ by
0.05 bits or more, each pair weighted the same.

  reg     squared error on the value (the ridge probe of 22.11)
  pairs   -log sigmoid(s_i - s_j) over pairs with value gap >= 0.05          (the form of the GPU loss)
  pairs_w the same, each pair weighted by its value gap
  top     cross-entropy to the best question
  soft    cross-entropy to softmax(value / 0.2)
  ev      minus the expected value of a draw from softmax(s)                  (policy gradient on the exact reward)

Weight decay is chosen per loss by 4-fold cross-validation over training worlds (on the value of the pick).
Writes OUT/objective.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_objective.py --run <RUN_DIR> --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_probe as P  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

LOSSES = ("reg", "pairs", "pairs_w", "top", "soft", "ev")
WDS = (1e-4, 1e-3, 1e-2, 1e-1)
PCS = 256


def tens(W, V, mu, sd):
    """Padded tensors: states [worlds, 30, PCS], values, mask."""
    n = max(len(w["Q"]) for w in W); F = np.zeros((len(W), n, V.shape[1]), np.float32); Q = np.zeros((len(W), n), np.float32); M = np.zeros((len(W), n), bool)
    for i, w in enumerate(W):
        k = len(w["Q"]); F[i, :k] = (((w["F"] - w["F"].mean(0)) - mu) / sd) @ V; Q[i, :k] = w["Q"]; M[i, :k] = True
    return torch.tensor(F), torch.tensor(Q), torch.tensor(M)


def loss_of(name, s, Q, M):
    neg = torch.finfo(s.dtype).min; sm = s.masked_fill(~M, neg); ls = torch.log_softmax(sm, -1)
    if name == "reg":
        qc = Q - (Q * M).sum(1, keepdim=True) / M.sum(1, keepdim=True); sc = s - (s * M).sum(1, keepdim=True) / M.sum(1, keepdim=True); return (((sc - qc) ** 2) * M).sum() / M.sum()
    if name in ("pairs", "pairs_w"):
        gap = Q[:, :, None] - Q[:, None, :]; ok = (gap >= 0.05) & M[:, :, None] & M[:, None, :]; l = -torch.nn.functional.logsigmoid(s[:, :, None] - s[:, None, :])
        w = gap if name == "pairs_w" else torch.ones_like(gap); return (l * w * ok).sum() / (w * ok).sum()
    if name == "top":
        return -ls.gather(1, Q.masked_fill(~M, -9).argmax(1, keepdim=True)).mean()
    if name == "soft":
        t = torch.softmax((Q / 0.2).masked_fill(~M, neg), -1); return -(t * ls.masked_fill(~M, 0)).sum(1).mean()
    return -(torch.softmax(sm, -1) * Q * M).sum(1).mean()


def train(name, F, Q, M, wd, steps=400):
    torch.manual_seed(0); w = torch.zeros(F.shape[-1], requires_grad=True); opt = torch.optim.Adam([w], lr=0.02)
    for _ in range(steps):
        opt.zero_grad(); l = loss_of(name, F @ w, Q, M) + wd * (w ** 2).sum(); l.backward(); opt.step()
    return w.detach()


def picks(w, F, M):
    return (F @ w).masked_fill(~M, -1e9).argmax(1).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--key", default="base"); a = ap.parse_args()
    out = Path(a.out); train_w, dev_w = X.load_split("v71"); X.ensure_root(train_w + dev_w, Path(a.run) / "root_q.json")
    T, D = P.load(train_w, out / "feats", a.key), P.load(dev_w, out / "feats", a.key); Xt, _, mu, sd = P.design(T)
    _, _, Vt = np.linalg.svd(Xt[np.random.default_rng(0).choice(len(Xt), min(len(Xt), 6000), replace=False)], full_matrices=False); V = Vt[:PCS].T.astype(np.float32)
    Ft, Qt, Mt = tens(T, V, mu, sd); Fd, Qd, Md = tens(D, V, mu, sd); r1t = np.array([np.pad(w["r1"], (0, Ft.shape[1] - len(w["r1"]))) for w in T])
    r1d = np.array([np.pad(w["r1"], (0, Fd.shape[1] - len(w["r1"]))) for w in D]); idx = np.random.default_rng(1).permutation(len(T)); folds = np.array_split(idx, 4); res = {"pcs": PCS, "key": a.key}; per = {}
    for name in LOSSES:
        cv = {}
        for wd in WDS:
            v = []
            for f in folds:
                tr = np.setdiff1d(idx, f); w = train(name, Ft[tr], Qt[tr], Mt[tr], wd); b = picks(w, Ft[f], Mt[f]); v += list(r1t[f, b] - R7.LAM)
            cv[wd] = float(np.mean(v))
        wd = max(cv, key=cv.get); w = train(name, Ft, Qt, Mt, wd); b = picks(w, Fd, Md); val = r1d[np.arange(len(D)), b] - R7.LAM; q = Qd.numpy()
        per[name] = val; tiers = [D[i]["tier"][b[i]] for i in range(len(D))]; has = [("decisive" in D[i]["tier"]) for i in range(len(D))]
        res[name] = {"wd": wd, "cv_value": round(cv[wd], 3), "value": P.ci(val), "regret": round(float(np.mean(q.max(1) - q[np.arange(len(D)), b])), 3),
                     "picks_best": round(float(np.mean(q[np.arange(len(D)), b] >= np.where(Md.numpy(), q, -9).max(1) - 1e-6)), 3),
                     "picks_decisive_when_on_menu": round(float(np.mean([t == "decisive" for t, h in zip(tiers, has) if h])), 3),
                     "train_value": round(float(np.mean(r1t[np.arange(len(T)), picks(w, Ft, Mt)] - R7.LAM)), 3)}
        print(name, json.dumps(res[name]), flush=True)
    for name in LOSSES:
        if name != "pairs":
            res[name]["minus_pairs"] = P.ci(per[name] - per["pairs"])
    res["best_possible"] = round(float(np.mean([w["r1"].max() - R7.LAM for w in D])), 3); json.dump(res, open(out / f"objective_{a.key}.json", "w"), indent=1)
    print(json.dumps({k: (v.get("value"), v.get("minus_pairs")) for k, v in res.items() if isinstance(v, dict)}), flush=True); print("OBJECTIVE DONE", flush=True)


if __name__ == "__main__":
    main()

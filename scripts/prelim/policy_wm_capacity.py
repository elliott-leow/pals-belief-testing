"""Does a higher-capacity reader of the frozen states scale better with data than the linear one?
(docs/BELIEF_REBUILD.md 22.12; a laptop stand-in for fine-tuning, no language model is trained.)

Readers of the top 256 principal directions of the base model's states, fitted with the "soft" loss of
policy_wm_objective.py on n training worlds (random subsets) and scored on the 95 development worlds and on the worlds
they were fitted on: linear, and a one-hidden-layer network (512 units, dropout 0.3). Weight decay per reader by 4-fold
cross-validation on all training worlds. Writes OUT/capacity.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_capacity.py --run <RUN_DIR> --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_objective as O  # noqa: E402
import policy_wm_probe as P  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

NS = (25, 50, 100, 150, 200, 250, 293)


def make(kind, d):
    torch.manual_seed(0)
    if kind == "linear":
        return torch.nn.Linear(d, 1, bias=False)
    return torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(512, 1))


def fit(kind, F, Q, M, wd, steps=400):
    net = make(kind, F.shape[-1]); opt = torch.optim.AdamW(net.parameters(), lr=0.02 if kind == "linear" else 0.003, weight_decay=wd); net.train()
    for _ in range(steps):
        opt.zero_grad(); O.loss_of("soft", net(F).squeeze(-1), Q, M).backward(); opt.step()
    net.train(False); return net


def value(net, F, M, r1):
    with torch.no_grad():
        b = net(F).squeeze(-1).masked_fill(~M, -1e9).argmax(1).numpy()
    return r1[np.arange(len(r1)), b] - R7.LAM


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); tw, dw = X.load_split("v71"); X.ensure_root(tw + dw, Path(a.run) / "root_q.json"); T, D = P.load(tw, out / "feats", "base"), P.load(dw, out / "feats", "base")
    Xt, _, mu, sd = P.design(T); _, _, Vt = np.linalg.svd(Xt[np.random.default_rng(0).choice(len(Xt), 6000, replace=False)], full_matrices=False); V = Vt[:256].T.astype(np.float32)
    Ft, Qt, Mt = O.tens(T, V, mu, sd); Fd, Qd, Md = O.tens(D, V, mu, sd); pad = lambda W, n: np.array([np.pad(w["r1"], (0, n - len(w["r1"]))) for w in W])  # noqa: E731
    r1t, r1d = pad(T, Ft.shape[1]), pad(D, Fd.shape[1]); N = len(T); idx = np.random.default_rng(1).permutation(N); folds = np.array_split(idx, 4); res = {"ns": list(NS)}
    for kind in ("linear", "mlp"):
        cv = {}
        for wd in (1e-3, 1e-2, 1e-1, 1.0):
            v = []
            for f in folds:
                tr = np.setdiff1d(idx, f); v += list(value(fit(kind, Ft[tr], Qt[tr], Mt[tr], wd), Ft[f], Mt[f], r1t[f]))
            cv[wd] = float(np.mean(v))
        wd = max(cv, key=cv.get); rng = np.random.default_rng(5); curve = {}; per = []
        for n in NS:
            dv, tv = [], []
            for rep in range(1 if n == N else 6):
                s = rng.choice(N, n, replace=False); net = fit(kind, Ft[s], Qt[s], Mt[s], wd); dv.append(value(net, Fd, Md, r1d)); tv.append(value(net, Ft[s], Mt[s], r1t[s]).mean())
            per.append(np.mean(dv, 0)); curve[n] = {"dev_value": round(float(np.mean(dv)), 3), "train_value": round(float(np.mean(tv)), 3)}
            print(kind, n, json.dumps(curve[n]), flush=True)
        res[kind] = {"wd": wd, "cv": cv, "curve": curve, "dev_value_all": P.ci(per[-1]), "per_world_all": np.round(per[-1], 4).tolist()}
        A = np.stack([np.ones(len(NS)), np.log2(NS)], 1); per = np.array(per); rb = np.random.default_rng(3)
        sl = [np.linalg.lstsq(A, per[:, rb.integers(0, per.shape[1], per.shape[1])].mean(1), rcond=None)[0][1] for _ in range(2000)]
        res[kind]["bits_per_doubling"] = [round(float(np.linalg.lstsq(A, per.mean(1), rcond=None)[0][1]), 3)] + [round(float(x), 3) for x in np.percentile(sl, [2.5, 97.5])]
        print(kind, "bits per doubling", res[kind]["bits_per_doubling"], flush=True)
    res["mlp_minus_linear_all"] = P.ci(np.array(res["mlp"]["per_world_all"]) - np.array(res["linear"]["per_world_all"]))
    res["best_possible"] = round(float(np.mean(r1d.max(1) - R7.LAM)), 3); res["train_best_possible"] = round(float(np.mean(r1t.max(1) - R7.LAM)), 3)
    json.dump(res, open(out / "capacity.json", "w"), indent=1); print(json.dumps(res["mlp_minus_linear_all"])); print("CAPACITY DONE", flush=True)


if __name__ == "__main__":
    main()

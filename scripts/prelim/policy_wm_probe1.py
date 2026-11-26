"""Can the value of a FOLLOW-UP question be read from the frozen base model? (docs/BELIEF_REBUILD.md 22.12.)

States: after the world's best first question and one answer (policy_wm_local_feats1.py). The exact value of each
remaining question depends on that answer. Ridge probes as in policy_wm_probe.py (state centred per conversation
state; penalty by 4-fold cross-validation over training worlds), fitted on the training worlds that were extracted and
scored on the 95 development worlds. Each answer counts with its probability; worlds count equally.

  after   probe on the states after the answer (it can use the answer)
  before  probe on the first-turn states of the same questions (it cannot), fitted on the same training worlds
  exact_before  the exact first-turn values of the same questions: the best any answer-blind ranking of this kind can do
  base_score    the base model's own score of each question after the answer

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_probe1.py --run <RUN_DIR> --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_probe as P  # noqa: E402
import policy_wm_scaling as S  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402


def load(recs, out):
    W = []
    for r in recs:
        fs = sorted((out / "feats1").glob(f"{r['post']}_*.npz"))
        if not fs:
            continue
        z0 = np.load(out / "feats" / f"{r['post']}.npz"); m0 = list(z0["menu"]); rq = np.array(R7.root_q(r)[0]); sp = R7.PLAN(r)
        for f in fs:
            z = np.load(f); menu = list(z["menu"]); keep = [i for i, q in enumerate(menu) if q != R7.STOP]; qs = [menu[i] for i in keep]; hist = ((int(z["q1"]), int(z["ans"])),)
            Q = np.array(sp.Q(hist)[0])[qs]; g = np.array(sp.gains(hist)[0])[qs]
            W.append({"post": r["post"], "ans": int(z["ans"]), "pa": float(z["pa"]), "F": z["base"][keep].astype(np.float32), "F0": z0["base"][[m0.index(q) for q in qs]].astype(np.float32),
                      "Q": Q, "g": g, "Q0": rq[qs], "lp": z["lp_base"][keep], "qs": qs, "tier": [r["questions"][q]["tags"][1] for q in qs], "type": [r["questions"][q]["tags"][0] for q in qs]})
    return W


def design(W, key, mu=None, sd=None):
    Xc = np.concatenate([w[key] - w[key].mean(0) for w in W]); y = np.concatenate([w["Q"] - w["Q"].mean() for w in W])
    if mu is None:
        mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    return (Xc - mu) / sd, y, mu, sd


def fit_pred(tr, dev, key, posts):
    idx = np.arange(len(posts)); np.random.default_rng(0).shuffle(idx); folds = [set(posts[i] for i in f) for f in np.array_split(idx, 4)]; best = None
    for al in P.ALPHAS:
        r = []
        for f in folds:
            a = [w for w in tr if w["post"] not in f]; b = [w for w in tr if w["post"] in f]; Xa, ya, mu, sd = design(a, key); Xb, _, _, _ = design(b, key, mu, sd); pb = Xb @ S.ridge(Xa, ya, al); k = 0
            for w in b:
                r.append(P.sp(pb[k:k + len(w["Q"])], w["Q"])); k += len(w["Q"])
        if best is None or np.nanmean(r) > best[0]:
            best = (float(np.nanmean(r)), al)
    Xt, yt, mu, sd = design(tr, key); Xd, _, _, _ = design(dev, key, mu, sd); return Xd @ S.ridge(Xt, yt, best[1]), best[1]


def score(D, pred):
    by = {}; i = 0
    for w in D:
        n = len(w["Q"]); p = pred[i:i + n]; i += n; b = int(np.argmax(p))
        by.setdefault(w["post"], []).append((w["pa"], w["g"][b] - R7.LAM, w["Q"].max() - w["Q"][b], P.sp(p, w["Q"]), float(w["Q"][b] >= w["Q"].max() - 1e-9), w["qs"][b], w["g"].max() - R7.LAM))
    o = {k: [] for k in ("value", "regret", "rho", "best", "best_possible", "distinct_picks")}
    for v in by.values():
        pa = np.array([x[0] for x in v]); pa = pa / pa.sum()
        for j, k in ((1, "value"), (2, "regret"), (3, "rho"), (4, "best"), (6, "best_possible")):
            o[k].append(float(np.nansum(pa * np.array([x[j] for x in v]))))
        o["distinct_picks"].append(len({x[5] for x in v}) / len(v))
    return {k: P.ci(v) for k, v in o.items()}, np.array(o["value"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); train, dev = X.load_split("v71"); X.ensure_root(train + dev, Path(a.run) / "root_q.json"); T, D = load(train, out), load(dev, out)
    posts = sorted({w["post"] for w in T}); res = {"train_worlds": len(posts), "train_states": len(T), "dev_worlds": len({w["post"] for w in D}), "dev_states": len(D)}; per = {}
    cat = lambda f: np.concatenate([f(w) for w in D])  # noqa: E731
    for name, pred in (("exact_after", cat(lambda w: w["Q"])), ("exact_before", cat(lambda w: w["Q0"])), ("base_score", cat(lambda w: w["lp"]))):
        res[name], per[name] = score(D, pred); print(name, json.dumps(res[name]), flush=True)
    for name, key in (("after", "F"), ("before", "F0")):
        pred, al = fit_pred(T, D, key, posts); res[name], per[name] = score(D, pred); res[name]["alpha"] = al; print(name, json.dumps(res[name]), flush=True)
    res["after_minus_before"] = P.ci(per["after"] - per["before"]); res["exact_after_minus_exact_before"] = P.ci(per["exact_after"] - per["exact_before"])
    res["truth_distinct_best_followups"] = res["exact_after"]["distinct_picks"]; json.dump(res, open(out / "probe1.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("after_minus_before", "exact_after_minus_exact_before")})); print("PROBE1 DONE", flush=True)


if __name__ == "__main__":
    main()

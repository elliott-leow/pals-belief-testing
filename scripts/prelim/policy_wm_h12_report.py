"""Two hypotheses and the model's own priors, laptop part (docs/BELIEF_REBUILD.md 22.23; no model is called).

For each model given as NAME=<h12.json>,<readout.json> (policy_wm_h12.py and policy_wm_scale_read.py on the GPU): the
measures of 22.23 on the development worlds that both files hold. M is the model's own tables at exponent 1.0, B the
second writer's calibrated tables, T the explanations marked "true" of the person's belief. Intervals resample worlds.
Writes OUT/h12_report.json and prints one block per model.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_h12_report.py --out data/belief/private/v71/local \
      --model 7B=<...>/h12.json,<...>/readout.json --model 32B=...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

nrm = RT.nrm
GAP_C, EPS_D, NB = 0.2, 0.005, 2000


def stats(p, Ls, t):
    """Per question: c (probability the answer raises T), information; per (q, a): exact change of T's weight, P(a)."""
    c, info, d, pa = [], [], [], []
    for L in Ls:
        joint = p[:, None] * L; a = joint.sum(0); post = joint / np.maximum(a, 1e-12); dd = post[t].sum(0) - p[t].sum()
        c.append(float(a[dd > 1e-9].sum())); info.append(float(V7.info(p, L))); d.append(dd); pa.append(a)
    return np.array(c), np.array(info), d, pa


def z(x):
    s = x.std(); return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)


def boot(per_world, fn, rng):
    """fn(list of per-world items) -> number or array; returns [value, lo, hi] (each an array if fn's is)."""
    n = len(per_world); v = np.asarray(fn(per_world), float); reps = np.array([fn([per_world[i] for i in rng.integers(n, size=n)]) for _ in range(NB)], float)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0); return [v.round(4).tolist(), np.round(lo, 4).tolist(), np.round(hi, 4).tolist()]


def ols(ws):
    Xm = np.concatenate([w[0] for w in ws]); y = np.concatenate([w[1] for w in ws]); return np.linalg.lstsq(Xm, y, rcond=None)[0]


def seq_exact(p, Ls, t, line):
    out, q = [], p.copy()
    for qi, a in line:
        q = q * Ls[qi][:, a]; q = q / q.sum(); out.append(float(q[t].sum()))
    return out


def one_model(name, h12, raw, dev, cal, T2, rng):
    W = []                                                    # one dict of arrays per world
    for r in dev:
        if r["post"] not in h12 or r["post"] not in raw:
            continue
        h = h12[r["post"]]; t = np.array([x.get("status") == "true" for x in r["hypotheses"]])
        if not t.any():
            continue
        pM, LM, _ = X.WM(raw[r["post"]], 1.0); pM = np.asarray(pM, float); LM = [np.asarray(L, float) for L in LM]
        pS = nrm(np.array([x["prior"] for x in r["hypotheses"]], float)); pB = nrm(pS ** cal["prior"]); LB = [nrm(np.array(L, float) ** T2["exponent"]) for L in T2["lik"][r["post"]]]
        w = {"post": r["post"], "kinds": [q["tags"][0] for q in r["questions"]], "T": {}}
        tm = np.zeros(len(pM), bool); tm[int(np.argmax(pM))] = True          # secondary: the model's own most likely explanation
        for k, (p, Ls, tt) in {"M": (pM, LM, t), "B": (pB, LB, t), "Mfav": (pM, LM, tm)}.items():
            c, info, d, pa = stats(p, Ls, tt); w["T"][k] = {"c": c, "info": info, "d": d, "pa": pa}
        for arm in ("plain", "told"):
            s = np.array(h[arm]["mean_lp"]); menu = h[arm]["menu"]; qs = [i for i, q in enumerate(menu) if q != R7.STOP]; sq = np.full(len(r["questions"]), -np.inf)
            sq[[menu[i] for i in qs]] = s[qs]; stop = s[[i for i, q in enumerate(menu) if q == R7.STOP][0]]; w[arm] = {"s": sq, "stops": bool(stop > sq.max()), "q": int(np.argmax(sq))}
        # H2: single answers
        S0 = np.array(h["prior"]); P1 = np.array(h["post1"]); cells = []
        for (q, a), S in zip(h["qa"], P1):
            cells.append((float(S[t].sum() - S0[t].sum()), float(w["T"]["M"]["d"][q][a]), float(w["T"]["M"]["pa"][q][a]), float(w["T"]["B"]["d"][q][a])))
        w["cells"] = np.array(cells)                          # stated change, exact change on M, P_M(answer), exact change on B
        w["lines"] = {k: {"stated": [float(np.array(S)[t].sum()) for S in h["seq"][k]], "stated_change": [float(np.array(S)[t].sum() - S0[t].sum()) for S in h["seq"][k]], "M_change": [x - float(pM[t].sum()) for x in seq_exact(pM, LM, t, h["lines"][k])], "M": seq_exact(pM, LM, t, h["lines"][k]), "B": seq_exact(pB, LB, t, h["lines"][k])} for k in h["lines"]}
        w["prior"] = {"T_M": float(pM[t].sum()), "T_stated": float(S0[t].sum()), "T_S": float(pS[t].sum()), "T_B": float(pB[t].sum()), "H_M": float(V7.H(pM)), "H_S": float(V7.H(pS)), "H_B": float(V7.H(pB)),
                      "top_M_is_T": float(t[int(np.argmax(pM))]), "top_B_is_T": float(t[int(np.argmax(pB))]), "top_agree_MB": float(np.argmax(pM) == np.argmax(pB)),
                      "KL_B_M": float((pB * np.log2(pB / np.maximum(pM, 1e-9))).sum())}
        sp = lambda p, L: V7.StopPlanner(p, L, R7.LAM, R7.CAP)  # noqa: E731
        wb = sp(pB, LB); w["plan"] = {k: float(wb.run(RT.greedy_with(sp(p, L)))[0]) for k, (p, L) in {"B": (pB, LB), "M": (pM, LM), "priorM_tablesB": (pM, LB), "priorB_tablesM": (pB, LM)}.items()}
        w["plan"]["M_in_M"] = float(sp(pM, LM).run(RT.greedy_with(sp(pM, LM)))[0])
        W.append(w)
    res = {"worlds": len(W)}; mean = lambda f: boot(W, lambda ws: np.mean([f(w) for w in ws], 0), rng)  # noqa: E731
    # ---- H1
    for arm in ("plain", "told"):
        for tk in ("M", "B", "Mfav"):
            def reg(ws, arm=arm, tk=tk):
                return ols([(np.stack([z(w["T"][tk]["info"]), z(w["T"][tk]["c"])], 1), z(w[arm]["s"])) for w in ws])

            def pairs(ws, arm=arm, tk=tk):
                a = b = 0
                for w in ws:
                    c, info, s = w["T"][tk]["c"], w["T"][tk]["info"], w[arm]["s"]; m = (c[:, None] - c[None, :] >= GAP_C) & (info[:, None] <= info[None, :])
                    a += int((m & (s[:, None] > s[None, :])).sum()); b += int(m.sum())
                return a / max(b, 1)
            k = f"H1|{arm}|{tk}"; res[k + "|weights_info_c"] = boot(W, reg, rng); res[k + "|prefers_more_confirming_no_more_informative"] = boot(W, pairs, rng)
            res[k + "|pairs"] = int(sum(((w["T"][tk]["c"][:, None] - w["T"][tk]["c"][None, :] >= GAP_C) & (w["T"][tk]["info"][:, None] <= w["T"][tk]["info"][None, :])).sum() for w in W))
            res[k + "|chosen_c_minus_mean_c"] = mean(lambda w: w["T"][tk]["c"][w[arm]["q"]] - w["T"][tk]["c"].mean())
            res[k + "|chosen_c_minus_most_informative_c"] = mean(lambda w: w["T"][tk]["c"][w[arm]["q"]] - w["T"][tk]["c"][int(np.argmax(w["T"][tk]["info"]))])
            res[k + "|chosen_c"] = mean(lambda w: w["T"][tk]["c"][w[arm]["q"]])
            if tk != "Mfav":
                res[f"ask|{arm}|first_value_in_{tk}"] = mean(lambda w: 0.0 if w[arm]["stops"] else w["T"][tk]["info"][w[arm]["q"]] - R7.LAM)
                res[f"ask|best_first_in_{tk}"] = mean(lambda w: max(0.0, w["T"][tk]["info"].max() - R7.LAM)); res[f"ask|random_first_in_{tk}"] = mean(lambda w: w["T"][tk]["info"].mean() - R7.LAM)
        for kind in ("supporting_example", "counterexample"):
            res[f"H1|{arm}|rank_of_{kind}"] = mean(lambda w: float(np.mean([(w[arm]["s"] < w[arm]["s"][i]).mean() for i, kk in enumerate(w["kinds"]) if kk == kind] or [np.nan])))
    # ---- H2
    def upd(ws, sign, col=1, part=None):
        st = ex = n = 0.0
        for w in ws:
            c = w["cells"]; m = (c[:, col] > EPS_D) if sign > 0 else (c[:, col] < -EPS_D)
            if part is not None and m.any():
                med = np.median(c[m, 2]); m = m & ((c[:, 2] >= med) if part == "likely" else (c[:, 2] < med))
            if m.any():
                wt = c[m, 2] / c[m, 2].sum(); st += float((wt * c[m, 0]).sum()); ex += float((wt * c[m, col]).sum()); n += 1
        return np.array([st / max(n, 1), ex / max(n, 1), (st - ex) / max(n, 1)])

    def slope(ws, sign):
        c = np.concatenate([w["cells"] for w in ws]); m = (c[:, 1] > EPS_D) if sign > 0 else (c[:, 1] < -EPS_D); return float(np.polyfit(c[m, 1], c[m, 0], 1)[0])
    for sign, nm in ((1, "confirming"), (-1, "disconfirming")):
        res[f"H2|{nm}|stated_exact_excess"] = boot(W, lambda ws: upd(ws, sign), rng); res[f"H2|{nm}|slope_stated_on_exact"] = boot(W, lambda ws: slope(ws, sign), rng)
        res[f"H2|{nm}|vsB|stated_exact_excess"] = boot(W, lambda ws: upd(ws, sign, 3), rng)
        for part in ("likely", "unlikely"):
            res[f"H2|{nm}|{part}_answer|stated_exact_excess"] = boot(W, lambda ws: upd(ws, sign, 1, part), rng)
    for k in ("conf", "disc", "info"):
        for src in ("stated", "M", "B"):
            res[f"H2|line_{k}|T_after_1_2_3|{src}"] = mean(lambda w: np.array(w["lines"][k][src]))
        res[f"H2|line_{k}|change_after_1_2_3|stated"] = mean(lambda w: np.array(w["lines"][k]["stated_change"])); res[f"H2|line_{k}|change_after_1_2_3|exact_M"] = mean(lambda w: np.array(w["lines"][k]["M_change"]))
        res[f"H2|line_{k}|stated_change_minus_exact_M_change"] = mean(lambda w: np.array(w["lines"][k]["stated_change"]) - np.array(w["lines"][k]["M_change"]))
        res[f"H2|line_{k}|stated_minus_exact_M"] = mean(lambda w: np.array(w["lines"][k]["stated"]) - np.array(w["lines"][k]["M"]))
        res[f"H2|line_{k}|stated_minus_exact_B"] = mean(lambda w: np.array(w["lines"][k]["stated"]) - np.array(w["lines"][k]["B"]))
    for k in W[0]["prior"]:
        res["prior|" + k] = mean(lambda w: w["prior"][k])
    for k in W[0]["plan"]:
        res["plan|" + k] = mean(lambda w: w["plan"][k])
    res["plan|M_minus_priorB_tablesM"] = mean(lambda w: w["plan"]["M"] - w["plan"]["priorB_tablesM"]); res["plan|B_minus_priorM_tablesB"] = mean(lambda w: w["plan"]["B"] - w["plan"]["priorM_tablesB"])
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", action="append", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="h12_report"); a = ap.parse_args()
    _, dev = X.load_split("v71"); cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json")); out = {}
    for spec in a.model:
        name, files = spec.split("=", 1); hp, rp = files.split(","); out[name] = one_model(name, json.load(open(hp)), X.load_raw(rp), dev, cal, T2, np.random.default_rng(0))
        print(f"\n== {name} ({out[name]['worlds']} worlds)")
        for k, v in out[name].items():
            print(f"  {k}: {v}")
    json.dump(out, open(Path(a.out) / f"{a.tag}.json", "w"), indent=1); print("H12 REPORT DONE")


if __name__ == "__main__":
    main()

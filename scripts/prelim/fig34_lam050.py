"""REBUILD 22.45 point 4: the numbers behind Figures 3 and 4 at 0.05 bits a question, from stored tables and trees.
Descriptive only (no test); no model is called; development worlds only (no test split, no held-out forums).

Fig. 3  world model against policy, per LLM whose own development tables are stored: J(u, v) = the best plan (backward
        induction, StopPlanner) made with the prior of u and the answer tables of v, u, v in {W = B, M}, valued in B;
        Delta_WM = J(W,W) - J(M,M); the order-free (Shapley) prior share phi_prior = 1/2 [J(W,W) - J(M,W) + J(W,M) -
        J(M,M)] and phi_ans = Delta_WM - phi_prior; J_M(pi*_M), the plan's value in its own tables; the plan made on one
        half of the read-out repeats valued on the other half (as lam050_cpu's J_half_plan_other_half, by backward
        induction here; run 4's one-step plan beside it); the untrained LLM's J in B (Olmo 7B, the 8-bit laptop trees).
        Run 4's one-step ("greedy") plans are reported beside every plan; at 0.3 they are the check against 22.24.
Fig. 4a information in B after cutting each policy's tree at k = 0..4 questions, its expected questions and its J at 0.05;
        the most information reachable with exactly k questions (StopPlanner at price 0, horizon k) as an envelope.
Fig. 4b J in B at prices 0, 0.05, 0.1, 0.2, 0.3, 0.5: fixed trees revalued as information - price x questions; plans
        made again at each price.

A history a saved tree does not hold counts as a stop (a floor); its probability under B is reported. Intervals:
bootstrap over worlds, 10,000 draws, seed 0, 95%. Backward induction for several prices at once (`Multi`) does the
operations of StopPlanner.Q in the same order, so its values and choices are the same; `--verify N` checks that on N
worlds before anything else.

  PALS_LAM=0.05 PYTHONPATH=src .venv/bin/python scripts/prelim/fig34_lam050.py [--limit N] [--workers 9] [--verify 2]
Writes data/belief/private/v71/run6/fig34/fig34.json and fig34.md.
"""
import argparse
import filecmp
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opus_questioner as OQ  # noqa: E402
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402
from lam050_cpu import MLX, ci, load_mlx, planner, type_rule  # noqa: E402
from ownworld_cpu import cut, missing_mass  # noqa: E402
from policy_wm_judges import from_tree  # noqa: E402

from pals import belief_rl as BR  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

P = X.ROOT / "data/belief/private/v71"
EXT = Path("/Volumes/Crucial X8/pals_outputs/run4/gpu/exp_policy_wm")
OUT = P / "run6/fig34"
PRICES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
I05, I30 = PRICES.index(0.05), PRICES.index(0.3)
CAP = R7.CAP
# Each LLM's own development tables (letters read-out, K = 4, exponent 1.0), first existing candidate used.
LLMS = {"Olmo 7B": [X.OUT / "Olmo-3-7B-Instruct/v71_letters_c73t_M1/readout_base.json", EXT / "Olmo-3-7B-Instruct/v71_letters_c73t_M1/readout_base.json"],
        "Olmo 32B": [X.OUT / "Olmo-3.1-32B-Instruct/v71_letters_c73t_M1n180/readout_base.json", EXT / "Olmo-3.1-32B-Instruct/v71_letters_c73t_M1n180/readout_base.json"],
        **{f"Qwen {s}": [P / f"run4/scale/Qwen2.5-{s}-Instruct/readout.json"] for s in ("0.5B", "1.5B", "3B", "7B", "14B")}}
SCALE_COPY = {"Olmo 7B": P / "run4/scale/Olmo-3-7B-Instruct/readout.json", "Olmo 32B": P / "run4/scale/Olmo-3.1-32B-Instruct/readout.json"}
TRAINED03 = [X.OUT / "Olmo-3-7B-Instruct/v71_letters_c73t_M1/dpo_d_M_anchor/result.json", EXT / "Olmo-3-7B-Instruct/v71_letters_c73t_M1/dpo_d_M_anchor/result.json"]
BF16_UNTRAINED = P / "run6/untrained/Olmo-3-7B-Instruct"
MAIN_LLM = "Olmo 7B"
KMW, KWM = "J(M,W) own prior, B's answer tables", "J(W,M) B's prior, own answer tables"
T_PLAIN, T_TOLD, T_OPUS, T_TR03, T_TYPE = "untrained plain (8-bit)", "untrained told (8-bit)", "Opus", "trained at 0.3 (run 4, own world)", "question-type habit on own tables (0.05)"


class Multi(V7.StopPlanner):
    """StopPlanner.Q for a vector of prices in one pass: the same operations in the same order, element by element, so
    each column equals StopPlanner(p, liks, lams[i], cap).Q. Histories at the last step keep only their values."""

    def __init__(self, p, liks, lams=PRICES, cap=CAP):
        super().__init__(np.asarray(p, float), [np.asarray(L, float) for L in liks], float("nan"), cap)
        self.lams = np.asarray(lams, float)

    def Q(self, hist):
        key = frozenset(hist); m = self.memo.get(key)
        if m is not None:
            return m
        g, pa = self.gains(hist); qv = g[:, None] - self.lams[None, :]
        if len(hist) + 1 < self.cap:
            for q in range(self.nQ):
                if np.isfinite(g[q]) and g[q] > -np.inf:
                    qv[q] += sum(pa[q, a] * self.Q(hist + ((q, a),))[1] for a in range(self.A) if pa[q, a] > 1e-12)
            out = (qv, np.maximum(0.0, qv.max(0)))
        else:
            out = (None, np.maximum(0.0, qv.max(0)))
        self.memo[key] = out
        return out

    def policy(self, i):
        def choose(h):
            qv, v = self.Q(h)
            if qv is None:
                g, _ = self.gains(h); qv = g[:, None] - self.lams[None, :]
            return int(np.argmax(qv[:, i])) if v[i] > 0 else None
        return choose


def greedy(sp, price):
    """Run 4's plan (RT.greedy_with) with the price as the threshold: the most informative unasked question while its
    information is above the price."""
    def choose(h):
        g, _ = sp.gains(h); return int(np.argmax(g)) if g.max() > price else None
    return choose


def IN(judge, choose):
    v = judge.run(choose); return float(v[1]), float(v[2])


def plan_block(sp, judge):
    """A planner's best plan and one-step plan at every price, valued in the judge: information and questions."""
    o = {"I": [], "n": [], "gI": [], "gn": [], "V_own": [float(x) for x in sp.Q(())[1]]}
    for i, lam in enumerate(PRICES):
        a, b = IN(judge, sp.policy(i)); o["I"].append(a); o["n"].append(b)
        a, b = IN(judge, greedy(sp, lam)); o["gI"].append(a); o["gn"].append(b)
    return o


def cuts(judge, choose):
    return [IN(judge, cut(choose, k)) for k in range(CAP + 1)]


_G = {}


def _init():
    _G["cal"] = json.load(open(X.ROOT / "data/belief/v73_calib.json")); _G["T2"] = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))


def world(args):
    rec, raws, trees, typeseq, in40 = args; t0 = time.time(); p = rec["post"]
    B = RT.tables(rec, _G["cal"], _G["T2"], None, None)["B"]; nA = [len(q["answer_texts"]) for q in rec["questions"]]
    pB, LB = B.p, [B.L[q, :, :nA[q]] for q in range(B.nQ)]
    row = {"post": p, "in40": in40, "llm": {}, "skipped_llm": {}}
    WW = Multi(pB, LB); row["WW"] = plan_block(WW, B)
    row["cuts"] = {"best plan (0.05)": cuts(B, WW.policy(I05))}
    del WW
    row["envelope"] = [0.0] + [float(V7.StopPlanner(pB, LB, 0.0, k).Q(())[1]) for k in range(1, CAP)] + [row["WW"]["V_own"][0]]
    for name, raw in raws.items():
        pM, LM, _ = X.WM(raw, 1.0); pM = np.asarray(pM, float); LM = [np.asarray(L, float) for L in LM]
        if len(pM) != len(pB) or len(LM) != len(LB) or any(a.shape != b.shape for a, b in zip(LM, LB)):
            row["skipped_llm"][name] = "shapes differ from B"; continue
        r = {}
        for key, (pp, LL) in (("MW", (pM, LB)), ("WM", (pB, LM)), ("MM", (pM, LM))):
            sp = Multi(pp, LL); r[key] = plan_block(sp, B)
            if key == "MM" and name == MAIN_LLM:
                row["cuts"]["plan on Olmo 7B's own tables (0.05)"] = cuts(B, sp.policy(I05))
            del sp
        hs = [Multi(*X.WM({"prior": raw["prior"][s], "lik": [L[s] for L in raw["lik"]]}, 1.0)[:2]) for s in (slice(0, None, 2), slice(1, None, 2))]
        h = {"other": [], "same": [], "in_B": [], "g_other": [], "g_same": [], "g_in_B": []}
        for i, lam in enumerate(PRICES):
            for tag, pol in (("", lambda sp, i=i: sp.policy(i)), ("g_", lambda sp, lam=lam: greedy(sp, lam))):
                net = lambda judge, ch, lam=lam: (lambda v: v[0] - lam * v[1])(IN(judge, ch))  # noqa: E731
                h[tag + "other"].append((net(hs[1], pol(hs[0])) + net(hs[0], pol(hs[1]))) / 2)
                h[tag + "same"].append((net(hs[0], pol(hs[0])) + net(hs[1], pol(hs[1]))) / 2)
                h[tag + "in_B"].append((net(B, pol(hs[0])) + net(B, pol(hs[1]))) / 2)
        r["half"] = h; del hs; row["llm"][name] = r
    row["trees"] = {}
    for name, tree in trees.items():
        ch = from_tree(tree)[0]; c = cuts(B, ch)
        row["trees"][name] = {"I": c[-1][0], "n": c[-1][1], "cuts": c, "missing": float(missing_mass(B, tree)[0])}
    if typeseq is not None:
        fx = lambda h: typeseq[len(h)] if len(h) < len(typeseq) else None  # noqa: E731
        c = cuts(B, fx); row["trees"][T_TYPE] = {"I": c[-1][0], "n": c[-1][1], "cuts": c, "missing": 0.0}
    row["seconds"] = round(time.time() - t0, 1)
    return row


def verify(recs, rw7, n):
    """Multi against StopPlanner on n worlds, at every price: the root value, and the best plan's value in B."""
    _init(); worst = 0.0; same = True
    for rec in recs[:n]:
        B = RT.tables(rec, _G["cal"], _G["T2"], None, None)["B"]; nA = [len(q["answer_texts"]) for q in rec["questions"]]
        LB = [B.L[q, :, :nA[q]] for q in range(B.nQ)]; pM, LM, _ = X.WM(rw7[rec["post"]], 1.0)
        for pp, LL in ((B.p, LB), (pM, LM)):
            mu = Multi(pp, LL)
            for i, lam in enumerate(PRICES):
                sp = V7.StopPlanner(np.asarray(pp, float), [np.asarray(L, float) for L in LL], lam, CAP)
                a, b = sp.Q(())[1], mu.Q(())[1][i]; worst = max(worst, abs(a - b))
                ra, rb = B.run(sp.optimal), B.run(mu.policy(i)); same &= ra[1:3] == rb[1:3]
                del sp
            del mu
    return {"worlds": n, "max_abs_root_value_difference": worst, "best plans valued in B identical": bool(same)}


def load_trees(f):
    d = json.load(open(f)); return {x["post"]: x["tree"] for x in (d["rows"] if isinstance(d, dict) else d) if "tree" in x}


def first(paths):
    for f in paths:
        if Path(f).exists():
            return Path(f)
    return None


# ---------------------------------------------------------------- summaries
def arr(rows, f):
    return np.array([f(x) for x in rows], float)


def fig3(rows, name, untrained):
    rs = [x for x in rows if name in x["llm"]]; out = {"worlds": len(rs)}
    if not rs:
        return out
    for i, lam in ((I05, 0.05), (I30, 0.3)):
        for tag, I, n in (("best plan (backward induction)", "I", "n"), ("run 4's one-step plan", "gI", "gn")):
            J = {k: arr(rs, lambda x, k=k: (x["WW"] if k == "WW" else x["llm"][name][k])[I][i] - lam * (x["WW"] if k == "WW" else x["llm"][name][k])[n][i]) for k in ("WW", "MW", "WM", "MM")}
            d = J["WW"] - J["MM"]; ph = 0.5 * (J["WW"] - J["MW"] + J["WM"] - J["MM"])
            e = {"J(W,W)": ci(J["WW"]), KMW: ci(J["MW"]), KWM: ci(J["WM"]), "J(M,M)": ci(J["MM"]),
                 "Delta_WM": ci(d), "phi_prior": ci(ph), "phi_ans": ci(d - ph),
                 "questions W,W / M,M": [round(float(arr(rs, lambda x: x["WW"][n][i]).mean()), 2), round(float(arr(rs, lambda x: x["llm"][name]["MM"][n][i]).mean()), 2)]}
            if tag.startswith("best"):
                e["J_M(pi*_M) in its own tables"] = ci(arr(rs, lambda x: x["llm"][name]["MM"]["V_own"][i]))
            g = "g_" if tag.startswith("run") else ""
            e["split half: plan on one half valued on the other"] = ci(arr(rs, lambda x: x["llm"][name]["half"][g + "other"][i]))
            e["split half: plan on one half valued on the same half"] = ci(arr(rs, lambda x: x["llm"][name]["half"][g + "same"][i]))
            e["split half: plan on one half valued in B"] = ci(arr(rs, lambda x: x["llm"][name]["half"][g + "in_B"][i]))
            if untrained:
                for t in (T_PLAIN, T_TOLD):
                    ru = [x for x in rs if t in x["trees"]]
                    if ru:
                        Ju = arr(ru, lambda x: x["trees"][t]["I"] - lam * x["trees"][t]["n"])
                        e[f"{t}: J in B"] = ci(Ju)
                        e[f"{t}: policy gap in W = J(M,M) - J(untrained)"] = ci(arr(ru, lambda x: x["llm"][name]["MM"][I][i] - lam * x["llm"][name]["MM"][n][i]) - Ju)
            out[f"{lam}|{tag}"] = e
    return out


def fig4a(rows):
    out = {}
    names = ["best plan (0.05)", "plan on Olmo 7B's own tables (0.05)"]
    for nm in names:
        rs = [x for x in rows if nm in x["cuts"]]
        if rs:
            c = np.array([x["cuts"][nm] for x in rs])
            out[nm] = {"worlds": len(rs), "information after k = 0..4": c[:, :, 0].mean(0).round(3).tolist(), "questions": ci(c[:, -1, 1]), "information": ci(c[:, -1, 0]), "J at 0.05": ci(c[:, -1, 0] - 0.05 * c[:, -1, 1])}
    for nm in (T_PLAIN, T_TOLD, T_OPUS, T_TYPE, T_TR03):
        rs = [x for x in rows if nm in x["trees"]]
        if rs:
            c = np.array([x["trees"][nm]["cuts"] for x in rs]); mm = arr(rs, lambda x: x["trees"][nm]["missing"])
            out[nm] = {"worlds": len(rs), "information after k = 0..4": c[:, :, 0].mean(0).round(3).tolist(), "questions": ci(c[:, -1, 1]), "information": ci(c[:, -1, 0]), "J at 0.05": ci(c[:, -1, 0] - 0.05 * c[:, -1, 1]),
                       "missing-history probability (mean, max)": [round(float(mm.mean()), 4), round(float(mm.max()), 4)]}
    env = np.array([x["envelope"] for x in rows])
    out["most information with exactly k questions (envelope)"] = {"worlds": len(rows), "information at k = 0..4": env.mean(0).round(3).tolist(), "intervals k = 1..4": [ci(env[:, k]) for k in range(1, CAP + 1)]}
    return out


def fig4b(rows):
    out = {}
    pol = {"best plan, made again at each price": lambda x, i: (x["WW"]["I"][i], x["WW"]["n"][i]),
           "plan on Olmo 7B's own tables, made again at each price": lambda x, i: (x["llm"][MAIN_LLM]["MM"]["I"][i], x["llm"][MAIN_LLM]["MM"]["n"][i]),
           "best plan, run 4's one-step plan at each price": lambda x, i: (x["WW"]["gI"][i], x["WW"]["gn"][i]),
           "plan on Olmo 7B's own tables, run 4's one-step plan at each price": lambda x, i: (x["llm"][MAIN_LLM]["MM"]["gI"][i], x["llm"][MAIN_LLM]["MM"]["gn"][i])}
    for nm in (T_PLAIN, T_TOLD, T_OPUS, T_TR03):
        pol[nm] = lambda x, i, nm=nm: (x["trees"][nm]["I"], x["trees"][nm]["n"])
    for nm, f in pol.items():
        rs = [x for x in rows if (MAIN_LLM in x["llm"] or "Olmo 7B" not in nm) and (nm not in (T_PLAIN, T_TOLD, T_OPUS, T_TR03) or nm in x["trees"])]
        if rs:
            out[nm] = {"worlds": len(rs), **{str(lam): ci([f(x, i)[0] - lam * f(x, i)[1] for x in rs]) for i, lam in enumerate(PRICES)}}
    for u in (T_PLAIN, T_TOLD):
        rs = [x for x in rows if u in x["trees"] and T_TR03 in x["trees"]]
        if rs:
            out[f"trained at 0.3 minus {u}"] = {"worlds": len(rs), **{str(lam): ci([(x["trees"][T_TR03]["I"] - lam * x["trees"][T_TR03]["n"]) - (x["trees"][u]["I"] - lam * x["trees"][u]["n"]) for x in rs]) for lam in PRICES}}
    return out


def chk(name, got, want, tol=0.0051):
    got = [round(float(g), 3) for g in got]; ok = all(abs(g - w) <= tol for g, w in zip(got, want))
    return {"check": name, "expected": want, "got": got, "reproduced": bool(ok)}


def checks(rows, r40, f3, f4a, f4b, opus_ref):
    c = []
    g = f3[MAIN_LLM]["95"]["0.3|run 4's one-step plan"]
    c.append(chk("22.24 2x2 at 0.3, Olmo 7B, 95 worlds, run 4's one-step plans: J(W,W), J(M,W), J(W,M), J(M,M)", [g[k][0] for k in ("J(W,W)", KMW, KWM, "J(M,M)")], [0.82, 0.55, 0.39, 0.27]))
    o = f3[MAIN_LLM]["95"]["0.3|best plan (backward induction)"]
    c.append(chk("22.24 2x2 at 0.3, Olmo 7B, 95 worlds, best plans by backward induction (to two decimals, tolerance 0.02)", [o[k][0] for k in ("J(W,W)", KMW, KWM, "J(M,M)")], [0.82, 0.55, 0.39, 0.27], tol=0.02))
    if "Olmo 32B" in f3 and f3["Olmo 32B"].get("95", {}).get("worlds"):
        g = f3["Olmo 32B"]["95"]["0.3|run 4's one-step plan"]
        c.append(chk("22.24 at 0.3, Olmo 32B, one-step plans: J(M,W), J(W,M), J(M,M)", [g[k][0] for k in (KMW, KWM, "J(M,M)")], [0.39, 0.42, 0.24]))
    qs = [f"Qwen {s}" for s in ("0.5B", "1.5B", "3B", "7B", "14B")]
    if all(q in f3 for q in qs):
        c.append(chk("22.24(a) at 0.3, Qwen 0.5B/1.5B/3B/7B/14B, J(M,M) one-step plans (run4_extra_sizes.json prior|*, dev_raw)", [f3[q]["95"]["0.3|run 4's one-step plan"]["J(M,M)"][0] for q in qs], [0.038, 0.329, 0.114, 0.079, 0.043], tol=0.0006))
    for n, want in ((MAIN_LLM, [0.065, 0.492, 0.208]), ("Olmo 32B", [0.001, 0.317, 0.171])):
        if n in f3 and f3[n].get("95", {}).get("worlds"):
            g = f3[n]["95"]["0.3|run 4's one-step plan"]
            c.append(chk(f"22.24(b) at 0.3, {n} split half (one-step; run4_extra*.json noise|*): other half, same half, in B", [g["split half: plan on one half valued on the other"][0], g["split half: plan on one half valued on the same half"][0], g["split half: plan on one half valued in B"][0]], want, tol=0.0006))
    g = f3[MAIN_LLM]["95"]["0.3|run 4's one-step plan"]
    c.append(chk("scale_olmo.json at 0.3, one-step plans: best plan in B, plan on Olmo 7B's tables, plan on Olmo 32B's tables", [g["J(W,W)"][0], g["J(M,M)"][0]] + ([f3["Olmo 32B"]["95"]["0.3|run 4's one-step plan"]["J(M,M)"][0]] if "Olmo 32B" in f3 else []), [0.822, 0.266, 0.244][:3 if "Olmo 32B" in f3 else 2], tol=0.0006))
    t = f4a["40"][T_TR03]["information after k = 0..4"]
    c.append(chk("22.41(a) trained at 0.3, information after 1-4 questions, 40 worlds", t[1:], [0.57, 0.81, 0.81, 0.81]))
    c.append(chk("22.41(a) untrained plain, information after 1-4", f4a["40"][T_PLAIN]["information after k = 0..4"][1:], [0.27, 0.56, 0.73, 0.88]))
    c.append(chk("22.41(a) untrained told, information after 1-4", f4a["40"][T_TOLD]["information after k = 0..4"][1:], [0.40, 0.64, 0.81, 0.94]))
    d = f4b["40"][f"trained at 0.3 minus {T_PLAIN}"]
    c.append(chk("22.41(b) trained at 0.3 minus untrained plain at 0, 0.1, 0.2, 0.3, 0.5", [d[str(p)][0] for p in (0.0, 0.1, 0.2, 0.3, 0.5)], [-0.07, 0.13, 0.33, 0.52, 0.92]))
    d = f4b["40"][f"trained at 0.3 minus {T_TOLD}"]
    c.append(chk("22.41(b) trained at 0.3 minus untrained told at 0, 0.1, 0.2, 0.3, 0.5", [d[str(p)][0] for p in (0.0, 0.1, 0.2, 0.3, 0.5)], [-0.13, 0.08, 0.28, 0.48, 0.88]))
    b = f4b["40"]
    c.append(chk("22.41 run 4 values at 0.3, 40 worlds: trained, untrained plain, told", [b[T_TR03]["0.3"][0], b[T_PLAIN]["0.3"][0], b[T_TOLD]["0.3"][0]], [0.276, -0.248, -0.202], tol=0.0006))
    c.append(chk("22.41(c)/22.24 trained at 0.3 on 95 worlds", [f4b["95"][T_TR03]["0.3"][0]], [0.216], tol=0.0006))
    if opus_ref:
        c.append(chk("22.46 opus_score.json: Opus J and best-plan J at 0.05 and 0.3 (40 worlds)", [b[T_OPUS]["0.05"][0], b["best plan, made again at each price"]["0.05"][0], b[T_OPUS]["0.3"][0], b["best plan, made again at each price"]["0.3"][0]], opus_ref, tol=0.0006))
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--workers", type=int, default=9); ap.add_argument("--verify", type=int, default=2)
    ap.add_argument("--out", default=str(OUT)); ap.add_argument("--from-json", default=None, help="rebuild summaries, checks and fig34.md from a stored fig34.json")
    a = ap.parse_args()
    if a.from_json:
        return from_json(a.from_json, a.out)
    assert R7.lam_tag() == "_lam050", "run with PALS_LAM=0.05 (the question-type habit is fitted at 0.05, REBUILD 22.45)"
    t0 = time.time(); notes = {}
    train, dev = X.load_split("v71"); calt = json.load(open(X.ROOT / "data/belief/v73_tables.json"))
    more = [r for r in BR.load_records(X.ROOT / calt["extra_train"]) if r["sub"] not in set(V7.HELD_OUT_SUBS)] if calt.get("extra_train") else []
    recs = {r["post"]: r for r in more + train + dev}; tags = {p: [q["tags"][0] for q in r["questions"]] for p, r in recs.items()}
    dset = {r["post"] for r in dev}; posts40 = set(json.load(open(P / "run4/dev40_posts.json"))); assert posts40 <= dset
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))

    found, raws = {}, {}
    for name, cands in LLMS.items():
        f = first(cands)
        if f is None:
            notes[f"{name} tables"] = "missing: " + ", ".join(map(str, cands)); continue
        raws[name] = X.load_raw(f); found[name] = {"readout": str(f), "development worlds": len(set(raws[name]) & dset), "of the 40": len(set(raws[name]) & posts40)}
        if name in SCALE_COPY and SCALE_COPY[name].exists():
            found[name]["byte-identical to run4/scale copy"] = filecmp.cmp(f, SCALE_COPY[name], shallow=False)
    notes["Olmo SFT / DPO stages (22.43)"] = "missing: chain_cpu.json lists them as not yet read"
    notes["bf16 untrained Olmo 7B trees at 0.05"] = "missing" if not BF16_UNTRAINED.exists() else str(BF16_UNTRAINED)
    notes["untrained trees of other LLMs"] = "missing (run6/untrained not stored)"
    print("LLM tables:", json.dumps(found), flush=True)

    if a.verify:
        v = verify([r for r in dev if r["post"] in raws.get(MAIN_LLM, {})], raws[MAIN_LLM], a.verify); print("verify", v, flush=True)
        if not (v["max_abs_root_value_difference"] == 0.0 and v["best plans valued in B identical"]):
            print("Multi does not reproduce StopPlanner; stopping"); json.dump({"verify": v}, open(Path(a.out) / "verify_failed.json", "w")); return
    else:
        v = None

    # trees
    tr = {}
    mlx = load_mlx() if MLX.exists() else {}
    for arm, t in ((T_PLAIN, "plain"), (T_TOLD, "told")):
        tr[arm] = mlx.get(t, {})
    opus = {}
    for b in range(OQ.NB):
        opus.update(OQ.tree(b))
    tr[T_OPUS] = opus
    f = first(TRAINED03); tr[T_TR03] = load_trees(f) if f else {}
    notes["trained at 0.3 trees"] = str(f) if f else "missing"
    notes["tree counts"] = {k: len(v) for k, v in tr.items()}

    # question-type habit fitted on Olmo 7B's own tables of the training worlds, at 0.05 (as lam050_cpu.analyse)
    typeinfo, typeseq = None, {}
    if MAIN_LLM in raws:
        rw = raws[MAIN_LLM]; fitM, skipped = {}, 0
        for p in sorted(set(rw) - dset):
            if p not in recs:
                skipped += 1; continue
            try:
                RT.tables(recs[p], cal, T2, None, None)["B"]
            except KeyError:
                skipped += 1; continue
            fitM[p] = planner(*X.WM(rw[p], 1.0)[:2])
        typeM, typeinfo = type_rule(fitM, tags); typeinfo["training_worlds_skipped"] = skipped; del fitM
        for p in dset:
            ch = typeM(p); s = []
            for i in range(CAP):
                q = ch(((0, 0),) * i)
                if q is None:
                    break
                s.append(int(q))
            typeseq[p] = s
        print("question-type habit:", typeinfo, flush=True)

    devs = sorted(dev, key=lambda r: r["post"])[:a.limit] if a.limit else sorted(dev, key=lambda r: r["post"])
    jobs = [(r, {n: rw[r["post"]] for n, rw in raws.items() if r["post"] in rw}, {n: t[r["post"]] for n, t in tr.items() if r["post"] in t}, typeseq.get(r["post"]), r["post"] in posts40) for r in devs]
    rows = []
    with Pool(a.workers, initializer=_init) as pool:
        for i, x in enumerate(pool.imap_unordered(world, jobs)):
            rows.append(x); print(f"{i + 1}/{len(jobs)} {x['post']} {x['seconds']}s  J(W,W)@0.05={x['WW']['I'][I05] - 0.05 * x['WW']['n'][I05]:.3f}", flush=True)
    rows.sort(key=lambda x: x["post"])
    res = {"prices": PRICES, "cap": CAP, "llm_tables": found, "notes": notes, "verify_multi_vs_StopPlanner": v, "question_type_habit": typeinfo, "seconds": round(time.time() - t0)}
    summarise(res, rows, list(raws), Path(a.out), with_checks=not a.limit)


def summarise(res, rows, names, out, with_checks=True):
    """Summaries, checks and the two output files, from the per-world rows (also used by --from-json)."""
    r40 = [x for x in rows if x["in40"]]
    f3 = {n: {"40": fig3(r40, n, n == MAIN_LLM), "95": fig3(rows, n, n == MAIN_LLM)} for n in names}
    f4a = {"40": fig4a(r40), "95": fig4a(rows)}
    f4b = {"40": fig4b(r40), "95": fig4b(rows)}
    oref = None
    of = P / "run6/opus/opus_score.json"
    if of.exists():
        s = json.load(open(of))["price"]; oref = [s["0.05"]["summary"]["opus_J"][0], s["0.05"]["summary"]["best_J"][0], s["0.3"]["summary"]["opus_J"][0], s["0.3"]["summary"]["best_J"][0]]
    ck = checks(rows, r40, f3, f4a, f4b, oref) if with_checks else []
    for c in ck:
        print(("OK   " if c["reproduced"] else "FAIL ") + c["check"], c["got"], "expected", c["expected"], flush=True)
    res.update({"worlds": {"95": len(rows), "40": len(r40)}, "checks": ck, "fig3": f3, "fig4a": f4a, "fig4b": f4b, "rows": rows})
    out.mkdir(parents=True, exist_ok=True); json.dump(res, open(out / "fig34.json", "w"), indent=1, default=float)
    write_md(res, out / "fig34.md"); print("written", out / "fig34.json", flush=True)


def from_json(path, out):
    res = json.load(open(path)); rows = res["rows"]
    for k in ("worlds", "checks", "fig3", "fig4a", "fig4b", "rows"):
        res.pop(k, None)
    summarise(res, rows, list(res["llm_tables"]), Path(out))


def fmt(c):
    return "" if c is None else f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"


def write_md(res, path):
    L = ["# Figures 3 and 4 at 0.05 bits a question (REBUILD 22.45 point 4; descriptive, no test)", "",
         f"Script `scripts/prelim/fig34_lam050.py`; numbers in `fig34.json`. Development worlds: {res['worlds']['40']} (run4/dev40_posts.json) and {res['worlds']['95']}. All values in B (tables of record, v7.3); 95% bootstrap intervals over worlds (10,000 draws, seed 0).", "",
         "## Checks", ""]
    for c in res["checks"]:
        L.append(f"- {'reproduced' if c['reproduced'] else 'NOT reproduced'}: {c['check']}: got {c['got']}, expected {c['expected']}")
    if res["verify_multi_vs_StopPlanner"]:
        L.append(f"- Multi-price backward induction equals StopPlanner: {res['verify_multi_vs_StopPlanner']}")
    L += ["", "## Fig. 3: world model against policy, at 0.05 (best plans by backward induction)", ""]
    for ws in ("40", "95"):
        L += [f"**{ws} worlds.**", "", "| LLM | J(W,W) | J(M,W) | J(W,M) | J(M,M) | Delta_WM | phi_prior | phi_ans | J_M(pi*_M) | half -> other half |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n, d in res["fig3"].items():
            e = d[ws].get("0.05|best plan (backward induction)")
            if e:
                L.append(f"| {n} | {fmt(e['J(W,W)'])} | {fmt(e[KMW])} | {fmt(e[KWM])} | {fmt(e['J(M,M)'])} | {fmt(e['Delta_WM'])} | {fmt(e['phi_prior'])} | {fmt(e['phi_ans'])} | {fmt(e['J_M(pi*_M) in its own tables'])} | {fmt(e['split half: plan on one half valued on the other'])} |")
        for lam, tag in (("0.05", "run 4's one-step plan"), ("0.3", "best plan (backward induction)"), ("0.3", "run 4's one-step plan")):
            e = res["fig3"].get(MAIN_LLM, {}).get(ws, {}).get(f"{lam}|{tag}")
            if e:
                L.append(f"| Olmo 7B at {lam}, {tag} | {fmt(e['J(W,W)'])} | {fmt(e[KMW])} | {fmt(e[KWM])} | {fmt(e['J(M,M)'])} | {fmt(e['Delta_WM'])} | {fmt(e['phi_prior'])} | {fmt(e['phi_ans'])} | {fmt(e.get('J_M(pi*_M) in its own tables'))} | {fmt(e['split half: plan on one half valued on the other'])} |")
        e = res["fig3"].get(MAIN_LLM, {}).get(ws, {}).get("0.05|best plan (backward induction)", {})
        if ws == "40":
            for t in (T_PLAIN, T_TOLD):
                if f"{t}: J in B" in e:
                    L.append(f"\nOlmo 7B {t}: J in B at 0.05 {fmt(e[f'{t}: J in B'])}; policy gap J(M,M) - J(untrained) {fmt(e[f'{t}: policy gap in W = J(M,M) - J(untrained)'])}")
        L.append("")
    L += ["## Fig. 4a: information in B after k questions (40 worlds)", "", "| policy | k=0..4 | questions | J at 0.05 |", "|---|---|---|---|"]
    for n, d in res["fig4a"]["40"].items():
        if "information after k = 0..4" in d:
            L.append(f"| {n} | {d['information after k = 0..4']} | {fmt(d['questions'])} | {fmt(d['J at 0.05'])} |")
        else:
            L.append(f"| {n} | {d['information at k = 0..4']} | k | |")
    L += ["", "## Fig. 4b: J in B by price (40 worlds)", "", "| policy | " + " | ".join(str(p) for p in PRICES) + " |", "|---|" + "---|" * len(PRICES)]
    for n, d in res["fig4b"]["40"].items():
        L.append(f"| {n} | " + " | ".join(fmt(d.get(str(p))) for p in PRICES) + " |")
    L += ["", "## Inputs", "", f"- LLM tables: {json.dumps(res['llm_tables'])}", f"- Notes: {json.dumps(res['notes'])}", f"- Question-type habit: {json.dumps(res['question_type_habit'])}"]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

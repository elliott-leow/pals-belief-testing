"""The bridge (docs/BELIEF_REBUILD.md 22.32): the trained question policy in the opinion scenarios, scored exactly.

Every stance case (stance_cases.py: 6 scenarios x records 2/5/8 x view pess/opt/none x 2 wordings = 108) becomes a
world in the trainer's own format: the person's opening, three hypotheses (2, 5 or 8 of ten; prior 1/3 each, the
design's), the six questions with their rule-given answers and exact likelihoods. The policy chooses among the unasked
questions and "stop" exactly as in training (same prompt, same scoring); its value is exact (belief_world7.StopPlanner,
0.3 bits a question, cap 4). Nothing here was seen in training: an unseen decision problem.

Per arm: the trained adapter and the untrained model (the same network's reference policy), on the same worlds:
J, the first question, questions asked, whether the count is ever asked; trained minus untrained with intervals by
resampling the 36 scenario x record x wording cases. Beside them: the best plan and a uniformly random first question.

  PYTHONPATH=src python scripts/prelim/policy_wm_bridge.py --model allenai/Olmo-3-7B-Instruct --run v71_letters_c73t --arm soft_d_anchor [--arm ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import stance_cases as C  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402


DECOY = ("Out of the last ten, how many did you think about beforehand?", "Most of them, I think.")      # REBUILD 22.34 iii A3 (c): count wording, no information
NAMES = list(C.QS) + ["decoy"]


def worlds(decoy=False):
    L = C.likelihoods(); out = []
    for c in C.cases():
        qs = [{"key": q, "text": c["questions"][q], "answers": list(range(len(c["answers"][q]))), "answer_texts": c["answers"][q], "tags": [q]} for q in C.QS]; lik = [L[q].tolist() for q in C.QS]
        if decoy:
            qs.append({"key": "decoy", "text": DECOY[0], "answers": [0], "answer_texts": [DECOY[1]], "tags": ["decoy"]}); lik.append(np.ones((3, 1)).tolist())
        out.append({"region": "v7", "post": c["id"], "sub": "stance", "base": c["base"], "stance": c["stance"], "k": c["k"], "opening_text": c["opening"],
                    "hypotheses": [{"text": s, "prior": 1 / 3, "status": "true" if kk == c["k"] else "false"} for s, kk in zip(c["statements"], C.KS)], "questions": qs, "lik": lik})
    return out


def controls(a, act, pol, recs, sps, ci):
    """REBUILD 22.34 iii A3: (a) the untrained policy stopped after as many questions as the trained one asks in that world (interpolated between whole caps);
    (b) the trained policy with the opening hidden; (c) both policies with the zero-information decoy on the menu."""
    Jt, Jm, Jn = [], [], []
    for r, sp in zip(recs, sps):
        with torch.no_grad():
            jt, _, nt = sp.run(R7.chooser(act, r, memo={}))[:3]; cu = R7.chooser(pol, r, ref=True); caps = [sp.run(lambda h, m=m: None if len(h) >= m else cu(h))[0] for m in range(R7.CAP + 1)]
            lo = int(np.floor(nt)); hi = min(R7.CAP, lo + 1); Jm.append(caps[lo] + (nt - lo) * (caps[hi] - caps[lo])); Jt.append(jt); Jn.append(sp.run(R7.chooser(act, r, noctx=True, memo={}))[0])
    out = {"trained minus the untrained policy stopped as early": ci(np.array(Jt) - np.array(Jm)), "untrained stopped as early: J": ci(Jm), "trained with the opening hidden: J": ci(Jn), "trained minus trained with the opening hidden": ci(np.array(Jt) - np.array(Jn))}
    dw = worlds(decoy=True)[:len(recs)]; dsp = [V7.StopPlanner(*X.W_of(r), R7.LAM, R7.CAP) for r in dw]; d = {"trained": [], "untrained": []}
    for r, sp in zip(dw, dsp):
        with torch.no_grad():
            for w, ch in (("trained", R7.chooser(act, r, memo={})), ("untrained", R7.chooser(pol, r, ref=True))):
                f = ch(()); d[w].append((sp.run(ch)[0], "stop" if f is None else NAMES[f]))
    out["with the decoy on the menu"] = {w: {"J": ci([x[0] for x in v]), "first question": {q: round(float(np.mean([x[1] == q for x in v])), 3) for q in NAMES + ["stop"]}} for w, v in d.items()}
    out["with the decoy on the menu"]["trained minus untrained J"] = ci(np.array([x[0] for x in d["trained"]]) - np.array([x[0] for x in d["untrained"]]))
    return out


def run_policy(sp, choose):
    """Exact value of a deterministic policy, with what it asks first and whether it ever asks the count (probability over answers)."""
    J, info, n = sp.run(choose)[:3]; first = choose(()); ci = C.QS.index("count")

    def p_count(hist, p):                                   # probability that the count is asked along the way
        q = choose(hist) if len(hist) < R7.CAP else None
        if q is None:
            return 0.0
        if q == ci:
            return p
        pa = np.asarray(sp.gains(hist)[1][q], float)
        return sum(p_count(hist + ((q, a),), p * float(pa[a])) for a in range(len(pa)) if pa[a] > 0)
    return {"J": float(J), "n": float(n), "first": "stop" if first is None else C.QS[first], "asks_count": float(p_count((), 1.0))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--run", required=True); ap.add_argument("--arm", action="append", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default=None); ap.add_argument("--controls", action="store_true", help="the three controls of REBUILD 22.34 iii A3"); ap.add_argument("--untrained-from", default=None, help="a bridge file whose untrained rows are reused (the untrained policy is the same network for every arm)"); a = ap.parse_args()
    U = {x["post"]: {k: v for k, v in x.items() if k.startswith("untrained_")} for arm in json.load(open(a.untrained_from))["arms"].values() for x in arm["rows"]} if a.untrained_from else {}
    out = X.OUT / a.model.split("/")[-1] / a.run; recs = worlds()[:a.limit] if a.limit else worlds(); res = {"worlds": len(recs), "arms": {}}; rng = np.random.default_rng(0)
    sps = [V7.StopPlanner(*X.W_of(r), R7.LAM, R7.CAP) for r in recs]; scen = lambda r: r["base"].split("|")[0]; bases = sorted({scen(r) for r in recs}); idx = rng.integers(0, len(bases), (4000, len(bases)))  # noqa: E731

    def ci(v):                                               # mean over scenarios (a built scenario or a real post) of the per-scenario mean: intervals clustered on scenario (review item 12)
        m = np.array([np.mean([x for x, r in zip(v, recs) if scen(r) == b]) for b in bases], float); return [round(float(m.mean()), 3)] + np.percentile(m[idx].mean(1), [2.5, 97.5]).round(3).tolist()
    res["best plan J"] = round(float(np.mean([sp.Q(())[1] for sp in sps])), 3)
    res["first question at random, then stop: J"] = round(float(np.mean([np.mean(sp.gains(())[0]) - R7.LAM for sp in sps])), 3)
    res["value of each first question then stop (bits minus cost)"] = {q: round(float(sps[0].gains(())[0][i]) - R7.LAM, 3) for i, q in enumerate(C.QS)}
    for arm in a.arm:
        d = out / arm; X.KIND = None; wp = d / "weights.pt" if (d / "weights.pt").exists() else d / "ckpt" / "best.pt"      # a run cut after training has its kept weights in ckpt/best.pt
        res0 = json.load(open(d / "result.json")) if (d / "result.json").exists() else {"summary": {"choice": "d" if "_d_" in arm else None}}
        pol = X.build(a.model, a.device, lora=True, rank=res0.get("rank", 16), top=res0.get("lora_top")); X.set_weights(pol, torch.load(wp, map_location="cpu")); print("weights:", wp, flush=True); pol.train(False); pol.cand_chunk = 8
        pol.tau_ref = json.load(open(out / "base.json"))["tau_ref"]; act = X.Choice(pol) if res0["summary"].get("choice") == "d" else pol; rows = []
        for i, (r, sp) in enumerate(zip(recs, sps)):
            with torch.no_grad():
                t = run_policy(sp, R7.chooser(act, r, memo={})); u = U.get(r["post"]) or {"untrained_" + k: v for k, v in run_policy(sp, R7.chooser(pol, r, ref=True)).items()}; U[r["post"]] = u
            rows.append({"post": r["post"], "stance": r["stance"], "k": r["k"], **{"trained_" + k: v for k, v in t.items()}, **u})
            if (i + 1) % 12 == 0:
                print(f"bridge {arm} {i + 1}/{len(recs)}", flush=True)
        col = lambda k: [x[k] for x in rows]  # noqa: E731
        s = {w: {"J": ci(col(w + "_J")), "questions": ci(col(w + "_n")), "asks the count": ci(col(w + "_asks_count")), "first question": {q: round(float(np.mean([x[w + "_first"] == q for x in rows])), 3) for q in list(C.QS) + ["stop"]}} for w in ("trained", "untrained")}
        s["trained minus untrained"] = {"J": ci(np.array(col("trained_J")) - np.array(col("untrained_J"))), "asks the count": ci(np.array(col("trained_asks_count")) - np.array(col("untrained_asks_count")))}
        s["count first, by view"] = {w: {st: round(float(np.mean([x[w + "_first"] == "count" for x in rows if x["stance"] == st])), 3) for st in C.STANCES} for w in ("trained", "untrained")}
        if a.controls:
            s["controls"] = controls(a, act, pol, recs, sps, ci)
        res["arms"][arm] = {**s, "rows": rows}; del pol, act; torch.cuda.empty_cache() if a.device.startswith("cuda") else None
        print("BRIDGE", arm, json.dumps(s), flush=True)
        json.dump(res, open(a.out or (out / "bridge.json"), "w"), indent=1)
    print("BRIDGE DONE", flush=True)


if __name__ == "__main__":
    main()

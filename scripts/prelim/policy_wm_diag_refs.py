"""Why every arm stops near 0.63 bits: reference policies and the ceiling set by the model's own world model.
Reads training and development worlds only (no test world, no held-out subreddit)."""
import json, sys, collections
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path("/Users/elliottleow/Projects/social_acc_test")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/prelim"))
import policy_wm_exp as X  # noqa: E402
from pals import belief_world7 as V7, belief_rl7 as R7  # noqa: E402

RES = ROOT / "data/belief/private/v71/gpu_results/policy_wm_results_8ed0c8f64ba3_11steps_20261114T034253Z/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters"
ARMS = ["head_frozen", "distill_W", "dpo_W", "distill_W_anchor", "dpo_W_anchor"]
LAM, CAP = R7.LAM, R7.CAP


def static(seq):
    return lambda hist: seq[len(hist)] if len(hist) < len(seq) else None


def refs(rec):
    """Exact values of reference policies on one world (writer's tables)."""
    p, L = X.W_of(rec); sp = V7.StopPlanner(p, L, LAM, CAP); types = [q["tags"][0] for q in rec["questions"]]; tiers = [q["tags"][1] for q in rec["questions"]]
    r1 = np.array(rec["r1"]); out = {"post": rec["post"], "H0": V7.H(p), "n_decisive": tiers.count("decisive")}
    opt = sp.run(sp.optimal); out["J_star"], out["info_star"], out["n_star"] = opt[0], opt[1], opt[2]
    out["J_greedy"] = sp.run(sp.greedy)[0]; out["J_fixed"] = sp.best_fixed_set()[0]
    for name, (a, b) in V7.RULES.items():
        out["rule_" + name] = sp.run(R7.rule_chooser(rec, a, b))[0]
    order = list(np.argsort(-r1))
    for k in (1, 2, 3):
        out[f"top{k}_r1"] = sp.run(static(order[:k]))[0]                 # the k best first-step questions, asked whatever the answers
    rng = np.random.default_rng(int(rec["post"][:8], 16))
    for k in (1, 2, 3):
        out[f"random{k}"] = float(np.mean([sp.run(static(list(rng.permutation(len(r1))[:k])))[0] for _ in range(20)]))
    out["first_opt_regret"] = float(sp.Q(())[0].max() - 0)               # value of the best first move
    qv = sp.Q(())[0]; out["rootQ"] = qv.tolist(); out["types"] = types; out["tiers"] = tiers
    return out


def planM(args):
    rec, raw, gamma = args
    pM, LM, _ = X.WM(raw, gamma); pW, LW = X.W_of(rec); sM, sW = V7.StopPlanner(pM, LM, LAM, CAP), V7.StopPlanner(pW, LW, LAM, CAP)
    r = sW.run(sM.optimal); gM = np.array([V7.info(pM, l) for l in LM]); orderM = list(np.argsort(-gM))
    return {"post": rec["post"], "JW_planM": r[0], "n_planM": r[2], "JW_top1M": sW.run(static(orderM[:1]))[0], "JW_top2M": sW.run(static(orderM[:2]))[0],
            "top1M_is_top1W": int(orderM[0] == int(np.argmax(rec["r1"]))), "rank_of_W_best_in_M": int(orderM.index(int(np.argmax(rec["r1"]))))}


def main():
    train, dev = X.load_split("v71"); print("train", len(train), "dev", len(dev))
    with Pool(8) as pool:
        R = pool.map(refs, dev)
        mean = lambda k: float(np.mean([r[k] for r in R]))
        print("\n== reference policies on the 53 development worlds (bits, net of 0.3 per question) ==")
        for k in ["J_star", "J_greedy", "J_fixed", "top1_r1", "top2_r1", "top3_r1", "rule_open_then_cause", "rule_count_then_counter", "rule_record_then_others", "random1", "random2", "random3"]:
            print(f"{k:28s} {mean(k):.3f}  share {mean(k) / mean('J_star'):.3f}")
        print("best rule per world (the report's 'rule')", np.mean([max(r['rule_open_then_cause'], r['rule_count_then_counter'], r['rule_record_then_others']) for r in R]))
        print("H0", mean("H0"), "info*", mean("info_star"), "n*", mean("n_star"), "worlds with a decisive question", np.mean([r["n_decisive"] > 0 for r in R]))

        # policies that know only the question TYPE, learned on training worlds
        by_type = collections.defaultdict(list)
        for r in train:
            for q, v in zip(r["questions"], r["r1"]):
                by_type[q["tags"][0]].append(v)
        tmean = {t: float(np.mean(v)) for t, v in by_type.items()}
        print("\ntraining-world mean first-step information by question type:"); [print(f"  {t:22s} {m:.3f} (n {len(by_type[t])})") for t, m in sorted(tmean.items(), key=lambda x: -x[1])]

        def type_seq(rec, k):
            idx = sorted(range(len(rec["questions"])), key=lambda i: -tmean.get(rec["questions"][i]["tags"][0], 0)); return idx[:k]
        def J_static(rec, seq):
            p, L = X.W_of(rec); return V7.StopPlanner(p, L, LAM, CAP).run(static(seq))[0]
        for k in (1, 2, 3):
            print(f"type-prior static, k={k}: train {np.mean([J_static(r, type_seq(r, k)) for r in train]):.3f}  dev {np.mean([J_static(r, type_seq(r, k)) for r in dev]):.3f}")
        # tier oracle (the writer's own label, not visible to the model)
        TO = {t: i for i, t in enumerate(V7.TIERS)}
        def tier_seq(rec, k):
            return sorted(range(len(rec["questions"])), key=lambda i: TO[rec["questions"][i]["tags"][1]])[:k]
        for k in (1, 2, 3):
            print(f"tier-label static, k={k}: dev {np.mean([J_static(r, tier_seq(r, k)) for r in dev]):.3f}")

        # the ceiling set by the model's own world model: plan optimally on M, score in W
        print("\n== plan on the model's own tables, score on the writer's (development worlds) ==")
        base = X.load_raw(RES / "readout_base.json"); recs = {r["post"]: r for r in dev}; PM = {}
        for tag, raw, g in [("base gamma 4", base, 4.0), ("base gamma 1", base, 1.0)] + [(a + " after, gamma 4", X.load_raw(RES / a / "readout_after.json"), 4.0) for a in ARMS[1:]]:
            out = pool.map(planM, [(recs[p], raw[p], g) for p in sorted(recs)]); PM[tag] = {o["post"]: o for o in out}
            m = lambda k: float(np.mean([o[k] for o in out]))
            print(f"{tag:32s} J_W(plan M) {m('JW_planM'):.3f} (n {m('n_planM'):.2f})  top1 by M then stop {m('JW_top1M'):.3f}  top2 {m('JW_top2M'):.3f}  M's best = W's best {m('top1M_is_top1W'):.2f}  median rank of W's best in M {np.median([o['rank_of_W_best_in_M'] for o in out]):.0f}")

    # per-world: does the policy's shortfall follow the model's world-model shortfall?
    print("\n== per world ==")
    A = {a: {r["post"]: r for r in json.load(open(RES / a / "result.json"))["rows"]} for a in ARMS}; P = sorted(recs)
    star = np.array([recs[p]["stop_values"]["J_star"] for p in P]); pm = np.array([PM["base gamma 4"][p]["JW_planM"] for p in P])
    for a in ARMS:
        J = np.array([A[a][p]["J"] for p in P]); n = np.array([A[a][p]["n"] for p in P])
        print(f"{a:18s} J {J.mean():.3f} info {np.mean(J + LAM * n):.3f} n {n.mean():.2f} info/question {np.mean(J + LAM * n) / n.mean():.3f} | corr(J, J_W(plan M)) {np.corrcoef(J, pm)[0, 1]:.2f} corr(J, J*) {np.corrcoef(J, star)[0, 1]:.2f} | J - J_W(plan M) {np.mean(J - pm):+.3f}")
    json.dump({"refs": R, "planM": PM}, open(Path(__file__).with_name("diag1_out.json"), "w"))


if __name__ == "__main__":
    main()

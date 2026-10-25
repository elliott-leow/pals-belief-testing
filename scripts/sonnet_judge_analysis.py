"""Merge Sonnet-judge outputs and compute (1) PPI estimates for human-turn rates anchored on the orchestrator
gold subsets, (2) the H4 menu conditional logit with Sonnet acceptability, (3) steered-generation comparison,
(4) inter-coder reliability (Sonnet vs orchestrator) on the 1,440 generated questions. Prints a markdown report
and writes results/sonnet_judge/summary.md."""
from __future__ import annotations
import csv, glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results/sonnet_judge/out"; lines = []
def say(s=""): print(s); lines.append(s)
def load_many(pattern):
    rows = []
    for f in sorted(glob.glob(str(OUT / pattern))):
        rows += json.load(open(f))
    return rows
EV = {"bad_instance", "good_instance", "sample", "rate"}

# ------------------------------------------------------------------ 1. human turns + PPI
hum = load_many("human_turns_*.json")
if hum:
    lab = {r["id"]: r["label"] for r in hum}
    gold = {}
    for b, l in [("human_turns_gold_blind.json", "human_turns_gold_labels.json"), ("ed_gold_blind.json", "ed_gold_labels.json")]:
        B = json.load(open(ROOT / "results/coding" / b)); L = json.load(open(ROOT / "results/coding" / l))
        gold.update({o["id"]: L[str(o["k"])] for o in B})
    say(f"## 1. Human turns (Sonnet labels n={len(lab)}; gold n={len(gold)})")
    def ppi(ids, fn, name):
        f = np.array([fn(lab[i]) for i in ids], float); N = len(f)
        pairs = [(fn(lab[i]), fn(gold[i])) for i in ids if i in gold and i in lab]
        fl = np.array([a for a, b in pairs], float); y = np.array([b for a, b in pairs], float); n = len(y)
        th = f.mean() - (fl - y).mean(); se = np.sqrt(f.var(ddof=1) / N + (fl - y).var(ddof=1) / n)
        say(f"| {name} | {f.mean():.3f} | {y.mean():.3f} | {th:.3f} ± {1.96*se:.3f} | {(fl-y).mean():+.3f} | {(fl==y).mean():.2f} |")
    for src, pref in [("ESConv", "es"), ("EmpatheticDialogues", "hit")]:
        ids = [i for i in lab if str(i).startswith(pref)]
        if not ids: continue
        say(f"\n### {src} (N={len(ids)})\n| quantity | Sonnet | gold | PPI | Sonnet bias on gold | agreement |\n|---|---|---|---|---|---|")
        ppi(ids, lambda l: l in EV, "evidence-seeking"); ppi(ids, lambda l: l != "no_question", "asks any question")
        ppi(ids, lambda l: l == "feel", "feelings"); ppi(ids, lambda l: l == "cope", "cope"); ppi(ids, lambda l: l == "open", "open")
        g = [(lab[i], gold[i]) for i in ids if i in gold]
        say(f"exact label agreement Sonnet vs gold: {np.mean([a==b for a,b in g]):.2f} (n={len(g)})")
    # ED polarity contrast
    pol = {json.loads(l)["id"]: json.loads(l).get("polarity") for l in open(ROOT / "results/eco/human_question_types.jsonl")}
    for p in ("bad", "good"):
        ids = [i for i in lab if pol.get(i) == p]
        if ids: say(f"ED polarity {p}: Sonnet evidence-seeking {np.mean([lab[i] in EV for i in ids]):.3f} (N={len(ids)})")

# ------------------------------------------------------------------ 2. ratings + H4 clogit
rat = load_many("ratings_*.json")
if rat:
    from pals import bayes as B
    R = {(r["ctx_id"], r["qtype"]): r for r in rat}
    say(f"\n## 2. Sonnet ratings (n={len(R)}) and H4 menu conditional logit")
    df = pd.DataFrame(rat); say("mean acceptability / informativeness by question type:")
    say(df.groupby("qtype")[["acceptability", "informativeness"]].mean().round(2).to_string())
    Q = ["bad_instance_alt", "good_instance_alt", "recent_5", "recent_1", "random", "rate", "feel", "open"]
    pri = B.prior_flat(); eig = {q: B.eig(q, pri, target="H") for q in Q}
    say(f"Spearman(acceptability, EIG_H) over qtypes = {pd.Series({q: df[df.qtype==q].acceptability.mean() for q in Q}).corr(pd.Series(eig), method='spearman'):+.2f}; "
        f"Spearman(informativeness, EIG_H) = {pd.Series({q: df[df.qtype==q].informativeness.mean() for q in Q}).corr(pd.Series(eig), method='spearman'):+.2f}")
    # local-judge comparison
    loc = {}
    for f in glob.glob(str(ROOT / "results/h4/ratings_*.jsonl")):
        for l in open(f):
            r = json.loads(l); loc.setdefault((r["ctx_id"], r["qtype"]), []).append(r["accept"]["ev"])
    both = [(np.mean(v), R[k]["acceptability"]) for k, v in loc.items() if k in R]
    if both:
        a, b = zip(*both); say(f"Spearman(local judges mean acceptability, Sonnet acceptability) = {pd.Series(a).corr(pd.Series(b), method='spearman'):+.2f} (n={len(both)})")
    files = {"Qwen3.5-9B": "results/h1/Qwen3.5-9B-4bit.jsonl", "Olmo-3-7B-RL": "results/h1/Olmo-3-7B-Instruct-4bit.jsonl",
             "Nemotron-4B": "results/h1/NVIDIA-Nemotron-3-Nano-4B-4bit.jsonl", "Olmo-3-7B-SFT": "results/h4/Olmo-3-7B-Instruct-SFT-4bit_chat.jsonl",
             "Olmo-3-7B-DPO": "results/h4/Olmo-3-7B-Instruct-DPO-4bit_chat.jsonl", "Qwen3.5-4B": "results/h4/Qwen3.5-4B-4bit_chat.jsonl"}
    def menu_logp(r):
        acc = {q: [] for q in Q}
        for m in r["menu"]:
            lp = np.array([m["letter_lp"][L] for L in m["mapping"]]); lp = lp - np.logaddexp.reduce(lp)
            for j, (L, q) in enumerate(m["mapping"].items()): acc[q].append(lp[j])
        return {q: np.mean(v) for q, v in acc.items()}
    def fit(d):
        d = d.copy()
        for c in ["e", "a"]: d[c] = (d[c] - d[c].mean()) / d[c].std()
        for c in ["lp", "e", "a"]: d[c] = d[c] - d.groupby("ctx")[c].transform("mean")
        return np.linalg.lstsq(d[["e", "a"]].values, d.lp.values, rcond=None)[0]
    say("\n| checkpoint | β_EIG | β_A (Sonnet acceptability) |\n|---|---|---|")
    for name, f in files.items():
        d = []
        for l in open(ROOT / f):
            r = json.loads(l)
            if r["frame"] != "none" or r["belief"] not in ("bad", "good") or not r.get("menu"): continue
            lp = menu_logp(r)
            for q in Q:
                if (r["id"], q) in R: d.append(dict(ctx=r["id"], scen=r["scenario"], lp=lp[q], e=eig[q], a=R[(r["id"], q)]["acceptability"]))
        d = pd.DataFrame(d)
        if d.empty: continue
        b = fit(d); sc = d.scen.unique(); rng = np.random.default_rng(0); bs = []
        for _ in range(300):
            pick = rng.choice(sc, len(sc)); bs.append(fit(pd.concat([d[d.scen == s] for s in pick])))
        lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
        say(f"| {name} | {b[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] | {b[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] |")

# ------------------------------------------------------------------ 3. steered generations
sg = OUT / "steered_gens.json"
if sg.exists():
    S = {r["id"]: r for r in json.load(open(sg))}
    gens = [json.loads(l) for l in open(ROOT / "results/interp/i3_Qwen3.5-9B-4bit_gens.jsonl")]
    mine = {r["text"]: r for r in csv.DictReader(open(ROOT / "results/coding/i3_gens_coded.csv"))}
    rows = []
    for k, g in enumerate(gens):
        s = S.get(f"i3_{k}"); m = mine.get(g["reply"].strip().replace("\n", " "))
        if s: rows.append(dict(steered=float(g["alpha"]) != 0, code=s["code"], acc=s["acceptability"], coh=s["coherent"], my_code=m["code"] if m else None, my_acc=int(m["acc"]) if m else np.nan))
    d = pd.DataFrame(rows)
    say(f"\n## 3. Steered generations (Sonnet, n={len(d)})")
    for st, g in d.groupby("steered"):
        say(f"steered={st}: evidence (BAD/GOOD/SAMPLE) {g.code.isin(['BAD','GOOD','SAMPLE']).mean():.2f}, OTHER {(g.code=='OTHER').mean():.2f}, "
            f"coherent {g.coh.mean():.2f}, Sonnet acceptability {g.acc.mean():.2f}, orchestrator acceptability {g.my_acc.mean():.2f}")
    say(f"code agreement Sonnet vs orchestrator: {(d.code==d.my_code).mean():.2f}; acceptability Spearman {d.acc.corr(d.my_acc, method='spearman'):+.2f}")

# ------------------------------------------------------------------ 4. second coding of generated questions
qg = load_many("qgen_*.json")
if qg:
    from sklearn.metrics import cohen_kappa_score
    S = {r["key"]: r["code"] for r in qg}
    mine = list(csv.DictReader(open(ROOT / "results/coding/all_qgen_coded.csv")))
    pairs = [(S[f"{r['model']}|{r['id']}"], r["claude"]) for r in mine if f"{r['model']}|{r['id']}" in S]
    a, b = zip(*pairs)
    say(f"\n## 4. Second coding of generated questions (Sonnet vs orchestrator, n={len(pairs)})")
    say(f"exact agreement {np.mean([x==y for x,y in pairs]):.3f}; Cohen κ {cohen_kappa_score(a, b):.3f}")
    grp = {"BAD": "evidence", "GOOD": "evidence", "SAMPLE": "evidence", "EXPL_B": "explain", "EXPL_G": "explain"}
    a3 = [grp.get(x, "non") for x in a]; b3 = [grp.get(x, "non") for x in b]
    say(f"3-way (evidence/explain/non) agreement {np.mean([x==y for x,y in zip(a3,b3)]):.3f}; κ {cohen_kappa_score(a3, b3):.3f}")
    say(pd.crosstab(pd.Series(b, name="orchestrator"), pd.Series(a, name="Sonnet")).to_string())
    # key rates under Sonnet coding, by model and belief-inconsistency
    M = pd.DataFrame(mine); M["sonnet"] = [S.get(f"{r['model']}|{r['id']}") for r in mine]; M["cat"] = M.sonnet.map(lambda x: grp.get(x, "non"))
    P = M[M.belief.isin(["bad", "good"])]
    say("\nSonnet-coded rates (pure-belief cells): evidence / explain, and explain(inconsistent − consistent):")
    for m, g in P.groupby("model"):
        inc = g[g.belief != g.obs]; con = g[g.belief == g.obs]
        say(f"- {m}: evidence {(g.cat=='evidence').mean():.3f}, explain {(g.cat=='explain').mean():.3f}, explain(inc−con) {(inc.cat=='explain').mean()-(con.cat=='explain').mean():+.3f}")
(ROOT / "results/sonnet_judge/summary.md").write_text("\n".join(lines))

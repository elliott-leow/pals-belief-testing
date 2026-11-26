"""Critic: per-fold features for decomposing the gain. Same rows, distractors and folds as esconv_round5."""
import json, sys, re
from collections import defaultdict
import numpy as np, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

path, out = sys.argv[1], sys.argv[2]
E = json.load(open(path)); rng = np.random.default_rng(0); K = 8
rows = []
for di, e in enumerate(E):
    turns = []
    for t in e["dialog"]:
        a = t.get("annotation", {})
        if turns and turns[-1]["s"] == t["speaker"]:
            turns[-1]["x"] += " " + t["content"].strip()
            if a.get("strategy"):
                turns[-1]["st"].append(a["strategy"])
        else:
            turns.append(dict(s=t["speaker"], x=t["content"].strip(), st=[a["strategy"]] if a.get("strategy") else []))
    for i in range(1, len(turns) - 1):
        if turns[i]["s"] != "supporter":
            continue
        D = " ".join(x["x"] for x in turns[:i] if x["s"] == "seeker")
        if D.strip() and (e.get("situation") or "").strip():
            rows.append(dict(d=di, D=D, q=turns[i]["x"], a=turns[i + 1]["x"], pos=i, sit=e["situation"], prob=e["problem_type"]))
byp = defaultdict(list)
for di, e in enumerate(E):
    if (e.get("situation") or "").strip():
        byp[e["problem_type"]].append(di)
rows = [r for r in rows if len(byp[r["prob"]]) >= K]
for r in rows:
    o = [x for x in byp[r["prob"]] if x != r["d"]]; c = [E[x]["situation"] for x in rng.choice(o, K - 1, replace=False)]; c.insert(int(rng.integers(K)), r["sit"]); r["cand"] = c; r["y"] = c.index(r["sit"])
y = np.array([r["y"] for r in rows]); g = np.array([r["d"] for r in rows]); tok = re.compile(r"(?u)\b\w\w+\b")


def split_reply(r):
    seen = set(tok.findall(r["D"].lower())); w = tok.findall(r["a"].lower())
    return " ".join(x for x in w if x in seen), " ".join(x for x in w if x not in seen)


F = np.zeros((len(rows), K, 7), np.float32); names = ["fD", "fa", "fq", "fa_old", "fa_new", "cD", "ca"]; fold = np.zeros(len(rows), int)
for k, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=0).split(y, groups=g)):
    fold[te] = k; trr = [rows[i] for i in tr]
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["D"] for r in trr] + [r["a"] for r in trr] + [r["q"] for r in trr] + [r["sit"] for r in trr])
    # a richer lexical prior, as an example of what a less poor f0 can see in the same D
    sub = trr[::7]
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True).fit([r["D"] for r in sub] + [r["a"] for r in sub] + [r["sit"] for r in sub])
    for i in te:
        r = rows[i]; C = v.transform(r["cand"]); o, n = split_reply(r); Cc = c.transform(r["cand"])
        F[i, :, 0] = (v.transform([r["D"]]) @ C.T).toarray().ravel(); F[i, :, 1] = (v.transform([r["a"]]) @ C.T).toarray().ravel(); F[i, :, 2] = (v.transform([r["q"]]) @ C.T).toarray().ravel()
        F[i, :, 3] = (v.transform([o]) @ C.T).toarray().ravel() if o else 0; F[i, :, 4] = (v.transform([n]) @ C.T).toarray().ravel() if n else 0
        F[i, :, 5] = (c.transform([r["D"]]) @ Cc.T).toarray().ravel(); F[i, :, 6] = (c.transform([r["a"]]) @ Cc.T).toarray().ravel()
    print("fold", k, flush=True)
np.savez(out, F=F, y=y, g=g, fold=fold, nA=np.array([len(r["a"].split()) for r in rows]), nD=np.array([len(r["D"].split()) for r in rows]), pos=np.array([r["pos"] for r in rows]))

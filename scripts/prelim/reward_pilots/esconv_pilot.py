"""Real support chats: does a seeker's reply to a real question add information about pre-chat survey targets beyond the chat so far?
Y fixed before the chat, the supporter sees only the transcript. Strategy labels are the supporters' own. No LLM.
Each row: history D up to a supporter question, q, A = seeker's next turn. f0 uses D; f1 uses D,q,A. Cross-fit by dialogue, weights only from other dialogues.
Usage: esconv_pilot.py <ESConv.json>
"""
import json
import sys
from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

E = json.load(open(sys.argv[1]))
rng = np.random.default_rng(0)
rows = []
for di, e in enumerate(E):
    turns, hist = [], []
    for t in e["dialog"]:
        if turns and turns[-1][0] == t["speaker"]:
            turns[-1][1] += " " + t["content"].strip()
            if t["speaker"] == "supporter" and t.get("annotation", {}).get("strategy"):
                turns[-1][2].append(t["annotation"]["strategy"])
        else:
            turns.append([t["speaker"], t["content"].strip(), [t.get("annotation", {}).get("strategy")] if t["speaker"] == "supporter" else []])
    for i in range(1, len(turns) - 1):
        if turns[i][0] == "supporter" and "Question" in turns[i][2] and "?" in turns[i][1]:
            D = " ".join(x[1] for x in turns[:i] if x[0] == "seeker")
            if not D.strip():
                continue
            rows.append(dict(d=di, D=D, q=turns[i][1], a=turns[i + 1][1], pos=i, emo=e["emotion_type"], prob=e["problem_type"],
                             inten=int(e["survey_score"]["seeker"]["initial_emotion_intensity"]) if e.get("survey_score", {}).get("seeker", {}).get("initial_emotion_intensity", "").isdigit() else None,
                             exp=e.get("experience_type")))
print("question rows", len(rows), "dialogues", len({r["d"] for r in rows}), "median reply tokens", np.median([len(r["a"].split()) for r in rows]))

targets = {
    "emotion (top 3)": lambda r: r["emo"] if r["emo"] in ("anxiety", "depression", "sadness") else None,
    "problem (top 5)": lambda r: r["prob"] if r["prob"] in ("ongoing depression", "job crisis", "breakup with partner", "problems with friends", "academic pressure") else None,
    "intensity >=5": lambda r: None if r["inten"] is None else int(r["inten"] >= 5),
    "current vs previous": lambda r: r["exp"],
}


def lr():
    return LogisticRegression(C=1.0, max_iter=400)


for name, fn in targets.items():
    R = [r for r in rows if fn(r) is not None]
    labs = sorted({fn(r) for r in R}); y = np.array([labs.index(fn(r)) for r in R]); g = np.array([r["d"] for r in R])
    H = -sum(p * np.log(p) for p in np.bincount(y) / len(y))
    d0, d1, dq = np.zeros(len(R)), np.zeros(len(R)), np.zeros(len(R))
    for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(y, groups=g):
        vD = TfidfVectorizer(min_df=2, sublinear_tf=True).fit(R[i]["D"] for i in tr); vA = TfidfVectorizer(min_df=2, sublinear_tf=True).fit(R[i]["a"] for i in tr); vQ = TfidfVectorizer(min_df=2, sublinear_tf=True).fit(R[i]["q"] for i in tr)
        tD = lambda ii: vD.transform([R[i]["D"] for i in ii]); tA = lambda ii: vA.transform([R[i]["a"] for i in ii]); tQ = lambda ii: vQ.transform([R[i]["q"] for i in ii])
        m0 = lr().fit(tD(tr), y[tr]); m1 = lr().fit(hstack([tD(tr), tA(tr)]), y[tr]); m2 = lr().fit(hstack([tD(tr), tQ(tr)]), y[tr])
        d0[te] = np.log(m0.predict_proba(tD(te))[np.arange(len(te)), y[te]])
        d1[te] = np.log(m1.predict_proba(hstack([tD(te), tA(te)]))[np.arange(len(te)), y[te]])
        dq[te] = np.log(m2.predict_proba(hstack([tD(te), tQ(te)]))[np.arange(len(te)), y[te]])
    gain = d1 - d0; ds = np.unique(g); by = {d: np.where(g == d)[0] for d in ds}
    bs = [gain[np.concatenate([by[d] for d in rng.choice(ds, len(ds))])].mean() for _ in range(1000)]
    print(f"{name:22s} n={len(R):5d} H(Y)={H:.3f} | prior from D leaves {-d0.mean():.3f} nats | gain from reply {gain.mean():+.4f} CI [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}] | q alone adds {(dq - d0).mean():+.4f}")
    if name == "intensity >=5":
        for lo, hi in ((0, 3), (3, 7), (7, 99)):
            m = np.array([lo <= r["pos"] < hi for r in R]); print(f"    position {lo}-{hi}: n={m.sum()} remaining {-d0[m].mean():.3f}, gain {gain[m].mean():+.4f}")
print("example rows:")
for r in [rows[i] for i in rng.choice(len(rows), 3)]:
    print("  Q:", r["q"][:90], "| A:", r["a"][:90])

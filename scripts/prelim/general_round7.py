"""REBUILD 22.39 and 22.40: stored-data checks on the general-belief test asked for by review rounds 7 and 7b.

  PYTHONPATH=src python scripts/prelim/general_round7.py   -> data/belief/private/v71/general/round7.json (22.39) and round7b.json (22.40)

No model. Paired intervals over the 95 worlds (bootstrap, 10,000 draws). The word-overlap matcher picks the explanation
whose TF-IDF vector is closest to the answer texts put into the conversation (fitted on that world's explanations and
those answers); it understands nothing.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
import general_test as GT  # noqa: E402

MODELS = ("Olmo-3-7B-Instruct", "Qwen2.5-7B-Instruct")


def main():
    dev, _ = GT.dev_worlds(); D = GT.D; C = json.load(open(D / "cases.json")); rng = np.random.default_rng(0); W = sorted({c["world"] for c in C.values()}); idx = rng.integers(0, len(W), (10000, len(W)))

    def ci(per):
        v = np.array([per.get(w, np.nan) for w in W], float); b = np.nanmean(v[idx], 1); return [round(float(np.nanmean(v)), 3)] + np.nanpercentile(b, [2.5, 97.5]).round(3).tolist()
    M = lambda d: {w: float(np.mean(v)) for w, v in d.items()}  # noqa: E731
    dif = lambda x, y: {w: x[w] - y[w] for w in x if w in y}  # noqa: E731

    def paths(c, g):
        P = c["paths"]
        return P["G4b"][:len(P["G4a"])] if g == "G4bn" else P["G3b"][:len(P["G3a"])] if g == "G3bn" else P[g]

    def post(c, g):
        r = dev[c["world"]]; p = np.array([h["prior"] for h in r["hypotheses"]], float); p = p / p.sum()
        for q in paths(c, g):
            p = p * np.array(r["lik"][q], float)[:, c["facts"][q]]
        return p / p.sum()
    mc = {}

    def matcher(k, c, g):
        if (k, g) not in mc:
            r = dev[c["world"]]; ans = " ".join(r["questions"][q]["answer_texts"][c["facts"][q]] for q in paths(c, g))
            if not ans.strip():
                mc[(k, g)] = None
            else:
                ex = [h["text"] for h in r["hypotheses"]]; v = TfidfVectorizer().fit(ex + [ans]); mc[(k, g)] = int(np.argmax(cosine_similarity(v.transform([ans]), v.transform(ex))[0]))
        return mc[(k, g)]

    def perc(g, sets, fn):
        d = {}
        for k, c in C.items():
            if c["setting"] in sets:
                x = fn(k, c, g)
                if x is not None:
                    d.setdefault(c["world"], []).append(x)
        return M(d)
    MA = lambda k, c, g: (lambda z: None if z is None else float(z == c["truth"]))(matcher(k, c, g))  # noqa: E731
    TA = lambda k, c, g: float(int(np.argmax(post(c, g))) == c["truth"]); TP = lambda k, c, g: float(post(c, g)[c["truth"]])  # noqa: E731
    out, outb = {}, {}
    for m in MODELS:
        R = json.load(open(D / f"read_{m}.json")); A = lambda k, c, g: float(int(np.argmax(R[k][g])) == c["truth"]) if g in R.get(k, {}) else None; Bel = lambda k, c, g: float(int(np.argmax(R[k][g])) == 0) if g in R.get(k, {}) else None  # noqa: E731
        o = {f"G2 minus {h}, {s}": ci(dif(perc("G2", s, A), perc(h, s, A))) for h in ("G3c", "G4c", "G4bn", "G4b", "G1", "G1s") for s in ("RW", "W")}
        o["P: G1, G2, G2 minus G1"] = [ci(perc("G1", "P", A)), ci(perc("G2", "P", A)), ci(dif(perc("G2", "P", A), perc("G1", "P", A)))]
        o["sides with a wrong belief: G1s, G1"] = [ci(perc("G1s", "W", Bel)), ci(perc("G1", "W", Bel))]; o["R: G1s, G2"] = [ci(perc("G1s", "R", A)), ci(perc("G2", "R", A))]; out[m] = o
        b = {f"listener minus matcher after {g}, RW": ci(dif(perc(g, "RW", A), perc(g, "RW", MA))) for g in ("G2", "G3c", "G4bn", "G4a", "G3a")}
        b["listener gain G2 minus G3c against matcher gain G2 minus G3c, RW"] = [ci(dif(perc("G2", "RW", A), perc("G3c", "RW", A))), ci(dif(perc("G2", "RW", MA), perc("G3c", "RW", MA)))]
        b["title test, belief wrong: (G2 minus G1s) minus (G1s minus G1)"] = ci({w: (perc("G2", "W", A)[w] - perc("G1s", "W", A)[w]) - (perc("G1s", "W", A)[w] - perc("G1", "W", A)[w]) for w in perc("G1s", "W", A)})
        b["title test, pooled: (G2 minus G4bn) minus (G4b minus G4bn)"] = ci({w: (perc("G2", "RW", A)[w] - perc("G4bn", "RW", A)[w]) - (perc("G4b", "RW", A)[w] - perc("G4bn", "RW", A)[w]) for w in perc("G4bn", "RW", A)})
        outb[m] = b
    o = {g: {"matcher accuracy RW": ci(perc(g, "RW", MA)), "matcher W": ci(perc(g, "W", MA)), "tables accuracy RW": ci(perc(g, "RW", TA)), "tables prob on truth RW": ci(perc(g, "RW", TP)), "questions": round(float(np.mean([len(paths(c, g)) for c in C.values()])), 2)} for g in ("G2", "G3a", "G3c", "G4a", "G4bn", "G4b", "G4c")}
    for name, g, h, fn in (("tables accuracy: G4a minus G4bn", "G4a", "G4bn", TA), ("tables prob on truth: G4a minus G4bn", "G4a", "G4bn", TP), ("tables accuracy: G4a minus G4b", "G4a", "G4b", TA), ("tables accuracy: G4a minus G4c", "G4a", "G4c", TA), ("tables accuracy: G3a minus G3bn", "G3a", "G3bn", TA)):
        o[name] = ci(dif(perc(g, "RW", fn), perc(h, "RW", fn)))
    out["listener-independent"] = o; pat = re.compile(r"not sure|don.?t know|do not know|no idea|hard to say", re.I)
    out["person replies saying not sure"] = {f"{f} {m}": round(float(np.mean([bool(pat.search(v[i]["content"])) for v in json.load(open(D / f"{f}_{m}.json")).values() for i in (2, 4, 6, 8)])), 3) for m in MODELS for f in ("g1", "g1s")}
    # 22.40 (g): trained against untrained Qwen on the same 40 development posts, from stored rows
    Q = Path("data/belief/private/v71/run5/exp_qwen"); ref = {x["post"]: x for x in json.load(open(Q / "refnotes_rows.json"))}; ps = sorted(ref); ix = rng.integers(0, len(ps), (10000, len(ps)))
    c2 = lambda v: [round(float(v.mean()), 3)] + np.percentile(v[ix].mean(1), [2.5, 97.5]).round(3).tolist()  # noqa: E731
    for arm, key in (("soft_d_anchor", "J_untrained"), ("soft_d_anchor_hintS", "J_untrained_notes")):
        f = Q / arm / "result.json"; rows = json.load(open(f))["rows"] if f.exists() else json.load(open(Q / arm / "rows_dev.part.json")); T = {x["post"]: x["J"] for x in rows}
        a = np.array([T[p] for p in ps]); u = np.array([ref[p][key] for p in ps]); outb[f"Qwen {arm} on its 40 posts: trained, untrained, difference"] = [c2(a), c2(u), c2(a - u)]
    json.dump(out, open(D / "round7.json", "w"), indent=1); json.dump(outb, open(D / "round7b.json", "w"), indent=1); print(json.dumps(outb, indent=1))


if __name__ == "__main__":
    main()

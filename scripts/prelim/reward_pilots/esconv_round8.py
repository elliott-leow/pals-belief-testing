"""Is the opening question's gain the question, or just timing? In turns 1-3, compare the selected type with other questions and with non-questions at the same amount already said by the seeker.
Usage: esconv_round8.py <base.npz> <rows.json>"""
import json
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

B = np.load(sys.argv[1]); rows = json.load(open(sys.argv[2])); gain = B["d1"] - B["d0"]; n = len(rows)
g = np.array([r["d"] for r in rows]); pos = np.array([r["pos"] for r in rows]); isq = np.array([r["isq"] for r in rows]); said = np.array([len(r["D"].split()) for r in rows]); tb = np.digitize(pos, [4, 8, 14])
qi = np.where(isq)[0]; Z = TruncatedSVD(50, random_state=0).fit_transform(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit_transform(rows[i]["q"] for i in qi))
lab = KMeans(12, n_init=5, random_state=0).fit_predict(Z); act = np.full(n, 12); act[qi] = lab; T7 = act == 7; other_q = isq & ~T7; none = ~isq


def boot(x, d, reps=1000):
    u = np.unique(d); by = {k: np.where(d == k)[0] for k in u}; b = [x[np.concatenate([by[k] for k in np.random.default_rng(s).choice(u, len(u))])].mean() for s in range(reps)]
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]"


m0 = tb == 0; cuts = np.quantile(said[m0], [1 / 3, 2 / 3]); st = np.digitize(said, cuts); print("words already said, tercile cuts in turns 1-3:", cuts.round(1).tolist())
print("tercile: type 7 mean (n) | other questions (n) | non-questions (n)")
for s in range(3):
    m = m0 & (st == s); print(f"  {s}: {gain[m & T7].mean():+.3f} ({(m & T7).sum()}) | {gain[m & other_q].mean():+.3f} ({(m & other_q).sum()}) | {gain[m & none].mean():+.3f} ({(m & none).sum()})")
# Direct standardisation: type-7 rows against same-tercile references, weighted to type 7's tercile mix.
for name, ref in (("other questions", other_q), ("non-questions", none)):
    m = m0 & (T7 | ref); dv = gain.copy(); keep = np.zeros(n, bool)
    for s in range(3):
        c = m0 & (st == s)
        if (c & ref).any():
            dv[c] -= gain[c & ref].mean(); keep |= c & T7
    print(f"type 7 minus {name}, same words-said tercile: {boot(dv[keep], g[keep])}, n={keep.sum()}")
# Finer: nearest reference rows on words said and turn.
rng = np.random.default_rng(0); ii = np.where(m0 & T7)[0]
for name, ref in (("other questions", other_q), ("non-questions", none)):
    R = np.where(m0 & ref)[0]; diffs = []
    for i in ii:
        w = np.abs(np.log1p(said[R]) - np.log1p(said[i])) + 0.5 * np.abs(pos[R] - pos[i]); nn = R[np.argsort(w)[:10]]; diffs.append(gain[i] - gain[nn].mean())
    print(f"type 7 minus 10 nearest {name} (words said, turn): {boot(np.array(diffs), g[ii])}")
print(f"seeker words said before: type 7 median {np.median(said[m0 & T7]):.0f}, other questions {np.median(said[m0 & other_q]):.0f}, non-questions {np.median(said[m0 & none]):.0f}")

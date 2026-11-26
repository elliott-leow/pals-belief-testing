"""Does the question matter? Real human answers crossed over facets (ClariQ train+dev, a superset of Qulac topics).
Y = facet, uniform design prior over the topic's facets. f1 = conditional logit trained on other topics, no LLM, no parser.
Delta = log f1(y|D,q,a) - log(1/|F|). CEIG(q,D) = mean over facets of Delta. Usage: clariq_pilot.py <clariq_dir> <out.json>
"""
import csv
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
from scipy.sparse import vstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

torch.set_num_threads(6)
root, out = sys.argv[1], sys.argv[2]
csv.field_size_limit(10**7)
rows = []
for f in ("train", "dev"):
    rows += list(csv.DictReader(open(f"{root}/{f}.tsv"), delimiter="\t"))
rows = [r for r in rows if (r["question"] or "").strip() and (r["answer"] or "").strip()]
rng = np.random.default_rng(0)
print("rows", len(rows), "topics", len({r["topic_id"] for r in rows}), "facets", len({r["facet_id"] for r in rows}), "questions", len({r["question_id"] for r in rows}))

fac = defaultdict(dict)
cell = defaultdict(dict)
for r in rows:
    fac[r["topic_id"]][r["facet_id"]] = r["facet_desc"]
    cell[(r["topic_id"], r["question_id"])][r["facet_id"]] = r
complete = {k: v for k, v in cell.items() if set(v) == set(fac[k[0]])}
print("topic-question cells", len(cell), "answered under every facet", len(complete))
print("facets per topic", sorted(Counter(len(v) for v in fac.values()).items()))
print("questions per topic", np.percentile([sum(k[0] == t for k in complete) for t in fac], [10, 50, 90]))
rows = [r for k, v in complete.items() for r in v.values() if len(fac[k[0]]) >= 2]
topics = sorted({r["topic_id"] for r in rows})
print("kept rows", len(rows), "topics", len(topics), "top answers", Counter(r["answer"].strip().lower() for r in rows).most_common(6))
print("identical answer string under every facet, share of cells", round(np.mean([len({r["answer"].strip().lower() for r in v.values()}) == 1 for v in complete.values()]), 3))


def pair_features(batch, vec, atoks, F):
    """For each row, one feature row per candidate facet. Continuous, learned weights; nothing maps an answer to a class."""
    X, groups, lab, idx = [], [], [], []
    A = vec.transform([r["answer"] for r in batch]); Q = vec.transform([r["question"] for r in batch])
    QA = vec.transform([r["question"] + " " + r["answer"] for r in batch])
    tok = atoks.transform([r["answer"] for r in batch]).toarray()
    for i, r in enumerate(batch):
        fs = list(F[r["topic_id"]])
        Fm = vec.transform([F[r["topic_id"]][f] for f in fs])
        ca = (A[i] @ Fm.T).toarray().ravel(); cq = (Q[i] @ Fm.T).toarray().ravel(); cqa = (QA[i] @ Fm.T).toarray().ravel()
        base = np.stack([ca, cq, cqa, ca * cq], 1)
        inter = np.concatenate([tok[i][None, :] * cq[:, None], tok[i][None, :] * ca[:, None]], 1)
        x = np.concatenate([base, inter], 1)
        x = x - x.mean(0, keepdims=True)                                 # only differences between candidates matter
        X.append(x); groups.append(len(fs)); lab.append(fs.index(r["facet_id"])); idx.append(i)
    return np.concatenate(X), np.array(groups), np.array(lab)


def fit_logit(X, g, y, l2):
    X = torch.tensor(X, dtype=torch.float32); w = torch.zeros(X.shape[1], requires_grad=True)
    st = torch.tensor(np.r_[0, np.cumsum(g)[:-1]]); gid = torch.repeat_interleave(torch.arange(len(g)), torch.tensor(g))
    opt = torch.optim.LBFGS([w], max_iter=150, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); s = X @ w
        lse = torch.zeros(len(g)).scatter_reduce(0, gid, s, "amax", include_self=False)
        norm = torch.logsumexp(torch.nn.utils.rnn.pad_sequence(list(torch.split(s, g.tolist())), batch_first=True, padding_value=-1e4), 1)
        loss = -(s[st + torch.tensor(y)] - norm).mean() + l2 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return w.detach().numpy()


def log_post(X, g, y, w, T=1.0):
    s = X @ w / T; res, at = np.zeros(len(g)), 0
    for i, n in enumerate(g):
        v = s[at:at + n]; res[i] = v[y[i]] - np.logaddexp.reduce(v); at += n
    return res


def crossfit(batch_rows, seed=0, answer_only=False):
    gt = np.array([r["topic_id"] for r in batch_rows]); delta = np.zeros(len(batch_rows)); correct = np.zeros(len(batch_rows))
    for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(gt, groups=gt):
        trr = [batch_rows[i] for i in tr]; ter = [batch_rows[i] for i in te]
        ts = sorted({r["topic_id"] for r in trr}); rng2 = np.random.default_rng(seed); cal = set(rng2.choice(ts, len(ts) // 6, replace=False))
        fit = [r for r in trr if r["topic_id"] not in cal]; cl = [r for r in trr if r["topic_id"] in cal]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["question"] for r in fit] + [r["answer"] for r in fit] + [d for t in fac if t in {r["topic_id"] for r in fit} for d in fac[t].values()])
        atoks = TfidfVectorizer(max_features=150, use_idf=False, norm=None, binary=True).fit([r["answer"] for r in fit])
        Xf, gf, yf = pair_features(fit, vec, atoks, fac); w = fit_logit(Xf, gf, yf, 1e-3)
        Xc, gc, yc = pair_features(cl, vec, atoks, fac)
        Ts = np.exp(np.linspace(-1.5, 2.5, 41)); T = Ts[np.argmax([log_post(Xc, gc, yc, w, t).mean() for t in Ts])]
        Xt, gt_, yt = pair_features(ter, vec, atoks, fac); lp = log_post(Xt, gt_, yt, w, T)
        at = 0
        for k, i in enumerate(te):
            n = gt_[k]; s = Xt[at:at + n] @ w; correct[i] = float(s.argmax() == yt[k]); at += n
        delta[te] = lp + np.log(gt_)
    return delta, correct


delta, correct = crossfit(rows)
for r, d, c in zip(rows, delta, correct):
    r["delta"] = float(d); r["correct"] = c
nf = np.array([len(fac[r["topic_id"]]) for r in rows]); tid = np.array([r["topic_id"] for r in rows])


def boot(fn, B=2000):
    ts = np.array(topics); by = {t: np.where(tid == t)[0] for t in ts}; v = []
    for _ in range(B):
        v.append(fn(np.concatenate([by[t] for t in rng.choice(ts, len(ts))])))
    return [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]


print(f"\nrealised gain Delta, nats: {delta.mean():.3f} CI {boot(lambda i: delta[i].mean())}; prior entropy mean {np.log(nf).mean():.3f}; share {delta.mean() / np.log(nf).mean():.3f}")
print(f"top-1 facet accuracy {correct.mean():.3f} vs chance {np.mean(1 / nf):.3f}")

byq = defaultdict(list)
for r in rows:
    byq[(r["topic_id"], r["question_id"])].append(r)
ceig = {k: np.mean([r["delta"] for r in v]) for k, v in byq.items()}
qt = defaultdict(list)
for k in ceig:
    qt[k[0]].append(k)
print(f"CEIG(q,D) overall mean {np.mean(list(ceig.values())):.3f} sd {np.std(list(ceig.values())):.3f}; mean within-topic sd {np.mean([np.std([ceig[k] for k in v]) for v in qt.values()]):.3f}")

# Reliability of between-question differences within a topic: independent facets, split in halves, repeated.
def split_half(seed, permute=False):
    r2 = np.random.default_rng(seed); A, B = [], []
    for t, ks in qt.items():
        fs = list(fac[t])
        if len(fs) < 4 or len(ks) < 3:
            continue
        p = r2.permutation(fs); h1, h2 = set(p[:len(fs) // 2]), set(p[len(fs) // 2:])
        a = np.array([np.mean([r["delta"] for r in byq[k] if r["facet_id"] in h1]) for k in ks])
        b = np.array([np.mean([r["delta"] for r in byq[k] if r["facet_id"] in h2]) for k in ks])
        if permute:
            b = r2.permutation(b)
        A.append(a - a.mean()); B.append(b - b.mean())
    A, B = np.concatenate(A), np.concatenate(B)
    return np.corrcoef(A, B)[0, 1]


rs = [split_half(s) for s in range(50)]; ns = [split_half(s, True) for s in range(50)]
rel = np.mean(rs)
print(f"within-topic split-half r between facet halves {rel:.3f} (permuted {np.mean(ns):+.3f}); Spearman-Brown reliability {2 * rel / (1 + rel):.3f}")

# Honest benefit of choosing: choose by half A, score on half B, against a random question.
def choose_gain(seed):
    r2 = np.random.default_rng(seed); g = []
    for t, ks in qt.items():
        fs = list(fac[t])
        if len(fs) < 4 or len(ks) < 3:
            continue
        p = r2.permutation(fs); h1, h2 = set(p[:len(fs) // 2]), set(p[len(fs) // 2:])
        a = np.array([np.mean([r["delta"] for r in byq[k] if r["facet_id"] in h1]) for k in ks])
        b = np.array([np.mean([r["delta"] for r in byq[k] if r["facet_id"] in h2]) for k in ks])
        g.append(b[a.argmax()] - b.mean())
    return np.mean(g)


print(f"choose by half A, score on half B, minus random: {np.mean([choose_gain(s) for s in range(50)]):+.3f} nats")

# Direct predictor g(D,q,facets) for new topics: answers never seen. Section 22.4.
keys = list(ceig); y = np.array([ceig[k] for k in keys]); gk = np.array([k[0] for k in keys]); txt = {k: byq[k][0]["question"] for k in keys}
req = {r["topic_id"]: r["initial_request"] for r in rows}
pred = np.zeros(len(keys))
for tr, te in GroupKFold(5, shuffle=True, random_state=1).split(y, groups=gk):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([txt[keys[i]] for i in tr])
    from scipy.sparse import csr_matrix, hstack

    def feat(ii):
        Q = v.transform([txt[keys[i]] for i in ii]); ex = []
        for i in ii:
            t = keys[i][0]; c = (v.transform([txt[keys[i]]]) @ v.transform(list(fac[t].values())).T).toarray().ravel()
            dq = (v.transform([txt[keys[i]]]) @ v.transform([req[t]]).T).toarray().ravel()
            ex.append([c.mean(), c.max(), c.std(), dq[0], np.log(len(c)), len(txt[keys[i]].split())])
        return hstack([Q, csr_matrix(np.array(ex) * 3)]).tocsr()
    m = Ridge(alpha=10.0).fit(feat(tr), y[tr]); pred[te] = m.predict(feat(te))
print(f"\npredicting CEIG from question text, new topics: overall spearman {spearmanr(pred, y).statistic:.3f}")
wr, top, rnd, opt = [], [], [], []
for t in set(gk):
    i = np.where(gk == t)[0]
    if len(i) < 3:
        continue
    wr.append(spearmanr(pred[i], y[i]).statistic); top.append(y[i][pred[i].argmax()]); rnd.append(y[i].mean()); opt.append(y[i].max())
d = np.array(top) - np.array(rnd); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
print(f"within-topic spearman {np.nanmean(wr):.3f}; pick {np.mean(top):.3f} random {np.mean(rnd):.3f} max(inflated) {np.mean(opt):.3f}; pick minus random {d.mean():+.3f} CI [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]")

s = sorted(ceig, key=lambda k: ceig[k] / np.log(len(fac[k[0]])))
print("\nlowest and highest share of entropy:")
for k in s[:6] + s[-6:]:
    print(f"  {ceig[k] / np.log(len(fac[k[0]])):+.2f} nf={len(fac[k[0]])} [{req[k[0]][:45]}] {txt[k][:70]}")
json.dump({f"{k[0]}|{k[1]}": float(v) for k, v in ceig.items()}, open(out, "w"))
json.dump([{k: r[k] for k in ("topic_id", "facet_id", "question_id", "delta")} for r in rows], open(out + ".rows", "w"))

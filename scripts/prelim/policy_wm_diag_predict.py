"""How much of a question's value (writer's tables) can be predicted from what is visible, and does it grow with
more training worlds? Features: the 7B's own first-step information for the question (base read-out), question type,
question wording (tf-idf). Policies are static (k best predicted questions, k tuned on the training subset) and scored
exactly on the development worlds. Training and development worlds only."""
import sys, warnings
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from scipy.sparse import hstack, csr_matrix
from scipy.stats import spearmanr

ROOT = Path("/Users/elliottleow/Projects/social_acc_test")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/prelim"))
import policy_wm_exp as X  # noqa: E402
from pals import belief_world7 as V7, belief_rl7 as R7  # noqa: E402
warnings.filterwarnings("ignore")

RES = ROOT / "data/belief/private/v71/gpu_results/policy_wm_results_8ed0c8f64ba3_11steps_20261114T034253Z/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters"
LAM, CAP = R7.LAM, R7.CAP
train, dev = X.load_split("v71"); raw = X.load_raw(RES / "readout_base.json")
SP = {r["post"]: V7.StopPlanner(*X.W_of(r), LAM, CAP) for r in train + dev}


def feats(r):
    out = []
    for g in (1.0, 4.0):
        p, L, _ = X.WM(raw[r["post"]], g); v = np.array([V7.info(p, l) for l in L]); out += [v, (v - v.mean()) / (v.std() + 1e-9), np.argsort(np.argsort(-v)) / len(v)]
    T = np.array([[float(q["tags"][0] == t) for t in V7.TYPES] for q in r["questions"]])
    na = np.array([len(q["answers"]) for q in r["questions"]], float)
    return np.column_stack(out + [na]), T


F = {r["post"]: feats(r) for r in train + dev}
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([q["text"] for r in train for q in r["questions"]])
TX = {r["post"]: tf.transform([q["text"] for q in r["questions"]]) for r in train + dev}


def J_static(r, seq):
    seq = list(seq); return SP[r["post"]].run(lambda h: seq[len(h)] if len(h) < len(seq) else None)[0]


def evaluate(pred, tr, name):
    """pred(rec) -> predicted value per question. k tuned on tr; returns (k, train J, dev J, dev Spearman, dev top-1 match)."""
    Jk = {k: np.mean([J_static(r, np.argsort(-pred(r))[:k]) for r in tr]) for k in (1, 2, 3)}; k = max(Jk, key=Jk.get)
    devJ = np.mean([J_static(r, np.argsort(-pred(r))[:k]) for r in dev])
    rho = np.mean([spearmanr(pred(r), r["r1"]).statistic for r in dev]); top = np.mean([int(np.argmax(pred(r))) == int(np.argmax(r["r1"])) for r in dev])
    return k, Jk[k], devJ, rho, top


def fit(tr, kind):
    y = np.concatenate([r["r1"] for r in tr])
    if kind == "type":
        A = np.vstack([F[r["post"]][1] for r in tr]); m = Ridge(alpha=1e-3).fit(A, y); return lambda r: m.predict(F[r["post"]][1])
    if kind == "M":
        return lambda r: F[r["post"]][0][:, 3]                       # the model's own first-step information at gamma 4
    if kind == "M+type":
        A = np.vstack([np.column_stack(F[r["post"]]) for r in tr]); m = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0).fit(A, y)
        return lambda r: m.predict(np.column_stack(F[r["post"]]))
    if kind == "words+type":
        A = hstack([vstack_s([TX[r["post"]] for r in tr]), csr_matrix(np.vstack([F[r["post"]][1] for r in tr]))]).tocsr(); m = Ridge(alpha=3.0).fit(A, y)
        return lambda r: m.predict(hstack([TX[r["post"]], csr_matrix(F[r["post"]][1])]).tocsr())
    if kind == "all":
        A = hstack([vstack_s([TX[r["post"]] for r in tr]), csr_matrix(np.vstack([np.column_stack(F[r["post"]]) for r in tr]))]).tocsr(); m = Ridge(alpha=3.0).fit(A, y)
        return lambda r: m.predict(hstack([TX[r["post"]], csr_matrix(np.column_stack(F[r["post"]]))]).tocsr())


def vstack_s(xs):
    from scipy.sparse import vstack; return vstack(xs)


star = np.mean([r["stop_values"]["J_star"] for r in dev]); print("dev J*", round(star, 3))
print("oracle static (true r1):", {k: round(float(np.mean([J_static(r, np.argsort(-np.array(r['r1']))[:k]) for r in dev])), 3) for k in (1, 2, 3)})
print(f"{'features':12s} {'n_train':>7s} {'k':>2s} {'trainJ':>7s} {'devJ':>7s} {'share':>6s} {'rho':>5s} {'top1':>5s}")
rng = np.random.default_rng(0)
for kind in ("type", "M", "M+type", "words+type", "all"):
    for n in (23, 45, 91, 182):
        reps = 1 if (n == 182 or kind == "M") else 6; res = []
        for _ in range(reps):
            tr = train if n == 182 else [train[i] for i in rng.choice(len(train), n, replace=False)]
            res.append(evaluate(fit(tr, kind), tr, kind))
        k = int(np.median([x[0] for x in res])); m = np.mean([x[1:] for x in res], 0)
        print(f"{kind:12s} {n:7d} {k:2d} {m[0]:7.3f} {m[1]:7.3f} {m[1] / star:6.3f} {m[2]:5.2f} {m[3]:5.2f}", flush=True)

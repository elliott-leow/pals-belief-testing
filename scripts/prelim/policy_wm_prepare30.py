"""After belief7_extend.py --import and belief7_build.py on worlds30.jsonl: the second pin list of development worlds,
the root values shipped with the bundle, and checks that the 30-question worlds can train a questioner
(docs/BELIEF_REBUILD.md 22.6). Training and validation worlds outside the held-out subreddits only.

Usage: PYTHONPATH=src python scripts/prelim/policy_wm_prepare30.py OLD_BUILD_DIR [--pin 30]
- data/belief/v71_dev_posts2.json: --pin worlds drawn by random.Random(25) from the training worlds (sorted by id) that
  are not in OLD_BUILD_DIR (worlds written after the first GPU run), so no world the first run trained on moves.
- <exp_build>/root_q.json: Q*(root, .) of every training and development world (the planner's full recursion).
- Checks printed: counts; reference policies on the development worlds; how well question type, question wording and
  the number of answer options predict a question's value, by number of training worlds.
"""
import argparse, json, random, sys, warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
from pals import belief_rl as B, belief_world7 as V7, belief_rl7 as R7  # noqa: E402
warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("old"); ap.add_argument("--pin", type=int, default=30); a = ap.parse_args()
    p2 = X.ROOT / "data/belief/v71_dev_posts2.json"
    if not p2.exists():
        held = set(V7.HELD_OUT_SUBS); old = {r["post"] for f in ("v7_train.jsonl", "v7_val.jsonl", "v7_test.jsonl") for r in B.load_records(Path(a.old) / f)}
        pins1 = set(json.load(open(X.ROOT / "data/belief/v71_dev_posts.json"))["posts"])
        new = sorted(r["post"] for r in B.load_records(X.DATA / "v7_train.jsonl") if r["sub"] not in held and r["post"] not in old and r["post"] not in pins1)
        pick = sorted(random.Random(25).sample(new, min(a.pin, len(new))))
        p2.write_text(json.dumps({"rule": f"random.Random(25).sample of {len(new)} training worlds outside the held-out subreddits that were written after the first GPU run (not in the 351-world build), sorted by id", "posts": pick}, indent=1))
        print("pinned", len(pick), "of", len(new), "new training worlds as development worlds")
    train, dev = X.load_split("v71"); print("train", len(train), "dev", len(dev), "questions per world", sorted({len(r["questions"]) for r in train + dev}))
    assert min(len(r["questions"]) for r in train + dev) >= 30
    X.ensure_root(train + dev, X.DATA / "root_q.json"); print("root values:", X.DATA / "root_q.json")
    SP = {r["post"]: V7.StopPlanner(*X.W_of(r), R7.LAM, R7.CAP) for r in train + dev}
    Js = lambda r, seq: SP[r["post"]].run(X.static(list(seq)))[0]  # noqa: E731
    star = np.mean([r["stop_values"]["J_star"] for r in dev]); bl = X.baselines(train, dev)
    top = lambda r: int(np.argmax(r["r1"]))  # noqa: E731
    print(f"dev: optimal {star:.3f} | best first question then stop {np.mean([Js(r, [top(r)]) for r in dev]):.3f} | best single rule ({bl['rule1']}) {np.mean([x['J_rule1'] for x in bl['rows'].values()]):.3f}"
          f" | type prior (k={bl['type_k']}) {np.mean([x['J_type'] for x in bl['rows'].values()]):.3f} | optimal questions {np.mean([r['stop_values']['n_star'] for r in dev]):.2f}")
    na = lambda r: np.array([len(q["answer_texts"]) for q in r["questions"]])  # noqa: E731
    print(f"the best question is among those with the most answer options: train {np.mean([na(r)[top(r)] == na(r).max() for r in train]):.2f}; "
          f"worlds where one question alone has the most options: {np.mean([(na(r) == na(r).max()).sum() == 1 for r in train]):.2f}; "
          f"asking a most-options question and stopping (first in menu order): dev {np.mean([Js(r, [int(np.argmax(na(r)))]) for r in dev]):.3f}")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from scipy.sparse import hstack, csr_matrix, vstack
    T = lambda r: csr_matrix(np.array([[float(q["tags"][0] == t) for t in V7.TYPES] for q in r["questions"]]))  # noqa: E731
    rng = np.random.default_rng(0); print("question wording + type -> value (ridge), 2 fixed questions; n_train: train J / dev J / share of optimal / top-1 match")
    for n in sorted({25, 50, 100, 200, len(train)}):
        if n > len(train):
            continue
        res = []
        for _ in range(1 if n == len(train) else 5):
            tr = train if n == len(train) else [train[i] for i in rng.choice(len(train), n, replace=False)]
            tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([q["text"] for r in tr for q in r["questions"]])
            F = lambda r: hstack([tf.transform([q["text"] for q in r["questions"]]), T(r)]).tocsr()  # noqa: E731
            m = Ridge(alpha=3.0).fit(vstack([F(r) for r in tr]), np.concatenate([r["r1"] for r in tr])); P = {r["post"]: m.predict(F(r)) for r in tr + dev}
            res.append((np.mean([Js(r, np.argsort(-P[r["post"]])[:2]) for r in tr]), np.mean([Js(r, np.argsort(-P[r["post"]])[:2]) for r in dev]), np.mean([int(np.argmax(P[r["post"]])) == top(r) for r in dev])))
        m_ = np.mean(res, 0); print(f"  {n:4d}: {m_[0]:.3f} / {m_[1]:.3f} / {m_[1] / star:.3f} / {m_[2]:.2f}", flush=True)


if __name__ == "__main__":
    main()

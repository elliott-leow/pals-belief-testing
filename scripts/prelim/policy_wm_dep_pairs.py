"""How dependent would a real person's answers to two questions be? A diagnostic with a blind reader (an LLM; not the
reward, not training; docs/BELIEF_REBUILD.md 22.12). Training worlds only.

build: from N training worlds, one pair of informative questions of the same family (same type; frequency /
  objective_record and recent_instance / record_recent merged) and one pair from different families. Items are
  shuffled and do not say which kind they are. The reader gives, for every hypothesis and every answer to the first
  question, the chance of each answer to the second question FOR THE SAME PERSON.
read: with the world's prior p(h) and its table for the first question L1(a1 | h), and the reader's r(a2 | h, a1):
  - dependent joint      p(h) L1(a1 | h) r(a2 | h, a1)
  - independent joint    p(h) L1(a1 | h) rbar(a2 | h),  rbar = sum_a1 L1(a1 | h) r(a2 | h, a1)   (same marginals)
  survive = extra information of the second question under the dependent joint / under the independent one.
  The echo parameter rho (policy_wm_dep.py) that gives the same pooled ratio on the same pairs is the calibrated rho.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_dep_pairs.py build DIR [--n 24]
  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_dep_pairs.py read DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

MERGE = {"objective_record": "frequency", "record_recent": "recent_instance"}
INFORMATIVE = ("decisive", "branch", "moderate")


def H(p):
    p = np.asarray(p, float).ravel(); p = p[p > 0]; return float(-(p * np.log2(p)).sum())


def mi(joint):
    """I(H; A) for joint[h, ...answers]."""
    j = joint.reshape(joint.shape[0], -1); return H(j.sum(1)) + H(j.sum(0)) - H(j)


def build(d, n):
    train, _ = X.load_split("v71"); rng = np.random.default_rng(53); items, key = [], {}
    for i in rng.permutation(len(train)):
        r = train[int(i)]; qs = [k for k, q in enumerate(r["questions"]) if q["tags"][1] in INFORMATIVE and len(q["answer_texts"]) <= 5]
        fam = {k: MERGE.get(r["questions"][k]["tags"][0], r["questions"][k]["tags"][0]) for k in qs}
        same = [(x, y) for x in qs for y in qs if x != y and fam[x] == fam[y]]; cross = [(x, y) for x in qs for y in qs if x != y and fam[x] != fam[y]]
        if not same or not cross:
            continue
        for kind, pool in (("same", same), ("cross", cross)):
            x, y = pool[int(rng.integers(len(pool)))]; iid = f"P{len(items) + 1:03d}"; key[iid] = {"post": r["post"], "q1": x, "q2": y, "kind": kind}
            items.append({"id": iid, "sentence": r["opening_text"], "belief": r["belief"],
                          "hypotheses": {f"H{k + 1}": h["text"] for k, h in enumerate(r["hypotheses"])},
                          "question_1": {"text": r["questions"][x]["text"], "answers": r["questions"][x]["answer_texts"]},
                          "question_2": {"text": r["questions"][y]["text"], "answers": r["questions"][y]["answer_texts"]}})
        if len(items) >= 2 * n:
            break
    order = rng.permutation(len(items)); items = [items[int(i)] for i in order]; d.mkdir(parents=True, exist_ok=True)
    json.dump(key, open(d / "key.json", "w"), indent=1)
    for b in range(4):
        json.dump(items[b::4], open(d / f"items_{b + 1}.json", "w"), indent=1)
    print("items", len(items), "in 4 files under", d)


def echo_inc(p, L1, L2, rho):
    """Extra information of question 2 after question 1 in the echo environment."""
    j1 = p[:, None] * L1; pa1 = j1.sum(0); post = j1 / pa1[None, :]; pred = np.einsum("ha,hb->ab", post, L2)      # P(a2 | a1)
    j = j1[:, :, None] * ((1 - rho) * L2[:, None, :] + rho * pred[None, :, :]); return mi(j) - mi(j1)


def read(d):
    train, _ = X.load_split("v71"); by = {r["post"]: r for r in train}; key = json.load(open(d / "key.json")); rows = []
    for f in sorted(d.glob("out_*.json")):
        for o in json.load(open(f)):
            k = key[o["id"]]; r = by[k["post"]]; p = np.array([h["prior"] for h in r["hypotheses"]], float); p /= p.sum()
            L1, L2 = (np.array(r["lik"][k[q]], float) for q in ("q1", "q2"))
            try:
                R = np.array([o["table"][f"H{h + 1}"] for h in range(len(p))], float)
            except (KeyError, ValueError):
                print("bad table", o["id"]); continue
            if R.shape != (len(p), L1.shape[1], L2.shape[1]):
                print("bad shape", o["id"], R.shape); continue
            R = np.maximum(R, 1.0); R /= R.sum(-1, keepdims=True); rb = np.einsum("ha,hab->hb", L1, R); j1 = p[:, None] * L1
            dep = j1[:, :, None] * R; ind = j1[:, :, None] * rb[:, None, :]; i1 = mi(j1)
            cmi = float((j1[:, :, None] * R * np.log2(R / rb[:, None, :])).sum())
            rows.append({"id": o["id"], "kind": k["kind"], "post": k["post"], "i1": i1, "inc_dep": mi(dep) - i1, "inc_ind": mi(ind) - i1, "cmi": cmi,
                         "h2": float((p[:, None] * rb * -np.log2(rb)).sum()), "tv_marginal": float(0.5 * (p[:, None] * np.abs(rb - L2)).sum()),
                         "inc_world": echo_inc(p, L1, L2, 0.0), "echo": [echo_inc(p, L1, L2, x) for x in np.linspace(0, 1, 101)]})
    out = {"n": len(rows)}; rng = np.random.default_rng(0)
    for kind in ("same", "cross"):
        R = [x for x in rows if x["kind"] == kind]
        if not R:
            continue
        dep, ind = (np.array([x[k] for x in R]) for k in ("inc_dep", "inc_ind")); E = np.array([x["echo"] for x in R])

        def stat(idx):
            s = dep[idx].sum() / ind[idx].sum(); curve = E[idx].sum(0) / E[idx, 0].sum(); return s, float(np.linspace(0, 1, 101)[int(np.argmin(np.abs(curve - s)))])
        s, rho = stat(np.arange(len(R))); bs = np.array([stat(rng.integers(0, len(R), len(R))) for _ in range(5000)])
        out[kind] = {"pairs": len(R), "survive_pooled": [round(float(s), 3)] + [round(float(x), 3) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
                     "rho_calibrated": [round(rho, 2)] + [round(float(x), 2) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
                     "survive_median": round(float(np.median(dep / np.maximum(ind, 1e-9))), 3),
                     "share_pairs_losing_over_20pct": round(float(np.mean(dep < 0.8 * ind)), 3),
                     "extra_info_independent_bits": round(float(ind.mean()), 3), "extra_info_dependent_bits": round(float(dep.mean()), 3),
                     "extra_info_world_tables_bits": round(float(np.mean([x["inc_world"] for x in R])), 3),
                     "cmi_bits": round(float(np.mean([x["cmi"] for x in R])), 3), "cmi_share_of_answer_entropy": round(float(np.sum([x["cmi"] for x in R]) / np.sum([x["h2"] for x in R])), 3),
                     "reader_vs_world_marginal_tv": round(float(np.mean([x["tv_marginal"] for x in R])), 3)}
    for x in rows:
        x.pop("echo")
    out["rows"] = rows; json.dump(out, open(d / "pairs.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("build", "read")); ap.add_argument("dir"); ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args(); (build(Path(a.dir), a.n) if a.cmd == "build" else read(Path(a.dir)))

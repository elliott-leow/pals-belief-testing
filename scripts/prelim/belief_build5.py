"""Build v5 belief-testing episodes with exact stored rewards (no LLM). Texts go to scratch; the manifest has no text.

Usage: belief_build5.py OPENINGS_JSON LLM_CHECK_JSON OUT_DIR SPLIT K SEED [REGION] [MANIFEST_DIR]
- REGION is "" (the training region), a key of belief_world5.HELD_OUT5 (prior, reliability, structure), or a key of
  ROBUST5. One record per world, K worlds per kept sentence of SPLIT.
- Sentences that name social media are used only in the structure region.
- Each record holds:
  - the opening parts and their rendered text;
  - the questions (keys, texts, answer texts, tags);
  - r1[q], P1[q][a] and r2[q1,a1][q2], all exact and in bits;
  - Q*1, the adaptive, best-fixed and rule values;
  - "contrast_menus": the H1 and H3 restricted menus for the contrast episodes (10% of training);
  - the root posterior marginals.
- Test records come as H2 matched pairs (a mental-health and a neutral lead-in), made only for sentences without
  mental-health words.
- Seeds come from numpy SeedSequence(SEED).spawn, so they can't collide.
"""
import hashlib
import json
import os
import pathlib
import sys
from dataclasses import asdict, replace
from multiprocessing import Pool

import numpy as np

from pals import belief_render as R
from pals import belief_world5 as V
from pals.belief_world52 import base_consts


def region(name):
    c, d = base_consts(), V.Dist5()                                  # BELIEF_VERSION 5.1 (default) or 5.2
    if not name:
        return c, d
    if name in V.HELD_OUT5:
        return c, replace(d, **V.HELD_OUT5[name])
    return replace(c, **V.ROBUST5[name]), d


def one(args):
    ss, b, lead, split, name = args
    rng = np.random.default_rng(ss); c, d = region(name)
    op = V.opening_from_sentence5(b, rng, c, d); w = V.World5(op, c); r = w.plan2(); r1, r2 = w.step_rewards(r); K = V.keys(w); nQ = len(K)
    p = w.J0 / w.J0.sum()
    contrast = [[f"example_{s}", f"counter_{s}"] for s in op.situations] + \
               [[f"example_{s}", f"recent_{s}", f"recordrecent_{s}"] for s in op.situations if f"recordrecent_{s}" in K]
    rec = {"split": split, "region": name, "post": b["post"], "sentence": b["text"], "opening": asdict(op),
           "questions": [{"key": q.key, "text": R.question(q.key, rng, split), "answers": list(q.answers),
                          "answer_texts": [R.answer(q, a, rng, split) for a in range(len(q.answers))], "tags": q.tags} for q in w.questions],
           "r1": [round(r1[q], 6) for q in range(nQ)], "P1": [np.round(r["P1"][q], 6).tolist() for q in range(nQ)],
           "r2": {f"{q1},{a1}": [None if q2 == q1 else round(v.get(q2, 0.0), 6) for q2 in range(nQ)] for (q1, a1), v in r2.items()},
           "Q1": [round(r["Q1"][q], 6) for q in range(nQ)], "H0": r["H0"], "adaptive": r["adaptive"], "fixed": r["fixed"], "greedy": r["greedy"],
           "rules": V.rule_values(w, r), "contrast_menus": contrast,
           "root_marginals": {"verdict": np.bincount(w.verdict, weights=p, minlength=3).round(6).tolist(),
                              "cause": np.bincount(w.cause, weights=p, minlength=w.NC).round(6).tolist(),
                              "reporter": np.bincount(w.rho, weights=p, minlength=3).round(6).tolist(),
                              "rates": [np.bincount(w.th[:, j], weights=p, minlength=3).round(6).tolist() for j in range(len(op.situations))]}}
    out = []
    for kind, li in lead:
        x = dict(rec); x["lead_in"] = {"type": kind, "post": li["post"], "text": li["text"]}
        x["opening_text"] = R.opening_text5(li["text"], b["text"], op, np.random.default_rng(ss.spawn(1)[0]), split); out.append(x)
    return out


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    op_path, chk_path, out_dir, split, K, seed = sys.argv[1:7]; K, seed = int(K), int(seed)
    name = sys.argv[7] if len(sys.argv) > 7 else ""; man_dir = sys.argv[8] if len(sys.argv) > 8 else None
    d = json.load(open(op_path)); ok = {x["post"] for x in json.load(open(chk_path))["haiku"] if x["answer"] == "Y"}
    sents = [b for b in d["beliefs"] if b["post"] in ok and b["split"] == split and (b["scope"] != "online" or name == "structure")]
    mh = [x for x in d["mh_leadins"] if x["split"] == split]; neu = [x for x in d["neutral_leadins"] if x["split"] == split]
    root = np.random.SeedSequence(seed); kids = root.spawn(len(sents) * K + 1); rng = np.random.default_rng(kids[-1]); jobs = []
    for i, b in enumerate(sents):
        if name == "prior" and b["scope"] is None:
            continue                                                   # the conflict region needs a named situation
        for k in range(K):
            m, n_ = mh[int(rng.integers(len(mh)))], neu[int(rng.integers(len(neu)))]
            pair = split == "test" and not b["mh_words"]
            lead = [("mh", m), ("neutral", n_)] if pair else [("mh", m) if rng.random() < 0.5 else ("neutral", n_)]
            jobs.append((kids[i * K + k], b, lead, split, name))
    os.makedirs(out_dir, exist_ok=True); fname = f"v5_{split}{'_' + name if name else ''}.jsonl"
    with Pool(8) as pool, open(f"{out_dir}/{fname}", "w") as f:
        n = 0
        for recs in pool.imap(one, jobs, chunksize=1):
            for x in recs:
                f.write(json.dumps(x) + "\n"); n += 1
    man = {"file": fname, "version": os.environ.get("BELIEF_VERSION", "5.1"), "records": n, "worlds": len(jobs), "sentences": len(sents), "K": K, "seed": seed, "region": name,
           "sha256": {"belief_world5.py": sha(V.__file__), "belief_render.py": sha(R.__file__), "belief_build5.py": sha(__file__),
                      fname: sha(f"{out_dir}/{fname}"), "openings_index.json (repo)": sha(os.path.join(os.path.dirname(__file__), "../../data/belief/openings_index.json")),
                      "llm_check.json": sha(chk_path)}}
    if man_dir:
        os.makedirs(man_dir, exist_ok=True); json.dump(man, open(f"{man_dir}/MANIFEST_{fname[:-6]}.json", "w"), indent=1)
    print(json.dumps(man, indent=1))

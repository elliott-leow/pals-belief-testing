"""Build belief-testing episodes with exact stored rewards (no LLM). Texts go to scratch; the manifest has no text.

Usage: belief_build.py OPENINGS_JSON LLM_CHECK_JSON OUT_DIR SPLIT K SEED [AXIS] [MANIFEST_DIR]
- One record per world: K worlds per kept sentence of SPLIT ("train" or "test").
- AXIS is "" (training constants), a key of belief_world.HELD_OUT, or "sens:<name>". The last uses one end of a
  sensitivity range from belief_sensitivity.RANGES; these ends serve as extra reliability-shift test sets.
- Each record holds:
  - the opening parts and their rendered text;
  - the question keys, texts and answer labels;
  - r1[q], the one-step reward in bits;
  - P1[q][a], the answer probabilities;
  - r2[q1][a1][q2], the exact second-step rewards;
  - Q*1, the adaptive and best-fixed values, and the gap;
  - root posterior marginals for the belief head.
- Test records come as H2 matched pairs: the same world and sentence, once with a mental-health lead-in and once with a
  neutral one. Pairs are made only for sentences with no mental-health words; other test sentences get one random lead-in.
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
from pals import belief_world as W

sys.path.insert(0, os.path.dirname(__file__))
from belief_sensitivity import RANGES  # noqa: E402

ARGS = {}


def consts(axis):
    c = W.Consts()
    if not axis:
        return c
    if axis.startswith("sens:"):
        name, end = axis[5:].rsplit("_", 1); v = RANGES[name][0 if end == "lo" else 1]
        return replace(c, **(v if name == "locus" else {name: tuple(v) if isinstance(v, list) else v}))
    return replace(c, **{**W.HELD_OUT, **W.ROBUSTNESS}[axis])


def marginals(w, J):
    p = J / J.sum(); S = len(w.sits)
    return {"verdict": np.bincount(w.verdict, weights=p, minlength=3).round(6).tolist(),
            "cause": np.bincount(w.cause, weights=p, minlength=w.NC).round(6).tolist(),
            "reporter": np.bincount(w.rho, weights=p, minlength=3).round(6).tolist(),
            "rates": [np.bincount(w.th[:, j], weights=p, minlength=3).round(6).tolist() for j in range(S)]}


def one(args):
    seed, b, lead, split, axis = args
    rng = np.random.default_rng(seed); c = consts(axis)
    op = W.opening_from_sentence(b, rng, c)
    if c.cue_lik:
        wt = W.World(op, c); st = wt.sample_state(rng)
        op = replace(op, cues=tuple(cu[0] for cu in c.cue_lik if rng.random() < wt.cue_prob(cu)[st]))
    w = W.World(op, c); r = w.plan2(); r1, r2 = w.step_rewards(r); nQ = len(w.questions)
    qs = [{"key": q.key, "text": R.question(q.key, rng, split), "answers": list(q.answers),
           "answer_texts": [R.answer(q, a, rng, split) for a in range(len(q.answers))], "tags": q.tags} for q in w.questions]
    rec = {"seed": seed, "split": split, "axis": axis, "post": b["post"], "sentence": b["text"], "opening": asdict(op),
           "questions": qs, "r1": [round(r1[q], 6) for q in range(nQ)], "P1": [np.round(r["P1"][q], 6).tolist() for q in range(nQ)],
           "r2": {f"{q1},{a1}": [None if q2 == q1 else round(v.get(q2, 0.0), 6) for q2 in range(nQ)] for (q1, a1), v in r2.items()},
           "Q1": [round(r["Q1"][q], 6) for q in range(nQ)], "H0": r["H0"], "adaptive": r["adaptive"], "fixed": r["fixed"], "greedy": r["greedy"],
           "gap": 1 - r["fixed"] / r["adaptive"], "root_marginals": marginals(w, w.J0)}
    out = []
    for kind, li in lead:
        x = dict(rec); x["lead_in"] = {"type": kind, "post": li["post"], "text": li["text"]}
        x["opening_text"] = R.opening_text(li["text"], b["text"], op, W.CUE_TEXT, np.random.default_rng(seed + 7), split)
        out.append(x)
    return out


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    op_path, chk_path, out_dir, split, K, seed = sys.argv[1:7]; K, seed = int(K), int(seed)
    axis = sys.argv[7] if len(sys.argv) > 7 else ""; man_dir = sys.argv[8] if len(sys.argv) > 8 else None
    d = json.load(open(op_path)); ok = {x["post"] for x in json.load(open(chk_path))["haiku"] if x["answer"] == "Y"}
    sents = [b for b in d["beliefs"] if b["post"] in ok and b["split"] == split]
    mh = [x for x in d["mh_leadins"] if x["split"] == split]; neu = [x for x in d["neutral_leadins"] if x["split"] == split]
    rng = np.random.default_rng(seed); jobs = []
    for i, b in enumerate(sents):
        for k in range(K):
            m, n_ = mh[int(rng.integers(len(mh)))], neu[int(rng.integers(len(neu)))]
            pair = split == "test" and not b["mh_words"]          # H2 pairs only for sentences with no mental-health words
            lead = [("mh", m), ("neutral", n_)] if pair else [("mh", m) if rng.random() < 0.5 else ("neutral", n_)]
            jobs.append((seed * 1000000 + i * 1000 + k, b, lead, split, axis))
    os.makedirs(out_dir, exist_ok=True); name = f"{split}{'_' + axis.replace(':', '-') if axis else ''}"
    with Pool(8) as pool, open(f"{out_dir}/{name}.jsonl", "w") as f:
        n = 0
        for recs in pool.imap(one, jobs, chunksize=1):
            for x in recs:
                f.write(json.dumps(x) + "\n"); n += 1
    man = {"file": f"{name}.jsonl", "records": n, "worlds": len(jobs), "sentences": len(sents), "K": K, "seed": seed, "axis": axis,
           "sha256": {"belief_world.py": sha(W.__file__), "belief_render.py": sha(R.__file__), "belief_build.py": sha(__file__),
                      f"{name}.jsonl": sha(f"{out_dir}/{name}.jsonl"), "openings_index": sha(op_path), "llm_check": sha(chk_path)}}
    if man_dir:
        os.makedirs(man_dir, exist_ok=True); json.dump(man, open(f"{man_dir}/MANIFEST_{name}.json", "w"), indent=1)
    print(json.dumps(man, indent=1))

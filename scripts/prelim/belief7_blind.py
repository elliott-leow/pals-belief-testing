"""Environment v7.1, tier-blind reliability check. The writer (still Sonnet; this checks world writing, not a trained
model) sees a written world's sentence, hypotheses with priors, and questions with their answers, in a shuffled order and
with no types, tiers or likelihoods, and gives P(answer | hypothesis) afresh. Do the two rank the questions alike?

Usage: PYTHONPATH=src python scripts/prelim/belief7_blind.py WORLDS_JSONL OUT_DIR [--n 40] [--workers 2] [--batch 2]
                                                             [--model claude-sonnet-5-5] [--prompt PATH]
- Worlds with no errors and sentence split "train" (other splits are dropped before anything else), sorted by sentence
  id, then a sample of n drawn with random.Random(11). Each world's questions are shown in an order seeded by its id.
- Calls the CLI as belief7_author does: raw replies in OUT_DIR/raw (resume), the same usage-limit handling, "LIMIT: ..."
  and exit code 3, or "DONE".
- r1 (bits) of every question from the written likelihoods and from the blind ones, both floored at 1% and
  renormalised as in belief_world7.parse, with no calibration and no irrelevant overwrite. OUT_DIR/blind.json: per world
  the Spearman rank correlation of the two r1 vectors over the 20 questions, whether the top questions agree, whether the
  blind top question is in the written top 3; and a summary.
"""
import argparse
import hashlib
import json
import random
import sys
import threading
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import belief7_author as A  # noqa: E402

from pals import belief_world7 as V7  # noqa: E402

PROMPT_PATH = A.ROOT / "scripts/prelim/belief7_blind_prompt.txt"


def order_for(sid, nq):
    """Presentation order of a world's questions, seeded by its id, so position carries no tier information."""
    o = list(range(nq)); random.Random(int(sid, 16) + 11).shuffle(o); return o


def item_text(i, r):
    w = r["world"]; sid = r["sentence"]["id"]
    lines = [f"Item {i}", f"id: {sid}", f"sentence: {r['sentence']['text']}", "possibilities (id, prior, what is going on):"]
    lines += [f"{h['id']} ({h['prior']}%): {h['text']}" for h in w["hypotheses"]] + ["questions:"]
    for k, j in enumerate(order_for(sid, len(w["questions"]))):
        q = w["questions"][j]; lines += [f"{k + 1}. {q['text']}", "   answers: " + json.dumps(q["answers"])]
    return "\n".join(lines)


def r1s(p, qs, liks, ids):
    """r1 in bits of each question from written percentages; None if any row is missing or bad."""
    out = []
    for q, lik in zip(qs, liks):
        L, bad = V7.lik_rows(lik, ids, len(q["answers"]))
        if bad:
            return None
        out.append(V7.info(p, L))
    return out


def run_batch(job):
    """Returns (row, blind likelihoods in the written question order, error) per world."""
    name, items, raw_dir, ctx = job
    prompt = ctx["prompt"] + "\n\n".join(item_text(i + 1, r) for i, r in enumerate(items)) + "\n"
    out, limited = A.reply(name, prompt, raw_dir, ctx)
    if limited:
        return [(r, None, A.NOT_ASKED) for r in items]
    got = {w.get("id"): w.get("lik") for w in (out or []) if isinstance(w, dict)}
    res = []
    for r in items:
        b = got.get(r["sentence"]["id"])
        if not isinstance(b, dict):
            res.append((r, None, "missing from reply")); continue
        blind = [None] * len(r["world"]["questions"])
        for k, j in enumerate(order_for(r["sentence"]["id"], len(blind))):
            blind[j] = b.get(str(k + 1))
        res.append((r, blind, None))
    return res


def score(r, blind):
    w = r["world"]; ids = [h["id"] for h in w["hypotheses"]]; qs = w["questions"]
    pr = np.array([float(h["prior"]) for h in w["hypotheses"]]); p = np.maximum(pr, 1e-9) / max(pr.sum(), 1e-9)
    a, b = r1s(p, qs, [q["lik"] for q in qs], ids), r1s(p, qs, blind, ids)
    if a is None or b is None:
        return {"id": r["sentence"]["id"], "error": "bad blind rows" if b is None else "bad written rows"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); rho = float(spearmanr(a, b).statistic)        # nan if one vector is constant
    top = int(np.argmax(b))
    return {"id": r["sentence"]["id"], "tiers": [q["tier"] for q in qs], "types": [q["type"] for q in qs],
            "r1_written": [round(x, 6) for x in a], "r1_blind": [round(x, 6) for x in b],
            "spearman": None if np.isnan(rho) else round(rho, 4),
            "top1_agree": top == int(np.argmax(a)), "blind_top_in_written_top3": top in np.argsort(a)[::-1][:3].tolist()}


def summary(worlds):
    ok = [w for w in worlds if "error" not in w]; rho = [w["spearman"] for w in ok if w["spearman"] is not None]
    return {"n_worlds": len(ok), "excluded": dict(Counter(w["error"] for w in worlds if "error" in w)),
            "spearman_median": round(float(np.median(rho)), 4) if rho else None,
            "spearman_iqr": [round(float(np.percentile(rho, 25)), 4), round(float(np.percentile(rho, 75)), 4)] if rho else None,
            **{f"{k}_share": round(float(np.mean([w[k] for w in ok])), 3) if ok else None
               for k in ("top1_agree", "blind_top_in_written_top3")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Environment v7.1: tier-blind reliability check of written worlds.")
    ap.add_argument("worlds"); ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2); ap.add_argument("--model", default=A.MODEL)
    ap.add_argument("--prompt", default=str(PROMPT_PATH))
    a = ap.parse_args(argv)
    if "sonnet" not in a.model:
        ap.error("the author requires a Sonnet model for all world writing")
    prompt = Path(a.prompt).read_text()
    out = Path(a.out_dir); raw = out / "raw"; raw.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "worlds": str(a.worlds), "n": a.n,
            "batch": a.batch, "sample_seed": 11}
    mp = out / "blind_meta.json"; A.check_meta(mp, meta, ("model", "prompt_sha256")); mp.write_text(json.dumps(meta, indent=1))
    rows = [r for r in map(json.loads, open(a.worlds)) if r["sentence"]["split"] == "train"]     # test rows are never looked at
    rows = sorted((r for r in rows if not r["errors"]), key=lambda r: r["sentence"]["id"])
    rows = random.Random(11).sample(rows, min(a.n, len(rows)))
    ctx = {"prompt": prompt, "model": a.model, "stop": threading.Event()}
    jobs = [("blind_" + hashlib.sha256("|".join(r["sentence"]["id"] for r in rows[k:k + a.batch]).encode()).hexdigest()[:12],
             rows[k:k + a.batch], raw, ctx) for k in range(0, len(rows), a.batch)]
    with ThreadPoolExecutor(a.workers) as ex:
        outs = list(ex.map(run_batch, jobs))
    worlds = [score(r, b) if e is None else {"id": r["sentence"]["id"], "error": e} for xs in outs for r, b, e in xs]
    rep = {"meta": meta, "summary": summary(worlds), "worlds": worlds}
    (out / "blind.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep["summary"], indent=1))
    skipped = sum(xs[0][2] == A.NOT_ASKED for xs in outs)
    if skipped:
        print(f"LIMIT: {skipped} batches not asked; rerun the same command to continue", flush=True); return 3
    print("DONE", flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())

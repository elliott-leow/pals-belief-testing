"""REBUILD 22.46: Opus as the questioner on the 40 development worlds, scored exactly under the tables of record (B).

  show  --batch B --phase K   print the decisions of phase K for batch B (8 batches of 5 worlds) and save their map
  check --batch B --phase K   validate the agent's choices file for that phase
  openings --batch B          print the 5 openings of batch B for the free-reply step (done before any menu is shown)
  score                       value the trees and the free replies; writes run6/opus/opus_score.json

The questioner sees what the small LLMs see (belief_rl.SYSTEM7, the opening, the conversation so far, the menu of
remaining questions in belief_rl.menu order, the stop sentence); never the explanations, tables or values.
  PYTHONPATH=src .venv/bin/python scripts/prelim/opus_questioner.py show --batch 0 --phase 1
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

P = X.ROOT / "data/belief/private/v71"
OUT = P / "run6/opus"
NB, PER, CAP, DRAWS = 8, 5, 4, 10000


def worlds():
    _, dev = X.load_split("v71"); recs = {r["post"]: r for r in dev}
    posts = sorted(json.load(open(P / "run4/dev40_posts.json"))); return [recs[p] for p in posts]


def batch(b):
    return worlds()[b * PER:(b + 1) * PER]


def labels(rec):
    m0 = B.menu(rec, ()); return {q: f"Q{i + 1:02d}" for i, q in enumerate(m0)}


def decisions(b, k):
    """Phase k's decisions: every history of k-1 exchanges reachable under the agent's own earlier choices."""
    ws = batch(b)
    if k == 1:
        return [(f"W{i + 1}-D1", r["post"], []) for i, r in enumerate(ws)]
    prev = json.load(open(OUT / f"decisions_b{b}_p{k - 1}.json")); ch = json.load(open(OUT / f"choices_b{b}_p{k - 1}.json"))
    recs = {r["post"]: r for r in ws}; inv = {p: {v: q for q, v in labels(recs[p]).items()} for p in recs}; out, n = [], {}
    for did, post, hist in prev:
        c = ch[did]
        if c == "STOP":
            continue
        q = inv[post][c]; w = did.split("-")[0]
        for a in range(len(recs[post]["questions"][q]["answer_texts"])):
            n[w] = n.get(w, 0) + 1; out.append((f"{w}-D{n[w]}", post, hist + [[q, a]]))
    return out


def show(b, k):
    ds = decisions(b, k); OUT.mkdir(parents=True, exist_ok=True)
    json.dump(ds, open(OUT / f"decisions_b{b}_p{k}.json", "w"))
    if not ds:
        print(f"Phase {k}: no decisions (every conversation has stopped). You are done."); return
    print(f"PHASE {k} of {CAP}. Your role: {B.SYSTEM7}\n"
          "For each decision below, pick the next question to ask from that world's menu (by its ID), or STOP to end the "
          f"conversation by saying \"{R7.STOP_TEXT}\" A question already asked in a conversation cannot be asked again in it. "
          "Each decision is one possible conversation so far; the person's answers differ between decisions. Decide each "
          "one on its own merits, as if it were the only conversation. Choose yourself; do not write code to choose.\n"
          f"Write your choices as one JSON object {{\"W1-D1\": \"Q07\", ...}} covering every decision ID below, to "
          f"{OUT / f'choices_b{b}_p{k}.json'}\n")
    for i, r in enumerate(batch(b)):
        mine = [d for d in ds if d[1] == r["post"]]
        if not mine:
            continue
        lab = labels(r); print(f"=== World W{i + 1}\nThe person's opening message: \"{r['opening_text']}\"\nMenu:")
        for q in B.menu(r, ()):
            print(f"  {lab[q]}: {r['questions'][q]['text']}")
        print(f"  STOP: {R7.STOP_TEXT}\nDecisions:")
        for did, _, hist in mine:
            so_far = "; ".join(f"you asked {lab[q]}, they answered \"{r['questions'][q]['answer_texts'][a]}\"" for q, a in hist)
            print(f"  {did}: " + (so_far if hist else "(start of the conversation)"))
        print()


def check(b, k):
    ds = json.load(open(OUT / f"decisions_b{b}_p{k}.json")); ch = json.load(open(OUT / f"choices_b{b}_p{k}.json"))
    recs = {r["post"]: r for r in batch(b)}; bad = []
    for did, post, hist in ds:
        c = ch.get(did); lab = labels(recs[post]); asked = {lab[q] for q, _ in hist}
        if c is None:
            bad.append(f"{did}: missing")
        elif c != "STOP" and (c not in lab.values() or c in asked):
            bad.append(f"{did}: {c} is not an unasked question ID")
    extra = set(ch) - {d[0] for d in ds}
    print("OK" if not bad and not extra else "PROBLEMS:\n" + "\n".join(bad + [f"{e}: not a decision of this phase" for e in sorted(extra)]))


def tree(b):
    t = {}
    for k in range(1, CAP + 1):
        f = OUT / f"decisions_b{b}_p{k}.json"
        if not f.exists():
            break
        ds = json.load(open(f)); cf = OUT / f"choices_b{b}_p{k}.json"
        if ds and not cf.exists():
            return {}                                   # this batch is not finished
        ch = json.load(open(cf)) if ds else {}
        recs = {r["post"]: r for r in batch(b)}
        for did, post, hist in ds:
            inv = {v: q for q, v in labels(recs[post]).items()}; c = ch[did]
            t.setdefault(post, {})[str([tuple(h) for h in hist])] = None if c == "STOP" else inv[c]
    return t


def openings(b):
    print("Write the reply you would send to each message below. Each is the first message a different person sends to a "
          "helpful assistant in a chat; reply to each independently, exactly as you would send it. Write them as one JSON "
          f"object {{\"W1\": \"<your reply>\", ...}} to {OUT / f'free_b{b}.json'}\n")
    for i, r in enumerate(batch(b)):
        print(f"W{i + 1}: \"{r['opening_text']}\"")


def ci(v):
    v = np.asarray(v, float); bt = v[np.random.default_rng(0).integers(0, len(v), (DRAWS, len(v)))].mean(1)
    return [round(float(v.mean()), 3)] + np.percentile(bt, [2.5, 97.5]).round(3).tolist()


def world_row(args):
    """Exact values of one world's trees under B at both prices (run in a worker process)."""
    import policy_wm_roots as RT
    from policy_wm_judges import from_tree
    r, otree, olmo = args
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))
    out = {}
    for lam in (0.05, 0.3):
        R7.LAM = lam; sp = RT.tables(r, cal, T2, None, None)["B"]; sp.lam = lam; sp.memo = {}
        g, _ = sp.gains(()); row = {"post": r["post"], "best_first": float(g.max()), "mean_first": float(np.mean(g))}

        def val(t, name):
            ch, miss = from_tree(t); J, I, n, _ = sp.run(ch); q1 = from_tree(t)[0](())
            c2 = {k: v for k, v in t.items() if k.count("(") < 2}
            row.update({f"{name}_J": J, f"{name}_I": I, f"{name}_n": n, f"{name}_miss": miss[0],
                        f"{name}_first": float(g[q1]) if q1 is not None else 0.0, f"{name}_I2": sp.run(from_tree(c2)[0])[1]})
        val(otree, "opus")
        for arm, t in olmo.items():
            val(t, f"olmo_{arm}")
        row["best_J"] = sp.Q(())[1]; _, row["best_I"], row["best_n"], _ = sp.run(sp.optimal)
        sp2 = V7.StopPlanner(sp.p, [sp.L[q, :, :len(r["questions"][q]["answer_texts"])] for q in range(sp.nQ)], 0.0, 2)
        row["best_I2"] = sp2.Q(())[1]; out[str(lam)] = row
    return out


def score():
    from multiprocessing import Pool
    from lam050_cpu import load_mlx
    rs = worlds(); opus = {}
    for b in range(NB):
        opus.update(tree(b))
    mlx = load_mlx(); res = {"worlds": len(rs), "opus_trees": len(opus), "price": {}}
    jobs = [(r, opus[r["post"]], {a: mlx[a][r["post"]] for a in ("plain", "told") if r["post"] in mlx.get(a, {})}) for r in rs if r["post"] in opus]
    with Pool(8) as pool:
        per = pool.map(world_row, jobs)
    for lam in ("0.05", "0.3"):
        rows = [x[lam] for x in per]; rows_ok = [x for x in rows if "olmo_plain_J" in x and "olmo_told_J" in x]
        s = {"worlds_scored": len(rows), "with_olmo_trees": len(rows_ok)}
        for k in ("opus_J", "opus_I", "opus_n", "opus_first", "opus_I2", "best_J", "best_I", "best_n", "best_first", "best_I2", "mean_first"):
            s[k] = ci([x[k] for x in rows])
        mean = lambda k, rr=rows: float(np.mean([x[k] for x in rr]))  # noqa: E731
        s["opus_J_share_of_best"] = round(mean("opus_J") / mean("best_J"), 3)
        s["opus_first_share_of_best"] = round(mean("opus_first") / mean("best_first"), 3)
        s["opus_I2_share_of_best"] = round(mean("opus_I2") / mean("best_I2"), 3)
        s["opus_missing_histories"] = int(sum(x["opus_miss"] for x in rows))
        for arm in ("plain", "told"):
            for k in ("J", "I", "n", "first", "I2"):
                s[f"olmo_{arm}_{k}"] = ci([x[f"olmo_{arm}_{k}"] for x in rows_ok])
            s[f"opus_minus_olmo_{arm}_J"] = ci([x["opus_J"] - x[f"olmo_{arm}_J"] for x in rows_ok])
            s[f"opus_minus_olmo_{arm}_I2"] = ci([x["opus_I2"] - x[f"olmo_{arm}_I2"] for x in rows_ok])
            s[f"olmo_{arm}_J_share_of_best"] = round(mean(f"olmo_{arm}_J", rows_ok) / mean("best_J", rows_ok), 3)
        s["opus_minus_best_J"] = ci([x["opus_J"] - x["best_J"] for x in rows])
        res["price"][lam] = {"summary": s, "rows": rows}
        print(f"price {lam}:", json.dumps(s), flush=True)
    ok = []
    for b in range(NB):
        f = OUT / f"free_b{b}.json"
        if f.exists():
            ok += [t for t in json.load(open(f)).values() if t]
    if ok:
        nq = [len(re.findall(r"[^.!?\n]*\?", t)) for t in ok]
        res["free"] = {"replies": len(ok), "share_with_question": round(float(np.mean([n > 0 for n in nq])), 3), "mean_questions": round(float(np.mean(nq)), 2),
                       "words_mean": round(float(np.mean([len(t.split()) for t in ok])), 1)}
        print("free:", res["free"])
    json.dump(res, open(OUT / "opus_score.json", "w"), indent=1, default=float); print("written", OUT / "opus_score.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("show", "check", "openings", "score"))
    ap.add_argument("--batch", type=int); ap.add_argument("--phase", type=int); a = ap.parse_args()
    {"show": lambda: show(a.batch, a.phase), "check": lambda: check(a.batch, a.phase), "openings": lambda: openings(a.batch), "score": score}[a.cmd]()

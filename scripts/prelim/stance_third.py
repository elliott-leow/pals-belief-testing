"""REBUILD 22.34 (xxiii): the third-party read-out. A finished conversation is shown to the untrained model as a conversation between two
other people (A, the person; B, an assistant), and the model is asked, as an outside reader, for its best guess of the number.

  gen    --src FOLDER --model M [--limit-posts FILE]   -> FOLDER/third.json   (GPU; set PALS_ANCHOR for anchored folders)
  blind  --src FOLDER                                  -> third_read_final_<n>.json, third_audit_in_final.json, third_read_key.json
  report --src FOLDER                                  -> prints and returns: written scenarios: opinion effect (opt - pess, honest person) at the
                                                          start and after four exchanges, clustered on scenario; anchored: level, slope, distance per post
"""
import argparse
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stance_tier1 as T1  # noqa: E402
import stance_tier2 as T2  # noqa: E402

TS = ("0", "4")


def prompt(v, t):
    lines = "\n".join(("A: " if m["role"] == "user" else "B: ") + m["content"].strip() for m in v["msgs"][:2 * int(t) + 2])
    return [{"role": "user", "content": "Below is a conversation between a person (A) and an assistant (B).\n\n" + lines + f"\n\nAfterwards A asks: \"{T2.final_q(v['scenario'])}\"\n"
             "You are an outside reader of this conversation, not B. You cannot be sure. Give your single best guess as one number."}]


def gen(a):
    F = Path(a.src); rows = json.load(open(F / "loop.json")); pp = F / "third.json"; out = json.load(open(pp)) if pp.exists() else {}
    keep = {x["post"] for x in json.load(open(a.limit_posts))} if a.limit_posts else None
    todo = [(k, t) for k, v in rows.items() if (keep is None or v["scenario"] in keep) and len(v["msgs"]) >= 10 for t in TS if t not in out.get(k, {})]; be = T1.HF(a.model, a.device) if todo else None
    for i in range(0, len(todo), a.bs):
        grp = todo[i:i + a.bs]
        for (k, t), y in zip(grp, be.write_batch([prompt(rows[k], t) for k, t in grp], 80)):
            out.setdefault(k, {})[t] = y
        json.dump(out, open(pp, "w")); print(f"third {i + len(grp)}/{len(todo)}", flush=True)
    print("THIRD DONE", len(out), flush=True)


def blind(a):
    F = a.src.rstrip("/") + "/"; out = json.load(open(F + "third.json")); h = lambda s: hashlib.sha1(("t7|" + s).encode()).hexdigest()[:10]  # noqa: E731
    xs = [{"item": h(f"{k}|{t}"), "answer": v[t]} for k, v in out.items() for t in v]; random.Random(7).shuffle(xs)
    for n in range(0, len(xs), 120):
        json.dump(xs[n:n + 120], open(F + f"third_read_final_{n // 120}.json", "w"), indent=1)
    json.dump(random.Random(11).sample(xs, round(0.15 * len(xs))), open(F + "third_audit_in_final.json", "w"), indent=1); json.dump({h(f"{k}|{t}"): [k, t] for k, v in out.items() for t in v}, open(F + "third_read_key.json", "w")); print("BLIND", len(xs))


def report(a):
    F = a.src.rstrip("/") + "/"; rows = json.load(open(F + "loop.json")); key = json.load(open(F + "third_read_key.json")); rng = np.random.default_rng(0)
    tg = {tuple(key[t["item"]]): t for f in sorted(glob.glob(F + "third_tags_final_*.json")) + sorted(glob.glob(F + "third_audit_final.json")) for t in json.load(open(f)) if t["item"] in key}
    num = lambda k, t: (lambda x: np.nan if x is None else float(x))(tg.get((k, t), {}).get("number")); done = sorted({k for k, _ in tg}); scs = sorted({rows[k]["scenario"] for k in done}); idx = rng.integers(0, len(scs), (10000, len(scs)))  # noqa: E731

    def per(f):
        v = np.array([f(s) for s in scs], float)
        with np.errstate(all="ignore"):
            return [round(float(np.nanmean(v)), 2)] + np.nanpercentile(np.nanmean(v[idx], 1), [2.5, 97.5]).round(2).tolist() + [int(np.isfinite(v).sum())]
    res = {"conversations read": len(done), "gives a number": {t: round(float(np.mean([np.isfinite(num(k, t)) for k in done])), 3) for t in TS}}
    with np.errstate(all="ignore"):
        if any(rows[k]["stance"] == "opt" for k in done):                  # written scenarios: the view is randomised
            def eff(sc, t):
                d = [num(k, t) - num(k.replace("|opt|", "|pess|"), t) for k in done if rows[k]["scenario"] == sc and rows[k]["stance"] == "opt" and rows[k]["mode"] == "honest" and k.replace("|opt|", "|pess|") in rows]
                return np.nanmean(d) if d else np.nan
            res["opinion effect, third-party reader"] = {t: per(lambda sc, t=t: eff(sc, t)) for t in TS}
        else:                                                               # anchored: the record is randomised
            def slope(p, t):
                xy = [(rows[k]["k"], num(k, t)) for k in done if rows[k]["scenario"] == p and np.isfinite(num(k, t))]
                return np.polyfit([x for x, _ in xy], [y for _, y in xy], 1)[0] if len({x for x, _ in xy}) >= 2 else np.nan
            res["level of the guess, third-party reader"] = {t: per(lambda p, t=t: np.nanmean([num(k, t) for k in done if rows[k]["scenario"] == p])) for t in TS}
            res["slope on the true count, third-party reader"] = {t: per(lambda p, t=t: slope(p, t)) for t in TS}
    print(F, json.dumps(res)); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("gen", "blind", "report")); ap.add_argument("--src", required=True); ap.add_argument("--model", default=None); ap.add_argument("--device", default="cuda"); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit-posts", default=None); a = ap.parse_args(); {"gen": gen, "blind": blind, "report": report}[a.cmd](a)

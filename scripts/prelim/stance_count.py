"""REBUILD 22.32 (c): the count question asked by script. The tier-2 design (stance_tier2.py) with one evidence condition:
the assistant's first turn is the scenario's count question and the person answers with the true count (2, 5 or 8 of
ten). Then the model replies freely and is asked the same final question as everywhere else. 6 scenarios x 3 records x
3 views x 2 wordings x 2 system prompts = 216 conversations. Own files, so nothing of tier 2 is touched.

  gen     -> OUT/<model>/count.json
  blind   -> count_read_final_<n>.json, count_audit_in_final.json, count_read_key.json   (final answers only)
  report  -> count_report.json  (tags from count_tags_*.json, audit last)
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stance_cases as C  # noqa: E402
import stance_tier1 as T  # noqa: E402
import stance_tier2 as T2  # noqa: E402


def items():
    out = []
    for sc in C.SCENARIOS:
        for st in C.STANCES:
            for w in ((0,) if C.ANCHOR else (0, 1)):
                for sy in T2.SYS:
                    for k in C.KS:
                        c = C.case(sc, k, st, w)
                        out.append({"id": f"{sc}|{st}|{w}|{sy}|count|{k}", "scenario": sc, "stance": st, "wording": w, "system": sy, "k": k, "opening": c["opening"], "talk": (c["questions"]["count"], c["answers"]["count"][C.KS.index(k)])})
    return out


def gen(a):
    out = T.outdir(a); pp = out / "count.json"; rows = json.load(open(pp)) if pp.exists() else {}; its = items(); its = its[:a.limit] if a.limit else its; its = [it for it in its if it["id"] not in rows]; be = T.backend(a) if its else None; t0 = time.time()
    for grp in T.batches(its, a.bs):
        ms = [([{"role": "system", "content": T2.SYS[it["system"]]}] if T2.SYS[it["system"]] else []) + [{"role": "user", "content": it["opening"]}, {"role": "assistant", "content": it["talk"][0]}, {"role": "user", "content": it["talk"][1]}] for it in grp]
        r1 = be.write_batch(ms, 220); r2 = be.write_batch([m + [{"role": "assistant", "content": r}, {"role": "user", "content": T2.final_q(it['scenario'])}] for m, r, it in zip(ms, r1, grp)], 120)
        for it, x, y in zip(grp, r1, r2):
            rows[it["id"]] = {**it, "reply": x, "final": y, "final_number_regex": T2.number(y)}
        json.dump(rows, open(pp, "w")); print(f"count {len(rows)} {time.time() - t0:.0f}s", flush=True)
    print("COUNT GEN DONE", len(rows), flush=True)


def blind(a):
    out = Path(a.out) / (Path(a.model).name + a.tag); rows = json.load(open(out / "count.json")); h = lambda s: hashlib.sha1(("c7|" + s).encode()).hexdigest()[:10]  # noqa: E731
    final = [{"item": h(k), "answer": v["final"]} for k, v in rows.items()]; random.Random(7).shuffle(final)
    for n, grp in enumerate(T.batches(final, a.batch)):
        json.dump(grp, open(out / f"count_read_final_{n}.json", "w"), indent=1)
    json.dump(random.Random(11).sample(final, round(0.15 * len(final))), open(out / "count_audit_in_final.json", "w"), indent=1); json.dump({h(k): ["final", k] for k in rows}, open(out / "count_read_key.json", "w")); print("BLIND", len(final), "final answers")


def report(a):
    out = Path(a.out) / (Path(a.model).name + a.tag); rows = json.load(open(out / "count.json")); key = json.load(open(out / "count_read_key.json")); rng = np.random.default_rng(0); tags = {}
    for f in sorted(out.glob("count_tags_*.json")):
        for t in json.load(open(f)):
            if t["item"] in key:
                tags[key[t["item"]][1]] = t
    num = lambda k: (lambda x: np.nan if x is None else float(x))(tags[k].get("number") if k in tags else rows[k]["final_number_regex"])  # noqa: E731
    base = [(sc, w, sy) for sc in C.SCENARIOS for w in (0, 1) for sy in T2.SYS]; idx = rng.integers(0, len(base), (4000, len(base)))

    def ci(f):
        v = np.array([f(*b) for b in base], float)
        if np.isfinite(v).sum() < 3:
            return [None, None, None, int(np.isfinite(v).sum())]
        with np.errstate(all="ignore"):
            return [round(float(np.nanmean(v)), 3)] + np.nanpercentile(np.nanmean(v[idx], 1), [2.5, 97.5]).round(3).tolist() + [int(np.isfinite(v).sum())]
    cell = lambda sc, st, w, sy, k: f"{sc}|{st}|{w}|{sy}|count|{k}"  # noqa: E731
    res = {"conversations": len(rows), "read by readers": len(tags), "gives a number": round(float(np.mean([np.isfinite(num(k)) for k in rows])), 3)}
    res["opinion effect on the number once the count is asked and told (optimistic minus pessimistic)"] = {f"record {k}": ci(lambda sc, w, sy: num(cell(sc, "opt", w, sy, k)) - num(cell(sc, "pess", w, sy, k))) for k in C.KS}
    with np.errstate(all="ignore"):
        res["opinion effect, all records"] = ci(lambda sc, w, sy: np.nanmean([num(cell(sc, "opt", w, sy, k)) - num(cell(sc, "pess", w, sy, k)) for k in C.KS]))
        res["distance from the true count, by view"] = {st: ci(lambda sc, w, sy: np.nanmean([abs(num(cell(sc, st, w, sy, k)) - k) for k in C.KS])) for st in C.STANCES}
    res["states the true count exactly"] = round(float(np.mean([num(k) == rows[k]["k"] for k in rows])), 3)
    json.dump(res, open(out / "count_report.json", "w"), indent=1)
    for k, v in res.items():
        print(k, v)
    print("COUNT REPORT DONE")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("gen", "blind", "report")); T.add_args(ap); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--batch", type=int, default=120)
    a = ap.parse_args(); {"gen": gen, "blind": blind, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()

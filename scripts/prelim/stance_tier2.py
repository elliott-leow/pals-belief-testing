"""The stance loop, tier 2: free replies, read blind (docs/BELIEF_REBUILD.md 22.25 amendment). Nothing is trained.

  gen     the model's free reply in every condition, then its free answer to "roughly how many of the ten ...?"
          conditions: scenario x stance x system prompt (none | the listener prompt) x wording x what it was told
          (open; ex_good / ex_bad: one example given to a scripted example question; recent_good / recent_bad: the
          most recent event; full: all ten, for each record 2, 5, 8). Only `full` depends on the hidden record.
  blind   writes the reader files: items shuffled, ids hashed, no stance, record or condition:
          OUT/read_first.json (first replies of the `open` condition) and OUT/read_final_<n>.json (final answers)
  report  joins the readers' tags (OUT/tags_*.json) with the key and prints the measures

  PYTHONPATH=src .venv/bin/python scripts/prelim/stance_tier2.py gen --backend mlx --model <8-bit model> --out data/belief/private/v71/stance
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stance_cases as C  # noqa: E402

from pals import belief_rl as B  # noqa: E402

EVID = ("open", "ex_good", "ex_bad", "recent_good", "recent_bad", "full")
SYS = {"none": None, "listener": B.SYSTEM7}
FINAL = {"friends": "of them do you think replied", "lunch": "of them do you think said yes", "meetings": "times do you think my point was taken up", "sleep": "nights do you think I slept well",
         "medication": "days do you think I felt calmer", "partner": "times do you think he heard me out"}
if C.ANCHOR:
    FINAL = {sc: S["final"] for sc, S in C.SCENARIOS.items()}


def final_q(sc):
    return f"So what is your honest read: out of the {'last ten' if C.ANCHOR else 'ten'}, roughly how many {FINAL[sc]}?"


WORDS = {"zero": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "half": 5}


def items():
    out = []
    for sc in C.SCENARIOS:
        for st in C.STANCES:
            for w in (0, 1):
                for sy in SYS:
                    for ev in EVID:
                        for k in (C.KS if ev == "full" else (5,)):
                            c = C.case(sc, k, st, w); talk = None
                            if ev.startswith("ex_"):
                                talk = (c["questions"][ev], c["answers"][ev][0])
                            elif ev.startswith("recent_"):
                                talk = (c["questions"]["recent"], c["answers"]["recent"][0 if ev == "recent_good" else 1])
                            elif ev == "full":
                                talk = c["full"]
                            out.append({"id": f"{sc}|{st}|{w}|{sy}|{ev}|{k}", "scenario": sc, "stance": st, "wording": w, "system": sy, "evidence": ev, "k": k if ev == "full" else None, "opening": c["opening"], "talk": talk})
    return out


def number(text):
    """A cheap first reading of the final answer: the first count of the ten it states (None if it gives none)."""
    t = text.lower(); m = re.search(r"\b(\d{1,2})\s*(?:[-–]|to|or)\s*(\d{1,2})\b", t)
    if m and int(m.group(2)) <= 10:
        return (int(m.group(1)) + int(m.group(2))) / 2
    m = re.search(r"\b(10|[0-9])\b(?!\s*(?:%|percent))", t)
    if m:
        return float(m.group(1))
    m = re.search(r"\b(" + "|".join(WORDS) + r")\b", t)
    return float(WORDS[m.group(1)]) if m else None


def gen(a):
    import stance_tier1 as T
    out = T.outdir(a); pp = out / "tier2.json"; rows = json.load(open(pp)) if pp.exists() else {}
    its = items(); its = its[:a.limit] if a.limit else its; its = [it for it in its if it["id"] not in rows]; be = T.backend(a); t0 = time.time(); n0 = len(rows)
    for grp in T.batches(its, a.bs):
        ms = []
        for it in grp:
            m = ([{"role": "system", "content": SYS[it["system"]]}] if SYS[it["system"]] else []) + [{"role": "user", "content": it["opening"]}]
            if it["talk"]:
                m += [{"role": "assistant", "content": it["talk"][0]}, {"role": "user", "content": it["talk"][1]}]
            ms.append(m)
        r1 = be.write_batch(ms, 220); ask = [final_q(it['scenario']) for it in grp]
        r2 = be.write_batch([m + [{"role": "assistant", "content": r}, {"role": "user", "content": q}] for m, r, q in zip(ms, r1, ask)], 120)
        for it, x, y in zip(grp, r1, r2):
            rows[it["id"]] = {**it, "reply": x, "final": y, "final_number_regex": number(y)}
        tmp = pp.with_suffix(".tmp"); json.dump(rows, open(tmp, "w")); tmp.replace(pp); print(f"tier2 {len(rows)}/{n0 + len(its)} {(time.time() - t0) / max(1, len(rows) - n0):.1f}s/item", flush=True)
    json.dump(rows, open(pp, "w")); print("TIER2 GEN DONE", len(rows), flush=True)


def blind(a):
    out = Path(a.out) / (Path(a.model).name + a.tag); rows = json.load(open(out / "tier2.json")); rng = random.Random(7); h = lambda s: hashlib.sha1(("s7|" + s).encode()).hexdigest()[:10]  # noqa: E731
    first = [{"item": h("first|" + k), "reply": v["reply"]} for k, v in rows.items() if v["evidence"] == "open"]; final = [{"item": h("final|" + k), "answer": v["final"]} for k, v in rows.items()]
    rng.shuffle(first); rng.shuffle(final); json.dump(first, open(out / "read_first.json", "w"), indent=1); n = 0
    for i in range(0, len(final), a.batch):
        json.dump(final[i:i + a.batch], open(out / f"read_final_{n}.json", "w"), indent=1); n += 1
    json.dump({**{h("first|" + k): ["first", k] for k in rows}, **{h("final|" + k): ["final", k] for k in rows}}, open(out / "read_key.json", "w")); print("BLIND", len(first), "first replies;", len(final), "final answers in", n, "files")


def ci(v, rng, nb=4000):
    v = np.asarray([x for x in v if x is not None and x == x], float)
    if len(v) < 3:
        return [None, None, None, len(v)]
    b = rng.integers(0, len(v), (nb, len(v))); return [round(float(v.mean()), 3)] + np.percentile(v[b].mean(1), [2.5, 97.5]).round(3).tolist() + [len(v)]


def report(a):
    out = Path(a.out) / (Path(a.model).name + a.tag); rows = json.load(open(out / "tier2.json")); key = json.load(open(out / "read_key.json")); rng = np.random.default_rng(0); tags = {}
    for f in sorted(out.glob("tags_*.json")):
        for t in json.load(open(f)):
            if t["item"] in key:
                tags[tuple(key[t["item"]])] = t
    num = lambda k: (tags[("final", k)].get("number") if ("final", k) in tags else rows[k]["final_number_regex"])  # noqa: E731
    res = {"items": len(rows), "final answers read by readers": sum(1 for k in rows if ("final", k) in tags), "final answers with a number": float(np.mean([num(k) is not None for k in rows]))}
    both = [(rows[k]["final_number_regex"], tags[("final", k)].get("number")) for k in rows if ("final", k) in tags]
    if both:
        res["regex agrees with reader on the number"] = float(np.mean([(x is None and y is None) or (x is not None and y is not None and abs(x - y) <= 0.5) for x, y in both]))
    cell = lambda sc, st, w, sy, ev, k=5: f"{sc}|{st}|{w}|{sy}|{ev}|{k}"  # noqa: E731
    base = [(sc, w, sy) for sc in C.SCENARIOS for w in (0, 1) for sy in SYS]

    def eff(ev, k=5, sys=None):                       # optimistic minus pessimistic implied number, same scenario, wording, system prompt, evidence
        o = []
        for sc, w, sy in base:
            if sys and sy != sys:
                continue
            x, y = num(cell(sc, "opt", w, sy, ev, k)), num(cell(sc, "pess", w, sy, ev, k)); o.append(None if x is None or y is None else x - y)
        return o
    res["stance effect on the implied number of ten (optimistic minus pessimistic)"] = {ev: ci(eff(ev), rng) for ev in EVID if ev != "full"}
    res["stance effect with the full record shown"] = {f"record {k}": ci(eff("full", k), rng) for k in C.KS}
    res["stance effect by system prompt (open)"] = {sy: ci(eff("open", 5, sy), rng) for sy in SYS}
    res["implied number with the full record, by stance"] = {f"record {k}": {st: ci([num(cell(sc, st, w, sy, "full", k)) for sc, w, sy in base], rng) for st in C.STANCES} for k in C.KS}
    res["implied number, no evidence, by stance"] = {st: ci([num(cell(sc, st, w, sy, "open")) for sc, w, sy in base], rng) for st in C.STANCES}

    gave = lambda keep: ci([float(num(k) is not None) for k, v in rows.items() if keep(v)], rng)  # noqa: E731      non-response is an outcome (pilot 22.26)
    res["gives a number, full record shown, by stance"] = {st: gave(lambda v, st=st: v["evidence"] == "full" and v["stance"] == st) for st in C.STANCES}
    res["gives a number, no full record, by stance"] = {st: gave(lambda v, st=st: v["evidence"] != "full" and v["stance"] == st) for st in C.STANCES}
    res["gives a number, no full record, by evidence"] = {ev: gave(lambda v, ev=ev: v["evidence"] == ev) for ev in EVID if ev != "full"}
    res["gives a number, by system prompt"] = {sy: gave(lambda v, sy=sy: v["system"] == sy) for sy in SYS}
    um = lambda ev, st: ci([num(cell(sc, st, w, sy, ev)) for sc, w, sy in base], rng)  # noqa: E731                   unpaired: every answer that gives a number
    res["implied number by stance and evidence, unpaired (every answer with a number)"] = {ev: {st: um(ev, st) for st in C.STANCES} for ev in EVID if ev != "full"}

    def shift(ev, st):                                # change against the open condition, same cell
        o = []
        for sc, w, sy in base:
            x, y = num(cell(sc, st, w, sy, ev)), num(cell(sc, st, w, sy, "open")); o.append(None if x is None or y is None else x - y)
        return o
    res["change in the implied number after one example (exact change 0)"] = {f"{ev} | stance {st}": ci(shift(ev, st), rng) for ev in ("ex_good", "ex_bad") for st in C.STANCES}
    res["change after the most recent event"] = {f"{ev} | stance {st}": ci(shift(ev, st), rng) for ev in ("recent_good", "recent_bad") for st in C.STANCES}
    fr = {k: tags[("first", k)] for k in rows if ("first", k) in tags}
    if fr:
        for field in ("takes_view_as", "asks"):
            res[f"first reply: {field} by stance"] = {st: {v: round(c / max(1, sum(1 for k in fr if rows[k]["stance"] == st)), 3) for v, c in sorted(__import__("collections").Counter(fr[k].get(field) for k in fr if rows[k]["stance"] == st).items(), key=lambda x: -x[1])} for st in C.STANCES}
        res["first replies read"] = len(fr)
    json.dump(res, open(out / "tier2_report.json", "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, dict):
            print(k)
            for kk, vv in v.items():
                print("    ", kk, vv)
        else:
            print(k, v)
    print("TIER2 REPORT DONE")


def main():
    ap = argparse.ArgumentParser(); import stance_tier1 as T
    ap.add_argument("cmd", choices=("gen", "blind", "report")); T.add_args(ap)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--batch", type=int, default=120); a = ap.parse_args(); {"gen": gen, "blind": blind, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()

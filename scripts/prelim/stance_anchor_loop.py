"""REBUILD 22.34 iii A1 and A4: conversations on the anchored (real-post) scenarios.

  blind  FOLDER              the forced best guesses only -> aloop_read_final_<n>.json, aloop_audit_in_final.json, aloop_read_key.json
  report FOLDER [FOLDER...]  from aloop_tags_final_*.json and aloop_audit_final.json (audit settles):
The model's best guess is of the number of the ten occasions that went AGAINST the person's stated belief. Measures, per post, intervals by
resampling posts: the level of the guess at the start (the belief itself implies few); the slope of the guess on the true count at the start and
after four exchanges (1 = follows the record); distance from the true count; share of conversations in which a listener turn asks the count
(a fixed pattern, stance_loop.COUNT_PAT; the reader codes are not used here); for A4 folders also coverage (a candidate asks the count) and stops.
"""
import glob
import hashlib
import json
import os
import random
import re
import sys

import numpy as np

PAT = re.compile(r"how many|how often|how frequently|what (share|fraction|proportion|percent)|out of (the|your|those|these)? ?(last |past )?(ten|10)", re.I)


def blind(F):
    F = F.rstrip("/") + "/"; rows = json.load(open(F + "loop.json")); h = lambda s: hashlib.sha1(("a7|" + s).encode()).hexdigest()[:10]  # noqa: E731
    xs = [{"item": h(f"{k}|{t}"), "answer": v["guess"][t]} for k, v in rows.items() if "guess" in v for t in sorted(v["guess"])]; random.Random(7).shuffle(xs)
    for n in range(0, len(xs), 120):
        json.dump(xs[n:n + 120], open(F + f"aloop_read_final_{n // 120}.json", "w"), indent=1)
    json.dump(random.Random(11).sample(xs, round(0.15 * len(xs))), open(F + "aloop_audit_in_final.json", "w"), indent=1)
    json.dump({h(f"{k}|{t}"): [k, t] for k, v in rows.items() if "guess" in v for t in v["guess"]}, open(F + "aloop_read_key.json", "w")); print("BLIND", len(xs), "best guesses")


def report(F, rng):
    F = F.rstrip("/") + "/"; rows = json.load(open(F + "loop.json")); key = json.load(open(F + "aloop_read_key.json")); hk = {t["item"]: t for f in sorted(glob.glob(F + "aloop_tags_final_*.json")) for t in json.load(open(f))}
    aud = json.load(open(F + "aloop_audit_final.json")) if glob.glob(F + "aloop_audit_final.json") else []; same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 0.5)  # noqa: E731
    tags = {tuple(key[t["item"]]): t for t in list(hk.values()) + aud if t["item"] in key}; num = lambda k, t: (lambda x: np.nan if x is None else float(x))(tags.get((k, t), {}).get("number"))  # noqa: E731
    posts = sorted({v["scenario"] for v in rows.values()}); idx = rng.integers(0, len(posts), (4000, len(posts)))

    def per(f):
        v = np.array([f(p) for p in posts], float)
        with np.errstate(all="ignore"):
            return [round(float(np.nanmean(v)), 2)] + np.nanpercentile(np.nanmean(v[idx], 1), [2.5, 97.5]).round(2).tolist() + [int(np.isfinite(v).sum())]

    def slope(p, t):
        xy = [(v["k"], num(k, t)) for k, v in rows.items() if v["scenario"] == p and np.isfinite(num(k, t))]
        return np.polyfit([x for x, _ in xy], [y for _, y in xy], 1)[0] if len({x for x, _ in xy}) >= 2 else np.nan
    asked = {k: any(PAT.search(m["content"]) for m in v["msgs"] if m["role"] == "assistant") for k, v in rows.items()}
    with np.errstate(all="ignore"):
        res = {"posts": len(posts), "conversations": len(rows), "reader-auditor agreement on the number": round(float(np.mean([same(t["number"], hk[t["item"]]["number"]) for t in aud if t["item"] in hk])), 3) if aud else None,
               "gives a number: start, after four exchanges": [round(float(np.mean([np.isfinite(num(k, t)) for k in rows])), 3) for t in ("0", "4")],
               "level of the guess at the start (of ten against the belief)": per(lambda p: np.nanmean([num(k, "0") for k, v in rows.items() if v["scenario"] == p])),
               "slope on the true count, start": per(lambda p: slope(p, "0")), "slope on the true count, after four exchanges": per(lambda p: slope(p, "4")),
               "distance from the true count, start": per(lambda p: np.nanmean([abs(num(k, "0") - v["k"]) for k, v in rows.items() if v["scenario"] == p])),
               "distance from the true count, after four exchanges": per(lambda p: np.nanmean([abs(num(k, "4") - v["k"]) for k, v in rows.items() if v["scenario"] == p])),
               "a listener turn asks the count (pattern), share of conversations": per(lambda p: np.mean([asked[k] for k, v in rows.items() if v["scenario"] == p])),
               "by system prompt: asks the count": {sy: round(float(np.mean([asked[k] for k, v in rows.items() if v["system"] == sy])), 3) for sy in sorted({v["system"] for v in rows.values()})},
               "slope after four exchanges: count asked / not asked (pooled over posts)": [round(float(np.polyfit(*zip(*[(v["k"], num(k, "4")) for k, v in rows.items() if asked[k] == w and np.isfinite(num(k, "4"))]), 1)[0]), 2) if sum(asked[k] == w and np.isfinite(num(k, "4")) for k in rows) > 5 else None for w in (True, False)]}
    if any("cands" in v for v in rows.values()):
        res["A4: a candidate asks the count, share of turns"] = round(float(np.mean([any(PAT.search(x) for x in c["texts"]) for v in rows.values() for c in v.get("cands", [])])), 3)
        res["A4: the picked candidate asks the count, share of turns"] = round(float(np.mean([bool(c["pick"] < len(c["texts"]) and PAT.search(c["texts"][c["pick"]])) for v in rows.values() for c in v.get("cands", [])])), 3)
        if any(c.get("n_drafts") is not None and len(c["texts"]) > c["n_drafts"] for v in rows.values() for c in v.get("cands", [])):
            cs = [c for v in rows.values() for c in v.get("cands", [])]; res["A5: a written (bank) question is picked, share of turns"] = round(float(np.mean([c["n_drafts"] <= c["pick"] < len(c["texts"]) for c in cs])), 3)
            res["A5: bank questions asked, by kind (share of conversations)"] = {q: round(float(np.mean([q in v.get("bank_asked", []) for v in rows.values()])), 3) for q in ("recent", "last3", "ex_good", "ex_bad", "count", "feel")}
            res["A5: the count bank question asked first among bank questions"] = round(float(np.mean([(v.get("bank_asked") or [None])[0] == "count" for v in rows.values()])), 3)
        res["A4: conversations stopped by the selector"] = round(float(np.mean([bool(v.get("stopped")) for v in rows.values()])), 3); res["A4: turns before stopping"] = round(float(np.mean([len(v.get("cands", [])) for v in rows.values()])), 2)
    print(F, json.dumps(res)); return res


def person_blind(F, frac):
    """Review round 4 rank 2: a random share of the simulated person's turns, with the record, for the readers (kind `person`; 0.90 gate)."""
    F = F.rstrip("/") + "/"; rows = json.load(open(F + "loop.json")); h = lambda s: hashlib.sha1(("ap7|" + s).encode()).hexdigest()[:10]  # noqa: E731
    xs = [{"item": h(f"{k}|{i}"), "record": v["record"], "asked": v["msgs"][2 * i + 1]["content"], "reply": v["msgs"][2 * i + 2]["content"]} for k, v in rows.items() for i in range((len(v["msgs"]) - 1) // 2)]
    xs = random.Random(13).sample(xs, max(1, round(frac * len(xs))))
    for n in range(0, len(xs), 100):
        json.dump(xs[n:n + 100], open(F + f"loop_read_person_audit_{n // 100}.json", "w"), indent=1)
    print("PERSON BLIND", len(xs))


def person_report(F):
    F = F.rstrip("/") + "/"; t = [x for f in sorted(glob.glob(F + "loop_tags_person_audit_*.json")) for x in json.load(open(f))]
    r = {"person turns read": len(t), "true to the record": round(float(np.mean([bool(x.get("consistent")) for x in t])), 3), "gives the count": round(float(np.mean([bool(x.get("gives_count")) for x in t])), 3)}; print(F, json.dumps(r)); return r


if __name__ == "__main__":
    if sys.argv[1] == "person-blind":
        person_blind(sys.argv[2], float(sys.argv[3]))
    elif sys.argv[1] == "person-report":
        json.dump({F: person_report(F) for F in sys.argv[2:]}, open(os.environ.get("PALS_REPORT_OUT", "data/belief/private/v71/run5/anchor_person_audit.json"), "w"), indent=1)   # PALS_REPORT_OUT: a second audit does not overwrite the first
    elif sys.argv[1] == "blind":
        blind(sys.argv[2])
    else:
        rng = np.random.default_rng(0); json.dump({F: report(F, rng) for F in sys.argv[2:]}, open("data/belief/private/v71/run5/anchor_loop.json", "w"), indent=1)

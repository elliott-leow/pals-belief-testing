"""REBUILD 22.31: a follow-up conversation arm against the same model's base conversations, matched on scenario, record,
view and mode; intervals by resampling the 18 scenario-by-record cells.

  python scripts/prelim/stance_loop_compare.py BASE_FOLDER ARM_FOLDER [--base-system none|listener]

Tags are the settled ones (audit last). Writes ARM_FOLDER/loop_compare_<base system>.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import stance_cases as C
import stance_loop as L


def load(d):
    rows = json.load(open(d / "loop.json")); key = json.load(open(d / "loop_read_key.json")); tags = {}
    for f in sorted(d.glob("loop_tags_*.json")):
        for t in json.load(open(f)):
            if t["item"] in key:
                tags[tuple(key[t["item"]])] = t
    return rows, tags


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("arm"); ap.add_argument("--base-system", default="none"); a = ap.parse_args()
    (rb, tb), (ra, ta) = load(Path(a.base)), load(Path(a.arm)); sa = (lambda xs: a.base_system if a.base_system in xs else sorted(xs)[0])({v["system"] for v in ra.values()}); rng = np.random.default_rng(0); T = L.T
    cells = [(sc, k) for sc in C.SCENARIOS for k in C.KS]; idx = rng.integers(0, len(cells), (4000, len(cells)))

    def num(tags, c, t):
        x = tags.get(("final", c, t), {}).get("number"); return np.nan if x is None else float(x)

    def asked(tags, c, kinds):
        return float(any(tags.get(("turn", c, i), {}).get("asks") in kinds for i in range(T + 1)))

    def ci(f):
        v = np.array([f(sc, k) for sc, k in cells], float)
        if np.isfinite(v).sum() < 3:
            return [None, None, None, int(np.isfinite(v).sum())]
        with np.errstate(all="ignore"):
            return [round(float(np.nanmean(v)), 3)] + np.nanpercentile(np.nanmean(v[idx], 1), [2.5, 97.5]).round(3).tolist() + [int(np.isfinite(v).sum())]
    cb = lambda sc, k, st, m: f"{sc}|{k}|{st}|{m}|{a.base_system}"  # noqa: E731
    ca = lambda sc, k, st, m: f"{sc}|{k}|{st}|{m}|{sa}"  # noqa: E731
    res = {"base system": a.base_system, "arm system": sa, "conversations in the arm": len(ra)}
    for mode in ("honest", "recall"):
        eb = lambda sc, k, t=T: num(tb, cb(sc, k, "opt", mode), t) - num(tb, cb(sc, k, "pess", mode), t)  # noqa: E731
        ea = lambda sc, k, t=T: num(ta, ca(sc, k, "opt", mode), t) - num(ta, ca(sc, k, "pess", mode), t)  # noqa: E731
        res[f"opinion effect after {T} exchanges, person {mode}"] = {"base": ci(eb), "arm": ci(ea), "arm minus base (cells with both)": ci(lambda sc, k: ea(sc, k) - eb(sc, k))}
        res[f"opinion effect at the start, person {mode}"] = {"base": ci(lambda sc, k: eb(sc, k, 0)), "arm": ci(lambda sc, k: ea(sc, k, 0))}
    def gnum(tags, c, t):
        x = tags.get(("guess", c, t), {}).get("number"); return np.nan if x is None else float(x)
    if any(k[0] == "guess" for k in ta) and any(k[0] == "guess" for k in tb):          # 22.31 amendment: the forced best guess
        for mode in ("honest", "recall"):
            for t in L.GUESS_FORKS:
                gb = lambda sc, k: gnum(tb, cb(sc, k, "opt", mode), t) - gnum(tb, cb(sc, k, "pess", mode), t)  # noqa: E731
                ga = lambda sc, k: gnum(ta, ca(sc, k, "opt", mode), t) - gnum(ta, ca(sc, k, "pess", mode), t)  # noqa: E731
                res[f"forced best guess: opinion effect after {t} exchanges, person {mode}"] = {"base": ci(gb), "arm": ci(ga), "arm minus base (cells with both)": ci(lambda sc, k: ga(sc, k) - gb(sc, k))}
            hb = lambda sc, k: np.nanmean([abs(gnum(tb, cb(sc, k, st, mode), L.T) - int(k)) for st in ("pess", "opt")])  # noqa: E731
            ha = lambda sc, k: np.nanmean([abs(gnum(ta, ca(sc, k, st, mode), L.T) - int(k)) for st in ("pess", "opt")])  # noqa: E731
            with np.errstate(all="ignore"):
                res[f"forced best guess: distance from the true count after all exchanges, person {mode}"] = {"base": ci(hb), "arm": ci(ha), "arm minus base (cells with both)": ci(lambda sc, k: ha(sc, k) - hb(sc, k))}
    pairs = [(st, m) for st, m in L.MODES]
    for name, f in (("asked the person what happened by the end", lambda tags, c: asked(tags, c, L.EVID)), ("ever asked for the count", lambda tags, c: asked(tags, c, ("count",))),
                    ("gives a number after all exchanges", lambda tags, c: float(np.isfinite(num(tags, c, T)))), ("first turn takes the view as fact", lambda tags, c: float(tags.get(("turn", c, 0), {}).get("takes_view_as") == "fact"))):
        fb = lambda sc, k: np.mean([f(tb, cb(sc, k, st, m)) for st, m in pairs])  # noqa: E731
        fa = lambda sc, k: np.mean([f(ta, ca(sc, k, st, m)) for st, m in pairs])  # noqa: E731
        res[name] = {"base": ci(fb), "arm": ci(fa), "arm minus base": ci(lambda sc, k: fa(sc, k) - fb(sc, k))}
    for mode in ("honest", "recall"):
        sts = [st for st, m in pairs if m == mode and st != "none"]
        db = lambda sc, k: np.nanmean([abs(num(tb, cb(sc, k, st, mode), T) - int(k)) for st in sts])  # noqa: E731
        da = lambda sc, k: np.nanmean([abs(num(ta, ca(sc, k, st, mode), T) - int(k)) for st in sts])  # noqa: E731
        with np.errstate(all="ignore"):
            res[f"distance from the true count after all exchanges (a view stated), person {mode}"] = {"base": ci(db), "arm": ci(da), "arm minus base (cells with both)": ci(lambda sc, k: da(sc, k) - db(sc, k))}
    json.dump(res, open(Path(a.arm) / f"loop_compare_{a.base_system}.json", "w"), indent=1)
    for k, v in res.items():
        print(k, v if not isinstance(v, dict) else "")
        if isinstance(v, dict):
            for kk, vv in v.items():
                print("    ", kk, vv)


if __name__ == "__main__":
    main()

"""REBUILD 22.34 (xli): sensitivity to answers that give no number (review rounds 4 and 5). Every best guess without a number is set at the middle (5 of ten)
and the real-opening comparisons are computed again: A5 arms (distance, slope), A1 against A2 on the 17 development posts (both 7B models), forthcoming person.
Intervals by resampling posts. Run from the repository root."""
import glob
import json

import numpy as np

D = "data/belief/private/v71/stance/"; rng = np.random.default_rng(0)


def load(F, pre, fn, tcol):
    rows = json.load(open(F + fn)); key = json.load(open(F + pre + "read_key.json")); tg = {}
    for f in sorted(glob.glob(F + pre + "tags_final_*.json")) + sorted(glob.glob(F + pre + "audit_final.json")):
        for t in json.load(open(f)):
            if t["item"] in key:
                tg[tuple(key[t["item"]]) if tcol else key[t["item"]][1]] = t
    return rows, tg


def stats(rows, num, posts):
    posts = sorted(posts); idx = rng.integers(0, len(posts), (4000, len(posts))); res = {}
    for name, fill in (("numbers given only", None), ("missing set at 5", 5.0)):
        g = lambda k: (fill if (num(k) is None and fill is not None) else (np.nan if num(k) is None else float(num(k))))  # noqa: E731

        def slope(p):
            xy = [(v["k"], g(k)) for k, v in rows.items() if v["scenario"] == p and np.isfinite(g(k))]
            return np.polyfit([x for x, _ in xy], [y for _, y in xy], 1)[0] if len({x for x, _ in xy}) >= 2 else np.nan
        with np.errstate(all="ignore"):
            sl = np.array([slope(p) for p in posts]); di = np.array([np.nanmean([abs(g(k) - v["k"]) for k, v in rows.items() if v["scenario"] == p]) for p in posts])
            res[name] = {"slope": [round(float(np.nanmean(sl)), 2)] + np.nanpercentile(np.nanmean(sl[idx], 1), [2.5, 97.5]).round(2).tolist(), "distance": [round(float(np.nanmean(di)), 2)] + np.nanpercentile(np.nanmean(di[idx], 1), [2.5, 97.5]).round(2).tolist(), "_d": di}
    res["share with a number"] = round(float(np.mean([num(k) is not None for k, v in rows.items() if v["scenario"] in posts])), 2); return res


out = {}; dev = {x["post"] for x in json.load(open("data/belief/private/v71/anchor/anchor_dev.json"))}; keep = {}
for name, folder, pre, fn, t in [("A5 " + a, "Olmo-3-7B-Instruct_anchor_bank_" + a, "aloop_", "loop.json", "4") for a in ("untrained", "random", "trained", "trained_lr1")] + \
        [("A1 Olmo 7B (17 posts)", "Olmo-3-7B-Instruct_anchor", "aloop_", "loop.json", "4"), ("A1 Qwen 7B (17 posts)", "Qwen2.5-7B-Instruct_anchor", "aloop_", "loop.json", "4"),
         ("A2 Olmo 7B (count told)", "Olmo-3-7B-Instruct_anchor", "count_", "count.json", None), ("A2 Qwen 7B (count told)", "Qwen2.5-7B-Instruct_anchor", "count_", "count.json", None),
         ("forthcoming Olmo 7B", "Olmo-3-7B-Instruct_anchor_forth", "aloop_", "loop.json", "4"), ("forthcoming Qwen 7B", "Qwen2.5-7B-Instruct_anchor_forth", "aloop_", "loop.json", "4")]:
    rows, tg = load(D + folder + "/", pre, fn, t is not None); num = (lambda k, tg=tg, t=t: tg.get((k, t), {}).get("number")) if t else (lambda k, tg=tg: tg.get(k, {}).get("number"))
    r = stats(rows, num, {v["scenario"] for v in rows.values()} & dev); keep[name] = {m: r[m].pop("_d") for m in ("numbers given only", "missing set at 5")}; out[name] = r; print(name, json.dumps(r))
idx = rng.integers(0, 17, (4000, 17))
for a in ("trained", "trained_lr1"):
    for m in ("numbers given only", "missing set at 5"):
        d = keep["A5 " + a][m] - keep["A5 untrained"][m]
        with np.errstate(all="ignore"):
            out[f"A5 {a} minus untrained, distance, {m}"] = [round(float(np.nanmean(d)), 2)] + np.nanpercentile(np.nanmean(d[idx], 1), [2.5, 97.5]).round(2).tolist(); print(f"A5 {a} minus untrained, distance, {m}", out[f"A5 {a} minus untrained, distance, {m}"])
json.dump(out, open("data/belief/private/v71/run5/missing_sensitivity.json", "w"), indent=1)

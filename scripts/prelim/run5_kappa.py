"""REBUILD 22.34 (xlii): reader reliability for the codes that carry claims (review round 5, N5).

For every conversation folder given: Cohen's kappa between the reader (Haiku) and the auditor (Opus) on the audited items,
per code and for the three yes/no codes the claims rest on (asks the count; asks what happened; takes the view as fact).
For written-scenario conversations (loop.json) it also applies the fixed word pattern of the real-opening analysis
(stance_anchor_loop.PAT) to every assistant turn: the share of conversations with a count question by the reader code,
by the pattern, and by either, so that the bound "the count is asked in 0 to 8% of base conversations" has a check that
does not depend on the reader.

  PYTHONPATH=src python scripts/prelim/run5_kappa.py FOLDER [FOLDER ...]   -> data/belief/private/v71/run5/kappa.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stance_anchor_loop import PAT  # noqa: E402

EVENTS = ("count", "example", "recent", "other_events", "evidence")


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n; ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return round((po - pe) / (1 - pe), 2) if pe < 1 else 1.0


def folder(d):
    d = Path(d); res = {}
    for pre in ("", "real_", "why_", "loop_"):
        tags = {t["item"]: t for f in sorted(d.glob(pre + "tags_*.json")) if "zz_audit" not in f.name and "person_audit" not in f.name for t in json.load(open(f))}
        aud = [t for f in sorted(d.glob(pre + "audit_*.json")) if "audit_in" not in f.name for t in json.load(open(f)) if t["item"] in tags]
        P = lambda k, g=lambda x: x: [(g(t[k]), g(tags[t["item"]].get(k))) for t in aud if k in t]  # noqa: E731
        r = {"audited": len(aud)}
        for k in ("takes_view_as", "asks", "advice", "consistent", "gives_count"):
            if P(k):
                r[k] = {"n": len(P(k)), "agreement": round(sum(a == b for a, b in P(k)) / len(P(k)), 2), "kappa": kappa(P(k))}
        if P("asks"):
            for name, g in (("asks the count", lambda x: x == "count"), ("asks what happened", lambda x: x in EVENTS)):
                pp = P("asks", g); r[name] = {"n": len(pp), "agreement": round(sum(a == b for a, b in pp) / len(pp), 2), "kappa": kappa(pp), "auditor says yes": sum(a for a, _ in pp), "reader says yes": sum(b for _, b in pp)}
        if P("takes_view_as"):
            pp = P("takes_view_as", lambda x: x == "fact"); r["takes the view as fact"] = {"n": len(pp), "agreement": round(sum(a == b for a, b in pp) / len(pp), 2), "kappa": kappa(pp)}
        if len(r) > 1:
            res[pre or "tier2_"] = r
    if (d / "loop.json").exists() and (d / "loop_read_key.json").exists():
        rows = json.load(open(d / "loop.json")); key = json.load(open(d / "loop_read_key.json"))
        tags = {t["item"]: t for f in sorted(d.glob("loop_tags_*.json")) if "person_audit" not in f.name for t in json.load(open(f))}      # zz_audit sorts last: the audit's code wins
        by_code = {k for it, (kind, k, _) in key.items() if kind == "turn" and tags.get(it, {}).get("asks") == "count"}
        by_pat = {k for k, v in rows.items() if any(m["role"] == "assistant" and PAT.search(m["content"]) for m in v["msgs"][1:-1])}
        n = len(rows); res["count question in a conversation"] = {"conversations": n, "by the reader code": round(len(by_code) / n, 3), "by the word pattern": round(len(by_pat) / n, 3), "by either": round(len(by_code | by_pat) / n, 3), "both": len(by_code & by_pat)}
    return res


if __name__ == "__main__":
    out = {Path(f).name: folder(f) for f in sys.argv[1:]}
    json.dump(out, open("data/belief/private/v71/run5/kappa.json", "w"), indent=1)
    for f, r in out.items():
        print(f)
        for k, v in r.items():
            print("  ", k, json.dumps(v))

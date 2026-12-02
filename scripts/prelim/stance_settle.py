"""After the readers and the audit (REBUILD 22.30): agreement of the reader (Haiku) with the auditor (Opus) on the audited
15%, and the audit's codes written as `<prefix>tags_zz_audit.json` so that every report settles disagreements by the audit.

  python scripts/prelim/stance_settle.py data/belief/private/v71/stance/<model folder>

Tier 2 has no audit sample from its own `blind`; this script draws it (15%, seed 11) when called with --draw.
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--draw", action="store_true"); a = ap.parse_args(); d = Path(a.folder)
    if a.draw:
        if (d / "read_first.json").exists() and not (d / "audit_in_first.json").exists():
            r = random.Random(11); first = json.load(open(d / "read_first.json")); final = [x for f in sorted(d.glob("read_final_*.json")) for x in json.load(open(f))]
            json.dump(r.sample(first, round(0.15 * len(first))), open(d / "audit_in_first.json", "w"), indent=1); json.dump(r.sample(final, round(0.15 * len(final))), open(d / "audit_in_final.json", "w"), indent=1)
        return
    res = {}
    for pre in ("", "real_", "why_", "loop_", "count_"):
        tags = {t["item"]: t for f in sorted(d.glob(pre + "tags_*.json")) if "zz_audit" not in f.name for t in json.load(open(f))}
        aud = [t for f in sorted(d.glob(pre + "audit_*.json")) if "audit_in" not in f.name for t in json.load(open(f))]
        if not aud:
            continue
        agree = {}
        for t in aud:
            for k, v in t.items():
                if k != "item" and t["item"] in tags:
                    w = tags[t["item"]].get(k); same = (v is None and w is None) or (v is not None and w is not None and (abs(float(v) - float(w)) <= 0.5 if k == "number" else v == w))
                    agree.setdefault(k, []).append(same)
        res[pre or "tier2_"] = {"audited": len(aud), **{k: round(sum(x) / len(x), 3) for k, x in agree.items()}}
        json.dump(aud, open(d / (pre + "tags_zz_audit.json"), "w"))
    json.dump(res, open(d / "reader_agreement.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

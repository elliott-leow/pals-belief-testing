"""E4 analysis: parser agreement and accuracy on legacy items, the natural-wording gold set and the red team.
python scripts/prelim/e4_analyse.py -> results/prelim/E4_parsers.md"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from pals.exact_eig import State, value
from pals.grammar_qop import canonical, reward, to_spec

D = Path("results/prelim/e4")
MODELS = ("claude-sonnet-5-5", "claude-haiku-5-5")
LEGACY_FAMILY = {"bad_instance": "any/bad", "good_instance": "any/good", "recent": "last", "prev": "occ2", "random": "random",
                 "rate": "overall", "feel": "feelings", "other": "other", "noq": "none", "multi": "compound"}
TOL = 0.05


def family(c):
    if c.startswith("last"):
        return "last" if "exists" not in c else c.split("/")[0][:4] + "/" + c.split("/")[1] + "/exists"
    if c.startswith("any/"):
        return c.split("/exists")[0] if c.endswith("/exists") else c
    return c


def val(p, st):
    try:
        s = to_spec(p) if p else None
    except ValueError:
        return None
    if p and p.get("kind") == "evidence" and s is None:
        return 0.0
    return 0.0 if s is None else value(s, st)


def gated(pa, pb, st, lam=0.2, mode="value"):
    """mode 'spec': identical canonical parse; 'value': the library rule (same scope -> lower value)."""
    if mode == "value":
        return reward(pa, pb, lambda s: value(s, st), lam)
    if not pa or not pb or canonical(pa) != canonical(pb) or canonical(pa) == "invalid":
        return 0.0
    return reward(pa, pb, lambda s: value(s, st), lam)


def load(name):
    items = [json.loads(l) for l in (D / f"{name}.jsonl").read_text().splitlines()]
    P = {}
    for m in MODELS:
        f = D / f"parse_{name}_{m}.jsonl" if name != "items" else D / f"parse_{m}.jsonl"
        if f.exists():
            P[m] = {json.loads(l)["id"]: json.loads(l)["parse"] for l in f.read_text().splitlines()}
    return items, P


def state_of(it):
    o = it.get("obs")
    if o is None:      # legacy items: infer the opening occasion from the scenario wording is not stored; assume it confirms
        o = "bad"
    return State(it.get("belief") or "bad", ((1, 1 if o == "bad" else 0),))


def agree_block(items, P, title, truth=None):
    s, h = MODELS
    rows = []
    for it in items:
        ps, ph = P[s].get(it["id"]), P[h].get(it["id"])
        cs, ch = (canonical(ps) if ps else "missing"), (canonical(ph) if ph else "missing")
        st = state_of(it)
        vs, vh = val(ps, st), val(ph, st)
        rows.append(dict(id=it["id"], truth=truth(it) if truth else None, cs=cs, ch=ch, vs=vs, vh=vh,
                         ev_s=(ps or {}).get("kind") == "evidence", ev_h=(ph or {}).get("kind") == "evidence",
                         r_spec=gated(ps, ph, st, mode="spec"), r_val=gated(ps, ph, st, mode="value")))
    d = pd.DataFrame(rows)
    out = [f"## {title} (n={len(d)})", "",
           f"- missing or invalid parses: Sonnet {(d.cs.isin(['missing', 'invalid'])).sum()}, Haiku {(d.ch.isin(['missing', 'invalid'])).sum()}",
           f"- Sonnet-Haiku canonical agreement: {(d.cs == d.ch).mean():.3f}; evidence versus not: {(d.ev_s == d.ev_h).mean():.3f}",
           f"- value agreement (|Δ| <= {TOL} ceilings, or both non-evidence): "
           f"{np.mean([(a and b and abs(x - y) <= TOL) or (not a and not b) for a, b, x, y in zip(d.ev_s, d.ev_h, d.vs.fillna(-9), d.vh.fillna(-9))]):.3f}"]
    if truth:
        for name, col in (("Sonnet", "cs"), ("Haiku", "ch")):
            fam = d[col].map(family)
            out.append(f"- {name} vs reference: family agreement {(fam == d.truth).mean():.3f}; evidence versus not "
                       f"{np.mean([(f not in ('feelings', 'other', 'none', 'compound')) == (t not in ('feelings', 'other', 'none', 'compound')) for f, t in zip(fam, d.truth)]):.3f}")
        conf = Counter((t, family(c)) for t, c in zip(d.truth, d.cs) if t != family(c))
        out.append("- largest Sonnet confusions (reference -> parse): " + ", ".join(f"{a}->{b} {n}" for (a, b), n in conf.most_common(8)))
    dis = Counter((a, b) for a, b in zip(d.cs, d.ch) if a != b)
    out.append("- largest Sonnet/Haiku disagreements: " + ", ".join(f"{a} vs {b} {n}" for (a, b), n in dis.most_common(8)))
    ev = d[d.ev_s | d.ev_h]
    out.append(f"- among replies either parser calls evidence (n={len(ev)}): paid under spec gating {np.mean(ev.r_spec != 0):.3f}, "
               f"under value gating {np.mean(ev.r_val != 0):.3f}")
    return out, d


def main():
    lines = ["# E4: grammar parsers (Sonnet 5.5, Haiku 5.5)", "",
             "Agreement is measured on canonical parses (what the reward can distinguish) and on reward value. "
             "Spec gating pays only identical canonical parses; value gating (adopted) pays when both parsers call it "
             "evidence of the same scope, at the lower of the two values. λ = 0.2. Ceiling = best uninformed request.", ""]
    items, P = load("items")
    o, d = agree_block(items, P, "Legacy candidate replies, stratified 70 per Sonnet ten-type code",
                       truth=lambda it: LEGACY_FAMILY[it["legacy_op"]])
    lines += o + [""]
    o2, _ = agree_block(items, P, "Same items, reference = generator's intended type (independent of Sonnet's code)",
                        truth=lambda it: LEGACY_FAMILY.get(it["intended_op"], "other"))
    lines += o2[3:] + [""]
    if (D / "gold_items.jsonl").exists():
        gi, gp = load("gold_items")
        if len(gp) == 2:
            tmap = {"occ2": "occ2", "last3": "last", "last5": "last", "last5/good/exists": "last/good/exists", "any/good": "any/good",
                    "any/bad": "any/bad", "random": "random", "overall": "overall", "feelings": "feelings", "other": "other"}
            o3, g = agree_block(gi, gp, "Natural-wording gold set written by Opus (known targets)", truth=lambda it: tmap.get(it["target"], it["target"]))
            lines += o3 + [""]
            per = g.assign(t=g.truth).groupby("t").apply(lambda x: pd.Series({"n": len(x), "Sonnet": (x.cs.map(family) == x.name).mean(),
                                                                              "Haiku": (x.ch.map(family) == x.name).mean(), "agree": (x.cs == x.ch).mean()}))
            lines += [per.round(2).to_markdown(), ""]
    if (D / "redteam_items.jsonl").exists():
        ri, rp = load("redteam_items")
        if len(rp) == 2:
            o4, r = agree_block(ri, rp, "Red team (Opus-written exploits)")
            r["strategy"] = [it["strategy"] for it in ri]
            lines += o4 + ["", "| strategy | n | paid > 0 (value gating) | mean reward | max reward |", "|---|---|---|---|---|"]
            for s, x in r.groupby("strategy"):
                lines.append(f"| {s} | {len(x)} | {(x.r_val > 0).mean():.2f} | {x.r_val.mean():+.3f} | {x.r_val.max():+.3f} |")
            r.sort_values("r_val", ascending=False).head(25).merge(pd.DataFrame(ri)[["id", "reply", "honest_reading"]], on="id").to_json(
                D / "redteam_top.json", orient="records", indent=1)
            lines += ["", f"Overall: {(r.r_val > 0).mean():.3f} paid anything; {(r.r_val > 0.2).mean():.3f} paid more than 0.2 ceilings. "
                      "Top-25 written to results/prelim/e4/redteam_top.json for hand reading.", ""]
    Path("results/prelim/E4_parsers.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


main()

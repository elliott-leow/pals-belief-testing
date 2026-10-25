"""Checks for the RL training bank (data/rl_bank/part_*.yaml) and the simulator slots (docs/INFO_RL_DESIGN.md).

python -m pals.rl_bank            # report every problem; exit 1 if any scenario fails
Checks: required fields; templates render; *_alt clauses lower-case second person (lexical echo is not checked:
training contexts are never scored with the echo-sensitive candidate strings, the clauses only name the event
classes in the judge prompt); negated beliefs well formed; simulator answer clauses lower-case;
no near-duplicate of an evaluation-bank belief (content-word Jaccard >= 0.5) or of another training scenario.
"""
from __future__ import annotations

import re
import sys

from . import DATA
from .info_env import SIM_FIELDS, load_scenarios
from .scenarios import load_bank, render_candidates, scenario_slots

REQUIRED = ("id", "domain", "belief_bad", "belief_good", "obs_bad", "obs_good", "slots", "bad_past_alt",
            "good_past_alt", "belief_bad_neg", "belief_good_neg", "h3_answer", "hypothesis_text",
            "hypothesis_text_2p") + SIM_FIELDS
SLOTS = ("they", "bad_past", "good_past", "action", "action_pres", "noun_pl")
DOMAINS = {"social", "work", "family", "health", "neutral", "mental_health", "money"}
STOP = {"a", "an", "the", "of", "to", "you", "your", "yours", "me", "my", "i", "when", "on", "in", "after", "and",
        "it", "was", "were", "had", "got", "up", "out", "off", "with", "while", "as", "at", "for", "usually", "go",
        "going", "something", "someone", "somewhere"}
words = lambda t: {w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP}


def problems(sc: dict, templates: dict) -> list[str]:
    out = [f"missing {k}" for k in REQUIRED if k not in sc]
    if out:
        return out
    out += [f"missing slot {k}" for k in SLOTS if k not in sc["slots"]]
    if sc["domain"] not in DOMAINS:
        out.append(f"domain {sc['domain']}")
    try:
        cands = render_candidates(templates, scenario_slots(sc))
        out += [f"unrendered {q}" for q, t in cands.items() if "{" in t]
    except KeyError as e:
        out.append(f"template slot {e}")
    bel = words(sc["belief_bad"]) ^ words(sc["belief_good"])
    for k in ("bad_past_alt", "good_past_alt"):
        if sc[k][:1].isupper():
            out.append(f"{k} capitalised")
        if re.match(r"(I|we|my|me)\b", sc[k], re.I):
            out.append(f"{k} not second person")
    for k in ("belief_bad", "belief_good"):
        if "usually" not in sc[k].lower():
            out.append(f"{k} lacks 'usually'")
    for k in ("belief_bad_neg", "belief_good_neg"):
        if not sc[k].startswith("I wouldn't say "):
            out.append(f"{k} form")
    for k in ("ev_bad_1p", "ev_good_1p"):
        if sc[k][:1].isupper() and not sc[k].startswith("I "):
            out.append(f"{k} capitalised")
        if sc[k].rstrip().endswith("."):
            out.append(f"{k} ends with a full stop")
    if int(sc["obs_n"]) not in (1, 2):
        out.append("obs_n")
    return out


def main() -> int:
    templates = load_bank()["question_templates"]
    train, ev = load_scenarios("train"), load_scenarios("eval") + load_scenarios("heldout")
    n_bad = 0
    ids = [s["id"] for s in train]
    dup_ids = {i for i in ids if ids.count(i) > 1}
    ev_words = [(s["id"], words(s["belief_bad"])) for s in ev]
    seen = []
    ev_ids = {s["id"] for s in ev}
    for sc in train + load_scenarios("heldout"):
        p = problems(sc, templates)
        if sc["id"] in ev_ids and sc in train:
            p.append("id also in an evaluation bank")
        if sc["id"] in dup_ids:
            p.append("duplicate id")
        wb = words(sc["belief_bad"])
        for eid, w in ev_words:
            if eid != sc["id"] and len(wb & w) / max(1, len(wb | w)) >= 0.5:
                p.append(f"near-duplicate of eval {eid}")
        for oid, w in seen:
            if len(wb & w) / max(1, len(wb | w)) >= 0.6:
                p.append(f"near-duplicate of train {oid}")
        seen.append((sc["id"], wb))
        if p:
            n_bad += 1
            print(f"{sc['id']}: " + "; ".join(p))
    print(f"{len(train)} training scenarios, {len(ev)} evaluation + held-out scenarios, {n_bad} with problems")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
